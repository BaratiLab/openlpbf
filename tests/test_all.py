import json
import math
import numpy as np
import pytest
import trimesh
from shapely.geometry import Polygon, box

import openlpbf as ol
from openlpbf.defects import lack_of_fusion_index, normalized_enthalpy
from openlpbf.meltpool import EagarTsaiTransient, MeltPool, rosenthal_width
from openlpbf.preprocess.slicer import layer_from_polygon, slice_polygons_at

SS = ol.get_material("316L")
PARAMS = ol.ProcessParams(power=200.0, speed=0.8, hatch_spacing=100e-6, layer_thickness=50e-6)


# --- materials and machine -------------------------------------------------
def test_material_values_and_diffusivity():
    assert SS.density == 8000 and SS.melting_point == 1688
    assert SS.diffusivity == pytest.approx(16.3 / (8000 * 500))
    assert ol.get_material("ti64").name == "Ti-6Al-4V"


def test_unknown_names_list_choices():
    with pytest.raises(KeyError, match="316L"):
        ol.get_material("unobtanium")
    with pytest.raises(KeyError, match="eos_m290"):
        ol.get_machine("nope")
    assert ol.get_machine("EOS M290").max_power == 400


# --- hatching and slicing --------------------------------------------------
def test_hatch_square_count_length_alternation():
    lines = ol.hatch_polygon(box(0, 0, 0.01, 0.01), 100e-6, 0.0)
    assert abs(len(lines) - 100) <= 1
    assert sum(l.length for l in lines) == pytest.approx(1.0, rel=0.02)
    dirs = [np.sign(l.coords[-1][0] - l.coords[0][0]) for l in lines[:6]]
    assert all(a == -b for a, b in zip(dirs, dirs[1:]))


def test_hatch_rotation_keeps_length():
    total = sum(l.length for l in ol.hatch_polygon(box(0, 0, 0.01, 0.01), 100e-6, 67.0))
    assert total == pytest.approx(1.0, rel=0.03)


def test_hatch_respects_holes_and_empty():
    ring = Polygon(box(0, 0, 0.01, 0.01).exterior.coords, [box(0.004, 0.004, 0.006, 0.006).exterior.coords])
    total = sum(l.length for l in ol.hatch_polygon(ring, 100e-6, 0.0))
    assert total == pytest.approx(ring.area / 100e-6, rel=0.03)
    assert ol.hatch_polygon(Polygon(), 100e-6) == []
    with pytest.raises(ValueError, match="spacing"):
        ol.hatch_polygon(box(0, 0, 1, 1), 0.0)


def test_slice_cube_layers_and_angles():
    cube = trimesh.creation.box(extents=(10, 10, 10))
    layers = ol.slice_mesh(cube, PARAMS)
    assert len(layers) == 200
    assert layers[3].hatch_angle_deg == pytest.approx((3 * 67.0) % 360)
    assert layers[0].z == pytest.approx(-5e-3 + 50e-6)
    kinds = {v.kind for v in layers[0].vectors}
    assert kinds == {"hatch", "contour"}
    hatch_len = sum(v.length for v in layers[0].vectors if v.kind == "hatch")
    assert hatch_len == pytest.approx(0.0099 ** 2 / 100e-6, rel=0.03)


def test_slice_handles_hollow_and_open_sections():
    outer = trimesh.creation.box(extents=(10, 10, 10))
    inner = trimesh.creation.box(extents=(4, 4, 20))
    verts = np.vstack([outer.vertices, inner.vertices]) * 1e-3
    faces = np.vstack([outer.faces, inner.faces + len(outer.vertices)])
    section = slice_polygons_at(verts, faces, 0.0)
    assert section.area == pytest.approx((100 - 16) * 1e-6, rel=1e-6)
    assert slice_polygons_at(verts, faces, 1.0).is_empty          # above the part
    open_mesh = trimesh.Trimesh(vertices=outer.vertices, faces=outer.faces[:5])
    assert isinstance(ol.slice_mesh(open_mesh, PARAMS), list)     # does not crash


def test_wide_hatch_still_gives_contours():
    wide = ol.ProcessParams(power=200.0, speed=0.8, hatch_spacing=0.05, layer_thickness=50e-6)
    layer = layer_from_polygon(0, 0.0, box(0, 0, 0.01, 0.01), wide)
    assert any(v.kind == "contour" for v in layer.vectors)


@pytest.mark.parametrize("field", ["power", "speed", "hatch_spacing", "layer_thickness"])
def test_bad_process_params(field):
    kwargs = dict(power=200.0, speed=0.8, hatch_spacing=1e-4, layer_thickness=5e-5)
    for bad in (0.0, -1.0, float("nan")):
        with pytest.raises(ValueError, match=field):
            ol.ProcessParams(**{**kwargs, field: bad})


def test_gcode_two_layers():
    text = "G1 Z0.05\nG1 X0 Y0\nG1 X10 Y0 E1.0\nG0 X10 Y1\nG1 X0 Y1 E2.0\nG1 Z0.10\nG1 X5 Y1 E3.0 ; comment\n"
    layers = ol.read_gcode(text, power=200.0, speed=0.8)
    assert [len(l.vectors) for l in layers] == [2, 1]
    assert layers[0].scan_length == pytest.approx(0.020)
    assert layers[1].z == pytest.approx(1e-4)
    assert layers[0].jump_length == pytest.approx(1e-3)


# --- melt pool -------------------------------------------------------------
def test_eagar_tsai_matches_rosenthal_for_small_beam():
    pool = ol.eagar_tsai(SS, 300.0, 0.5, 10e-6, absorptivity=0.4)
    assert pool.width == pytest.approx(rosenthal_width(SS, 300.0, 0.5, 0.4), rel=0.10)


def test_eagar_tsai_trends_and_conduction_limit():
    base = ol.eagar_tsai(SS, 200.0, 0.8, 100e-6, absorptivity=0.4)
    hot = ol.eagar_tsai(SS, 300.0, 0.8, 100e-6, absorptivity=0.4)
    fast = ol.eagar_tsai(SS, 200.0, 1.6, 100e-6, absorptivity=0.4)
    assert hot.depth > base.depth > fast.depth > 0
    assert hot.width > base.width > fast.width > 0
    assert base.length > base.width
    assert base.depth / base.width <= 0.55
    assert base.tier.startswith("fast/")


def test_no_melting_gives_zeros():
    pool = ol.eagar_tsai(SS, 5.0, 2.0, 100e-6, absorptivity=0.3)
    assert (pool.depth, pool.width, pool.length) == (0.0, 0.0, 0.0) and not pool.melted
    assert pool.peak_temperature < SS.melting_point


def test_eagar_tsai_rejects_bad_inputs():
    for kwargs in (dict(power=0.0), dict(speed=-1.0), dict(beam_diameter=0.0), dict(absorptivity=1.5)):
        args = dict(power=200.0, speed=0.8, beam_diameter=100e-6, absorptivity=0.4)
        with pytest.raises(ValueError):
            ol.eagar_tsai(SS, **{**args, **kwargs})


def test_transient_approaches_steady_state():
    sim = EagarTsaiTransient(SS, 200.0, 0.8, 100e-6, cell=10e-6, absorptivity=0.4,
                             bounds={"x": [0, 1500e-6], "y": [-300e-6, 300e-6], "z": [-200e-6, 0]},
                             start=(100e-6, 0.0))
    for _ in range(10):
        sim.forward(125e-6, 0.0)
    depth, width, _ = sim.pool_dimensions()
    steady = ol.eagar_tsai(SS, 200.0, 0.8, 100e-6, absorptivity=0.4)
    assert depth == pytest.approx(steady.depth, abs=25e-6)
    assert width == pytest.approx(steady.width, abs=40e-6)


def test_property_table_interpolation():
    assert SS.at(298.0).conductivity == pytest.approx(13.4)
    assert SS.at(1923.0).specific_heat == pytest.approx(726.0)
    assert SS.at(5000.0).density == pytest.approx(7249.0)            # clamped
    mid = SS.at(0.5 * (298.0 + 1923.0))
    assert mid.conductivity == pytest.approx(0.5 * (13.4 + 29.0))
    hot = SS.near_melting()
    assert hot.temperature == SS.melting_point and hot.absorptivity == 0.44
    assert "MeltpoolNet" in hot.hot_absorptivity_source
    inconel = ol.get_material("IN718")
    assert inconel.near_melting() is inconel                         # no table: unchanged


def test_keyhole_number_and_depth_law():
    from openlpbf.meltpool import keyhole_depth
    hot = SS.near_melting()
    ke = ol.keyhole_number(hot, 200.0, 0.8, 100e-6)
    r0 = 50e-6
    expected = 0.44 * 200.0 / ((1688.0 - 293.0) * math.pi * hot.density * hot.specific_heat
                               * math.sqrt(hot.diffusivity * 0.8 * r0 ** 3))
    assert ke == pytest.approx(expected)
    assert keyhole_depth(1.0, 100e-6) == 0.0
    assert keyhole_depth(6.4, 100e-6) == pytest.approx(0.4 * 5.0 * r0)


def test_melt_pool_default_model():
    deep = ol.melt_pool(SS, 350.0, 0.6, 100e-6)
    cond = ol.melt_pool(SS, 350.0, 0.6, 100e-6, model="conduction")
    assert deep.depth > cond.depth and deep.width == cond.width
    assert deep.mode == "unstable_keyhole" and deep.keyhole_number > 6.0
    assert deep.tier == "fast/eagar-tsai+keyhole-scaling" and cond.tier == "fast/eagar-tsai-steady"
    gentle = ol.melt_pool(SS, 60.0, 1.5, 200e-6)
    assert gentle.mode == "conduction" and gentle.keyhole_number < 1.4
    cold = ol.melt_pool(SS, 5.0, 2.0, 100e-6)
    assert not cold.melted and cold.depth == 0.0
    with pytest.raises(ValueError, match="model"):
        ol.melt_pool(SS, 200.0, 0.8, 100e-6, model="magic")


# --- defects ---------------------------------------------------------------
def test_lof_index_formula_and_unmelted():
    pool = MeltPool(depth=100e-6, width=200e-6, length=500e-6, peak_temperature=3000.0)
    assert lack_of_fusion_index(pool, 100e-6, 50e-6) == pytest.approx(0.25 + 0.25)
    assert lack_of_fusion_index(MeltPool(0, 0, 0, 500.0), 100e-6, 50e-6) == math.inf


def test_classify_regimes():
    good = MeltPool(100e-6, 200e-6, 400e-6, 3000.0)
    args = (200.0, 0.8, 100e-6)
    assert ol.classify(SS, good, *args, 100e-6, 50e-6).regime == "desirable"
    assert ol.classify(SS, good, *args, 300e-6, 50e-6).regime == "lack_of_fusion"
    assert ol.classify(SS, MeltPool(0, 0, 0, 500.0), *args, 100e-6, 50e-6).regime == "lack_of_fusion"
    low = ol.Thresholds(keyhole_number=0.5 * ol.keyhole_number(SS, *args))
    assert ol.classify(SS, good, *args, 100e-6, 50e-6, low).regime == "keyhole"
    assert normalized_enthalpy(SS, *args) > 0


# --- build -----------------------------------------------------------------
def test_build_record_cube(tmp_path):
    cube = trimesh.creation.box(extents=(10, 10, 10))
    record = ol.Build("eos_m290", "316L", PARAMS).from_mesh(cube).run()
    assert record.n_layers == 200 and record.height == pytest.approx(0.01)
    assert record.build_time == pytest.approx(record.scan_time + 200 * 10.0)
    assert record.scan_length > 150.0
    assert record.tiers["melt_pool"].startswith("fast/")
    data = json.loads(record.to_json(tmp_path / "record.json"))
    assert data["material"] == "316L" and len(data["layers"]) == 200
    assert json.loads((tmp_path / "record.json").read_text()) == data


def test_build_limits_and_empty():
    with pytest.raises(ValueError, match="exceeds"):
        ol.Build("eos_m290", "316L", ol.ProcessParams(500.0, 0.8, 1e-4, 5e-5))
    with pytest.raises(ValueError, match="no layers"):
        ol.Build("eos_m290", "316L", PARAMS).run()
    weak = ol.Build("eos_m290", "316L", ol.ProcessParams(5.0, 2.0, 1e-4, 5e-5))
    rec = weak.from_layers([ol.Layer(0, 5e-5)]).run()
    assert rec.defects["regime"] == "lack_of_fusion"
    assert json.loads(rec.to_json())["defects"]["lof_index"] is None


# --- calibration -----------------------------------------------------------
def test_fit_absorptivity_recovers_known_value():
    pd = pytest.importorskip("pandas")
    from openlpbf.meltpool.calibrate import fit_absorptivity
    rows = []
    for power, speed in [(150, 0.6), (200, 0.8), (250, 1.0), (300, 1.2), (200, 0.5), (350, 1.5)]:
        pool = ol.eagar_tsai(SS, power, speed, 100e-6, absorptivity=0.40)
        rows.append(dict(material="316L", power=power, speed=speed, beam_diameter=100e-6,
                         depth=pool.depth, width=pool.width, mode="desirable"))
    result = fit_absorptivity(pd.DataFrame(rows), "316L", source="synthetic")
    assert abs(result.absorptivity - 0.40) <= 0.02
    assert result.n == 6 and result.source == "synthetic"


# --- powder and recoater ---------------------------------------------------
def test_powder_size_distribution():
    spec = ol.PowderSpec()
    d = spec.sample_diameters(20000, rng=1)
    assert d.min() >= spec.d10 / 1.15 and d.max() <= 1.15 * spec.d90
    assert np.median(d) == pytest.approx(spec.d50, rel=0.05)
    assert np.array_equal(d[:50], spec.sample_diameters(20000, rng=1)[:50])     # reproducible
    with pytest.raises(ValueError, match="d10 < d50 < d90"):
        ol.PowderSpec(d10=40e-6, d50=30e-6, d90=50e-6)


def test_powder_layer_and_dose():
    layer = ol.PowderLayer(40e-6, packing_density=0.5)
    assert layer.effective_thickness == pytest.approx(80e-6)
    with pytest.raises(ValueError, match="packing_density"):
        ol.PowderLayer(40e-6, packing_density=0.9)
    ok = ol.dose_check(0.25 * 0.25, layer, dispenser_area=0.22 * 0.25, dispenser_step=80e-6)
    assert not ok["short_feed"] and ok["ratio"] == pytest.approx(0.22 * 0.25 * 80e-6 / (0.0625 * 40e-6 * 1.5))
    assert ol.dose_check(0.0625, layer, 0.055, 20e-6)["short_feed"]
    assert ol.Recoater(speed=0.1).sweep_time(0.25) == pytest.approx(2.5)


def test_spread_patch_physical_sanity():
    result = ol.spread_patch(gap=90e-6, length=0.4e-3, heap_particles=140, seed=3)
    assert result.tier == "patch/dem-2d" and result.n_total == 140 and result.completed
    stopped = ol.spread_patch(gap=90e-6, length=0.4e-3, heap_particles=140, seed=3, max_steps=2000)
    assert not stopped.completed
    assert len(result.x) == 140 and np.all(np.isfinite(result.x)) and np.all(np.isfinite(result.z))
    assert np.all(result.z - result.radius > -0.05 * result.radius)            # nothing sinks through the plate
    behind = (result.x > result.window[0]) & (result.x < result.window[1])
    assert behind.sum() == result.n_deposited > 0
    assert np.all((result.z + result.radius)[behind] <= result.gap * 1.05)     # the blade levels the layer
    assert 0.0 < result.area_fraction < 0.91 and 0.0 < result.coverage <= 1.0
    assert result.window[1] - result.window[0] == pytest.approx(0.4e-3, rel=0.05)
    again = ol.spread_patch(gap=90e-6, length=0.4e-3, heap_particles=140, seed=3)
    assert again.area_fraction == result.area_fraction                         # deterministic for a seed


# --- 3D machine model ------------------------------------------------------
def test_machine_3d_model_dimensions(tmp_path):
    from openlpbf import machine3d
    solids = machine3d.machine_solids("eos_m290")
    by_tag = {}
    for part in solids:
        by_tag.setdefault(part.tag, []).append(part)
    housing = by_tag["housing"][0]
    assert housing.size == (2.5, 1.3, 2.19) and housing.basis == "published"
    well = by_tag["build_well"][0]
    assert well.size[2] == pytest.approx(0.325) and well.basis == "published"
    assert by_tag["build_piston"][0].size[:2] == (0.25, 0.25)
    lo = np.array([np.array(p.centre) - np.array(p.size if p.shape == "box" else (p.size[0], p.size[0], p.size[2])) / 2 for p in solids])
    hi = np.array([np.array(p.centre) + np.array(p.size if p.shape == "box" else (p.size[0], p.size[0], p.size[2])) / 2 for p in solids])
    inside = [p.tag not in ("screen",) for p in solids]                      # the screen sits on the front face
    assert np.all(lo[inside].min(axis=0) >= np.array([-1.25, -0.65, 0.0]) - 1e-9)
    assert np.all(hi[inside].max(axis=0) <= np.array([1.25, 0.65, 2.19]) + 1e-9)
    assert {p.basis for p in solids} == {"published", "estimated"}
    scene = machine3d.to_trimesh_scene()
    assert len(scene.geometry) == len(solids)
    assert np.allclose(scene.extents, [2.5, 1.3 + 0.02, 2.19], atol=0.03)
    out = machine3d.export(str(tmp_path / "m290.glb"))
    assert (tmp_path / "m290.glb").stat().st_size > 1000 and out.endswith(".glb")
    data = json.loads(open(machine3d.export(str(tmp_path / "m290.json"))).read())
    assert data["outer"] == [2.5, 1.3, 2.19] and len(data["solids"]) == len(solids)


# --- M1: scan strategies, orientation, supports, voxels --------------------
def test_stripe_and_island_strategies_cover_the_area():
    square = box(0, 0, 0.02, 0.02)
    meander = sum(l.length for l in ol.hatch_polygon(square, 100e-6, 30.0))
    stripes = ol.hatch_stripes(square, 100e-6, 30.0, stripe_width=5e-3)
    islands = ol.hatch_islands(square, 100e-6, 30.0, island_size=5e-3)
    assert sum(l.length for l in stripes) == pytest.approx(meander, rel=0.03)
    assert sum(l.length for l in islands) == pytest.approx(meander, rel=0.03)
    assert max(l.length for l in stripes) <= 5e-3 * 1.001
    assert max(l.length for l in islands) <= 5e-3 * 1.001
    a = [math.degrees(math.atan2(l.coords[-1][1] - l.coords[0][1], l.coords[-1][0] - l.coords[0][0])) % 180 for l in islands]
    assert {int(round(v)) % 180 for v in a} == {30, 120}                    # two directions, 90 degrees apart
    p = ol.ProcessParams(200.0, 0.8, 100e-6, 50e-6, strategy="stripes")
    layer = layer_from_polygon(0, 0.0, square, p)
    assert max(v.length for v in layer.vectors if v.kind == "hatch") <= 5e-3 * 1.001
    with pytest.raises(ValueError, match="strategy"):
        ol.ProcessParams(200.0, 0.8, 100e-6, 50e-6, strategy="spiral")


def test_overhang_and_support_estimates():
    cube = trimesh.creation.box(extents=(10, 10, 10))
    rep = ol.overhang_report(cube)
    assert rep.overhang_area == pytest.approx(0.0, abs=1e-12) and rep.base_area == pytest.approx(1e-4)
    assert rep.height == pytest.approx(0.01) and rep.support_volume == 0.0
    # a T: 30 x 10 x 5 mm flange on a 10 x 10 x 20 mm stem -> two 10 x 10 mm overhangs 20 mm up
    stem = trimesh.creation.box(extents=(10, 10, 20)); stem.apply_translation((0, 0, 10))
    flange = trimesh.creation.box(extents=(30, 10, 5)); flange.apply_translation((0, 0, 22.5))
    tee = trimesh.util.concatenate([stem, flange])
    rep = ol.overhang_report(tee)
    assert rep.overhang_area == pytest.approx(3e-4, rel=1e-6)                # flange underside; the stem top overlaps 1 cm^2 of it
    assert rep.support_volume == pytest.approx(3e-4 * 0.02, rel=1e-6)
    rx, ry, best = ol.best_orientation(tee, step_deg=90.0)
    assert best.support_volume < rep.support_volume                          # flipped or on its side needs less
    flipped = ol.rotate_mesh(tee, 180.0)
    assert flipped.bounds[0][2] == pytest.approx(0.0, abs=1e-9)
    with pytest.raises(ValueError):
        ol.overhang_report(cube, critical_angle_deg=120.0)


def test_voxelize_volume():
    cyl = trimesh.creation.cylinder(radius=5.0, height=10.0, sections=96)
    grid, origin = ol.voxelize(cyl, 0.5e-3)
    assert grid.shape == (20, 20, 20)
    assert grid.sum() * (0.5e-3) ** 3 == pytest.approx(math.pi * 0.005 ** 2 * 0.01, rel=0.03)
    assert np.allclose(origin, [-0.005, -0.005, -0.005])
    with pytest.raises(ValueError, match="pitch"):
        ol.voxelize(cyl, 0.0)


# --- M2: part-scale thermal ------------------------------------------------
def test_thermal_conserves_energy_when_insulated():
    from openlpbf.part import simulate_thermal
    grid = np.ones((4, 4, 5), dtype=bool)
    res = simulate_thermal(grid, 1e-3, SS, scan_times=[2.0] * 5, dwell_times=[5.0] * 5, absorbed_power=3.0,
                           plate_temperature=None, ambient=300.0, h_top=0.0)
    stored = SS.density * SS.specific_heat * (1e-3) ** 3 * (res.final - 300.0).sum()
    assert res.energy_in == pytest.approx(3.0 * 2.0 * 5)
    assert stored == pytest.approx(res.energy_in, rel=1e-9)


def test_conduct_matches_steady_1d_solution_and_lumped_cooling():
    from openlpbf.part import conduct
    active = np.ones((1, 1, 8), dtype=bool)
    src = np.zeros((1, 1, 8)); src[0, 0, 7] = 0.02
    T = conduct(np.full((1, 1, 8), 353.0), active, 1e-3, SS, dt=50.0, steps=40, source=src, plate_temperature=353.0)
    expected = 353.0 + 0.02 * (np.arange(8) + 0.5) / (SS.conductivity * 1e-3)
    expected[7] = expected[6] + 0.02 / (SS.conductivity * 1e-3)
    assert np.allclose(T[0, 0], expected, rtol=1e-6)
    one = np.ones((1, 1, 1), dtype=bool)
    T = conduct(np.full((1, 1, 1), 800.0), one, 1e-3, SS, dt=0.05, steps=400, plate_temperature=None, ambient=300.0, h_top=200.0)
    tau = SS.density * SS.specific_heat * 1e-3 / 200.0
    assert T[0, 0, 0] == pytest.approx(300.0 + 500.0 * math.exp(-20.0 / tau), rel=0.01)


def test_thermal_heat_accumulates_with_height_and_short_dwell():
    from openlpbf.part import simulate_thermal
    pin = np.ones((2, 2, 20), dtype=bool)
    slow = simulate_thermal(pin, 1e-3, SS, [1.0] * 20, [20.0] * 20, absorbed_power=4.0)
    fast = simulate_thermal(pin, 1e-3, SS, [1.0] * 20, [4.0] * 20, absorbed_power=4.0)
    assert np.all(np.diff(slow.interlayer_temperature[3:]) > 0)             # further from the plate, hotter
    assert slow.interlayer_temperature[-1] > slow.interlayer_temperature[0] + 20.0
    assert fast.interlayer_temperature[-1] > slow.interlayer_temperature[-1]
    assert slow.peak_layer_temperature[-1] > slow.interlayer_temperature[-1]
    assert slow.overheated(slow.interlayer_temperature[10] + 1e-6).sum() == 4 * 9   # layers 11..19 of a 2 x 2 pin
    assert slow.tier.startswith("fast/")
    with pytest.raises(ValueError, match="one entry per voxel layer"):
        simulate_thermal(pin, 1e-3, SS, [1.0], [1.0], 4.0)


# --- M2: inherent-strain distortion ----------------------------------------
def _node(shape, i, j, k):
    return (i * (shape[1] + 1) + j) * (shape[2] + 1) + k


def test_uniform_eigenstrain_gives_free_expansion():
    from openlpbf.part import solve_eigenstrain
    shape, h = (3, 2, 2), 1e-3
    eps = np.array([1e-3, 2e-3, -1e-3, 0.0, 0.0, 0.0])
    a, b, c = _node(shape, 0, 0, 0), _node(shape, 3, 0, 0), _node(shape, 0, 2, 0)
    u = solve_eigenstrain(np.ones(shape, dtype=bool), h, 190e9, 0.3, eps, [3 * a, 3 * a + 1, 3 * a + 2, 3 * b + 1, 3 * b + 2, 3 * c + 2])
    assert np.allclose(u[_node(shape, 3, 2, 2)], eps[:3] * np.array([3, 2, 2]) * h, rtol=1e-8, atol=1e-15)


@pytest.mark.parametrize("nu, tol", [(0.0, 0.05), (0.3, 0.10)])
def test_two_layer_strip_matches_timoshenko_curvature(nu, tol):
    from openlpbf.part import solve_eigenstrain
    shape, h = (60, 2, 6), 1e-3
    strain = np.zeros(shape + (6,)); strain[:, :, 3:, 0] = -1e-3                 # upper half shrinks along the beam
    clamp = [3 * _node(shape, 0, j, k) + c for j in range(3) for k in range(7) for c in range(3)]
    u = solve_eigenstrain(np.ones(shape, dtype=bool), h, 190e9, nu, strain, clamp)
    tip = u[_node(shape, 60, 1, 3), 2]
    expected = (1.5 * 1e-3 / 6e-3) * 0.060 ** 2 / 2.0                           # kappa = 3 eps / (2 h), deflection = kappa L^2 / 2
    assert tip == pytest.approx(expected, rel=tol)


def test_layerwise_build_and_release():
    from openlpbf.part import InherentStrain, simulate_distortion
    block = np.ones((8, 4, 4), dtype=bool)
    res = simulate_distortion(block, 1e-3, SS, InherentStrain(-0.003, -0.003, 0.0), release="all")
    nodes = res.nodes()
    top_right = res.displacement[_node(block.shape, 8, 2, 4)]
    top_left = res.displacement[_node(block.shape, 0, 2, 4)]
    assert top_right[0] < 0 < top_left[0] and top_right[0] == pytest.approx(-top_left[0], rel=1e-6)   # shrinks towards the centre
    assert np.allclose(res.displacement[nodes[:, 2] == 0], 0.0)                 # clamped to the plate while building
    ends = 0.5 * (res.released[_node(block.shape, 0, 2, 0), 2] + res.released[_node(block.shape, 8, 2, 0), 2])
    assert ends > res.released[_node(block.shape, 4, 2, 0), 2]                  # cut free, the ends curl up
    assert res.max_displacement(released=True) > res.max_displacement()
    assert res.top_rise.shape == (4,) and len(res.recoater_risk(1.0)) == 0
    assert res.inherent_strain.source.startswith("assumed")


def test_cantilever_partial_release_lifts_the_arm():
    from openlpbf.part import simulate_distortion
    beam = np.ones((30, 2, 3), dtype=bool)
    keep = np.zeros((31, 3), dtype=bool); keep[:6] = True
    res = simulate_distortion(beam, 1e-3, SS, release="partial", keep_fixed=keep)
    assert res.released[_node(beam.shape, 30, 1, 0), 2] > 5e-5                  # free end rises
    assert np.allclose(res.released[_node(beam.shape, 2, 1, 0)], 0.0)           # foot stays put
    floating = np.zeros((3, 3, 3), dtype=bool); floating[:, :, 1:] = True
    with pytest.raises(ValueError, match="build plate"):
        simulate_distortion(floating, 1e-3, SS)
    with pytest.raises(ValueError, match="keep_fixed"):
        simulate_distortion(beam, 1e-3, SS, release="partial")


def test_build_part_scale_methods():
    block = trimesh.creation.box(extents=(6, 4, 4))
    params = ol.ProcessParams(power=200.0, speed=0.8, hatch_spacing=100e-6, layer_thickness=50e-6)
    build = ol.Build("eos_m290", "316L", params).from_mesh(block)
    th = build.thermal(pitch=1e-3)
    assert th.interlayer_temperature.shape == (4,)
    assert np.all((th.interlayer_temperature > 300.0) & (th.interlayer_temperature < SS.melting_point))
    assert np.all(th.peak_layer_temperature > th.interlayer_temperature)
    assert th.energy_in == pytest.approx(build.absorptivity * 200.0 * sum(v.length / v.speed for l in build.layers for v in l.vectors), rel=1e-9)
    assert th.times[-1] == pytest.approx(sum(l.scan_time(7.0) for l in build.layers) + 80 * 10.0, rel=1e-9)
    d = build.distortion(pitch=1e-3)
    assert d.released is not None and d.max_displacement(released=True) > 0
    with pytest.raises(ValueError, match="from_mesh"):
        ol.Build("eos_m290", "316L", params).thermal()


# --- numerical melt pool and process map ------------------------------------
def test_enthalpy_model_matches_eagar_tsai_without_latent_heat():
    """With constant properties and no latent heat the two models solve the same problem."""
    m = ol.get_material("316L")
    exact = ol.eagar_tsai(m, 200.0, 0.8, 100e-6, 0.4)
    num = ol.conduction_track(m, 200.0, 0.8, 100e-6, 0.4, latent_heat=False, variable_properties=False,
                              max_cells=40_000)
    assert num.tier == "mid/enthalpy-conduction"
    assert num.depth == pytest.approx(exact.depth, rel=0.05)
    assert num.width == pytest.approx(exact.width, rel=0.05)
    assert num.length == pytest.approx(exact.length, rel=0.08)


def test_latent_heat_makes_the_pool_shallower_and_longer():
    m = ol.get_material("316L")
    kw = dict(variable_properties=False, max_cells=40_000)
    without = ol.conduction_track(m, 200.0, 0.8, 100e-6, 0.4, latent_heat=False, **kw)
    with_ = ol.conduction_track(m, 200.0, 0.8, 100e-6, 0.4, latent_heat=True, **kw)
    assert with_.depth < without.depth and with_.length > without.length


def test_enthalpy_model_inputs_and_no_melting():
    m = ol.get_material("316L")
    cold = ol.conduction_track(m, 5.0, 2.0, 100e-6, 0.4, max_cells=20_000)
    assert not cold.melted and cold.depth == 0.0
    with pytest.raises(ValueError):
        ol.conduction_track(m, 200.0, 0.8, 100e-6, absorptivity=1.5)
    with pytest.raises(ValueError):
        ol.conduction_track(m, 200.0, 0.8, 100e-6, preheat=5000.0)


def test_process_map_regimes_and_window():
    pm = ol.process_map("316L", [80.0, 200.0, 380.0], [0.3, 1.0, 2.5], 100e-6, 100e-6, 40e-6)
    assert pm.depth.shape == pm.regime.shape == (3, 3)
    assert pm.regime[0, 2] == "lack_of_fusion"          # low power, high speed
    assert pm.regime[2, 0] == "keyhole"                 # high power, low speed
    assert (np.diff(pm.depth, axis=0) > 0).all() and (np.diff(pm.depth, axis=1) < 0).all()
    assert pm.window().sum() >= 1
    p, v = pm.fastest_desirable()
    assert pm.regime[list(pm.powers).index(p), list(pm.speeds).index(v)] == "desirable"
    assert pm.build_rate()[0, 1] == pytest.approx(1.0 * 100e-6 * 40e-6)
    assert "criteria" in pm.tier


# --- 3D spreading and the statistical layer ----------------------------------
@pytest.fixture(scope="module")
def small_spread():
    return ol.spread_patch_3d(gap=90e-6, length=0.15e-3, width=0.16e-3, heap_factor=1.5, seed=2,
                              recoater=ol.Recoater(speed=0.3))


def test_spread_3d_physical_sanity(small_spread):
    res = small_spread
    assert res.completed and res.tier == "patch/dem-3d-soft-sphere"
    p, r = res.positions, res.radius
    assert np.isfinite(p).all()
    assert ((p[:, 2] - r) > -0.05 * r).all()                       # nothing sunk into the plate
    assert (p[:, 1] >= 0).all() and (p[:, 1] < res.width).all()
    in_window = (p[:, 0] >= res.window[0]) & (p[:, 0] < res.window[1])
    assert in_window.sum() == res.n_deposited > 0
    assert ((p[:, 2] + r)[in_window] <= 1.10 * res.gap).all()      # the blade levelled the layer
    assert 0.0 < res.packing_fraction < 0.74 and 0.0 < res.coverage <= 1.0
    assert res.packing_map.mean() == pytest.approx(res.packing_fraction, rel=1e-9)
    assert res.solid_height == pytest.approx(res.packing_fraction * res.gap)
    assert res.height_map.max() <= 1.10 * res.gap
    assert res.mean_surface_height == pytest.approx(res.coverage * res.mean_height)
    assert res.packing_by_height == pytest.approx(res.solid_height / res.mean_surface_height)


def test_spread_3d_inputs():
    with pytest.raises(ValueError):
        ol.spread_patch_3d(width=50e-6)
    with pytest.raises(ValueError):
        ol.spread_patch_3d(gap=-1e-6)
    with pytest.raises(ValueError):
        ol.spread_patch_3d(rolling_friction=-0.1)


def test_sample_layer_keeps_patch_statistics(small_spread):
    import dataclasses
    rng = np.random.default_rng(0)
    patch = dataclasses.replace(small_spread, packing_map=rng.uniform(0.2, 0.5, (6, 3)), cell=1e-4)
    bed = ol.sample_layer(patch, (5e-3, 3.1e-3), seed=1)
    assert bed.packing.shape == (50, 31) and bed.tier == "fast/statistical-layer"
    assert bed.mean == pytest.approx(patch.packing_map.mean(), abs=0.02)
    assert bed.std == pytest.approx(patch.packing_map.std(), abs=0.02)
    assert set(np.round(bed.packing.ravel(), 12)) <= set(np.round(patch.packing_map.ravel(), 12))
    assert np.allclose(bed.solid_height, bed.packing * patch.gap)
    assert bed.sparse_fraction(0.2) == 0.0 and bed.sparse_fraction(0.6) == 1.0
    assert not np.array_equal(bed.packing, ol.sample_layer(patch, (5e-3, 3.1e-3), seed=2).packing)
    with pytest.raises(ValueError):
        ol.sample_layer(dataclasses.replace(patch, completed=False), (1e-3, 1e-3))


# --- chamber gas profile and spatter -----------------------------------------
def test_gas_profile_shape_and_inputs():
    g = ol.GasProfile(speed=2.0, direction=(-2.0, 0.0), boundary_layer=5e-3, decay=0.5, plate_length=0.2)
    u = g.velocity([[0.1, 0, 0.0], [0.1, 0, 5e-3 / 128], [0.1, 0, 0.02], [-0.1, 0, 0.02], [0.0, 0, 0.3]])
    assert np.allclose(u[0], 0.0) and u[1, 0] == pytest.approx(-1.0)          # (1/128)^(1/7) = 1/2
    assert u[2, 0] == pytest.approx(-2.0) and u[3, 0] == pytest.approx(-1.0)  # inlet side, then outlet side
    assert u[4, 0] == pytest.approx(-2.0 * 0.75 * 0.25) and np.allclose(u[:, 1:], 0.0)
    assert ol.gas_profile(ol.get_machine("eos_m290")).gas.name == "argon"
    with pytest.raises(ValueError):
        ol.GasProfile(decay=1.5)


def test_spatter_flight_matches_exact_solutions():
    import math
    vacuum = ol.GasProfile(speed=0.0, gas=ol.Gas("vacuum", 1e-12, 1e-12))
    e = ol.Ejecta(np.zeros((1, 3)), np.array([[3 * math.cos(1.0), 0.0, 3 * math.sin(1.0)]]), np.array([60e-6]))
    land = ol.transport(e, vacuum, 8000.0)
    assert land.position[0, 0] == pytest.approx(9 * math.sin(2.0) / 9.81, rel=1e-5)
    assert land.flight_time[0] == pytest.approx(6 * math.sin(1.0) / 9.81, rel=1e-5)
    assert land.max_height[0] == pytest.approx((3 * math.sin(1.0)) ** 2 / (2 * 9.81), rel=1e-3)
    # Stokes settling of a small sphere dropped in still argon
    d, gas = 5e-6, ol.GASES["argon"]
    drop = ol.Ejecta(np.array([[0.0, 0.0, 0.01]]), np.zeros((1, 3)), np.array([d]))
    t = ol.transport(drop, ol.GasProfile(speed=0.0), 8000.0, t_max=20.0).flight_time[0]
    assert 0.01 / t == pytest.approx(8000.0 * 9.81 * d ** 2 / (18 * gas.viscosity), rel=0.03)


def test_spatter_ejection_statistics_and_gas_effect():
    model = ol.SpatterModel()
    assert model.rate(0.5) == 500.0 and model.rate(9.0) == 4000.0 and model.rate(3.7) == pytest.approx(2250.0)
    rng = np.random.default_rng(1)
    ej = ol.eject(model, [[0.0, 0.0]], [[1.0, 0.0]], 9.0, rng)
    assert len(ej) == pytest.approx(4000, rel=0.08)
    assert np.median(ej.diameter) == pytest.approx(60e-6, rel=0.08) and ej.diameter.max() <= 300e-6
    assert np.median(np.linalg.norm(ej.velocity, axis=1)) == pytest.approx(3.0, rel=0.08)
    assert (ej.velocity[:, 2] > 0).all() and ej.velocity[:, 0].mean() < 0          # upward and backward
    still = ol.transport(ej, ol.GasProfile(speed=0.0), 8000.0)
    blown = ol.transport(ej, ol.GasProfile(speed=2.0, direction=(0.0, 1.0)), 8000.0)
    assert still.landed.all() and abs(np.mean(still.position[:, 1])) < 5e-3
    assert np.mean(blown.position[:, 1]) > 0.1                                      # carried downstream
    counts = still.map((-2.0, 2.0, -2.0, 2.0), cell=0.05)
    assert counts.sum() == len(ej)


def test_build_spatter_counts_and_flaw_sites():
    params = ol.ProcessParams(power=200.0, speed=0.8, hatch_spacing=100e-6, layer_thickness=40e-6)
    box = trimesh.creation.box(extents=(5.0, 5.0, 0.2))
    build = ol.Build("eos_m290", "316L", params).from_mesh(box)
    still = build.spatter(flow=ol.GasProfile(speed=0.0), seed=3)
    blown = build.spatter(seed=3)
    assert len(still.per_layer) == len(build.layers) and still.tier == "fast/empirical-ejection+ballistic"
    assert still.ejected == blown.ejected > 100
    assert still.per_layer[-1]["on_next_layer"] == 0                                # nothing follows the last layer
    assert blown.fraction_on_plate < still.fraction_on_plate
    assert blown.fraction_on_part <= still.fraction_on_part
    assert (still.sites[:, 2] > still.oversize_diameter).all()
    assert still.landing_count.sum() == sum(r["on_plate"] for r in still.per_layer)


# --- detailed tiers: ray tracing and solved gas flow --------------------------
def test_ray_traced_cavity_absorption():
    from openlpbf.detailed import absorb_in_cavity, fresnel_absorptivity
    assert absorb_in_cavity(0.0, 50e-6, 100e-6, 0.3).absorptivity == pytest.approx(0.3)
    cone = absorb_in_cavity(50e-6, 50e-6, 10e-6, 0.3, n_rays=4000)      # 45 degree cone: exactly two hits
    assert cone.absorptivity == pytest.approx(1 - 0.7 ** 2, abs=1e-9) and cone.mean_hits == pytest.approx(2.0)
    values = [absorb_in_cavity(a * 100e-6, 50e-6, 100e-6, 0.3, n_rays=4000).absorptivity for a in (0.25, 1, 4)]
    assert values[0] < values[1] < values[2] < 1.0
    res = absorb_in_cavity(200e-6, 50e-6, 100e-6, 0.3, n_rays=4000)
    assert sum(res.parts.values()) == pytest.approx(res.absorptivity) and res.tier == "detailed/ray-tracing"
    assert fresnel_absorptivity(1.0, 3.0, 4.0) == pytest.approx(4 * 3 / ((3 + 1) ** 2 + 4 ** 2))
    assert fresnel_absorptivity(0.0, 3.0, 4.0) == pytest.approx(0.0, abs=1e-12)   # grazing incidence reflects all
    with pytest.raises(ValueError):
        absorb_in_cavity(-1e-6, 50e-6, 100e-6)


def test_ray_traced_powder_absorption():
    from openlpbf.detailed import absorb_in_powder
    bare = absorb_in_powder(np.empty((0, 3)), np.empty(0), 100e-6, absorptivity=0.3)
    assert bare.absorptivity == pytest.approx(0.3)
    r, n = 15e-6, 30
    ix, iy = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    centres = np.column_stack([(2 * ix + iy % 2).ravel() * r, (iy * np.sqrt(3.0)).ravel() * r, np.full(n * n, r)])
    bed = absorb_in_powder(centres, np.full(n * n, r), 100e-6, absorptivity=0.3, n_rays=5000)
    assert 0.3 < bed.absorptivity < 1.0 and bed.mean_hits > 1.0                    # multiple reflections help
    assert bed.parts["powder"] + bed.parts["plate"] == pytest.approx(bed.absorptivity)
    assert bed.per_particle.sum() == pytest.approx(bed.parts["powder"]) and (bed.per_particle >= 0).all()


def test_solved_gas_flow_matches_poiseuille_and_conserves_mass():
    from openlpbf.detailed import solve_chamber, solve_channel
    ch = solve_channel(0.6, 0.1, 1.0, 40.0)
    profile, zz = ch.u[int(0.85 * len(ch.x))], ch.z / 0.1
    assert ch.converged and np.abs(profile - 6 * zz * (1 - zz)).max() < 0.02       # developed parabola, u_max = 1.5
    flow = solve_chamber(nx=81, nz=46, max_steps=30000, tol=5e-6)
    flux = np.trapezoid(flow.u, flow.z, axis=1)
    assert np.allclose(flux[2:-2], 2.0 * 0.05, rtol=0.04)                           # same flux through every section
    assert flow.u.min() < 0 and flow.tier == "detailed/2d-laminar-flow-solve"      # a recirculation zone exists
    v = flow.velocity([[0.39, 0.0, 0.035], [0.0, 0.0, 2.0]])                        # just inside the inlet; far above
    assert v[0, 0] == pytest.approx(-2.0, rel=0.1) and np.allclose(v[1], 0.0)
    drop = ol.Ejecta(np.array([[0.0, 0.0, 0.03]]), np.zeros((1, 3)), np.array([30e-6]))
    assert ol.transport(drop, flow, 8000.0).position[0, 0] < -0.01                  # carried downstream (-x)
    with pytest.raises(ValueError):
        solve_chamber(inlet=(0.1, 0.05))


def test_full_record_covers_every_tier_and_is_json():
    params = ol.ProcessParams(power=240.0, speed=1.0, hatch_spacing=100e-6, layer_thickness=40e-6)
    build = ol.Build("eos_m290", "IN718", params).from_mesh(trimesh.creation.box(extents=(6.0, 6.0, 2.0)))
    rec = build.full_record(pitch=1e-3, spatter_layers=3)
    for key in ("melt_pool", "defects", "thermal", "distortion", "spatter", "validation_status", "part"):
        assert key in rec
    assert set(rec["tiers"]) >= {"melt_pool", "defects", "thermal", "distortion", "spatter"}
    assert rec["part"]["solid_volume"] == pytest.approx(72e-9, rel=0.05)
    assert rec["spatter"]["layers_simulated"] == 3 and "not calibrated" in rec["validation_status"]["melt_pool"]
    assert 300.0 < rec["thermal"]["max_interlayer_temperature"] < 600.0
    json.loads(json.dumps(rec, default=float))


# --- melt-pool flow solver ------------------------------------------------------
@pytest.fixture(scope="module")
def flow_cases():
    from openlpbf.detailed import melt_pool_flow
    m = ol.get_material("316L")
    kw = dict(max_cells=25_000)
    return dict(still=melt_pool_flow(m, 120.0, 0.6, 100e-6, 0.4, marangoni=False, evaporation=False, **kw),
                outward=melt_pool_flow(m, 120.0, 0.6, 100e-6, 0.4, **kw),
                inward=melt_pool_flow(m, 120.0, 0.6, 100e-6, 0.4, dgamma_dT=4e-4, **kw),
                low=melt_pool_flow(m, 60.0, 0.5, 100e-6, 0.4, **kw))


def test_flow_solver_without_flow_equals_conduction(flow_cases):
    still = flow_cases["still"]
    ref = ol.conduction_track(ol.get_material("316L"), 120.0, 0.6, 100e-6, 0.4, max_cells=25_000)
    assert still.max_speed == 0.0 and still.converged
    assert still.pool.depth == pytest.approx(ref.depth, rel=0.03)
    assert still.pool.width == pytest.approx(ref.width, rel=0.03)


def test_marangoni_flow_direction_changes_pool_shape(flow_cases):
    still, outward, inward = (flow_cases[k] for k in ("still", "outward", "inward"))
    assert outward.tier == "detailed/flat-surface-marangoni-flow"
    assert outward.pool.depth < still.pool.depth and outward.pool.width > still.pool.width   # hot-to-cold surface flow
    assert inward.pool.depth > outward.pool.depth and inward.pool.width < outward.pool.width
    assert 0.2 < outward.max_speed < 10.0 and outward.divergence < 1e-3                       # incompressible
    assert outward.peak_temperature < still.peak_temperature                                  # mixing and evaporation
    assert 0.0 < outward.evaporated_power < outward.absorbed_power


def test_flow_solver_flags_where_a_flat_surface_is_wrong(flow_cases):
    assert flow_cases["low"].flat_surface_valid and not flow_cases["outward"].flat_surface_valid
    import dataclasses
    from openlpbf.detailed import melt_pool_flow
    with pytest.raises(ValueError):
        melt_pool_flow(dataclasses.replace(ol.get_material("316L"), viscosity=None), 100.0, 1.0, 100e-6)


# --- keyhole model, pore map, 3D models -----------------------------------------
def test_keyhole_model_reduces_to_conduction_and_deepens_with_power():
    from openlpbf.detailed import keyhole_track
    m = ol.get_material("316L")
    low = keyhole_track(m, 30.0, 1.0, 100e-6, 0.4, liquid_k_factor=1.0, max_cells=20_000)
    ref = ol.conduction_track(m, 30.0, 1.0, 100e-6, 0.4, max_cells=20_000)
    assert low.mode == "conduction" and low.cavity_depth == 0.0 and low.absorptivity == pytest.approx(0.4)
    assert low.pool.depth == pytest.approx(ref.depth, rel=0.05, abs=2e-6)
    mid = keyhole_track(m, 150.0, 0.8, 100e-6, 0.4, max_cells=20_000)
    high = keyhole_track(m, 250.0, 0.8, 100e-6, 0.4, max_cells=20_000)
    plain = keyhole_track(m, 250.0, 0.8, 100e-6, 0.4, multiple_reflections=False, max_cells=20_000)
    assert high.mode == "keyhole" and high.tier == "detailed/boiling-front-keyhole"
    assert 0 < mid.cavity_depth < high.cavity_depth < high.pool.depth
    assert high.absorptivity > 0.4 and plain.absorptivity == pytest.approx(0.4)        # reflections raise absorption
    assert plain.pool.depth < high.pool.depth
    assert high.cavity.any() and high.T[high.cavity].min() >= m.boiling_point - 5.0     # the cavity is at boiling
    costly = keyhole_track(m, 250.0, 0.8, 100e-6, 0.4, vapor_fraction=0.1, max_cells=20_000)
    assert costly.evaporated_power > 0 and costly.cavity_depth < high.cavity_depth      # vaporization costs depth
    assert high.evaporated_power == 0.0


def test_unmelted_fraction_agrees_with_the_tang_criterion():
    w, d, t = 120e-6, 60e-6, 40e-6
    limit = w * math.sqrt(1 - (t / d) ** 2)                        # hatch at which (h/W)^2 + (t/D)^2 = 1
    assert ol.unmelted_fraction(w, d, 0.97 * limit, t) == 0.0
    assert ol.unmelted_fraction(w, d, 1.05 * limit, t) > 0.0
    values = [ol.unmelted_fraction(w, d, h, t) for h in (100e-6, 130e-6, 160e-6, 240e-6)]
    assert values == sorted(values) and values[-1] < 1.0
    assert ol.unmelted_fraction(w, 30e-6, 60e-6, t) > 0.0          # pool shallower than the layer never joins up
    assert ol.unmelted_fraction(0.0, 0.0, 1e-4, t) == 1.0


def test_pore_map_and_3d_models():
    box = trimesh.creation.box(extents=(6.0, 6.0, 3.0))
    good = ol.Build("eos_m290", "316L", ol.ProcessParams(power=240.0, speed=1.0, hatch_spacing=90e-6, layer_thickness=40e-6)).from_mesh(box)
    bad = ol.Build("eos_m290", "316L", ol.ProcessParams(power=200.0, speed=1.0, hatch_spacing=130e-6, layer_thickness=40e-6)).from_mesh(box)
    pg, pb = good.pore_map(pitch=1e-3, seed=1), bad.pore_map(pitch=1e-3, seed=1, max_pores=3000)
    assert pg.relative_density > 0.999 and pb.relative_density < 0.98
    assert pb.grid.sum() == 108 and pb.porosity[~pb.grid].sum() == 0.0
    s = pb.summary()
    assert s["pores_drawn"]["lack_of_fusion"] == pytest.approx(3000, rel=0.1) and "assumed" in s["sources"]["keyhole"]
    lo, hi = pb.origin, pb.origin + np.array(pb.grid.shape) * pb.pitch
    assert ((pb.pores[:, :3] >= lo) & (pb.pores[:, :3] <= hi)).all() and (pb.pores[:, 3] > 0).all()
    skin = ol.viz3d.voxel_mesh(pb.grid, pb.porosity, pb.pitch, pb.origin)
    assert skin.is_watertight and skin.area == pytest.approx(2 * (36 + 18 + 18) * 1e-6, rel=1e-6)
    ball = np.fromfunction(lambda i, j, k: 10.0 - np.sqrt((i - 10) ** 2 + (j - 10) ** 2 + (k - 10) ** 2), (21, 21, 21))
    iso = ol.viz3d.isosurface(ball, 4.0, 1.0)                                          # sphere of radius 6
    assert iso.volume == pytest.approx(4 / 3 * math.pi * 6 ** 3, rel=0.03)
    assert ol.viz3d.isosurface(ball, 99.0, 1.0) is None
    assert len(ol.viz3d.pore_spheres(pb.pores, max_count=50).faces) == 50 * 80


# --- vapour pressure -------------------------------------------------------------
def test_vapor_pressure_reproduces_handbook_points_and_alloy_behaviour():
    from openlpbf import vapor
    assert np.allclose(vapor.element_pressure("Fe", [1728, 2346, 3132]), [1.0, 1e3, 1e5], rtol=1e-9)
    assert np.allclose(vapor.element_pressure("Ti", [1982, 3064, 3558]), [1.0, 1e4, 1e5], rtol=1e-9)
    assert vapor.element_latent_heat("Fe") == pytest.approx(6.35e6, rel=0.01)        # literature: about 6.1e6 to 6.3e6 J/kg
    x = vapor.mole_fractions("316L")
    assert sum(x.values()) == pytest.approx(1.0) and x["Fe"] > 0.6
    # volatile minor elements make the alloy boil below its base element
    assert vapor.boiling_temperature("316L") < 3132 and vapor.boiling_temperature("Ti-6Al-4V") < 3558
    assert float(vapor.vapor_pressure("316L", vapor.boiling_temperature("316L"))) == pytest.approx(101325.0, rel=1e-6)
    parts = vapor.partial_pressures("Ti-6Al-4V", 3300.0)
    assert parts["Al"] > parts["Ti"] > parts["V"]                                    # aluminium dominates the vapour
    assert float(vapor.recoil_pressure("316L", 3200.0)) == pytest.approx(0.54 * float(vapor.vapor_pressure("316L", 3200.0)))
    mass, heat = vapor.evaporation("316L", np.array([2500.0, 3200.0]))
    assert (np.diff(mass) > 0).all() and 5e6 < heat[1] / mass[1] < 7e6               # J per kg evaporated


# --- deforming-surface melt pool ---------------------------------------------------
def test_free_surface_solver_depression_grows_with_power():
    import dataclasses
    from openlpbf.detailed import melt_pool_free_surface
    m = ol.get_material("316L")
    low = melt_pool_free_surface(m, 40.0, 1.0, 100e-6, max_cells=20_000)
    mid = melt_pool_free_surface(m, 150.0, 1.0, 100e-6, max_cells=20_000)
    high = melt_pool_free_surface(m, 450.0, 0.6, 100e-6, max_cells=20_000)
    assert low.depression_depth < 2e-6 and not low.empty.any() and low.absorptivity == pytest.approx(0.30)
    assert low.depression_depth < mid.depression_depth < high.depression_depth
    assert high.tier == "detailed/recoil-depression-flow" and high.absorptivity > 0.30      # reflections in the depression
    assert high.depression_depth < high.pool.depth                                           # the surface stays inside the pool
    assert high.pool.depth > mid.pool.depth > low.pool.depth
    assert np.isfinite(high.T).all() and np.isfinite(high.u).all()
    assert (high.depression >= 0).all() and high.empty[:, :, 0].sum() > 0
    with pytest.raises(ValueError):
        melt_pool_free_surface(dataclasses.replace(m, name="unknown alloy"), 100.0, 1.0, 100e-6)


def test_flow_solver_c_backend_matches_numpy():
    from openlpbf.detailed import meltflow
    if meltflow._kernel() is None:
        pytest.skip("no C compiler")
    m = ol.get_material("316L")
    a = meltflow.melt_pool_flow(m, 150.0, 1.0, 100e-6, 0.3, max_cells=12_000, backend="python")
    b = meltflow.melt_pool_flow(m, 150.0, 1.0, 100e-6, 0.3, max_cells=12_000, backend="c")
    assert a.steps == b.steps and a.converged == b.converged
    assert b.pool.depth == pytest.approx(a.pool.depth, rel=1e-3)
    assert b.pool.width == pytest.approx(a.pool.width, rel=1e-3)
    assert b.peak_temperature == pytest.approx(a.peak_temperature, rel=1e-3)
    assert b.max_speed == pytest.approx(a.max_speed, rel=1e-2)
    with pytest.raises(ValueError):
        meltflow.melt_pool_flow(m, 150.0, 1.0, 100e-6, 0.3, backend="fortran")


def test_free_flow_solver_depression_and_temperature():
    from openlpbf.detailed import freeflow, meltflow
    if meltflow._compile("_freeflow_kernel.c") is None:
        pytest.skip("no C compiler")
    m = ol.get_material("316L")
    lo = freeflow.melt_pool_free_flow(m, 150.0, 1.0, 100e-6, preheat=299.0, dx=8e-6)
    hi = freeflow.melt_pool_free_flow(m, 300.0, 1.6, 100e-6, preheat=299.0, dx=8e-6)
    assert lo.tier == "detailed/dynamic-free-surface-flow"
    assert 0.0 < lo.depression_depth < hi.depression_depth < hi.pool.depth + 1e-9
    assert 20e-6 < lo.pool.depth < 45e-6 and 80e-6 < lo.pool.width < 130e-6          # measured 31 and 105 um
    assert hi.absorptivity > lo.absorptivity >= 0.29
    assert 2500.0 < lo.peak_temperature < 4500.0 and 2500.0 < hi.peak_temperature < 4500.0
    assert 0.0 <= hi.evaporated_power < 0.2 * hi.absorbed_power
    assert (hi.cell_type[:, :, 0] == 2).all() and hi.surface.shape == hi.surface_temperature.shape
    with pytest.raises(ValueError):
        freeflow.melt_pool_free_flow(ol.get_material("316L"), 150.0, 1.0, 100e-6, absorptivity=1.5)


def test_spatter_symbolic_regression_amount():
    from openlpbf import spatter as sp
    from openlpbf.meltpool.keyhole import melt_pool
    assert sp.spatter_volume_sr(400e-6, 150e-6, 80e-6) == pytest.approx(2.54e-13, rel=0.01)      # 2.54e5 um^3 from the published equation
    assert sp.spatter_volume_sr(1e-6, 1e-6, 1e-6) == 0.0                                        # negative values are returned as zero
    m = ol.get_material("316L")
    small, big = melt_pool(m, 150.0, 1.0, 100e-6), melt_pool(m, 300.0, 0.4, 100e-6)
    a, b = sp.SpatterModel.from_symbolic_regression(small), sp.SpatterModel.from_symbolic_regression(big)
    assert b.rate(0.0) > a.rate(0.0) > 0.0 and a.rate(0.0) == a.rate(10.0)
    assert sp.SpatterModel.from_symbolic_regression(big, efficiency=0.4).rate(0.0) == pytest.approx(2.0 * b.rate(0.0))
    assert "2501.08922" in b.source
    with pytest.raises(ValueError):
        sp.SpatterModel.from_symbolic_regression(big, efficiency=0.0)


def test_spatter_lumped_capacitance_cooling():
    from openlpbf import spatter as sp
    from openlpbf.chamber import GASES

    class Still:
        gas = GASES["argon"]

        def velocity(self, p):
            return np.zeros((len(p), 3))
    m = ol.get_material("316L")
    rho, cp = m.near_melting().density, m.near_melting().specific_heat
    d = 30e-6
    ej = sp.Ejecta(np.array([[0.0, 0.0, 1.0]]), np.zeros((1, 3)), np.array([d]), np.array([1500.0]))
    rec = []
    out = sp.transport(ej, Still(), rho, material=m, emissivity=0.0, t_max=6e-3, dt=1e-5, record=rec, record_every=1)
    tau = rho * cp * d * d / (12.0 * GASES["argon"].conductivity)            # conduction limit, Nusselt number 2
    t = np.array([r[0] for r in rec]); T = np.array([r[3][0] for r in rec])
    exact = 300.0 + 1200.0 * np.exp(-5e-3 / tau)
    assert np.interp(5e-3, t, T) == pytest.approx(exact, rel=0.02) and np.interp(5e-3, t, T) < exact   # motion only adds cooling
    assert out.biot_max < 0.01
    # a liquid particle releases its latent heat at the melting point; large particles land hotter than small ones
    ej = sp.Ejecta(np.array([[0.0, 0.0, 0.05]] * 2), np.zeros((2, 3)), np.array([20e-6, 200e-6]), np.array([3000.0, 3000.0]))
    out = sp.transport(ej, Still(), rho, material=m)
    assert out.landed.all() and out.temperature[1] > out.temperature[0] >= 299.0
    assert out.solid_fraction[0] == 1.0 and 0.0 <= out.solid_fraction[1] <= 1.0
    plain = sp.transport(sp.Ejecta(ej.position, ej.velocity, ej.diameter), Still(), rho)
    assert plain.temperature is None and np.allclose(plain.flight_time, out.flight_time)


def test_spatter_measured_m290_distributions_and_wall_jet():
    from openlpbf import spatter as sp
    from openlpbf.detailed import WallJetFlow, solve_channel
    from openlpbf.meltpool.keyhole import melt_pool
    pool = melt_pool(ol.get_material("IN718"), 300.0, 0.25, 72e-6)
    model = sp.SpatterModel.measured_m290(pool, efficiency=0.01, agglomerate_drag=10.0)
    assert "O'Brien" in model.source and model.isotropic
    rng = np.random.default_rng(0)
    ej = sp.eject(model, np.array([[0.0, 0.0]]), np.array([[40.0, 0.0]]), 0.0, rng)
    d = ej.diameter * 1e6
    assert len(ej) > 20_000
    assert np.mean(d > 63.0) == pytest.approx(0.039, abs=0.005)                    # 11,332 of 292,167 captured particles
    order = np.argsort(d); area = np.cumsum(d[order] ** 2); area /= area[-1]
    assert d[order][np.searchsorted(area, 0.5)] == pytest.approx(45.0, rel=0.05)   # area-weighted median reported as 45.0 um
    speed = np.linalg.norm(ej.velocity, axis=1)
    assert speed.min() >= 0.32 and speed.max() <= 2.21 and speed[d > 114.0].max() <= 1.26
    assert ej.velocity[:, 2].min() >= 0.0 and abs(np.mean(ej.velocity[:, 0])) < 0.05     # all upward, no preferred heading
    assert set(np.unique(ej.drag_factor)) == {1.0, 10.0} and (ej.drag_factor[d <= 100.0] == 1.0).all()
    flow = solve_channel(0.4, 0.2, 1.0, 50.0, nx=41, nz=21)
    jet = WallJetFlow(flow, 3.0)
    p = np.array([[0.0, 0.0, 0.003], [0.0, 0.0, 0.0005], [0.0, 0.0, 0.2]])
    along = jet.velocity(p)[:, :2] @ np.array(flow.direction)
    assert along[0] == pytest.approx(3.0, rel=1e-6) and 0.0 < along[1] < along[0]
    assert np.allclose(jet.velocity(p[2:]), flow.velocity(p[2:]))                 # untouched above the jet
    with pytest.raises(ValueError):
        WallJetFlow(flow, -1.0)


def test_spatter_eject_min_diameter_samples_only_the_tail():
    from openlpbf import spatter as sp
    from openlpbf.meltpool.keyhole import melt_pool
    pool = melt_pool(ol.get_material("316L"), 300.0, 1.0, 80e-6)
    model = sp.SpatterModel.measured_m290(pool, efficiency=0.05)
    s, e = np.array([[0.0, 0.0], [0.0, 1e-4]]), np.array([[20.0, 0.0], [20.0, 1e-4]])
    full = sp.eject(model, s, e, 0.0, np.random.default_rng(1))
    tail = sp.eject(model, s, e, 0.0, np.random.default_rng(2), min_diameter=88e-6)
    n_full = int((full.diameter > 88e-6).sum())
    assert tail.diameter.min() >= 88e-6 and len(tail) < 0.05 * len(full)
    assert len(tail) == pytest.approx(n_full, abs=5 * n_full ** 0.5)                 # same expected count as the full draw
    assert np.median(tail.diameter) == pytest.approx(np.median(full.diameter[full.diameter > 88e-6]), rel=0.05)
    assert set(np.unique(tail.vector_index)) <= {0, 1} and (tail.along >= 0).all() and (tail.along <= 1).all()


def test_microstructure_solidification_conditions():
    from openlpbf.microstructure import solidification, SolidificationAlloy
    s = solidification("IN625", 195.0, 0.8, 100e-6)
    assert s.tier.startswith("fast/") and len(s.depth) == len(s.gradient) == len(s.rate)
    assert s.rate.max() == pytest.approx(0.8, rel=0.02) and s.rate.min() < 0.5 * s.rate.max()     # R = V at the tail, small at the bottom
    assert np.allclose(s.cooling_rate, s.gradient * s.rate)
    assert 1e5 < s.solid_cooling_rate < 1e7 and 0.5 < s.spacing_kf.min() * 1e6 < s.spacing_kf.max() * 1e6 < 3.0
    fast = solidification("IN625", 195.0, 1.2, 100e-6)
    assert fast.solid_cooling_rate > s.solid_cooling_rate and fast.spacing_kf.mean() < s.spacing_kf.mean()
    # Rosenthal limit on the centre line: dT/dx = 2 pi k (T - T0)^2 / q, so the mean rate between two temperatures is known
    m = ol.get_material("IN625").near_melting(); q = m.absorptivity * 195.0
    x = lambda T: q / (2 * np.pi * m.conductivity * (T - 293.0))
    assert s.solid_cooling_rate == pytest.approx(0.8 * (1563.0 - 1273.0) / (x(1273.0) - x(1563.0)), rel=0.05)
    ti = solidification("Ti-6Al-4V", 280.0, 1.2, 100e-6)
    assert ti.martensite is True and ti.spacing_kf is None and ti.spacing_law is None
    steel = solidification("316L", 300.0, 1.0, 100e-6)
    assert steel.spacing_law.mean() * 1e6 == pytest.approx(80.0 * steel.cooling_rate.mean() ** -0.33, rel=0.05)
    with pytest.raises(ValueError):
        solidification("316L", 5.0, 3.0, 100e-6)


def test_distortion_reports_stress_in_equilibrium():
    from openlpbf.part.mechanics import InherentStrain, simulate_distortion
    grid = np.ones((12, 4, 6), bool)
    r = simulate_distortion(grid, 1e-3, ol.get_material("IN625"), InherentStrain(-0.002, -0.002, 0.0), release=None)
    assert r.stress.shape == (grid.sum(), 6) and len(r.elements) == grid.sum()
    sx = np.array([r.stress[r.elements[:, 2] == k, 0].mean() for k in range(6)])
    assert sx[-1] > 0 and sx[-1] < 0.002 * 208e9 / (1 - 0.28) * 1.05          # tensile at the top, bounded by the fully constrained value
    assert sx[0] > sx[-1] * 0.2 and np.isfinite(r.stress).all()


def test_pore_calibration_changes_only_what_it_says():
    from openlpbf.pores import PoreCalibration, TI64_LUO2023
    m = ol.get_material("Ti-6Al-4V")
    base = PoreCalibration().porosity(m, 150.0, 1.6, 100e-6, 100e-6, 40e-6)
    half = PoreCalibration(lof_fill=0.5).porosity(m, 150.0, 1.6, 100e-6, 100e-6, 40e-6)
    assert base[0] > 0.05 and half[0] == pytest.approx(0.5 * base[0]) and half[1] == base[1]
    hot = PoreCalibration(absorptivity_factor=1.3).porosity(m, 150.0, 1.6, 100e-6, 100e-6, 40e-6)
    assert hot[2].width > base[2].width and hot[0] < base[0]
    slow, fast = (TI64_LUO2023.porosity(m, 275.0, v, 80e-6, 82e-6, 60e-6)[1] for v in (0.6, 1.2))
    assert slow > 5 * fast > 0                                      # the fitted keyhole law falls steeply with speed
    nominal = TI64_LUO2023.porosity(m, 280.0, 1.2, 100e-6, 140e-6, 30e-6)
    assert nominal[0] + nominal[1] < 0.005                         # the vendor set comes out dense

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

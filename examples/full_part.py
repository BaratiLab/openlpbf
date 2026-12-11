"""A whole part through every model: slicing, powder layer, melt pool, spatter in the chamber, heat build-up,
distortion and pores, with one build record at the end.

L-bracket (24 x 10 x 4 mm foot, 4 x 10 x 8 mm upright), 316L, 300 W, 1.0 m/s, 100 um hatch, 40 um layers, EOS M290-size machine.
Run:  python examples/full_part.py OUT_DIR        (about ten minutes on two cores; needs a C compiler)

How the models are linked:
  melt pool (moving free-surface solver)  ->  lack-of-fusion check with the solved width and depth
                                          ->  spatter volume (symbolic regression) -> ejection rate
                                          ->  ejection temperature (liquid surface temperature)
  spatter flight in the chamber flow      ->  particles landing on the next layer; those wider than the pool is deep
                                              cannot be remelted and are counted as flaw sites -> pore map
  layer-lumped thermal history            ->  local preheat -> pore map
Every number is labelled with its tier in the record, and what has not been validated is listed there.
"""
import json, pickle, sys, time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import trimesh

import openlpbf as ol
from openlpbf import spatter as sp
from openlpbf.detailed import WallJetFlow, melt_pool_free_flow, solve_chamber
from openlpbf.pores import unmelted_fraction

out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
POWER, SPEED, HATCH, LAYER, PITCH = 300.0, 1.0, 100e-6, 40e-6, 0.5e-3
EFFICIENCY, BED_SPEED, AGGLOMERATE_DRAG = 0.71, 3.0, 10.0          # carried over from the nickel-alloy calibration
CENSUS_EVERY, CENSUS_SAMPLE, FEATURED, FEATURE_SAMPLE = 10, 8, (20, 110, 250), 4
t_all = time.time()

# 1. part, slicing, scan paths
foot = trimesh.creation.box(extents=(24, 10, 4)); foot.apply_translation((12, 5, 2))
upright = trimesh.creation.box(extents=(4, 10, 8)); upright.apply_translation((2, 5, 8))
mesh = trimesh.util.concatenate([foot, upright])
params = ol.ProcessParams(power=POWER, speed=SPEED, hatch_spacing=HATCH, layer_thickness=LAYER)
build = ol.Build("eos_m290", "316L", params).from_mesh(mesh)
m, machine = build.material, build.machine
record = build.full_record(pitch=PITCH, seed=1, spatter_layers=1)       # fast tiers; several entries are replaced below
grid, origin = build._voxels(PITCH)
print(f"1 slicing: {len(build.layers)} layers, {record['scan_length']:.0f} m of track, build time {record['build_time'] / 3600:.2f} h", flush=True)

# 2. powder layer
patch = ol.spread_patch_3d(ol.PowderSpec(), ol.Recoater(speed=0.1), gap=90e-6, length=0.5e-3, width=0.2e-3, seed=1)
record["powder"] = dict(packing_fraction=patch.packing_fraction, coverage=patch.coverage, mean_height=patch.mean_height, roughness=patch.roughness,
                        gap=90e-6, recoater_speed=0.1, tier=patch.tier)
print(f"2 powder layer: packing {patch.packing_fraction:.2f}, coverage {patch.coverage:.2f}, mean height {patch.mean_height * 1e6:.0f} um", flush=True)

# 3. melt pool
fp = melt_pool_free_flow(m, POWER, SPEED, machine.beam_diameter, dx=8e-6, frame_interval=8e-6)
late = fp.frames[len(fp.frames) // 2:]
liquid_T = np.concatenate([f["surface_temperature"][f["surface_temperature"] > m.melting_point] for f in late])
unmelted = unmelted_fraction(fp.pool.width, fp.pool.depth, HATCH, LAYER)
record["melt_pool_detailed"] = dict(depth=fp.pool.depth, width=fp.pool.width, length=fp.pool.length, depression=fp.depression_depth,
                                    absorptivity=fp.absorptivity, peak_temperature=fp.peak_temperature, liquid_surface_temperature=float(liquid_T.mean()),
                                    unmelted_fraction=unmelted, overlap_depth_ratio=fp.pool.depth / LAYER, overlap_width_ratio=fp.pool.width / HATCH, tier=fp.tier)
pickle.dump(dict(dx=fp.dx, x=fp.x, z=fp.z, frames=fp.frames, depth=fp.pool.depth, width=fp.pool.width, length=fp.pool.length, A=fp.absorptivity,
                 peak=fp.peak_temperature, depression=fp.depression_depth, melting=m.melting_point), open(out / "pool.pkl", "wb"))
print(f"3 melt pool: depth {fp.pool.depth * 1e6:.0f} um, width {fp.pool.width * 1e6:.0f} um, length {fp.pool.length * 1e6:.0f} um; depth/layer "
      f"{fp.pool.depth / LAYER:.1f}, width/hatch {fp.pool.width / HATCH:.1f}, unmelted fraction {unmelted:.3f}", flush=True)

# 4. spatter in the chamber
volume = sp.spatter_volume_sr(fp.pool.length, fp.pool.width, fp.pool.depth)
kw = dict(agglomerate_drag=AGGLOMERATE_DRAG, temperature_mean=float(liquid_T.mean()), temperature_std=float(liquid_T.std()))
full = sp.SpatterModel.measured_m290(fp.pool, EFFICIENCY, **kw)
flow = WallJetFlow(solve_chamber(length=0.6, height=0.5, inlet=(0.023, 0.067), outlet=(0.02, 0.09), speed=2.0), BED_SPEED)
CX, CY = 0.012, 0.005                                              # part centre; the part's long side lies across the gas flow
to_chamber = lambda xy: np.column_stack([xy[:, 1] - CY, xy[:, 0] - CX])      # part (x, y) -> chamber (along the flow, across)
bounds = (-0.125, 0.125, -0.125, 0.125); rho = m.near_melting().density
zk = lambda layer: min(int((layer.z - 0.5 * LAYER) / PITCH), grid.shape[2] - 1)

def vectors(layer):
    s = np.array([v.start for v in layer.vectors]); e = np.array([v.end for v in layer.vectors])
    return to_chamber(s), to_chamber(e), np.array([v.length for v in layer.vectors])

def on_next_layer(land_xy, layer_index):
    """does a landing point (chamber coordinates) lie on the part area that the following layer will melt?"""
    nxt = build.layers[min(layer_index + 1, len(build.layers) - 1)]
    px, py = land_xy[:, 1] + CX, land_xy[:, 0] + CY
    i, j = np.floor((px - origin[0]) / PITCH).astype(int), np.floor((py - origin[1]) / PITCH).astype(int)
    ok = (i >= 0) & (i < grid.shape[0]) & (j >= 0) & (j < grid.shape[1])
    res = np.zeros(len(px), bool); res[ok] = grid[i[ok], j[ok], zk(nxt)]
    return res

def fly(ej, record_to=None):
    return sp.transport(ej, flow, rho, plate_bounds=bounds, material=m, dt=2e-4, t_max=2.5, record=record_to, record_every=10)

rng = np.random.default_rng(2)
# 4a. census: every size, every CENSUS_EVERY-th layer, one particle in CENSUS_SAMPLE
census = sp.SpatterModel.measured_m290(fp.pool, EFFICIENCY / CENSUS_SAMPLE, **kw); parts, lay = [], []
for layer in build.layers[::CENSUS_EVERY]:
    s, e, _ = vectors(layer); ej = sp.eject(census, s, e, 0.0, rng); parts.append(ej); lay.append(np.full(len(ej), layer.index))
cat = lambda key: np.concatenate([getattr(p, key) for p in parts])
ej = sp.Ejecta(cat("position"), cat("velocity"), cat("diameter"), cat("temperature"), cat("drag_factor")); lay = np.concatenate(lay)
la = fly(ej)
d = la.diameter; onp = la.landed & on_next_layer(la.position, 0) if False else la.landed & np.array([False] * len(d))
for k in np.unique(lay):
    sel = lay == k; onp[sel] = la.landed[sel] & on_next_layer(la.position[sel], int(k))
zmax = la.max_height
weight = CENSUS_EVERY * CENSUS_SAMPLE
state = np.where(la.solid_fraction >= 1, 0, np.where(la.solid_fraction <= 0, 2, 1))
track = record["scan_length"]
record["spatter"] = dict(
    spatter_volume=volume, particles_per_metre=full.rate(0.0), particles_in_build=full.rate(0.0) * track, ejection_temperature=float(liquid_T.mean()),
    fraction_on_plate=float(la.on_plate.mean()), fraction_on_next_layer=float(onp.mean()), particles_on_part=float(onp.sum() * weight),
    state_at_landing=dict(solid=float(np.mean(state == 0)), partly_solid=float(np.mean(state == 1)), molten=float(np.mean(state == 2))),
    on_part_not_solid=float((onp & (state > 0)).sum() * weight), median_travel=float(np.median(np.hypot(*(la.position - ej.position[:, :2]).T))),
    peak_height=dict(median=float(np.median(zmax)), p95=float(np.percentile(zmax, 95)), highest=float(zmax.max())),
    landing_temperature_median=float(np.median(la.temperature)), biot_max=la.biot_max, layers_simulated=int(len(np.unique(lay))),
    model=full.source, gas_flow=flow.tier, tier=la.tier)
print(f"4a spatter census: {full.rate(0.0) * track:,.0f} particles in the build; on the plate {la.on_plate.mean():.0%}, on the next layer {onp.mean():.2%} "
      f"({onp.sum() * weight:,.0f}); solid/partly/molten {np.mean(state == 0):.1%}/{np.mean(state == 1):.1%}/{np.mean(state == 2):.1%}", flush=True)
# 4b. every particle too large to remelt, for every layer: these are the flaw sites
S, E, L, I = [], [], [], []
for layer in build.layers:
    s, e, _ = vectors(layer); S.append(s); E.append(e); I.append(np.full(len(s), layer.index))
S, E, I = np.vstack(S), np.vstack(E), np.concatenate(I)
big = sp.eject(full, S, E, 0.0, rng, min_diameter=fp.pool.depth)
lb = fly(big); big_layer = I[big.vector_index]; hit = np.zeros(len(big), bool)
for k in np.unique(big_layer):
    sel = big_layer == k; hit[sel] = lb.landed[sel] & on_next_layer(lb.position[sel], int(k))
sites = np.column_stack([lb.position[hit, 1] + CX, lb.position[hit, 0] + CY, lb.diameter[hit], big_layer[hit] + 1])
record["spatter"].update(oversize_diameter=fp.pool.depth, oversize_ejected=int(len(big)), flaw_sites=int(hit.sum()),
                         flaw_sites_not_solid=int((hit & (lb.solid_fraction < 1)).sum()))
print(f"4b particles wider than the pool is deep ({fp.pool.depth * 1e6:.0f} um): {len(big):,} ejected, {hit.sum():,} land on the next layer", flush=True)
# 4c. three featured layers in full detail for the film
feat = {}
for k in FEATURED:
    layer = build.layers[k]; s, e, ln = vectors(layer)
    f_ej = sp.eject(sp.SpatterModel.measured_m290(fp.pool, EFFICIENCY / FEATURE_SAMPLE, **kw), s, e, 0.0, rng)
    start_t = np.concatenate([[0.0], np.cumsum(ln / SPEED)[:-1]]); rec = []
    f_la = fly(f_ej, rec)
    feat[k] = dict(starts=s, ends=e, vector_time=start_t, duration=float((ln / SPEED).sum()), launch=start_t[f_ej.vector_index] + f_ej.along * ln[f_ej.vector_index] / SPEED,
                   start=f_ej.position, t=np.array([q[0] for q in rec]), pos=np.array([q[1] for q in rec], np.float32), T=np.array([q[3] for q in rec], np.float32),
                   d=f_la.diameter, land=f_la.position, tland=f_la.flight_time, Tland=f_la.temperature, fs=f_la.solid_fraction, on=f_la.on_plate,
                   on_part=f_la.landed & on_next_layer(f_la.position, k), z=layer.z, sample=FEATURE_SAMPLE)
print("4c featured layers simulated:", {k: len(v["d"]) for k, v in feat.items()}, flush=True)

# 5-7. heat build-up, distortion, pores
thermal = build.thermal(pitch=PITCH)
dist = build.distortion(pitch=PITCH)
pores = build.pore_map(pitch=PITCH, thermal=thermal, spatter=SimpleNamespace(sites=sites))
summary = pores.summary()
record["pores"] = dict(summary, spatter_sites=int(len(sites)), tier=pores.tier, sources=pores.sources)
record["validation_status"].update({
    "melt_pool_detailed": "one numerical parameter fitted to four measured 316L tracks (Myers et al. 2023), two held out; this is one of the fitted conditions",
    "spatter": "amount, sizes and transport calibrated to one nickel-alloy experiment (O'Brien et al. 2026); carried over to 316L without validation",
    "powder": "packing compared with one published DEM benchmark; layer height unresolved", "pores": "not compared with CT or density measurements"})
record["tiers"].update({"melt_pool_detailed": fp.tier, "powder": patch.tier, "pores": pores.tier, "spatter": la.tier, "gas_flow": flow.tier})
record["seconds"] = time.time() - t_all
(out / "record.json").write_text(json.dumps(record, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else float(o)))
print(f"5 thermal: hottest interlayer temperature {np.nanmax(thermal.interlayer_temperature):.0f} K (plate 353 K)")
print(f"6 distortion: {dist.max_displacement() * 1e6:.0f} um on the plate, {dist.max_displacement(released=True) * 1e6:.0f} um after release; "
      f"voxel layers at recoater risk {len(dist.recoater_risk(LAYER))}")
print(f"7 pores: relative density {pores.relative_density:.4%}; {summary}")
np.savez_compressed(out / "part.npz", grid=grid, origin=np.asarray(origin), pitch=PITCH, interlayer=thermal.cell_interlayer, layer_T=thermal.interlayer_temperature,
                    peak_T=thermal.peak_layer_temperature, displacement=dist.displacement, released=dist.released, active=dist.active_nodes,
                    nodes=dist.nodes(), porosity=pores.porosity, pores=pores.pores, sites=sites, census_land=la.position, census_state=state,
                    census_on_part=onp, census_d=la.diameter, census_zmax=zmax, census_layer=lay, weight=weight, cx=CX, cy=CY,
                    volume=volume, rate=full.rate(0.0), t_eject=float(liquid_T.mean()), n_layers=len(build.layers), layer=LAYER,
                    layer_track=np.array([l.scan_length for l in build.layers]), bed_speed=BED_SPEED,
                    gx=flow.flow.x, gz=flow.flow.z, gu=flow.flow.u, gw=flow.flow.w)
pickle.dump(feat, open(out / "featured.pkl", "wb"))
print(f"done in {time.time() - t_all:.0f} s")

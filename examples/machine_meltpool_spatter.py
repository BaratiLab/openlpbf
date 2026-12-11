"""Three scales in one chain: melt pool (moving free-surface solver) -> spatter amount (symbolic regression) -> flight,
cooling and landing in the gas flow of an EOS M290-size chamber.

316L, 300 W, 1.0 m/s, 100 um beam, one 20 x 20 mm layer. Run:  python examples/machine_meltpool_spatter.py out_dir
Writes out_dir/chain.npz (spatter), out_dir/pool.pkl (melt-pool snapshots) and prints the numbers that link the scales.

Links: the solver's pool length, width and depth feed the spatter-volume equation; its liquid surface temperature sets the
ejection temperature. Carried over from the nickel-alloy calibration (scripts/calibrate_spatter_m290.py), and therefore not
validated for 316L at this condition: ejection efficiency 0.71, size, speed and angle distributions, wall-jet speed 3 m/s,
agglomerate drag 10. Chamber geometry follows the package's machine model: gas flows from the back wall to the door.
"""
import pickle, sys
from pathlib import Path
import numpy as np

import openlpbf as ol
from openlpbf import spatter as sp
from openlpbf.detailed import WallJetFlow, melt_pool_free_flow, solve_chamber

out = Path(sys.argv[1]); out.mkdir(exist_ok=True)
POWER, SPEED, BEAM, HATCH, SIDE, PLATE, SAMPLE = 300.0, 1.0, 100e-6, 100e-6, 20e-3, 0.125, 8
EFFICIENCY, BED_SPEED, AGGLOMERATE_DRAG = 0.71, 3.0, 10.0
m = ol.get_material("316L")

# 1. melt pool
r = melt_pool_free_flow(m, POWER, SPEED, BEAM, dx=8e-6, frame_interval=8e-6)
late = r.frames[len(r.frames) // 2:]
liquid_T = np.concatenate([f["surface_temperature"][f["surface_temperature"] > m.melting_point] for f in late])
t_mean, t_std = float(liquid_T.mean()), float(liquid_T.std())
print(f"melt pool: depth {r.pool.depth * 1e6:.0f} um, width {r.pool.width * 1e6:.0f} um, length {r.pool.length * 1e6:.0f} um, depression "
      f"{r.depression_depth * 1e6:.0f} um, absorbed {r.absorptivity:.2f}, peak {r.peak_temperature:.0f} K; liquid surface {t_mean:.0f} +/- {t_std:.0f} K")
pickle.dump(dict(dx=r.dx, x=r.x, z=r.z, frames=r.frames, depth=r.pool.depth, width=r.pool.width, length=r.pool.length, A=r.absorptivity,
                 peak=r.peak_temperature, depression=r.depression_depth, melting=m.melting_point), open(out / "pool.pkl", "wb"))

# 2. spatter amount from the pool
volume = sp.spatter_volume_sr(r.pool.length, r.pool.width, r.pool.depth)
full = sp.SpatterModel.measured_m290(r.pool, efficiency=EFFICIENCY)
model = sp.SpatterModel.measured_m290(r.pool, efficiency=EFFICIENCY / SAMPLE, agglomerate_drag=AGGLOMERATE_DRAG, temperature_mean=t_mean, temperature_std=t_std)
print(f"spatter volume from the pool {volume * 1e18:.3g} um^3 -> {full.rate(0):,.0f} particles per metre of track")

# 3. one layer in the chamber
PART_X = 0.0                                                         # part at the plate centre; gas flows toward -x (toward the door)
xs = PART_X + np.arange(-SIDE / 2 + HATCH / 2, SIDE / 2, HATCH); up = np.arange(len(xs)) % 2 == 0
starts = np.column_stack([xs, np.where(up, -SIDE / 2, SIDE / 2)]); ends = np.column_stack([xs, np.where(up, SIDE / 2, -SIDE / 2)])
rng = np.random.default_rng(5)
ej = sp.eject(model, starts, ends, 0.0, rng)
idx = np.clip(np.round((ej.position[:, 0] - xs[0]) / HATCH).astype(int), 0, len(xs) - 1)
launch = (idx * SIDE + np.where(up[idx], ej.position[:, 1] + SIDE / 2, SIDE / 2 - ej.position[:, 1])) / SPEED
solved = solve_chamber(length=0.6, height=0.5, inlet=(0.023, 0.067), outlet=(0.02, 0.09), speed=2.0)
rec = []
land = sp.transport(ej, WallJetFlow(solved, BED_SPEED), m.near_melting().density, plate_bounds=(-PLATE, PLATE, -PLATE, PLATE), material=m,
                    dt=2e-4, t_max=2.5, record=rec, record_every=10)
ok, on, T, fs, d = land.landed, land.on_plate, land.temperature, land.solid_fraction, land.diameter * 1e6
dx, dy = land.position[:, 0] * 1e3, land.position[:, 1] * 1e3
part = ok & (np.abs(dx) <= SIDE * 500) & (np.abs(dy) <= SIDE * 500)
print(f"layer: {len(xs) * SIDE:.1f} m of track, {len(ej) * SAMPLE:,} particles ({len(ej):,} simulated); on the plate {on.mean():.1%}, back on the part {part.mean():.2%}")
print(f"median travel {np.median(np.hypot(dx, dy)[ok]):.0f} mm, flight {np.median(land.flight_time[ok]) * 1e3:.0f} ms; landing temperature median "
      f"{np.median(T[ok]):.0f} K; at least partly liquid at landing {np.mean(fs[ok] < 1):.2%} (of those above 100 um: {np.mean(fs[ok & (d > 100)] < 1):.0%})")
np.savez_compressed(out / "chain.npz", t=np.array([q[0] for q in rec]), pos=np.array([q[1] for q in rec], np.float32), T=np.array([q[3] for q in rec], np.float32),
                    launch=launch, d=land.diameter, land=land.position, tland=land.flight_time, Tland=T, fs=fs, on=on, ok=ok, part=part, start=ej.position,
                    x=solved.x, z=solved.z, u=solved.u, w=solved.w, sample=SAMPLE, bed_speed=BED_SPEED, rate=full.rate(0), volume=volume,
                    t_eject=t_mean, side=SIDE)

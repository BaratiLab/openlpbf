"""One layer of spatter in an EOS M290-size chamber with the calibrated model: amount, flight, cooling, landing.

Nickel alloy coupon 25 x 10 mm, 300 W, 250 mm/s, as in O'Brien et al. (Additive Manufacturing 127, 2026, 105303).
Settings come from scripts/calibrate_spatter_m290.py. Run:  python examples/spatter_m290_3d.py [fig.png] [run.npz]
"""
import math, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import openlpbf as ol
from openlpbf import spatter as sp
from openlpbf.detailed import WallJetFlow, solve_chamber
from openlpbf.meltpool.keyhole import melt_pool

POWER, SPEED, BEAM, HATCH, PART, PLATE = 300.0, 0.25, 72e-6, 0.11e-3, (10e-3, 25e-3), 0.125
EFFICIENCY, BED_SPEED, AGGLOMERATE_DRAG, SAMPLE = 0.71, 3.0, 10.0, 15      # fitted; one particle in SAMPLE is simulated
PART_X = PLATE - 0.100
MEASURED = {"all sizes": [0.0055, 0.0070, 0.0068, 0.0075, 0.0115], "above 63 um": [0.0050, 0.0060, 0.0065, 0.0105, 0.0102]}   # 25 to 150 mm, per mm

m = ol.get_material("IN718")                     # stands in for alloy 625
pool = melt_pool(m, POWER, SPEED, BEAM)
full = sp.SpatterModel.measured_m290(pool, efficiency=EFFICIENCY)
# ejection temperature: every particle is taken to leave molten, so landing temperatures are upper bounds; much of the
# real spatter in the powder size range is powder that was blown away without melting
model = sp.SpatterModel.measured_m290(pool, efficiency=EFFICIENCY / SAMPLE, agglomerate_drag=AGGLOMERATE_DRAG,
                                      temperature_mean=3000.0, temperature_std=300.0)
xs = PART_X + np.arange(-PART[0] / 2 + HATCH / 2, PART[0] / 2, HATCH); up = np.arange(len(xs)) % 2 == 0
starts = np.column_stack([xs, np.where(up, -PART[1] / 2, PART[1] / 2)]); ends = np.column_stack([xs, np.where(up, PART[1] / 2, -PART[1] / 2)])
rng = np.random.default_rng(3)
ej = sp.eject(model, starts, ends, 0.0, rng)
idx = np.clip(np.round((ej.position[:, 0] - xs[0]) / HATCH).astype(int), 0, len(xs) - 1)
along = np.where(up[idx], ej.position[:, 1] + PART[1] / 2, PART[1] / 2 - ej.position[:, 1])
launch = (idx * PART[1] + along) / SPEED
solved = solve_chamber(length=0.5, height=0.4, inlet=(0.005, 0.035), outlet=(0.005, 0.06), speed=2.0)
flow = WallJetFlow(solved, BED_SPEED)
rec = []
land = sp.transport(ej, flow, m.near_melting().density, plate_bounds=(-PLATE, PLATE, -PLATE, PLATE), material=m, dt=2e-4, t_max=2.5,
                    record=rec, record_every=10)
ok, on, T, fs, d = land.landed, land.on_plate, land.temperature, land.solid_fraction, land.diameter * 1e6
dx, dy = (land.position[:, 0] - PART_X) * 1e3, land.position[:, 1] * 1e3
part = ok & (np.abs(dx) <= PART[0] * 500) & (np.abs(dy) <= PART[1] * 500)
r = np.hypot(dx, dy)
print(f"melt pool (fast tier, IN718): {pool.length * 1e6:.0f} x {pool.width * 1e6:.0f} x {pool.depth * 1e6:.0f} um; symbolic-regression spatter volume "
      f"{sp.spatter_volume_sr(pool.length, pool.width, pool.depth) * 1e18:.3g} um^3")
print(f"rate {full.rate(0):,.0f} particles per metre of track at efficiency {EFFICIENCY}; {len(ej) * SAMPLE:,} particles in the layer ({len(ej):,} simulated)")
print(f"landed {ok.mean():.1%}; on the plate {on.mean():.1%}; back on the part {part.mean():.2%}; within 150 mm of the part {np.mean(ok & (r <= 150)):.1%}")
print(f"downstream of the part {np.mean(ok & (dx < -5)):.1%}, upstream {np.mean(ok & (dx > 5)):.2%}, more than 25 mm to the side {np.mean(ok & (np.abs(dy) > 25)):.1%} "
      f"(farthest to the side {np.percentile(np.abs(dy[ok]), 99.9):.0f} mm)")
print(f"median travel {np.median(r[ok]):.0f} mm, flight time {np.median(land.flight_time[ok]) * 1e3:.0f} ms")
print(f"if every particle left molten at 3000 K: landing temperature median {np.median(T[ok]):.0f} K, 90th percentile {np.percentile(T[ok], 90):.0f} K; "
      f"at least partly liquid at landing {np.mean(fs[ok] < 1):.2%} of all, {np.mean(fs[ok & (d > 63)] < 1):.1%} of those above 63 um")
for lo, hi in ((3, 30), (30, 63), (63, 100), (100, 330)):
    s = ok & (d >= lo) & (d < hi)
    print(f"  {lo}-{hi} um: {s.mean():.1%} of particles, median travel {np.median(r[s]):.0f} mm, on plate {on[s].mean():.0%}, landing T {np.median(T[s]):.0f} K, "
          f"partly liquid {np.mean(fs[s] < 1):.1%}")
print(f"largest Biot number {land.biot_max:.1e}")
if len(sys.argv) > 2:
    np.savez_compressed(sys.argv[2], t=np.array([q[0] for q in rec]), pos=np.array([q[1] for q in rec], np.float32), T=np.array([q[3] for q in rec], np.float32),
                        launch=launch, d=land.diameter, land=land.position, tland=land.flight_time, Tland=T, fs=fs, on=on, ok=ok, part=part,
                        start=ej.position, x=solved.x, z=solved.z, u=solved.u, w=solved.w, sample=SAMPLE, part_x=PART_X, bed_speed=BED_SPEED)

fig, ax = plt.subplots(1, 3, figsize=(15, 4.6), dpi=140)
a = ax[0]
h, xe, ye = np.histogram2d(land.position[ok, 0] * 1e3, land.position[ok, 1] * 1e3, bins=[100, 100], range=[[-PLATE * 1e3, PLATE * 1e3]] * 2)
im = a.pcolormesh(ye, xe, h * SAMPLE / 6.25, cmap="turbo", vmax=np.percentile(h * SAMPLE / 6.25, 99.7))
a.add_patch(plt.Rectangle((-PART[1] * 500, (PART_X - PART[0] / 2) * 1e3), PART[1] * 1e3, PART[0] * 1e3, fill=False, ec="w", lw=1.2))
for rr in (50, 100, 150):
    a.add_patch(plt.Circle((0, PART_X * 1e3), rr, fill=False, ec="w", ls=":", lw=0.7))
a.set(xlabel="across the flow (mm)", ylabel="along the flow (mm); gas moves downward", title="Model: landings per mm² in one layer"); a.set_aspect("equal")
fig.colorbar(im, ax=a)
a = ax[1]; edges = np.arange(25, 151, 25); w = 7
for k, (name, sel, col) in enumerate((("all sizes", ok & on, "tab:blue"), ("above 63 um", ok & on & (d > 63), "tab:orange"))):
    hh, _ = np.histogram(r[sel & (r > 25) & (r <= 150)], np.arange(25, 151, 25)); hh = hh / hh.sum()
    mm = np.array(MEASURED[name]); mm = mm / mm.sum()
    a.bar(edges[:-1] + 12.5 + (k - 0.5) * 2 * w - w / 2, mm, w, color=col, alpha=0.45, label=f"measured, {name}")
    a.bar(edges[:-1] + 12.5 + (k - 0.5) * 2 * w + w / 2, hh, w, color=col, label=f"model, {name}")
a.set(xlabel="distance from the part (mm)", ylabel="share of particles landing 25 to 150 mm away", title="Travel distance: model against capture plate")
a.legend(fontsize=8, frameon=False)
a = ax[2]
sc = a.scatter(d[ok], T[ok], c=r[ok], cmap="viridis", s=4, lw=0, vmax=250)
a.axhline(m.melting_point, color="tab:red", ls="--", lw=1)
a.set(xscale="log", xlabel="particle diameter (um)", ylabel="temperature at landing (K)", title="Landing temperature if ejected molten")
fig.colorbar(sc, ax=a, label="travel distance (mm)")
fig.tight_layout(); fig.savefig(sys.argv[1] if len(sys.argv) > 1 else "spatter_m290.png")

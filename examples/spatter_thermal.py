"""Spatter from a 20 x 20 mm patch: how much (symbolic regression), where it lands (solved argon flow) and how hot (lumped capacitance).

316L, 300 W, 1.0 m/s, 100 um beam. Run:  python examples/spatter_thermal.py [out.png] [out.npz]
"""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import openlpbf as ol
from openlpbf import spatter as sp
from openlpbf.detailed import solve_chamber
from openlpbf.meltpool.keyhole import melt_pool

POWER, SPEED, BEAM, HATCH, SIDE, PLATE = 300.0, 1.0, 100e-6, 100e-6, 20e-3, 0.125
m = ol.get_material("316L")
pool = melt_pool(m, POWER, SPEED, BEAM)
volume = sp.spatter_volume_sr(pool.length, pool.width, pool.depth)
# ejection temperature: assumed, inside the 2,300 to 3,800 K the free-surface melt-pool model gives for the pool surface
model = sp.SpatterModel.from_symbolic_regression(pool, efficiency=0.2, temperature_mean=3000.0, temperature_std=300.0)
xs = np.arange(-SIDE / 2 + HATCH / 2, SIDE / 2, HATCH)
up = np.arange(len(xs)) % 2 == 0                                    # vectors along y, alternating, hatching toward +x
starts = np.column_stack([xs, np.where(up, -SIDE / 2, SIDE / 2)]); ends = np.column_stack([xs, np.where(up, SIDE / 2, -SIDE / 2)])
rng = np.random.default_rng(7)
ej = sp.eject(model, starts, ends, pool.keyhole_number if hasattr(pool, "keyhole_number") else 0.0, rng)
idx = np.clip(np.round((ej.position[:, 0] - xs[0]) / HATCH).astype(int), 0, len(xs) - 1)
along = np.where(up[idx], ej.position[:, 1] + SIDE / 2, SIDE / 2 - ej.position[:, 1])
launch = (idx * SIDE + along) / SPEED                               # s after the layer starts (jumps between vectors ignored)
flow = solve_chamber()                                              # argon, 2 m/s inlet, flowing toward -x
rec = []
land = sp.transport(ej, flow, m.near_melting().density, plate_bounds=(-PLATE, PLATE, -PLATE, PLATE), material=m, record=rec, record_every=20)
ok, on = land.landed, land.on_plate
part = ok & (np.abs(land.position[:, 0]) <= SIDE / 2) & (np.abs(land.position[:, 1]) <= SIDE / 2)
T, fs, d = land.temperature, land.solid_fraction, land.diameter * 1e6
dist = np.linalg.norm(land.position - ej.position[:, :2], axis=1)
print(f"melt pool (fast tier): length {pool.length * 1e6:.0f}, width {pool.width * 1e6:.0f}, depth {pool.depth * 1e6:.0f} um")
print(f"symbolic-regression spatter volume {volume * 1e18:.3g} um^3 -> {model.rate(0):.0f} particles per metre of track at efficiency 0.2")
print(f"ejected {len(ej)} over {len(xs) * SIDE:.1f} m of track; landed {ok.mean():.1%}, on the plate {on.mean():.1%}, on the part {part.mean():.2%}")
print(f"landing temperature (those that landed): median {np.median(T[ok]):.0f} K, 10th to 90th percentile {np.percentile(T[ok], 10):.0f} to {np.percentile(T[ok], 90):.0f} K")
print(f"state at landing: liquid {np.mean(fs[ok] == 0):.1%}, partly solid {np.mean((fs[ok] > 0) & (fs[ok] < 1)):.1%}, solid {np.mean(fs[ok] == 1):.1%}")
for lo, hi in ((10, 40), (40, 80), (80, 300)):
    s = ok & (d >= lo) & (d < hi)
    if s.any():
        print(f"  {lo}-{hi} um: {s.sum()} landed, median flight {np.median(land.flight_time[s]) * 1e3:.0f} ms, distance {np.median(dist[s]) * 1e3:.1f} mm, "
              f"landing T {np.median(T[s]):.0f} K, still at least partly liquid {np.mean(fs[s] < 1):.0%}, on plate {on[s].mean():.0%}")
print(f"largest Biot number {land.biot_max:.1e} (lumped capacitance needs it well below 0.1)")
if len(sys.argv) > 2:
    np.savez_compressed(sys.argv[2], t=np.array([r[0] for r in rec]), pos=np.array([r[1] for r in rec], np.float32), alive=np.array([r[2] for r in rec]),
                        T=np.array([r[3] for r in rec], np.float32), launch=launch, d=land.diameter, land=land.position, tland=land.flight_time, Tland=T,
                        fs=fs, on=on, ok=ok, part=part, x=flow.x, z=flow.z, u=flow.u, w=flow.w, start=ej.position)

fig, ax = plt.subplots(2, 2, figsize=(12, 8.2), dpi=140)
a = ax[0, 0]
spd = np.hypot(flow.u, flow.w).T
im = a.pcolormesh((flow.x - flow.x[-1] / 2) * 1e3, flow.z * 1e3, spd, cmap="Blues", vmin=0, vmax=2.5, shading="auto")
pos, tt = np.array([r[1] for r in rec]), np.array([r[3] for r in rec])
pick = rng.choice(len(ej), 160, replace=False)
for j in pick:
    n = int(np.searchsorted([r[0] for r in rec], land.flight_time[j])) if ok[j] else len(rec)
    a.scatter(pos[:n, j, 0] * 1e3, pos[:n, j, 2] * 1e3, c=tt[:n, j], cmap="inferno", vmin=300, vmax=3000, s=1.2, lw=0)
a.set(xlim=(-400, 400), ylim=(0, 450), xlabel="x (mm), gas flows toward -x", ylabel="height (mm)", title="160 flight paths in the solved argon flow")
fig.colorbar(im, ax=a, label="gas speed (m/s)")
a = ax[0, 1]
sc = a.scatter(land.position[ok, 0] * 1e3, land.position[ok, 1] * 1e3, c=T[ok], cmap="inferno", vmin=300, vmax=3000, s=np.clip(d[ok] / 12, 1.5, 14), lw=0)
a.add_patch(plt.Rectangle((-PLATE * 1e3, -PLATE * 1e3), 2 * PLATE * 1e3, 2 * PLATE * 1e3, fill=False, ec="0.3"))
a.add_patch(plt.Rectangle((-SIDE * 5e2, -SIDE * 5e2), SIDE * 1e3, SIDE * 1e3, fill=False, ec="tab:green", lw=1.5))
a.set(xlim=(-400, 400), ylim=(-150, 150), xlabel="x (mm)", ylabel="y (mm)", title=f"Landing sites: {on.mean():.0%} on the plate (grey), part in green"); a.set_aspect("equal")
fig.colorbar(sc, ax=a, label="temperature at landing (K)")
a = ax[1, 0]
sc = a.scatter(d[ok], T[ok], c=land.flight_time[ok] * 1e3, cmap="viridis", s=5, lw=0, vmax=np.percentile(land.flight_time[ok] * 1e3, 95))
a.axhline(m.melting_point, color="tab:red", ls="--", lw=1); a.text(d[ok].max(), m.melting_point + 40, "melting point", color="tab:red", ha="right", fontsize=9)
a.set(xlabel="particle diameter (um)", ylabel="temperature at landing (K)", title="Small particles land cold; only the largest land above the melting point", xscale="log")
fig.colorbar(sc, ax=a, label="flight time (ms)")
a = ax[1, 1]
tms = np.array([r[0] for r in rec]) * 1e3
for dd, c in ((20, "tab:blue"), (40, "tab:cyan"), (80, "tab:orange"), (160, "tab:red")):
    j = int(np.argmin(np.abs(d - dd) + 1e3 * ~ok))
    n = int(np.searchsorted(tms, land.flight_time[j] * 1e3))
    a.plot(tms[:n], tt[:n, j], color=c, label=f"{d[j]:.0f} um, lands after {land.flight_time[j] * 1e3:.0f} ms")
a.axhline(m.melting_point, color="tab:red", ls="--", lw=1)
a.set(xlabel="time since ejection (ms)", ylabel="temperature (K)", title="Cooling in flight (lumped capacitance)", xscale="log"); a.legend(fontsize=8.5, frameon=False)
fig.suptitle(f"316L, {POWER:.0f} W, {SPEED:g} m/s: spatter amount from symbolic regression, flight in solved argon flow, lumped-capacitance cooling", fontsize=11)
fig.tight_layout(); fig.savefig(sys.argv[1] if len(sys.argv) > 1 else "spatter_thermal.png")

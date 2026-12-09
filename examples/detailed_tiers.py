"""Detailed tiers: ray-traced absorption in a cavity and in a spread powder layer, and a solved gas flow.

Takes a few minutes (it spreads a small powder patch first).
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import trimesh

import openlpbf as ol
from openlpbf.detailed import absorb_in_cavity, absorb_in_powder, solve_chamber

A0 = 0.30                                     # absorptivity at each hit (assumed, constant with angle)
fig, axes = plt.subplots(2, 2, figsize=(11, 8))

# 1. conical cavity
ratios = np.array([0, 0.25, 0.5, 1, 1.5, 2, 3, 4, 6])
cav = [absorb_in_cavity(r * 100e-6, 50e-6, 100e-6, A0, n_rays=20000) for r in ratios]
axes[0, 0].plot(ratios, [c.absorptivity for c in cav], "o-", color="#4C78A8")
axes[0, 0].axhline(A0, color="0.5", ls="--", lw=0.8)
axes[0, 0].set(xlabel="cavity depth / mouth diameter", ylabel="absorbed fraction", ylim=(0, 1),
               title=f"Conical cavity, beam = mouth diameter, {A0:.2f} per hit")
print("cavity:", {float(r): round(c.absorptivity, 3) for r, c in zip(ratios, cav)})

# 2. powder layers spread at two gaps
rows = []
for gap in (60e-6, 120e-6):
    bed = ol.spread_patch_3d(gap=gap, length=0.3e-3, width=0.2e-3, recoater=ol.Recoater(speed=0.03), seed=4,
                             max_steps=2_000_000)
    values = []
    for k in range(6):                         # six beam positions inside the measured window
        centre = (bed.window[0] + (k + 0.5) / 6 * (bed.window[1] - bed.window[0]), bed.width / 2)
        values.append(absorb_in_powder(bed.positions, bed.radius, 100e-6, centre, A0, n_rays=8000, seed=k))
    a = np.array([v.absorptivity for v in values])
    plate = np.mean([v.parts["plate"] for v in values])
    rows.append((gap, bed.packing_fraction, bed.coverage, a.mean(), a.std(), plate))
    print(f"powder, gap {gap * 1e6:.0f} um: packing {bed.packing_fraction:.2f}, coverage {bed.coverage:.2f}, "
          f"absorptivity {a.mean():.3f} +/- {a.std():.3f} over 6 spots, of which plate {plate:.3f}")
x = np.arange(len(rows) + 1)
axes[0, 1].bar(x, [A0] + [r[3] for r in rows], yerr=[0] + [r[4] for r in rows], color=["0.6", "#59A14F", "#59A14F"])
axes[0, 1].set_xticks(x, ["bare plate"] + [f"gap {r[0] * 1e6:.0f} um\ncoverage {r[2]:.2f}" for r in rows])
axes[0, 1].set(ylabel="absorbed fraction", ylim=(0, 1), title="Spread powder layer, 100 um beam (bars: spread over 6 spots)")

# 3. gas flow
flow = solve_chamber()
print(f"gas flow: converged {flow.converged} in {flow.steps} steps; speed 1 cm above the plate centre "
      f"{-flow.velocity([[0, 0, 0.01]])[0, 0]:.2f} m/s, 3 cm above {-flow.velocity([[0, 0, 0.03]])[0, 0]:.2f} m/s "
      f"(inlet 2 m/s)")
ax = axes[1, 0]
speed = np.hypot(flow.u, flow.w).T
im = ax.pcolormesh(flow.x, flow.z, speed, cmap="viridis", shading="auto")
ax.streamplot(flow.x, flow.z, flow.u.T, flow.w.T, color="w", linewidth=0.5, density=1.1, arrowsize=0.6)
ax.plot([0.275, 0.525], [0, 0], color="r", lw=3)
ax.set(xlabel="distance from the inlet wall (m)", ylabel="height (m)", aspect="equal",
       title="Solved flow in the chamber cross-section (plate in red)")
fig.colorbar(im, ax=ax, label="speed (m/s)", shrink=0.7)

# 4. spatter landing with the prescribed profile and with the solved flow
params = ol.ProcessParams(power=200.0, speed=0.8, hatch_spacing=100e-6, layer_thickness=40e-6)
build = ol.Build("eos_m290", "316L", params).from_mesh(trimesh.creation.box(extents=(20.0, 20.0, 0.12)))
ax = axes[1, 1]
for name, f, color in (("prescribed profile", ol.gas_profile(build.machine), "#E15759"), ("solved flow", flow, "#4C78A8")):
    res = build.spatter(flow=f, cell=5e-3, seed=1)
    along = res.landing_count.sum(axis=1) / len(res.per_layer)
    xs = (np.arange(len(along)) + 0.5) * res.cell + res.bounds[0]
    ax.semilogy(xs * 1e3, along + 1e-2, color=color, label=f"{name}: {res.fraction_on_plate:.1%} lands on the plate")
    print(f"spatter with {name}: on plate {res.fraction_on_plate:.3f}, on part {res.fraction_on_part:.4f}")
ax.axvspan(-10, 10, color="0.85")
ax.set(xlabel="x on the plate (mm); gas flows toward -x", ylabel="landings per 5 mm strip per layer",
       title="Where spatter lands (part in grey)")
ax.legend(fontsize=8)
fig.tight_layout()
out = Path(__file__).resolve().parents[1] / "docs" / "validation" / "detailed_tiers.png"
fig.savefig(out, dpi=140)
print("wrote", out)

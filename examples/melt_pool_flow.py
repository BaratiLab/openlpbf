"""Melt-pool flow on a flat surface: temperature and velocity for 316L, with and without Marangoni convection."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import openlpbf as ol
from openlpbf.detailed import melt_pool_flow

m = ol.get_material("316L")
P, V, D, A = 120.0, 0.6, 100e-6, 0.40
still = melt_pool_flow(m, P, V, D, A, marangoni=False, evaporation=False, max_cells=150_000)
flow = melt_pool_flow(m, P, V, D, A, max_cells=150_000)
for name, r in (("conduction only", still), ("with flow", flow)):
    print(f"{name}: depth {r.pool.depth * 1e6:.1f} um, width {r.pool.width * 1e6:.1f} um, length {r.pool.length * 1e6:.0f} um, "
          f"max speed {r.max_speed:.2f} m/s, peak T {r.peak_temperature:.0f} K, evaporated {r.evaporated_power:.1f} W of "
          f"{r.absorbed_power:.0f} W, recoil/capillary {r.peak_recoil_pressure / r.capillary_pressure:.1f}, "
          f"flat surface valid: {r.flat_surface_valid}")
dx, Tm = flow.dx, m.melting_point
nx, ny, nz = flow.T.shape
xs, zs, ys = flow.x * 1e6, (np.arange(nz) + 0.5) * dx * 1e6, (np.arange(ny) + 0.5) * dx * 1e6
uc, vc, wc = 0.5 * (flow.u[1:] + flow.u[:-1]), 0.5 * (flow.v[:, 1:] + flow.v[:, :-1]), 0.5 * (flow.w[:, :, 1:] + flow.w[:, :, :-1])
fig, axes = plt.subplots(2, 1, figsize=(10, 6.4))
ax = axes[0]
im = ax.pcolormesh(xs, zs, flow.T[:, 0, :].T, cmap="inferno", vmin=300, vmax=3500, shading="auto")
ax.contour(xs, zs, flow.T[:, 0, :].T, [Tm], colors="w", linewidths=1.2)
ax.contour(xs, zs, still.T[:, 0, :].T, [Tm], colors="c", linewidths=1.0, linestyles="--")
s = 2
ax.quiver(xs[::s], zs[::s], uc[::s, 0, ::s].T, wc[::s, 0, ::s].T, color="w", angles="xy", scale=40, width=0.002)
ax.set(ylim=(zs[-1] * 0.6, 0), xlim=(xs[0] * 0.75, xs[-1] * 0.6), xlabel="x along the scan (um); beam at 0, moving right",
       ylabel="depth (um)", title="Centre plane: temperature, flow, melt boundary (white) and conduction-only boundary (cyan)")
fig.colorbar(im, ax=ax, label="T (K)")
ax = axes[1]
im = ax.pcolormesh(xs, ys, flow.T[:, :, 0].T, cmap="inferno", vmin=300, vmax=3500, shading="auto")
ax.contour(xs, ys, flow.T[:, :, 0].T, [Tm], colors="w", linewidths=1.2)
ax.contour(xs, ys, still.T[:, :, 0].T, [Tm], colors="c", linewidths=1.0, linestyles="--")
ax.quiver(xs[::s], ys[::s], uc[::s, ::s, 0].T, vc[::s, ::s, 0].T, color="w", angles="xy", scale=40, width=0.002)
ax.set(xlim=(xs[0] * 0.75, xs[-1] * 0.6), ylim=(0, ys[-1] * 0.8), xlabel="x (um)", ylabel="y from the track centre (um)",
       title=f"Top surface (half shown): outward flow up to {flow.surface_speed:.1f} m/s")
fig.colorbar(im, ax=ax, label="T (K)")
fig.suptitle(f"316L, {P:.0f} W, {V} m/s, flat-surface flow solver (surface depression not modelled)", fontsize=10)
fig.tight_layout()
out = Path(__file__).resolve().parents[1] / "docs" / "validation" / "melt_pool_flow.png"
fig.savefig(out, dpi=140)
print("wrote", out)

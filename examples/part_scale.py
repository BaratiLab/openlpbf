"""Part-scale demo: thermal history of a base with a thin pin, and distortion of a cantilever.

Writes part_scale.png. The inherent strain used for the distortion is the
package's assumed default, so the deflections are illustrative, not predictions.
"""
import sys
import numpy as np
import trimesh
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import openlpbf as ol

out = sys.argv[1] if len(sys.argv) > 1 else "part_scale.png"
params = ol.ProcessParams(power=200.0, speed=0.8, hatch_spacing=100e-6, layer_thickness=40e-6)

# 1. thermal: 20 x 20 x 5 mm base with a 4 x 4 x 25 mm pin
base = trimesh.creation.box(extents=(20, 20, 5)); base.apply_translation((0, 0, 2.5))
pin = trimesh.creation.box(extents=(4, 4, 25)); pin.apply_translation((0, 0, 17.5))
part = trimesh.util.concatenate([base, pin])
build = ol.Build("eos_m290", "316L", params).from_mesh(part)
res = {p: build.thermal(pitch=p) for p in (1e-3, 0.5e-3)}
th = res[1e-3]
z = (np.arange(len(th.interlayer_temperature)) + 1) * 1.0
print(f"build time {th.times[-1] / 3600:.2f} h, absorbed energy {th.energy_in / 1e3:.1f} kJ")
for p, r in res.items():
    print(f"pitch {p * 1e3:.1f} mm: interlayer temperature at top of base {r.interlayer_temperature[int(5e-3 / p) - 1]:.0f} K, "
          f"at top of pin {r.interlayer_temperature[-1]:.0f} K, peak layer temperature at top {r.peak_layer_temperature[-1]:.0f} K")

# 2. distortion: 60 x 6 x 6 mm beam, left 10 mm stays attached after wire cutting
beam = trimesh.creation.box(extents=(60, 6, 6))
bb = ol.Build("eos_m290", "316L", params).from_mesh(beam)
tips = {}
for p in (1e-3, 0.5e-3):
    nx, ny = int(round(0.06 / p)), int(round(0.006 / p))
    keep = np.zeros((nx + 1, ny + 1), dtype=bool); keep[: int(round(0.010 / p)) + 1] = True
    d = bb.distortion(pitch=p, release="partial", keep_fixed=keep)
    n = d.nodes(); sel = (np.isclose(n[:, 0], 0.06)) & (np.isclose(n[:, 2], 0.0))
    tips[p] = (float(d.released[sel, 2].mean()), d)
    print(f"pitch {p * 1e3:.1f} mm: free-end rise after release {tips[p][0] * 1e3:.3f} mm, largest displacement on the plate {d.max_displacement() * 1e6:.0f} um")

fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
ax[0].plot(th.interlayer_temperature, z, "o-", ms=3, label="interlayer (before next layer)")
ax[0].plot(th.peak_layer_temperature, z, "s-", ms=3, label="layer mean at end of scan")
ax[0].axhline(5, color="0.6", lw=0.8, ls="--"); ax[0].text(ax[0].get_xlim()[1], 5.3, "base | pin ", ha="right", fontsize=8, color="0.4")
ax[0].set(xlabel="Temperature (K)", ylabel="Height (mm)", title="Heat accumulation: base with a thin pin, 316L")
ax[0].legend(frameon=False, fontsize=8)
d = tips[0.5e-3][1]; n = d.nodes(); mid = np.isclose(n[:, 1], 0.003) & d.active_nodes
mag = 20.0
ax[1].plot(n[mid, 0] * 1e3, n[mid, 2] * 1e3, ".", ms=1.5, color="0.75", label="as designed")
ax[1].plot((n[mid, 0] + mag * d.released[mid, 0]) * 1e3, (n[mid, 2] + mag * d.released[mid, 2]) * 1e3, ".", ms=1.5, color="C3", label=f"after release, x{mag:.0f}")
ax[1].axvspan(0, 10, ymin=0, ymax=0.04, color="k"); ax[1].set_aspect("equal")
ax[1].set(xlabel="x (mm)", ylabel="z (mm)", title="Cantilever cut from the plate (assumed inherent strain)")
ax[1].legend(frameon=False, fontsize=8, loc="upper left")
fig.tight_layout(); fig.savefig(out, dpi=150)

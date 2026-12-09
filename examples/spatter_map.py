"""Where spatter lands: a 20 x 20 mm part in the middle of the plate, with and without gas flow (fast tier)."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import trimesh

import openlpbf as ol

params = ol.ProcessParams(power=200.0, speed=0.8, hatch_spacing=100e-6, layer_thickness=40e-6)
build = ol.Build("eos_m290", "316L", params).from_mesh(trimesh.creation.box(extents=(20.0, 20.0, 0.4)))
pool = build.melt_pool()
print(f"melt pool depth {pool.depth * 1e6:.0f} um, keyhole number {pool.keyhole_number:.1f}, layers {len(build.layers)}")
fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
for ax, speed in zip(axes, (0.0, 2.0, 4.0)):
    res = build.spatter(flow=ol.gas_profile(build.machine, speed=speed), cell=2e-3, seed=1)
    x0, x1, y0, y1 = res.bounds
    im = ax.imshow(np.log10(res.landing_count.T / len(res.per_layer) + 1e-2), origin="lower",
                   extent=[x0 * 1e3, x1 * 1e3, y0 * 1e3, y1 * 1e3], cmap="magma", vmin=-2, vmax=2.5)
    ax.add_patch(plt.Rectangle((-10, -10), 20, 20, fill=False, ec="c", lw=1.2))
    ax.set(title=f"gas {speed:.0f} m/s toward -x: {res.fraction_on_plate:.1%} on plate", 
           xlabel="x (mm)", ylabel="y (mm)")
    print(f"gas {speed} m/s: ejected/layer {res.ejected / len(res.per_layer):.0f}, on plate {res.fraction_on_plate:.3f}, "
          f"on next layer of the part {res.fraction_on_part:.4f}, oversize sites per cm2 per layer "
          f"{res.sites_per_cm2(4e-4):.2f} (threshold {res.oversize_diameter * 1e6:.0f} um)")
fig.colorbar(im, ax=axes, label="log10 landings per 2 mm cell per layer", shrink=0.85)
fig.suptitle("Fast-tier spatter landing maps (ejection statistics are assumed, not calibrated); part outline in cyan",
             fontsize=9)
out = Path(__file__).resolve().parents[1] / "docs" / "validation" / "spatter_landing.png"
fig.savefig(out, dpi=140, bbox_inches="tight")
print("wrote", out)

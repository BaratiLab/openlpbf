"""Process map for 316L on the EOS M290 preset: regime and melt-pool depth over power and speed."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import openlpbf as ol

machine = ol.get_machine("eos_m290")
powers = np.linspace(60.0, 380.0, 17)
speeds = np.linspace(0.2, 2.4, 23)
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
for ax, (name, a) in zip(axes, (("316L", 0.44), ("Ti-6Al-4V", 0.38))):
    pm = ol.process_map(name, powers, speeds, machine.beam_diameter, hatch_spacing=100e-6, layer_thickness=40e-6,
                        absorptivity=a)
    pm.plot(ax)
    best = pm.fastest_desirable()
    share = {r: round(float((pm.regime == r).mean()), 2) for r in ("lack_of_fusion", "desirable", "keyhole")}
    print(name, "tier:", pm.tier, "| share of grid:", share, "| fastest desirable point (W, m/s):", best)
fig.suptitle("Fast-tier process maps, 100 um beam, 100 um hatch, 40 um layer (keyhole boundary not validated)",
             fontsize=9)
fig.tight_layout()
out = Path(__file__).resolve().parents[1] / "docs" / "validation" / "process_map.png"
fig.savefig(out, dpi=150)
print("wrote", out)

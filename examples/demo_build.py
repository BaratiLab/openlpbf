"""End-to-end demonstration: one bracket built in three alloys, each with a full build record.

Writes docs/demo/record_<alloy>.json and docs/demo/demo_build.png. Every number
comes from a fast tier; the record states which, and what has been validated.
"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import trimesh

import openlpbf as ol

out = Path(__file__).resolve().parents[1] / "docs" / "demo"
out.mkdir(parents=True, exist_ok=True)
# L-bracket: a 24 x 10 x 4 mm foot with a 4 x 10 x 8 mm upright on one end
foot = trimesh.creation.box(extents=(24, 10, 4)); foot.apply_translation((12, 5, 2))
upright = trimesh.creation.box(extents=(4, 10, 8)); upright.apply_translation((2, 5, 8))
bracket = trimesh.util.concatenate([foot, upright])
PARAMS = {  # power W, speed m/s: chosen inside each alloy's "desirable" region of the fast-tier process map
    "316L": (240.0, 1.0), "Ti-6Al-4V": (260.0, 1.0), "IN718": (285.0, 0.96)}
rows = {}
for alloy, (power, speed) in PARAMS.items():
    params = ol.ProcessParams(power=power, speed=speed, hatch_spacing=100e-6, layer_thickness=40e-6)
    build = ol.Build("eos_m290", alloy, params).from_mesh(bracket)
    rec = build.full_record(pitch=1e-3, seed=1)
    (out / f"record_{alloy}.json").write_text(json.dumps(rec, indent=2, default=float))
    rows[alloy] = rec
    print(f"{alloy}: {rec['n_layers']} layers, build time {rec['build_time'] / 3600:.2f} h, regime {rec['defects']['regime']}, "
          f"pool depth {rec['melt_pool']['depth'] * 1e6:.0f} um, width {rec['melt_pool']['width'] * 1e6:.0f} um, "
          f"max interlayer T {rec['thermal']['max_interlayer_temperature']:.0f} K, "
          f"distortion on plate {rec['distortion']['max_on_plate'] * 1e6:.0f} um / released "
          f"{rec['distortion']['max_after_release'] * 1e6:.0f} um, spatter on part {rec['spatter']['fraction_on_part']:.4f}")
fig, axes = plt.subplots(1, 4, figsize=(13, 3.4))
names = list(rows)
panels = (("melt-pool depth (um)", [rows[n]["melt_pool"]["depth"] * 1e6 for n in names]),
          ("lack-of-fusion index (>1 is a flaw)", [rows[n]["defects"]["lof_index"] for n in names]),
          ("max interlayer temperature (K)", [rows[n]["thermal"]["max_interlayer_temperature"] for n in names]),
          ("distortion after release (um)", [rows[n]["distortion"]["max_after_release"] * 1e6 for n in names]))
for ax, (title, vals) in zip(axes, panels):
    ax.bar(names, vals, color=["#4C78A8", "#F58518", "#54A24B"])
    ax.set_title(title, fontsize=9)
fig.suptitle("Demonstration bracket in three alloys, fast tiers (distortion uses an assumed inherent strain)", fontsize=9)
fig.tight_layout()
fig.savefig(out / "demo_build.png", dpi=140)

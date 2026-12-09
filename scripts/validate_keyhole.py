"""Held-out check of the boiling-front keyhole model and the fast tier against MeltpoolNet depths.

Usage:  python scripts/validate_keyhole.py /path/to/MeltpoolNet/Data out_dir

A fixed random sample of 140 rows with a mode label (35 keyhole and 35 other
per alloy, 316L and Ti-6Al-4V). Every sixth row (24 rows) was used to choose
the model's two defaults (per-hit absorptivity 0.30, liquid conductivity factor
3); the other 116 rows are reported here.
"""
import json
import sys
from pathlib import Path
import numpy as np

import openlpbf as ol
from openlpbf.detailed import keyhole_track
from openlpbf.meltpool.calibrate import load_meltpoolnet

data, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(exist_ok=True)
import pandas as pd
df = load_meltpoolnet(data / "meltpoolnet_regression.csv")
df = df[(df["depth"] > 0) & df["material"].isin(["316L", "Ti-6Al-4V"]) & df["mode"].notna()]
df = pd.concat([g.sample(min(len(g), 35), random_state=0)
                for mat in ("316L", "Ti-6Al-4V") for g in (df[(df["material"] == mat) & (df["mode"] == "keyhole")],
                                                          df[(df["material"] == mat) & (df["mode"] != "keyhole")])]
               ).reset_index(drop=True)
calibration = np.zeros(len(df), bool); calibration[::6] = True      # the 24 rows the two defaults were chosen on
df = df[~calibration].reset_index(drop=True)                          # held-out rows
cache = out / "keyhole_heldout.npz"
if cache.exists():
    z = np.load(cache); pred, fast, aeff = z["pred"], z["fast"], z["aeff"]
else:
    pred, fast, aeff = np.zeros(len(df)), np.zeros(len(df)), np.zeros(len(df))
    for i, r in enumerate(df.itertuples()):
        m = ol.get_material(r.material)
        res = keyhole_track(m, r.power, r.speed, r.beam_diameter, max_cells=25_000)
        pred[i], aeff[i] = res.pool.depth, res.absorptivity
        fast[i] = ol.melt_pool(m, r.power, r.speed, r.beam_diameter).depth
        if i % 20 == 0:
            print(i, "/", len(df), flush=True)
    np.savez(cache, pred=pred, fast=fast, aeff=aeff)
meas = df["depth"].to_numpy()
summary = {"held_out_rows": int(len(df))}
for mat in ("316L", "Ti-6Al-4V", "both"):
    for mode in ("keyhole", "other"):
        sel = np.ones(len(df), bool) if mat == "both" else (df["material"] == mat).to_numpy()
        sel = sel & ((df["mode"] == "keyhole") if mode == "keyhole" else (df["mode"] != "keyhole")).to_numpy()
        stat = lambda p: dict(median_abs_pct=round(float(np.median(np.abs(p[sel] / meas[sel] - 1)) * 100), 1),
                              median_signed_pct=round(float(np.median(p[sel] / meas[sel] - 1) * 100), 1))
        summary[f"{mat} / labelled {mode}"] = dict(n=int(sel.sum()), boiling_front_model=stat(pred), fast_tier=stat(fast))
(out / "keyhole_validation.json").write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))
a_arg = "0.30 (default)"
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.4))
for ax, (p, name) in zip(axes, ((pred, "boiling-front keyhole model"), (fast, "fast tier (Eagar-Tsai + keyhole scaling)"))):
    for label, color in (("keyhole", "#E15759"), ("other", "#4C78A8")):
        sel = ((df["mode"] == "keyhole") if label == "keyhole" else (df["mode"] != "keyhole")).to_numpy()
        ax.scatter(meas[sel] * 1e6, p[sel] * 1e6, s=10, alpha=0.6, color=color, label=f"labelled {label} ({sel.sum()})")
    ax.plot([10, 2000], [10, 2000], "k-", lw=0.8)
    ax.set(xscale="log", yscale="log", xlim=(10, 2000), ylim=(10, 2000), xlabel="measured depth (um)",
           ylabel="predicted depth (um)", title=name)
    ax.grid(alpha=0.3, which="both"); ax.legend(fontsize=7)
fig.suptitle("Melt-pool depth on held-out MeltpoolNet rows, 316L and Ti-6Al-4V", fontsize=9)
fig.tight_layout()
fig.savefig(out / "keyhole_parity.png", dpi=150)

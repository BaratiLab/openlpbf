"""Calibrate and validate the fast melt-pool tier against MeltpoolNet.

Usage:  python scripts/validate_meltpoolnet.py /path/to/MeltpoolNet/Data [out_dir]

Fits one effective absorptivity per alloy on conduction-mode rows (width
measured, depth/width <= 0.5, and not labelled keyhole), then
reports depth and width errors by labelled mode, and the normalized-enthalpy
threshold that best separates keyhole from desirable rows.
"""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

import openlpbf as ol
from openlpbf.defects import normalized_enthalpy
from openlpbf.meltpool.calibrate import A_GRID, depth_width_curves, load_meltpoolnet

data = Path(sys.argv[1])
out = Path(sys.argv[2] if len(sys.argv) > 2 else "out")
out.mkdir(exist_ok=True)
df = load_meltpoolnet(data / "meltpoolnet_regression.csv")
df = df[df["depth"] > 0].reset_index(drop=True)
curves = [depth_width_curves(r.material, r.power, r.speed, r.beam_diameter) for r in df.itertuples()]
depth_pred = np.array([c[0] for c in curves])
width_pred = np.array([c[1] for c in curves])

summary, fitted = {}, {}
for mat in sorted(df["material"].unique()):
    sel = (df["material"] == mat).to_numpy()
    ratio = (df["depth"] / df["width"]).to_numpy()
    conduction = sel & (df["mode"] != "keyhole").to_numpy() & (ratio <= 0.5)
    meas = df["depth"].to_numpy()
    with np.errstate(divide="ignore"):
        err = np.abs(np.log(np.maximum(depth_pred[conduction], 1e-9) / meas[conduction, None]))
    j = int(np.argmin(np.median(err, axis=0)))
    a = float(A_GRID[j])
    fitted[mat] = (a, j)
    rows = {}
    groups = {"conduction (fit set)": conduction, "all rows": sel,
              "other rows (keyhole, deep, or width not measured)": sel & ~conduction}
    for name, mask in groups.items():
        if mask.sum() == 0:
            continue
        d = depth_pred[mask, j]
        rel = (d - meas[mask]) / meas[mask]
        wm = df["width"].to_numpy()[mask]
        wrel = (width_pred[mask, j] - wm) / wm
        wrel = wrel[np.isfinite(wrel)]
        rows[name] = dict(n=int(mask.sum()),
                          depth_median_abs_pct=round(float(np.median(np.abs(rel)) * 100), 1),
                          depth_median_signed_pct=round(float(np.median(rel) * 100), 1),
                          no_melt_predicted=int((d == 0).sum()),
                          width_n=int(wrel.size),
                          width_median_abs_pct=round(float(np.median(np.abs(wrel)) * 100), 1) if wrel.size else None)
    summary[mat] = dict(absorptivity=a, default_absorptivity=ol.get_material(mat).absorptivity, groups=rows)

# keyhole threshold from the classification table
cls = pd.read_csv(data / "meltpoolnet_classification.csv")
names = {"SS316L": "316L", "Ti-6Al-4V": "Ti-6Al-4V", "IN718": "IN718"}
cls = cls[cls["Material"].isin(names) & cls["meltpool shape"].isin(["keyhole", "desirable"])]
cls = cls.dropna(subset=["Power", "Velocity", "beam D"])
cls = cls[(cls["Power"] > 0) & (cls["Velocity"] > 0) & (cls["beam D"] > 0)]
h = np.array([normalized_enthalpy(ol.get_material(names[r.Material]), r.Power, r.Velocity * 1e-3,
                                  r.beamD * 1e-6,
                                  fitted[names[r.Material]][0])
              for r in cls.rename(columns={"beam D": "beamD"}).itertuples()])
is_key = (cls["meltpool shape"] == "keyhole").to_numpy()
best = max(((0.5 * ((h[is_key] >= t).mean() + (h[~is_key] < t).mean()), t)
            for t in np.quantile(h, np.linspace(0.02, 0.98, 97))), key=lambda x: x[0])
summary["keyhole_threshold"] = dict(normalized_enthalpy=round(float(best[1]), 2),
                                    balanced_accuracy=round(float(best[0]), 3),
                                    n_keyhole=int(is_key.sum()), n_desirable=int((~is_key).sum()),
                                    median_keyhole=round(float(np.median(h[is_key])), 2),
                                    median_desirable=round(float(np.median(h[~is_key])), 2))
(out / "meltpoolnet_validation.json").write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5.2, 5))
    for mat, marker in zip(sorted(fitted), "os^"):
        sel = (df["material"] == mat).to_numpy()
        key = sel & (df["mode"] == "keyhole").to_numpy()
        ax.loglog(df["depth"][sel & ~key] * 1e6, depth_pred[sel & ~key, fitted[mat][1]] * 1e6,
                  marker, ms=3.5, alpha=0.55, label=f"{mat} (A = {fitted[mat][0]:.2f})")
        ax.loglog(df["depth"][key] * 1e6, depth_pred[key, fitted[mat][1]] * 1e6,
                  marker, ms=3.5, mfc="none", mec="0.35", alpha=0.6)
    lim = [5, 2000]
    ax.plot(lim, lim, "k-", lw=0.8)
    ax.set(xlim=lim, ylim=lim, xlabel="Measured melt-pool depth (um)",
           ylabel="Eagar-Tsai depth (um)", title="Fast tier vs MeltpoolNet (open markers: labelled keyhole)")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "meltpoolnet_depth_parity.png", dpi=160)
except ImportError:
    pass

"""Calibrate and validate the fast melt-pool tier against MeltpoolNet.

Usage:  python scripts/validate_meltpoolnet.py /path/to/MeltpoolNet/Data [out_dir]

Steps, per alloy, using near-melting properties:
1. Fit one effective absorptivity on conduction-mode rows (width measured,
   depth/width <= 0.5, not labelled keyhole), matching depth and width jointly.
2. Report depth and width error of Eagar-Tsai alone and of the default model
   (Eagar-Tsai plus the Gan et al. keyhole depth, literature constants).
3. Report how well the Keyhole number separates rows labelled keyhole from
   rows labelled desirable.
Field evaluations are cached in out_dir (curves_near_melting.npz).
"""
import json
import sys
from pathlib import Path
import numpy as np

import openlpbf as ol
from openlpbf.meltpool.calibrate import A_GRID, depth_width_curves, load_meltpoolnet
from openlpbf.meltpool.keyhole import keyhole_depth, keyhole_number

data = Path(sys.argv[1])
out = Path(sys.argv[2] if len(sys.argv) > 2 else "out")
out.mkdir(exist_ok=True)
df = load_meltpoolnet(data / "meltpoolnet_regression.csv")
df = df[df["depth"] > 0].reset_index(drop=True)
hot = {name: ol.get_material(name).near_melting() for name in df["material"].unique()}

cache = out / "curves_near_melting.npz"
if cache.exists() and np.load(cache)["depth"].shape[0] == len(df):
    z = np.load(cache)
    depth_pred, width_pred = z["depth"], z["width"]
else:
    curves = [depth_width_curves(hot[r.material], r.power, r.speed, r.beam_diameter) for r in df.itertuples()]
    depth_pred, width_pred = np.array([c[0] for c in curves]), np.array([c[1] for c in curves])
    np.savez(cache, depth=depth_pred, width=width_pred)

meas_d, meas_w = df["depth"].to_numpy(), df["width"].to_numpy()
ratio = meas_d / meas_w
labelled_keyhole = (df["mode"] == "keyhole").to_numpy()


def pct(pred, meas):
    ok = np.isfinite(meas) & (meas > 0)
    if not ok.any():
        return None
    rel = (pred[ok] - meas[ok]) / meas[ok]
    return dict(n=int(ok.sum()), median_abs_pct=round(float(np.median(np.abs(rel)) * 100), 1),
                median_signed_pct=round(float(np.median(rel) * 100), 1))


summary, plot = {}, {}
for mat in sorted(hot):
    sel = (df["material"] == mat).to_numpy()
    cond = sel & ~labelled_keyhole & (ratio <= 0.5)
    m = hot[mat]
    entry = dict(conductivity=round(m.conductivity, 1), property_temperature=m.temperature,
                 n_rows=int(sel.sum()), n_conduction_rows=int(cond.sum()))
    if cond.sum() >= 10:
        with np.errstate(divide="ignore"):
            ed = np.abs(np.log(np.maximum(depth_pred[cond], 1e-9) / meas_d[cond, None]))
            ew = np.abs(np.log(np.maximum(width_pred[cond], 1e-9) / meas_w[cond, None]))
        j = int(np.argmin(np.median(ed, axis=0) + np.median(ew, axis=0)))
        entry["fitted_absorptivity"] = float(A_GRID[j])
    else:
        j = int(np.argmin(np.abs(A_GRID - m.absorptivity)))
        entry["fitted_absorptivity"] = None
        entry["note"] = f"too few conduction rows to fit; default absorptivity {m.absorptivity} used"
    a = float(A_GRID[j])
    rows = df[sel]
    ke = np.array([keyhole_number(m, r.power, r.speed, r.beam_diameter, a) for r in rows.itertuples()])
    d_et = depth_pred[sel, j]
    d_model = np.maximum(d_et, [keyhole_depth(k, d) for k, d in zip(ke, rows["beam_diameter"])])
    c, o = cond[sel], ~cond[sel]
    entry["absorptivity_used"] = a
    entry["conduction_rows"] = dict(depth_eagar_tsai=pct(d_et[c], meas_d[sel][c]),
                                    depth_default_model=pct(d_model[c], meas_d[sel][c]),
                                    width=pct(width_pred[sel, j][c], meas_w[sel][c]))
    entry["other_rows"] = dict(depth_eagar_tsai=pct(d_et[o], meas_d[sel][o]),
                               depth_default_model=pct(d_model[o], meas_d[sel][o]),
                               width=pct(width_pred[sel, j][o], meas_w[sel][o]))
    entry["all_rows"] = dict(depth_eagar_tsai=pct(d_et, meas_d[sel]),
                             depth_default_model=pct(d_model, meas_d[sel]))
    lab = rows["mode"].to_numpy()
    k, d = ke[lab == "keyhole"], ke[lab == "desirable"]
    if len(k) > 5 and len(d) > 5:
        best = max((0.5 * ((k >= t).mean() + (d < t).mean()), t)
                   for t in np.quantile(np.concatenate([k, d]), np.linspace(0.02, 0.98, 97)))
        entry["keyhole_label"] = dict(n_keyhole=len(k), n_desirable=len(d),
                                      best_balanced_accuracy=round(float(best[0]), 2),
                                      best_threshold=round(float(best[1]), 1),
                                      balanced_accuracy_at_6=round(float(0.5 * ((k >= 6).mean() + (d < 6).mean())), 2))
    summary[mat] = entry
    plot[mat] = (meas_d[sel], d_et, d_model, c)

(out / "meltpoolnet_validation.json").write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8), sharex=True, sharey=True)
    for ax, idx, title in zip(axes, (1, 2), ("Eagar-Tsai alone", "Default model: Eagar-Tsai + keyhole depth")):
        for mat, marker in zip(sorted(plot), "os^"):
            meas, d_et, d_model, c = plot[mat]
            pred = (d_et, d_model)[idx - 1]
            ax.loglog(meas[~c] * 1e6, pred[~c] * 1e6, marker, ms=3.5, mfc="none", alpha=0.5, label=f"{mat}, other rows")
            ax.loglog(meas[c] * 1e6, pred[c] * 1e6, marker, ms=3.5, color="k", alpha=0.6, label=f"{mat}, conduction rows")
        ax.plot([5, 2000], [5, 2000], "k-", lw=0.8)
        ax.set(xlim=(5, 2000), ylim=(5, 2000), xlabel="Measured melt-pool depth (um)", title=title)
    axes[0].set_ylabel("Predicted depth (um)")
    axes[0].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "meltpoolnet_depth_parity.png", dpi=160)
except ImportError:
    pass

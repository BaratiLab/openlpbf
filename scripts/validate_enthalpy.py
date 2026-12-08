"""Compare the numerical (enthalpy) conduction model with Eagar-Tsai on MeltpoolNet conduction-mode rows.

Usage:  python scripts/validate_enthalpy.py /path/to/MeltpoolNet/Data [out_dir]

Rows: 316L and Ti-6Al-4V, width measured, depth/width <= 0.5, not labelled
keyhole (the rows the absorptivity of the fast tier was fitted on). For each
model one absorptivity per alloy is fitted on these rows (median log error of
depth and width jointly), so the comparison is between model forms, each at
its own best absorptivity. This is a fit, not a held-out test.
"""
import json
import sys
from pathlib import Path
import numpy as np

import openlpbf as ol
from openlpbf.meltpool.calibrate import A_GRID, depth_width_curves, load_meltpoolnet

data, out = Path(sys.argv[1]), Path(sys.argv[2] if len(sys.argv) > 2 else "out")
out.mkdir(exist_ok=True)
df = load_meltpoolnet(data / "meltpoolnet_regression.csv")
df = df[(df["depth"] > 0) & (df["width"] > 0) & (df["mode"] != "keyhole") & (df["depth"] / df["width"] <= 0.5)
        & df["material"].isin(["316L", "Ti-6Al-4V"])].reset_index(drop=True)
A_RUN = np.array([0.30, 0.40, 0.50, 0.60])          # absorptivities the model is run at
A_NUM = np.round(np.arange(0.30, 0.601, 0.02), 2)    # grid the fit is made on, by interpolation
cache = out / "enthalpy_curves.npz"
if cache.exists() and np.load(cache)["d"].shape == (len(df), len(A_RUN)):
    z = np.load(cache); d_run, w_run = z["d"], z["w"]
else:
    d_run, w_run = np.zeros((len(df), len(A_RUN))), np.zeros((len(df), len(A_RUN)))
    for i, r in enumerate(df.itertuples()):
        for j, a in enumerate(A_RUN):
            p = ol.conduction_track(ol.get_material(r.material), r.power, r.speed, r.beam_diameter, float(a),
                                    max_cells=25_000)
            d_run[i, j], w_run[i, j] = p.depth, p.width
        print(i + 1, "/", len(df), flush=True)
    np.savez(cache, d=d_run, w=w_run)
d_num = np.array([np.interp(A_NUM, A_RUN, row) for row in d_run])
w_num = np.array([np.interp(A_NUM, A_RUN, row) for row in w_run])
et = [depth_width_curves(ol.get_material(r.material).near_melting(), r.power, r.speed, r.beam_diameter)
      for r in df.itertuples()]
d_et, w_et = np.array([e[0] for e in et]), np.array([e[1] for e in et])
md, mw = df["depth"].to_numpy(), df["width"].to_numpy()


def fit(d, w, grid, sel):
    with np.errstate(divide="ignore"):
        e = (np.median(np.abs(np.log(np.maximum(d[sel], 1e-9) / md[sel, None])), axis=0)
             + np.median(np.abs(np.log(np.maximum(w[sel], 1e-9) / mw[sel, None])), axis=0))
    j = int(np.argmin(e))
    stat = lambda pred, meas: dict(median_abs_pct=round(float(np.median(np.abs(pred / meas - 1)) * 100), 1),
                                   median_signed_pct=round(float(np.median(pred / meas - 1) * 100), 1))
    return dict(absorptivity=float(grid[j]), depth=stat(d[sel, j], md[sel]), width=stat(w[sel, j], mw[sel])), j


summary, picks = {}, {}
for mat in ("316L", "Ti-6Al-4V"):
    sel = (df["material"] == mat).to_numpy()
    e, je = fit(d_et, w_et, A_GRID, sel)
    n, jn = fit(d_num, w_num, A_NUM, sel)
    summary[mat] = dict(n_rows=int(sel.sum()), eagar_tsai=e, enthalpy=n)
    picks[mat] = (sel, je, jn)
(out / "enthalpy_validation.json").write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, axes = plt.subplots(1, 2, figsize=(9, 4.2))
for ax, (meas, pe, pn, name) in zip(axes, ((md, d_et, d_num, "depth"), (mw, w_et, w_num, "width"))):
    for mat, marker in (("316L", "o"), ("Ti-6Al-4V", "s")):
        sel, je, jn = picks[mat]
        ax.scatter(meas[sel] * 1e6, pe[sel, je] * 1e6, s=16, marker=marker, facecolors="none", edgecolors="#4C78A8",
                   label=f"{mat}, Eagar-Tsai")
        ax.scatter(meas[sel] * 1e6, pn[sel, jn] * 1e6, s=16, marker=marker, color="#E15759", alpha=0.75,
                   label=f"{mat}, enthalpy model")
    lim = [10, 600]
    ax.plot(lim, lim, "k-", lw=0.8)
    ax.set(xscale="log", yscale="log", xlim=lim, ylim=lim, xlabel=f"measured {name} (um)",
           ylabel=f"predicted {name} (um)", title=f"Melt-pool {name}, conduction-mode rows")
    ax.grid(alpha=0.3, which="both")
axes[0].legend(fontsize=7)
fig.tight_layout()
fig.savefig(out / "enthalpy_parity.png", dpi=150)

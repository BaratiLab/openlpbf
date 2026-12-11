"""Compare the fast pore model with two published X-ray CT porosity tables (docs/validation/data).

Usage: python scripts/validate_porosity.py [out_dir]
Writes porosity_validation.json and porosity_validation.png. Nothing is fitted to these data except where a
block is labelled "empirical fit", and those fits are not used by the package.
"""
import json, sys
import numpy as np, pandas as pd
from scipy.stats import spearmanr
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import openlpbf as ol
from openlpbf.meltpool.keyhole import melt_pool, GAN_UNSTABLE
from openlpbf.pores import unmelted_fraction

out_dir = sys.argv[1] if len(sys.argv) > 1 else "docs/validation"
DATA = "docs/validation/data/"
Q = np.array([-1.6, -0.8, 0.0, 0.8, 1.6]); WQ = np.exp(-0.5 * Q ** 2); WQ /= WQ.sum()
FLOOR = 0.01                                   # %, below this a CT value is treated as "dense" in log comparisons


def model(mat, P, v, beam, hatch, layer, variability=0.08, slope=0.01, absorptivity=None):
    m = ol.get_material(mat); a = absorptivity or m.near_melting().absorptivity
    p = melt_pool(m, P, v, beam, a)
    lof = sum(w * unmelted_fraction(p.width * (1 + variability * q), p.depth * (1 + variability * q), hatch, layer)
              for q, w in zip(Q, WQ))
    key = slope * max(p.keyhole_number / GAN_UNSTABLE - 1.0, 0.0)
    regime = "lack_of_fusion" if (hatch / p.width) ** 2 + (layer / p.depth) ** 2 > 1 else ("keyhole" if p.keyhole_number > GAN_UNSTABLE else "desirable")
    return dict(depth_um=p.depth * 1e6, width_um=p.width * 1e6, length_um=p.length * 1e6, Ke=p.keyhole_number,
                lof_pct=100 * lof, keyhole_pct=100 * key, model_pct=100 * (lof + key), regime=regime)


def metrics(meas, pred):
    lm, lp = np.log10(np.maximum(meas, FLOOR)), np.log10(np.maximum(pred, FLOOR))
    rho, pval = spearmanr(meas, pred)
    return {"n": int(len(meas)), "spearman": round(float(rho), 2), "spearman_p": float(f"{pval:.2g}"),
            "rms_log10_error": round(float(np.sqrt(np.mean((lp - lm) ** 2))), 2),
            "within_factor_3": round(float(np.mean(np.abs(lp - lm) < np.log10(3))), 2),
            "median_ratio_model_over_measured": round(float(10 ** np.median(lp - lm)), 2)}


T = pd.read_csv(DATA + "porosity_ti64_luo2023.csv", comment="#")
BEAM_TI = 80e-6                                # ASSUMED: the dataset does not state the spot size
T = T.join(pd.DataFrame([model("Ti-6Al-4V", r.power_W, r.speed_mm_s / 1e3, BEAM_TI, 82e-6, 60e-6) for r in T.itertuples()]))
S = pd.read_csv(DATA + "porosity_316l_anwar2025.csv", comment="#"); S["porosity_pct"] = 100 - S.density_pct
S = S.join(pd.DataFrame([model("316L", r.power_W, r.speed_mm_s / 1e3, 125e-6, 70e-6, 50e-6) for r in S.itertuples()]))
res = {"floor_pct": FLOOR,
       "Ti-6Al-4V (Luo et al. 2023, ProX DMP 320, XCT)": {"assumed_beam_diameter_um": BEAM_TI * 1e6, "all": metrics(T.porosity_pct, T.model_pct)},
       "316L (Anwar et al. 2025, Concept Laser M2, XCT)": {"all": metrics(S.porosity_pct, S.model_pct)}}
r = res["Ti-6Al-4V (Luo et al. 2023, ProX DMP 320, XCT)"]
r["beam_sensitivity_spearman"] = {f"{b:.0f} um": metrics(T.porosity_pct, np.array([model("Ti-6Al-4V", q.power_W, q.speed_mm_s / 1e3, b * 1e-6, 82e-6, 60e-6)["model_pct"] for q in T.itertuples()]))["spearman"] for b in (60, 80, 100)}
r["model_regime_counts"] = T.regime.value_counts().to_dict()
r["measured_mean_pct_by_model_regime"] = T.groupby("regime").porosity_pct.mean().round(2).to_dict()
r["porosity_vs_keyhole_number_spearman"] = round(float(spearmanr(T.porosity_pct[T.lof_pct < 0.5], T.Ke[T.lof_pct < 0.5])[0]), 2)
r["porosity_vs_speed_spearman"] = round(float(spearmanr(T.porosity_pct[T.lof_pct < 0.5], T.speed_mm_s[T.lof_pct < 0.5])[0]), 2)
# 316L: the authors label each sample; the model's regime against that label
lab = S.defect.replace({"balling": "other", "dense": "desirable"})
r2 = res["316L (Anwar et al. 2025, Concept Laser M2, XCT)"]
r2["regime_agreement"] = {"lack_of_fusion_found": f"{int(((lab == 'lack_of_fusion') & (S.regime == 'lack_of_fusion')).sum())} of {int((lab == 'lack_of_fusion').sum())}",
                          "dense_found": f"{int(((lab == 'desirable') & (S.regime == 'desirable')).sum())} of {int((lab == 'desirable').sum())}",
                          "balling_rows_called_desirable": int(((lab == 'other') & (S.regime == 'desirable')).sum())}
# empirical fit (NOT used by the package): log10 porosity = a + b log10 P + c log10 v on the rows the model does not call lack of fusion
K = T[(T.lof_pct < 0.5) & (T.set != 37)]
X = np.column_stack([np.ones(len(K)), np.log10(K.power_W), np.log10(K.speed_mm_s)]); y = np.log10(np.maximum(K.porosity_pct, FLOOR))
coef = np.linalg.lstsq(X, y, rcond=None)[0]
loo = np.array([X[i] @ np.linalg.lstsq(np.delete(X, i, 0), np.delete(y, i), rcond=None)[0] for i in range(len(K))])
Xk = np.column_stack([np.ones(len(K)), np.log10(K.Ke)])
loo_k = np.array([Xk[i] @ np.linalg.lstsq(np.delete(Xk, i, 0), np.delete(y, i), rcond=None)[0] for i in range(len(K))])
r["empirical_fit_keyhole_rows"] = {"rows": int(len(K)), "excluded": "rows the model calls lack of fusion, and set 37 (475 W, 1.6 m/s, 4.7 %)",
    "log10_porosity_pct = a + b log10(P/W) + c log10(v/(mm/s))": [round(float(c), 2) for c in coef],
    "leave_one_out_rms_log10_error": round(float(np.sqrt(np.mean((loo - y) ** 2))), 2),
    "same_with_keyhole_number_only": round(float(np.sqrt(np.mean((loo_k - y) ** 2))), 2),
    "constant_only": round(float(np.sqrt(np.mean((y - y.mean()) ** 2)) * len(K) / (len(K) - 1)), 2)}
# vendor parameter sets that are known to give dense parts on an EOS M290 (values as widely quoted in the literature)
NOMINAL = {"Ti-6Al-4V": (280.0, 1.2, 140e-6, 30e-6), "IN718": (285.0, 0.96, 110e-6, 40e-6), "316L": (195.0, 1.083, 90e-6, 20e-6)}
res["vendor nominal sets on a 100 um beam (should be dense)"] = {k: {kk: (round(vv, 2) if isinstance(vv, float) else vv) for kk, vv in model(k, P_, v_, 100e-6, h_, t_).items()} for k, (P_, v_, h_, t_) in NOMINAL.items()}
json.dump(res, open(f"{out_dir}/porosity_validation.json", "w"), indent=1)
T.round(3).to_csv(f"{out_dir}/porosity_validation_ti64.csv", index=False); S.round(3).to_csv(f"{out_dir}/porosity_validation_316l.csv", index=False)

fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
P, V = np.linspace(60, 520, 24), np.linspace(350, 1700, 19)
code = np.array([[{"lack_of_fusion": 0, "desirable": 1, "keyhole": 2}[model("Ti-6Al-4V", p, v / 1e3, BEAM_TI, 82e-6, 60e-6)["regime"]] for v in V] for p in P])
ax[0].pcolormesh(V, P, code, cmap=matplotlib.colors.ListedColormap(["#c6d4e6", "#cfe5cb", "#f2c9c9"]), vmin=-.5, vmax=2.5, shading="nearest")
sc = ax[0].scatter(T.speed_mm_s, T.power_W, c=np.log10(np.maximum(T.porosity_pct, FLOOR)), s=30 + 50 * np.sqrt(T.porosity_pct), cmap="magma_r", edgecolor="k", lw=0.5, vmin=-2, vmax=0.7)
cb = fig.colorbar(sc, ax=ax[0]); cb.set_ticks([-2, -1, 0, np.log10(5)]); cb.set_ticklabels(["0.01", "0.1", "1", "5"]); cb.set_label("measured CT porosity (%)")
ax[0].set(xlabel="scan speed (mm/s)", ylabel="laser power (W)", title="Ti-6Al-4V: measured porosity over the model's regimes")
for txt, xy in (("model: lack of fusion", (1150, 110)), ("model: keyhole", (1050, 440))): ax[0].text(*xy, txt, fontsize=8, color="0.25")
ax[0].text(0.02, 0.02, "the model leaves no dense window here;\nCT finds < 0.1 % at 1000-1600 mm/s", transform=ax[0].transAxes, fontsize=7, color="0.2")
for a_, D, name in ((ax[1], T, "Ti-6Al-4V (35 CT values)"), (ax[2], S, "316L (13 CT values)")):
    for reg, col in (("lack_of_fusion", "#4C78A8"), ("desirable", "#59A14F"), ("keyhole", "#E15759")):
        d = D[D.regime == reg]; a_.loglog(np.maximum(d.porosity_pct, FLOOR), np.maximum(d.model_pct, FLOOR), "o", color=col, mec="k", mew=0.4, label=f"model regime: {reg.replace('_', ' ')}")
    a_.plot([FLOOR, 60], [FLOOR, 60], "k-", lw=0.8); a_.plot([FLOOR, 60], [3 * FLOOR, 180], "k:", lw=0.6); a_.plot([FLOOR, 60], [FLOOR / 3, 20], "k:", lw=0.6)
    a_.set(xlim=(FLOOR * 0.7, 60), ylim=(FLOOR * 0.7, 60), xlabel="measured porosity (%)", ylabel="model porosity (%)", title=name); a_.legend(fontsize=7, loc="upper left")
    a_.text(0.97, 0.04, "values below 0.01 % drawn at 0.01 %\ndotted: factor of 3", transform=a_.transAxes, ha="right", fontsize=7, color="0.3")
fig.tight_layout(); fig.savefig(f"{out_dir}/porosity_validation.png", dpi=130)
print(json.dumps(res, indent=1))

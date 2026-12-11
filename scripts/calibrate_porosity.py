"""Fit the three pore-model corrections to half of the Ti-6Al-4V CT values and test on the other half.

Usage: python scripts/calibrate_porosity.py [out_dir]
Corrections (openlpbf.pores.PoreCalibration): a powder-bed absorptivity factor, a fill factor on the geometric
lack-of-fusion fraction, and a keyhole law 10^a Ke^b v^c. Loss: RMS error of log10 porosity (values below 0.01 %
set to 0.01 %). One fixed split is reported in full, and 200 random splits give the spread. The fitted model is
then applied, unchanged, to the 316L CT values and to three vendor parameter sets it never saw.
"""
import json, sys
import numpy as np, pandas as pd
from scipy.optimize import least_squares
from scipy.stats import spearmanr
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import openlpbf as ol
from openlpbf.pores import PoreCalibration

out_dir = sys.argv[1] if len(sys.argv) > 1 else "docs/validation"
FLOOR, FACTORS = 0.01, (1.0, 1.15, 1.3, 1.45, 1.6, 1.8)
T = pd.read_csv("docs/validation/data/porosity_ti64_luo2023.csv", comment="#"); BEAM = 80e-6
ti = ol.get_material("Ti-6Al-4V"); y = np.log10(np.maximum(T.porosity_pct.values, FLOOR)); v = T.speed_mm_s.values / 1e3

# pool-dependent terms for each absorptivity factor: geometric unmelted fraction (%) and keyhole number
U, KE = {}, {}
for f in FACTORS:
    rows = [PoreCalibration(f).porosity(ti, r.power_W, r.speed_mm_s / 1e3, BEAM, 82e-6, 60e-6) for r in T.itertuples()]
    U[f] = np.array([100 * r[0] for r in rows]); KE[f] = np.array([r[2].keyhole_number for r in rows])

def predict(f, x):
    fill, a, b, c = x
    return fill * U[f] + 10.0 ** a * KE[f] ** b * v ** c

def fit(idx):
    best = None
    for f in FACTORS:
        res = lambda x: np.log10(np.maximum(predict(f, x)[idx], FLOOR)) - y[idx]
        for x0 in ((0.2, 0.0, 1.0, -2.0), (0.05, -1.0, 0.0, -4.0)):
            r = least_squares(res, x0, bounds=([0.0, -6.0, -4.0, -10.0], [1.0, 4.0, 8.0, 4.0]))
            if best is None or r.cost < best[2]: best = (f, r.x, r.cost)
    return best[0], best[1]

def rms(pred, idx): return float(np.sqrt(np.mean((np.log10(np.maximum(pred[idx], FLOOR)) - y[idx]) ** 2)))
def within(pred, idx, k): return float(np.mean(np.abs(np.log10(np.maximum(pred[idx], FLOOR)) - y[idx]) < np.log10(k)))

old = np.array([100 * sum(PoreCalibration().porosity(ti, r.power_W, r.speed_mm_s / 1e3, BEAM, 82e-6, 60e-6)[:2]) for r in T.itertuples()])
rng = np.random.default_rng(0); perm = rng.permutation(len(T)); train, test = np.sort(perm[:18]), np.sort(perm[18:])
f, x = fit(train); pred = predict(f, x)
res = {"data": "35 XCT porosity values, Ti-6Al-4V, doi:10.1016/j.dib.2023.108911; beam diameter assumed 80 um", "floor_pct": FLOOR,
       "fixed_split": {"train_sets": T.set.values[train].tolist(), "test_sets": T.set.values[test].tolist(),
                       "fitted": {"absorptivity_factor": f, "lof_fill": round(float(x[0]), 3), "keyhole_law_a_b_c": [round(float(k), 3) for k in x[1:]]},
                       "train": {"rms_log10": round(rms(pred, train), 2), "within_factor_2": round(within(pred, train, 2), 2)},
                       "test": {"rms_log10": round(rms(pred, test), 2), "within_factor_2": round(within(pred, test, 2), 2), "within_factor_3": round(within(pred, test, 3), 2),
                                "spearman": round(float(spearmanr(pred[test], T.porosity_pct.values[test])[0]), 2)},
                       "test_before_the_fixes": {"rms_log10": round(rms(old, test), 2), "within_factor_2": round(within(old, test, 2), 2), "within_factor_3": round(within(old, test, 3), 2),
                                                 "spearman": round(float(spearmanr(old[test], T.porosity_pct.values[test])[0]), 2)},
                       "test_constant_baseline_rms_log10": round(float(np.sqrt(np.mean((y[test] - y[train].mean()) ** 2))), 2)}}
# spread over random splits
R, R_old, R_const, W2, FA = [], [], [], [], []
for s in range(200):
    pm = np.random.default_rng(100 + s).permutation(len(T)); tr, te = pm[:18], pm[18:]
    fs, xs = fit(tr); ps = predict(fs, xs)
    R.append(rms(ps, te)); R_old.append(rms(old, te)); R_const.append(float(np.sqrt(np.mean((y[te] - y[tr].mean()) ** 2)))); W2.append(within(ps, te, 2)); FA.append(fs)
q = lambda a: [round(float(k), 2) for k in np.percentile(a, [25, 50, 75])]
res["200_random_splits_test"] = {"rms_log10_quartiles": q(R), "before_the_fixes": q(R_old), "constant_baseline": q(R_const), "within_factor_2_quartiles": q(W2),
                                 "share_of_splits_better_than_constant": round(float(np.mean(np.array(R) < np.array(R_const))), 2),
                                 "absorptivity_factor_chosen": {str(k): int(np.sum(np.array(FA) == k)) for k in FACTORS}}
# fit on all 35 for the package, then apply unchanged to data it never saw
fa, xa = fit(np.arange(len(T))); cal = PoreCalibration(fa, float(xa[0]), tuple(float(k) for k in xa[1:]), "fitted to 35 Ti-6Al-4V CT values (Data in Brief 2023, doi:10.1016/j.dib.2023.108911)")
res["fit_on_all_35"] = {"absorptivity_factor": fa, "lof_fill": round(float(xa[0]), 3), "keyhole_law_a_b_c": [round(float(k), 3) for k in xa[1:]], "rms_log10": round(rms(predict(fa, xa), np.arange(len(T))), 2)}
S = pd.read_csv("docs/validation/data/porosity_316l_anwar2025.csv", comment="#"); meas = 100 - S.density_pct.values; steel = ol.get_material("316L")
new = np.array([100 * sum(cal.porosity(steel, r.power_W, r.speed_mm_s / 1e3, 125e-6, 70e-6, 50e-6)[:2]) for r in S.itertuples()])
was = np.array([100 * sum(PoreCalibration().porosity(steel, r.power_W, r.speed_mm_s / 1e3, 125e-6, 70e-6, 50e-6)[:2]) for r in S.itertuples()])
lg = lambda a: np.log10(np.maximum(a, FLOOR))
res["transfer_to_316L_CT (not fitted)"] = {"rms_log10": round(float(np.sqrt(np.mean((lg(new) - lg(meas)) ** 2))), 2), "before": round(float(np.sqrt(np.mean((lg(was) - lg(meas)) ** 2))), 2),
    "within_factor_3": round(float(np.mean(np.abs(lg(new) - lg(meas)) < np.log10(3))), 2), "spearman": round(float(spearmanr(new, meas)[0]), 2), "model_pct": [round(float(k), 2) for k in new], "measured_pct": [round(float(k), 2) for k in meas]}
NOM = {"Ti-6Al-4V": (280.0, 1.2, 140e-6, 30e-6), "IN718": (285.0, 0.96, 110e-6, 40e-6), "316L": (195.0, 1.083, 90e-6, 20e-6)}
res["vendor_sets_100um_beam (should be dense; not fitted)"] = {}
for k, (P_, v_, h_, t_) in NOM.items():
    lo, ke, pool = cal.porosity(ol.get_material(k), P_, v_, 100e-6, h_, t_)
    res["vendor_sets_100um_beam (should be dense; not fitted)"][k] = {"lack_of_fusion_pct": round(100 * lo, 3), "keyhole_pct": round(100 * ke, 3), "pool_width_um": round(pool.width * 1e6), "pool_depth_um": round(pool.depth * 1e6)}
json.dump(res, open(f"{out_dir}/porosity_calibration.json", "w"), indent=1)

fig, ax = plt.subplots(1, 3, figsize=(15, 4.6)); m = T.porosity_pct.values
for a_, p_, name in ((ax[0], old, "before the fixes"), (ax[1], pred, "after: fitted on 18, tested on 17")):
    a_.loglog(np.maximum(m[train], FLOOR), np.maximum(p_[train], FLOOR), "o", color="0.7", mec="k", mew=0.3, label="fitted on (18)")
    a_.loglog(np.maximum(m[test], FLOOR), np.maximum(p_[test], FLOOR), "o", color="#E15759", mec="k", mew=0.4, label="held out (17)")
    a_.plot([FLOOR, 60], [FLOOR, 60], "k-", lw=0.8); a_.plot([FLOOR, 60], [2 * FLOOR, 120], "k:", lw=0.6); a_.plot([FLOOR, 60], [FLOOR / 2, 30], "k:", lw=0.6)
    a_.set(xlim=(FLOOR * 0.7, 60), ylim=(FLOOR * 0.7, 60), xlabel="measured CT porosity (%)", ylabel="model porosity (%)", title=f"Ti-6Al-4V, {name}"); a_.legend(fontsize=8, loc="upper left")
ax[1].text(0.97, 0.04, "dotted: factor of 2", transform=ax[1].transAxes, ha="right", fontsize=7, color="0.3")
ax[2].hist(R_old, bins=20, alpha=0.6, color="0.6", label="before the fixes"); ax[2].hist(R_const, bins=20, alpha=0.6, color="#F2CF5B", label="constant (no model)"); ax[2].hist(R, bins=20, alpha=0.7, color="#4C78A8", label="after the fixes")
ax[2].set(xlabel="held-out RMS error of log10 porosity", ylabel="splits (of 200)", title="200 random half-and-half splits"); ax[2].legend(fontsize=8)
fig.tight_layout(); fig.savefig(f"{out_dir}/porosity_calibration.png", dpi=130)
print(json.dumps(res, indent=1))

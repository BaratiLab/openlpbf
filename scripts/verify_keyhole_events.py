"""How well do the models tell when a keyhole forms? Checked against the mode labels in MeltpoolNet.

Usage:  python scripts/verify_keyhole_events.py /path/to/MeltpoolNet/Data cache_dir

Rows: every second row of the fixed 140-row labelled sample used in
validate_keyhole.py (316L and Ti-6Al-4V; 70 rows). "Keyhole event" here means
the source paper labelled the track keyhole; the data set holds no time-resolved
keyhole or pore events. Criteria compared:

* keyhole number Ke (Gan et al. 2021) with thresholds 1.4 (onset) and 6 (unstable);
* the cavity model's own outcome: its mode, and cavity depth over beam diameter;
* for reference, what the measurement itself says: depth / width > 0.5.

AUC is the probability that a keyhole-labelled row scores higher than another
row (0.5 is chance). "Best threshold" is chosen on these same rows, so it is an
upper bound, not a test.
"""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

import openlpbf as ol
from openlpbf.detailed import keyhole_track
from openlpbf.meltpool.calibrate import load_meltpoolnet

data, cache = Path(sys.argv[1]), Path(sys.argv[2])
cache.mkdir(exist_ok=True)
f = cache / "keyhole_events.csv"
if not f.exists():
    df = load_meltpoolnet(data / "meltpoolnet_regression.csv")
    df = df[(df["depth"] > 0) & df["material"].isin(["316L", "Ti-6Al-4V"]) & df["mode"].notna()]
    df = pd.concat([g.sample(min(len(g), 35), random_state=0)
                    for mat in ("316L", "Ti-6Al-4V") for g in (df[(df["material"] == mat) & (df["mode"] == "keyhole")],
                                                              df[(df["material"] == mat) & (df["mode"] != "keyhole")])]
                   ).reset_index(drop=True).iloc[1::2]
    rows = []
    for r in df.itertuples():
        m = ol.get_material(r.material)
        k = keyhole_track(m, r.power, r.speed, r.beam_diameter, max_cells=25_000)
        rows.append(dict(material=r.material, label=r.mode, power=r.power, speed=r.speed, beam=r.beam_diameter, depth=r.depth,
                         width=getattr(r, "width", np.nan), ke=ol.keyhole_number(m.near_melting(), r.power, r.speed, r.beam_diameter),
                         cav_depth=k.cavity_depth, cav_width=k.cavity_width, pool_depth=k.pool.depth, a_eff=k.absorptivity, mode=k.mode))
    pd.DataFrame(rows).to_csv(f, index=False)
d = pd.read_csv(f)
y = (d["label"] == "keyhole").to_numpy()


def auc(score):
    s = np.asarray(score, float)
    pos, neg = s[y], s[~y]
    return float(((pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()) / (len(pos) * len(neg)))


def at(pred):
    pred = np.asarray(pred, bool)
    tpr, tnr = (pred & y).sum() / y.sum(), (~pred & ~y).sum() / (~y).sum()
    return dict(keyhole_rows_caught=round(float(tpr), 2), other_rows_cleared=round(float(tnr), 2),
                balanced_accuracy=round(float(0.5 * (tpr + tnr)), 2))


def best(score):
    s = np.asarray(score, float)
    cands = np.unique(s)
    res = [(at(s > c)["balanced_accuracy"], float(c)) for c in cands]
    b = max(res)
    return dict(threshold=round(b[1], 3), balanced_accuracy=b[0])


aspect_meas = (d["depth"] / d["width"]).to_numpy()
has_w = np.isfinite(aspect_meas) & (d["width"].to_numpy() > 0)
cav_rel = (d["cav_depth"] / d["beam"]).to_numpy()
report = {
    "rows": int(len(d)), "keyhole_labelled": int(y.sum()), "labels_among_the_rest": d["label"][~y].value_counts().to_dict(),
    "keyhole_number": {"auc": round(auc(d["ke"]), 2), "threshold_6_unstable": at(d["ke"] > 6.0),
                       "threshold_1.4_onset": at(d["ke"] > 1.4), "best_threshold_in_sample": best(d["ke"])},
    "cavity_model": {"auc_cavity_depth_over_beam": round(auc(cav_rel), 2), "mode_is_keyhole": at(d["mode"] == "keyhole"),
                     "any_cavity": at(d["cav_depth"] > 0), "best_threshold_in_sample_depth_over_beam": best(cav_rel)},
    "measurement_itself": {"rows_with_width": int(has_w.sum()),
                           "keyhole_labelled_with_depth_over_width_above_0.5":
                               round(float((aspect_meas[has_w & y] > 0.5).mean()), 2) if (has_w & y).any() else None,
                           "other_rows_with_depth_over_width_above_0.5":
                               round(float((aspect_meas[has_w & ~y] > 0.5).mean()), 2) if (has_w & ~y).any() else None},
    "keyhole_number_medians": {"keyhole_labelled": round(float(np.median(d["ke"][y])), 1), "others": round(float(np.median(d["ke"][~y])), 1)}}
out = Path(__file__).resolve().parents[1] / "docs" / "validation"
(out / "keyhole_events_check.json").write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
rng = np.random.default_rng(0)
for ax, (score, name, lines) in zip(axes, ((d["ke"].to_numpy(), "keyhole number Ke", ((1.4, "onset 1.4"), (6.0, "unstable 6"))),
                                           (np.maximum(cav_rel, 3e-3), "cavity depth / beam diameter (cavity model)", ()))):
    for k, (sel, lab, col) in enumerate(((y, "labelled keyhole", "#E15759"), (~y, "other labels", "#4C78A8"))):
        ax.scatter(score[sel], k + rng.uniform(-0.18, 0.18, sel.sum()), s=16, color=col, alpha=0.7, label=lab)
    for v, t in lines:
        ax.axvline(v, color="0.4", lw=0.8, ls="--"); ax.text(v, 1.42, t, fontsize=8, ha="center")
    ax.set(xscale="log", yticks=[0, 1], yticklabels=["keyhole", "other"], ylim=(-0.5, 1.6), xlabel=name)
    ax.grid(alpha=0.3, axis="x", which="both")
fig.suptitle("Can the models tell which tracks were labelled keyhole? (70 literature tracks, 316L and Ti-6Al-4V)", fontsize=9)
fig.tight_layout()
fig.savefig(out / "keyhole_events_check.png", dpi=150)

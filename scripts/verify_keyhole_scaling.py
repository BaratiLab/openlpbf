"""Compare the cavity model's vapour-cavity depth and onset with the Gan et al. (2021) keyhole scaling law.

Usage:  python scripts/verify_keyhole_scaling.py out_dir

Gan et al. (Nat. Commun. 12, 2379) fitted X-ray imaging of keyholes in Ti-6Al-4V,
316 steel and Al6061 with  depth / r0 = 0.4 (Ke - 1.4),  where
Ke = eta P / ((Tl - T0) pi rho cp sqrt(alpha V r0^3)): no cavity below Ke = 1.4.
Here Ke is evaluated with eta = 0.30, the cavity model's per-hit absorptivity,
and near-melting properties. The absorptivity Gan et al. used for each alloy
was not re-checked, so the horizontal position of this comparison carries that
uncertainty; the slope and the existence of a threshold do not.
"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np

import openlpbf as ol
from openlpbf.detailed import keyhole_track

out = Path(sys.argv[1]); out.mkdir(exist_ok=True)
BEAM, ETA = 100e-6, 0.30
CASES = [(a, p, v) for a in ("316L", "Ti-6Al-4V") for v in (0.4, 0.8, 1.2) for p in (80.0, 140.0, 200.0, 280.0, 360.0)]


def run(case):
    alloy, p, v = case
    m = ol.get_material(alloy)
    r = keyhole_track(m, p, v, BEAM, max_cells=25_000)
    ke = ol.keyhole_number(m.near_melting(), p, v, BEAM, ETA)
    return dict(alloy=alloy, power=p, speed=v, ke=ke, cavity_over_r0=r.cavity_depth / (BEAM / 2), mode=r.mode,
                absorbed=r.absorptivity, law=max(0.4 * (ke - 1.4), 0.0))


if __name__ == "__main__":
    f = out / "keyhole_scaling.json"
    if not f.exists():
        with Pool(2) as pool:
            f.write_text(json.dumps(pool.map(run, CASES, chunksize=1), indent=1))
    rows = json.loads(f.read_text())
    ke, cav, law = (np.array([r[k] for r in rows]) for k in ("ke", "cavity_over_r0", "law"))
    open_ = cav > 0
    deep = law > 0.5
    slope = float(np.polyfit(ke[open_], cav[open_], 1)[0]) if open_.sum() > 2 else float("nan")
    summary = dict(runs=len(rows), largest_ke_without_cavity=round(float(ke[~open_].max()), 2) if (~open_).any() else None,
                   smallest_ke_with_cavity=round(float(ke[open_].min()), 2), law_onset=1.4,
                   fitted_slope_of_model=round(slope, 2), law_slope=0.4,
                   median_ratio_model_over_law_where_law_exceeds_half_radius=round(float(np.median(cav[deep] / law[deep])), 2),
                   ratio_range=[round(float((cav[deep] / law[deep]).min()), 2), round(float((cav[deep] / law[deep]).max()), 2)])
    (out / "keyhole_scaling_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5.6, 4.2))
    for alloy, c in (("316L", "#4C78A8"), ("Ti-6Al-4V", "#F58518")):
        s = [r for r in rows if r["alloy"] == alloy]
        ax.scatter([r["ke"] for r in s], [r["cavity_over_r0"] for r in s], color=c, s=26, label=f"cavity model, {alloy}")
    x = np.linspace(0, max(ke) * 1.05, 50)
    ax.plot(x, np.maximum(0.4 * (x - 1.4), 0), "k-", lw=1.2, label="Gan et al. 2021: 0.4 (Ke - 1.4)")
    ax.set(xlabel="keyhole number Ke (eta = 0.30)", ylabel="cavity depth / beam radius", title="Vapour-cavity depth against the X-ray scaling law")
    ax.grid(alpha=0.3); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out / "keyhole_scaling.png", dpi=150)

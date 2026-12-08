"""Blade-gap sweep with the 3D spreading model, compared with published ranges.

Usage:  python scripts/spreading_study.py out_dir [speed m/s] [length m] [width m] [seed] [gap/d90 ...]
        python scripts/spreading_study.py out_dir plot

Spreads the default 15-45 um powder at several blade gaps and records the
packing fraction, coverage and roughness of the layer. Each run is cached in
out_dir; "plot" draws every sweep found there.

The figure in docs/validation was made with
    out 0.1 0.8e-3 0.3e-3 7 1 1.5 2 3 4      (about 30 min)
    out 0.03 0.5e-3 0.2e-3 1 1 2 4           (about 25 min)
"""
import json
import pickle
import sys
import time
from pathlib import Path

import openlpbf as ol

out = Path(sys.argv[1])
out.mkdir(exist_ok=True)

if sys.argv[2:3] == ["plot"]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.5, 3.9))
    a.axhspan(0.25, 0.45, color="0.85", label="reported for 60-180 um layers (reviewed in Prog. Addit. Manuf. 2020)")
    a.axhspan(0.44, 0.56, color="0.7", label="measured on a machine (Wischeropp et al. 2019)")
    for f, color in zip(sorted(out.glob("spreading_*.json")), ("#E15759", "#4C78A8", "#59A14F")):
        rows = json.loads(f.read_text())
        label = f"this model, blade at {rows[0]['speed'] * 1e3:.0f} mm/s"
        x = [r["gap_over_d90"] for r in rows]
        a.plot(x, [r["packing_fraction"] for r in rows], "o-", color=color, label=label)
        b.plot(x, [r["coverage"] for r in rows], "o-", color=color, label=label)
    a.set(xlabel="blade gap / d90", ylabel="packing fraction (solid volume / gap volume)", ylim=(0, 0.6),
          title="Layer packing fraction")
    b.set(xlabel="blade gap / d90", ylabel="fraction of plate shadowed by particles", ylim=(0, 1.02),
          title="Coverage")
    a.legend(fontsize=6.5, loc="upper left")
    for ax in (a, b):
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "spreading_gap_sweep.png", dpi=150)
    sys.exit()

speed = float(sys.argv[2]) if len(sys.argv) > 2 else 0.1
length = float(sys.argv[3]) if len(sys.argv) > 3 else 0.8e-3
width = float(sys.argv[4]) if len(sys.argv) > 4 else 0.3e-3
seed = int(sys.argv[5]) if len(sys.argv) > 5 else 7
ratios = [float(v) for v in sys.argv[6:]] or [1.0, 1.5, 2.0, 3.0, 4.0]
powder = ol.PowderSpec()
rows = []
for ratio in ratios:
    gap = ratio * powder.d90
    f = out / f"gap_{gap * 1e6:.0f}_v{speed:g}.pkl"
    if not f.exists():
        t = time.time()
        res = ol.spread_patch_3d(powder, ol.Recoater(speed=speed), gap=gap, length=length, width=width, seed=seed,
                                 max_steps=2_000_000)
        pickle.dump((res, time.time() - t), open(f, "wb"))
    res, seconds = pickle.load(open(f, "rb"))
    rows.append(dict(speed=speed, gap_um=round(gap * 1e6, 1), gap_over_d90=ratio,
                     packing_fraction=round(res.packing_fraction, 3),
                     packing_std_cells=round(float(res.packing_map.std()), 3), coverage=round(res.coverage, 3),
                     mean_height_um=round(res.mean_height * 1e6, 1), roughness_um=round(res.roughness * 1e6, 1),
                     particles_in_window=res.n_deposited, particles=res.n_total, completed=res.completed,
                     steps=res.steps, seconds=round(seconds)))
    print(rows[-1], flush=True)
(out / f"spreading_v{speed:g}.json").write_text(json.dumps(rows, indent=2))

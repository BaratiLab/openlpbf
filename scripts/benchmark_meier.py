"""Repeat the non-cohesive recoating case of Meier et al. (2019) with the 3D spreading model.

Usage:  python scripts/benchmark_meier.py out_dir [stiffness N/m]

Reference: C. Meier, R. Weissbach, J. Weinberg, W. A. Wall, A. J. Hart, "Critical
influences of particle size and adhesion on the powder layer uniformity in metal
additive manufacturing", J. Mater. Process. Technol. 266 (2019), arXiv:1804.06822.
Their case: plasma-atomized Ti-6Al-4V, D10/D50/D90 = 20/34/44 um, friction 0.4,
restitution 0.4, no cohesion, nominal layer t0 = 150 um (3 x 50 um), blade at
10 mm/s. Stated in their text: packing fraction "almost 60 %" (normalized by the
actual mean layer height, 100 um bins) and mean layer height about 90 % of t0;
at 100 mm/s the mean layer height is less than half of t0.

Differences here: a 0.6 x 0.2 mm window instead of 3 x 1 mm, sizes truncated at
17-51 um instead of 20-44 um, a rough plate, no adhesion to blade or plate, and
a different contact stiffness.
"""
import json
import pickle
import sys
import time
from multiprocessing import Pool
from pathlib import Path
import numpy as np

import openlpbf as ol

out = Path(sys.argv[1])
out.mkdir(exist_ok=True)
stiffness = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
T0 = 150e-6
powder = ol.PowderSpec(d10=20e-6, d50=34e-6, d90=44e-6, density=4430.0, friction=0.4, restitution=0.4,
                       source="Meier et al. 2019, plasma-atomized Ti-6Al-4V")


def run(case):
    speed, seed = case
    f = out / f"v{speed:g}_seed{seed}_k{stiffness:g}.pkl"
    if not f.exists():
        t = time.time()
        res = ol.spread_patch_3d(powder, ol.Recoater(speed=speed), gap=T0, length=0.6e-3, width=0.2e-3,
                                 stiffness=stiffness, seed=seed, cell=100e-6, max_steps=4_000_000)
        pickle.dump((res, time.time() - t), open(f, "wb"))
    res, seconds = pickle.load(open(f, "rb"))
    by_height = res.packing_map * res.gap / max(res.mean_surface_height, 1e-12)
    row = dict(speed=speed, seed=seed, stiffness=stiffness, completed=res.completed,
               mean_height_over_t0=round(res.mean_surface_height / T0, 3),
               packing_by_height=round(res.packing_by_height, 3),
               packing_by_height_std_bins=round(float(by_height.std()), 3),
               packing_by_t0=round(res.packing_fraction, 3), coverage=round(res.coverage, 3),
               particles_in_window=res.n_deposited, seconds=round(seconds))
    print(row, flush=True)
    return row


if __name__ == "__main__":
    cases = [(0.01, s) for s in (1, 2, 3)] + [(0.1, s) for s in (1, 2, 3)]
    with Pool(2) as pool:
        rows = pool.map(run, cases, chunksize=1)
    summary = {}
    for speed in (0.01, 0.1):
        sel = [r for r in rows if r["speed"] == speed]
        summary[f"{speed * 1e3:.0f} mm/s"] = {
            k: dict(mean=round(float(np.mean([r[k] for r in sel])), 3),
                    seed_std=round(float(np.std([r[k] for r in sel], ddof=1)), 3))
            for k in ("mean_height_over_t0", "packing_by_height", "packing_by_t0", "coverage")}
    (out / f"meier_benchmark_k{stiffness:g}.json").write_text(json.dumps(dict(runs=rows, summary=summary), indent=2))
    print(json.dumps(summary, indent=2))

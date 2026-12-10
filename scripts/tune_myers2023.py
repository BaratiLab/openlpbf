"""Stage-1 tuning of the flow solver against Myers et al. (2023): absorptivity and evaporation coefficient.

Usage:  python scripts/tune_myers2023.py out_dir

Fit set: 316L, 1.0 m/s, 150 / 300 / 450 W. Held out: 300 W at 0.4 and 1.6 m/s.
Target: the measured peak surface temperature, stated in the paper as 3300 K
to 3700 K, rising with power. The score of a parameter pair is the mean
distance of the model peak from that band over the fit set.
"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np

import openlpbf as ol
from openlpbf.detailed import melt_pool_flow

out = Path(sys.argv[1]); out.mkdir(exist_ok=True)
LO, HI = 3300.0, 3700.0
A_GRID, C_GRID = (0.10, 0.15, 0.20, 0.30), (0.5, 1.0, 1.22)
FIT, TEST = ((150.0, 1.0), (300.0, 1.0), (450.0, 1.0)), ((300.0, 0.4), (300.0, 1.6))


def run(case):
    a, c, p, v = case
    f = out / f"A{a}_C{c}_{p:.0f}_{v}.json"
    if not f.exists():
        r = melt_pool_flow(ol.get_material("316L"), p, v, 100e-6, a, preheat=299.0, evaporation_coefficient=c, max_cells=40_000)
        line = r.T[:, 0, 0]
        hot = np.where(line >= 2050.0)[0]
        f.write_text(json.dumps(dict(a=a, c=c, power=p, speed=v, peak=r.peak_temperature, width=r.pool.width, depth=r.pool.depth,
                                     tail=float(-r.x[hot[0]]) if hot.size else 0.0, evap=r.evaporated_power,
                                     absorbed=r.absorbed_power, recoil_over_cap=r.peak_recoil_pressure / r.capillary_pressure)))
    return json.loads(f.read_text())


def miss(peak):
    return max(LO - peak, 0.0, peak - HI)


if __name__ == "__main__":
    grid = [(a, c, p, v) for a in A_GRID for c in C_GRID for p, v in FIT]
    with Pool(2) as pool:
        rows = pool.map(run, grid, chunksize=1)
    table = []
    for a in A_GRID:
        for c in C_GRID:
            sel = [r for r in rows if r["a"] == a and r["c"] == c]
            table.append(dict(absorptivity=a, evaporation_coefficient=c, peaks_K=[round(r["peak"]) for r in sel],
                              mean_miss_K=round(float(np.mean([miss(r["peak"]) for r in sel]))),
                              rises_with_power=bool(sel[0]["peak"] < sel[1]["peak"] < sel[2]["peak"]),
                              depth_um=[round(r["depth"] * 1e6) for r in sel], width_um=[round(r["width"] * 1e6) for r in sel],
                              tail_above_2050K_um=[round(r["tail"] * 1e6) for r in sel]))
    physical = [t for t in table if t["evaporation_coefficient"] <= 1.22]
    best = min(physical, key=lambda t: t["mean_miss_K"])
    with Pool(2) as pool:
        held = pool.map(run, [(best["absorptivity"], best["evaporation_coefficient"], p, v) for p, v in TEST], chunksize=1)
    result = dict(grid=table, best=best, held_out=[dict(power=r["power"], speed=r["speed"], peak_K=round(r["peak"]), miss_K=round(miss(r["peak"])),
                                                        depth_um=round(r["depth"] * 1e6), tail_above_2050K_um=round(r["tail"] * 1e6)) for r in held])
    (out / "tuning_stage1.json").write_text(json.dumps(result, indent=1))
    for t in table:
        print(t)
    print("best", best); print("held out", result["held_out"])

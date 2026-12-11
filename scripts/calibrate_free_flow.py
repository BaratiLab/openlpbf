"""Fit the one numerical parameter of the dynamic free-surface solver (surface diffusivity) to measured track
cross-sections of Myers et al. (2023, supplementary Table S4), and report the held-out conditions.

Usage:  python scripts/calibrate_free_flow.py out_dir [cell_um]

Fit set: 300 W at 0.4, 1.0 and 1.6 m/s and 150 W at 1.0 m/s. Held out: 300 W at 0.7 m/s and 450 W at 1.0 m/s.
Score (the paper's own): mean of the absolute errors in cross-sectional area and in width-to-depth ratio.
Everything else is at its default: per-hit absorptivity 0.30, evaporation and recoil coefficients 1.
"""
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path
import numpy as np

import openlpbf as ol
from openlpbf.detailed.freeflow import melt_pool_free_flow

MEASURED = {(300.0, 0.4): (31500.0, 260.0, 197.0), (300.0, 0.7): (15700.0, 174.0, 121.0), (300.0, 1.0): (9350.0, 161.0, 78.9),
            (300.0, 1.6): (4550.0, 148.0, 45.2), (150.0, 1.0): (2310.0, 105.0, 31.0), (450.0, 1.0): (20500.0, 181.0, 155.0)}
FIT = [(300.0, 1.0), (300.0, 1.6), (150.0, 1.0), (300.0, 0.4)]
TEST = [(300.0, 0.7), (450.0, 1.0)]
out = Path(sys.argv[1]); out.mkdir(exist_ok=True)
CELL = float(sys.argv[2]) if len(sys.argv) > 2 else 8.0


def run(case):
    D, p, v = case
    f = out / f"D{D:g}_{p:.0f}_{v}_{CELL:g}.json"
    if not f.exists():
        t = time.time()
        try:
            r = melt_pool_free_flow(ol.get_material("316L"), p, v, 100e-6, preheat=299.0, dx=CELL * 1e-6, surface_diffusivity=D)
        except FloatingPointError:
            f.write_text(json.dumps(dict(D=D, power=p, speed=v, failed=True)))
            return json.loads(f.read_text())
        hot = np.where(r.surface_temperature[:, 0] >= 2050.0)[0]
        f.write_text(json.dumps(dict(D=D, power=p, speed=v, cell_um=CELL, depth=r.pool.depth * 1e6, width=r.pool.width * 1e6,
                                     area=r.section_area * 1e12, depression=r.depression_depth * 1e6,
                                     depression_std=r.depression_depth_std * 1e6, bead=r.bead_height * 1e6,
                                     absorptivity=r.absorptivity, peak=r.peak_temperature, vmax=r.max_speed,
                                     evaporated=r.evaporated_power, tail_2050=float(-r.x[hot[0]] * 1e6) if hot.size else 0.0,
                                     seconds=time.time() - t)))
    return json.loads(f.read_text())


def score(rows):
    e = []
    for r in rows:
        if r.get("failed"):
            return float("nan")
        a, w, d = MEASURED[(r["power"], r["speed"])]
        e.append(0.5 * (abs(r["area"] / a - 1) + abs((r["width"] / r["depth"]) / (w / d) - 1)))
    return float(np.mean(e))


if __name__ == "__main__":
    grid = [2e-6, 3e-6, 5e-6, 1e-5]
    with Pool(2) as pool:
        rows = pool.map(run, [(D, p, v) for p, v in FIT for D in grid], chunksize=1)
        table = {D: score([r for r in rows if r["D"] == D]) for D in grid}
        best = min((D for D in grid if table[D] == table[D]), key=lambda D: table[D])
        held = pool.map(run, [(best, p, v) for p, v in TEST], chunksize=1)
    result = dict(cell_um=CELL, fit_score_pct={f"{D:g}": round(100 * s, 1) for D, s in table.items()}, best_surface_diffusivity=best,
                  held_out_score_pct=round(100 * score(held), 1),
                  all_six_score_pct=round(100 * score([r for r in rows if r["D"] == best] + held), 1),
                  flow3d_best_all_six_score_pct=17.7, runs=rows + held,
                  measured={f"{p:.0f}W_{v}": dict(area=a, width=w, depth=d) for (p, v), (a, w, d) in MEASURED.items()})
    (out / f"free_flow_calibration_{CELL:g}um.json").write_text(json.dumps(result, indent=1))
    print(json.dumps({k: v for k, v in result.items() if k not in ("runs", "measured")}, indent=1))

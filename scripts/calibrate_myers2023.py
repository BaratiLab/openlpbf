"""Compare the melt-pool models with the measured track cross-sections of Myers et al. (2023), and recalibrate the cavity model.

Usage:  python scripts/calibrate_myers2023.py out_dir

Measured (their supplementary Table S4; 316L bare plate, 50 um spot radius, mean of six measurements per condition):
power W, speed m/s -> area um^2, width um, depth um. Fit set: four conditions; held out: 300 W at 0.7 m/s and
450 W at 1.0 m/s. The score is the paper's own: the mean of the absolute errors in cross-sectional area and in
width-to-depth ratio. Their best FLOW-3D fit scored 17.7 % over all six conditions (their Figure S1c).
"""
import dataclasses
import json
import sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np

import openlpbf as ol
from openlpbf import vapor
from openlpbf.detailed import keyhole_track

MEASURED = {(300.0, 0.4): (31500.0, 260.0, 197.0), (300.0, 0.7): (15700.0, 174.0, 121.0), (300.0, 1.0): (9350.0, 161.0, 78.9),
            (300.0, 1.6): (4550.0, 148.0, 45.2), (150.0, 1.0): (2310.0, 105.0, 31.0), (450.0, 1.0): (20500.0, 181.0, 155.0)}
FIT = [(300.0, 0.4), (300.0, 1.0), (300.0, 1.6), (150.0, 1.0)]
TEST = [(300.0, 0.7), (450.0, 1.0)]
out = Path(sys.argv[1]); out.mkdir(exist_ok=True)
BEAM, T0 = 100e-6, 299.0


def run(case):
    kf, a0, tb, p, v = case
    f = out / f"kf{kf}_a{a0}_{tb}_{p:.0f}_{v}.json"
    if not f.exists():
        m = ol.get_material("316L")
        if tb == "alloy":
            m = dataclasses.replace(m, boiling_point=vapor.boiling_temperature("316L"))
        r = keyhole_track(m, p, v, BEAM, a0, preheat=T0, liquid_k_factor=kf, max_cells=30_000)
        melted = ((r.T >= m.melting_point) | r.cavity).any(axis=0)            # (ny, nz) cross-section ever molten in the window
        f.write_text(json.dumps(dict(kf=kf, a0=a0, tb=tb, power=p, speed=v, depth=r.pool.depth * 1e6, width=r.pool.width * 1e6,
                                     area=2.0 * float(melted.sum()) * (r.dx * 1e6) ** 2, cavity=r.cavity_depth * 1e6,
                                     absorbed=r.absorptivity)))
    return json.loads(f.read_text())


def errors(row):
    area, width, depth = MEASURED[(row["power"], row["speed"])]
    return dict(area=abs(row["area"] / area - 1), ratio=abs((row["width"] / row["depth"]) / (width / depth) - 1),
                depth=row["depth"] / depth - 1, width=row["width"] / width - 1)


def score(rows):
    e = [errors(r) for r in rows]
    return float(np.mean([0.5 * (x["area"] + x["ratio"]) for x in e]))


if __name__ == "__main__":
    grid = [(kf, a0, tb) for kf in (3.0, 4.0, 5.0) for a0 in (0.25, 0.30) for tb in ("element", "alloy")]
    with Pool(2) as pool:
        rows = pool.map(run, [g + c for g in grid for c in FIT], chunksize=1)
    table = []
    for g in grid:
        sel = [r for r in rows if (r["kf"], r["a0"], r["tb"]) == g]
        e = [errors(r) for r in sel]
        table.append(dict(liquid_k_factor=g[0], absorptivity_per_hit=g[1], boiling_point=g[2], score_pct=round(100 * score(sel), 1),
                          depth_error_pct=[round(100 * x["depth"]) for x in e], width_error_pct=[round(100 * x["width"]) for x in e]))
        print(table[-1], flush=True)
    best = min(table, key=lambda t: t["score_pct"])
    g = (best["liquid_k_factor"], best["absorptivity_per_hit"], best["boiling_point"])
    default = (3.0, 0.30, "element")
    with Pool(2) as pool:
        held = pool.map(run, [g + c for c in TEST] + [default + c for c in TEST], chunksize=1)
    fit_best = [r for r in rows if (r["kf"], r["a0"], r["tb"]) == g]
    fit_def = [r for r in rows if (r["kf"], r["a0"], r["tb"]) == default]

    def detail(rs):
        return [dict(power=r["power"], speed=r["speed"], depth_um=round(r["depth"]), width_um=round(r["width"]), area_um2=round(r["area"], -1),
                     measured=dict(zip(("area_um2", "width_um", "depth_um"), MEASURED[(r["power"], r["speed"])])),
                     depth_error_pct=round(100 * errors(r)["depth"]), width_error_pct=round(100 * errors(r)["width"])) for r in rs]
    result = dict(grid=table, best=best,
                  recalibrated=dict(fit_score_pct=round(100 * score(fit_best), 1), held_out_score_pct=round(100 * score(held[:2]), 1),
                                    all_six_score_pct=round(100 * score(fit_best + held[:2]), 1), fit=detail(fit_best), held_out=detail(held[:2])),
                  before=dict(fit_score_pct=round(100 * score(fit_def), 1), held_out_score_pct=round(100 * score(held[2:]), 1),
                              all_six_score_pct=round(100 * score(fit_def + held[2:]), 1), fit=detail(fit_def), held_out=detail(held[2:])),
                  flow3d_best_all_six_score_pct=17.7)
    (out / "myers2023_calibration.json").write_text(json.dumps(result, indent=1))
    print(json.dumps({k: v for k, v in result.items() if k != "grid"}, indent=1))

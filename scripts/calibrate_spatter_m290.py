"""Calibrate the spatter model against two EOS M290 studies and report what was fitted and what was only checked.

Usage:  python scripts/calibrate_spatter_m290.py out_dir

Measurements: O'Brien, Weaver, Singh, Beuth, Additive Manufacturing 127 (2026) 105303: one layer of a 25 x 10 mm nickel alloy
625 coupon at 300 W and 250 mm/s (72 um beam, 0.11 mm hatch, argon), 292,167 particles captured on a tacky plate.
Ejection speeds and angles: O'Brien, Singh, Beuth, Additive Manufacturing 113 (2025) 105013 (Fig. 3, Table 1).

Fitted here: (1) the ejection efficiency, so the ejected volume per metre of track equals the captured volume (a lower
bound: the plate was not imaged everywhere); (2) the speed of a wall jet laid over the solved gas flow, within the 1 to 3 m/s
the paper quotes for this machine; (3) a drag multiplier for particles above 100 um, within the 4 to 10 the paper computes for
agglomerates. (2) and (3) are fitted to the measured histogram of travel distance (Fig. 11e, read from the figure) between 25
and 150 mm; the first 25 mm is left out because the plate had a cut-out there. The histogram also depends on which areas
of the plate were imaged, which is not reproduced here. The size distribution is fitted inside
``SpatterModel.measured_m290``. IN718 properties stand in for alloy 625.
"""
import json, math, pickle, sys, time
from pathlib import Path
import numpy as np

import openlpbf as ol
from openlpbf import spatter as sp
from openlpbf.detailed import WallJetFlow, solve_chamber
from openlpbf.meltpool.keyhole import melt_pool

out = Path(sys.argv[1]); out.mkdir(exist_ok=True)
POWER, SPEED, BEAM, HATCH, PART, PLATE, N_CAPTURED = 300.0, 0.25, 72e-6, 0.11e-3, (10e-3, 25e-3), 0.125, 292_167
PART_X = PLATE - 0.100                       # part centre 100 mm downstream of the inlet-side plate edge; gas flows toward -x
EDGES = np.arange(0.0, 151.0, 25.0)
MEASURED = {"all": [0.0, 0.0055, 0.0070, 0.0068, 0.0075, 0.0115], ">63 um": [0.0015, 0.0050, 0.0060, 0.0065, 0.0105, 0.0102],
            ">200 um": [0.0, 0.0055, 0.0035, 0.0065, 0.0160, 0.0085]}        # probability per mm, read from Fig. 11e


def vectors():
    xs = PART_X + np.arange(-PART[0] / 2 + HATCH / 2, PART[0] / 2, HATCH); up = np.arange(len(xs)) % 2 == 0
    return (np.column_stack([xs, np.where(up, -PART[1] / 2, PART[1] / 2)]), np.column_stack([xs, np.where(up, PART[1] / 2, -PART[1] / 2)]))


def large_ejecta(model, n, rng, d_min=200e-6):  # noqa: E302
    """Particles above d_min drawn from the same size distribution, launched from random points of the part."""
    d = np.empty(0)
    while d.size < n:
        x = model.diameter_median * np.exp(model.diameter_sigma * rng.standard_normal(4_000_000))
        d = np.concatenate([d, x[(x > d_min) & (x < model.diameter_range[1])]])
    d = d[:n]; b = np.asarray(model.speed_bounds)
    v = np.interp(d, b[:, 0], b[:, 1]) + (np.interp(d, b[:, 0], b[:, 2]) - np.interp(d, b[:, 0], b[:, 1])) * rng.random(n)
    az, el = rng.uniform(0, 2 * math.pi, n), np.radians(rng.uniform(0, 90, n))
    pos = np.column_stack([PART_X + (rng.random(n) - 0.5) * PART[0], (rng.random(n) - 0.5) * PART[1], np.zeros(n)])
    return sp.Ejecta(pos, np.column_stack([v * np.cos(el) * np.cos(az), v * np.cos(el) * np.sin(az), v * np.sin(el)]), d,
                     drag_factor=np.full(n, model.agglomerate_drag))


def histogram(land, sel):
    ok = land.landed & land.on_plate & sel
    r = np.hypot(land.position[ok, 0] - PART_X, land.position[ok, 1]) * 1e3
    h, _ = np.histogram(r[(r > 25.0) & (r <= 150.0)], EDGES)
    return (h / max(h.sum(), 1) / 25.0).tolist(), int((r <= 150).sum()), int(ok.sum())


def target(key):
    m = np.array(MEASURED[key]); m[0] = 0.0
    return m / (m.sum() * 25.0)


if __name__ == "__main__":
    m = ol.get_material("IN718"); rho = m.near_melting().density
    pool = melt_pool(m, POWER, SPEED, BEAM)
    track = PART[0] * PART[1] / HATCH
    base = sp.SpatterModel.measured_m290(pool, efficiency=1.0)
    mean_volume = math.pi / 6 * base.diameter_median ** 3 * math.exp(4.5 * base.diameter_sigma ** 2)
    efficiency = N_CAPTURED * mean_volume / track / (sp.spatter_volume_sr(pool.length, pool.width, pool.depth) / pool.length)
    model = sp.SpatterModel.measured_m290(pool, efficiency=efficiency)
    flow = solve_chamber(length=0.5, height=0.4, inlet=(0.005, 0.035), outlet=(0.005, 0.06), speed=2.0)
    starts, ends = vectors(); bounds = (-PLATE, PLATE, -PLATE, PLATE); rows = []
    for U in (1.0, 1.5, 2.0, 2.5, 3.0):
        for k in (1.0, 4.0, 10.0):
            t0 = time.time(); rng = np.random.default_rng(11)
            sample = sp.SpatterModel.measured_m290(pool, efficiency=efficiency * 30_000 / N_CAPTURED, agglomerate_drag=k)
            ej = sp.eject(sample, starts, ends, 0.0, rng); big = large_ejecta(sample, 3000, rng); gasflow = WallJetFlow(flow, U)
            la = sp.transport(ej, gasflow, rho, plate_bounds=bounds, dt=2e-4, t_max=2.0)
            lb = sp.transport(big, gasflow, rho, plate_bounds=bounds, dt=2e-4, t_max=2.0)
            h = {"all": histogram(la, np.ones(len(ej), bool)), ">63 um": histogram(la, ej.diameter > 63e-6), ">200 um": histogram(lb, np.ones(3000, bool))}
            parts = {key: float(np.abs(np.array(h[key][0]) - target(key)).sum() * 25.0 / 2.0) for key in h}       # total-variation distance
            dx = (la.position[:, 0] - PART_X) * 1e3; dy = la.position[:, 1] * 1e3; ok = la.landed
            rows.append(dict(bed_speed=U, agglomerate_drag=k, mismatch=round(float(np.mean(list(parts.values()))), 3),
                             mismatch_by_class={key: round(v, 3) for key, v in parts.items()},
                             histogram={key: [round(x, 4) for x in v[0]] for key, v in h.items()}, on_plate=float(la.on_plate.mean()),
                             within_150mm=float(np.mean(ok & (np.hypot(dx, dy) <= 150))), downstream=float(np.mean(ok & (dx < -5))),
                             upstream=float(np.mean(ok & (dx > 5))), beside_beyond_25mm=float(np.mean(ok & (np.abs(dy) > 25))),
                             beside_max_mm=float(np.percentile(np.abs(dy[ok]), 99.9)), median_travel_mm=float(np.median(np.hypot(dx, dy)[ok])),
                             seconds=round(time.time() - t0)))
            print({key: v for key, v in rows[-1].items() if key != "histogram"}, flush=True)
    best = min(rows, key=lambda r: r["mismatch"])
    result = dict(pool_um=[round(pool.length * 1e6), round(pool.width * 1e6), round(pool.depth * 1e6)], track_m=round(track, 3),
                  spatter_volume_um3=sp.spatter_volume_sr(pool.length, pool.width, pool.depth) * 1e18, fitted_efficiency=round(efficiency, 3),
                  particles_per_metre=round(model.rate(0.0)), measured_histogram=MEASURED, scan=rows, best_bed_speed=best["bed_speed"],
                  best_agglomerate_drag=best["agglomerate_drag"], best=best,
                  measured_25_to_150mm={key: target(key).round(4).tolist() for key in MEASURED},
                  note="histogram bins are 25 mm from 0 to 150 mm, probability per mm, normalised over 25 to 150 mm")
    (out / "spatter_m290_calibration.json").write_text(json.dumps(result, indent=1))
    pickle.dump(flow, open(out / "flow.pkl", "wb"))
    print(json.dumps({key: v for key, v in result.items() if key not in ("scan", "measured_histogram")}))

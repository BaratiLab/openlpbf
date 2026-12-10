"""Run the melt-pool models at the conditions of Myers et al. (2023) and compare surface temperatures.

Usage:  python scripts/compare_myers2023.py out_dir

Reference: A. J. Myers et al., "High-resolution melt pool thermal imaging for
metals additive manufacturing using the two-color method with a color camera",
Additive Manufacturing 73 (2023) 103663. Bare-plate single tracks, 100 um beam,
26 C preheat: 316L at 300 W with 0.4, 0.7, 1.0, 1.6 m/s and at 1.0 m/s with
150, 300, 450 W; IN718 and Ti-6Al-4V at 300 W, 1.0 m/s. Stated in the text:
measured peak temperatures for 316L lie between 3300 K and 3700 K, rise with
power, and the camera senses nothing below about 2050 K.
"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np

import openlpbf as ol
from openlpbf.detailed import keyhole_track, melt_pool_flow

out = Path(sys.argv[1]); out.mkdir(exist_ok=True)
BEAM, T0 = 100e-6, 299.0
CASES = ([("316L", 300.0, v, a) for v in (0.4, 0.7, 1.0, 1.6) for a in (0.30, 0.44)]
         + [("316L", p, 1.0, a) for p in (150.0, 450.0) for a in (0.30, 0.44)]
         + [("IN718", 300.0, 1.0, 0.30), ("Ti-6Al-4V", 300.0, 1.0, 0.30)])


def run(case):
    alloy, p, v, a = case
    m = ol.get_material(alloy)
    f = out / f"{alloy}_{p:.0f}_{v}_{a}.npz"
    if not f.exists():
        r = melt_pool_flow(m, p, v, BEAM, a, preheat=T0, max_cells=60_000)
        c = ol.conduction_track(m, p, v, BEAM, a, preheat=T0, max_cells=60_000)
        k = keyhole_track(m, p, v, BEAM, preheat=T0, max_cells=40_000)
        np.savez(f, x=r.x, line=r.T[:, 0, 0], surf=r.T[:, :, 0], dx=r.dx, peak=r.peak_temperature, width=r.pool.width,
                 depth=r.pool.depth, length=r.pool.length, evap=r.evaporated_power, absorbed=r.absorbed_power,
                 recoil=r.peak_recoil_pressure, cap=r.capillary_pressure, vmax=r.max_speed, conduction_peak=c.peak_temperature,
                 conduction_width=c.width, cavity_depth=k.cavity_depth, cavity_pool_depth=k.pool.depth, cavity_pool_width=k.pool.width,
                 cavity_absorbed=k.absorptivity)
    z = np.load(f)
    line, x = z["line"], z["x"]
    at = lambda d: float(np.interp(-d, x[::-1][::-1], line)) if x[0] <= -d else float("nan")
    hot = z["surf"] >= 2050.0                                    # what the camera could see
    return dict(alloy=alloy, power=p, speed=v, absorptivity=a, flow_peak_K=round(float(z["peak"])),
                conduction_only_peak_K=round(float(z["conduction_peak"])),
                centre_line_K={f"{int(d * 1e6)} um behind": (round(at(d)) if np.isfinite(at(d)) else None) for d in (100e-6, 200e-6, 400e-6)},
                width_above_2050K_um=round(2.0 * float(hot.any(axis=0).sum()) * float(z["dx"]) * 1e6),
                melt_width_um=round(float(z["width"]) * 1e6), melt_depth_um=round(float(z["depth"]) * 1e6),
                evaporated_W=round(float(z["evap"]), 1), absorbed_W=round(float(z["absorbed"]), 1),
                recoil_over_capillary=round(float(z["recoil"] / z["cap"]), 1), peak_speed_m_s=round(float(z["vmax"]), 1),
                cavity_model=dict(cavity_depth_um=round(float(z["cavity_depth"]) * 1e6), pool_depth_um=round(float(z["cavity_pool_depth"]) * 1e6),
                                  pool_width_um=round(float(z["cavity_pool_width"]) * 1e6), absorbed_fraction=round(float(z["cavity_absorbed"]), 2)))


if __name__ == "__main__":
    with Pool(2) as pool:
        rows = pool.map(run, CASES, chunksize=1)
    (out / "myers2023_comparison.json").write_text(json.dumps(rows, indent=1))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharey=True)
    for ax, (p, v) in zip(axes.ravel(), ((150.0, 1.0), (300.0, 1.0), (450.0, 1.0), (300.0, 0.4), (300.0, 0.7), (300.0, 1.6))):
        for a, c in ((0.30, "#4C78A8"), (0.44, "#E15759")):
            z = np.load(out / f"316L_{p:.0f}_{v}_{a}.npz")
            ax.plot(z["x"] * 1e6, z["line"], color=c, lw=1.8, label=f"flow solver, absorptivity {a}")
        ax.axhspan(3300, 3700, color="0.8", label="measured peak range, 3300 to 3700 K")
        ax.axhline(2050, color="0.5", lw=0.8, ls=":"); ax.text(-690, 2080, "camera floor, 2050 K", fontsize=7, color="0.4")
        ax.set(title=f"316L, {p:.0f} W, {v} m/s", xlim=(-700, 100), ylim=(1500, 5000), xlabel="distance along the track (um); beam at 0")
        ax.grid(alpha=0.3)
    axes[0, 0].set_ylabel("surface temperature on the centre line (K)"); axes[1, 0].set_ylabel("surface temperature on the centre line (K)")
    axes[0, 0].legend(fontsize=7, loc="upper left")
    fig.suptitle("Flow solver (flat surface) at the conditions of Myers et al. 2023", fontsize=10)
    fig.tight_layout(); fig.savefig(out / "myers2023_comparison.png", dpi=140)
    for r in rows:
        print(r["alloy"], r["power"], r["speed"], "A", r["absorptivity"], "peak", r["flow_peak_K"], "cond", r["conduction_only_peak_K"],
              r["centre_line_K"], "w2050", r["width_above_2050K_um"], "melt w/d", r["melt_width_um"], r["melt_depth_um"],
              "evap", r["evaporated_W"], "recoil/cap", r["recoil_over_capillary"], "cav", r["cavity_model"], flush=True)

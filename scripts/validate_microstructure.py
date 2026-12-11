"""Compare the fast solidification model with published measurements.

Usage: python scripts/validate_microstructure.py [out_dir]
AM-Bench 2018-02 single tracks on bare IN625 plate: melt-pool length and solid cooling rate (solidus to 1000 C)
from in-situ thermography, as tabulated by Gan et al., Integr. Mater. Manuf. Innov. 8 (2019); primary spacing
range for the 195 W, 800 mm/s track from Ghosh et al., arXiv:1802.05827. IN718 cell sizes: Huynh et al. (2022)
report only the plotted range, 0.3 to 0.8 um over 125-350 W and 200-2200 mm/s.
"""
import json, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from openlpbf.microstructure import solidification

out_dir = sys.argv[1] if len(sys.argv) > 1 else "docs/validation"
BEAM = 100e-6       # 1/e^2 diameter used by Gan et al.; NIST later estimated about 50 um FWHM (85 um 1/e^2)
cases = {"A": (150.0, 0.4, 659, 21, 6.20e5, 0.80e5), "B": (195.0, 0.8, 782, 21, 9.35e5, 1.43e5), "C": (195.0, 1.2, 754, 46, 12.8e5, 3.94e5)}
res = {"IN625 AM-Bench 2018-02": {"beam_diameter_um": BEAM * 1e6, "absorptivity": 0.43, "cases": {}}}
for name, (P, v, L, dL, cr, dcr) in cases.items():
    s = solidification("IN625", P, v, BEAM)
    s85 = solidification("IN625", P, v, 85e-6)
    res["IN625 AM-Bench 2018-02"]["cases"][name] = {
        "power_W": P, "speed_m_s": v, "pool_length_um": {"measured": L, "uncertainty": dL, "model": round(s.pool_length * 1e6), "model_85um_beam": round(s85.pool_length * 1e6)},
        "solid_cooling_rate_K_s": {"measured": cr, "uncertainty": dcr, "model": float(f"{s.solid_cooling_rate:.3g}"), "model_85um_beam": float(f"{s85.solid_cooling_rate:.3g}")},
        "solidification_cooling_rate_K_s_model": [float(f"{x:.3g}") for x in (s.cooling_rate.min(), s.cooling_rate.max())],
        "spacing_kurz_fisher_um_model": [round(float(s.spacing_kf.min() * 1e6), 2), round(float(s.spacing_kf.max() * 1e6), 2)],
        "spacing_with_prefactor_0.98_um": [round(float(s.spacing_kf.min() * 1e6 * 0.98 / 4.3), 2), round(float(s.spacing_kf.max() * 1e6 * 0.98 / 4.3), 2)]}
res["IN625 AM-Bench 2018-02"]["cases"]["B"]["spacing_um_measured_range"] = [0.2, 1.0]
c = res["IN625 AM-Bench 2018-02"]["cases"]
res["IN625 AM-Bench 2018-02"]["cooling_rate_ratio_model_over_measured"] = [round(c[k]["solid_cooling_rate_K_s"]["model"] / c[k]["solid_cooling_rate_K_s"]["measured"], 2) for k in c]
res["IN625 AM-Bench 2018-02"]["mean_abs_error_pct"] = {
    "pool_length": round(float(np.mean([abs(c[k]["pool_length_um"]["model"] / c[k]["pool_length_um"]["measured"] - 1) for k in c]) * 100), 1),
    "solid_cooling_rate": round(float(np.mean([abs(c[k]["solid_cooling_rate_K_s"]["model"] / c[k]["solid_cooling_rate_K_s"]["measured"] - 1) for k in c]) * 100), 1)}
# the detailed tier on case B: pool length from the moving free-surface solver (about 45 s)
import openlpbf as ol
from openlpbf.detailed import melt_pool_free_flow
ff = melt_pool_free_flow(ol.get_material("IN625"), 195.0, 0.8, BEAM, dx=8e-6)
c["B"]["pool_length_um"]["model_free_surface_solver"] = round(ff.pool.length * 1e6)
c["B"]["free_surface_solver_depth_width_um"] = [round(ff.pool.depth * 1e6), round(ff.pool.width * 1e6)]
# IN718: cell size against speed (beam diameter of the SLM 125HL assumed 80 um)
speeds = np.array([0.2, 0.5, 0.9, 1.4, 2.2]); powers = (125.0, 200.0, 350.0); cell = {}
for P in powers:
    row = []
    for v in speeds:
        try:
            s = solidification("IN718", P, float(v), 80e-6); row.append([round(float(s.spacing_law.min() * 1e6), 2), round(float(np.median(s.spacing_law) * 1e6), 2), round(float(s.spacing_law.max() * 1e6), 2)])
        except ValueError:
            row.append(None)
    cell[f"{P:.0f} W"] = row
res["IN718 cell size (Huynh et al. 2022)"] = {"speeds_m_s": speeds.tolist(), "model_min_median_max_um": cell, "measured_plot_range_um": [0.3, 0.8],
    "measured_trend": "cell size decreases with scan speed at every power", "assumed_beam_diameter_um": 80, "note": "per-sample values are only in the paper's figure, so this is a range and trend check"}
ex = {}
for mat, P, v in (("316L", 300.0, 1.0), ("Ti-6Al-4V", 280.0, 1.2), ("IN718", 285.0, 0.96)):
    ex[f"{mat} {P:.0f} W {v} m/s"] = solidification(mat, P, v, 100e-6).summary()
res["nominal_parameters_model_only"] = ex
json.dump(res, open(f"{out_dir}/microstructure_validation.json", "w"), indent=1)

fig, ax = plt.subplots(1, 3, figsize=(14, 4.2)); k = list(c); xpos = np.arange(3)
for a_, key, title, sc in ((ax[0], "pool_length_um", "IN625 melt-pool length (um)", 1), (ax[1], "solid_cooling_rate_K_s", "IN625 cooling rate, solidus to 1273 K (10$^5$ K/s)", 1e-5)):
    a_.bar(xpos - 0.2, [c[i][key]["measured"] * sc for i in k], 0.38, yerr=[c[i][key]["uncertainty"] * sc for i in k], color="#888", label="measured (thermography)", capsize=3)
    a_.bar(xpos + 0.2, [c[i][key]["model"] * sc for i in k], 0.38, color="#4C78A8", label="model")
    a_.set_xticks(xpos); a_.set_xticklabels([f"{i}: {c[i]['power_W']:.0f} W, {c[i]['speed_m_s']} m/s" for i in k], fontsize=8); a_.set_title(title, fontsize=10); a_.legend(fontsize=8)
for P, col in zip(powers, ("#4C78A8", "#59A14F", "#E15759")):
    ok = [i for i, r in enumerate(cell[f"{P:.0f} W"]) if r]
    ax[2].fill_between(speeds[ok], [cell[f"{P:.0f} W"][i][0] for i in ok], [cell[f"{P:.0f} W"][i][2] for i in ok], color=col, alpha=0.25)
    ax[2].plot(speeds[ok], [cell[f"{P:.0f} W"][i][1] for i in ok], "o-", color=col, label=f"model, {P:.0f} W")
ax[2].axhspan(0.3, 0.8, color="0.6", alpha=0.25, label="measured range (plot axis)"); ax[2].set(xlabel="scan speed (m/s)", ylabel="cell size (um)", ylim=(0, 1.6)); ax[2].set_title("IN718 cell size", fontsize=10); ax[2].legend(fontsize=8)
fig.tight_layout(); fig.savefig(f"{out_dir}/microstructure_validation.png", dpi=130)
print(json.dumps(res, indent=1))

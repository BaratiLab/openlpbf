"""Check the solvers' vapour-pressure formula against handbook data for the elements.

Reference: temperatures at which each element's vapour pressure reaches 1 Pa to
100 kPa, from the CRC Handbook table "Vapor Pressure of the Metallic Elements"
as reproduced in the "Vapor pressures of the elements" data page. An alloy's
pressure is taken as the mole-fraction-weighted sum (Raoult's law, ideal
solution); real activity coefficients are not included.

The solvers use  p_sat(T) = 1 atm * exp( L_v M / R * (1/T_b - 1/T) ).
"""
import json
from pathlib import Path
import numpy as np

import openlpbf as ol

P_REF = np.array([1.0, 10.0, 100.0, 1e3, 1e4, 1e5])
CRC = {  # K at the pressures above
    "Fe": [1728, 1890, 2091, 2346, 2679, 3132], "Cr": [1656, 1807, 1991, 2223, 2530, 2942],
    "Ni": [1783, 1950, 2154, 2410, 2741, 3184], "Mn": [1228, 1347, 1493, 1691, 1955, 2333],
    "Mo": [2742, 2994, 3312, 3707, 4212, 4879], "Ti": [1982, 2171, 2403, 2692, 3064, 3558],
    "Al": [1482, 1632, 1817, 2054, 2364, 2790], "V": [2101, 2289, 2523, 2814, 3187, 3679]}
MOLAR = {"Fe": 55.85, "Cr": 52.00, "Ni": 58.69, "Mn": 54.94, "Mo": 95.95, "Ti": 47.87, "Al": 26.98, "V": 50.94}
ALLOYS = {  # weight fractions of the volatile-relevant elements (nominal compositions; minor elements left out)
    "316L": {"Fe": 0.665, "Cr": 0.17, "Ni": 0.12, "Mo": 0.025, "Mn": 0.02},
    "Ti-6Al-4V": {"Ti": 0.90, "Al": 0.06, "V": 0.04},
    "IN718": {"Ni": 0.555, "Cr": 0.19, "Fe": 0.185, "Mo": 0.03, "Ti": 0.009, "Al": 0.005}}
BASE = {"316L": "Fe", "Ti-6Al-4V": "Ti", "IN718": "Ni"}
R = 8.314462


def p_element(el, T):
    """log-linear in 1/T through the handbook points (extrapolated with the end slopes)."""
    x, y = 1.0 / np.array(CRC[el], float), np.log(P_REF)
    xi = 1.0 / np.asarray(T, float)
    out = np.interp(xi, x[::-1], y[::-1])
    hi, lo = xi < x[-1], xi > x[0]
    out = np.where(hi, y[-1] + (xi - x[-1]) * (y[-1] - y[-2]) / (x[-1] - x[-2]), out)
    out = np.where(lo, y[0] + (xi - x[0]) * (y[1] - y[0]) / (x[1] - x[0]), out)
    return np.exp(out)


def mole_fractions(w):
    n = {el: f / MOLAR[el] for el, f in w.items()}
    s = sum(n.values())
    return {el: v / s for el, v in n.items()}


def p_alloy(name, T):
    x = mole_fractions(ALLOYS[name])
    return sum(x[el] * p_element(el, T) for el in x), {el: x[el] * p_element(el, T) for el in x}


def p_model(m, T):
    return 101325.0 * np.exp(m.latent_heat_vapor * m.molar_mass / R * (1.0 / m.boiling_point - 1.0 / np.asarray(T, float)))


def solve(f, lo, hi):
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if f(mid) < 0 else (lo, mid)
    return 0.5 * (lo + hi)


report = {}
T = np.linspace(1800.0, 4200.0, 241)
for name in ALLOYS:
    m = ol.get_material(name)
    base = BASE[name]
    slope = np.log(10.0) / (1.0 / CRC[base][4] - 1.0 / CRC[base][5])            # K, between 10 and 100 kPa
    tb_alloy = solve(lambda t: p_alloy(name, t)[0] - 101325.0, 2000.0, 5000.0)
    cap = 2.0 * m.surface_tension / 50e-6                                         # capillary pressure, 100 um beam
    t_open_model = solve(lambda t: 0.54 * p_model(m, t) - cap, 1500.0, 6000.0)
    t_open_ref = solve(lambda t: 0.54 * p_alloy(name, t)[0] - cap, 1500.0, 6000.0)
    pts = [2500.0, 3000.0, 3500.0, 4000.0]
    total, parts = p_alloy(name, tb_alloy)
    report[name] = {
        "model": {"boiling_point_K": m.boiling_point, "latent_heat_vapor_J_per_kg": m.latent_heat_vapor,
                  "molar_mass": m.molar_mass, "slope_LvM_over_R_K": round(m.latent_heat_vapor * m.molar_mass / R)},
        "handbook": {f"{base}_boiling_point_100kPa_K": CRC[base][5], f"{base}_slope_10_to_100_kPa_K": round(float(slope)),
                     f"{base}_latent_heat_from_slope_J_per_kg": round(float(slope) * R / (MOLAR[base] * 1e-3), -4),
                     "alloy_boiling_point_ideal_solution_K": round(tb_alloy),
                     "vapour_composition_at_alloy_boiling_point": {el: round(float(v / total), 3) for el, v in parts.items()}},
        "ratio_model_over_reference": {
            f"{int(t)} K": {f"vs_pure_{base}": round(float(p_model(m, t) / p_element(base, t)), 2),
                            "vs_alloy": round(float(p_model(m, t) / p_alloy(name, t)[0]), 2)} for t in pts},
        "temperature_where_recoil_equals_capillary_K": {"model": round(t_open_model), "alloy_reference": round(t_open_ref),
                                                        "capillary_pressure_Pa": round(cap)}}
out = Path(__file__).resolve().parents[1] / "docs" / "validation"
(out / "vapor_pressure_check.json").write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharey=True)
for ax, name in zip(axes, ALLOYS):
    m, base = ol.get_material(name), BASE[name]
    ax.semilogy(T, p_model(m, T), color="#E15759", lw=2, label="solver formula")
    ax.semilogy(T, p_alloy(name, T)[0], color="#4C78A8", lw=2, label="alloy, ideal solution of handbook elements")
    ax.semilogy(CRC[base], P_REF, "o", color="k", ms=5, label=f"handbook, pure {base}")
    for el in ALLOYS[name]:
        if el != base and mole_fractions(ALLOYS[name])[el] > 0.015:
            ax.semilogy(T, mole_fractions(ALLOYS[name])[el] * p_element(el, T), lw=0.8, ls=":", label=f"{el} share")
    ax.axhline(101325, color="0.6", lw=0.6)
    ax.set(title=name, xlabel="temperature (K)", ylim=(1e2, 3e7), xlim=(1800, 4200))
    ax.grid(alpha=0.3, which="both"); ax.legend(fontsize=7, loc="lower right")
axes[0].set_ylabel("vapour pressure (Pa)")
fig.tight_layout()
fig.savefig(out / "vapor_pressure_check.png", dpi=150)

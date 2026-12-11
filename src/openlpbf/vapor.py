"""Vapour pressure, recoil pressure and evaporation of the alloys, from handbook data for the elements.

Element data: temperatures at which the vapour pressure reaches 1 Pa to
100 kPa, from the CRC Handbook table "Vapor Pressure of the Metallic Elements".
Between points the pressure is interpolated log-linearly in 1/T, and
extrapolated above 100 kPa with the last slope. An alloy is treated as an
ideal solution (Raoult's law with mole fractions): no activity coefficients,
and no depletion of the volatile elements at the surface. Both simplifications
matter for the volatile minor elements (Mn in steel, Al in Ti-6Al-4V), whose
share of the vapour this model puts at its upper bound.
"""
from __future__ import annotations
import math
import numpy as np

R_GAS = 8.314462
P_ATM = 101325.0
P_REF = np.array([1.0, 10.0, 100.0, 1e3, 1e4, 1e5])
ELEMENT_T = {  # K at the pressures in P_REF
    "Fe": (1728, 1890, 2091, 2346, 2679, 3132), "Cr": (1656, 1807, 1991, 2223, 2530, 2942),
    "Ni": (1783, 1950, 2154, 2410, 2741, 3184), "Mn": (1228, 1347, 1493, 1691, 1955, 2333),
    "Mo": (2742, 2994, 3312, 3707, 4212, 4879), "Ti": (1982, 2171, 2403, 2692, 3064, 3558),
    "Al": (1482, 1632, 1817, 2054, 2364, 2790), "V": (2101, 2289, 2523, 2814, 3187, 3679)}
MOLAR_MASS = {"Fe": 0.05585, "Cr": 0.05200, "Ni": 0.05869, "Mn": 0.05494, "Mo": 0.09595, "Ti": 0.04787,
              "Al": 0.02698, "V": 0.05094}                     # kg/mol
COMPOSITION = {  # nominal weight fractions; elements without data here (Si, Nb, C, ...) are left out
    "316L": {"Fe": 0.665, "Cr": 0.17, "Ni": 0.12, "Mo": 0.025, "Mn": 0.02},
    "Ti-6Al-4V": {"Ti": 0.90, "Al": 0.06, "V": 0.04},
    "IN718": {"Ni": 0.555, "Cr": 0.19, "Fe": 0.185, "Mo": 0.03, "Ti": 0.009, "Al": 0.005},
    "IN625": {"Ni": 0.66, "Cr": 0.25, "Fe": 0.04, "Mo": 0.05}}   # mole fractions rounded from the nominal composition, Nb left out


def element_pressure(element: str, T) -> np.ndarray:
    """Vapour pressure of a pure element, Pa."""
    x, y = 1.0 / np.array(ELEMENT_T[element], float), np.log(P_REF)
    xi = 1.0 / np.maximum(np.asarray(T, float), 1.0)
    out = np.interp(xi, x[::-1], y[::-1])
    out = np.where(xi < x[-1], y[-1] + (xi - x[-1]) * (y[-1] - y[-2]) / (x[-1] - x[-2]), out)
    out = np.where(xi > x[0], y[0] + (xi - x[0]) * (y[1] - y[0]) / (x[1] - x[0]), out)
    return np.exp(out)


def element_latent_heat(element: str) -> float:
    """Latent heat of vaporization from the slope between 10 and 100 kPa, J/kg."""
    t = ELEMENT_T[element]
    return math.log(10.0) / (1.0 / t[4] - 1.0 / t[5]) * R_GAS / MOLAR_MASS[element]


def mole_fractions(alloy: str) -> dict:
    w = COMPOSITION[alloy]
    n = {el: f / MOLAR_MASS[el] for el, f in w.items()}
    total = sum(n.values())
    return {el: v / total for el, v in n.items()}


def partial_pressures(alloy: str, T) -> dict:
    """Partial pressure of each element over the alloy, Pa (ideal solution)."""
    return {el: x * element_pressure(el, T) for el, x in mole_fractions(alloy).items()}


def vapor_pressure(alloy: str, T) -> np.ndarray:
    """Total vapour pressure over the alloy, Pa."""
    return sum(partial_pressures(alloy, T).values())


def boiling_temperature(alloy: str, pressure: float = P_ATM) -> float:
    """Temperature at which the alloy's total vapour pressure equals ``pressure``, K."""
    lo, hi = 1000.0, 8000.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if float(vapor_pressure(alloy, mid)) < pressure else (lo, mid)
    return 0.5 * (lo + hi)


def recoil_pressure(alloy: str, T) -> np.ndarray:
    """Recoil pressure on an evaporating surface, 0.54 times the vapour pressure (Knudsen-layer estimate), Pa."""
    return 0.54 * vapor_pressure(alloy, T)


def evaporation(alloy: str, T, retained: float = 0.82):
    """Net mass flux (kg/m^2/s) and heat flux (W/m^2) of evaporation into ambient gas (Hertz-Knudsen).

    ``retained`` is the fraction of evaporated atoms that do not recondense (0.82 for strong evaporation).
    """
    T = np.asarray(T, float)
    mass, heat = 0.0, 0.0
    for el, p in partial_pressures(alloy, T).items():
        j = retained * p * np.sqrt(MOLAR_MASS[el] / (2.0 * math.pi * R_GAS * np.maximum(T, 1.0)))
        mass, heat = mass + j, heat + j * element_latent_heat(el)
    return mass, heat

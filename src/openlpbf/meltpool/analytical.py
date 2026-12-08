"""Steady-state Eagar-Tsai melt pool (fast tier).

Temperature rise for a Gaussian surface heat source of absorbed power A*P and
standard deviation sigma moving at speed v over a semi-infinite solid with
constant properties (Eagar and Tsai, Welding Journal 62, 1983):

    dT = A P / (pi rho cp sqrt(4 pi a)) * integral_0^inf
         t^(-1/2) / (2 a t + sigma^2)
         * exp(-((xi + v t)^2 + y^2) / (4 a t + 2 sigma^2) - z^2 / (4 a t)) dt

with a the thermal diffusivity and xi the along-track coordinate in the frame
of the beam. The beam diameter is taken as D4-sigma, so sigma = diameter / 4.
The model is conduction only: no latent heat, no fluid flow, no vapour
depression. It under-predicts depth in keyhole mode.
"""
from __future__ import annotations
from dataclasses import dataclass
from functools import lru_cache
import math
import numpy as np

from ..materials import Material
from ..preprocess.scanpath import _positive

TIER = "fast/eagar-tsai-steady"
_NQ = 480


@dataclass(frozen=True)
class MeltPool:
    depth: float             # m
    width: float             # m
    length: float            # m
    peak_temperature: float  # K (conduction estimate; not capped at boiling)
    tier: str = TIER
    keyhole_number: float = 0.0
    mode: str = "conduction"   # "conduction", "stable_keyhole" or "unstable_keyhole"

    @property
    def melted(self) -> bool:
        return self.depth > 0.0 and self.width > 0.0


def _unit_field(material: Material, speed: float, sigma: float, xi, y, z) -> np.ndarray:
    """Temperature rise per watt absorbed, G, on broadcast arrays xi, y, z (K/W)."""
    a = material.diffusivity
    tau = sigma ** 2 / a
    t_hi = 1e3 * tau + 200.0 * a / speed ** 2
    nodes, weights = np.polynomial.legendre.leggauss(_NQ)
    lo, hi = math.log(1e-6 * tau), math.log(t_hi)
    u = 0.5 * (hi - lo) * nodes + 0.5 * (hi + lo)
    w = 0.5 * (hi - lo) * weights
    t = np.exp(u)
    xi, y, z = np.broadcast_arrays(np.asarray(xi, float), np.asarray(y, float), np.asarray(z, float))
    out = np.zeros(xi.shape)
    y2, z2 = y ** 2, z ** 2
    for tk, wk in zip(t, w):
        lat = 4.0 * a * tk + 2.0 * sigma ** 2
        out += (wk * math.sqrt(tk) / (2.0 * a * tk + sigma ** 2)) * np.exp(
            -((xi + speed * tk) ** 2 + y2) / lat - z2 / (4.0 * a * tk))
    return out / (math.pi * material.density * material.specific_heat * math.sqrt(4.0 * math.pi * a))


def _extent(field: np.ndarray, coords: np.ndarray, level: float):
    """Largest coordinate along axis 1 where a decreasing field crosses ``level``.

    Returns (max extent over rows, True if any crossing reached the grid edge).
    """
    above = field >= level
    if not above.any():
        return 0.0, False
    idx = above.shape[1] - 1 - np.argmax(above[:, ::-1], axis=1)
    rows = np.where(above.any(axis=1))[0]
    best, edge = 0.0, False
    for r in rows:
        i = idx[r]
        if i >= len(coords) - 1:
            edge = True
            best = max(best, coords[-1])
            continue
        f0, f1 = field[r, i], field[r, i + 1]
        frac = (f0 - level) / (f0 - f1) if f0 != f1 else 0.0
        best = max(best, coords[i] + frac * (coords[i + 1] - coords[i]))
    return float(best), edge


@dataclass(frozen=True)
class UnitFields:
    """Per-watt temperature fields on the surface and centre planes."""
    xi: np.ndarray
    lateral: np.ndarray
    surface: np.ndarray   # G(xi, y, z=0)
    centre: np.ndarray    # G(xi, y=0, z)


def unit_fields(material: Material, speed: float, beam_diameter: float,
                absorbed_power: float, preheat: float = 293.0, scale: float = 1.0,
                n_xi: int = 240, n_lat: int = 72) -> UnitFields:
    """Evaluate per-watt fields on a grid sized for pools up to ``absorbed_power``."""
    sigma = beam_diameter / 4.0
    d_t = material.melting_point - preheat
    rho_cp = material.density * material.specific_heat
    l_est = absorbed_power / (2.0 * math.pi * material.conductivity * d_t)
    w_est = math.sqrt(8.0 * absorbed_power / (math.pi * math.e * rho_cp * speed * d_t))
    lat_max = scale * (min(0.8 * w_est, l_est) + 3.0 * sigma)
    xi = np.linspace(-scale * (1.3 * l_est + 6.0 * sigma), lat_max + 3.0 * sigma, n_xi)
    lat = np.linspace(0.0, lat_max, n_lat)
    surface = _unit_field(material, speed, sigma, xi[:, None], lat[None, :], 0.0)
    centre = _unit_field(material, speed, sigma, xi[:, None], 0.0, lat[None, :])
    return UnitFields(xi, lat, surface, centre)


def pool_dimensions(fields: UnitFields, level: float):
    """Depth, width, length and peak G for the contour G = ``level``.

    ``level`` is (T_melt - T_preheat) / (A P). Returns (depth, width, length,
    peak, hit_edge).
    """
    half_width, e1 = _extent(fields.surface, fields.lateral, level)
    depth, e2 = _extent(fields.centre, fields.lateral, level)
    line = fields.surface[:, 0]
    above = np.where(line >= level)[0]
    length, e3 = 0.0, False
    if above.size:
        i0, i1 = above[0], above[-1]
        e3 = i0 == 0 or i1 == len(line) - 1
        x0, x1 = fields.xi[i0], fields.xi[i1]
        if i0 > 0:
            x0 -= (line[i0] - level) / (line[i0] - line[i0 - 1]) * (fields.xi[i0] - fields.xi[i0 - 1])
        if i1 < len(line) - 1:
            x1 += (line[i1] - level) / (line[i1] - line[i1 + 1]) * (fields.xi[i1 + 1] - fields.xi[i1])
        length = float(x1 - x0)
    return depth, 2.0 * half_width, length, float(fields.surface.max()), (e1 or e2 or e3)


@lru_cache(maxsize=512)
def _solve(material: Material, power: float, speed: float, beam_diameter: float,
           absorptivity: float, preheat: float) -> MeltPool:
    q = absorptivity * power
    level = (material.melting_point - preheat) / q
    scale = 1.0
    for _ in range(5):
        fields = unit_fields(material, speed, beam_diameter, q, preheat, scale)
        depth, width, length, peak, edge = pool_dimensions(fields, level)
        if not edge:
            break
        scale *= 1.7
    return MeltPool(depth, width, length, preheat + q * peak)


def eagar_tsai(material: Material, power: float, speed: float, beam_diameter: float,
               absorptivity: float | None = None, preheat: float = 293.0) -> MeltPool:
    """Steady-state melt-pool dimensions for one set of process parameters.

    Returns zeros for depth, width and length when nothing melts.
    """
    _positive(power=power, speed=speed, beam_diameter=beam_diameter)
    a = material.absorptivity if absorptivity is None else absorptivity
    if not 0.0 < a <= 1.0:
        raise ValueError(f"absorptivity must be in (0, 1], got {a!r}")
    if not preheat < material.melting_point:
        raise ValueError(f"preheat must be below the melting point, got {preheat!r}")
    return _solve(material, float(power), float(speed), float(beam_diameter), float(a), float(preheat))


def rosenthal_width(material: Material, power: float, speed: float,
                    absorptivity: float | None = None, preheat: float = 293.0) -> float:
    """Melt-pool width from the Rosenthal point-source solution (m)."""
    _positive(power=power, speed=speed)
    a = material.absorptivity if absorptivity is None else absorptivity
    q, alpha = a * power, material.diffusivity
    d_t = material.melting_point - preheat
    r_max = q / (2.0 * math.pi * material.conductivity * d_t)
    r = np.linspace(r_max * 1e-6, r_max, 200001)
    xi = -r - (2.0 * alpha / speed) * np.log(2.0 * math.pi * material.conductivity * r * d_t / q)
    y2 = r ** 2 - xi ** 2
    return 2.0 * math.sqrt(max(float(y2.max()), 0.0))

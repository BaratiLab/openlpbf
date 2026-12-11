"""Solidification conditions and cell spacing from the melt-pool temperature field (fast tier).

The steady Eagar-Tsai field gives, along the trailing liquidus boundary on the
centre plane, the thermal gradient G, the solidification rate R = V cos(theta)
(theta between the scan direction and the boundary normal) and the cooling rate
G R. From these:

* primary cell / dendrite arm spacing by the Kurz-Fisher relation
  lambda = A (Gamma dT0 D / k)^(1/4) G^(-1/2) R^(-1/4), and by an empirical
  lambda = m (cooling rate)^(-n) law where one is published for the alloy;
* the cooling rate of the solid behind the pool between two temperatures, which
  is what thermography measures;
* for Ti-6Al-4V, whether the solid cools faster than the 410 K/s above which the
  beta phase transforms to martensite (Ahmed and Rack, Mater. Sci. Eng. A 243, 1998).

Limits: conduction only, so the field ignores melt flow and the vapour
depression (a published flow model found that this changes the solidification
cooling rate by a factor of about two); one track on a uniform substrate; no
grain structure, texture, phases or precipitates. Compared with measurements in
``scripts/validate_microstructure.py``.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np

from .materials import Material, get_material
from .meltpool.analytical import _unit_field

TIER = "fast/eagar-tsai-solidification"


@dataclass(frozen=True)
class SolidificationAlloy:
    liquidus: float                 # K
    solidus: float                  # K
    gibbs_thomson: float | None = None     # K m
    partition: float | None = None
    diffusivity_liquid: float | None = None  # m^2/s
    kf_constant: float = 4.3        # Kurz-Fisher theoretical prefactor
    cell_law: tuple | None = None   # (m, n): spacing (um) = m * (cooling rate in K/s)^(-n)
    martensite_rate: float | None = None   # K/s
    source: str = ""


ALLOYS = {
    "IN625": SolidificationAlloy(1623.0, 1563.0, 3.65e-7, 0.48, 3.0e-9,
                                 source="constants listed by Gan et al., Integr. Mater. Manuf. Innov. 8 (2019) for IN625; "
                                        "that work fitted the prefactor to 0.98, the theoretical 4.3 is kept here"),
    "IN718": SolidificationAlloy(1609.0, 1533.0, cell_law=(50.0, 0.33),
                                 source="spacing law as used by Huynh et al., Metallogr. Microstruct. Anal. 11 (2022); "
                                        "liquidus and solidus approximate handbook values"),
    "316L": SolidificationAlloy(1723.0, 1673.0, cell_law=(80.0, 0.33),
                                source="spacing law of Katayama and Matsunawa (1984) for austenitic stainless steel; "
                                       "liquidus and solidus approximate handbook values"),
    "Ti-6Al-4V": SolidificationAlloy(1928.0, 1878.0, martensite_rate=410.0,
                                     source="martensite cooling rate of Ahmed and Rack (1998); liquidus and solidus approximate"),
}


@dataclass(frozen=True)
class Solidification:
    depth: np.ndarray               # m, depth of each boundary point below the surface (0 = tail at the surface)
    gradient: np.ndarray            # K/m
    rate: np.ndarray                # m/s
    cooling_rate: np.ndarray        # K/s, G R at the liquidus
    spacing_kf: np.ndarray | None   # m, Kurz-Fisher
    spacing_law: np.ndarray | None  # m, empirical law
    solid_cooling_rate: float       # K/s between ``solid_range``
    solid_range: tuple
    martensite: bool | None
    pool_length: float              # m, liquidus isotherm on the surface centre line
    pool_depth: float               # m
    alloy_source: str
    tier: str = TIER

    def summary(self) -> dict:
        def rng(a, scale=1.0):
            return None if a is None else [float(np.min(a) * scale), float(np.max(a) * scale)]
        return {"gradient_K_per_m": rng(self.gradient), "rate_m_per_s": rng(self.rate),
                "cooling_rate_K_per_s": rng(self.cooling_rate), "spacing_kurz_fisher_um": rng(self.spacing_kf, 1e6),
                "spacing_empirical_um": rng(self.spacing_law, 1e6), "solid_cooling_rate_K_per_s": self.solid_cooling_rate,
                "solid_range_K": list(self.solid_range), "martensite": self.martensite,
                "pool_length_um": self.pool_length * 1e6, "pool_depth_um": self.pool_depth * 1e6,
                "tier": self.tier, "source": self.alloy_source}


def solidification(material: Material | str, power: float, speed: float, beam_diameter: float,
                   absorptivity: float | None = None, preheat: float = 293.0, alloy: SolidificationAlloy | None = None,
                   solid_range: tuple | None = None, n: int = 40) -> Solidification:
    """G, R, cooling rate and cell spacing along the trailing liquidus boundary of one track.

    ``solid_range`` is (T_high, T_low) for the solid cooling rate; default solidus to 1273 K.
    """
    m = get_material(material) if isinstance(material, str) else material
    alloy = alloy or ALLOYS.get(m.name)
    if alloy is None:
        raise KeyError(f"no solidification constants for {m.name}; pass alloy=SolidificationAlloy(...)")
    hot = m.near_melting()
    q = (hot.absorptivity if absorptivity is None else absorptivity) * power
    sigma = beam_diameter / 4.0
    T = lambda x, z: preheat + q * _unit_field(hot, speed, sigma, np.asarray(x, float), 0.0, np.asarray(z, float))
    # surface centre line: front and rear liquidus crossings, and the solid tail
    k, dT = hot.conductivity, alloy.liquidus - preheat
    reach = 4.0 * q / (2.0 * np.pi * k * dT) + 8.0 * sigma
    x = np.linspace(-reach, 4.0 * sigma, 4001); Ts = T(x, 0.0)
    if Ts.max() < alloy.liquidus:
        raise ValueError("nothing melts at these parameters")
    hot_i = np.where(Ts >= alloy.liquidus)[0]
    if hot_i[0] == 0:
        raise ValueError("pool longer than the evaluation window")
    cross = lambda level: float(np.interp(level, Ts[:np.argmax(Ts)], x[:np.argmax(Ts)]))   # rear crossing (T rises toward the beam)
    x_rear, x_front = cross(alloy.liquidus), float(x[hot_i[-1]])
    hi, lo = solid_range or (alloy.solidus, 1273.0)
    far = np.linspace(-40.0 * reach, 0.0, 20001); Tf = T(far, 0.0); peak = np.argmax(Tf)
    xs = np.interp([hi, lo], Tf[:peak], far[:peak])
    solid_rate = speed * (hi - lo) / (xs[0] - xs[1])
    # pool depth under the beam path, then the trailing boundary at n depths
    zz = np.linspace(0.0, 3.0 * reach, 600); xx = np.linspace(x_rear, x_front, 300)
    depth = float(zz[np.where((T(xx[:, None], zz[None, :]) >= alloy.liquidus).any(0))[0][-1]])
    zs = np.linspace(0.0, 0.97 * depth, n)
    G, R = np.zeros(n), np.zeros(n)
    h = 0.02 * sigma
    for i, z in enumerate(zs):
        col = T(xx, z); top = np.argmax(col)
        xb = float(np.interp(alloy.liquidus, col[:top + 1], xx[:top + 1])) if col[0] < alloy.liquidus else x_rear
        gx = (T(xb + h, z) - T(xb - h, z)) / (2 * h)
        gz = (T(xb, z + h) - T(xb, max(z - h, 0.0))) / (h + min(z, h))
        G[i] = float(np.hypot(gx, gz)); R[i] = speed * max(float(gx), 0.0) / max(G[i], 1e-30)
    R = np.maximum(R, 1e-4 * speed)
    kf = None
    if alloy.gibbs_thomson:
        kf = alloy.kf_constant * (alloy.gibbs_thomson * (alloy.liquidus - alloy.solidus) * alloy.diffusivity_liquid
                                  / alloy.partition) ** 0.25 * G ** -0.5 * R ** -0.25
    law = None if alloy.cell_law is None else alloy.cell_law[0] * (G * R) ** -alloy.cell_law[1] * 1e-6
    mart = None if alloy.martensite_rate is None else bool(solid_rate > alloy.martensite_rate)
    return Solidification(zs, G, R, G * R, kf, law, float(solid_rate), (hi, lo), mart, x_front - x_rear, depth, alloy.source)

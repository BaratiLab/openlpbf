"""Keyhole-depth scaling (fast tier).

Keyhole number and aspect-ratio law of Gan et al., "Universal scaling laws of
keyhole stability and porosity in 3D printing of metals", Nat. Commun. 12,
2379 (2021):

    Ke = A P / ((T_l - T_0) pi rho cp sqrt(a V r0^3)),    e* = d / r0 = 0.4 (Ke - 1.4)

with r0 the beam radius. Stable keyhole for 1.4 <= Ke <= 6, unstable above 6.
"""
from __future__ import annotations
import math

from ..materials import Material
from ..preprocess.scanpath import _positive

GAN_SLOPE, GAN_ONSET, GAN_UNSTABLE = 0.4, 1.4, 6.0


def keyhole_number(material: Material, power: float, speed: float, beam_diameter: float,
                   absorptivity: float | None = None, preheat: float = 293.0) -> float:
    _positive(power=power, speed=speed, beam_diameter=beam_diameter)
    a = material.absorptivity if absorptivity is None else absorptivity
    r0 = beam_diameter / 2.0
    return a * power / ((material.melting_point - preheat) * math.pi * material.density
                        * material.specific_heat * math.sqrt(material.diffusivity * speed * r0 ** 3))


def keyhole_depth(ke: float, beam_diameter: float, slope: float = GAN_SLOPE,
                  onset: float = GAN_ONSET) -> float:
    """Vapour-depression depth (m); zero below the onset Keyhole number."""
    return max(0.0, slope * (ke - onset)) * beam_diameter / 2.0


def melt_pool(material: Material, power: float, speed: float, beam_diameter: float,
              absorptivity: float | None = None, preheat: float = 293.0,
              model: str = "keyhole"):
    """Melt-pool dimensions from the default fast model.

    Properties are evaluated near melting (``Material.near_melting``). Width and
    length come from the steady Eagar-Tsai solution. With ``model="keyhole"``
    the depth is the larger of the Eagar-Tsai depth and the Gan et al.
    vapour-depression depth; ``model="conduction"`` returns Eagar-Tsai alone;
    ``model="enthalpy"`` returns the numerical conduction model with latent
    heat and temperature-dependent properties (seconds per call, not milliseconds).
    """
    from dataclasses import replace
    from .analytical import eagar_tsai
    if model not in ("keyhole", "conduction", "enthalpy"):
        raise ValueError(f"model must be 'keyhole', 'conduction' or 'enthalpy', got {model!r}")
    hot = material.near_melting()
    if model == "enthalpy":
        from .numerical import conduction_track
        pool = conduction_track(material, power, speed, beam_diameter, absorptivity, preheat)
        ke = keyhole_number(hot, power, speed, beam_diameter, absorptivity, preheat)
        mode = "conduction" if ke < GAN_ONSET else ("stable_keyhole" if ke <= GAN_UNSTABLE else "unstable_keyhole")
        return replace(pool, keyhole_number=ke, mode=mode if pool.melted else "conduction")
    pool = eagar_tsai(hot, power, speed, beam_diameter, absorptivity, preheat)
    ke = keyhole_number(hot, power, speed, beam_diameter, absorptivity, preheat)
    mode = "conduction" if ke < GAN_ONSET else ("stable_keyhole" if ke <= GAN_UNSTABLE else "unstable_keyhole")
    if model == "conduction" or not pool.melted:
        return replace(pool, keyhole_number=ke, mode=mode if pool.melted else "conduction")
    depth = max(pool.depth, keyhole_depth(ke, beam_diameter))
    return replace(pool, depth=depth, keyhole_number=ke, mode=mode, tier=TIER)


TIER = "fast/eagar-tsai+keyhole-scaling"

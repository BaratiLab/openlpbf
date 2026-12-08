"""Defect-regime criteria from melt-pool dimensions (fast tier).

- Lack of fusion: (h / W)^2 + (t / D)^2 > 1 with hatch h, layer thickness t,
  pool width W and depth D (Tang, Pistorius and Beuth, Addit. Manuf. 14, 2017).
- Keyhole: normalized enthalpy A P / (pi rho cp T_m sqrt(a v r^3)) above a
  threshold, r the beam radius (after King et al., J. Mater. Process. Technol.
  214, 2014). The threshold is a calibrated number; see ``Thresholds``.
- Balling: pool length / width above a threshold (capillary instability).
"""
from __future__ import annotations
from dataclasses import dataclass
import math

from .materials import Material
from .meltpool.analytical import MeltPool
from .preprocess.scanpath import _positive

TIER = "fast/criteria"


@dataclass(frozen=True)
class Thresholds:
    lack_of_fusion: float = 1.0
    keyhole_enthalpy: float = 30.0   # literature-order default; calibrate before relying on it
    balling_length_to_width: float = 2.3   # NOT applied by default; see ``use_balling``
    use_balling: bool = False
    source: str = "defaults (uncalibrated)"


@dataclass(frozen=True)
class DefectReport:
    regime: str                 # "desirable", "lack_of_fusion", "keyhole" or "balling"
    lof_index: float
    normalized_enthalpy: float
    length_to_width: float
    tier: str = TIER


def lack_of_fusion_index(pool: MeltPool, hatch_spacing: float, layer_thickness: float) -> float:
    _positive(hatch_spacing=hatch_spacing, layer_thickness=layer_thickness)
    if not pool.melted:
        return math.inf
    return (hatch_spacing / pool.width) ** 2 + (layer_thickness / pool.depth) ** 2


def normalized_enthalpy(material: Material, power: float, speed: float, beam_diameter: float,
                        absorptivity: float | None = None) -> float:
    _positive(power=power, speed=speed, beam_diameter=beam_diameter)
    a = material.absorptivity if absorptivity is None else absorptivity
    h_s = material.density * material.specific_heat * material.melting_point
    r = beam_diameter / 2.0
    return a * power / (math.pi * h_s * math.sqrt(material.diffusivity * speed * r ** 3))


def classify(material: Material, pool: MeltPool, power: float, speed: float, beam_diameter: float,
             hatch_spacing: float, layer_thickness: float, thresholds: Thresholds = Thresholds(),
             absorptivity: float | None = None) -> DefectReport:
    lof = lack_of_fusion_index(pool, hatch_spacing, layer_thickness)
    enthalpy = normalized_enthalpy(material, power, speed, beam_diameter, absorptivity)
    ratio = pool.length / pool.width if pool.width > 0 else 0.0
    if lof > thresholds.lack_of_fusion:
        regime = "lack_of_fusion"
    elif enthalpy >= thresholds.keyhole_enthalpy:
        regime = "keyhole"
    elif thresholds.use_balling and ratio > thresholds.balling_length_to_width:
        regime = "balling"
    else:
        regime = "desirable"
    return DefectReport(regime, lof, enthalpy, ratio)

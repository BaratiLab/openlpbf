"""Calibration of the effective absorptivity against measured melt pools.

The MeltpoolNet tables (Akbari et al., 2022) are read from a user-supplied
path; they are not shipped with OpenLPBF.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np

from ..materials import get_material
from .analytical import pool_dimensions, unit_fields

_NAMES = {"SS316L": "316L", "Ti-6Al-4V": "Ti-6Al-4V", "IN718": "IN718"}
A_GRID = np.round(np.arange(0.10, 1.0001, 0.02), 2)


@dataclass(frozen=True)
class CalibrationResult:
    material: str
    absorptivity: float
    n: int
    median_abs_pct_error: float   # of depth, at the fitted absorptivity
    source: str


def load_meltpoolnet(path: str):
    """Laser powder-bed rows of the MeltpoolNet regression table, in SI units."""
    import pandas as pd
    raw = pd.read_csv(path)
    raw = raw[(raw["Process"] == "PBF") & (raw["Sub-process"] == "SLM") & raw["Material"].isin(_NAMES)]
    df = pd.DataFrame({
        "material": raw["Material"].map(_NAMES),
        "power": raw["Power"].astype(float),
        "speed": raw["Velocity"].astype(float) * 1e-3,
        "beam_diameter": raw["beam D"].astype(float) * 1e-6,
        "depth": raw["depth of meltpool"].astype(float) * 1e-6,
        "width": raw["width of melt pool"].astype(float) * 1e-6,
        "mode": raw["meltpool shape"],
    })
    df = df.dropna(subset=["power", "speed", "beam_diameter"])
    return df[(df.power > 0) & (df.speed > 0) & (df.beam_diameter > 0)].reset_index(drop=True)


def depth_width_curves(material: str, power: float, speed: float, beam_diameter: float,
                       a_grid=A_GRID, preheat: float = 293.0):
    """Predicted depth and width for every absorptivity in ``a_grid``.

    The temperature field is linear in absorbed power, so one field evaluation
    serves the whole grid.
    """
    m = get_material(material) if isinstance(material, str) else material
    d_t = m.melting_point - preheat
    scale = 1.0
    for _ in range(5):
        fields = unit_fields(m, speed, beam_diameter, float(a_grid.max()) * power, preheat, scale)
        out = [pool_dimensions(fields, d_t / (a * power)) for a in a_grid]
        if not any(o[4] for o in out):
            break
        scale *= 1.7
    return np.array([o[0] for o in out]), np.array([o[1] for o in out])


def fit_absorptivity(df, material: str, a_grid=A_GRID, source: str = "user data") -> CalibrationResult:
    """Absorptivity minimizing the median absolute log error of melt-pool depth."""
    rows = df[(df["material"] == material) & (df["depth"] > 0)]
    if len(rows) == 0:
        raise ValueError(f"no rows with a measured depth for {material!r}")
    pred = np.array([depth_width_curves(material, r.power, r.speed, r.beam_diameter, a_grid)[0]
                     for r in rows.itertuples()])
    meas = rows["depth"].to_numpy()[:, None]
    with np.errstate(divide="ignore"):
        err = np.abs(np.log(np.maximum(pred, 1e-9) / meas))
    j = int(np.argmin(np.median(err, axis=0)))
    pct = float(np.median(np.abs(pred[:, j] - meas[:, 0]) / meas[:, 0]) * 100.0)
    return CalibrationResult(material, float(a_grid[j]), len(rows), pct, source)

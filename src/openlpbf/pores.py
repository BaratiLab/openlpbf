"""Part-level pore map (fast tier): where lack-of-fusion, keyhole and spatter pores are expected in a build.

For every voxel of the part:

* **Lack of fusion.** The unmelted fraction from the geometric model behind the
  Tang et al. (2017) criterion: melt pools are half-ellipses of the local width
  and depth, laid at the hatch spacing and layer thickness; whatever no pool
  covers stays unmelted. Pool size varies along a track, so the fraction is
  averaged over a normal spread of pool sizes (``pool_variability``, assumed).
* **Keyhole.** A porosity that grows linearly with the excess of the local
  keyhole number over the unstable-keyhole value. The slope is ASSUMED; the
  keyhole boundary itself is not validated.
* **Local conditions.** The melt pool is evaluated at the voxel's interlayer
  temperature from the part-scale thermal model, so hot thin features get
  deeper pools (less lack of fusion, more keyhole).
* **Spatter.** Oversize spatter that landed on the next layer (from
  ``Build.spatter``) is added as individual sites.

The map is an expectation; ``pores`` is one random draw of discrete pores from
it. Compared with two published CT data sets in ``scripts/validate_porosity.py``:
the lack-of-fusion boundary is too pessimistic and the magnitudes are not predictive.
"""
from __future__ import annotations
from dataclasses import dataclass
import math
import numpy as np

TIER = "fast/geometric-lof+assumed-keyhole"


def unmelted_fraction(width: float, depth: float, hatch_spacing: float, layer_thickness: float, n: int = 64) -> float:
    """Area fraction no melt pool covers, for half-elliptical pools on a regular hatch and layer lattice.

    Zero exactly when (hatch/width)^2 + (layer/depth)^2 <= 1, the Tang et al. criterion.
    """
    if width <= 0 or depth <= 0:
        return 1.0
    y = (np.arange(n) + 0.5) / n * hatch_spacing
    z = (np.arange(n) + 0.5) / n * layer_thickness                 # depth below the top of the reference layer
    Y, Z = np.meshgrid(y, z, indexing="ij")
    covered = np.zeros(Y.shape, bool)
    for j in range(int(math.ceil(depth / layer_thickness)) + 1):   # pools of this layer and the layers above
        dz = Z + j * layer_thickness
        for i in range(-int(math.ceil(width / hatch_spacing)) - 1, int(math.ceil(width / hatch_spacing)) + 2):
            covered |= ((Y - i * hatch_spacing) / (width / 2.0)) ** 2 + (dz / depth) ** 2 <= 1.0
    return float(1.0 - covered.mean())


@dataclass(frozen=True)
class PoreCalibration:
    """Three corrections to the pore model, fitted to CT data (``scripts/calibrate_porosity.py``).

    * ``absorptivity_factor`` multiplies the bare-plate absorptivity (powder absorbs more);
    * ``lof_fill`` scales the geometric unmelted fraction (gaps are partly filled by powder and melt);
    * ``keyhole_law`` (a, b, c): keyhole porosity fraction = 10^a * Ke^b * (speed in m/s)^c / 100,
      replacing the assumed slope above a threshold.
    """
    absorptivity_factor: float = 1.0
    lof_fill: float = 1.0
    keyhole_law: tuple | None = None
    source: str = "uncalibrated"

    def porosity(self, material, power, speed, beam_diameter, hatch_spacing, layer_thickness, absorptivity=None,
                 preheat=293.0, pool_variability=0.08, model="keyhole"):
        """(lack-of-fusion fraction, keyhole fraction, pool) for one parameter set"""
        from .meltpool.keyhole import GAN_UNSTABLE, melt_pool
        a = (material.near_melting().absorptivity if absorptivity is None else absorptivity) * self.absorptivity_factor
        pool = melt_pool(material, power, speed, beam_diameter, min(a, 0.95), preheat, model=model)
        q = np.array([-1.6, -0.8, 0.0, 0.8, 1.6]); w = np.exp(-0.5 * q ** 2); w /= w.sum()
        lof = self.lof_fill * sum(wi * unmelted_fraction(pool.width * (1 + pool_variability * qi), pool.depth * (1 + pool_variability * qi),
                                                         hatch_spacing, layer_thickness) for qi, wi in zip(q, w))
        if self.keyhole_law is None:
            key = 0.01 * max(pool.keyhole_number / GAN_UNSTABLE - 1.0, 0.0)
        else:
            a_, b_, c_ = self.keyhole_law; key = min(10.0 ** a_ * pool.keyhole_number ** b_ * speed ** c_ / 100.0, 0.5)
        return float(lof), float(key), pool


# Fitted to all 35 values; on held-out halves it beats the uncalibrated model clearly and a constant only modestly
# (docs/validation/porosity_calibration.json). Not the default.
TI64_LUO2023 = PoreCalibration(1.3, 0.068, (-2.618, 2.008, -3.224),
                               "fitted to 35 Ti-6Al-4V CT values (Data in Brief 2023, doi:10.1016/j.dib.2023.108911)")


@dataclass
class PoreMap:
    grid: np.ndarray               # bool (nx, ny, nz): voxels of the part
    pitch: float                   # m
    origin: np.ndarray             # m, corner of voxel (0, 0, 0)
    lack_of_fusion: np.ndarray     # expected porosity fraction per voxel (0 outside the part)
    keyhole: np.ndarray
    pores: np.ndarray              # (m, 5): x, y, z, diameter (m), kind (0 lack of fusion, 1 keyhole, 2 spatter)
    preheat_range: tuple[float, float]
    sources: dict
    tier: str = TIER

    @property
    def porosity(self) -> np.ndarray:
        return self.lack_of_fusion + self.keyhole

    @property
    def relative_density(self) -> float:
        return float(1.0 - self.porosity[self.grid].mean())

    def summary(self) -> dict:
        g = self.grid
        kinds = self.pores[:, 4] if len(self.pores) else np.empty(0)
        return {"relative_density": self.relative_density,
                "lack_of_fusion_porosity": float(self.lack_of_fusion[g].mean()),
                "keyhole_porosity": float(self.keyhole[g].mean()),
                "worst_voxel_porosity": float(self.porosity[g].max()),
                "pores_drawn": {"lack_of_fusion": int((kinds == 0).sum()), "keyhole": int((kinds == 1).sum()),
                                "spatter": int((kinds == 2).sum())},
                "preheat_range_K": list(self.preheat_range), "tier": self.tier, "sources": self.sources}


def pore_map(build, pitch: float = 1e-3, thermal=None, spatter=None, pool_variability: float = 0.08,
             keyhole_slope: float = 0.01, lof_pore_diameter: float | None = None, keyhole_pore_diameter: float = 30e-6,
             max_pores: int = 200_000, seed: int = 0, calibration: PoreCalibration | None = None) -> PoreMap:
    """Expected porosity per voxel of a build, and one random draw of pores.

    ``thermal`` (a ``ThermalResult`` at the same pitch) supplies local preheat;
    without it the plate temperature applies everywhere. ``spatter`` (a
    ``SpatterBuildResult``) adds its flaw sites. ``keyhole_slope`` is the
    porosity per unit of (keyhole number / unstable value - 1); assumed.
    """
    from .meltpool.keyhole import GAN_UNSTABLE, melt_pool
    rng = np.random.default_rng(seed)
    grid, origin = build._voxels(pitch)
    p = build.params
    if thermal is not None and thermal.cell_interlayer.shape == grid.shape:
        preheat = np.where(grid, np.nan_to_num(thermal.cell_interlayer, nan=353.0), 353.0)
    else:
        preheat = np.full(grid.shape, 353.0)
    lo, hi = float(preheat[grid].min()), float(preheat[grid].max())
    knots = np.unique(np.round(np.linspace(lo, min(hi, build.material.melting_point - 50.0), 4), 3))
    scales = 1.0 + pool_variability * np.array([-1.6, -0.8, 0.0, 0.8, 1.6])
    weights = np.exp(-0.5 * np.array([-1.6, -0.8, 0.0, 0.8, 1.6]) ** 2); weights /= weights.sum()
    lof_k, key_k = [], []
    for T0 in knots:
        pool = melt_pool(build.material, p.power, p.speed, build.machine.beam_diameter, build.absorptivity, float(T0),
                         model=build.meltpool_model)
        lof_k.append(sum(w * unmelted_fraction(pool.width * s, pool.depth * s, p.hatch_spacing, p.layer_thickness)
                         for s, w in zip(scales, weights)))
        key_k.append(keyhole_slope * max(pool.keyhole_number / GAN_UNSTABLE - 1.0, 0.0))
        if calibration is not None:
            lof_k[-1], key_k[-1], _ = calibration.porosity(build.material, p.power, p.speed, build.machine.beam_diameter, p.hatch_spacing,
                                                           p.layer_thickness, build.absorptivity, float(T0), pool_variability, build.meltpool_model)
    lof = np.where(grid, np.interp(preheat, knots, lof_k), 0.0)
    key = np.where(grid, np.interp(preheat, knots, key_k), 0.0)
    # one random draw of discrete pores
    d_lof = lof_pore_diameter or 0.6 * p.hatch_spacing
    out = []
    centres = origin + (np.argwhere(grid) + 0.5) * pitch
    for field, d_med, kind in ((lof[grid], d_lof, 0), (key[grid], keyhole_pore_diameter, 1)):
        expected = field * pitch ** 3 / (math.pi / 6.0 * d_med ** 3 * math.exp(4.5 * 0.4 ** 2))   # log-normal mean volume
        total = expected.sum()
        if total > max_pores:
            expected = expected * (max_pores / total)
        n = rng.poisson(expected)
        which = np.repeat(np.arange(len(n)), n)
        if which.size:
            xyz = centres[which] + rng.uniform(-0.5, 0.5, (which.size, 3)) * pitch
            d = d_med * np.exp(0.4 * rng.standard_normal(which.size))
            out.append(np.column_stack([xyz, d, np.full(which.size, kind)]))
    if spatter is not None and len(spatter.sites):
        s = spatter.sites
        z = np.array([build.layers[0].z + (int(i) - build.layers[0].index) * p.layer_thickness for i in s[:, 3]])
        out.append(np.column_stack([s[:, 0], s[:, 1], z, s[:, 2], np.full(len(s), 2)]))
    pores = np.vstack(out) if out else np.empty((0, 5))
    return PoreMap(grid, pitch, np.asarray(origin, float), lof, key, pores, (lo, hi),
                   {"lack_of_fusion": "geometric model of Tang et al. (2017); pool variability assumed" + (f"; {calibration.source}" if calibration else ""),
                    "keyhole": calibration.source if calibration and calibration.keyhole_law else "assumed slope above an unvalidated keyhole boundary",
                    "spatter": "fast-tier spatter sites" if spatter is not None else "not included",
                    "preheat": getattr(thermal, "tier", "plate temperature everywhere")})

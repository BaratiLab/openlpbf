"""Process map: melt-pool size and defect regime over a grid of laser power and scan speed."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np

from .defects import Thresholds, classify
from .materials import Material, get_material
from .meltpool.keyhole import melt_pool

REGIMES = ("lack_of_fusion", "desirable", "keyhole", "balling")


@dataclass(frozen=True)
class ProcessMap:
    """Arrays are indexed [power, speed]."""
    material: str
    powers: np.ndarray            # W
    speeds: np.ndarray            # m/s
    beam_diameter: float
    hatch_spacing: float
    layer_thickness: float
    depth: np.ndarray
    width: np.ndarray
    length: np.ndarray
    keyhole_number: np.ndarray
    lof_index: np.ndarray
    regime: np.ndarray            # strings from REGIMES
    tier: str

    def window(self) -> np.ndarray:
        """Boolean mask of the points classified as desirable."""
        return self.regime == "desirable"

    def build_rate(self) -> np.ndarray:
        """Volumetric build rate, speed x hatch x layer, in m^3/s, with the same shape as the maps."""
        return np.broadcast_to(self.speeds[None, :] * self.hatch_spacing * self.layer_thickness, self.depth.shape)

    def fastest_desirable(self):
        """(power, speed) of the desirable point with the highest scan speed, or None."""
        ok = np.argwhere(self.window())
        if ok.size == 0:
            return None
        i, j = max(ok, key=lambda ij: (self.speeds[ij[1]], -self.powers[ij[0]]))
        return float(self.powers[i]), float(self.speeds[j])

    def plot(self, ax=None):
        import matplotlib.pyplot as plt
        from matplotlib.colors import ListedColormap
        from matplotlib.patches import Patch
        ax = ax or plt.subplots(figsize=(5.2, 4.0))[1]
        colors = ["#4C78A8", "#59A14F", "#E15759", "#B279A2"]
        code = np.vectorize(REGIMES.index)(self.regime)
        ax.pcolormesh(self.speeds, self.powers, code, cmap=ListedColormap(colors), vmin=-0.5, vmax=3.5, shading="nearest")
        cs = ax.contour(self.speeds, self.powers, self.depth * 1e6, colors="k", linewidths=0.6)
        ax.clabel(cs, fmt="%.0f um", fontsize=7)
        present = [r for r in REGIMES if (self.regime == r).any()]
        ax.legend(handles=[Patch(color=colors[REGIMES.index(r)], label=r.replace("_", " ")) for r in present],
                  fontsize=7, loc="lower right", framealpha=0.9)
        ax.set(xlabel="scan speed (m/s)", ylabel="laser power (W)",
               title=f"{self.material}: regime and melt-pool depth")
        return ax


def process_map(material: Material | str, powers, speeds, beam_diameter: float, hatch_spacing: float,
                layer_thickness: float, absorptivity: float | None = None, preheat: float = 293.0,
                model: str = "keyhole", thresholds: Thresholds = Thresholds()) -> ProcessMap:
    """Evaluate the fast melt-pool model and the defect criteria on a power x speed grid."""
    m = get_material(material) if isinstance(material, str) else material
    powers, speeds = np.atleast_1d(np.asarray(powers, float)), np.atleast_1d(np.asarray(speeds, float))
    shape = (powers.size, speeds.size)
    depth, width, length, ke, lof = (np.zeros(shape) for _ in range(5))
    regime = np.empty(shape, dtype="U16")
    tier = ""
    for i, p in enumerate(powers):
        for j, v in enumerate(speeds):
            pool = melt_pool(m, float(p), float(v), beam_diameter, absorptivity, preheat, model=model)
            rep = classify(m.near_melting(), pool, float(p), float(v), beam_diameter, hatch_spacing,
                           layer_thickness, thresholds, absorptivity)
            depth[i, j], width[i, j], length[i, j] = pool.depth, pool.width, pool.length
            ke[i, j], lof[i, j], regime[i, j], tier = rep.keyhole_number, rep.lof_index, rep.regime, pool.tier
    return ProcessMap(m.name, powers, speeds, beam_diameter, hatch_spacing, layer_thickness,
                      depth, width, length, ke, lof, regime, tier + "+criteria")

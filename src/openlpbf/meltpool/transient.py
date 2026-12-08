"""Transient Eagar-Tsai solver for arbitrary scan paths.

Adapted from the Barati Farimani Lab's ``amdt`` package (class ``EagarTsai``;
Peter Pak and Francis Ogoke; MIT), which follows the stored-line-solution
strategy of Wolfer et al. for transient conduction along arbitrary paths.
Changes: plotting, debugging hooks and the scikit-image dependency removed;
material and beam arguments taken from OpenLPBF objects.
"""
from __future__ import annotations
import numpy as np
from scipy import integrate
from scipy.ndimage import gaussian_filter

from ..materials import Material

TIER = "fast/eagar-tsai-transient"


class EagarTsaiTransient:
    def __init__(self, material: Material, power: float, speed: float, beam_diameter: float,
                 cell: float = 20e-6, bounds: dict | None = None, absorptivity: float | None = None,
                 start: tuple[float, float] = (0.0, 0.0), boundary: str = "flux",
                 preheat: float = 300.0):
        bounds = bounds or {"x": [0.0, 1000e-6], "y": [0.0, 1000e-6], "z": [-300e-6, 0.0]}
        self.material, self.P, self.V = material, power, speed
        self.sigma = beam_diameter / 4.0
        self.A = material.absorptivity if absorptivity is None else absorptivity
        self.bc, self.cell, self.T0 = boundary, cell, preheat
        self.D = material.diffusivity
        self.xs = np.arange(bounds["x"][0], bounds["x"][1], cell)
        self.ys = np.arange(bounds["y"][0], bounds["y"][1], cell)
        self.zs = np.arange(bounds["z"][0], bounds["z"][1] + cell, cell)
        self.location = list(start)
        self.location_idx = [int(np.argmin(np.abs(self.xs - start[0]))),
                             int(np.argmin(np.abs(self.ys - start[1])))]
        self.theta = np.full((len(self.xs), len(self.ys), len(self.zs)), preheat, dtype=float)
        self.time = 0.0

    def _kernel(self, t, coeff, xs, ys, phi):
        x = xs[:, None, None, None]
        y = ys[None, :, None, None]
        z = self.zs[None, None, :, None]
        xp, yp = -self.V * t * np.cos(phi), -self.V * t * np.sin(phi)
        lam = np.sqrt(4.0 * self.D * t)
        gamma = np.sqrt(2.0 * self.sigma ** 2 + lam ** 2)
        term = self.sigma * lam * np.sqrt(2.0 * np.pi) / gamma
        return (coeff * (4.0 * self.D * t) ** -1.5
                * term * np.exp(-((x - xp) ** 2) / gamma ** 2)
                * term * np.exp(-((y - yp) ** 2) / gamma ** 2)
                * 2.0 * np.exp(-(z ** 2) / (4.0 * self.D * t)))

    def _line_solution(self, dt, phi, power):
        m = self.material
        coeff = power * self.A / (2.0 * np.pi * m.density * m.specific_heat
                                  * self.sigma ** 2 * np.pi ** 1.5)
        xs = self.xs - self.xs[len(self.xs) // 2]
        ys = self.ys - self.ys[len(self.ys) // 2]
        rise, _ = integrate.fixed_quad(self._kernel, dt / 50000.0, dt, args=(coeff, xs, ys, phi), n=75)
        return rise

    def _diffuse(self, dt):
        sig = np.sqrt(2.0 * self.D * dt)
        pad = max(1, int((4.0 * sig) // (self.cell * 2.0)))
        rise = np.pad(self.theta, pad, mode="reflect") - self.T0
        flip = rise.copy()
        if self.bc == "temp":
            flip[-pad:, :, :], flip[:pad, :, :] = -rise[-pad:, :, :], -rise[:pad, :, :]
            flip[:, -pad:, :], flip[:, :pad, :] = -rise[:, -pad:, :], -rise[:, :pad, :]
        flip[:, :, :pad] = -rise[:, :, :pad]
        self.theta = gaussian_filter(flip, sigma=sig / self.cell)[pad:-pad, pad:-pad, pad:-pad] + self.T0

    def forward(self, dt: float, phi: float, power: float | None = None) -> None:
        """Advance by ``dt`` seconds while scanning in direction ``phi`` (rad)."""
        if dt <= 0:
            raise ValueError(f"dt must be positive, got {dt!r}")
        power = self.P if power is None else power
        rise = self._line_solution(dt, phi, power)
        self._diffuse(dt)
        step = self.V * dt
        roll_x = -(len(self.xs) // 2) + self.location_idx[0] + int(np.rint(step * np.cos(phi) / self.cell))
        roll_y = -(len(self.ys) // 2) + self.location_idx[1] + int(np.rint(step * np.sin(phi) / self.cell))
        self.theta += np.roll(rise, (roll_x, roll_y, 0), axis=(0, 1, 2))
        self.location[0] += step * np.cos(phi)
        self.location[1] += step * np.sin(phi)
        self.location_idx[0] += int(np.rint(step * np.cos(phi) / self.cell))
        self.location_idx[1] += int(np.rint(step * np.sin(phi) / self.cell))
        self.time += dt

    def pool_dimensions(self) -> tuple[float, float, float]:
        """Depth, width and length of the molten region (m), to one cell."""
        molten = self.theta > self.material.melting_point
        if not molten.any():
            return 0.0, 0.0, 0.0
        ix, iy, iz = np.where(molten)
        depth = -self.zs[iz.min()]
        return float(depth), float((np.ptp(iy) + 1) * self.cell), float((np.ptp(ix) + 1) * self.cell)

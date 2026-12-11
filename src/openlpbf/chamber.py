"""Shielding-gas flow over the build plate, fast tier: a prescribed velocity profile.

The detailed tier (a flow solve in the chamber cross-section) is in
``openlpbf.detailed.gasflow``; both expose ``velocity(points)``.
"""
from __future__ import annotations
from dataclasses import dataclass
import math
import numpy as np

from .machine import Machine


@dataclass(frozen=True)
class Gas:
    name: str
    density: float        # kg/m^3 at about 300 K and 1 atm
    viscosity: float      # Pa s
    conductivity: float = 0.0177     # W/(m K) at about 300 K
    specific_heat: float = 520.0     # J/(kg K)


GASES = {"argon": Gas("argon", 1.62, 2.27e-5), "nitrogen": Gas("nitrogen", 1.14, 1.78e-5, 0.026, 1040.0)}


@dataclass(frozen=True)
class GasProfile:
    """Gas velocity parallel to the plate: a power-law boundary layer under a uniform stream.

    u(z) = speed * min(z / boundary_layer, 1) ** exponent along ``direction``,
    reduced linearly by ``decay`` (a fraction) from the inlet side of the plate
    to the outlet side. Above ``sheet_height`` the speed falls smoothly to
    ``upper_fraction`` of it over one further sheet height. The numbers are inputs; none is measured on a machine.
    """
    speed: float = 2.0                           # m/s above the boundary layer
    direction: tuple[float, float] = (-1.0, 0.0)  # unit vector in the plate plane
    boundary_layer: float = 5e-3                 # m
    exponent: float = 1.0 / 7.0
    decay: float = 0.0                           # fraction of speed lost across the plate
    sheet_height: float = 0.05                   # m, thickness of the fast gas sheet over the plate
    upper_fraction: float = 0.25                 # speed above the sheet, as a fraction of ``speed``
    plate_length: float = 0.25                   # m, along the flow, centred on the origin
    gas: Gas = GASES["argon"]
    source: str = "assumed profile; not measured"
    tier: str = "fast/prescribed-profile"

    def __post_init__(self):
        n = math.hypot(*self.direction)
        if self.speed < 0 or self.boundary_layer <= 0 or not 0.0 <= self.decay <= 1.0 or n == 0:
            raise ValueError("speed >= 0, boundary_layer > 0, 0 <= decay <= 1 and a non-zero direction are required")
        object.__setattr__(self, "direction", (self.direction[0] / n, self.direction[1] / n))

    def velocity(self, points: np.ndarray) -> np.ndarray:
        """Gas velocity (n, 3) at ``points`` (n, 3), plate coordinates in m with z up from the plate."""
        p = np.atleast_2d(np.asarray(points, float))
        d = np.array(self.direction)
        s = np.clip((p[:, :2] @ d) / self.plate_length + 0.5, 0.0, 1.0)     # 0 at the inlet edge, 1 at the outlet edge
        shape = np.clip(p[:, 2] / self.boundary_layer, 0.0, 1.0) ** self.exponent
        above = np.clip((p[:, 2] - self.sheet_height) / self.sheet_height, 0.0, 1.0)
        shape = shape * (1.0 - (1.0 - self.upper_fraction) * above * above * (3.0 - 2.0 * above))
        u = self.speed * shape * (1.0 - self.decay * s)
        return np.column_stack([u * d[0], u * d[1], np.zeros(len(p))])


def gas_profile(machine: Machine, **overrides) -> GasProfile:
    """The profile implied by a machine preset's layout (speed and direction along x)."""
    lay = machine.layout
    kw = dict(speed=lay.gas_speed, direction=(float(lay.gas_direction), 0.0), plate_length=machine.build_volume[0],
              gas=GASES.get(machine.gas, GASES["argon"]), source=f"{machine.name} preset: {lay.source}")
    kw.update(overrides)
    return GasProfile(**kw)

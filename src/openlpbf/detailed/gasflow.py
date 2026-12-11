"""Solved shielding-gas flow in the chamber's vertical cross-section (detailed tier).

Steady two-dimensional incompressible flow in the plane of the gas stream (x
along the flow, z up), in stream-function / vorticity form on a uniform grid:
first-order upwind advection, central diffusion, explicit pseudo-time stepping
to a steady state, with a sparse direct solve for the stream function each step.
Gas enters through a slot in the upstream wall and leaves through a slot in the
downstream wall; all other boundaries are no-slip walls.

Limits, which matter: the real flow is turbulent (slot Reynolds number of
several thousand) and three-dimensional. Here it is laminar at a chosen, much
lower Reynolds number, which stands in for an eddy viscosity and is not derived
from the gas; the chamber is an empty rectangle with no recoater, optics or
plate recess; and the field is uniform across the stream. Treat the result as a
qualitative flow pattern (jet, recirculation, slowing along the plate), not a
prediction for a machine.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu

from ..chamber import GASES, Gas

TIER = "detailed/2d-laminar-flow-solve"


@dataclass
class SolvedGasFlow:
    x: np.ndarray                 # (nx,) m from the inlet wall
    z: np.ndarray                 # (nz,) m above the floor
    u: np.ndarray                 # (nx, nz) velocity along the stream, m/s
    w: np.ndarray                 # (nx, nz) vertical velocity, m/s
    stream_function: np.ndarray
    direction: tuple[float, float]
    gas: Gas
    reynolds: float               # inlet speed x slot height / effective viscosity
    residual: float               # last relative change of vorticity per step
    steps: int
    converged: bool
    tier: str = TIER

    def velocity(self, points: np.ndarray) -> np.ndarray:
        """Gas velocity (n, 3) at plate coordinates (n, 3); the plate centre is at the middle of the chamber floor."""
        p = np.atleast_2d(np.asarray(points, float))
        d = np.array(self.direction)
        s = p[:, :2] @ d + 0.5 * self.x[-1]
        fx = np.clip(s / (self.x[1] - self.x[0]), 0.0, len(self.x) - 1.000001)
        fz = np.clip(p[:, 2] / (self.z[1] - self.z[0]), 0.0, len(self.z) - 1.000001)
        i, k = fx.astype(int), fz.astype(int)
        a, b = fx - i, fz - k

        def interp(f):
            return ((1 - a) * (1 - b) * f[i, k] + a * (1 - b) * f[i + 1, k] + (1 - a) * b * f[i, k + 1]
                    + a * b * f[i + 1, k + 1])
        u, w = interp(self.u), interp(self.w)
        inside = (s >= 0.0) & (s <= self.x[-1]) & (p[:, 2] <= self.z[-1])
        u, w = np.where(inside, u, 0.0), np.where(inside, w, 0.0)
        return np.column_stack([u * d[0], u * d[1], w])

    def speed_along_plate(self, height: float = 0.01) -> np.ndarray:
        """Streamwise velocity at a fixed height above the floor, at every x."""
        k = height / (self.z[1] - self.z[0])
        k0 = min(int(k), len(self.z) - 2)
        return self.u[:, k0] + (k - k0) * (self.u[:, k0 + 1] - self.u[:, k0])


def _solve(length, height, inlet, outlet, speed, reynolds, nx, nz, max_steps, tol, direction, gas):
    x, z = np.linspace(0.0, length, nx), np.linspace(0.0, height, nz)
    hx, hz = x[1] - x[0], z[1] - z[0]
    slot = inlet[1] - inlet[0]
    nu = speed * slot / reynolds
    flux = speed * slot
    psi_in = np.clip((z - inlet[0]) / slot, 0.0, 1.0) * flux
    in_slot = (z > inlet[0]) & (z < inlet[1])
    out_slot = (z > outlet[0]) & (z < outlet[1])
    psi_out_wall = np.where(z >= outlet[1], flux, 0.0)
    # Poisson operator for interior nodes
    mx, mz = nx - 2, nz - 2
    lap = (sparse.kron(sparse.diags([1.0, -2.0, 1.0], [-1, 0, 1], (mx, mx)) / hx ** 2, sparse.identity(mz))
           + sparse.kron(sparse.identity(mx), sparse.diags([1.0, -2.0, 1.0], [-1, 0, 1], (mz, mz)) / hz ** 2))
    lu = splu(sparse.csc_matrix(lap))
    psi = np.tile(psi_in, (nx, 1)).astype(float)
    psi[:, 0], psi[:, -1] = 0.0, flux
    omega = np.zeros((nx, nz))
    dt = 0.4 * min(hx, hz) / (speed + 4.0 * nu / min(hx, hz))
    residual, step = np.inf, 0
    for step in range(1, max_steps + 1):
        # stream function
        psi[0], psi[:, 0], psi[:, -1] = psi_in, 0.0, flux
        psi[-1] = np.where(out_slot, psi[-2], psi_out_wall)
        rhs = -omega[1:-1, 1:-1].copy()
        rhs[0] -= psi[0, 1:-1] / hx ** 2
        rhs[-1] -= psi[-1, 1:-1] / hx ** 2
        rhs[:, 0] -= psi[1:-1, 0] / hz ** 2
        rhs[:, -1] -= psi[1:-1, -1] / hz ** 2
        psi[1:-1, 1:-1] = lu.solve(rhs.ravel()).reshape(mx, mz)
        u = np.zeros((nx, nz)); w = np.zeros((nx, nz))
        u[:, 1:-1] = (psi[:, 2:] - psi[:, :-2]) / (2 * hz)
        w[1:-1] = -(psi[2:] - psi[:-2]) / (2 * hx)
        # wall vorticity (Thom), open boundaries
        omega[:, 0] = -2.0 * (psi[:, 1] - psi[:, 0]) / hz ** 2
        omega[:, -1] = -2.0 * (psi[:, -2] - psi[:, -1]) / hz ** 2
        omega[0] = np.where(in_slot, 0.0, -2.0 * (psi[1] - psi[0]) / hx ** 2)
        omega[-1] = np.where(out_slot, omega[-2], -2.0 * (psi[-2] - psi[-1]) / hx ** 2)
        # transport
        c = omega[1:-1, 1:-1]
        uc, wc = u[1:-1, 1:-1], w[1:-1, 1:-1]
        adv = (np.where(uc > 0, c - omega[:-2, 1:-1], omega[2:, 1:-1] - c) * uc / hx
               + np.where(wc > 0, c - omega[1:-1, :-2], omega[1:-1, 2:] - c) * wc / hz)
        dif = nu * ((omega[2:, 1:-1] - 2 * c + omega[:-2, 1:-1]) / hx ** 2
                    + (omega[1:-1, 2:] - 2 * c + omega[1:-1, :-2]) / hz ** 2)
        change = dt * (dif - adv)
        omega[1:-1, 1:-1] = c + change
        if step % 50 == 0:
            residual = float(np.abs(change).max() / max(np.abs(omega).max(), 1e-30))
            if residual < tol:
                break
    u[0] = np.gradient(psi[0], hz)
    u[-1] = np.gradient(psi[-1], hz)
    return SolvedGasFlow(x, z, u, w, psi.copy(), direction, gas, reynolds, residual, step, residual < tol)


def solve_chamber(length: float = 0.8, height: float = 0.45, inlet=(0.01, 0.06), outlet=(0.01, 0.08),
                  speed: float = 2.0, reynolds: float = 150.0, nx: int = 161, nz: int = 91,
                  direction=(-1.0, 0.0), gas: Gas = GASES["argon"], max_steps: int = 40000,
                  tol: float = 2e-6) -> SolvedGasFlow:
    """Flow from an inlet slot to an outlet slot across a rectangular chamber cross-section.

    ``inlet`` and ``outlet`` are (bottom, top) heights of the slots, ``speed``
    the uniform inlet speed, ``reynolds`` the slot Reynolds number the solve is
    run at (an eddy-viscosity stand-in; see the module notes). ``direction`` is
    the flow direction in plate coordinates.
    """
    if not (0 <= inlet[0] < inlet[1] <= height and 0 <= outlet[0] < outlet[1] <= height):
        raise ValueError("slots must lie within the chamber height, bottom below top")
    if speed <= 0 or reynolds <= 0:
        raise ValueError("speed and reynolds must be positive")
    n = float(np.hypot(*direction))
    return _solve(length, height, inlet, outlet, speed, reynolds, nx, nz, max_steps, tol,
                  (direction[0] / n, direction[1] / n), gas)


def solve_channel(length: float, height: float, speed: float, reynolds: float, nx: int = 121, nz: int = 31,
                  max_steps: int = 40000, tol: float = 1e-6) -> SolvedGasFlow:
    """Uniform inflow over the full height of a plane channel; used to check the solver against Poiseuille flow."""
    return _solve(length, height, (0.0, height), (0.0, height), speed, reynolds, nx, nz, max_steps, tol,
                  (1.0, 0.0), GASES["argon"])


@dataclass
class WallJetFlow:
    """A solved flow with a turbulent wall jet laid over the plate.

    The laminar solve leaves the gas almost still in the first millimetres above the plate, where a real machine's lower
    nozzle drives a fast attached jet. Here the speed along the flow direction is at least
    ``bed_speed * min(z / boundary_layer, 1) ** (1/7)`` up to ``sheet_height`` (fading to nothing over one further sheet
    height); elsewhere the solved field is used unchanged. ``bed_speed`` and ``sheet_height`` are inputs to be measured
    or calibrated, not results of the solve.
    """
    flow: SolvedGasFlow
    bed_speed: float
    boundary_layer: float = 3e-3
    sheet_height: float = 0.03
    tier: str = "detailed/2d-laminar-flow-solve+prescribed-wall-jet"

    def __post_init__(self):
        if self.bed_speed < 0 or self.boundary_layer <= 0 or self.sheet_height <= 0:
            raise ValueError("bed_speed >= 0, boundary_layer > 0 and sheet_height > 0 are required")
        self.gas = self.flow.gas

    def velocity(self, points: np.ndarray) -> np.ndarray:
        p = np.atleast_2d(np.asarray(points, float))
        v = self.flow.velocity(p)
        d = np.array(self.flow.direction)
        z = np.maximum(p[:, 2], 0.0)
        fade = np.clip((z - self.sheet_height) / self.sheet_height, 0.0, 1.0)
        jet = self.bed_speed * np.clip(z / self.boundary_layer, 0.0, 1.0) ** (1.0 / 7.0) * (1.0 - fade * fade * (3.0 - 2.0 * fade))
        along = v[:, :2] @ d
        extra = np.maximum(jet - along, 0.0)
        v[:, 0] += extra * d[0]; v[:, 1] += extra * d[1]
        return v

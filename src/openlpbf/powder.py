"""Powder and recoater models.

Fast tier: ``PowderLayer``, a uniform layer with a stated packing density.
Patch tier: ``spread_patch``, a 2D (x-z) soft-sphere discrete-element
simulation of a blade spreading polydisperse powder over a flat surface.

The patch model is two-dimensional: particles are spheres for mass and
weight but move in a vertical plane. Its packing numbers are area fractions
and are not interchangeable with 3D packing densities. It has not been
validated against spreading experiments.
"""
from __future__ import annotations
from dataclasses import dataclass, field
import math
import numpy as np
from scipy.spatial import cKDTree

from .preprocess.scanpath import _positive

G = 9.81


@dataclass(frozen=True)
class PowderSpec:
    """Powder described by its size distribution and contact parameters."""
    d10: float = 20e-6          # m
    d50: float = 32e-6          # m
    d90: float = 45e-6          # m
    density: float = 8000.0     # kg/m^3, solid density of the alloy
    friction: float = 0.4       # particle-particle and particle-wall sliding friction
    restitution: float = 0.4    # normal coefficient of restitution
    bond_number: float = 0.0    # cohesive pull-off force / particle weight (0 = cohesionless)
    source: str = "typical gas-atomized 15-45 um LPBF powder; assumed values"

    def __post_init__(self):
        _positive(d10=self.d10, d50=self.d50, d90=self.d90, density=self.density)
        if not self.d10 < self.d50 < self.d90:
            raise ValueError("powder sizes must satisfy d10 < d50 < d90")
        if not 0.0 < self.restitution <= 1.0:
            raise ValueError(f"restitution must be in (0, 1], got {self.restitution!r}")

    @property
    def log_sigma(self) -> float:
        """Log-normal shape parameter matching d10 and d90."""
        return math.log(self.d90 / self.d10) / (2.0 * 1.2815515655446004)

    def sample_diameters(self, n: int, rng=None) -> np.ndarray:
        """Draw ``n`` diameters from a log-normal fit, truncated to [d10/1.15, 1.15 d90]."""
        rng = np.random.default_rng(rng)
        out = np.empty(0)
        while out.size < n:
            d = rng.lognormal(math.log(self.d50), self.log_sigma, size=2 * n)
            out = np.concatenate([out, d[(d >= self.d10 / 1.15) & (d <= 1.15 * self.d90)]])
        return out[:n]


@dataclass(frozen=True)
class Recoater:
    kind: str = "blade"
    speed: float = 0.10          # m/s
    blade_thickness: float = 200e-6   # m, for the patch model
    source: str = "assumed typical blade recoater settings"

    def __post_init__(self):
        _positive(speed=self.speed, blade_thickness=self.blade_thickness)
        if self.kind != "blade":
            raise ValueError("only a blade recoater is implemented")

    def sweep_time(self, travel: float) -> float:
        return travel / self.speed


@dataclass(frozen=True)
class PowderLayer:
    """Fast tier: a uniform powder layer.

    In steady state each layer drop ``t`` consolidates to solid of thickness
    ``t``, so the powder actually spread has thickness ``t / packing``.
    """
    nominal_thickness: float           # m, platform drop per layer
    packing_density: float = 0.5       # assumed; typical reported range is about 0.4-0.6
    tier: str = "fast/uniform-layer"

    def __post_init__(self):
        _positive(nominal_thickness=self.nominal_thickness)
        if not 0.0 < self.packing_density < 0.75:
            raise ValueError(f"packing_density must be in (0, 0.75), got {self.packing_density!r}")

    @property
    def effective_thickness(self) -> float:
        return self.nominal_thickness / self.packing_density


def dose_check(build_area: float, layer: PowderLayer, dispenser_area: float,
               dispenser_step: float, overdose: float = 1.5) -> dict:
    """Is the powder pushed up by the dispenser enough for one layer?

    Compares the dispensed volume with the volume the layer needs times an
    overdose factor. A ratio below 1 means a short feed.
    """
    _positive(build_area=build_area, dispenser_area=dispenser_area, dispenser_step=dispenser_step,
              overdose=overdose)
    needed = build_area * layer.nominal_thickness * overdose
    supplied = dispenser_area * dispenser_step
    return dict(needed_volume=needed, supplied_volume=supplied, ratio=supplied / needed,
                short_feed=supplied < needed)


@dataclass
class SpreadResult:
    x: np.ndarray               # final particle centres, m
    z: np.ndarray
    radius: np.ndarray
    gap: float
    blade_x: float              # final position of the blade's leading face
    window: tuple[float, float]  # x-range over which the layer statistics were taken
    area_fraction: float        # solid area / (window length * gap), 2D
    coverage: float             # fraction of the window length shadowed by particles
    mean_height: float          # mean top-surface height over covered columns, m
    roughness: float            # standard deviation of that height, m
    n_deposited: int
    n_total: int
    steps: int
    completed: bool = True      # False if the run stopped at max_steps before the blade finished
    frames: list = field(default_factory=list)   # (time, blade_x, x, z) snapshots
    floor_x: np.ndarray = field(default_factory=lambda: np.empty(0))   # centres of the fixed surface bumps
    floor_radius: float = 0.0
    tier: str = "patch/dem-2d"


def _settle_time(height: float) -> float:
    return 2.5 * math.sqrt(2.0 * height / G)


def spread_patch(powder: PowderSpec = PowderSpec(), recoater: Recoater = Recoater(),
                 gap: float = 60e-6, length: float = 0.8e-3, heap_particles: int = 350,
                 stiffness: float = 10.0, seed: int = 0, frame_interval: float | None = None,
                 floor_roughness: float = 8e-6,
                 max_steps: int = 3_000_000) -> SpreadResult:
    """Spread a heap of powder with a blade over a flat surface (2D DEM).

    The heap is dropped and left to settle, then the blade pushes it. The
    blade travels until it has laid ``length`` of fresh layer beyond the spot
    where the settled heap ended; the statistics are taken over that stretch.

    Contacts use a linear spring and dashpot with Coulomb friction (no rolling
    resistance); cohesion is a constant pull-off force of ``bond_number`` times
    the lighter particle's weight while in contact. The surface carries fixed
    half-buried bumps of radius ``floor_roughness`` (0 for a smooth plate),
    standing in for the rough top of the previous layer; the gap is measured
    from the plane the bumps sit in. ``stiffness`` (N/m) is a
    softened contact stiffness, as usual in DEM, chosen to keep overlaps to a
    few percent of a radius.
    """
    _positive(gap=gap, length=length, stiffness=stiffness)
    if heap_particles < 10:
        raise ValueError("heap_particles must be at least 10")
    rng = np.random.default_rng(seed)
    r = powder.sample_diameters(heap_particles, rng) / 2.0
    n = len(r)
    m = powder.density * 4.0 / 3.0 * math.pi * r ** 3
    r_max, r_mean = float(r.max()), float(r.mean())
    # Heap: loose grid ahead of the blade, left to settle.
    cols = max(4, int(math.sqrt(n)))
    pitch = 2.3 * r_max
    idx = np.arange(n)
    x = (idx % cols) * pitch + r_max + rng.uniform(-0.1, 0.1, n) * r_max
    z = (idx // cols) * pitch + r_max + rng.uniform(0.0, 0.2, n) * r_max
    heap_width = cols * pitch
    blade0 = -0.5 * r_max                      # blade face starts just behind the heap
    n_free = n
    if floor_roughness > 0.0:
        z += floor_roughness
        bx = np.arange(-0.5e-3, heap_width * 2.5 + length + 3e-3, 4.0 * floor_roughness)
        x = np.concatenate([x, bx])
        z = np.concatenate([z, np.zeros(len(bx))])
        r = np.concatenate([r, np.full(len(bx), floor_roughness)])
        m = np.concatenate([m, np.full(len(bx), 1e3 * m.max())])
        n = len(r)
    free = np.arange(n) < n_free
    vx = np.zeros(n)
    vz = np.zeros(n)
    k = stiffness
    m_min = float(m[:n_free].min())
    dt = 0.05 * math.pi * math.sqrt(0.5 * m_min / k)
    ln_e = math.log(powder.restitution)
    damp_ratio = -ln_e / math.sqrt(math.pi ** 2 + ln_e ** 2)
    mu = powder.friction
    kt_visc = 2.0 * damp_ratio * math.sqrt(k * 0.5 * m_min)   # tangential regularization
    settle = _settle_time(float(z.max()))
    t_end = math.inf
    heap_front = None
    skin = 0.4 * r_mean
    pairs = np.empty((0, 2), dtype=int)
    ref_x, ref_z = x.copy(), z.copy()
    frames, next_frame = [], 0.0
    t, steps = 0.0, 0
    blade_w = recoater.blade_thickness
    weight = m * G
    weight_free = np.where(free, weight, 0.0)

    def wall_force(pen, vn, vt, mass):
        """Normal and friction force for a wall contact.

        ``vn`` is the separation speed along the wall normal (positive when
        the particle moves away), ``vt`` the sliding speed relative to the wall.
        """
        c = 2.0 * damp_ratio * np.sqrt(k * mass)
        fn = np.maximum(k * pen - c * vn, 0.0)
        ft = -np.clip(kt_visc * vt, -mu * fn, mu * fn)
        return fn, ft

    while t < t_end and steps < max_steps:
        blade = blade0 + max(0.0, t - settle) * recoater.speed
        v_blade = recoater.speed if t >= settle else 0.0
        if heap_front is None and t >= settle:
            heap_front = float((x + r)[free].max())
            t_end = settle + (heap_front - blade0 + length + recoater.blade_thickness + 8.0 * r_max) / recoater.speed
        if steps == 0 or np.max((x - ref_x) ** 2 + (z - ref_z) ** 2) > (0.5 * skin) ** 2:
            tree = cKDTree(np.column_stack([x, z]))
            pairs = tree.query_pairs(2.0 * r_max + skin, output_type="ndarray")
            pairs = pairs[free[pairs[:, 0]] | free[pairs[:, 1]]]
            ref_x, ref_z = x.copy(), z.copy()
        fx = np.zeros(n)
        fz = -weight_free.copy()
        if len(pairs):
            i, j = pairs[:, 0], pairs[:, 1]
            dx, dz = x[j] - x[i], z[j] - z[i]
            dist = np.hypot(dx, dz)
            pen = r[i] + r[j] - dist
            hit = pen > 0.0
            if hit.any():
                i, j, dx, dz, dist, pen = i[hit], j[hit], dx[hit], dz[hit], dist[hit], pen[hit]
                nx, nz = dx / dist, dz / dist
                rvx, rvz = vx[j] - vx[i], vz[j] - vz[i]
                vn = rvx * nx + rvz * nz
                vt = -rvx * nz + rvz * nx
                m_eff = m[i] * m[j] / (m[i] + m[j])
                fn = np.maximum(k * pen - 2.0 * damp_ratio * np.sqrt(k * m_eff) * vn, 0.0)
                ft = np.clip(kt_visc * vt, -mu * fn, mu * fn)
                if powder.bond_number > 0.0:
                    fn = fn - powder.bond_number * np.minimum(weight[i], weight[j]) * (free[i] | free[j])
                px, pz = -fn * nx - ft * nz, -fn * nz + ft * nx      # force on i
                np.add.at(fx, i, px); np.add.at(fz, i, pz)
                np.add.at(fx, j, -px); np.add.at(fz, j, -pz)
        # floor (z = 0)
        pen = r - z
        hit = (pen > 0.0) & free
        if hit.any():
            fn, ft = wall_force(pen[hit], vz[hit], vx[hit], m[hit])
            fz[hit] += fn
            fx[hit] += ft
        # blade face: vertical surface x = blade for z > gap, moving at v_blade
        pen = r - (x - blade)
        hit = (pen > 0.0) & (z > gap) & (x > blade - blade_w) & free
        if hit.any():
            fn, ft = wall_force(pen[hit], vx[hit] - v_blade, vz[hit], m[hit])
            fx[hit] += fn
            fz[hit] += ft
        # blade bottom: horizontal surface z = gap for blade - w < x < blade
        pen = r - (gap - z)
        hit = (pen > 0.0) & (x < blade) & (x > blade - blade_w) & (z <= gap) & free
        if hit.any():
            fn, ft = wall_force(pen[hit], -vz[hit], vx[hit] - v_blade, m[hit])
            fz[hit] -= fn
            fx[hit] += ft
        # blade corner (blade, gap)
        cx, cz = x - blade, z - gap
        cd = np.hypot(cx, cz)
        hit = (cd < r) & (cx > 0.0) & (cz < 0.0) & (cd > 0.0) & free
        if hit.any():
            nx, nz = cx[hit] / cd[hit], cz[hit] / cd[hit]
            vn = (vx[hit] - v_blade) * nx + vz[hit] * nz
            fn, _ = wall_force(r[hit] - cd[hit], vn, np.zeros(hit.sum()), m[hit])
            fx[hit] += fn * nx
            fz[hit] += fn * nz
        vx += np.where(free, fx / m, 0.0) * dt
        vz += np.where(free, fz / m, 0.0) * dt
        x += vx * dt
        z += vz * dt
        t += dt
        steps += 1
        if frame_interval is not None and t >= next_frame:
            frames.append((t, blade, x[:n_free].copy(), z[:n_free].copy()))
            next_frame += frame_interval

    blade = blade0 + max(0.0, t - settle) * recoater.speed
    lo = (heap_front if heap_front is not None else heap_width) + 4.0 * r_max
    hi = blade - blade_w - 4.0 * r_max
    if hi <= lo:      # stopped early by max_steps: fall back to everything behind the blade
        lo, hi = 0.0, max(blade - blade_w, 1e-9)
    floor_x, floor_r = x[n_free:], r[n_free:]
    x, z, r = x[:n_free], z[:n_free], r[:n_free]
    inside = (x > lo) & (x < hi)
    cols_x = np.linspace(lo, hi, 400)
    top = np.zeros_like(cols_x)
    for xi, zi, ri in zip(x[inside | ((x > lo - r_max) & (x < hi + r_max))],
                          z[inside | ((x > lo - r_max) & (x < hi + r_max))],
                          r[inside | ((x > lo - r_max) & (x < hi + r_max))]):
        dxc = cols_x - xi
        m_ = np.abs(dxc) < ri
        top[m_] = np.maximum(top[m_], zi + np.sqrt(ri ** 2 - dxc[m_] ** 2))
    covered = top > 0.0
    area = float(np.sum(math.pi * r[inside] ** 2))
    return SpreadResult(
        x=x, z=z, radius=r, gap=gap, blade_x=blade, window=(lo, hi),
        area_fraction=area / ((hi - lo) * gap), coverage=float(covered.mean()),
        mean_height=float(top[covered].mean()) if covered.any() else 0.0,
        roughness=float(top[covered].std()) if covered.any() else 0.0,
        n_deposited=int(inside.sum()), n_total=n_free, steps=steps, frames=frames,
        floor_x=floor_x, floor_radius=float(floor_roughness), completed=bool(t >= t_end))

"""Three-dimensional powder spreading (patch tier) and the statistical build-scale layer (fast tier).

``spread_patch_3d`` is a soft-sphere discrete-element simulation of a blade
spreading polydisperse spheres over a rough plate, periodic across the blade.
Particles translate and rotate. Contacts use a linear spring and dashpot,
a tangential spring with Coulomb sliding (so a pile can stand at rest), a
rolling-resistance torque, and an optional constant pull-off force. ``sample_layer`` tiles a build plate with randomly
flipped and shifted copies of a patch's packing map.

Limits: spheres only, softened contact stiffness, no gas or electrostatic
forces, and one blade pass over a fixed plate
(no previously melted tracks or spatter under the layer).
"""
from __future__ import annotations
from dataclasses import dataclass, field
import math
import numpy as np
from scipy.spatial import cKDTree

from .powder import G, PowderSpec, Recoater
from .preprocess.scanpath import _positive

TIER = "patch/dem-3d-soft-sphere"
_BIG = 1.0   # m, box size given to the tree in the non-periodic directions


@dataclass
class SpreadResult3D:
    positions: np.ndarray          # (n, 3) final centres of the free particles, m
    radius: np.ndarray             # (n,)
    gap: float
    width: float                   # periodic width across the blade, m
    window: tuple[float, float]    # x-range the layer statistics were taken over
    packing_fraction: float        # solid volume in the window / (window area x gap)
    solid_height: float            # solid volume per unit area in the window, m
    coverage: float                # fraction of the window's plan area shadowed by particles
    mean_height: float             # mean top-surface height over covered pixels, m
    roughness: float               # standard deviation of that height, m
    packing_map: np.ndarray        # (nx, ny) packing fraction per cell
    height_map: np.ndarray         # top-surface height on a fine grid, m (0 where bare)
    cell: float                    # cell size of packing_map, m
    pixel: float                   # pixel size of height_map, m
    n_deposited: int
    n_total: int
    steps: int
    completed: bool
    stiffness: float
    frames: list = field(default_factory=list)   # (time, blade_x, positions) snapshots
    floor_xy: np.ndarray = field(default_factory=lambda: np.empty((0, 2)))
    floor_radius: float = 0.0
    tier: str = TIER

    @property
    def mean_surface_height(self) -> float:
        """Mean top-surface height over the whole window, bare plate counted as zero, m."""
        return float(self.height_map.mean())

    @property
    def packing_by_height(self) -> float:
        """Solid volume divided by (window area x mean surface height), as in Meier et al. 2019."""
        h = self.mean_surface_height
        return self.solid_height / h if h > 0.0 else 0.0


def _accumulate(n, idx, vec):
    return np.stack([np.bincount(idx, weights=vec[:, c], minlength=n) for c in range(3)], axis=1)


def spread_patch_3d(powder: PowderSpec = PowderSpec(), recoater: Recoater = Recoater(), gap: float = 90e-6,
                    length: float = 0.6e-3, width: float = 0.25e-3, heap_factor: float = 2.0,
                    stiffness: float = 10.0, rolling_friction: float = 0.05, floor_roughness: float = 8e-6,
                    seed: int = 0, cell: float | None = None, frame_interval: float | None = None,
                    max_steps: int = 600_000) -> SpreadResult3D:
    """Spread a heap of powder with a blade over a rough plate (3D DEM).

    A loose heap is dropped ahead of the blade under ten times gravity (to
    shorten the run), then left for 1 ms at normal gravity. The blade then pushes it until it has laid ``length`` of layer
    beyond the place where the settled heap ended; statistics are taken over
    that stretch. ``heap_factor`` is the powder supplied divided by the powder
    a layer at 55 % packing would need. The plate carries fixed half-buried
    bumps of radius ``floor_roughness``; the gap is measured from the plane
    they sit in. ``stiffness`` (N/m) is a softened contact stiffness.
    """
    _positive(gap=gap, length=length, width=width, heap_factor=heap_factor, stiffness=stiffness)
    if rolling_friction < 0.0 or floor_roughness < 0.0:
        raise ValueError("rolling_friction and floor_roughness must not be negative")
    rng = np.random.default_rng(seed)
    r_cap = 1.15 * powder.d90 / 2.0
    if width < 6.0 * r_cap:
        raise ValueError(f"width must be at least {6.0 * r_cap:.2e} m (three largest particles)")
    mean_volume = float(np.mean(math.pi / 6.0 * powder.sample_diameters(4000, rng) ** 3))
    margin = 4.0 * r_cap
    travel_guess = length + 2.0 * margin + recoater.blade_thickness
    n_free = int(math.ceil(heap_factor * travel_guess * width * gap * 0.55 / mean_volume))
    n_free = max(n_free, 60)
    r_free = powder.sample_diameters(n_free, rng) / 2.0
    r_max, r_mean = float(r_free.max()), float(r_free.mean())
    # Loose lattice ahead of the blade, sized so that the settled heap is about 0.6 times as tall as long.
    pitch = 2.1 * r_max
    ny = max(int(width / pitch), 1)
    heap_length = math.sqrt(n_free * mean_volume / 0.55 / (0.6 * width))
    nx = max(int(round(heap_length / pitch)), 2)
    idx = np.arange(n_free)
    pos = np.empty((n_free, 3))
    pos[:, 0] = (idx % nx) * pitch + r_max + rng.uniform(-0.04, 0.04, n_free) * r_max
    pos[:, 1] = ((idx // nx) % ny + 0.5) * (width / ny) + rng.uniform(-0.04, 0.04, n_free) * r_max
    pos[:, 2] = (idx // (nx * ny)) * pitch + r_max + floor_roughness + rng.uniform(0.0, 0.2, n_free) * r_max
    heap_height = float(pos[:, 2].max())
    blade_x = -0.5 * r_max
    blade_t = recoater.blade_thickness
    # Fixed bumps of the plate.
    if floor_roughness > 0.0:
        sp = 3.0 * floor_roughness
        gx = np.arange(-4.0 * sp, nx * pitch + 3.0 * heap_height + travel_guess + 0.5e-3, sp)
        gy = (np.arange(max(int(width / sp), 1)) + 0.5) * (width / max(int(width / sp), 1))
        bx, by = np.meshgrid(gx, gy, indexing="ij")
        bumps = np.stack([bx.ravel() + rng.uniform(-0.3, 0.3, bx.size) * floor_roughness,
                          by.ravel() + rng.uniform(-0.3, 0.3, bx.size) * floor_roughness,
                          np.zeros(bx.size)], axis=1)
    else:
        bumps = np.empty((0, 3))
    n_all = n_free + len(bumps)
    pos = np.vstack([pos, bumps])
    r = np.concatenate([r_free, np.full(len(bumps), floor_roughness)])
    free = np.arange(n_all) < n_free
    m = powder.density * 4.0 / 3.0 * math.pi * r ** 3
    m_dyn = np.where(free, m, 1e6 * m[:n_free].max())            # bumps act as immovable
    inertia = 0.4 * m * r ** 2
    weight = m * G
    vel, omega = np.zeros((n_all, 3)), np.zeros((n_all, 3))
    k = stiffness
    m_min = float(m[:n_free].min())
    dt = 0.05 * math.pi * math.sqrt(0.5 * m_min / k)
    ln_e = math.log(powder.restitution)
    zeta = -ln_e / math.sqrt(math.pi ** 2 + ln_e ** 2)
    mu, mu_r, bond = powder.friction, rolling_friction, powder.bond_number
    gamma_wall = 2.0 * zeta * np.sqrt(k * m)
    v_ref = 1e-3                                                   # m/s, regularization of rolling resistance
    settle_gravity = 10.0                                          # gravity multiplier while the heap is dropped
    settle = 1.6 * math.sqrt(2.0 * heap_height / (settle_gravity * G)) + 1.0e-3
    skin = 0.4 * r_mean
    cut = 2.0 * r_max + skin
    shift = np.array([0.4 * _BIG, 0.0, 0.4 * _BIG])
    box = np.array([_BIG, width, _BIG])
    pi_ = pj_ = np.empty(0, dtype=int)
    ref = None
    t, steps, completed = 0.0, 0, True
    t_end, window = math.inf, None
    frames, next_frame = [], 0.0
    ramp = 1.0e-3                                                  # s, the blade reaches full speed over this time
    ez = np.array([0.0, 0.0, 1.0])
    fi = np.arange(n_free)

    kt = 2.0 / 7.0 * k                                             # tangential spring stiffness
    xi_pair = np.empty((0, 3))                                     # tangential spring of each listed pair
    xi_plate, xi_blade = np.zeros((n_free, 3)), np.zeros((n_free, 3))
    keys = np.empty(0, dtype=np.int64)

    def friction(xi, vt, n, fn, gamma):
        """Advance tangential springs ``xi`` and return (force, springs), limited by Coulomb friction."""
        xi = xi + vt * dt
        xi -= np.einsum("ij,ij->i", xi, n)[:, None] * n
        ft = -kt * xi - 0.5 * gamma[:, None] * vt
        mag = np.linalg.norm(ft, axis=1)
        scale = np.minimum(1.0, mu * fn / np.maximum(mag, 1e-30))
        ft *= scale[:, None]
        sliding = scale < 1.0
        xi[sliding] = -ft[sliding] / kt
        return ft, xi

    def wall_contact(idx, n, delta, v_wall, xi_wall, force, torque):
        """Contact of particles ``idx`` with a wall; ``n`` points from the wall into the particle."""
        ri = r[idx]
        vrel = vel[idx] - v_wall + np.cross(n, omega[idx]) * ri[:, None]     # -(r w) x n = r (n x w)
        vn = np.einsum("ij,ij->i", vrel, n)
        fn = np.maximum(k * delta - gamma_wall[idx] * vn, 0.0)
        ft, xi = friction(xi_wall[idx], vrel - vn[:, None] * n, n, fn, gamma_wall[idx])
        keep = np.zeros_like(xi_wall)
        keep[idx] = xi
        xi_wall[:] = keep
        w_mag = np.linalg.norm(omega[idx], axis=1)
        roll = -omega[idx] * (mu_r * ri * fn * np.minimum(1.0, w_mag * ri / v_ref) / np.maximum(w_mag, 1e-30))[:, None]
        force[idx] += (fn - bond * weight[idx])[:, None] * n + ft
        torque[idx] += -ri[:, None] * np.cross(n, ft) + roll

    while True:
        moving = t >= settle
        speed = recoater.speed * min(1.0, (t - settle) / ramp) if moving else 0.0
        v_blade = np.array([speed, 0.0, 0.0])
        if ref is None or np.abs(pos[:n_free] - ref).max() > 0.5 * skin:
            wrapped = pos + shift
            wrapped[:, 1] %= width
            pairs = cKDTree(wrapped, boxsize=box).query_pairs(cut, output_type="ndarray")
            a, b = pairs[:, 0], pairs[:, 1]
            keep = free[a] | free[b]
            a, b = a[keep], b[keep]
            d = pos[a] - pos[b]
            d[:, 1] -= width * np.rint(d[:, 1] / width)
            keep = np.linalg.norm(d, axis=1) < r[a] + r[b] + skin
            a, b = a[keep], b[keep]
            new_keys = a.astype(np.int64) * n_all + b
            xi_new = np.zeros((len(a), 3))
            if keys.size:                                          # carry springs of pairs that stay listed
                order = np.argsort(keys)
                at = np.minimum(np.searchsorted(keys[order], new_keys), keys.size - 1)
                same = keys[order][at] == new_keys
                xi_new[same] = xi_pair[order][at[same]]
            pi_, pj_, keys, xi_pair = a, b, new_keys, xi_new
            m_eff = m_dyn[pi_] * m_dyn[pj_] / (m_dyn[pi_] + m_dyn[pj_])
            gamma_p = 2.0 * zeta * np.sqrt(k * m_eff)
            r_sum = r[pi_] + r[pj_]
            r_eff = r[pi_] * r[pj_] / r_sum
            pull = bond * np.minimum(np.where(free[pi_], weight[pi_], np.inf), np.where(free[pj_], weight[pj_], np.inf))
            ref = pos[:n_free].copy()
        force = np.zeros((n_all, 3))
        torque = np.zeros((n_all, 3))
        force[:n_free, 2] = -weight[:n_free] * (settle_gravity if t < settle - 1.0e-3 else 1.0)
        # particle-particle
        d = pos[pi_] - pos[pj_]
        d[:, 1] -= width * np.rint(d[:, 1] / width)
        dist = np.linalg.norm(d, axis=1)
        c = np.nonzero(dist < r_sum)[0]
        xi_next = np.zeros_like(xi_pair)
        if c.size:
            i, j = pi_[c], pj_[c]
            n = d[c] / dist[c][:, None]
            delta = r_sum[c] - dist[c]
            vrel = vel[i] - vel[j] + np.cross(n, r[i][:, None] * omega[i] + r[j][:, None] * omega[j])
            vn = np.einsum("ij,ij->i", vrel, n)
            fn = np.maximum(k * delta - gamma_p[c] * vn, 0.0)
            ft, xi_next[c] = friction(xi_pair[c], vrel - vn[:, None] * n, n, fn, gamma_p[c])
            f = (fn - pull[c])[:, None] * n + ft
            spin = -np.cross(n, ft)
            w_rel = omega[i] - omega[j]
            w_mag = np.linalg.norm(w_rel, axis=1)
            roll = -w_rel * (mu_r * r_eff[c] * fn * np.minimum(1.0, w_mag * r_eff[c] / v_ref)
                             / np.maximum(w_mag, 1e-30))[:, None]
            force += _accumulate(n_all, i, f) - _accumulate(n_all, j, f)
            torque += (_accumulate(n_all, i, r[i][:, None] * spin + roll)
                       + _accumulate(n_all, j, r[j][:, None] * spin - roll))
        xi_pair = xi_next
        # plate
        delta = r[:n_free] - pos[:n_free, 2]
        idx = fi[delta > 0.0]
        wall_contact(idx, np.broadcast_to(ez, (idx.size, 3)), delta[idx], 0.0, xi_plate, force, torque)
        # blade: the box x in [blade_x - blade_t, blade_x], z >= gap (it reaches the plate until it starts to move)
        p = pos[:n_free]
        cx = np.clip(p[:, 0], blade_x - blade_t, blade_x)
        cz = np.maximum(p[:, 2], gap if moving else 0.0)
        dx, dz = p[:, 0] - cx, p[:, 2] - cz
        dist = np.hypot(dx, dz)
        idx = fi[dist < r[:n_free]]
        dd = dist[idx]
        inside = dd < 1e-12
        n = np.stack([np.where(inside, 1.0, dx[idx] / np.maximum(dd, 1e-12)), np.zeros(idx.size),
                      np.where(inside, 0.0, dz[idx] / np.maximum(dd, 1e-12))], axis=1)
        wall_contact(idx, n, r[idx] - dd, v_blade, xi_blade, force, torque)
        vel[:n_free] += force[:n_free] / m[:n_free, None] * dt
        omega[:n_free] += torque[:n_free] / inertia[:n_free, None] * dt
        pos[:n_free] += vel[:n_free] * dt
        if moving:
            if window is None:
                front = float(np.quantile(pos[:n_free, 0], 0.98))
                window = (front + margin, front + margin + length)
                t_end = t + 0.5 * ramp + (window[1] + blade_t + margin - blade_x) / recoater.speed
            blade_x += speed * dt
        t += dt
        steps += 1
        if frame_interval is not None and t >= next_frame:
            frames.append((t, blade_x, pos[:n_free].copy()))
            next_frame += frame_interval
        if t >= t_end:
            break
        if steps >= max_steps:
            completed = False
            break
    if window is None:
        window = (0.0, length)
    pos_free = pos[:n_free].copy()
    pos_free[:, 1] %= width
    stats = _layer_statistics(pos_free, r[:n_free], gap, width, window, blade_x - blade_t,
                              cell or max(2.0 * powder.d90, width / max(int(width / (2.0 * powder.d90)), 1)),
                              powder.d50 / 4.0)
    return SpreadResult3D(pos_free, r[:n_free].copy(), gap, width, steps=steps, completed=completed,
                          stiffness=stiffness, frames=frames, floor_xy=bumps[:, :2].copy(),
                          floor_radius=floor_roughness, n_total=n_free, **stats)


def _layer_statistics(pos, r, gap, width, window, behind, cell, pixel):
    x0, x1 = window
    x1 = min(x1, behind) if behind > x0 else x1                   # only what the blade has passed
    inside = (pos[:, 0] >= x0) & (pos[:, 0] < x1) & (pos[:, 2] < gap + r)
    p, rr = pos[inside], r[inside]
    volume = 4.0 / 3.0 * math.pi * rr ** 3
    area = max(x1 - x0, 1e-12) * width
    ncx = max(int(round((x1 - x0) / cell)), 1)
    ncy = max(int(round(width / cell)), 1)
    ix = np.minimum(((p[:, 0] - x0) / (x1 - x0) * ncx).astype(int), ncx - 1)
    iy = np.minimum((p[:, 1] / width * ncy).astype(int), ncy - 1)
    packing_map = np.bincount(ix * ncy + iy, weights=volume, minlength=ncx * ncy).reshape(ncx, ncy)
    packing_map /= (x1 - x0) / ncx * width / ncy * gap
    npx, npy = max(int((x1 - x0) / pixel), 1), max(int(width / pixel), 1)
    px = x0 + (np.arange(npx) + 0.5) * (x1 - x0) / npx
    py = (np.arange(npy) + 0.5) * width / npy
    height = np.zeros((npx, npy))
    for (cx, cy, cz), ri in zip(p, rr):
        ia, ib = np.searchsorted(px, [cx - ri, cx + ri])
        if ia == ib:
            continue
        dy = py - cy
        dy -= width * np.rint(dy / width)
        js = np.nonzero(np.abs(dy) < ri)[0]
        h2 = ri ** 2 - (px[ia:ib, None] - cx) ** 2 - dy[None, js] ** 2
        top = np.where(h2 > 0.0, cz + np.sqrt(np.maximum(h2, 0.0)), 0.0)
        sub = height[ia:ib][:, js]
        height[np.ix_(np.arange(ia, ib), js)] = np.maximum(sub, top)
    covered = height > 0.0
    return dict(packing_fraction=float(volume.sum() / (area * gap)), solid_height=float(volume.sum() / area),
                coverage=float(covered.mean()), mean_height=float(height[covered].mean()) if covered.any() else 0.0,
                roughness=float(height[covered].std()) if covered.any() else 0.0, packing_map=packing_map,
                height_map=height, cell=float((x1 - x0) / ncx), pixel=float((x1 - x0) / npx),
                n_deposited=int(inside.sum()), window=(x0, x1))


@dataclass(frozen=True)
class PowderBedMap:
    """Fast tier: packing fraction of one spread layer over the build plate, on square cells."""
    packing: np.ndarray            # (nx, ny)
    cell: float                    # m
    gap: float                     # m, blade gap the patch was spread at
    source: str
    tier: str = "fast/statistical-layer"

    @property
    def mean(self) -> float:
        return float(self.packing.mean())

    @property
    def std(self) -> float:
        return float(self.packing.std())

    @property
    def solid_height(self) -> np.ndarray:
        """Solid-equivalent height of powder per cell, m."""
        return self.packing * self.gap

    def sparse_fraction(self, threshold: float) -> float:
        """Fraction of cells whose packing is below ``threshold``."""
        return float((self.packing < threshold).mean())


def sample_layer(patch: SpreadResult3D, extent: tuple[float, float], seed: int = 0) -> PowderBedMap:
    """Tile a plate of size ``extent`` (x along the recoating direction, y across) with copies of a patch.

    Each tile is the patch's packing map, randomly rolled across the blade
    (the patch is periodic there), flipped across the blade, and started at a
    random offset along the blade's travel. The map keeps the patch's mean,
    spread and short-range structure; it has no plate-scale trends (short
    feed, blade wear, part edges).
    """
    _positive(extent_x=extent[0], extent_y=extent[1])
    if not patch.completed:
        raise ValueError("the patch simulation did not finish; its statistics are not usable")
    rng = np.random.default_rng(seed)
    tile = patch.packing_map
    tx, ty = tile.shape
    nx, ny = max(int(round(extent[0] / patch.cell)), 1), max(int(round(extent[1] / patch.cell)), 1)
    out = np.empty((nx, ny))
    for j0 in range(0, ny, ty):
        column = []
        have = 0
        while have < nx:
            piece = np.roll(tile, rng.integers(ty), axis=1)
            if rng.random() < 0.5:
                piece = piece[:, ::-1]
            piece = np.roll(piece, rng.integers(tx), axis=0) if have == 0 else piece
            column.append(piece)
            have += tx
        out[:, j0:j0 + ty] = np.vstack(column)[:nx, :min(ty, ny - j0)]
    return PowderBedMap(out, patch.cell, patch.gap,
                        f"tiled from a {patch.tier} patch, gap {patch.gap * 1e6:.0f} um, "
                        f"{patch.n_deposited} particles in the window")

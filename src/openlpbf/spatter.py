"""Spatter, fast tier: empirical ejection, flight through the gas flow, landing map, and what lands on the next layer.

Ejection is sampled from distributions whose default parameters are assumed
orders of magnitude, not fitted to data (see ``SpatterModel.source``). Two
published observations shape them: droplet spatter leaves at up to about 10 m/s
(a maximum of 12.8 m/s is reported at a gas speed of 2.5 m/s, Materials & Design
2023), and conduction-mode melting throws spatter backward while a keyhole
throws it nearly vertically (Int. J. Extrem. Manuf. 6, 2024).

Flight is a point particle with gravity and sphere drag (Schiller-Naumann) in
the gas velocity field. Not modelled: entrainment of cold powder by the vapour
jet, the plume, particle cooling, collisions, bouncing, and denudation.
"""
from __future__ import annotations
from dataclasses import dataclass
import math
import numpy as np

from .chamber import Gas, GasProfile
from .powder import G

TIER = "fast/empirical-ejection+ballistic"


@dataclass(frozen=True)
class SpatterModel:
    rate_conduction: float = 500.0      # particles per metre of track below the keyhole onset
    rate_keyhole: float = 4000.0        # particles per metre at and above the unstable-keyhole number
    ke_onset: float = 1.4
    ke_unstable: float = 6.0
    diameter_median: float = 60e-6      # m, log-normal
    diameter_sigma: float = 0.5
    diameter_range: tuple[float, float] = (10e-6, 300e-6)
    speed_median: float = 3.0           # m/s, log-normal
    speed_sigma: float = 0.6
    speed_max: float = 20.0
    elevation_conduction_deg: float = 45.0   # from the plate; backward from the scan direction
    elevation_keyhole_deg: float = 75.0
    elevation_std_deg: float = 15.0
    azimuth_std_deg: float = 30.0       # spread about the backward direction
    source: str = "assumed orders of magnitude; not calibrated to imaging data"

    def rate(self, keyhole_number: float) -> float:
        """Ejection rate per metre of track, rising linearly between the two keyhole numbers."""
        w = min(max((keyhole_number - self.ke_onset) / (self.ke_unstable - self.ke_onset), 0.0), 1.0)
        return self.rate_conduction + w * (self.rate_keyhole - self.rate_conduction)

    def elevation(self, keyhole_number: float) -> float:
        w = min(max((keyhole_number - self.ke_onset) / (self.ke_unstable - self.ke_onset), 0.0), 1.0)
        return self.elevation_conduction_deg + w * (self.elevation_keyhole_deg - self.elevation_conduction_deg)


@dataclass
class Ejecta:
    position: np.ndarray     # (n, 3) launch points, m
    velocity: np.ndarray     # (n, 3) m/s
    diameter: np.ndarray     # (n,) m

    def __len__(self):
        return len(self.diameter)


def eject(model: SpatterModel, starts, ends, keyhole_number: float, rng: np.random.Generator) -> Ejecta:
    """Sample spatter launched along scan vectors given as (n, 2) start and end points."""
    starts, ends = np.atleast_2d(np.asarray(starts, float)), np.atleast_2d(np.asarray(ends, float))
    seg = ends - starts
    length = np.linalg.norm(seg, axis=1)
    counts = rng.poisson(model.rate(keyhole_number) * length)
    which = np.repeat(np.arange(len(length)), counts)
    n = which.size
    along = rng.random(n)
    xy = starts[which] + along[:, None] * seg[which]
    heading = np.arctan2(seg[which, 1], seg[which, 0])
    azimuth = heading + math.pi + np.radians(rng.normal(0.0, model.azimuth_std_deg, n))
    elevation = np.radians(np.clip(rng.normal(model.elevation(keyhole_number), model.elevation_std_deg, n), 5.0, 90.0))
    speed = np.minimum(model.speed_median * np.exp(model.speed_sigma * rng.standard_normal(n)), model.speed_max)
    d = np.clip(model.diameter_median * np.exp(model.diameter_sigma * rng.standard_normal(n)), *model.diameter_range)
    vel = np.column_stack([speed * np.cos(elevation) * np.cos(azimuth), speed * np.cos(elevation) * np.sin(azimuth),
                           speed * np.sin(elevation)])
    return Ejecta(np.column_stack([xy, np.zeros(n)]), vel, d)


def drag_coefficient(reynolds: np.ndarray) -> np.ndarray:
    """Sphere drag: Schiller-Naumann up to Re = 1000, then 0.44."""
    re = np.maximum(reynolds, 1e-9)
    return np.where(re < 1000.0, 24.0 / re * (1.0 + 0.15 * re ** 0.687), 0.44)


@dataclass
class Landing:
    position: np.ndarray     # (n, 2) where each particle met the plate plane, m (nan if still airborne)
    diameter: np.ndarray
    flight_time: np.ndarray  # s
    landed: np.ndarray       # bool: reached z = 0 within the time limit
    on_plate: np.ndarray     # bool: landed inside the plate bounds
    max_height: np.ndarray   # m
    tier: str = TIER

    def map(self, bounds, cell: float = 1e-3, weight: str = "count") -> np.ndarray:
        """Histogram of landings over ``bounds`` = (xmin, xmax, ymin, ymax); weight 'count' or 'volume' (m^3)."""
        x0, x1, y0, y1 = bounds
        ok = self.landed
        w = None if weight == "count" else math.pi / 6.0 * self.diameter[ok] ** 3
        h, _, _ = np.histogram2d(self.position[ok, 0], self.position[ok, 1],
                                 bins=[max(int(round((x1 - x0) / cell)), 1), max(int(round((y1 - y0) / cell)), 1)],
                                 range=[[x0, x1], [y0, y1]], weights=w)
        return h


def transport(ejecta: Ejecta, flow, particle_density: float, gas: Gas | None = None, plate_bounds=None,
              dt: float = 1e-4, t_max: float = 3.0, record: list | None = None, record_every: int = 10) -> Landing:
    """Fly particles until they meet the plate plane.

    ``flow`` is anything with ``velocity(points) -> (n, 3)`` (a ``GasProfile``
    or a solved flow field). Each step holds the drag relaxation time fixed
    and integrates the velocity exactly, so small particles stay stable.
    Pass a list as ``record`` to collect (time, positions, airborne) snapshots.
    """
    gas = gas or getattr(flow, "gas", None)
    if gas is None:
        raise ValueError("gas properties are needed: pass gas=... or a flow that carries them")
    n = len(ejecta)
    pos, vel, d = ejecta.position.copy(), ejecta.velocity.copy(), ejecta.diameter
    pos[:, 2] = np.maximum(pos[:, 2], 0.0)
    land = np.full((n, 2), np.nan)
    t_land = np.full(n, np.nan)
    z_max = pos[:, 2].copy()
    alive = np.ones(n, bool)
    g = np.array([0.0, 0.0, -G])
    t, step = 0.0, 0
    while alive.any() and t < t_max:
        if record is not None and step % record_every == 0:
            record.append((t, pos.copy(), alive.copy()))
        step += 1
        i = np.nonzero(alive)[0]
        rel = flow.velocity(pos[i]) - vel[i]
        rel_speed = np.linalg.norm(rel, axis=1)
        re = gas.density * rel_speed * d[i] / gas.viscosity
        tau = 4.0 * particle_density * d[i] / (3.0 * gas.density * drag_coefficient(re) * np.maximum(rel_speed, 1e-12))
        x = dt / tau
        a = -np.expm1(-x)                                             # 1 - exp(-dt/tau), accurate for large tau
        b = np.where(x < 1e-4, 0.5 * x * x * (1.0 - x / 3.0), x - a) * tau   # dt - tau * a
        drift = rel + g * tau[:, None]                                # v_inf - v
        new_vel = vel[i] + drift * a[:, None]
        new_pos = pos[i] + vel[i] * dt + drift * b[:, None]
        hit = new_pos[:, 2] <= 0.0
        if hit.any():
            f = pos[i[hit], 2] / np.maximum(pos[i[hit], 2] - new_pos[hit, 2], 1e-30)
            land[i[hit]] = pos[i[hit], :2] + f[:, None] * (new_pos[hit, :2] - pos[i[hit], :2])
            t_land[i[hit]] = t + f * dt
            alive[i[hit]] = False
        pos[i], vel[i] = new_pos, new_vel
        z_max[i] = np.maximum(z_max[i], new_pos[:, 2])
        t += dt
    landed = ~alive
    if plate_bounds is None:
        on_plate = landed.copy()
    else:
        x0, x1, y0, y1 = plate_bounds
        on_plate = landed & (land[:, 0] >= x0) & (land[:, 0] <= x1) & (land[:, 1] >= y0) & (land[:, 1] <= y1)
    return Landing(land, d.copy(), t_land, landed, on_plate, z_max)


@dataclass
class SpatterBuildResult:
    """Spatter over the layers of a build (fast tier)."""
    per_layer: list                # dicts: layer, ejected, on_plate, on_next_layer, oversize_on_next_layer
    sites: np.ndarray              # (m, 4): x, y, diameter, layer index of oversize particles lying on the next layer
    landing_count: np.ndarray      # map over the plate, summed over the simulated layers
    bounds: tuple
    cell: float
    oversize_diameter: float       # m, threshold used for a flaw site
    model_source: str
    flow_tier: str
    tier: str = TIER

    @property
    def ejected(self) -> int:
        return sum(r["ejected"] for r in self.per_layer)

    @property
    def fraction_on_plate(self) -> float:
        return sum(r["on_plate"] for r in self.per_layer) / max(self.ejected, 1)

    @property
    def fraction_on_part(self) -> float:
        return sum(r["on_next_layer"] for r in self.per_layer) / max(self.ejected, 1)

    def sites_per_cm2(self, part_area: float) -> float:
        """Oversize particles on the following layer per cm^2 of part area per layer."""
        return len(self.sites) / max(len(self.per_layer), 1) / (part_area * 1e4)


def _coverage(vectors, bounds, cell):
    """Boolean map of the cells a layer's scan vectors pass through."""
    x0, x1, y0, y1 = bounds
    nx, ny = max(int(round((x1 - x0) / cell)), 1), max(int(round((y1 - y0) / cell)), 1)
    mask = np.zeros((nx, ny), bool)
    for v in vectors:
        k = max(int(v.length / (0.5 * cell)), 1) + 1
        xs, ys = np.linspace(v.start[0], v.end[0], k), np.linspace(v.start[1], v.end[1], k)
        ix, iy = ((xs - x0) / cell).astype(int), ((ys - y0) / cell).astype(int)
        ok = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
        mask[ix[ok], iy[ok]] = True
    return mask


def simulate_build_spatter(layers, flow, particle_density: float, keyhole_number: float, oversize_diameter: float,
                           plate_bounds, model: SpatterModel = SpatterModel(), cell: float = 0.5e-3,
                           seed: int = 0, max_layers: int | None = None) -> SpatterBuildResult:
    """Eject and fly spatter for each layer and record what lands where the next layer will be scanned.

    A particle larger than ``oversize_diameter`` that lies on the area of the
    following layer is recorded as a flaw site: it may not be fully remelted.
    Layers are simulated independently; spatter that lands is not carried
    into later layers' powder or scans.
    """
    rng = np.random.default_rng(seed)
    use = list(layers)[:max_layers] if max_layers else list(layers)
    x0, x1, y0, y1 = plate_bounds
    total = np.zeros((max(int(round((x1 - x0) / cell)), 1), max(int(round((y1 - y0) / cell)), 1)))
    rows, sites = [], []
    for k, layer in enumerate(use):
        if not layer.vectors:
            continue
        starts = np.array([v.start for v in layer.vectors])
        ends = np.array([v.end for v in layer.vectors])
        landing = transport(eject(model, starts, ends, keyhole_number, rng), flow, particle_density,
                            plate_bounds=plate_bounds)
        total += landing.map(plate_bounds, cell)
        nxt = layers[layers.index(layer) + 1] if layers.index(layer) + 1 < len(layers) else None
        on_next = np.zeros(len(landing.diameter), bool)
        if nxt is not None and nxt.vectors:
            mask = _coverage(nxt.vectors, plate_bounds, cell)
            p = landing.position[landing.on_plate]
            ix = np.minimum(((p[:, 0] - x0) / cell).astype(int), mask.shape[0] - 1)
            iy = np.minimum(((p[:, 1] - y0) / cell).astype(int), mask.shape[1] - 1)
            on_next[np.nonzero(landing.on_plate)[0]] = mask[ix, iy]
        big = on_next & (landing.diameter > oversize_diameter)
        sites.append(np.column_stack([landing.position[big], landing.diameter[big], np.full(big.sum(), layer.index)]))
        rows.append(dict(layer=layer.index, ejected=len(landing.diameter), on_plate=int(landing.on_plate.sum()),
                         on_next_layer=int(on_next.sum()), oversize_on_next_layer=int(big.sum())))
    return SpatterBuildResult(rows, np.vstack(sites) if sites else np.empty((0, 4)), total, tuple(plate_bounds), cell,
                              oversize_diameter, model.source, getattr(flow, "tier", "unknown"))

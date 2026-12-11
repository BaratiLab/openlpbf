"""Spatter, fast tier: empirical ejection, flight through the gas flow, landing map, and what lands on the next layer.

Ejection is sampled from distributions whose default parameters are assumed
orders of magnitude, not fitted to data (see ``SpatterModel.source``). Two
published observations shape them: droplet spatter leaves at up to about 10 m/s
(a maximum of 12.8 m/s is reported at a gas speed of 2.5 m/s, Materials & Design
2023), and conduction-mode melting throws spatter backward while a keyhole
throws it nearly vertically (Int. J. Extrem. Manuf. 6, 2024).

Flight is a point particle with gravity and sphere drag (Schiller-Naumann) in
the gas velocity field. Not modelled: entrainment of cold powder by the vapour
jet, the plume, collisions, bouncing, and denudation.

Two optional refinements:

* the amount of spatter can come from the symbolic-regression equation of
  Ajenifujah and Barati Farimani (arXiv:2501.08922, Table 5) instead of the
  assumed rates: ``spatter_volume_sr`` and ``SpatterModel.from_symbolic_regression``;
* each particle can carry a temperature that falls in flight by convection to
  the gas and radiation, as a lumped capacitance (``transport(..., material=...)``).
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
    temperature_mean: float | None = None    # K at ejection; None leaves particles without a temperature
    temperature_std: float = 150.0
    speed_bounds: tuple | None = None        # rows of (diameter m, min m/s, max m/s): speed uniform between bounds interpolated in diameter
    isotropic: bool = False                  # azimuth uniform over 360 degrees and elevation uniform over 0 to 90 degrees
    agglomerate_diameter: float = 100e-6     # m: particles above this size get ``agglomerate_drag`` times the sphere drag
    agglomerate_drag: float = 1.0            # 1 leaves every particle a sphere

    @classmethod
    def measured_m290(cls, pool, efficiency: float = 0.2, **changes) -> "SpatterModel":
        """Distributions taken from two EOS M290 studies instead of this package's assumed ones.

        Sizes: log-normal by number with median 21.7 um and log-standard deviation 0.604, which reproduces five numbers
        reported for 292,167 captured nickel-alloy particles (O'Brien, Weaver, Singh and Beuth, Additive Manufacturing 127,
        2026, 105303): area-weighted D10, D50 and D90 of 22.3, 45.0 and 103 um, 3.9 % of particles above 63 um and 35
        particles above 200 um. Speed and direction: the joint diameter-speed bounds and the uniform angles used for the
        CFD-DPM data of O'Brien, Singh and Beuth (Additive Manufacturing 113, 2025, 105013, Fig. 3 and Table 1), which rest
        on X-ray imaging by Young et al. The amount still comes from the symbolic-regression volume times ``efficiency``.
        """
        changes = dict(dict(diameter_median=21.7e-6, diameter_sigma=0.604, diameter_range=(3e-6, 330e-6), isotropic=True,
                            speed_bounds=OBRIEN_2025_SPEED_BOUNDS), **changes)
        model = cls.from_symbolic_regression(pool, efficiency, **changes)
        return cls(**{**model.__dict__, "source": model.source.replace(
            "size, speed and angle distributions assumed",
            "sizes fitted to O'Brien et al. 2026 (captured particles), speeds and angles from O'Brien et al. 2025")})

    @classmethod
    def from_symbolic_regression(cls, pool, efficiency: float = 0.2, **changes) -> "SpatterModel":
        """Ejection rate from the symbolic-regression spatter volume of a melt pool (anything with length, width, depth).

        The equation gives the volume of melt flagged as spatter at any instant. Here it is taken to be renewed once per
        pool length of travel, and ``efficiency`` is the fraction of it that actually leaves as particles. Both are
        assumptions of this package, not results of the paper; the rate is proportional to ``efficiency``.
        """
        if not 0.0 < efficiency <= 1.0:
            raise ValueError(f"efficiency must be in (0, 1], got {efficiency!r}")
        base = cls(**changes)
        mean_volume = math.pi / 6.0 * base.diameter_median ** 3 * math.exp(4.5 * base.diameter_sigma ** 2)
        rate = efficiency * spatter_volume_sr(pool.length, pool.width, pool.depth) / (pool.length * mean_volume)
        changes.update(rate_conduction=rate, rate_keyhole=rate,
                       source=f"rate from symbolic regression (arXiv:2501.08922, Table 5) with assumed efficiency {efficiency:g}; "
                              "size, speed and angle distributions assumed")
        return cls(**changes)

    def rate(self, keyhole_number: float) -> float:
        """Ejection rate per metre of track, rising linearly between the two keyhole numbers."""
        w = min(max((keyhole_number - self.ke_onset) / (self.ke_unstable - self.ke_onset), 0.0), 1.0)
        return self.rate_conduction + w * (self.rate_keyhole - self.rate_conduction)

    def elevation(self, keyhole_number: float) -> float:
        w = min(max((keyhole_number - self.ke_onset) / (self.ke_unstable - self.ke_onset), 0.0), 1.0)
        return self.elevation_conduction_deg + w * (self.elevation_keyhole_deg - self.elevation_conduction_deg)


# (diameter m, lowest speed, highest speed) read from Fig. 3 of O'Brien, Singh and Beuth (2025); below 63 um the upper bound is
# held at its 63 um value, above 114 um both bounds are flat as in the paper
OBRIEN_2025_SPEED_BOUNDS = ((0.0, 0.36, 2.21), (63e-6, 0.32, 2.21), (114e-6, 0.32, 1.26), (1.0, 0.32, 1.26))


def spatter_volume_sr(length: float, width: float, depth: float) -> float:
    """Volume of melt flagged as spatter (m^3) from melt-pool length, width and depth (m).

    Degree-3 polynomial of Ajenifujah and Barati Farimani, arXiv:2501.08922, Table 5 (R^2 0.80 on its training set, 0.71
    on its test set), fitted to 281 simulated 316L bare-plate tracks. The paper does not print units: micrometres and
    cubic micrometres are inferred here from its depth, area and volume equations, which give sensible values in those
    units. The fitted range of the inputs is not stated either, so nothing warns when a pool lies outside it. Negative
    values are returned as zero.
    """
    L, W, D = length * 1e6, width * 1e6, depth * 1e6
    v = (-73673.5843 + 60.4532 * L + 1719.4559 * W + 424.9562 * D + 1.6502 * L * L - 23.3099 * L * W + 14.7747 * L * D
         + 48.4069 * W * W - 77.2674 * W * D + 24.4086 * D * D - 0.0070 * L ** 3 + 0.0752 * L * L * W - 0.0317 * L * L * D
         - 0.1816 * L * W * W + 0.1530 * L * W * D + 0.0400 * L * D * D + 0.0515 * W ** 3 + 0.0234 * W * W * D
         - 0.0140 * W * D * D - 0.0023 * D ** 3)
    return max(v, 0.0) * 1e-18


@dataclass
class Ejecta:
    position: np.ndarray     # (n, 3) launch points, m
    velocity: np.ndarray     # (n, 3) m/s
    diameter: np.ndarray     # (n,) m
    temperature: np.ndarray | None = None    # (n,) K at ejection
    drag_factor: np.ndarray | None = None    # (n,) multiplier on the sphere drag (non-spherical agglomerates), default 1
    vector_index: np.ndarray | None = None   # (n,) index of the scan vector each particle left from
    along: np.ndarray | None = None          # (n,) fraction of that vector already scanned at ejection

    def __len__(self):
        return len(self.diameter)


def eject(model: SpatterModel, starts, ends, keyhole_number: float, rng: np.random.Generator,
          min_diameter: float | None = None) -> Ejecta:
    """Sample spatter launched along scan vectors given as (n, 2) start and end points.

    With ``min_diameter`` only the particles larger than that are sampled: their number is reduced to the share the size
    distribution puts above it, and their sizes follow the distribution's upper tail. Use it to follow the rare large
    particles of a whole build without simulating the many small ones. ``vector_index`` and ``along`` of the result say
    where on which vector each particle started.
    """
    from scipy.special import ndtr, ndtri
    tail = 1.0 if min_diameter is None else float(1.0 - ndtr(math.log(min_diameter / model.diameter_median) / model.diameter_sigma))
    starts, ends = np.atleast_2d(np.asarray(starts, float)), np.atleast_2d(np.asarray(ends, float))
    seg = ends - starts
    length = np.linalg.norm(seg, axis=1)
    counts = rng.poisson(model.rate(keyhole_number) * length * tail)
    which = np.repeat(np.arange(len(length)), counts)
    n = which.size
    along = rng.random(n)
    xy = starts[which] + along[:, None] * seg[which]
    normal = rng.standard_normal(n) if min_diameter is None else ndtri(1.0 - tail * rng.random(n))
    d = np.clip(model.diameter_median * np.exp(model.diameter_sigma * normal), *model.diameter_range)
    heading = np.arctan2(seg[which, 1], seg[which, 0])
    if model.isotropic:
        azimuth, elevation = rng.uniform(0.0, 2.0 * math.pi, n), np.radians(rng.uniform(0.0, 90.0, n))
    else:
        azimuth = heading + math.pi + np.radians(rng.normal(0.0, model.azimuth_std_deg, n))
        elevation = np.radians(np.clip(rng.normal(model.elevation(keyhole_number), model.elevation_std_deg, n), 5.0, 90.0))
    if model.speed_bounds is not None:
        b = np.asarray(model.speed_bounds, float)
        lo, hi = np.interp(d, b[:, 0], b[:, 1]), np.interp(d, b[:, 0], b[:, 2])
        speed = lo + (hi - lo) * rng.random(n)
    else:
        speed = np.minimum(model.speed_median * np.exp(model.speed_sigma * rng.standard_normal(n)), model.speed_max)
    vel = np.column_stack([speed * np.cos(elevation) * np.cos(azimuth), speed * np.cos(elevation) * np.sin(azimuth),
                           speed * np.sin(elevation)])
    temp = None if model.temperature_mean is None else np.maximum(rng.normal(model.temperature_mean, model.temperature_std, n), 400.0)
    drag = None if model.agglomerate_drag == 1.0 else np.where(d > model.agglomerate_diameter, model.agglomerate_drag, 1.0)
    return Ejecta(np.column_stack([xy, np.zeros(n)]), vel, d, temp, drag, which, along)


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
    temperature: np.ndarray | None = None      # K when the particle met the plate plane (last value if still airborne)
    solid_fraction: np.ndarray | None = None   # 0 liquid, 1 fully solid, at that moment
    biot_max: float | None = None              # largest Biot number met; the lumped model needs it well below 0.1

    def map(self, bounds, cell: float = 1e-3, weight: str = "count") -> np.ndarray:
        """Histogram of landings over ``bounds`` = (xmin, xmax, ymin, ymax); weight 'count' or 'volume' (m^3)."""
        x0, x1, y0, y1 = bounds
        ok = self.landed
        w = None if weight == "count" else math.pi / 6.0 * self.diameter[ok] ** 3
        h, _, _ = np.histogram2d(self.position[ok, 0], self.position[ok, 1],
                                 bins=[max(int(round((x1 - x0) / cell)), 1), max(int(round((y1 - y0) / cell)), 1)],
                                 range=[[x0, x1], [y0, y1]], weights=w)
        return h


STEFAN_BOLTZMANN = 5.670374e-8


def transport(ejecta: Ejecta, flow, particle_density: float, gas: Gas | None = None, plate_bounds=None,
              dt: float = 1e-4, t_max: float = 3.0, record: list | None = None, record_every: int = 10,
              material=None, emissivity: float = 0.4, gas_temperature: float = 300.0,
              wall_temperature: float = 300.0) -> Landing:
    """Fly particles until they meet the plate plane.

    ``flow`` is anything with ``velocity(points) -> (n, 3)`` (a ``GasProfile``
    or a solved flow field). Each step holds the drag relaxation time fixed
    and integrates the velocity exactly, so small particles stay stable.
    Pass a list as ``record`` to collect (time, positions, airborne) snapshots.

    With ``material`` and ejecta that carry a temperature, each particle also cools as a lumped capacitance:
    convection with the Ranz-Marshall Nusselt number 2 + 0.6 Re^0.5 Pr^(1/3) at the particle's speed relative to the gas,
    plus grey-body radiation to walls at ``wall_temperature``; the latent heat is released at the melting point. Gas
    properties are held at their room-temperature values, ``emissivity`` is assumed, and the hot plume above the melt
    pool is not modelled, so cooling in the first millimetres is overestimated. Snapshots then carry the temperatures
    as a fourth item.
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
    thermal = material is not None and ejecta.temperature is not None
    if thermal:
        cp, lat, tm, k_metal = material.near_melting().specific_heat, material.latent_heat, material.melting_point, material.near_melting().conductivity
        prandtl = gas.specific_heat * gas.viscosity / gas.conductivity
        T = np.asarray(ejecta.temperature, float).copy()
        h = np.where(T > tm, cp * (T - tm) + lat, cp * (T - tm))      # J/kg: liquid above lat, solid below 0, between at tm
        biot = 0.0
    t, step = 0.0, 0
    while alive.any() and t < t_max:
        if record is not None and step % record_every == 0:
            record.append((t, pos.copy(), alive.copy(), T.copy()) if thermal else (t, pos.copy(), alive.copy()))
        step += 1
        i = np.nonzero(alive)[0]
        rel = flow.velocity(pos[i]) - vel[i]
        rel_speed = np.linalg.norm(rel, axis=1)
        re = gas.density * rel_speed * d[i] / gas.viscosity
        tau = 4.0 * particle_density * d[i] / (3.0 * gas.density * drag_coefficient(re) * np.maximum(rel_speed, 1e-12))
        if ejecta.drag_factor is not None:
            tau = tau / ejecta.drag_factor[i]
        if thermal:
            hc = (2.0 + 0.6 * np.sqrt(re) * prandtl ** (1.0 / 3.0)) * gas.conductivity / d[i]
            Ti = T[i]
            q = hc * (Ti - gas_temperature) + emissivity * STEFAN_BOLTZMANN * (Ti ** 4 - wall_temperature ** 4)     # W/m^2
            slope = hc + 4.0 * emissivity * STEFAN_BOLTZMANN * Ti ** 3
            rate = 6.0 / (particle_density * d[i])                                                               # area / mass
            single = (h[i] >= lat) | (h[i] <= 0.0)
            dh = np.where(single, -rate * q * dt / (1.0 + rate * slope * dt / cp), -rate * q * dt)
            hn = h[i] + dh
            h[i] = hn
            T[i] = np.where(hn >= lat, tm + (hn - lat) / cp, np.where(hn <= 0.0, tm + hn / cp, tm))
            biot = max(biot, float((hc * d[i] / 6.0 / k_metal).max()))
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
    if thermal:
        return Landing(land, d.copy(), t_land, landed, on_plate, z_max, temperature=T,
                       solid_fraction=np.clip(1.0 - h / lat, 0.0, 1.0), biot_max=biot)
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

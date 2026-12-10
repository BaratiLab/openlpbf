"""Ray-traced laser absorption with multiple reflections (detailed tier).

Geometric optics: the beam is a bundle of parallel rays with a Gaussian power
distribution; each ray reflects specularly and deposits a fraction of its
power at every hit. That fraction is either a constant (``absorptivity``) or
the unpolarized Fresnel value for a complex refractive index. Two targets:
a conical vapour cavity in a flat surface, and a bed of spheres on a plate.

Limits: no diffraction (the powder and the beam are tens of wavelengths
across, so this is the usual approximation), no surface roughness or oxide,
fixed geometry (the cavity is a given cone, not a solved keyhole).
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np

TIER = "detailed/ray-tracing"


@dataclass
class AbsorptionResult:
    absorptivity: float            # absorbed power / incident power
    mean_hits: float               # power-weighted mean number of surface hits per ray
    parts: dict                    # share of the incident power absorbed by each part of the target
    n_rays: int
    per_particle: np.ndarray | None = None   # powder bed: share of incident power absorbed by each sphere
    tier: str = TIER


def fresnel_absorptivity(cos_incidence, n: float, k: float):
    """Unpolarized absorptivity of an opaque metal with refractive index n + ik at a given cos(angle of incidence)."""
    c = np.clip(np.asarray(cos_incidence, float), 0.0, 1.0)
    m2 = (n + 1j * k) ** 2
    root = np.sqrt(m2 - (1.0 - c ** 2))
    rs = np.abs((c - root) / (c + root)) ** 2
    rp = np.abs((m2 * c - root) / (m2 * c + root)) ** 2
    return 1.0 - 0.5 * (rs + rp)


def _absorb(cos_i, absorptivity, fresnel):
    return fresnel_absorptivity(cos_i, *fresnel) if fresnel else np.full(cos_i.shape, absorptivity)


def _gaussian_rays(n_rays, beam_diameter, rng):
    """Launch points with density following a Gaussian beam of 1/e^2 diameter ``beam_diameter``; equal power each."""
    return rng.normal(0.0, beam_diameter / 4.0, (n_rays, 2))


def absorb_in_cavity(depth: float, radius: float, beam_diameter: float, absorptivity: float = 0.3,
                     fresnel: tuple[float, float] | None = None, n_rays: int = 20000, max_hits: int = 200,
                     seed: int = 0, paths: list | None = None, n_paths: int = 40) -> AbsorptionResult:
    """Absorption of a vertical Gaussian beam centred on a conical cavity of given depth and mouth radius.

    Pass a list as ``paths`` to receive, for the first ``n_paths`` rays, the points each ray visits
    (start, every hit, and a point along its escape direction) and its remaining power after each hit.
    """
    if depth < 0 or radius <= 0 or beam_diameter <= 0:
        raise ValueError("depth >= 0, radius > 0 and beam_diameter > 0 are required")
    rng = np.random.default_rng(seed)
    xy = _gaussian_rays(n_rays, beam_diameter, rng)
    pos = np.column_stack([xy, np.full(n_rays, 1.0e-3 * max(radius, depth) + 1e-9)])
    direction = np.tile([0.0, 0.0, -1.0], (n_rays, 1))
    power = np.ones(n_rays)
    absorbed_wall, absorbed_flat, hits = np.zeros(n_rays), np.zeros(n_rays), np.zeros(n_rays)
    s = depth / radius                                    # cone: z = -depth + s * r for r <= radius
    alive = np.ones(n_rays, bool)
    track = [[pos[r].copy()] for r in range(min(n_paths, n_rays))] if paths is not None else None
    track_power = [[1.0] for _ in track] if track is not None else None
    for _ in range(max_hits):
        i = np.nonzero(alive)[0]
        if i.size == 0:
            break
        p, d = pos[i], direction[i]
        # flat surface z = 0 outside the mouth
        with np.errstate(divide="ignore", invalid="ignore"):
            t_flat = np.where(d[:, 2] < 0, -p[:, 2] / d[:, 2], np.inf)
        hit_flat = p[:, :2] + np.where(np.isfinite(t_flat), t_flat, 0.0)[:, None] * d[:, :2]
        outside = (np.hypot(hit_flat[:, 0], hit_flat[:, 1]) > radius) | (depth == 0)
        t_flat = np.where(np.isfinite(t_flat) & (t_flat > 1e-12) & outside, t_flat, np.inf)
        # cone (z + depth)^2 = s^2 r^2, upper nappe, -depth <= z <= 0
        t_cone = np.full(i.size, np.inf)
        if depth > 0:
            a = d[:, 2] ** 2 - s * s * (d[:, 0] ** 2 + d[:, 1] ** 2)
            b = 2.0 * ((p[:, 2] + depth) * d[:, 2] - s * s * (p[:, 0] * d[:, 0] + p[:, 1] * d[:, 1]))
            c = (p[:, 2] + depth) ** 2 - s * s * (p[:, 0] ** 2 + p[:, 1] ** 2)
            disc = b * b - 4.0 * a * c
            ok = disc >= 0
            sq = np.sqrt(np.where(ok, disc, 0.0))
            with np.errstate(divide="ignore", invalid="ignore"):
                roots = np.stack([np.where(np.abs(a) > 1e-14, (-b - sq) / (2 * a), -c / b),
                                  np.where(np.abs(a) > 1e-14, (-b + sq) / (2 * a), np.inf)])
            for t in roots:
                z = p[:, 2] + t * d[:, 2]
                good = ok & np.isfinite(t) & (t > 1e-9 * max(radius, depth)) & (z >= -depth - 1e-15) & (z <= 0.0)
                t_cone = np.where(good & (t < t_cone), t, t_cone)
        t = np.minimum(t_flat, t_cone)
        escaped = ~np.isfinite(t)
        if track is not None:
            for r in i[escaped]:
                if r < len(track):
                    track[r].append(pos[r] + direction[r] * 3.0 * max(radius, depth)); track_power[r].append(float(power[r]))
        alive[i[escaped]] = False
        j = ~escaped
        if not j.any():
            continue
        ii, tt = i[j], t[j]
        q = p[j] + tt[:, None] * d[j]
        on_cone = t_cone[j] <= t_flat[j]
        r = np.maximum(np.hypot(q[:, 0], q[:, 1]), 1e-300)
        normal = np.where(on_cone[:, None],
                          np.column_stack([-s * q[:, 0] / r, -s * q[:, 1] / r, np.ones(len(r))]) / np.sqrt(1 + s * s),
                          np.array([0.0, 0.0, 1.0]))
        cos_i = -np.einsum("ij,ij->i", d[j], normal)
        frac = _absorb(np.abs(cos_i), absorptivity, fresnel)
        gain = power[ii] * frac
        absorbed_wall[ii] += np.where(on_cone, gain, 0.0)
        absorbed_flat[ii] += np.where(on_cone, 0.0, gain)
        power[ii] -= gain
        hits[ii] += 1
        direction[ii] = d[j] + 2.0 * cos_i[:, None] * normal
        pos[ii] = q
        if track is not None:
            for r, pt in zip(ii, q):
                if r < len(track):
                    track[r].append(pt.copy()); track_power[r].append(float(power[r]))
        alive[ii[power[ii] < 1e-6]] = False
    if paths is not None:
        paths.extend((np.array(a_), np.array(b_)) for a_, b_ in zip(track, track_power))
    total = absorbed_wall.sum() + absorbed_flat.sum()
    return AbsorptionResult(float(total / n_rays), float(hits.mean()),
                            {"cavity_wall": float(absorbed_wall.sum() / n_rays),
                             "flat_surface": float(absorbed_flat.sum() / n_rays)}, n_rays)


def absorb_in_powder(positions: np.ndarray, radius: np.ndarray, beam_diameter: float, centre=None,
                     absorptivity: float = 0.3, fresnel: tuple[float, float] | None = None, n_rays: int = 20000,
                     max_hits: int = 100, seed: int = 0) -> AbsorptionResult:
    """Absorption of a vertical Gaussian beam by spheres resting on a plate at z = 0.

    ``positions`` (n, 3) and ``radius`` (n,) describe the bed, for example
    ``SpreadResult3D.positions`` and ``.radius``. ``centre`` is the beam axis
    (x, y); it defaults to the centroid of the spheres. The plate absorbs and
    reflects like the spheres.
    """
    positions, radius = np.asarray(positions, float), np.asarray(radius, float)
    rng = np.random.default_rng(seed)
    centre = (positions[:, :2].mean(axis=0) if len(radius) else np.zeros(2)) if centre is None else np.asarray(centre, float)
    top = float((positions[:, 2] + radius).max()) if len(radius) else 0.0
    pos = np.column_stack([centre + _gaussian_rays(n_rays, beam_diameter, rng), np.full(n_rays, top + 1e-6)])
    direction = np.tile([0.0, 0.0, -1.0], (n_rays, 1))
    power = np.ones(n_rays)
    per_particle = np.zeros(len(radius))
    plate, hits = 0.0, np.zeros(n_rays)
    alive = np.ones(n_rays, bool)
    reach = 6.0 * beam_diameter + (radius.max() if len(radius) else 0.0)
    near = np.nonzero(np.hypot(*(positions[:, :2] - centre).T) < reach)[0]
    if near.size == 0:                                      # bare plate: one hit at normal incidence
        a = float(_absorb(np.ones(1), absorptivity, fresnel)[0])
        return AbsorptionResult(a, 1.0, {"powder": 0.0, "plate": a}, n_rays, per_particle)
    c_near, r_near = positions[near], radius[near]
    for _ in range(max_hits):
        i = np.nonzero(alive)[0]
        if i.size == 0:
            break
        p, d = pos[i], direction[i]
        with np.errstate(divide="ignore", invalid="ignore"):
            t_plate = np.where(d[:, 2] < 0, -p[:, 2] / d[:, 2], np.inf)
        t_plate = np.where(t_plate > 1e-12, t_plate, np.inf)
        t_best, who = t_plate.copy(), np.full(i.size, -1)
        for a in range(0, i.size if len(r_near) else 0, 4000):   # ray-sphere intersections in chunks
            sl = slice(a, a + 4000)
            oc = p[sl, None, :] - c_near[None, :, :]
            b = np.einsum("rsk,rk->rs", oc, d[sl])
            disc = b * b - (np.einsum("rsk,rsk->rs", oc, oc) - r_near[None, :] ** 2)
            t = np.where(disc > 0, -b - np.sqrt(np.maximum(disc, 0.0)), np.inf)
            t = np.where(t > 1e-10, t, np.inf)
            k = np.argmin(t, axis=1)
            tk = t[np.arange(t.shape[0]), k]
            better = tk < t_best[sl]
            t_best[sl] = np.where(better, tk, t_best[sl])
            who[sl] = np.where(better, k, who[sl])
        escaped = ~np.isfinite(t_best)
        alive[i[escaped]] = False
        j = ~escaped
        if not j.any():
            continue
        ii = i[j]
        q = p[j] + t_best[j][:, None] * d[j]
        on_sphere = who[j] >= 0
        normal = np.where(on_sphere[:, None], (q - c_near[np.maximum(who[j], 0)]) / r_near[np.maximum(who[j], 0)][:, None],
                          np.array([0.0, 0.0, 1.0]))
        cos_i = -np.einsum("ij,ij->i", d[j], normal)
        gain = power[ii] * _absorb(np.abs(cos_i), absorptivity, fresnel)
        np.add.at(per_particle, near[who[j][on_sphere]], gain[on_sphere])
        plate += float(gain[~on_sphere].sum())
        power[ii] -= gain
        hits[ii] += 1
        direction[ii] = d[j] + 2.0 * cos_i[:, None] * normal
        pos[ii] = q
        alive[ii[power[ii] < 1e-6]] = False
    return AbsorptionResult(float((per_particle.sum() + plate) / n_rays), float(hits.mean()),
                            {"powder": float(per_particle.sum() / n_rays), "plate": plate / n_rays}, n_rays,
                            per_particle / n_rays)

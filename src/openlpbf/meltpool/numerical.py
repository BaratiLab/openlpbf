"""Numerical conduction melt pool with latent heat and temperature-dependent properties (mid tier).

An explicit finite-volume enthalpy method on a window that travels with the
beam. Each time the beam has advanced by one cell the field is shifted by one
cell, so the scheme has no advection term and no numerical diffusion from it.
The window covers half the pool (the track centre is a symmetry plane).

Physics: conduction only, a Gaussian surface heat source (sigma = diameter / 4,
as in the analytical tier), latent heat released over a +/-25 K range around
the melting point, and density, specific heat and conductivity interpolated in
the material's two-point table. No fluid flow, no vapour depression, no
evaporation loss unless ``cap_at_boiling`` is set. Like the analytical tier,
it under-predicts depth in keyhole mode, and its peak temperature is a
conduction-only number that far exceeds the boiling point at high power.
"""
from __future__ import annotations
from dataclasses import replace
import math
import numpy as np

from ..materials import Material
from ..preprocess.scanpath import _positive
from .analytical import MeltPool, eagar_tsai

TIER = "mid/enthalpy-conduction"
MUSHY = 25.0


def _tables(material: Material, latent: bool, variable: bool, liquid_k_factor: float):
    T = np.concatenate([np.arange(200.0, 4000.0, 2.0), np.arange(4000.0, 60001.0, 50.0)])
    if variable and material.table is not None:
        (t0, r0, c0, k0), (t1, r1, c1, k1) = material.table
        w = np.clip((T - t0) / (t1 - t0), 0.0, 1.0)
        C, k = (r0 + w * (r1 - r0)) * (c0 + w * (c1 - c0)), k0 + w * (k1 - k0)
    else:
        C, k = np.full_like(T, material.density * material.specific_heat), np.full_like(T, material.conductivity)
    Tm = material.melting_point
    if latent and material.latent_heat:
        rho_m = material.at(Tm).density if variable else material.density
        C = C + np.where(np.abs(T - Tm) <= MUSHY, rho_m * material.latent_heat / (2.0 * MUSHY), 0.0)
    k = np.where(T > Tm + MUSHY, k * liquid_k_factor, k)
    H = np.concatenate([[0.0], np.cumsum(0.5 * (C[1:] + C[:-1]) * np.diff(T))])
    return T, H, k, C


def conduction_track(material: Material, power: float, speed: float, beam_diameter: float,
                     absorptivity: float | None = None, preheat: float = 293.0, dx: float | None = None,
                     latent_heat: bool = True, variable_properties: bool = True, liquid_k_factor: float = 1.0,
                     cap_at_boiling: bool = False, max_cells: int = 120_000, return_field: bool = False):
    """Quasi-steady single-track melt pool from the enthalpy conduction model.

    Returns a ``MeltPool`` (tier ``mid/enthalpy-conduction``); with
    ``return_field=True`` returns ``(pool, info)`` where ``info`` holds the
    final temperature field and grid.
    """
    _positive(power=power, speed=speed, beam_diameter=beam_diameter)
    if not preheat < material.melting_point:
        raise ValueError(f"preheat must be below the melting point, got {preheat!r}")
    hot = material.near_melting() if variable_properties else material
    a = hot.absorptivity if absorptivity is None else absorptivity
    if not 0.0 < a <= 1.0:
        raise ValueError(f"absorptivity must be in (0, 1], got {a!r}")
    sigma = beam_diameter / 4.0
    est = eagar_tsai(hot, power, speed, beam_diameter, a, preheat)
    depth_e, half_e, len_e = max(est.depth, sigma), max(est.width / 2.0, 1.5 * sigma), max(est.length, 4.0 * sigma)
    ext = (1.6 * len_e + 8.0 * sigma, 2.0 * half_e + 4.0 * sigma, 2.2 * depth_e + 4.0 * sigma)
    if dx is None:
        dx = min(sigma / 2.5, depth_e / 10.0, half_e / 10.0)
        dx = max(dx, (ext[0] * ext[1] * ext[2] / max_cells) ** (1.0 / 3.0))
    nx, ny, nz = (max(int(math.ceil(e / dx)), 8) for e in ext)
    T_tab, H_tab, k_tab, C_tab = _tables(material, latent_heat, variable_properties, liquid_k_factor)
    alpha_max = float((k_tab / np.minimum(C_tab, C_tab[np.abs(T_tab - material.melting_point) > MUSHY].min())).max())
    dt = 0.15 * dx * dx / alpha_max
    H = np.full((nx, ny, nz), float(np.interp(preheat, T_tab, H_tab)))
    H_pre = H[0, 0, 0]
    src_i = nx - int(round((ext[1] + 2.0 * sigma) / dx)) - 1          # beam position: leaves room ahead of it
    src_i = min(max(src_i, nx // 2), nx - 6)
    x = (np.arange(nx) - src_i) * dx
    y = (np.arange(ny) + 0.5) * dx
    r2y = y[None, :] ** 2
    q0 = a * power / (2.0 * math.pi * sigma ** 2)
    H_boil = float(np.interp(material.boiling_point, T_tab, H_tab))
    shift_every = dx / speed
    t, t_shift, frac = 0.0, 0.0, 0.0
    history, steps = [], 0
    travel_needed = 3.0 * len_e + 10.0 * sigma
    check_every = max(int(0.25 * len_e / speed / dt), 20)

    def measure(T):
        Tm = material.melting_point
        def extent(profile_max, coords):
            idx = np.where(profile_max >= Tm)[0]
            if idx.size == 0:
                return 0.0
            i = idx[-1]
            if i == len(coords) - 1:
                return coords[-1]
            return coords[i] + (profile_max[i] - Tm) / (profile_max[i] - profile_max[i + 1]) * (coords[i + 1] - coords[i])
        zc = (np.arange(nz) + 0.5) * dx
        # extrapolate half a cell to the surface / centre plane for the starting value
        half_w = extent(T[:, :, 0].max(axis=0), y)
        depth = extent(T[:, 0, :].max(axis=0), zc)
        line = T[:, 0, 0]; idx = np.where(line >= Tm)[0]
        length = (idx[-1] - idx[0] + 1) * dx if idx.size else 0.0
        return depth, 2.0 * half_w, length

    while True:
        T = np.interp(H, H_tab, T_tab)
        k = np.interp(T, T_tab, k_tab)
        flux = np.zeros_like(H)
        for axis in range(3):
            lo = [slice(None)] * 3; hi = [slice(None)] * 3
            lo[axis], hi[axis] = slice(0, -1), slice(1, None)
            f = 0.5 * (k[tuple(lo)] + k[tuple(hi)]) * (T[tuple(hi)] - T[tuple(lo)]) / dx
            flux[tuple(lo)] += f; flux[tuple(hi)] -= f
        H += dt * flux / dx
        H[:, :, 0] += dt * q0 * np.exp(-((x[:, None] - frac * dx) ** 2 + r2y) / (2.0 * sigma ** 2)) / dx
        if cap_at_boiling:
            np.minimum(H, H_boil, out=H)
        t += dt; t_shift += dt; steps += 1
        frac = t_shift / shift_every
        if t_shift >= shift_every:                      # beam has advanced one cell: shift the window
            H[:-1] = H[1:]; H[-1] = H_pre
            t_shift -= shift_every; frac = t_shift / shift_every
        if steps % check_every == 0:
            history.append(measure(np.interp(H, H_tab, T_tab)))
            if speed * t > travel_needed and len(history) >= 3:
                d0, d1 = history[-2][0], history[-1][0]
                w0, w1 = history[-2][1], history[-1][1]
                if abs(d1 - d0) <= 0.005 * max(d1, dx) and abs(w1 - w0) <= 0.005 * max(w1, dx):
                    break
            if speed * t > 12.0 * travel_needed:
                break
    T = np.interp(H, H_tab, T_tab)
    depth, width, length = measure(T)
    pool = MeltPool(depth, width, length, float(T.max()), tier=TIER)
    if return_field:
        return pool, dict(T=T, dx=dx, x=x, y=y, z=(np.arange(nz) + 0.5) * dx, steps=steps, time=t, shape=(nx, ny, nz))
    return pool

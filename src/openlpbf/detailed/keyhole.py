"""Melt pool with a vapour cavity: a boiling-front keyhole model on the conduction solver (detailed tier).

The enthalpy conduction model of ``meltpool.numerical`` on a grid that travels
with the beam, with three additions:

* **Cavity.** In every vertical column, the cells from the surface down that
  have reached the boiling point form the vapour cavity. The beam passes
  through them and deposits its energy in the first cell below, so the front
  drills down at the rate the energy balance allows, as in classical keyhole
  welding models where the cavity wall sits at the boiling temperature.
* **Energy conservation at the front.** Enthalpy above the boiling value is
  handed to the cell below instead of being discarded.
* **Multiple reflections.** The absorbed fraction is recomputed as the cavity
  deepens by ray tracing a cone with the cavity's depth and mouth radius
  (``detailed.raytrace``), with ``absorptivity`` as the fraction absorbed at
  each hit.

What this is not: there is no fluid flow, no recoil-pressure force balance, no
surface tension, and the cavity is single-valued in depth (no bulges, necking
or collapse), so it cannot form pores or launch spatter. Rays are vertical for
the deposition and the reflections only rescale the total. Evaporation loss
is neglected. It is an energy-balance model of cavity depth.
"""
from __future__ import annotations
from dataclasses import dataclass
import math
import numpy as np

from ..materials import Material
from ..meltpool.analytical import MeltPool
from ..meltpool.keyhole import melt_pool
from ..meltpool.numerical import MUSHY, _tables
from ..preprocess.scanpath import _positive
from .raytrace import absorb_in_cavity

TIER = "detailed/boiling-front-keyhole"
PER_HIT_ABSORPTIVITY = 0.30        # assumed for liquid metal at 1070 nm; chosen with liquid_k_factor on 24 MeltpoolNet rows


@dataclass
class KeyholeResult:
    pool: MeltPool                 # melt-pool depth, width, length (melting isotherm)
    cavity_depth: float            # m, deepest point of the vapour cavity
    cavity_width: float            # m, at the surface
    cavity_length: float           # m, at the surface
    absorptivity: float            # final absorbed fraction, with multiple reflections
    absorptivity_per_hit: float
    evaporated_power: float        # W, mean power carried off as vapour (2 x half domain)
    mode: str                      # "conduction" (no cavity), "transition" (cavity shallower than half its width) or "keyhole"
    depth_fluctuation: float       # std / mean of the cavity depth over the last part of the run
    converged: bool
    steps: int
    dx: float
    T: np.ndarray                  # (nx, ny, nz); y = 0 is the track centre plane, z index 0 the surface
    cavity: np.ndarray             # bool, same shape
    x: np.ndarray                  # cell centres relative to the beam, m
    tier: str = TIER


def keyhole_track(material: Material, power: float, speed: float, beam_diameter: float,
                  absorptivity: float | None = None, preheat: float = 293.0, multiple_reflections: bool = True,
                  liquid_k_factor: float = 3.0, vapor_fraction: float = 0.0, dx: float | None = None, max_cells: int = 60_000,
                  n_rays: int = 2500) -> KeyholeResult:
    """Quasi-steady single track with a boiling-front vapour cavity.

    ``absorptivity`` is the fraction absorbed at each hit of the beam on the
    metal (default 0.30). ``liquid_k_factor`` multiplies the liquid's thermal
    conductivity to stand in for convection in the pool (default 3). These two
    defaults were chosen on 24 labelled MeltpoolNet rows to centre the depth of
    the keyhole-labelled ones; see the README for the held-out result, which is
    poor for rows not labelled keyhole. ``vapor_fraction`` is the share of the
    metal displaced from the cavity that is vaporized (its latent heat is
    lost); 0 by default. With no cavity and ``liquid_k_factor=1`` the model is
    identical to ``conduction_track``.
    """
    _positive(power=power, speed=speed, beam_diameter=beam_diameter)
    hot = material.near_melting()
    a0 = PER_HIT_ABSORPTIVITY if absorptivity is None else absorptivity
    if not 0.0 < a0 <= 1.0:
        raise ValueError(f"absorptivity must be in (0, 1], got {a0!r}")
    if not preheat < material.melting_point:
        raise ValueError(f"preheat must be below the melting point, got {preheat!r}")
    Tm, Tb = material.melting_point, material.boiling_point
    sigma = beam_diameter / 4.0
    est = melt_pool(material, power, speed, beam_diameter, a0, preheat)            # fast tier, to size the grid
    depth_e, half_e, len_e = max(est.depth, sigma), max(est.width / 2.0, 1.5 * sigma), max(est.length, 4.0 * sigma)
    ext = (1.7 * len_e + 8.0 * sigma, 2.2 * half_e + 4.0 * sigma, 2.6 * depth_e + 5.0 * sigma)
    if dx is None:
        dx = min(sigma / 2.5, half_e / 10.0)
        dx = max(dx, (ext[0] * ext[1] * ext[2] / max_cells) ** (1.0 / 3.0))
    nx, ny, nz = (max(int(math.ceil(e / dx)), 8) for e in ext)
    T_tab, H_tab, k_tab, C_tab = _tables(material, True, True, liquid_k_factor)
    alpha_max = float((k_tab / np.minimum(C_tab, C_tab[np.abs(T_tab - Tm) > MUSHY].min())).max())
    dt = 0.15 * dx * dx / alpha_max
    H_pre, H_boil = float(np.interp(preheat, T_tab, H_tab)), float(np.interp(Tb, T_tab, H_tab))
    H = np.full((nx, ny, nz), H_pre)
    vapor_cost = vapor_fraction * hot.density * (material.latent_heat_vapor or 0.0)   # J/m^3 lost when a cell opens
    H_open = H_boil + vapor_cost
    cav_state = np.zeros((nx, ny, nz), bool)
    evaporated = 0.0
    src_i = min(max(nx - int(round((ext[1] + 2.0 * sigma) / dx)) - 1, nx // 2), nx - 6)
    x = (np.arange(nx) - src_i) * dx
    y = (np.arange(ny) + 0.5) * dx
    zc = (np.arange(nz) + 0.5) * dx
    ii, jj = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
    shift_every = dx / speed
    t, t_shift, steps = 0.0, 0.0, 0
    a_eff = a0
    travel_needed = 3.0 * len_e + 10.0 * sigma
    check_every = max(int(0.2 * len_e / speed / dt), 20)
    history, converged = [], False

    def shapes(Hf):
        T = np.minimum(np.interp(Hf, H_tab, T_tab), Tb)
        cav = cav_state

        def extent(profile, coords):
            idx = np.where(profile >= Tm)[0]
            if idx.size == 0:
                return 0.0
            i = idx[-1]
            if i == len(coords) - 1:
                return coords[-1]
            return coords[i] + (profile[i] - Tm) / (profile[i] - profile[i + 1]) * (coords[i + 1] - coords[i])
        line = np.where(T[:, 0, 0] >= Tm)[0]
        n_c = cav.sum(axis=2)
        top = n_c > 0
        cav_line = np.where(top[:, 0])[0]
        return (T, cav, extent(T.max(axis=(0, 1)), zc), 2.0 * extent(T.max(axis=(0, 2)), y),
                (line[-1] - line[0] + 1) * dx if line.size else 0.0, float(n_c.max()) * dx,
                2.0 * float(top.any(axis=0).sum()) * dx, (cav_line[-1] - cav_line[0] + 1) * dx if cav_line.size else 0.0)

    while True:
        T = np.minimum(np.interp(H, H_tab, T_tab), Tb)             # boiling plateau between H_boil and H_open
        k = np.interp(T, T_tab, k_tab)
        dH = np.zeros_like(H)
        for axis in range(3):
            lo = [slice(None)] * 3; hi = [slice(None)] * 3
            lo[axis], hi[axis] = slice(0, -1), slice(1, None)
            lo, hi = tuple(lo), tuple(hi)
            f = 0.5 * (k[lo] + k[hi]) * (T[hi] - T[lo]) / dx
            dH[lo] += f / dx
            dH[hi] -= f / dx
        frac = t_shift / shift_every
        q = a_eff * power / (2.0 * math.pi * sigma ** 2) * np.exp(-((x[:, None] - frac * dx) ** 2 + y[None, :] ** 2)
                                                                    / (2.0 * sigma ** 2))
        n_c = np.minimum(cav_state.sum(axis=2), nz - 1)            # cavity cells per column
        dH[ii, jj, n_c] += q / dx                                  # the beam lands on the cavity floor
        H += dt * dH
        cav_state &= H >= H_boil * (1.0 - 1e-3)                    # a cavity cell that cooled has refilled with liquid
        cav_state = np.cumprod(cav_state, axis=2).astype(bool)
        carry = np.zeros((nx, ny))
        for kz in range(nz):                                       # open cells that have paid the vapour cost; pass the rest down
            col = H[:, :, kz] + carry
            above = np.ones((nx, ny), bool) if kz == 0 else cav_state[:, :, kz - 1]
            opening = ~cav_state[:, :, kz] & above & (col >= H_open)
            if opening.any():
                col = np.where(opening, col - vapor_cost, col)
                evaporated += float(opening.sum()) * vapor_cost * dx ** 3
                cav_state[:, :, kz] |= opening
            cap = np.where(cav_state[:, :, kz], H_boil, H_open)
            carry = np.maximum(col - cap, 0.0)
            H[:, :, kz] = col - carry
            if not carry.any() and not opening.any():
                break
        t += dt; t_shift += dt; steps += 1
        if t_shift >= shift_every:
            H[:-1] = H[1:]; H[-1] = H_pre
            cav_state[:-1] = cav_state[1:]; cav_state[-1] = False
            t_shift -= shift_every
        if steps % check_every == 0:
            _, cav, d, w, ln, cd, cw, cl = shapes(H)
            history.append((d, w, cd))
            if multiple_reflections and cd > 0.0:
                target = absorb_in_cavity(cd, max(0.5 * cw, 0.5 * cl, dx), beam_diameter, a0, n_rays=n_rays,
                                          seed=steps).absorptivity
                a_eff += 0.5 * (target - a_eff)
            if speed * t > travel_needed and len(history) >= 6:
                recent = np.array(history[-6:])
                mean = recent.mean(axis=0)
                if (np.abs(recent[-3:].mean(axis=0) - recent[:3].mean(axis=0))[:2] <= 0.02 * np.maximum(mean[:2], dx)).all():
                    converged = True
                    break
            if speed * t > 6.0 * travel_needed:
                break
    T, cav, d, w, ln, cd, cw, cl = shapes(H)
    recent = np.array(history[-8:]) if history else np.zeros((1, 3))
    depth = float(recent[:, 0].mean()) if len(history) else d      # time-averaged over the last checks
    fluct = float(recent[:, 2].std() / recent[:, 2].mean()) if recent[:, 2].mean() > 0 else 0.0
    pool = MeltPool(depth, float(recent[:, 1].mean()) if len(history) else w, ln, float(T.max()), tier=TIER)
    return KeyholeResult(pool, float(recent[:, 2].mean()) if len(history) else cd, cw, cl, a_eff, a0,
                         2.0 * evaporated / max(t, 1e-30),
                         "conduction" if cd <= 0 else ("transition" if cd < 0.5 * max(cw, dx) else "keyhole"),
                         fluct, converged, steps, dx, T, cav, x)

"""Melt pool with a deforming surface: heat, fluid flow and a recoil-pressure depression (detailed tier).

Extends the flat-surface flow solver (``meltflow``) with a surface that can be
pushed in:

* **Surface shape.** The depth h(x, y) of the depression is the quasi-static
  balance of recoil pressure against surface tension and gravity,
  -gamma lap(h) + rho g h = p_recoil(T_surface), with h = 0 at the edge of the
  pool. It is a small-slope (height-function) balance, re-solved as the surface
  temperature changes, and limited to the liquid: the depression can reach
  down to the last liquid cell above the melt front, not through it.
* **What the depression does.** Cells above the surface are empty. The beam
  lands on the surface cell of each column, the absorbed fraction is raised by
  ray-traced multiple reflections in a cone of the depression's depth and
  mouth, evaporation acts on every exposed face (walls as well as floor), and
  the liquid must flow around the depression as it travels with the beam.
* Everything else is as in ``meltflow``: enthalpy with latent heat, Navier-
  Stokes in the liquid, Marangoni shear, alloy vapour pressure from handbook
  element data.

Limits. The surface is single-valued (no overhang, necking, collapse, pores or
spatter), follows a small-slope balance even when it becomes steep, and is
quasi-static (no surface waves or keyhole oscillation). Liquid pushed out of
the depression is not piled up as a rim or bead: mass is not conserved there,
and the flow around the depression is imposed as a moving wall on a staircase
grid. Rays are vertical for deposition; reflections only rescale the total.
"""
from __future__ import annotations
from dataclasses import dataclass
import math
import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import cg, spsolve

from .. import vapor
from ..materials import Material
from ..meltpool.analytical import MeltPool
from ..meltpool.keyhole import melt_pool
from ..meltpool.numerical import MUSHY, _tables
from ..preprocess.scanpath import _positive
from .meltflow import _lap, _upwind
from .raytrace import absorb_in_cavity

TIER = "detailed/recoil-depression-flow"
G = 9.81


@dataclass
class FreeSurfaceResult:
    pool: MeltPool                 # melt depth (below the original surface), width, length
    depression_depth: float        # m, deepest point of the surface
    depression_width: float        # m, across the track at the original surface level
    absorptivity: float            # absorbed fraction with multiple reflections
    absorptivity_per_hit: float
    peak_surface_temperature: float   # K, hottest surface cell
    surface_temperature: np.ndarray   # (nx, ny) K, temperature of the surface cell of each column
    depression: np.ndarray         # (nx, ny) m, depth of the surface below the original plane
    max_speed: float               # m/s
    evaporated_power: float        # W
    absorbed_power: float          # W
    peak_recoil_pressure: float    # Pa
    depth_fluctuation: float       # std / mean of the depression depth over the last checks
    converged: bool
    steps: int
    time: float
    dx: float
    T: np.ndarray                  # (nx, ny, nz); empty cells hold the preheat temperature
    empty: np.ndarray              # bool (nx, ny, nz): cells above the surface
    u: np.ndarray
    v: np.ndarray
    w: np.ndarray
    x: np.ndarray
    tier: str = TIER


def melt_pool_free_surface(material: Material, power: float, speed: float, beam_diameter: float,
                           absorptivity: float = 0.30, preheat: float = 293.0, marangoni: bool = True,
                           multiple_reflections: bool = True, displacement_flow: bool = True,
                           evaporation_coefficient: float = 1.0, recoil_coefficient: float = 1.0, relax: float = 0.3, dx: float | None = None,
                           max_cells: int = 80_000, max_travel: float | None = None, n_rays: int = 2500,
                           verbose: bool = False) -> FreeSurfaceResult:
    """Quasi-steady single track with flow and a recoil-pressure depression.

    ``absorptivity`` is the fraction absorbed at each hit of the beam on the
    liquid. Needs an alloy with handbook vapour data (``openlpbf.vapor``).
    ``evaporation_coefficient`` scales the evaporative heat loss and
    ``recoil_coefficient`` the recoil pressure (both 1 by default; codes that
    use one accommodation coefficient scale both together).
    """
    _positive(power=power, speed=speed, beam_diameter=beam_diameter)
    if material.name not in vapor.COMPOSITION:
        raise ValueError(f"no vapour-pressure data for {material.name!r}")
    for name in ("viscosity", "surface_tension", "dgamma_dT", "latent_heat"):
        if getattr(material, name) is None:
            raise ValueError(f"material {material.name!r} lacks {name}, needed by the flow solver")
    if not 0.0 < absorptivity <= 1.0:
        raise ValueError(f"absorptivity must be in (0, 1], got {absorptivity!r}")
    hot = material.near_melting()
    a0 = absorptivity
    dg = material.dgamma_dT if marangoni else 0.0
    Tm, rho, mu, gamma = material.melting_point, hot.density, material.viscosity, material.surface_tension
    nu = mu / rho
    sigma = beam_diameter / 4.0
    est = melt_pool(material, power, speed, beam_diameter, a0, preheat)              # fast tier, to size the grid
    depth_e, half_e, len_e = max(est.depth, sigma), max(est.width / 2.0, 1.5 * sigma), max(est.length, 4.0 * sigma)
    ext = (2.0 * len_e + 8.0 * sigma, 2.4 * half_e + 4.0 * sigma, 2.6 * depth_e + 5.0 * sigma)
    if dx is None:
        dx = min(sigma / 2.5, half_e / 10.0)
        dx = max(dx, (ext[0] * ext[1] * ext[2] / max_cells) ** (1.0 / 3.0))
    nx, ny, nz = (max(int(math.ceil(e / dx)), 8) for e in ext)
    T_tab, H_tab, k_tab, C_tab = _tables(material, True, True, 1.0)
    alpha_max = float((k_tab / np.minimum(C_tab, C_tab[np.abs(T_tab - Tm) > MUSHY].min())).max())
    dt_diff = 0.15 * dx * dx / max(alpha_max, nu)
    H = np.full((nx, ny, nz), float(np.interp(preheat, T_tab, H_tab)))
    H_pre = H[0, 0, 0]
    src_i = min(max(nx - int(round((ext[1] + 2.0 * sigma) / dx)) - 1, nx // 2), nx - 6)
    x = (np.arange(nx) - src_i) * dx
    y = (np.arange(ny) + 0.5) * dx
    zc = (np.arange(nz) + 0.5) * dx
    ii, jj = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
    kk3 = np.arange(nz)[None, None, :]
    u, v, w = np.zeros((nx + 1, ny, nz)), np.zeros((nx, ny + 1, nz)), np.zeros((nx, ny, nz + 1))
    phi = np.zeros((nx, ny, nz))
    h = np.zeros((nx, ny))                                    # depression depth, m
    n_void = np.zeros((nx, ny), dtype=np.int64)               # empty cells per column
    c_surf = float(np.interp(Tm + 200.0, T_tab, C_tab))
    lv_m_r = 4.0e4                                            # K, slope of ln p_sat against 1/T, for damping only
    travel_needed = 3.0 * len_e + 10.0 * sigma
    max_travel = max_travel or 6.0 * travel_needed
    shift_every = dx / speed
    t, t_shift, steps = 0.0, 0.0, 0
    history, next_check = [], 0.25 * len_e / speed
    converged, last_mask_key, lap_matrix, precond = False, None, None, None
    n_comp, comp, comp_size = 0, None, None
    evap_power, p_recoil_max, a_eff = 0.0, 0.0, a0

    def measure(T, empty):
        Tm_field = np.where(empty, Tm + 1.0, T)
        def extent(profile, coords):
            idx = np.where(profile >= Tm)[0]
            if idx.size == 0:
                return 0.0
            i = idx[-1]
            if i == len(coords) - 1:
                return coords[-1]
            return coords[i] + (profile[i] - Tm) / (profile[i] - profile[i + 1]) * (coords[i + 1] - coords[i])
        top = Tm_field[ii, jj, 0]
        line = np.where(top[:, 0] >= Tm)[0]
        return (extent(Tm_field.max(axis=(0, 1)), zc), 2.0 * extent(top.max(axis=0), y),
                (line[-1] - line[0] + 1) * dx if line.size else 0.0)

    def update_surface(T, liquid):
        """Re-solve the depression from the recoil pressure and move cells between liquid and empty."""
        nonlocal p_recoil_max
        ks = np.minimum(n_void, nz - 1)
        Ts = T[ii, jj, ks]
        wet = liquid[ii, jj, ks]
        if not wet.any():
            target = np.zeros_like(h)
        else:
            p = np.where(wet, recoil_coefficient * 0.54 * vapor.vapor_pressure(material.name, np.maximum(Ts, 1000.0)), 0.0)
            p_recoil_max = float(p.max())
            idx = -np.ones((nx, ny), dtype=np.int64)
            idx[wet] = np.arange(int(wet.sum()))
            rows, cols, vals = [], [], []
            diag = np.full(int(wet.sum()), 4.0 * gamma / dx ** 2 + rho * G)
            for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                src = np.argwhere(wet)
                ni, nj = src[:, 0] + di, src[:, 1] + dj
                mirror = nj < 0                                   # symmetry plane: the neighbour is the cell itself
                diag[idx[src[mirror, 0], src[mirror, 1]]] -= gamma / dx ** 2
                ok = (ni >= 0) & (ni < nx) & (nj >= 0) & (nj < ny)
                ok[ok] &= wet[ni[ok], nj[ok]]
                rows.append(idx[src[ok, 0], src[ok, 1]]); cols.append(idx[ni[ok], nj[ok]])
                vals.append(np.full(int(ok.sum()), -gamma / dx ** 2))
            A = sparse.csr_matrix((np.concatenate(vals + [diag]), (np.concatenate(rows + [np.arange(len(diag))]),
                                                                   np.concatenate(cols + [np.arange(len(diag))]))))
            target = np.zeros_like(h)
            target[wet] = spsolve(A.tocsc(), p[wet])
        # the depression cannot pass the melt front: keep one liquid cell under it
        below = liquid | (kk3 < n_void[:, :, None])
        first_solid = np.where(below.all(axis=2), nz, np.argmin(below, axis=2))
        cap = np.maximum(first_solid - 1, 0)
        target = np.clip(target, 0.0, cap * dx)
        h[:] = h + relax * (target - h)
        n_new = np.minimum(np.floor(h / dx + 0.5).astype(np.int64), cap)
        for i, j in np.argwhere(n_new != n_void):
            a_, b_ = int(n_void[i, j]), int(n_new[i, j])
            if b_ > a_:                                           # cells open: their heat goes to the new surface cell
                H[i, j, b_] += float((H[i, j, a_:b_] - H_pre).sum())
                H[i, j, a_:b_] = H_pre
            else:                                                 # cells refill: share the surface cell's heat with them
                e = (H[i, j, a_] - H_pre) / (a_ - b_ + 1)
                H[i, j, b_:a_ + 1] = H_pre + e
        changed = bool((n_new != n_void).any())
        n_void[:] = n_new
        return changed

    while True:
        empty = kk3 < n_void[:, :, None]
        T = np.where(empty, preheat, np.interp(H, H_tab, T_tab))
        liquid = (T > Tm) & ~empty
        if steps % 4 == 0 and update_surface(T, liquid):
            empty = kk3 < n_void[:, :, None]
            T = np.where(empty, preheat, np.interp(H, H_tab, T_tab))
            liquid = (T > Tm) & ~empty
            last_mask_key = None
        ks = np.minimum(n_void, nz - 1)
        Ts = T[ii, jj, ks]
        n_liq = int(liquid.sum())
        vmax = max(float(np.abs(u).max()), float(np.abs(v).max()), float(np.abs(w).max()))
        dt = min(dt_diff, 0.3 * dx / max(vmax, speed, 1e-9))
        frac = t_shift / shift_every
        # ---- momentum -------------------------------------------------------------------------
        if n_liq >= 8:
            mu_f = np.zeros_like(u, bool); mu_f[1:-1] = liquid[1:] & liquid[:-1]
            mv_f = np.zeros_like(v, bool); mv_f[:, 1:-1] = liquid[:, 1:] & liquid[:, :-1]
            mw_f = np.zeros_like(w, bool); mw_f[:, :, 1:-1] = liquid[:, :, 1:] & liquid[:, :, :-1]
            uc, vc, wc = 0.5 * (u[1:] + u[:-1]), 0.5 * (v[:, 1:] + v[:, :-1]), 0.5 * (w[:, :, 1:] + w[:, :, :-1])
            v_at_u = np.zeros_like(u); v_at_u[1:-1] = 0.5 * (vc[1:] + vc[:-1])
            w_at_u = np.zeros_like(u); w_at_u[1:-1] = 0.5 * (wc[1:] + wc[:-1])
            u_at_v = np.zeros_like(v); u_at_v[:, 1:-1] = 0.5 * (uc[:, 1:] + uc[:, :-1])
            w_at_v = np.zeros_like(v); w_at_v[:, 1:-1] = 0.5 * (wc[:, 1:] + wc[:, :-1])
            u_at_w = np.zeros_like(w); u_at_w[:, :, 1:-1] = 0.5 * (uc[:, :, 1:] + uc[:, :, :-1])
            v_at_w = np.zeros_like(w); v_at_w[:, :, 1:-1] = 0.5 * (vc[:, :, 1:] + vc[:, :, :-1])
            du = nu * _lap(u, dx) - _upwind(u, u, 0, dx) - _upwind(u, v_at_u, 1, dx) - _upwind(u, w_at_u, 2, dx)
            dv = nu * _lap(v, dx) - _upwind(v, u_at_v, 0, dx) - _upwind(v, v, 1, dx) - _upwind(v, w_at_v, 2, dx)
            dw = nu * _lap(w, dx) - _upwind(w, u_at_w, 0, dx) - _upwind(w, v_at_w, 1, dx) - _upwind(w, w, 2, dx)
            if dg != 0.0:                                         # thermocapillary shear along the surface cells
                ku = np.maximum(ks[1:], ks[:-1])
                du[ii[1:], jj[1:], ku] += dg * (Ts[1:] - Ts[:-1]) / dx / (rho * dx)
                kv = np.maximum(ks[:, 1:], ks[:, :-1])
                dv[ii[:, 1:], jj[:, 1:], kv] += dg * (Ts[:, 1:] - Ts[:, :-1]) / dx / (rho * dx)
            us, vs, ws = (u + dt * du) * mu_f, (v + dt * dv) * mv_f, (w + dt * dw) * mw_f
            if displacement_flow:                                 # the depression travels with the beam: its walls move at the scan speed
                wall = (empty[1:] & liquid[:-1]) | (liquid[1:] & empty[:-1])
                us[1:-1][wall] = speed
            key = liquid.tobytes()
            if key != last_mask_key:
                cells = -np.ones(liquid.shape, dtype=np.int64)
                cells[liquid] = np.arange(n_liq)
                rows, cols = [], []
                for mask, axis in ((mu_f[1:-1], 0), (mv_f[:, 1:-1], 1), (mw_f[:, :, 1:-1], 2)):
                    lo = [slice(None)] * 3; hi = [slice(None)] * 3
                    lo[axis], hi[axis] = slice(0, -1), slice(1, None)
                    a_, b_ = cells[tuple(lo)][mask], cells[tuple(hi)][mask]
                    rows += [a_, b_]; cols += [b_, a_]
                rows, cols = np.concatenate(rows), np.concatenate(cols)
                off = sparse.csr_matrix((np.ones(rows.size), (rows, cols)), shape=(n_liq, n_liq))
                degree = np.asarray(off.sum(axis=1)).ravel()
                lap_matrix = (sparse.diags(degree) - off).tocsr()
                precond = sparse.diags(1.0 / np.maximum(degree, 1.0))
                n_comp, comp = connected_components(off, directed=False)
                comp_size = np.bincount(comp, minlength=n_comp)
                last_mask_key = key
            div = ((us[1:] - us[:-1]) + (vs[:, 1:] - vs[:, :-1]) + (ws[:, :, 1:] - ws[:, :, :-1]))[liquid] * dx
            # each connected body of liquid must have zero net outflow; the staircase walls do not close exactly
            div = div - (np.bincount(comp, weights=div, minlength=n_comp) / comp_size)[comp]
            if np.abs(div).max() > 0.0:
                sol, _ = cg(lap_matrix, -div, x0=phi[liquid], rtol=1e-5, maxiter=400, M=precond)
                if not np.isfinite(sol).all():
                    sol = np.zeros(n_liq)
            else:
                sol = np.zeros(n_liq)
            phi[:] = 0.0
            phi[liquid] = sol - sol.mean()
            u = us; v = vs; w = ws
            u[1:-1] -= (phi[1:] - phi[:-1]) / dx * mu_f[1:-1]
            v[:, 1:-1] -= (phi[:, 1:] - phi[:, :-1]) / dx * mv_f[:, 1:-1]
            w[:, :, 1:-1] -= (phi[:, :, 1:] - phi[:, :, :-1]) / dx * mw_f[:, :, 1:-1]
            if displacement_flow:
                u[1:-1][wall] = 0.0                               # wall faces carry no liquid of their own
        else:
            u[:] = 0.0; v[:] = 0.0; w[:] = 0.0
        # ---- energy ---------------------------------------------------------------------------
        k = np.interp(T, T_tab, k_tab)
        dH = np.zeros_like(H)
        for axis, vel in ((0, u), (1, v), (2, w)):
            lo = [slice(None)] * 3; hi = [slice(None)] * 3; inner = [slice(None)] * 3
            lo[axis], hi[axis], inner[axis] = slice(0, -1), slice(1, None), slice(1, -1)
            lo, hi, inner = tuple(lo), tuple(hi), tuple(inner)
            vf = vel[inner]
            flux = (0.5 * (k[lo] + k[hi]) * (T[hi] - T[lo]) / dx * (~empty[lo] & ~empty[hi])
                    - vf * np.where(vf > 0, H[lo], H[hi]))
            dH[lo] += flux / dx
            dH[hi] -= flux / dx
        q = a_eff * power / (2.0 * math.pi * sigma ** 2) * np.exp(-((x[:, None] - frac * dx) ** 2 + y[None, :] ** 2)
                                                                    / (2.0 * sigma ** 2))
        dH[ii, jj, ks] += q / dx                                  # the beam lands on the surface cell
        # evaporation from every exposed face: the top of each surface cell and walls facing empty cells
        faces = np.zeros((nx, ny, nz))
        faces[ii, jj, ks] = 1.0
        faces[1:] += empty[:-1]; faces[:-1] += empty[1:]
        faces[:, 1:] += empty[:, :-1]; faces[:, :-1] += empty[:, 1:]
        faces *= liquid
        hot_cells = faces > 0
        if hot_cells.any():
            Th = T[hot_cells]
            q_ev = evaporation_coefficient * vapor.evaporation(material.name, Th)[1] * faces[hot_cells]
            q_ev = q_ev / (1.0 + q_ev * lv_m_r / Th ** 2 * dt / (c_surf * dx))
            dH[hot_cells] -= q_ev / dx
            evap_power = 2.0 * float(q_ev.sum()) * dx * dx
        H += dt * dH
        t += dt; t_shift += dt; steps += 1
        if t_shift >= shift_every:
            H[:-1] = H[1:]; H[-1] = H_pre
            u[:-1] = u[1:]; u[-1] = 0.0; u[0] = 0.0
            v[:-1] = v[1:]; v[-1] = 0.0
            w[:-1] = w[1:]; w[-1] = 0.0
            phi[:-1] = phi[1:]; phi[-1] = 0.0
            h[:-1] = h[1:]; h[-1] = 0.0
            n_void[:-1] = n_void[1:]; n_void[-1] = 0
            last_mask_key = None
            t_shift -= shift_every
        if t >= next_check:
            next_check += 0.25 * len_e / speed
            empty = kk3 < n_void[:, :, None]
            Tn = np.where(empty, preheat, np.interp(H, H_tab, T_tab))
            d_, w_, l_ = measure(Tn, empty)
            open_ = n_void > 0
            history.append((d_, w_, float(h.max()), float(Tn[ii, jj, np.minimum(n_void, nz - 1)].max())))
            if multiple_reflections and h.max() > 0.5 * dx:
                radius = max(math.sqrt(2.0 * float(open_.sum()) * dx * dx / math.pi), sigma)
                target = absorb_in_cavity(float(h.max()), radius, beam_diameter, a0, n_rays=n_rays, seed=steps).absorptivity
                a_eff += 0.5 * (target - a_eff)
            if verbose:
                print(f"t={t * 1e3:.3f} ms steps={steps} melt d/w={d_ * 1e6:.0f}/{w_ * 1e6:.0f} um depression={h.max() * 1e6:.0f} um "
                      f"Ts={history[-1][3]:.0f} K A={a_eff:.2f} vmax={vmax:.2f}", flush=True)
            if speed * t > travel_needed and len(history) >= 6:
                recent = np.array(history[-6:])
                if (np.abs(recent[-3:].mean(axis=0) - recent[:3].mean(axis=0))[:2]
                        <= 0.02 * np.maximum(recent.mean(axis=0)[:2], dx)).all():
                    converged = True
                    break
            if speed * t > max_travel:
                break
    empty = kk3 < n_void[:, :, None]
    T = np.where(empty, preheat, np.interp(H, H_tab, T_tab))
    d_, w_, l_ = measure(T, empty)
    recent = np.array(history[-8:]) if history else np.array([[d_, w_, float(h.max()), 0.0]])
    Ts = T[ii, jj, np.minimum(n_void, nz - 1)]
    speed_c = np.sqrt((0.5 * (u[1:] + u[:-1])) ** 2 + (0.5 * (v[:, 1:] + v[:, :-1])) ** 2 + (0.5 * (w[:, :, 1:] + w[:, :, :-1])) ** 2)
    pool = MeltPool(float(recent[:, 0].mean()), float(recent[:, 1].mean()), l_, float(Ts.max()), tier=TIER)
    dep = float(recent[:, 2].mean())
    return FreeSurfaceResult(pool, dep, 2.0 * float((n_void > 0).any(axis=0).sum()) * dx, a_eff, a0,
                             float(recent[:, 3].mean()), Ts, h.copy(), float(speed_c.max()), evap_power, a_eff * power,
                             p_recoil_max, float(recent[:, 2].std() / dep) if dep > 0 else 0.0, converged, steps, t, dx,
                             T, empty, u, v, w, x)

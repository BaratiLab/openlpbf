"""Melt-pool heat and fluid flow with Marangoni convection and evaporation (detailed tier).

Solves, on a grid that travels with the beam, the coupled energy and
incompressible Navier-Stokes equations in the liquid:

* energy in enthalpy form with latent heat of fusion and temperature-dependent
  properties, advected by the liquid velocity;
* momentum with constant liquid viscosity, on a staggered grid, with a pressure
  projection restricted to the liquid cells (the solid is at rest and the
  melt front is a no-slip, no-penetration boundary);
* a thermocapillary (Marangoni) shear stress on the top surface,
  tau = (d gamma / dT) grad_s T;
* a Gaussian surface heat flux from the laser and evaporative cooling
  (Hertz-Knudsen, with the alloy's vapour pressure from handbook element data
  as an ideal solution; see ``openlpbf.vapor``).

The top surface is FLAT AND FIXED. Recoil pressure is computed but does not
deform the surface, so there is no vapour depression, no keyhole and no
spatter launch: this is a conduction-mode / transition-mode solver. The result
reports the peak recoil pressure against the capillary pressure, and
``flat_surface_valid`` is False when the surface would in reality be pushed in.
Also not included: buoyancy (small next to Marangoni forces at this scale),
powder, multiple reflections, and vapour or plume dynamics.

Numerics: first-order upwind advection, explicit diffusion, adaptive time step,
conjugate-gradient pressure solve. The thermocapillary boundary layer (a few
micrometres) is not resolved on the default grid, so velocities are approximate.
"""
from __future__ import annotations
from dataclasses import dataclass
import ctypes
import hashlib
import math
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import cg

from .. import vapor
from ..materials import Material
from ..meltpool.analytical import MeltPool, eagar_tsai
from ..meltpool.numerical import MUSHY, _tables
from ..preprocess.scanpath import _positive

TIER = "detailed/flat-surface-marangoni-flow"
R_GAS = 8.314462
P_ATM = 101325.0


@dataclass
class MeltFlowResult:
    pool: MeltPool
    max_speed: float               # m/s, largest liquid speed
    surface_speed: float           # m/s, largest speed on the top surface
    peclet: float                  # max_speed x half width / thermal diffusivity
    peak_temperature: float        # K
    evaporated_power: float        # W carried away by evaporation
    absorbed_power: float          # W
    peak_recoil_pressure: float    # Pa
    capillary_pressure: float      # Pa, 2 gamma / beam radius
    flat_surface_valid: bool       # peak recoil pressure below the capillary pressure
    divergence: float              # largest |div u| x dx / max speed in the liquid (0 is exact)
    converged: bool
    steps: int
    time: float
    dx: float
    T: np.ndarray                  # (nx, ny, nz) K; y = 0 is the track centre plane, z index 0 is the surface
    u: np.ndarray                  # face velocities along x (nx+1, ny, nz), m/s
    v: np.ndarray
    w: np.ndarray                  # positive downward
    x: np.ndarray                  # cell centres relative to the beam, m
    tier: str = TIER


_D, _I, _P = ctypes.c_double, ctypes.c_int, ctypes.POINTER(ctypes.c_double)


class _Params(ctypes.Structure):
    _fields_ = ([(_n, _I) for _n in ("nx", "ny", "nz", "src_i")]
                + [(_n, _D) for _n in ("dx", "dt_diff", "nu", "rho", "dg", "Tm", "q0", "sigma", "shift_every", "H_pre", "c_surf",
                                       "lv_m_r", "evap_coeff")]
                + [("evaporation", _I), ("nH", _I), ("H0", _D), ("dH", _D), ("T_of_H", _P),
                   ("nT", _I), ("T0", _D), ("dT", _D), ("k_of_T", _P), ("psat_of_T", _P), ("qev_of_T", _P)])


_LIBS: dict = {}


def _compile(source: str):
    """Build (once per machine) and load a C kernel shipped next to this file; None if there is no C compiler."""
    if source in _LIBS:
        return _LIBS[source]
    lib = None
    try:
        src = Path(__file__).with_name(source)
        cc = os.environ.get("CC") or shutil.which("gcc") or shutil.which("cc") or shutil.which("clang")
        if cc and src.exists():
            tag = hashlib.sha1(src.read_bytes() + cc.encode()).hexdigest()[:12]
            cache = Path(os.environ.get("OPENLPBF_CACHE") or Path(tempfile.gettempdir()) / f"openlpbf-{os.getuid()}")
            cache.mkdir(parents=True, exist_ok=True)
            so = cache / f"{src.stem}_{tag}.so"
            if not so.exists():
                tmp = cache / f"{src.stem}_{tag}_{os.getpid()}.so"
                base = [cc, "-O3", "-march=native", "-shared", "-fPIC", str(src), "-o", str(tmp), "-lm"]
                if subprocess.run(base[:3] + ["-fopenmp"] + base[3:], capture_output=True).returncode != 0:
                    subprocess.run(base, capture_output=True, check=True)
                os.replace(tmp, so)
            lib = ctypes.CDLL(str(so))
    except (OSError, subprocess.CalledProcessError):
        lib = None
    _LIBS[source] = lib
    return lib


def _kernel():
    """The compiled time loop of the flat-surface solver; None if it cannot be built."""
    lib = _compile("_meltflow_kernel.c")
    if lib is not None and not getattr(lib, "_ready", False):
        dp = ctypes.POINTER(ctypes.c_double)
        lib.meltflow_advance.argtypes = [ctypes.POINTER(_Params)] + [dp] * 7 + [ctypes.c_double, dp]
        lib.meltflow_advance.restype = ctypes.c_int
        lib._ready = True
    return lib


def _lap(f, dx):
    g = np.pad(f, 1, mode="edge")
    return (g[2:, 1:-1, 1:-1] + g[:-2, 1:-1, 1:-1] + g[1:-1, 2:, 1:-1] + g[1:-1, :-2, 1:-1]
            + g[1:-1, 1:-1, 2:] + g[1:-1, 1:-1, :-2] - 6.0 * f) / dx ** 2


def _upwind(f, vel, axis, dx):
    g = np.pad(f, 1, mode="edge")
    sl = [slice(1, -1)] * 3
    lo, hi = list(sl), list(sl)
    lo[axis], hi[axis] = slice(0, -2), slice(2, None)
    return np.where(vel > 0, f - g[tuple(lo)], g[tuple(hi)] - f) / dx * vel


def melt_pool_flow(material: Material, power: float, speed: float, beam_diameter: float,
                   absorptivity: float | None = None, preheat: float = 293.0, dx: float | None = None,
                   marangoni: bool = True, evaporation: bool = True, dgamma_dT: float | None = None,
                   evaporation_coefficient: float = 1.0,
                   max_cells: int = 150_000, max_travel: float | None = None, verbose: bool = False,
                   backend: str = "auto") -> MeltFlowResult:
    """Quasi-steady single-track melt pool with Marangoni-driven flow on a flat surface.

    ``dgamma_dT`` overrides the material's surface-tension temperature
    coefficient (negative drives flow outward from the hot centre; positive,
    as with surface-active elements, drives it inward and down).
    ``evaporation_coefficient`` scales the evaporative heat loss; 1 is the
    Hertz-Knudsen rate with 18 % recondensation, and 1.22 is its upper limit
    (no recondensation), so larger values are not physical.
    ``backend``: "c" runs the time loop in compiled C (built on first use with
    the system compiler), "python" the numpy implementation of the same
    scheme, "auto" C when it can be built. The two agree to within the lookup
    tables' interpolation error.
    """
    _positive(power=power, speed=speed, beam_diameter=beam_diameter)
    for name in ("viscosity", "surface_tension", "dgamma_dT", "latent_heat_vapor", "molar_mass", "latent_heat"):
        if getattr(material, name) is None:
            raise ValueError(f"material {material.name!r} lacks {name}, needed by the flow solver")
    hot = material.near_melting()
    a = hot.absorptivity if absorptivity is None else absorptivity
    if not 0.0 < a <= 1.0:
        raise ValueError(f"absorptivity must be in (0, 1], got {a!r}")
    dg = material.dgamma_dT if dgamma_dT is None else dgamma_dT
    if not marangoni:
        dg = 0.0
    Tm, rho, mu = material.melting_point, hot.density, material.viscosity
    nu = mu / rho
    sigma = beam_diameter / 4.0
    est = eagar_tsai(hot, power, speed, beam_diameter, a, preheat)
    depth_e, half_e, len_e = max(est.depth, sigma), max(est.width / 2.0, 1.5 * sigma), max(est.length, 4.0 * sigma)
    ext = (2.0 * len_e + 8.0 * sigma, 2.4 * half_e + 4.0 * sigma, 2.2 * depth_e + 4.0 * sigma)
    if dx is None:
        dx = min(sigma / 2.5, depth_e / 10.0, half_e / 10.0)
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
    q0 = a * power / (2.0 * math.pi * sigma ** 2)
    u, v, w = np.zeros((nx + 1, ny, nz)), np.zeros((nx, ny + 1, nz)), np.zeros((nx, ny, nz + 1))
    phi = np.zeros((nx, ny, nz))
    lv_m_r = material.latent_heat_vapor * material.molar_mass / R_GAS
    alloy_vapor = material.name in vapor.COMPOSITION      # handbook element data, ideal solution; else one-species formula
    c_surf = float(np.interp(Tm + 200.0, T_tab, C_tab))
    travel_needed = 3.0 * len_e + 10.0 * sigma
    max_travel = max_travel or 8.0 * travel_needed
    shift_every = dx / speed
    t, t_shift, steps = 0.0, 0.0, 0
    history, next_check = [], 0.25 * len_e / speed
    converged, last_mask_key, lap_matrix, cells = False, None, None, None
    evap_power, p_recoil_max, div_rel = 0.0, 0.0, 0.0

    def measure(T):
        def extent(profile, coords):
            idx = np.where(profile >= Tm)[0]
            if idx.size == 0:
                return 0.0
            i = idx[-1]
            if i == len(coords) - 1:
                return coords[-1]
            return coords[i] + (profile[i] - Tm) / (profile[i] - profile[i + 1]) * (coords[i + 1] - coords[i])
        line = np.where(T[:, 0, 0] >= Tm)[0]
        return (extent(T.max(axis=(0, 1)), zc), 2.0 * extent(T.max(axis=(0, 2)), y),
                (line[-1] - line[0] + 1) * dx if line.size else 0.0)

    if backend not in ("auto", "c", "python"):
        raise ValueError(f"backend must be 'auto', 'c' or 'python', got {backend!r}")
    lib = _kernel() if backend != "python" else None
    if backend == "c" and lib is None:
        raise RuntimeError("the C kernel could not be built (no C compiler found); use backend='python'")
    if lib is not None:
        Hg = np.linspace(H_tab[0], float(np.interp(30000.0, T_tab, H_tab)), 1 << 20)
        Tg = np.arange(T_tab[0], 30000.5, 1.0)
        Th = np.maximum(Tg, Tm)
        if alloy_vapor:
            ps_g, qe_g = np.asarray(vapor.vapor_pressure(material.name, Th), float), np.asarray(vapor.evaporation(material.name, Th)[1], float)
        else:
            ps_g = P_ATM * np.exp(np.minimum(lv_m_r * (1.0 / material.boiling_point - 1.0 / Th), 50.0))
            qe_g = 0.82 * ps_g * np.sqrt(material.molar_mass / (2.0 * math.pi * R_GAS * Th)) * material.latent_heat_vapor
        tabs = [np.ascontiguousarray(a, float) for a in (np.interp(Hg, H_tab, T_tab), np.interp(Tg, T_tab, k_tab), ps_g, qe_g)]
        ptr = lambda a: a.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        par = _Params(nx, ny, nz, src_i, dx, dt_diff, nu, rho, dg, Tm, q0, sigma, shift_every, H_pre, c_surf, lv_m_r,
                      evaporation_coefficient, int(evaporation), Hg.size, Hg[0], Hg[1] - Hg[0], ptr(tabs[0]),
                      Tg.size, Tg[0], 1.0, ptr(tabs[1]), ptr(tabs[2]), ptr(tabs[3]))
        Tw, state, out = np.empty_like(H), np.zeros(3), np.zeros(4)
        while True:
            if lib.meltflow_advance(ctypes.byref(par), ptr(H), ptr(Tw), ptr(u), ptr(v), ptr(w), ptr(phi), ptr(state), next_check, ptr(out)):
                raise FloatingPointError("the flow solver's velocities diverged")
            t, steps = float(state[0]), int(state[2])
            vmax, evap_power, p_recoil_max = float(out[0]), float(out[1]), float(out[2])
            next_check += 0.25 * len_e / speed
            history.append(measure(np.interp(H, H_tab, T_tab)))
            if verbose:
                print(f"t={t * 1e3:.3f} ms steps={steps} d/w/l={[round(h * 1e6, 1) for h in history[-1]]} vmax={vmax:.2f}",
                      flush=True)
            if speed * t > travel_needed and len(history) >= 3:
                (d0, w0, _), (d1, w1, _) = history[-2], history[-1]
                if abs(d1 - d0) <= 0.01 * max(d1, dx) and abs(w1 - w0) <= 0.01 * max(w1, dx):
                    converged = True
                    break
            if speed * t > max_travel:
                break
    while lib is None:
        T = np.interp(H, H_tab, T_tab)
        liquid = T > Tm
        n_liq = int(liquid.sum())
        vmax = max(float(np.abs(u).max()), float(np.abs(v).max()), float(np.abs(w).max()))
        dt = min(dt_diff, 0.3 * dx / max(vmax, 1e-9))
        frac = t_shift / shift_every
        # ---- momentum -------------------------------------------------------------------------
        if n_liq >= 8 and (dg != 0.0 or vmax > 0.0):
            mu_f = np.zeros_like(u, bool); mu_f[1:-1] = liquid[1:] & liquid[:-1]
            mv_f = np.zeros_like(v, bool); mv_f[:, 1:-1] = liquid[:, 1:] & liquid[:, :-1]
            mw_f = np.zeros_like(w, bool); mw_f[:, :, 1:-1] = liquid[:, :, 1:] & liquid[:, :, :-1]
            # velocities of the other components averaged to each face location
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
            # the solid's faces hold zero, which the edge-padded Laplacian sees as a no-slip wall
            if dg != 0.0:                                         # thermocapillary shear on the top layer
                du[1:-1, :, 0] += dg * (T[1:, :, 0] - T[:-1, :, 0]) / dx / (rho * dx)
                dv[:, 1:-1, 0] += dg * (T[:, 1:, 0] - T[:, :-1, 0]) / dx / (rho * dx)
            us, vs, ws = (u + dt * du) * mu_f, (v + dt * dv) * mv_f, (w + dt * dw) * mw_f
            # ---- projection on the liquid cells ---------------------------------------------------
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
                lap_matrix = (sparse.diags(degree) - off).tocsr()          # positive semi-definite, = -dx^2 Laplacian
                precond = sparse.diags(1.0 / np.maximum(degree, 1.0))
                last_mask_key = key
            div = ((us[1:] - us[:-1]) + (vs[:, 1:] - vs[:, :-1]) + (ws[:, :, 1:] - ws[:, :, :-1]))[liquid] * dx
            sol, _ = cg(lap_matrix, -div, x0=phi[liquid], rtol=1e-5, maxiter=400, M=precond)
            phi[:] = 0.0
            phi[liquid] = sol - sol.mean()
            u = us; v = vs; w = ws
            u[1:-1] -= (phi[1:] - phi[:-1]) / dx * mu_f[1:-1]
            v[:, 1:-1] -= (phi[:, 1:] - phi[:, :-1]) / dx * mv_f[:, 1:-1]
            w[:, :, 1:-1] -= (phi[:, :, 1:] - phi[:, :, :-1]) / dx * mw_f[:, :, 1:-1]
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
            flux = (0.5 * (k[lo] + k[hi]) * (T[hi] - T[lo]) / dx            # conduction, toward lower index
                    - vf * np.where(vf > 0, H[lo], H[hi]))                   # advection, upwind
            dH[lo] += flux / dx
            dH[hi] -= flux / dx
        q = q0 * np.exp(-((x[:, None] - frac * dx) ** 2 + y[None, :] ** 2) / (2.0 * sigma ** 2))
        if evaporation:
            Ts = T[:, :, 0]
            if alloy_vapor:
                p_sat = np.where(Ts > Tm, vapor.vapor_pressure(material.name, Ts), 0.0)
                q_ev = np.where(Ts > Tm, vapor.evaporation(material.name, Ts)[1], 0.0)
            else:
                p_sat = P_ATM * np.exp(np.minimum(lv_m_r * (1.0 / material.boiling_point - 1.0 / np.maximum(Ts, 300.0)), 50.0))
                p_sat = np.where(Ts > Tm, p_sat, 0.0)
                q_ev = 0.82 * p_sat * np.sqrt(material.molar_mass / (2.0 * math.pi * R_GAS * np.maximum(Ts, 300.0))) \
                    * material.latent_heat_vapor
            q_ev = evaporation_coefficient * q_ev
            q_ev = q_ev / (1.0 + q_ev * lv_m_r / np.maximum(Ts, 300.0) ** 2 * dt / (c_surf * dx))   # damp the stiff term
            q = q - q_ev
            evap_power = 2.0 * float(q_ev.sum()) * dx * dx
            p_recoil_max = 0.54 * float(p_sat.max())
        dH[:, :, 0] += q / dx
        H += dt * dH
        t += dt; t_shift += dt; steps += 1
        if t_shift >= shift_every:                                  # the beam advanced one cell: shift the window
            H[:-1] = H[1:]; H[-1] = H_pre
            u[:-1] = u[1:]; u[-1] = 0.0; u[0] = 0.0
            v[:-1] = v[1:]; v[-1] = 0.0
            w[:-1] = w[1:]; w[-1] = 0.0
            phi[:-1] = phi[1:]; phi[-1] = 0.0
            last_mask_key = None
            t_shift -= shift_every
        if t >= next_check:
            next_check += 0.25 * len_e / speed
            history.append(measure(np.interp(H, H_tab, T_tab)))
            if verbose:
                print(f"t={t * 1e3:.3f} ms steps={steps} d/w/l={[round(h * 1e6, 1) for h in history[-1]]} vmax={vmax:.2f}",
                      flush=True)
            if speed * t > travel_needed and len(history) >= 3:
                (d0, w0, _), (d1, w1, _) = history[-2], history[-1]
                if abs(d1 - d0) <= 0.01 * max(d1, dx) and abs(w1 - w0) <= 0.01 * max(w1, dx):
                    converged = True
                    break
            if speed * t > max_travel:
                break
    T = np.interp(H, H_tab, T_tab)
    liquid = T > Tm
    depth, width, length = measure(T)
    speed_c = np.sqrt((0.5 * (u[1:] + u[:-1])) ** 2 + (0.5 * (v[:, 1:] + v[:, :-1])) ** 2
                      + (0.5 * (w[:, :, 1:] + w[:, :, :-1])) ** 2)
    vmax = float(speed_c.max())
    if liquid.any() and vmax > 0:
        div = ((u[1:] - u[:-1]) + (v[:, 1:] - v[:, :-1]) + (w[:, :, 1:] - w[:, :, :-1]))[liquid]
        div_rel = float(np.abs(div).max() / vmax)
    capillary = 2.0 * material.surface_tension / (beam_diameter / 2.0)
    alpha = hot.conductivity / (hot.density * hot.specific_heat)
    pool = MeltPool(depth, width, length, float(T.max()), tier=TIER)
    return MeltFlowResult(pool, vmax, float(speed_c[:, :, 0].max()), vmax * 0.5 * width / alpha, float(T.max()),
                          evap_power, a * power, p_recoil_max, capillary, p_recoil_max < capillary, div_rel,
                          converged, steps, t, dx, T, u, v, w, x)

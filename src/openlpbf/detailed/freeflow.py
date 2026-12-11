"""Melt pool with a moving free surface driven by recoil pressure (detailed tier, compiled C core).

What is solved, on a grid that travels with the beam (half domain, symmetric about the track centre plane):

* incompressible flow in the liquid with a pressure projection; on the free surface the pressure is prescribed as
  recoil pressure plus surface tension times curvature, so recoil pushes liquid out from under the beam;
* the surface is a height function h(x, y) that moves with the liquid by a column volume balance, so displaced liquid
  is conserved and piles up as a rim and a bead behind the pool;
* thermocapillary (Marangoni) shear on the surface;
* energy in enthalpy form with latent heat, temperature-dependent properties, advection by the liquid;
* the beam is ray traced onto the current surface with reflections; each hit absorbs either a fixed fraction or the
  angle-dependent Fresnel fraction;
* evaporative cooling (Hertz-Knudsen) with the alloy's vapour pressure (``openlpbf.vapor``).

Limits, stated plainly:

* the surface is single-valued: no overhangs, so the keyhole cannot close on itself and no pores or spatter form;
* surface cells are whole cells (a staircase); energy is conserved only to first order in the cell size when a cell
  changes between gas and liquid;
* no vapour plume, no gas flow, no powder, no buoyancy, constant liquid viscosity and surface tension coefficient;
* the contact line is pinned where the surface of a column is solid, so liquid does not wet the cold plate;
* without help the scheme grows grid-scale liquid jets and drills without limit. A volume-conserving smoothing of the
  surface between neighbouring liquid columns (``surface_diffusivity``, m^2/s) suppresses them. It is a NUMERICAL
  parameter, the results depend on it strongly, and its default was fitted to measured track cross-sections of one
  alloy, machine and beam size (see README). Treat predictions away from that calibration as unvalidated;
* first-order upwind advection and explicit time stepping.

Requires a C compiler (the time loop is built on first use).
"""
from __future__ import annotations
from dataclasses import dataclass
import ctypes
import math
import numpy as np

from .. import vapor
from ..materials import Material
from ..meltpool.analytical import MeltPool
from ..meltpool.keyhole import melt_pool
from ..meltpool.numerical import MUSHY, _tables
from ..preprocess.scanpath import _positive
from .meltflow import _compile

TIER = "detailed/dynamic-free-surface-flow"
_D, _I, _P = ctypes.c_double, ctypes.c_int, ctypes.POINTER(ctypes.c_double)


class _Params(ctypes.Structure):
    _fields_ = ([(_n, _I) for _n in ("nx", "ny", "nz", "na", "src_i")]
                + [(_n, _D) for _n in ("dx", "dt_max", "nu", "rho", "dg", "gamma", "Tm", "power", "sigma", "shift_every", "H_pre",
                                       "c_surf", "lv_m_r", "evap_coeff", "recoil_coeff", "a0", "fresnel_eps", "smooth")]
                + [(_n, _I) for _n in ("evaporation", "n_ray", "max_bounce", "ray_every")]
                + [("nH", _I), ("H0", _D), ("dH", _D), ("T_of_H", _P),
                   ("nT", _I), ("T0", _D), ("dT", _D), ("k_of_T", _P), ("psat_of_T", _P), ("qev_of_T", _P)])


@dataclass
class FreeFlowResult:
    pool: MeltPool                 # depth, width and length of the molten zone, time-averaged; depth and width from the envelope
    section_area: float            # m^2, cross-section that was ever molten or empty below the plate surface (both halves)
    depression_depth: float        # m, time-averaged deepest point of the surface
    depression_depth_std: float    # m, its fluctuation
    depression_depth_max: float    # m
    bead_height: float             # m, highest point of the solidified surface above the plate
    absorptivity: float            # time-averaged absorbed fraction
    peak_temperature: float        # K, time-averaged hottest cell
    max_speed: float               # m/s, time-averaged largest face velocity
    evaporated_power: float        # W, time-averaged
    absorbed_power: float          # W, time-averaged
    peak_recoil_pressure: float    # Pa, time-averaged
    travel: float                  # m simulated
    averaged_over: float           # m of travel in the average
    steps: int
    dx: float
    surface: np.ndarray            # (nx, ny) m, depth of the surface below the plate surface at the end (negative: above)
    surface_temperature: np.ndarray   # (nx, ny) K, temperature of the top condensed cell of each column at the end
    T: np.ndarray                  # (nx, ny, nz) K at the end; gas cells hold the melting point
    cell_type: np.ndarray          # (nx, ny, nz) int8: 2 gas, 1 liquid, 0 solid
    ever_molten: np.ndarray        # (ny, nz) bool, the cross-section envelope
    history: np.ndarray            # rows of (travel, depression depth, melt depth, absorptivity, peak T, max speed)
    x: np.ndarray                  # cell centres along the scan, relative to the beam, m
    z: np.ndarray                  # cell centres below the plate surface, m
    tier: str = TIER
    frames: list | None = None     # snapshots when frame_interval was given


def melt_pool_free_flow(material: Material, power: float, speed: float, beam_diameter: float,
                        absorptivity: float = 0.30, fresnel: float | None = None, preheat: float = 293.0,
                        marangoni: bool = True, evaporation_coefficient: float = 1.0, recoil_coefficient: float = 1.0,
                        dx: float = 5e-6, travel: float | None = None, depth_guess: float | None = None,
                        surface_diffusivity: float = 3e-6,
                        n_rays: int = 48, max_bounces: int = 8, verbose: bool = False,
                        frame_interval: float | None = None) -> FreeFlowResult:
    """Single track with a recoil-driven moving free surface; results are averages over the last half of the travel.

    ``absorptivity`` is the fraction absorbed at each hit; with ``fresnel`` set, that coefficient gives an
    angle-dependent fraction instead (0.2 corresponds to 0.33 at normal incidence). ``evaporation_coefficient`` scales
    the evaporative heat loss and ``recoil_coefficient`` the recoil pressure. ``depth_guess`` sizes the grid; by default
    it is twice the fast-tier depth. ``surface_diffusivity`` is the numerical surface smoothing described in the module
    docstring (fitted, not physical). With ``frame_interval`` (m of travel) the result's ``frames`` holds snapshots
    for animation: travel, surface height, surface temperature, and the centre-plane temperature and cell type.
    """
    _positive(power=power, speed=speed, beam_diameter=beam_diameter, dx=dx)
    if material.name not in vapor.COMPOSITION:
        raise ValueError(f"no vapour-pressure data for {material.name!r}")
    for name in ("viscosity", "surface_tension", "dgamma_dT", "latent_heat"):
        if getattr(material, name) is None:
            raise ValueError(f"material {material.name!r} lacks {name}, needed by the flow solver")
    if not 0.0 < absorptivity <= 1.0:
        raise ValueError(f"absorptivity must be in (0, 1], got {absorptivity!r}")
    lib = _compile("_freeflow_kernel.c")
    if lib is None:
        raise RuntimeError("melt_pool_free_flow needs a C compiler (gcc, cc or clang) to build its time loop")
    dp = ctypes.POINTER(ctypes.c_double)
    lib.freeflow_advance.argtypes = [ctypes.POINTER(_Params)] + [dp] * 7 + [ctypes.POINTER(ctypes.c_byte), dp, dp, ctypes.c_double, dp]
    lib.freeflow_advance.restype = ctypes.c_int

    hot = material.near_melting()
    Tm, rho, mu, gamma = material.melting_point, hot.density, material.viscosity, material.surface_tension
    dg = material.dgamma_dT if marangoni else 0.0
    sigma = beam_diameter / 4.0
    est = melt_pool(material, power, speed, beam_diameter, preheat=preheat)
    depth_e = depth_guess or 2.0 * est.depth
    half_e, len_e = max(est.width / 2.0, 1.5 * sigma), max(est.length, 4.0 * sigma)
    front = 4.0 * sigma + 0.6 * half_e
    back = min(1.5 * len_e + 4.0 * sigma, 14.0 * half_e)
    na = max(int(math.ceil(max(0.35 * depth_e, 20e-6) / dx)), 6)
    nx, ny = int(math.ceil((front + back) / dx)), int(math.ceil((2.2 * half_e + 4.0 * sigma) / dx))
    nz = na + int(math.ceil((1.6 * depth_e + 6.0 * sigma) / dx))
    src_i = nx - int(round(front / dx)) - 1
    T_tab, H_tab, k_tab, C_tab = _tables(material, True, True, 1.0)
    alpha_max = float((k_tab / np.minimum(C_tab, C_tab[np.abs(T_tab - Tm) > MUSHY].min())).max())
    dt_max = min(0.15 * dx * dx / max(alpha_max, mu / rho), 0.4 * math.sqrt(rho * dx ** 3 / (2.0 * math.pi * gamma)))
    Hg = np.linspace(H_tab[0], float(np.interp(30000.0, T_tab, H_tab)), 1 << 20)
    Tg = np.arange(T_tab[0], 30000.5, 1.0)
    Th = np.maximum(Tg, Tm)
    tabs = [np.ascontiguousarray(a, float) for a in (np.interp(Hg, H_tab, T_tab), np.interp(Tg, T_tab, k_tab),
                                                     vapor.vapor_pressure(material.name, Th), vapor.evaporation(material.name, Th)[1])]
    ptr = lambda a: a.ctypes.data_as(dp)
    H_pre = float(np.interp(preheat, T_tab, H_tab))
    lv_m_r = material.latent_heat_vapor * material.molar_mass / 8.314462
    par = _Params(nx, ny, nz, na, src_i, dx, dt_max, mu / rho, rho, dg, gamma, Tm, power, sigma, dx / speed, H_pre,
                  float(np.interp(Tm + 200.0, T_tab, C_tab)), lv_m_r, evaporation_coefficient, recoil_coefficient,
                  absorptivity, fresnel or 0.0, surface_diffusivity, 1, n_rays, max_bounces, 6,
                  Hg.size, Hg[0], Hg[1] - Hg[0], ptr(tabs[0]), Tg.size, Tg[0], 1.0, ptr(tabs[1]), ptr(tabs[2]), ptr(tabs[3]))
    H = np.full((nx, ny, nz), H_pre)
    T = np.empty_like(H)
    u, v, w = np.zeros((nx + 1, ny, nz)), np.zeros((nx, ny + 1, nz)), np.zeros((nx, ny, nz + 1))
    phi, h, qabs = np.zeros((nx, ny, nz)), np.zeros((nx, ny)), np.zeros((nx, ny, nz))
    ct = np.zeros((nx, ny, nz), np.int8); ct[:, :, :na] = 2
    state, out = np.array([0.0, 0.0, 0.0, -1.0, 0.0]), np.zeros(8)
    travel = travel or (back + 6.0 * half_e)
    n_checks = max(int(round(travel / (frame_interval or 4.0 * dx))), 40)
    frames = []
    ever = np.zeros((ny, nz), bool)
    rows, zc = [], (np.arange(nz) - na + 0.5) * dx
    for c in range(1, n_checks + 1):
        if lib.freeflow_advance(ctypes.byref(par), ptr(H), ptr(T), ptr(u), ptr(v), ptr(w), ptr(phi), ptr(h),
                                ct.ctypes.data_as(ctypes.POINTER(ctypes.c_byte)), ptr(qabs), ptr(state),
                                travel / speed * c / n_checks, ptr(out)):
            raise FloatingPointError("the free-surface solver's velocities diverged")
        liquid = ct == 1
        below = np.zeros(nz, bool); below[na:] = True
        molten = liquid | ((ct == 2) & below[None, None, :])
        if c > n_checks // 2:
            ever |= molten.any(axis=0)
        kz = np.where(liquid.any(axis=(0, 1)))[0]
        rows.append((speed * state[0], out[6], (kz[-1] - na + 1) * dx if kz.size else 0.0, out[4] / power, out[5], out[0],
                     out[1], out[2], float(liquid.any(axis=(1, 2)).sum()) * dx))
        if frame_interval:
            top_ = np.argmax(ct != 2, axis=2)
            frames.append(dict(travel=speed * state[0], surface=h.astype(np.float32),
                               surface_temperature=np.take_along_axis(T, top_[:, :, None], axis=2)[:, :, 0].astype(np.float32),
                               T_mid=T[:, 0, :].astype(np.float32), type_mid=ct[:, 0, :].copy()))
        if verbose and c % 10 == 0:
            r = rows[-1]
            print(f"travel {r[0] * 1e6:7.0f} um  depression {r[1] * 1e6:6.1f}  melt depth {r[2] * 1e6:6.1f}  A {r[3]:.2f}  "
                  f"Tpeak {r[4]:6.0f}  vmax {r[5]:5.1f}  steps {int(state[2])}", flush=True)
    hist = np.array(rows)
    late = hist[len(hist) // 2:]
    kz = np.where(ever[:, na:].any(axis=0))[0]
    jy = np.where(ever[:, na:].any(axis=1))[0]
    depth = (kz[-1] + 1) * dx if kz.size else 0.0
    width = 2.0 * (jy[-1] + 1) * dx if jy.size else 0.0
    solid_cols = ~(ct == 1).any(axis=2)
    behind = solid_cols[: max(src_i - int(2.0 * half_e / dx), 1)]
    bead = float(-h[: behind.shape[0]][behind].min()) if behind.any() else 0.0
    top = np.argmax(ct != 2, axis=2)
    Ts = np.take_along_axis(T, top[:, :, None], axis=2)[:, :, 0]
    pool = MeltPool(depth, width, float(late[:, 8].mean()), float(late[:, 4].mean()), tier=TIER)
    return FreeFlowResult(pool, 2.0 * float(ever[:, na:].sum()) * dx * dx, float(late[:, 1].mean()), float(late[:, 1].std()),
                          float(late[:, 1].max()), max(bead, 0.0), float(late[:, 3].mean()), float(late[:, 4].mean()),
                          float(late[:, 5].mean()), float(late[:, 6].mean()), float(late[:, 3].mean()) * power,
                          float(late[:, 7].mean()), float(hist[-1, 0]), float(hist[-1, 0] - late[0, 0]), int(state[2]), dx,
                          h, Ts, T, ct, ever, hist[:, :6], (np.arange(nx) - src_i) * dx, zc, frames=frames or None)

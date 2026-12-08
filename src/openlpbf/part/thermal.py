"""Layer-lumped thermal history of a part on a voxel grid (fast tier).

Each voxel layer stands for ``pitch / layer_thickness`` real layers. When a
voxel layer is added, the laser energy absorbed while scanning those real
layers is released uniformly in it over the scan time; the part then cools for
the dwell (recoating and jumps) before the next voxel layer. Conduction is
solved with a cell-centred finite-volume scheme and backward Euler.

Boundaries: the bottom of the first layer conducts to a build plate held at
``plate_temperature``; up-facing free surfaces lose heat with a combined
coefficient ``h_top``; faces against powder are adiabatic unless ``h_powder``
is set. Properties are constant. There is no latent heat and no melt pool:
this model gives layer-scale heat accumulation, not peak temperatures.
"""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import splu

from ..materials import Material

TIER = "fast/layer-lumped-conduction"


def _pairs(active: np.ndarray):
    """Index pairs of face-adjacent active cells (flattened indices)."""
    idx = np.arange(active.size).reshape(active.shape)
    out = []
    for axis in range(3):
        a = [slice(None)] * 3; b = [slice(None)] * 3
        a[axis], b[axis] = slice(0, -1), slice(1, None)
        both = active[tuple(a)] & active[tuple(b)]
        out.append(np.column_stack([idx[tuple(a)][both], idx[tuple(b)][both]]))
    return np.vstack(out) if out else np.empty((0, 2), dtype=int)


def conduct(T: np.ndarray, active: np.ndarray, pitch: float, material: Material, dt: float, steps: int = 1,
            source: np.ndarray | None = None, plate_temperature: float | None = 353.0,
            ambient: float = 300.0, h_top: float = 0.0, h_powder: float = 0.0) -> np.ndarray:
    """Advance the temperature of the active cells by ``steps`` backward-Euler steps of ``dt``.

    ``source`` is heat input per cell in W. ``plate_temperature=None`` makes
    the bottom adiabatic. Returns a new array; inactive cells are unchanged.
    """
    if dt <= 0 or steps < 1:
        raise ValueError("dt must be positive and steps at least 1")
    k, c = material.conductivity, material.density * material.specific_heat * pitch ** 3
    n = active.size
    flat = active.ravel()
    pairs = _pairs(active)
    g = k * pitch
    i, j = pairs[:, 0], pairs[:, 1]
    diag = np.zeros(n)
    np.add.at(diag, i, g); np.add.at(diag, j, g)
    rhs0 = np.zeros(n)
    if plate_temperature is not None:
        bottom = np.zeros(active.shape, dtype=bool); bottom[:, :, 0] = active[:, :, 0]
        b = bottom.ravel(); diag[b] += 2.0 * g; rhs0[b] += 2.0 * g * plate_temperature
    if h_top > 0.0:
        above = np.zeros(active.shape, dtype=bool); above[:, :, :-1] = active[:, :, 1:]
        top = (active & ~above).ravel(); diag[top] += h_top * pitch ** 2; rhs0[top] += h_top * pitch ** 2 * ambient
    if h_powder > 0.0:
        faces = np.zeros(active.shape)
        for axis in (0, 1):
            for shift in (1, -1):
                nb = np.roll(active, shift, axis=axis)
                edge = [slice(None)] * 3; edge[axis] = 0 if shift == 1 else -1
                nb[tuple(edge)] = False
                faces += active & ~nb
        f = faces.ravel() * h_powder * pitch ** 2; diag += f; rhs0 += f * ambient
    if source is not None:
        rhs0 = rhs0 + source.ravel()
    sel = np.where(flat)[0]
    remap = -np.ones(n, dtype=int); remap[sel] = np.arange(sel.size)
    A = coo_matrix((np.concatenate([-np.full(len(i), g)] * 2), (np.concatenate([remap[i], remap[j]]), np.concatenate([remap[j], remap[i]]))),
                   shape=(sel.size, sel.size)).tocsc() + diags(diag[sel] + c / dt, format="csc")
    lu = splu(A)
    out = T.astype(float).copy()
    t = out.ravel()[sel]
    for _ in range(steps):
        t = lu.solve(c / dt * t + rhs0[sel])
    out.ravel()[sel] = t
    return out


@dataclass
class ThermalResult:
    pitch: float
    times: np.ndarray                 # s, end of each voxel layer's dwell
    interlayer_temperature: np.ndarray  # K, mean of the top voxel layer just before the next layer
    peak_layer_temperature: np.ndarray  # K, mean of the top voxel layer at the end of its scan
    cell_interlayer: np.ndarray       # K per cell: its temperature at the end of its own layer's dwell (nan outside the part)
    final: np.ndarray                 # K per cell at the end of the build
    energy_in: float                  # J absorbed over the build
    probes: dict = field(default_factory=dict)   # (i, j, k) -> list of (time, temperature)
    tier: str = TIER

    def overheated(self, threshold: float) -> np.ndarray:
        """Cells whose interlayer temperature exceeded ``threshold`` (K)."""
        return np.nan_to_num(self.cell_interlayer, nan=-np.inf) > threshold


def simulate_thermal(grid: np.ndarray, pitch: float, material: Material, scan_times, dwell_times, absorbed_power: float,
                     plate_temperature: float | None = 353.0, ambient: float = 300.0, h_top: float = 20.0,
                     h_powder: float = 0.0, substeps: int = 3, probes=()) -> ThermalResult:
    """Layer-by-layer thermal history.

    ``scan_times[k]`` and ``dwell_times[k]`` are the laser-on time and the
    laser-off time (s) belonging to voxel layer ``k``. ``absorbed_power`` is
    absorptivity times laser power (W).
    """
    grid = np.asarray(grid, dtype=bool)
    nz = grid.shape[2]
    scan_times, dwell_times = np.asarray(scan_times, float), np.asarray(dwell_times, float)
    if len(scan_times) != nz or len(dwell_times) != nz:
        raise ValueError(f"scan_times and dwell_times need one entry per voxel layer ({nz})")
    if absorbed_power < 0 or pitch <= 0:
        raise ValueError("absorbed_power must be non-negative and pitch positive")
    start = plate_temperature if plate_temperature is not None else ambient
    T = np.full(grid.shape, float(start))
    cell_inter = np.full(grid.shape, np.nan)
    inter, peak, times = np.full(nz, np.nan), np.full(nz, np.nan), np.zeros(nz)
    hist = {tuple(p): [] for p in probes}
    t, energy = 0.0, 0.0
    kw = dict(plate_temperature=plate_temperature, ambient=ambient, h_top=h_top, h_powder=h_powder)
    for k in range(nz):
        active = np.zeros_like(grid); active[:, :, :k + 1] = grid[:, :, :k + 1]
        new = grid[:, :, k]
        if not new.any():
            t += scan_times[k] + dwell_times[k]; times[k] = t
            continue
        T[:, :, k][new] = start           # new material arrives as powder at the plate (or ambient) temperature
        if scan_times[k] > 0:
            src = np.zeros(grid.shape); src[:, :, k][new] = absorbed_power / new.sum()
            T = conduct(T, active, pitch, material, scan_times[k] / substeps, substeps, src, **kw)
            energy += absorbed_power * scan_times[k]; t += scan_times[k]
        peak[k] = T[:, :, k][new].mean()
        for p in hist:
            if active[p]: hist[p].append((t, float(T[p])))
        if dwell_times[k] > 0:
            T = conduct(T, active, pitch, material, dwell_times[k] / substeps, substeps, None, **kw)
            t += dwell_times[k]
        inter[k] = T[:, :, k][new].mean(); times[k] = t
        cell_inter[:, :, k][new] = T[:, :, k][new]
        for p in hist:
            if active[p]: hist[p].append((t, float(T[p])))
    return ThermalResult(pitch, times, inter, peak, cell_inter, np.where(grid, T, np.nan), energy, hist)

"""Inherent-strain distortion of a part on a voxel grid (fast tier).

Linear elasticity with 8-node hexahedra (one per voxel). The part is built up
voxel layer by voxel layer: each new layer is added stress-free and given an
inherent (eigen) strain, and the structure built so far is re-equilibrated on
the fixed build plate. Displacement increments are summed. Cutting the part
from the plate is modelled by releasing the plate constraint.

The inherent strain is an input. It depends on alloy, parameters and scan
strategy and has to be calibrated, usually against a measured cantilever. The
default is an assumed order of magnitude, not a calibrated value.

Each shear strain is sampled on the line through the element centre along its
out-of-plane axis (a selectively reduced scheme), so that thin sections do not
lock in bending while the element keeps full rank.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import cg, spsolve

from ..materials import Material

TIER = "fast/inherent-strain"
_CORNERS = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]])


@dataclass(frozen=True)
class InherentStrain:
    xx: float = -0.003
    yy: float = -0.003
    zz: float = 0.0
    source: str = "assumed order of magnitude; not calibrated"

    @property
    def vector(self) -> np.ndarray:
        return np.array([self.xx, self.yy, self.zz, 0.0, 0.0, 0.0])


def _elasticity(E, nu):
    lam, mu = E * nu / ((1 + nu) * (1 - 2 * nu)), E / (2 * (1 + nu))
    D = np.zeros((6, 6)); D[:3, :3] = lam; D[np.arange(3), np.arange(3)] += 2 * mu; D[np.arange(3, 6), np.arange(3, 6)] = mu
    return D


def _B(xi, eta, zeta, h):
    s = 2 * _CORNERS - 1
    dN = np.column_stack([s[:, 0] * (1 + s[:, 1] * eta) * (1 + s[:, 2] * zeta), s[:, 1] * (1 + s[:, 0] * xi) * (1 + s[:, 2] * zeta),
                          s[:, 2] * (1 + s[:, 0] * xi) * (1 + s[:, 1] * eta)]) / 8.0 * (2.0 / h)
    B = np.zeros((6, 24))
    for a in range(8):
        dx, dy, dz = dN[a]
        B[0, 3 * a], B[1, 3 * a + 1], B[2, 3 * a + 2] = dx, dy, dz
        B[3, 3 * a], B[3, 3 * a + 1] = dy, dx          # xy
        B[4, 3 * a + 1], B[4, 3 * a + 2] = dz, dy      # yz
        B[5, 3 * a], B[5, 3 * a + 2] = dz, dx          # zx
    return B


def element_matrices(h: float, E: float, nu: float):
    """Stiffness (24 x 24) and the eigenstrain load operator (24 x 6) of a cubic element of edge ``h``."""
    D = _elasticity(E, nu)
    gp = 1.0 / np.sqrt(3.0)
    K, F = np.zeros((24, 24)), np.zeros((24, 6))
    for xi in (-gp, gp):
        for eta in (-gp, gp):
            for zeta in (-gp, gp):
                # each shear strain is sampled on the line through the element centre along its
                # out-of-plane axis: no shear locking in bending, and no zero-energy modes
                B = _B(xi, eta, zeta, h)
                B[3] = _B(0, 0, zeta, h)[3]; B[4] = _B(xi, 0, 0, h)[4]; B[5] = _B(0, eta, 0, h)[5]
                w = (h / 2.0) ** 3
                K += B.T @ D @ B * w; F += B.T @ D * w
    return K, F


def _dofs(grid_shape, elems):
    nx, ny, nz = grid_shape
    node = lambda i, j, k: (i * (ny + 1) + j) * (nz + 1) + k
    n = np.stack([node(elems[:, 0] + c[0], elems[:, 1] + c[1], elems[:, 2] + c[2]) for c in _CORNERS], axis=1)
    return (3 * n[:, :, None] + np.arange(3)[None, None, :]).reshape(len(elems), 24)


def _assemble(grid_shape, elems, K):
    d = _dofs(grid_shape, elems)
    ndof = 3 * (grid_shape[0] + 1) * (grid_shape[1] + 1) * (grid_shape[2] + 1)
    rows, cols = np.repeat(d, 24, axis=1).ravel(), np.tile(d, (1, 24)).ravel()
    return coo_matrix((np.tile(K.ravel(), len(elems)), (rows, cols)), shape=(ndof, ndof)).tocsr(), d


def _solve(A, b):
    if A.shape[0] < 30000:
        return spsolve(A.tocsc(), b)
    m = 1.0 / A.diagonal()
    x, info = cg(A, b, rtol=1e-7, maxiter=20000, M=coo_matrix((m, (np.arange(len(m)), np.arange(len(m))))).tocsr())
    if info != 0:
        raise RuntimeError(f"conjugate-gradient solve did not converge (info={info})")
    return x


def node_grid(grid_shape):
    nx, ny, nz = grid_shape
    return np.stack(np.meshgrid(np.arange(nx + 1), np.arange(ny + 1), np.arange(nz + 1), indexing="ij"), axis=-1).reshape(-1, 3)


def solve_eigenstrain(grid: np.ndarray, pitch: float, E: float, nu: float, strain: np.ndarray, fixed_dofs) -> np.ndarray:
    """Displacement (nodes x 3) of a voxel body under per-element eigenstrain, all elements present at once.

    ``strain`` is (6,) for a uniform eigenstrain or (nx, ny, nz, 6); order xx, yy, zz, xy, yz, zx (engineering shear).
    """
    grid = np.asarray(grid, dtype=bool)
    K, F = element_matrices(pitch, E, nu)
    elems = np.argwhere(grid)
    A, d = _assemble(grid.shape, elems, K)
    eps = np.broadcast_to(strain, grid.shape + (6,))[grid]
    f = np.bincount(d.ravel(), weights=(eps @ F.T).ravel(), minlength=A.shape[0])
    free = np.zeros(A.shape[0], dtype=bool); free[np.unique(d)] = True; free[np.asarray(fixed_dofs, dtype=int)] = False
    u = np.zeros(A.shape[0]); idx = np.where(free)[0]
    u[idx] = _solve(A[idx][:, idx], f[idx])
    return u.reshape(-1, 3)


@dataclass
class DistortionResult:
    pitch: float
    grid_shape: tuple
    displacement: np.ndarray          # nodes x 3, on the plate (m)
    released: np.ndarray | None       # nodes x 3 after cutting from the plate, or None
    active_nodes: np.ndarray          # bool per node
    top_rise: np.ndarray              # per voxel layer: largest upward displacement of its top surface when it was laid (m)
    inherent_strain: InherentStrain
    tier: str = TIER
    elements: np.ndarray | None = None    # (m, 3) voxel indices of the part's elements
    stress: np.ndarray | None = None      # (m, 6) Pa at element centres, on the plate: xx, yy, zz, xy, yz, zx

    def nodes(self) -> np.ndarray:
        """Undeformed node coordinates (m), relative to the grid origin."""
        return node_grid(self.grid_shape) * self.pitch

    def max_displacement(self, released: bool = False) -> float:
        u = self.released if released and self.released is not None else self.displacement
        return float(np.linalg.norm(u[self.active_nodes], axis=1).max())

    def recoater_risk(self, clearance: float) -> np.ndarray:
        """Voxel layers whose top surface rose by more than ``clearance`` (m)."""
        return np.where(self.top_rise > clearance)[0]


def simulate_distortion(grid: np.ndarray, pitch: float, material: Material, inherent_strain: InherentStrain = InherentStrain(),
                        release: str | None = "all", keep_fixed=None) -> DistortionResult:
    """Layer-by-layer inherent-strain build on a fixed plate, then optional release.

    ``release="all"`` cuts the whole part from the plate (rigid-body motion is
    removed by holding three plate nodes in a statically determinate way).
    ``release="partial"`` keeps the plate nodes flagged by ``keep_fixed``
    (bool array over the bottom node layer, shape (nx + 1, ny + 1)) clamped,
    which is how a cantilever's arm is released while its foot stays attached.
    ``release=None`` leaves the part on the plate.
    """
    grid = np.asarray(grid, dtype=bool)
    if not grid[:, :, 0].any():
        raise ValueError("the part does not touch the build plate (no solid in the first voxel layer)")
    if material.youngs_modulus is None:
        raise ValueError(f"{material.name} has no elastic constants")
    nx, ny, nz = grid.shape
    K, F = element_matrices(pitch, material.youngs_modulus, material.poisson_ratio)
    nodes = node_grid(grid.shape)
    ndof = 3 * len(nodes)
    plate_dofs = np.where(np.repeat(nodes[:, 2] == 0, 3))[0]
    fixed = np.zeros(ndof, dtype=bool); fixed[plate_dofs] = True
    U, R = np.zeros(ndof), np.zeros(ndof)
    top_rise = np.zeros(nz)
    fe = F @ inherent_strain.vector
    all_elems = np.argwhere(grid); eid = -np.ones(grid.shape, dtype=int); eid[grid] = np.arange(len(all_elems))
    Bc, eps = _B(0.0, 0.0, 0.0, pitch), np.zeros((len(all_elems), 6))
    for k in range(nz):
        elems = np.argwhere(grid[:, :, :k + 1])
        new = np.argwhere(grid[:, :, k:k + 1]) + np.array([0, 0, k])
        if len(new) == 0:
            continue
        A, d = _assemble(grid.shape, elems, K)
        nd = _dofs(grid.shape, new)
        f = np.bincount(nd.ravel(), weights=np.tile(fe, len(nd)), minlength=ndof)
        act = np.zeros(ndof, dtype=bool); act[np.unique(d)] = True
        idx = np.where(act & ~fixed)[0]
        du = np.zeros(ndof); du[idx] = _solve(A[idx][:, idx], f[idx])
        U += du
        eps[eid[elems[:, 0], elems[:, 1], elems[:, 2]]] += du[d] @ Bc.T      # strain since each element was laid
        R += A @ du - f                      # force the plate exerts on the part (non-zero only at fixed dofs)
        topn = np.unique(nd.reshape(-1, 8, 3)[:, 4:, 2])
        top_rise[k] = max(float(U[topn].max()), 0.0)
    elems = np.argwhere(grid)
    A, d = _assemble(grid.shape, elems, K)
    act = np.zeros(ndof, dtype=bool); act[np.unique(d)] = True
    released = None
    if release is not None:
        hold = np.zeros(ndof, dtype=bool)
        if release == "partial":
            if keep_fixed is None:
                raise ValueError("release='partial' needs keep_fixed")
            kf = np.asarray(keep_fixed, dtype=bool)
            if kf.shape != (nx + 1, ny + 1):
                raise ValueError(f"keep_fixed must have shape {(nx + 1, ny + 1)}")
            hold[np.where(np.repeat((nodes[:, 2] == 0) & kf[nodes[:, 0], nodes[:, 1]], 3))[0]] = True
            if not (hold & act).any():
                raise ValueError("keep_fixed leaves no attached node")
        elif release == "all":
            base = np.where((nodes[:, 2] == 0) & act.reshape(-1, 3)[:, 0])[0]
            p = nodes[base].astype(float)
            a = base[np.argmin(p[:, 0] + p[:, 1])]; b = base[np.argmax(p[:, 0] - 0.001 * p[:, 1])]
            c = base[np.argmax(np.abs((p[:, 0] - nodes[a, 0]) * (nodes[b, 1] - nodes[a, 1]) - (p[:, 1] - nodes[a, 1]) * (nodes[b, 0] - nodes[a, 0])) + 1e-9 * p[:, 1])]
            hold[[3 * a, 3 * a + 1, 3 * a + 2, 3 * b + 1, 3 * b + 2, 3 * c + 2]] = True
        else:
            raise ValueError(f"release must be 'all', 'partial' or None, got {release!r}")
        load = np.where(fixed & ~hold, -R, 0.0)
        idx = np.where(act & ~hold)[0]
        ur = np.zeros(ndof); ur[idx] = _solve(A[idx][:, idx], load[idx])
        released = (U + ur).reshape(-1, 3)
    stress = (eps - inherent_strain.vector) @ _elasticity(material.youngs_modulus, material.poisson_ratio).T
    return DistortionResult(pitch, grid.shape, U.reshape(-1, 3), released, act.reshape(-1, 3)[:, 0], top_rise, inherent_strain,
                            elements=all_elems, stress=stress)

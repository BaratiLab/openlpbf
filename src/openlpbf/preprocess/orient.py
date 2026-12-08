"""Orientation, overhang and support estimates, and voxelization.

The support volume is a geometric estimate: the vertical prism under every
overhanging facet down to the build plate (z = lowest point of the part). It
ignores supports that would land on the part itself and so over-estimates for
parts with internal overhangs.
"""
from __future__ import annotations
from dataclasses import dataclass
import itertools
import math
import numpy as np

from .slicer import _UNITS, slice_polygons_at


@dataclass(frozen=True)
class OverhangReport:
    overhang_area: float      # m^2 of facets steeper than the critical angle (excluding the base)
    support_volume: float     # m^3, vertical-prism estimate
    height: float             # m, build height
    base_area: float          # m^2 of downward facets resting on the plate
    critical_angle_deg: float


def _triangles(mesh, mesh_units):
    v = np.asarray(mesh.vertices, dtype=float) * _UNITS[mesh_units]
    return v[np.asarray(mesh.faces, dtype=int)]


def rotate_mesh(mesh, rx_deg: float = 0.0, ry_deg: float = 0.0, rz_deg: float = 0.0):
    """Copy of the mesh rotated about x, then y, then z (degrees), resting on z = 0."""
    import trimesh
    out = mesh.copy()
    for angle, axis in ((rx_deg, (1, 0, 0)), (ry_deg, (0, 1, 0)), (rz_deg, (0, 0, 1))):
        if angle:
            out.apply_transform(trimesh.transformations.rotation_matrix(math.radians(angle), axis))
    out.apply_translation((0, 0, -out.bounds[0][2]))
    return out


def overhang_report(mesh, critical_angle_deg: float = 45.0, mesh_units: str = "mm") -> OverhangReport:
    """Overhang area and support-volume estimate for a mesh in its current orientation.

    A facet overhangs when its surface makes less than ``critical_angle_deg``
    with the horizontal while facing down. Facets lying on the build plate are
    the base and need no support.
    """
    if not 0.0 < critical_angle_deg < 90.0:
        raise ValueError(f"critical_angle_deg must be between 0 and 90, got {critical_angle_deg!r}")
    tri = _triangles(mesh, mesh_units)
    if len(tri) == 0:
        return OverhangReport(0.0, 0.0, 0.0, 0.0, critical_angle_deg)
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = 0.5 * np.linalg.norm(n, axis=1)
    ok = area > 0
    nz = np.where(ok, n[:, 2] / np.maximum(2.0 * area, 1e-300), 0.0)
    zmin, zmax = tri[:, :, 2].min(), tri[:, :, 2].max()
    tol = 1e-6 * max(zmax - zmin, 1e-9)
    on_plate = (tri[:, :, 2].max(axis=1) <= zmin + tol) & (nz < 0)
    over = (nz < -math.cos(math.radians(critical_angle_deg)) + 1e-12) & ~on_plate
    projected = area * (-nz)
    mean_h = tri[:, :, 2].mean(axis=1) - zmin
    return OverhangReport(float(area[over].sum()), float((projected * mean_h)[over].sum()),
                          float(zmax - zmin), float(area[on_plate].sum()), critical_angle_deg)


def best_orientation(mesh, step_deg: float = 45.0, critical_angle_deg: float = 45.0, mesh_units: str = "mm",
                     height_weight: float = 0.0):
    """Search rotations about x and y for the least support volume.

    Returns ``(rx_deg, ry_deg, report)``. ``height_weight`` (m^2) adds
    ``height_weight * height`` to the cost, to trade support against build height.
    """
    if not 0.0 < step_deg <= 180.0:
        raise ValueError(f"step_deg must be in (0, 180], got {step_deg!r}")
    angles = np.arange(0.0, 360.0, step_deg)
    best = None
    for rx, ry in itertools.product(angles, angles):
        rep = overhang_report(rotate_mesh(mesh, rx, ry), critical_angle_deg, mesh_units)
        cost = rep.support_volume + height_weight * rep.height
        if best is None or cost < best[0] - 1e-15:
            best = (cost, float(rx), float(ry), rep)
    return best[1], best[2], best[3]


def voxelize(mesh, pitch: float, mesh_units: str = "mm"):
    """Boolean occupancy grid of the mesh with cubic voxels of size ``pitch`` (m).

    Returns ``(grid, origin)``: ``grid[i, j, k]`` is True where the voxel
    centre lies inside the solid; ``origin`` is the corner of voxel (0, 0, 0).
    """
    import shapely
    if not pitch > 0:
        raise ValueError(f"pitch must be positive, got {pitch!r}")
    v = np.asarray(mesh.vertices, dtype=float) * _UNITS[mesh_units]
    f = np.asarray(mesh.faces, dtype=int)
    lo, hi = v.min(axis=0), v.max(axis=0)
    n = np.maximum(np.ceil((hi - lo) / pitch - 1e-9).astype(int), 1)
    xs = lo[0] + (np.arange(n[0]) + 0.5) * pitch
    ys = lo[1] + (np.arange(n[1]) + 0.5) * pitch
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    grid = np.zeros(tuple(n), dtype=bool)
    for k in range(n[2]):
        section = slice_polygons_at(v, f, lo[2] + (k + 0.5) * pitch)
        if not section.is_empty:
            grid[:, :, k] = shapely.contains_xy(section, X, Y)
    return grid, lo

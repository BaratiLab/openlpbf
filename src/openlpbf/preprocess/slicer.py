"""Mesh slicing: triangle mesh -> per-layer polygons -> scan vectors."""
from __future__ import annotations
import math
import numpy as np
from shapely.geometry import MultiLineString, Polygon
from shapely.ops import polygonize, unary_union

from .hatch import hatch_islands, hatch_polygon, hatch_stripes
from .scanpath import Layer, ProcessParams, ScanVector

_UNITS = {"m": 1.0, "mm": 1e-3, "um": 1e-6, "in": 0.0254}


def slice_polygons_at(vertices: np.ndarray, faces: np.ndarray, z: float, snap: float = 1e-9):
    """Cross-section of a triangle mesh at height ``z`` as a shapely geometry.

    Solid regions are found with the even-odd rule, so holes and nested shells
    are handled. An open or empty section returns an empty geometry.
    """
    tri = vertices[faces]                                  # (n, 3, 3)
    dz = tri[:, :, 2] - z
    crossing = (dz.min(axis=1) < 0) & (dz.max(axis=1) > 0)
    tri, dz = tri[crossing], dz[crossing]
    segments = []
    for t, d in zip(tri, dz):
        pts = []
        for i, j in ((0, 1), (1, 2), (2, 0)):
            if (d[i] < 0) != (d[j] < 0):
                w = d[i] / (d[i] - d[j])
                pts.append(t[i, :2] + w * (t[j, :2] - t[i, :2]))
        if len(pts) == 2:
            a = tuple(np.round(pts[0] / snap) * snap)
            b = tuple(np.round(pts[1] / snap) * snap)
            if a != b:
                segments.append((a, b))
    if not segments:
        return Polygon()
    faces_2d = list(polygonize(unary_union(MultiLineString(segments))))
    if not faces_2d:
        return Polygon()
    shells = [Polygon(f.exterior) for f in faces_2d]
    solid = []
    for f in faces_2d:
        p = f.representative_point()
        if sum(s.contains(p) for s in shells) % 2 == 1:
            solid.append(f)
    return unary_union(solid) if solid else Polygon()


def _ring_vectors(ring, power, speed):
    coords = list(ring.coords)
    return [ScanVector(tuple(a), tuple(b), power, speed, "contour")
            for a, b in zip(coords, coords[1:]) if a != b]


def layer_from_polygon(index: int, z: float, polygon, params: ProcessParams,
                       beam_diameter: float = 100e-6) -> Layer:
    """Build one layer's contour and hatch vectors from its cross-section."""
    angle = (index * params.rotation_deg) % 360.0
    layer = Layer(index=index, z=z, hatch_angle_deg=angle)
    if polygon is None or polygon.is_empty:
        return layer
    comp = beam_diameter / 2.0 if params.beam_compensation is None else params.beam_compensation
    inner = polygon
    for k in range(params.contours):
        inner = polygon.buffer(-(comp + k * params.hatch_spacing))
        parts = [inner] if inner.geom_type == "Polygon" else list(getattr(inner, "geoms", []))
        for part in parts:
            if part.is_empty:
                continue
            layer.vectors += _ring_vectors(part.exterior, params.power, params.speed)
            for hole in part.interiors:
                layer.vectors += _ring_vectors(hole, params.power, params.speed)
    region = polygon.buffer(-comp) if params.contours == 0 else inner
    if params.strategy == "stripes":
        lines = hatch_stripes(region, params.hatch_spacing, angle, params.stripe_width)
    elif params.strategy == "islands":
        lines = hatch_islands(region, params.hatch_spacing, angle, params.island_size)
    else:
        lines = hatch_polygon(region, params.hatch_spacing, angle)
    for line in lines:
        layer.vectors.append(ScanVector(tuple(line.coords[0]), tuple(line.coords[-1]),
                                        params.power, params.speed, "hatch"))
    return layer


def slice_mesh(mesh, params: ProcessParams, beam_diameter: float = 100e-6,
               mesh_units: str = "mm") -> list[Layer]:
    """Slice a mesh (anything with ``.vertices`` and ``.faces``) into layers.

    Layer ``i`` is sectioned at its mid-height and hatched at
    ``i * rotation_deg``. Coordinates are converted from ``mesh_units`` to m.
    """
    if mesh_units not in _UNITS:
        raise ValueError(f"mesh_units must be one of {sorted(_UNITS)}, got {mesh_units!r}")
    vertices = np.asarray(mesh.vertices, dtype=float) * _UNITS[mesh_units]
    faces = np.asarray(mesh.faces, dtype=int)
    if len(vertices) == 0 or len(faces) == 0:
        return []
    zmin, zmax = vertices[:, 2].min(), vertices[:, 2].max()
    t = params.layer_thickness
    n = max(1, math.ceil((zmax - zmin) / t - 1e-9))
    layers = []
    for i in range(n):
        section = slice_polygons_at(vertices, faces, zmin + (i + 0.5) * t)
        layers.append(layer_from_polygon(i, zmin + (i + 1) * t, section, params, beam_diameter))
    return layers

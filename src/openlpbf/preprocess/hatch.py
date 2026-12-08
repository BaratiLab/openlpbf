"""Hatch generation: parallel, alternating scan lines clipped to a polygon."""
from __future__ import annotations
import numpy as np
from shapely import affinity
from shapely.geometry import LineString

from .scanpath import _positive


def _segments(geom):
    if geom.is_empty:
        return []
    if geom.geom_type == "LineString":
        return [geom]
    return [g for g in getattr(geom, "geoms", []) if g.geom_type == "LineString" and g.length > 0]


def hatch_polygon(polygon, spacing: float, angle_deg: float = 0.0) -> list[LineString]:
    """Return hatch lines covering ``polygon`` (Polygon or MultiPolygon).

    Lines are ``spacing`` apart, run at ``angle_deg`` from +x, and alternate
    direction from one line to the next (meander).
    """
    _positive(spacing=spacing)
    if polygon is None or polygon.is_empty:
        return []
    rotated = affinity.rotate(polygon, -angle_deg, origin=(0.0, 0.0))
    xmin, ymin, xmax, ymax = rotated.bounds
    pad = spacing
    lines: list[LineString] = []
    forward = True
    for y in np.arange(ymin + spacing / 2.0, ymax, spacing):
        cut = rotated.intersection(LineString([(xmin - pad, y), (xmax + pad, y)]))
        row = sorted(_segments(cut), key=lambda s: min(s.coords[0][0], s.coords[-1][0]))
        if not row:
            continue
        if not forward:
            row = row[::-1]
        for seg in row:
            (x0, y0), (x1, y1) = seg.coords[0], seg.coords[-1]
            if (x0 > x1) == forward:
                (x0, y0), (x1, y1) = (x1, y1), (x0, y0)
            lines.append(LineString([(x0, y0), (x1, y1)]))
        forward = not forward
    return [affinity.rotate(line, angle_deg, origin=(0.0, 0.0)) for line in lines]

"""3D models of results as meshes (trimesh), for export to GLB, PLY or STL and for the web viewer."""
from __future__ import annotations
import numpy as np


def _colors(values, vmin, vmax, cmap):
    import matplotlib
    c = matplotlib.colormaps[cmap]((np.asarray(values, float) - vmin) / max(vmax - vmin, 1e-30))
    return (np.clip(c, 0, 1) * 255).astype(np.uint8)


def voxel_mesh(grid: np.ndarray, values: np.ndarray | None = None, pitch: float = 1.0, origin=(0.0, 0.0, 0.0),
               cmap: str = "inferno", vmin: float | None = None, vmax: float | None = None, displacement=None,
               scale: float = 1.0):
    """Outer skin of a voxel model, coloured by ``values`` (same shape as ``grid``).

    ``displacement`` (nodes x 3, nodes ordered as an (nx+1, ny+1, nz+1) grid)
    moves the corners, multiplied by ``scale``, to show a distorted part.
    """
    import trimesh
    grid = np.asarray(grid, bool)
    nx, ny, nz = grid.shape
    pad = np.pad(grid, 1)
    node = lambda i, j, k: (i * (ny + 1) + j) * (nz + 1) + k
    faces, cells = [], []
    # for each direction: the voxels whose neighbour that way is empty, and the four corners of that face (outward winding)
    quads = {(1, 0, 0): [(1, 0, 0), (1, 1, 0), (1, 1, 1), (1, 0, 1)], (-1, 0, 0): [(0, 0, 0), (0, 0, 1), (0, 1, 1), (0, 1, 0)],
             (0, 1, 0): [(0, 1, 0), (0, 1, 1), (1, 1, 1), (1, 1, 0)], (0, -1, 0): [(0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1)],
             (0, 0, 1): [(0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)], (0, 0, -1): [(0, 0, 0), (0, 1, 0), (1, 1, 0), (1, 0, 0)]}
    for (a, b, c), corners in quads.items():
        exposed = grid & ~pad[1 + a:nx + 1 + a, 1 + b:ny + 1 + b, 1 + c:nz + 1 + c]
        idx = np.argwhere(exposed)
        if not len(idx):
            continue
        q = np.stack([node(idx[:, 0] + ci, idx[:, 1] + cj, idx[:, 2] + ck) for ci, cj, ck in corners], axis=1)
        faces += [q[:, [0, 1, 2]], q[:, [0, 2, 3]]]
        cells += [idx, idx]
    faces, cells = np.vstack(faces), np.vstack(cells)
    ii, jj, kk = np.meshgrid(np.arange(nx + 1), np.arange(ny + 1), np.arange(nz + 1), indexing="ij")
    verts = np.asarray(origin, float) + np.column_stack([ii.ravel(), jj.ravel(), kk.ravel()]) * pitch
    if displacement is not None:
        verts = verts + scale * np.asarray(displacement, float)
    mesh = trimesh.Trimesh(verts, faces, process=False)
    if values is not None:
        v = np.asarray(values, float)[cells[:, 0], cells[:, 1], cells[:, 2]]
        lo = np.nanmin(v) if vmin is None else vmin
        hi = np.nanmax(v) if vmax is None else vmax
        mesh.visual.face_colors = _colors(np.nan_to_num(v, nan=lo), lo, hi, cmap)
    mesh.remove_unreferenced_vertices()
    return mesh


def isosurface(field: np.ndarray, level: float, spacing: float, origin=(0.0, 0.0, 0.0), color=(255, 140, 60, 255),
               mirror_axis: int | None = None):
    """Surface where ``field`` crosses ``level`` (marching cubes). ``mirror_axis`` adds the mirror image across that axis's zero plane."""
    import trimesh
    from skimage.measure import marching_cubes
    f = np.pad(np.asarray(field, float), 1, mode="constant", constant_values=float(np.min(field)) - 1.0)
    if not (f.min() < level < f.max()):
        return None
    v, faces, _, _ = marching_cubes(f, level)
    v = (v - 1.0 + 0.5) * spacing + np.asarray(origin, float)
    mesh = trimesh.Trimesh(v, faces, process=False)
    if mesh.volume < 0:
        mesh.invert()
    if mirror_axis is not None:
        m = mesh.copy(); m.vertices[:, mirror_axis] *= -1.0; m.invert()
        mesh = trimesh.util.concatenate([mesh, m])
    mesh.visual.face_colors = np.tile(np.array(color, np.uint8), (len(mesh.faces), 1))
    return mesh


def pore_spheres(pores: np.ndarray, magnify: float = 1.0, max_count: int = 4000, seed: int = 0,
                 colors=((80, 150, 255, 255), (255, 80, 80, 255), (255, 200, 60, 255))):
    """Pores as small spheres (blue lack of fusion, red keyhole, yellow spatter), diameters times ``magnify``."""
    import trimesh
    pores = np.asarray(pores, float)
    if len(pores) > max_count:
        pores = pores[np.random.default_rng(seed).choice(len(pores), max_count, replace=False)]
    unit = trimesh.creation.icosphere(subdivisions=1, radius=0.5)
    parts = []
    for x, y, z, d, kind in pores:
        s = unit.copy(); s.apply_scale(d * magnify); s.apply_translation((x, y, z))
        s.visual.face_colors = np.tile(np.array(colors[int(kind)], np.uint8), (len(s.faces), 1))
        parts.append(s)
    return trimesh.util.concatenate(parts) if parts else None

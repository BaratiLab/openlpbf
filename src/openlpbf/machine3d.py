"""3D model of the machine as a list of simple solids.

Coordinates in m: x across the machine width (recoating axis), y front
(negative) to back, z up from the floor. Each part records whether its size
is ``published`` (from the vendor data sheet) or ``estimated`` (a plausible
dimension chosen to fit inside the published envelope; not a vendor drawing).
"""
from __future__ import annotations
from dataclasses import asdict, dataclass
import json

from .machine import Machine, get_machine


@dataclass(frozen=True)
class Solid:
    name: str
    tag: str                     # role used by viewers and animations
    shape: str                   # "box" (size = sx, sy, sz) or "cylinder" (size = radius, radius, height; axis z)
    size: tuple[float, float, float]
    centre: tuple[float, float, float]
    colour: str
    opacity: float = 1.0
    basis: str = "estimated"     # "published" or "estimated"


# Published EOS M 290 data (system data sheet): outer dimensions W x D x H.
M290_OUTER = (2.500, 1.300, 2.190)
WORK_PLANE = 1.000               # estimated height of the build plane above the floor
CHAMBER_X = (-0.900, 0.100)      # estimated process-chamber interior
CHAMBER_Y = (-0.420, 0.180)
CHAMBER_H = 0.500
BUILD_X = -0.460                 # centre of the build platform along x
WELL_Y = -0.120                  # centre of the three wells along y
DISPENSER_X = -0.110
COLLECTOR_X = -0.750
DISPENSER_DEPTH = 0.500
COLLECTOR_W = 0.100
RECOATER_PARK_X = 0.060
RECOATER_END_X = -0.720
SCANNER_Z = 1.620                # estimated height of the scan mirrors


def machine_solids(machine: Machine | str = "eos_m290") -> list[Solid]:
    """Solids making up the machine, with the build platform at its top position."""
    m = get_machine(machine) if isinstance(machine, str) else machine
    bx, by, bz = m.build_volume
    W, D, H = M290_OUTER
    zp = WORK_PLANE
    cx0, cx1 = CHAMBER_X
    cy0, cy1 = CHAMBER_Y
    ccx, ccy = 0.5 * (cx0 + cx1), 0.5 * (cy0 + cy1)
    s: list[Solid] = []
    add = lambda *a, **k: s.append(Solid(*a, **k))
    # housing
    add("Housing, 2500 x 1300 x 2190 mm", "housing", "box", (W, D, H), (0, 0, H / 2), "#aeb6bf", 0.10, "published")
    add("Base frame", "frame", "box", (W - 0.04, D - 0.04, 0.12), (0, 0, 0.06), "#3b424a", 1.0)
    add("Electrical and filter cabinet", "cabinet", "box", (1.05, D - 0.06, H - 0.20), (0.70, 0, 0.12 + (H - 0.20) / 2), "#8b949e", 0.22)
    add("Recirculating filter unit", "filter", "box", (0.45, 0.45, 0.90), (0.85, 0.30, 0.60), "#5f6b76", 0.9)
    add("Laser source, 400 W Yb fibre", "laser_source", "box", (0.45, 0.35, 0.20), (0.75, -0.25, 1.75), "#7a4b3a", 0.95, "published")
    add("Operator screen", "screen", "box", (0.34, 0.03, 0.26), (0.55, -D / 2 - 0.005, 1.50), "#1c2733", 1.0)
    add("Chamber door with window", "door", "box", (cx1 - cx0 + 0.10, 0.02, CHAMBER_H + 0.10), (ccx, -D / 2 + 0.01, zp + CHAMBER_H / 2), "#9fc3dd", 0.16)
    # process chamber
    add("Process chamber", "chamber", "box", (cx1 - cx0, cy1 - cy0, CHAMBER_H), (ccx, ccy, zp + CHAMBER_H / 2), "#dfe6ec", 0.07)
    add("Chamber floor", "floor", "box", (cx1 - cx0, cy1 - cy0, 0.012), (ccx, ccy, zp - 0.006), "#77818b", 0.35)
    # wells below the work plane
    add("Build cylinder, 250 x 250 x 325 mm", "build_well", "box", (bx + 0.012, by + 0.012, bz), (BUILD_X, WELL_Y, zp - bz / 2), "#b9c2cb", 0.16, "published")
    add("Dispenser cylinder", "dispenser_well", "box", (bx + 0.012, by + 0.012, DISPENSER_DEPTH), (DISPENSER_X, WELL_Y, zp - DISPENSER_DEPTH / 2), "#b9c2cb", 0.16)
    add("Collector bin", "collector_well", "box", (COLLECTOR_W + 0.012, by + 0.012, DISPENSER_DEPTH), (COLLECTOR_X, WELL_Y, zp - DISPENSER_DEPTH / 2), "#b9c2cb", 0.16)
    add("Build platform", "build_piston", "box", (bx, by, 0.036), (BUILD_X, WELL_Y, zp - 0.018), "#39424c", 1.0, "published")
    add("Build drive", "build_rod", "cylinder", (0.025, 0.025, 0.55), (BUILD_X, WELL_Y, zp - 0.036 - 0.275), "#69727c", 1.0)
    add("Dispenser piston", "dispenser_piston", "box", (bx, by, 0.030), (DISPENSER_X, WELL_Y, zp - 0.42), "#39424c", 1.0)
    add("Dispenser drive", "dispenser_rod", "cylinder", (0.025, 0.025, 0.40), (DISPENSER_X, WELL_Y, zp - 0.435 - 0.20), "#69727c", 1.0)
    add("Powder supply", "dispenser_powder", "box", (bx, by, 0.405), (DISPENSER_X, WELL_Y, zp - 0.2025), "#c9b48f", 1.0)
    add("Collected powder", "collector_powder", "box", (COLLECTOR_W, by, 0.02), (COLLECTOR_X, WELL_Y, zp - DISPENSER_DEPTH + 0.01), "#c9b48f", 1.0)
    # recoater
    add("Recoater carriage", "recoater", "box", (0.060, by + 0.10, 0.050), (RECOATER_PARK_X, WELL_Y, zp + 0.045), "#20262d", 1.0)
    add("Recoater blade", "recoater", "box", (0.006, by + 0.02, 0.020), (RECOATER_PARK_X, WELL_Y, zp + 0.010), "#11151a", 1.0)
    add("Recoater rail", "rail", "box", (cx1 - cx0 - 0.04, 0.02, 0.02), (ccx, cy1 - 0.03, zp + 0.06), "#59626c", 1.0)
    # optics
    add("Scanner", "scanner", "box", (0.22, 0.22, 0.20), (BUILD_X, WELL_Y, SCANNER_Z + 0.06), "#2c3540", 1.0)
    add("F-theta lens", "lens", "cylinder", (0.075, 0.075, 0.07), (BUILD_X, WELL_Y, zp + CHAMBER_H + 0.035), "#4a6c8c", 0.9, "published")
    add("Beam delivery", "fibre", "box", (0.95, 0.03, 0.03), (BUILD_X + 0.11 + 0.475, WELL_Y, SCANNER_Z + 0.12), "#7a4b3a", 0.9)
    # shielding gas
    add("Gas inlet, lower", "gas_in", "box", (0.34, 0.03, 0.045), (BUILD_X, cy1 - 0.015, zp + 0.045), "#3f7fb8", 1.0)
    add("Gas inlet, upper", "gas_in", "box", (0.34, 0.03, 0.035), (BUILD_X, cy1 - 0.015, zp + 0.34), "#3f7fb8", 1.0)
    add("Gas outlet", "gas_out", "box", (0.34, 0.03, 0.07), (BUILD_X, cy0 + 0.015, zp + 0.055), "#2b5c88", 1.0)
    return s


def model_dict(machine: Machine | str = "eos_m290") -> dict:
    """Everything a viewer needs: solids, key coordinates and their sources."""
    m = get_machine(machine) if isinstance(machine, str) else machine
    return dict(
        machine=m.name, outer=M290_OUTER, build_volume=m.build_volume, work_plane=WORK_PLANE,
        build_centre=(BUILD_X, WELL_Y), dispenser_centre=(DISPENSER_X, WELL_Y), collector_centre=(COLLECTOR_X, WELL_Y),
        recoater_park_x=RECOATER_PARK_X, recoater_end_x=RECOATER_END_X, scanner_z=SCANNER_Z,
        chamber=dict(x=CHAMBER_X, y=CHAMBER_Y, height=CHAMBER_H),
        beam_diameter=m.beam_diameter, max_power=m.max_power, max_scan_speed=m.max_scan_speed,
        published=["outer dimensions 2500 x 1300 x 2190 mm", "build volume 250 x 250 x 325 mm (height includes the build plate)",
                   "400 W Yb fibre laser", "F-theta lens, high-speed scanner", "focus diameter 100 um", "scan speed up to 7 m/s"],
        estimated=["work-plane height", "process-chamber size and position", "dispenser and collector sizes",
                   "which side the dispenser is on and the recoating direction", "gas inlet and outlet positions and flow direction",
                   "scanner height", "cabinet, filter and laser-source positions"],
        solids=[asdict(x) for x in machine_solids(m)])


def to_trimesh_scene(machine: Machine | str = "eos_m290"):
    """The model as a ``trimesh.Scene`` (for GLB, STL or OBJ export)."""
    import numpy as np
    import trimesh
    scene = trimesh.Scene()
    for i, p in enumerate(machine_solids(machine)):
        if p.shape == "box":
            mesh = trimesh.creation.box(extents=p.size)
        else:
            mesh = trimesh.creation.cylinder(radius=p.size[0], height=p.size[2], sections=40)
        mesh.apply_translation(p.centre)
        rgb = [int(p.colour[j:j + 2], 16) for j in (1, 3, 5)]
        mesh.visual.face_colors = np.array(rgb + [int(round(255 * p.opacity))], dtype=np.uint8)
        scene.add_geometry(mesh, node_name=f"{i:02d} {p.name}", geom_name=f"{i:02d} {p.name}")
    return scene


def export(path: str, machine: Machine | str = "eos_m290") -> str:
    """Write the model to ``path``; the format follows the extension (.glb, .stl, .obj, .json)."""
    if str(path).endswith(".json"):
        with open(path, "w") as fh:
            json.dump(model_dict(machine), fh, indent=1)
    else:
        to_trimesh_scene(machine).export(path)
    return str(path)

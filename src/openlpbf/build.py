"""Build object: runs the layer loop and writes the build record."""
from __future__ import annotations
from dataclasses import asdict, dataclass, field
import json
import math

from .defects import DefectReport, Thresholds, classify
from .machine import Machine, get_machine
from .materials import Material, get_material
from .meltpool.analytical import MeltPool
from .meltpool.keyhole import melt_pool
from .preprocess.scanpath import Layer, ProcessParams
from .preprocess.slicer import slice_mesh


VALIDATION_STATUS = {
    "melt_pool": "absorptivity fitted on MeltpoolNet conduction-mode rows (median depth error 12-20 %); keyhole depth not validated",
    "defects": "lack-of-fusion criterion from the literature; keyhole boundary not validated",
    "thermal": "checked against exact solutions; not compared with measurements; voxel-size dependent",
    "distortion": "checked against exact solutions; inherent strain is an assumed default, not calibrated",
    "spatter": "flight checked against exact trajectories; ejection statistics assumed, not calibrated",
}


@dataclass
class BuildRecord:
    machine: str
    material: str
    params: dict
    n_layers: int
    height: float            # m
    scan_length: float       # m
    scan_time: float         # s, laser-on plus jumps
    recoat_time: float       # s
    build_time: float        # s
    melt_pool: dict
    defects: dict
    absorptivity: float
    calibration_source: str
    tiers: dict = field(default_factory=dict)
    layers: list = field(default_factory=list)

    def to_json(self, path=None) -> str:
        """Serialize to JSON; non-finite numbers become null."""
        def clean(v):
            if isinstance(v, dict):
                return {k: clean(x) for k, x in v.items()}
            if isinstance(v, (list, tuple)):
                return [clean(x) for x in v]
            if isinstance(v, float) and not math.isfinite(v):
                return None
            return v
        text = json.dumps(clean(asdict(self)), indent=2)
        if path is not None:
            with open(path, "w") as fh:
                fh.write(text)
        return text


class Build:
    """One build: a machine, a material, process parameters and a set of layers."""

    def __init__(self, machine: Machine | str, material: Material | str, params: ProcessParams,
                 absorptivity: float | None = None, calibration_source: str | None = None,
                 thresholds: Thresholds = Thresholds(), meltpool_model: str = "keyhole"):
        self.machine = get_machine(machine) if isinstance(machine, str) else machine
        self.material = get_material(material) if isinstance(material, str) else material
        self.params = params
        if params.power > self.machine.max_power:
            raise ValueError(f"power {params.power} W exceeds {self.machine.name} maximum "
                             f"{self.machine.max_power} W")
        if params.speed > self.machine.max_scan_speed:
            raise ValueError(f"speed {params.speed} m/s exceeds {self.machine.name} maximum "
                             f"{self.machine.max_scan_speed} m/s")
        hot = self.material.near_melting()
        self.absorptivity = hot.absorptivity if absorptivity is None else absorptivity
        default_source = (hot.hot_absorptivity_source if hot.hot_absorptivity is not None and hot.table
                          else f"uncalibrated material default ({self.material.source})")
        self.calibration_source = calibration_source or (
            default_source if absorptivity is None else "user-supplied")
        self.meltpool_model = meltpool_model
        self.thresholds = thresholds
        self.layers: list[Layer] = []
        self.mesh = None

    def from_mesh(self, mesh, mesh_units: str = "mm") -> "Build":
        self.layers = slice_mesh(mesh, self.params, self.machine.beam_diameter, mesh_units)
        self.mesh, self.mesh_units = mesh, mesh_units
        return self

    def _voxels(self, pitch: float):
        from .preprocess.orient import voxelize
        if getattr(self, "mesh", None) is None:
            raise ValueError("part-scale models need a mesh: call from_mesh() first")
        return voxelize(self.mesh, pitch, self.mesh_units)

    def thermal(self, pitch: float = 1e-3, plate_temperature: float = 353.0, h_top: float = 20.0, **kwargs):
        """Layer-lumped thermal history on a voxel grid of size ``pitch`` (see ``openlpbf.part.thermal``).

        Scan and dwell times per voxel layer come from the sliced layers and the
        machine's recoat time. Properties are taken midway between the plate
        temperature and the melting point.
        """
        import numpy as np
        from .part.thermal import simulate_thermal
        grid, _ = self._voxels(pitch)
        per = max(int(round(pitch / self.params.layer_thickness)), 1)
        scan, dwell = np.zeros(grid.shape[2]), np.zeros(grid.shape[2])
        for layer in self.layers:
            k = min(layer.index // per, grid.shape[2] - 1)
            scan[k] += sum(v.length / v.speed for v in layer.vectors)
            dwell[k] += layer.jump_length / self.machine.jump_speed + self.machine.recoat_time
        material = self.material.at(0.5 * (plate_temperature + self.material.melting_point))
        return simulate_thermal(grid, pitch, material, scan, dwell, self.absorptivity * self.params.power,
                                plate_temperature=plate_temperature, h_top=h_top, **kwargs)

    def distortion(self, pitch: float = 1e-3, inherent_strain=None, release: str | None = "all", keep_fixed=None):
        """Inherent-strain distortion on a voxel grid of size ``pitch`` (see ``openlpbf.part.mechanics``)."""
        from .part.mechanics import InherentStrain, simulate_distortion
        grid, _ = self._voxels(pitch)
        return simulate_distortion(grid, pitch, self.material, inherent_strain or InherentStrain(), release, keep_fixed)

    def spatter(self, model=None, flow=None, oversize_diameter: float | None = None, plate_center=None,
                cell: float = 0.5e-3, seed: int = 0, max_layers: int | None = None):
        """Fast-tier spatter for the build: ejection, flight in the gas flow, and landings on the next layer.

        ``flow`` defaults to the machine preset's gas profile. A landed
        particle wider than ``oversize_diameter`` (default: the melt-pool
        depth) on the area of the following layer counts as a flaw site. The
        plate is centred on ``plate_center`` (default: the centre of the scan
        paths). Returns a ``SpatterBuildResult``.
        """
        from .chamber import gas_profile
        from .spatter import SpatterModel, simulate_build_spatter
        if not self.layers:
            raise ValueError("no layers: call from_mesh() or from_layers() first")
        pts = [q for layer in self.layers for v in layer.vectors for q in (v.start, v.end)]
        lo, hi = map(min, zip(*pts)), map(max, zip(*pts))
        cx, cy = plate_center or tuple(0.5 * (a + b) for a, b in zip(lo, hi))
        bx, by = self.machine.build_volume[0] / 2.0, self.machine.build_volume[1] / 2.0
        bounds = (cx - bx, cx + bx, cy - by, cy + by)
        if flow is None:
            flow = gas_profile(self.machine)
        pool = self.melt_pool()
        return simulate_build_spatter(self.layers, _Shifted(flow, cx, cy), self.material.density, pool.keyhole_number,
                                      oversize_diameter or pool.depth, bounds, model or SpatterModel(), cell, seed,
                                      max_layers)

    def full_record(self, pitch: float = 1e-3, overheat_threshold: float = 600.0, recoater_clearance: float | None = None,
                    seed: int = 0, spatter_layers: int | None = 20) -> dict:
        """Run every fast tier on this build and return one record, with the validation status of each model.

        Needs a build made with ``from_mesh``. ``recoater_clearance`` defaults
        to the layer thickness. Spatter is simulated on the first
        ``spatter_layers`` layers (None for all).
        """
        import numpy as np
        record = asdict(self.run())
        thermal = self.thermal(pitch=pitch)
        dist = self.distortion(pitch=pitch)
        clearance = recoater_clearance or self.params.layer_thickness
        spat = self.spatter(seed=seed, max_layers=spatter_layers)
        grid = self._voxels(pitch)[0]
        record["part"] = {"voxel_pitch": pitch, "solid_volume": float(grid.sum() * pitch ** 3)}
        record["thermal"] = {
            "max_interlayer_temperature": float(np.nanmax(thermal.interlayer_temperature)),
            "overheat_threshold": overheat_threshold,
            "overheated_volume_fraction": float(thermal.overheated(overheat_threshold).sum() / max(grid.sum(), 1)),
            "absorbed_energy": thermal.energy_in}
        record["distortion"] = {
            "max_on_plate": dist.max_displacement(), "max_after_release": dist.max_displacement(released=True),
            "inherent_strain": asdict(dist.inherent_strain), "recoater_clearance": clearance,
            "voxel_layers_at_recoater_risk": int(len(dist.recoater_risk(clearance)))}
        record["spatter"] = {
            "layers_simulated": len(spat.per_layer), "ejected_per_layer": spat.ejected / max(len(spat.per_layer), 1),
            "fraction_on_plate": spat.fraction_on_plate, "fraction_on_part": spat.fraction_on_part,
            "oversize_diameter": spat.oversize_diameter, "flaw_sites": int(len(spat.sites)),
            "model": spat.model_source, "gas_flow": spat.flow_tier}
        record["tiers"].update({"thermal": thermal.tier, "distortion": dist.tier, "spatter": spat.tier})
        record["validation_status"] = dict(VALIDATION_STATUS)
        if self.material.name == "IN718":
            record["validation_status"]["melt_pool"] = "absorptivity not calibrated for this alloy (handbook default)"
        return record

    def pore_map(self, pitch: float = 1e-3, thermal=None, spatter=None, **kwargs):
        """Expected porosity per voxel and a random draw of pores (see ``openlpbf.pores.pore_map``).

        Runs the thermal model at ``pitch`` unless a ``ThermalResult`` is given
        (pass ``thermal=False`` to use the plate temperature everywhere).
        """
        from .pores import pore_map
        if thermal is None:
            thermal = self.thermal(pitch=pitch)
        return pore_map(self, pitch, thermal or None, spatter, **kwargs)

    def from_layers(self, layers: list[Layer]) -> "Build":
        self.layers = list(layers)
        return self

    def melt_pool(self) -> MeltPool:
        p = self.params
        return melt_pool(self.material, p.power, p.speed, self.machine.beam_diameter,
                         self.absorptivity, model=self.meltpool_model)

    def defect_report(self) -> DefectReport:
        p = self.params
        return classify(self.material.near_melting(), self.melt_pool(), p.power, p.speed, self.machine.beam_diameter,
                        p.hatch_spacing, p.layer_thickness, self.thresholds, self.absorptivity)

    def run(self) -> BuildRecord:
        if not self.layers:
            raise ValueError("no layers: call from_mesh() or from_layers() first")
        pool, report = self.melt_pool(), self.defect_report()
        scan_length = sum(layer.scan_length for layer in self.layers)
        scan_time = sum(layer.scan_time(self.machine.jump_speed) for layer in self.layers)
        recoat = len(self.layers) * self.machine.recoat_time
        return BuildRecord(
            machine=self.machine.name, material=self.material.name, params=asdict(self.params),
            n_layers=len(self.layers), height=len(self.layers) * self.params.layer_thickness,
            scan_length=scan_length, scan_time=scan_time, recoat_time=recoat,
            build_time=scan_time + recoat, melt_pool=asdict(pool), defects=asdict(report),
            absorptivity=self.absorptivity, calibration_source=self.calibration_source,
            tiers={"melt_pool": pool.tier, "defects": report.tier, "thresholds": self.thresholds.source},
            layers=[{"index": l.index, "z": l.z, "hatch_angle_deg": l.hatch_angle_deg,
                     "n_vectors": len(l.vectors), "scan_length": l.scan_length} for l in self.layers],
        )


class _Shifted:
    """A flow field seen from coordinates whose plate centre is at (cx, cy)."""

    def __init__(self, flow, cx, cy):
        self.flow, self.offset = flow, (cx, cy, 0.0)
        self.gas, self.tier = getattr(flow, "gas", None), getattr(flow, "tier", "unknown")

    def velocity(self, points):
        import numpy as np
        return self.flow.velocity(np.asarray(points, float) - self.offset)

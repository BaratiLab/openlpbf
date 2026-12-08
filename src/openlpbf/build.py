"""Build object: runs the layer loop and writes the build record."""
from __future__ import annotations
from dataclasses import asdict, dataclass, field
import json
import math

from .defects import DefectReport, Thresholds, classify
from .machine import Machine, get_machine
from .materials import Material, get_material
from .meltpool.analytical import MeltPool, eagar_tsai
from .preprocess.scanpath import Layer, ProcessParams
from .preprocess.slicer import slice_mesh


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
                 thresholds: Thresholds = Thresholds()):
        self.machine = get_machine(machine) if isinstance(machine, str) else machine
        self.material = get_material(material) if isinstance(material, str) else material
        self.params = params
        if params.power > self.machine.max_power:
            raise ValueError(f"power {params.power} W exceeds {self.machine.name} maximum "
                             f"{self.machine.max_power} W")
        if params.speed > self.machine.max_scan_speed:
            raise ValueError(f"speed {params.speed} m/s exceeds {self.machine.name} maximum "
                             f"{self.machine.max_scan_speed} m/s")
        self.absorptivity = self.material.absorptivity if absorptivity is None else absorptivity
        self.calibration_source = calibration_source or (
            f"material default ({self.material.source})" if absorptivity is None else "user-supplied")
        self.thresholds = thresholds
        self.layers: list[Layer] = []

    def from_mesh(self, mesh, mesh_units: str = "mm") -> "Build":
        self.layers = slice_mesh(mesh, self.params, self.machine.beam_diameter, mesh_units)
        return self

    def from_layers(self, layers: list[Layer]) -> "Build":
        self.layers = list(layers)
        return self

    def melt_pool(self) -> MeltPool:
        p = self.params
        return eagar_tsai(self.material, p.power, p.speed, self.machine.beam_diameter, self.absorptivity)

    def defect_report(self) -> DefectReport:
        p = self.params
        return classify(self.material, self.melt_pool(), p.power, p.speed, self.machine.beam_diameter,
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

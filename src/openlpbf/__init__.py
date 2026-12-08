"""OpenLPBF: open-source simulation of laser powder bed fusion.

All quantities inside the package are SI (m, s, W, K, kg) unless a name says
otherwise. Every result object carries a ``tier`` field naming the model
fidelity that produced it.
"""
from .materials import Material, get_material, list_materials
from .machine import Machine, get_machine, list_machines
from .preprocess import ProcessParams, ScanVector, Layer, slice_mesh, hatch_polygon, read_gcode
from .meltpool import MeltPool, eagar_tsai, melt_pool, keyhole_number
from .defects import DefectReport, Thresholds, classify
from .build import Build, BuildRecord

__version__ = "0.1.0.dev0"
__all__ = [
    "Material", "get_material", "list_materials", "Machine", "get_machine", "list_machines",
    "ProcessParams", "ScanVector", "Layer", "slice_mesh", "hatch_polygon", "read_gcode",
    "MeltPool", "eagar_tsai", "melt_pool", "keyhole_number", "DefectReport", "Thresholds", "classify", "Build", "BuildRecord",
]

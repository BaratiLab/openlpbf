"""OpenLPBF: open-source simulation of laser powder bed fusion.

All quantities inside the package are SI (m, s, W, K, kg) unless a name says
otherwise. Every result object carries a ``tier`` field naming the model
fidelity that produced it.
"""
from .materials import Material, get_material, list_materials
from .machine import ChamberLayout, Machine, get_machine, list_machines
from .powder import PowderLayer, PowderSpec, Recoater, dose_check, spread_patch
from .powder3d import PowderBedMap, SpreadResult3D, sample_layer, spread_patch_3d
from .preprocess import (ProcessParams, ScanVector, Layer, slice_mesh, hatch_polygon, hatch_stripes, hatch_islands,
                         read_gcode, overhang_report, best_orientation, rotate_mesh, voxelize)
from .meltpool import MeltPool, eagar_tsai, melt_pool, keyhole_number, conduction_track
from .processmap import ProcessMap, process_map
from .defects import DefectReport, Thresholds, classify
from .chamber import GASES, Gas, GasProfile, gas_profile
from .spatter import Ejecta, Landing, SpatterBuildResult, SpatterModel, eject, transport
from .pores import PoreMap, pore_map, unmelted_fraction
from . import viz3d, vapor
from .build import Build, BuildRecord
from .part import InherentStrain, simulate_distortion, simulate_thermal

__version__ = "0.1.0.dev0"
__all__ = [
    "Material", "get_material", "list_materials", "Machine", "ChamberLayout", "get_machine", "list_machines",
    "PowderSpec", "PowderLayer", "Recoater", "dose_check", "spread_patch",
    "spread_patch_3d", "SpreadResult3D", "sample_layer", "PowderBedMap",
    "ProcessParams", "ScanVector", "Layer", "slice_mesh", "hatch_polygon", "hatch_stripes", "hatch_islands", "read_gcode",
    "overhang_report", "best_orientation", "rotate_mesh", "voxelize",
    "MeltPool", "eagar_tsai", "melt_pool", "keyhole_number", "conduction_track", "ProcessMap", "process_map", "DefectReport", "Thresholds", "classify", "Build", "BuildRecord", "PoreMap", "pore_map", "unmelted_fraction", "viz3d", "vapor", "Gas", "GASES", "GasProfile", "gas_profile", "SpatterModel", "Ejecta", "Landing",
    "SpatterBuildResult", "eject", "transport", "InherentStrain", "simulate_thermal", "simulate_distortion",
]

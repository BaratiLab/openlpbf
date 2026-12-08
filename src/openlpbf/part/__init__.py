"""Part-scale models (build scale, fast tier): layer-lumped thermal history and
inherent-strain distortion on a voxel grid."""
from .thermal import ThermalResult, conduct, simulate_thermal
from .mechanics import DistortionResult, InherentStrain, simulate_distortion, solve_eigenstrain

__all__ = ["ThermalResult", "conduct", "simulate_thermal", "DistortionResult", "InherentStrain",
           "simulate_distortion", "solve_eigenstrain"]

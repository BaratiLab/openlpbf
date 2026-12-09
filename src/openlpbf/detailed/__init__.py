"""Detailed (patch-scale) tiers: ray-traced laser absorption and a solved gas flow.

The free-surface melt-pool solver planned in the design is not implemented.
"""
from .raytrace import AbsorptionResult, absorb_in_cavity, absorb_in_powder, fresnel_absorptivity
from .gasflow import SolvedGasFlow, solve_channel, solve_chamber

__all__ = ["AbsorptionResult", "absorb_in_cavity", "absorb_in_powder", "fresnel_absorptivity",
           "SolvedGasFlow", "solve_chamber", "solve_channel"]

"""Detailed (patch-scale) tiers: ray-traced laser absorption and a solved gas flow.

``melt_pool_flow`` solves melt-pool heat and fluid flow with Marangoni convection
on a flat surface; a deforming free surface (vapour depression, keyhole) is not implemented.
"""
from .meltflow import MeltFlowResult, melt_pool_flow
from .keyhole import KeyholeResult, keyhole_track
from .freesurface import FreeSurfaceResult, melt_pool_free_surface
from .freeflow import FreeFlowResult, melt_pool_free_flow
from .raytrace import AbsorptionResult, absorb_in_cavity, absorb_in_powder, fresnel_absorptivity
from .gasflow import SolvedGasFlow, WallJetFlow, solve_channel, solve_chamber

__all__ = ["AbsorptionResult", "absorb_in_cavity", "absorb_in_powder", "fresnel_absorptivity",
           "SolvedGasFlow", "WallJetFlow", "solve_chamber", "solve_channel", "MeltFlowResult", "melt_pool_flow", "KeyholeResult", "keyhole_track", "FreeSurfaceResult", "melt_pool_free_surface",
           "FreeFlowResult", "melt_pool_free_flow"]

"""
simulation package - Core numerical fluid dynamics solver modules.
"""

from .fluid_solver import FluidSolver
from .advection import advect
from .pressure import compute_divergence, solve_pressure, project_velocity
from .boundaries import apply_boundaries

__all__ = [
    "FluidSolver",
    "advect",
    "compute_divergence",
    "solve_pressure",
    "project_velocity",
    "apply_boundaries",
]

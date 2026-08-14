"""
tests/test_diffusion.py - Tests for viscous diffusion solver.
"""

import numpy as np
from config import SimulationConfig
from simulation.fluid_solver import FluidSolver


def test_diffusion_smooths_field():
    """
    Tests that viscous diffusion reduces peak magnitude and spreads out concentration.
    """
    config = SimulationConfig(nx=50, ny=50, viscosity=0.01, diffusion_iterations=30)
    solver = FluidSolver(config)

    # Sharp impulse peak at center
    cx, cy = 25, 25
    solver.u[cy, cx] = 100.0

    peak_before = solver.u[cy, cx]
    solver.u = solver.diffuse(solver.u, config.viscosity, config.diffusion_iterations)
    peak_after = solver.u[cy, cx]

    assert peak_after < peak_before, "Diffusion failed to reduce impulse peak height."
    assert solver.u[cy + 1, cx] > 0.0, "Diffusion failed to spread momentum to neighboring cells."

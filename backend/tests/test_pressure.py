"""
tests/test_pressure.py - Tests for velocity divergence calculation and Pressure Poisson projection.
"""

import numpy as np
from config import SimulationConfig
from simulation.fluid_solver import FluidSolver
from simulation.pressure import compute_divergence, solve_pressure, project_velocity


def test_pressure_projection_reduces_divergence():
    """
    Tests that pressure projection significantly reduces velocity field divergence.
    """
    config = SimulationConfig(nx=60, ny=60, pressure_iterations=50)
    solver = FluidSolver(config)

    # Introduce strong velocity force injection (source/sink divergence)
    solver.add_force(30, 30, fx=15.0, fy=-10.0, radius=6)

    div_before = compute_divergence(solver.u, solver.v, solver.dx)
    mean_div_before = np.mean(np.abs(div_before))

    # Solve pressure and project velocity
    p = solve_pressure(div_before, solver.p, iterations=config.pressure_iterations, dx=solver.dx)
    u_proj, v_proj = project_velocity(solver.u, solver.v, p, dx=solver.dx)

    div_after = compute_divergence(u_proj, v_proj, solver.dx)
    mean_div_after = np.mean(np.abs(div_after))

    assert mean_div_before > 0.01, "Test setup error: initial divergence was too small."
    assert mean_div_after < 0.7 * mean_div_before, (
        f"Pressure projection failed to reduce divergence significantly! "
        f"Before: {mean_div_before:.5f}, After: {mean_div_after:.5f}"
    )


def test_divergence_reduction_with_more_iterations():
    """
    Tests that increasing Jacobi pressure iterations improves convergence (reduces divergence further).
    """
    config = SimulationConfig(nx=50, ny=50)
    solver = FluidSolver(config)

    solver.u[20:30, 20:30] = 3.0
    solver.v[20:30, 20:30] = -3.0

    div_orig = compute_divergence(solver.u, solver.v, solver.dx)

    # 10 Iterations
    p_10 = solve_pressure(div_orig, solver.p, iterations=10, dx=solver.dx)
    u_10, v_10 = project_velocity(solver.u, solver.v, p_10, dx=solver.dx)
    div_10 = np.mean(np.abs(compute_divergence(u_10, v_10, solver.dx)))

    # 60 Iterations
    p_60 = solve_pressure(div_orig, solver.p, iterations=60, dx=solver.dx)
    u_60, v_60 = project_velocity(solver.u, solver.v, p_60, dx=solver.dx)
    div_60 = np.mean(np.abs(compute_divergence(u_60, v_60, solver.dx)))

    assert div_60 < div_10, f"More pressure iterations did not improve divergence reduction! (10 iter: {div_10:.5f}, 60 iter: {div_60:.5f})"

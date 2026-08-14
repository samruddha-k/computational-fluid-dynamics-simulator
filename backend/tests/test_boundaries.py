"""
tests/test_boundaries.py - Tests for domain edge and obstacle boundary conditions.
"""

import numpy as np
from config import SimulationConfig
from simulation.fluid_solver import FluidSolver
from simulation.boundaries import apply_boundaries


def test_outer_boundary_velocity_clipping():
    """
    Tests that velocities at outer domain boundaries have zero normal velocity.
    """
    ny, nx = 40, 40
    u = np.ones((ny, nx), dtype=np.float64) * 5.0
    v = np.ones((ny, nx), dtype=np.float64) * 5.0

    apply_boundaries(u, v)

    # Left & Right boundaries (x=0, x=nx-1) must have horizontal velocity u = 0
    assert np.all(u[:, 0] == 0.0), "Left boundary normal velocity not zero."
    assert np.all(u[:, -1] == 0.0), "Right boundary normal velocity not zero."

    # Top & Bottom boundaries (y=0, y=ny-1) must have vertical velocity v = 0
    assert np.all(v[0, :] == 0.0), "Top boundary normal velocity not zero."
    assert np.all(v[-1, :] == 0.0), "Bottom boundary normal velocity not zero."


def test_interior_obstacle_velocity_and_dye_clipping():
    """
    Tests that velocity and dye density inside rectangular solid obstacles are forced to zero.
    """
    config = SimulationConfig(nx=50, ny=50)
    solver = FluidSolver(config)

    # Place a solid obstacle block in center
    solver.add_obstacle_rect(20, 20, 30, 30)

    # Inject fluid velocity & dye across the domain
    solver.u.fill(4.0)
    solver.v.fill(4.0)
    solver.dye.fill(2.0)

    # Enforce boundary condition
    apply_boundaries(solver.u, solver.v, dye=solver.dye, obstacle_mask=solver.obstacle)

    assert np.all(solver.u[solver.obstacle] == 0.0), "Obstacle horizontal velocity not zero."
    assert np.all(solver.v[solver.obstacle] == 0.0), "Obstacle vertical velocity not zero."
    assert np.all(solver.dye[solver.obstacle] == 0.0), "Obstacle dye density not zero."


def test_solver_reset_clears_fields():
    """
    Tests that solver reset clears fluid fields while maintaining obstacle configuration.
    """
    config = SimulationConfig(nx=40, ny=40)
    solver = FluidSolver(config)

    solver.add_obstacle_rect(10, 10, 15, 15)
    solver.add_dye(20, 20, amount=5.0)
    solver.add_force(20, 20, fx=10.0, fy=10.0)

    solver.reset()

    assert np.all(solver.u == 0.0), "Reset failed to clear velocity u."
    assert np.all(solver.v == 0.0), "Reset failed to clear velocity v."
    assert np.all(solver.p == 0.0), "Reset failed to clear pressure p."
    assert np.all(solver.dye == 0.0), "Reset failed to clear dye density."
    assert np.any(solver.obstacle), "Reset incorrectly wiped solid obstacle geometry."

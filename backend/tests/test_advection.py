"""
tests/test_advection.py - Tests for Semi-Lagrangian advection solver correctness.
"""

import numpy as np
from simulation.advection import advect


def test_advection_shifts_scalar_pulse():
    """
    Tests that uniform rightward velocity (u > 0) advects a scalar pulse to the right.
    """
    ny, nx = 50, 50
    field = np.zeros((ny, nx), dtype=np.float64)
    u = np.ones((ny, nx), dtype=np.float64) * 2.0  # Move right by 2 cells/step
    v = np.zeros((ny, nx), dtype=np.float64)
    dt = 1.0

    # Place a scalar pulse at center x=20, y=25
    field[25, 20] = 10.0

    advected = advect(field, u, v, dt=dt, dx=1.0)

    # Center of mass should shift to the right (x > 20)
    orig_center_x = np.sum(np.arange(nx) * np.sum(field, axis=0)) / np.sum(field)
    adv_center_x = np.sum(np.arange(nx) * np.sum(advected, axis=0)) / np.sum(advected)

    assert adv_center_x > orig_center_x, "Advection failed to transport scalar pulse rightward."
    assert np.isclose(adv_center_x, orig_center_x + 2.0, atol=0.5), "Advection displacement magnitude incorrect."


def test_advection_conserves_total_mass_approximately():
    """
    Tests that total mass is approximately conserved during advection inside domain.
    """
    ny, nx = 60, 60
    field = np.zeros((ny, nx), dtype=np.float64)
    field[20:30, 20:30] = 1.0  # Block of dye away from borders
    u = np.full((ny, nx), 0.5)
    v = np.full((ny, nx), 0.5)

    advected = advect(field, u, v, dt=0.5, dx=1.0)

    initial_mass = np.sum(field)
    final_mass = np.sum(advected)

    assert np.isclose(initial_mass, final_mass, rtol=1e-2), f"Mass change too large: {initial_mass} vs {final_mass}"

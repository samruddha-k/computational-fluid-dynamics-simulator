"""
simulation/advection.py - Semi-Lagrangian Advection Solver.

Advection models the transport of fluid properties (velocity, density, dye)
along the velocity field:
    dq / dt + (u . grad) q = 0
"""

import numpy as np


def advect(
    field: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    dt: float,
    dx: float = 1.0,
    obstacle_mask: np.ndarray | None = None
) -> np.ndarray:
    """
    Performs Semi-Lagrangian advection on a scalar or vector grid field.

    Mathematical Concept:
    ---------------------
    Semi-Lagrangian advection works backward in time. For every cell (y, x):
    1. Backtrack the characteristic line: find where the fluid particle came from
       dt seconds ago:
           x_back = x - u(y, x) * (dt / dx)
           y_back = y - v(y, x) * (dt / dx)

    2. Interpolate the quantity value at (y_back, x_back) using bilinear interpolation.

    This method is unconditionally stable (unlike explicit forward Euler finite difference),
    making it ideal for interactive real-time fluid solvers.

    Parameters:
    -----------
    field : np.ndarray (ny, nx)
        The quantity field to be transported (e.g. u, v, or dye).
    u : np.ndarray (ny, nx)
        Horizontal velocity field.
    v : np.ndarray (ny, nx)
        Vertical velocity field.
    dt : float
        Simulation time step delta t.
    dx : float
        Grid cell spacing.
    obstacle_mask : np.ndarray or None (ny, nx)
        Boolean mask where True indicates a solid obstacle cell.

    Returns:
    --------
    np.ndarray (ny, nx)
        The advected quantity field.
    """
    ny, nx = field.shape

    # 1. Create meshgrid of cell center indices
    grid_y, grid_x = np.indices((ny, nx), dtype=np.float64)

    # 2. Backtrack particle positions along velocity vectors
    x_back = grid_x - u * (dt / dx)
    y_back = grid_y - v * (dt / dx)

    # 3. Clamp coordinates within domain boundaries [0, nx - 1] and [0, ny - 1]
    np.clip(x_back, 0, nx - 1, out=x_back)
    np.clip(y_back, 0, ny - 1, out=y_back)

    # 4. Bilinear Interpolation
    x0 = np.floor(x_back).astype(int)
    x1 = np.minimum(x0 + 1, nx - 1)

    y0 = np.floor(y_back).astype(int)
    y1 = np.minimum(y0 + 1, ny - 1)

    # Fractional weights
    wx = x_back - x0
    wy = y_back - y0

    # Fetch values at surrounding 4 cell corners
    q00 = field[y0, x0]
    q10 = field[y0, x1]
    q01 = field[y1, x0]
    q11 = field[y1, x1]

    # Weighted sum
    advected_field = (
        (1.0 - wx) * (1.0 - wy) * q00 +
        wx * (1.0 - wy) * q10 +
        (1.0 - wx) * wy * q01 +
        wx * wy * q11
    )

    # 5. Clear values inside obstacles
    if obstacle_mask is not None:
        advected_field[obstacle_mask] = 0.0

    return advected_field

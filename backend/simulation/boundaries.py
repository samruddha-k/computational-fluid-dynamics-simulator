"""
simulation/boundaries.py - Boundary conditions for the 2D fluid solver.

Applies boundary conditions at domain edges (solid container walls)
and interior rectangular obstacles.
"""

import numpy as np


def apply_boundaries(
    u: np.ndarray,
    v: np.ndarray,
    dye: np.ndarray | None = None,
    obstacle_mask: np.ndarray | None = None
) -> None:
    """
    Enforces solid boundary conditions on domain borders and obstacles.

    Mathematical concept:
    ---------------------
    At a solid wall, the fluid cannot penetrate the boundary (no-penetration condition):
        u . n = 0  (where n is the normal vector to the boundary)

    For no-slip condition, tangential velocity is also zero:
        u . t = 0

    Parameters:
    -----------
    u : np.ndarray (ny, nx)
        Horizontal velocity field (modified in-place)
    v : np.ndarray (ny, nx)
        Vertical velocity field (modified in-place)
    dye : np.ndarray or None (ny, nx)
        Scalar dye field (cleared inside obstacles)
    obstacle_mask : np.ndarray or None (ny, nx)
        Boolean mask where True indicates a solid obstacle cell
    """
    # 1. Outer Domain Wall Boundaries (Container perimeter)
    # Left and Right vertical walls: zero horizontal velocity, mirror vertical velocity
    u[:, 0] = 0.0
    v[:, 0] = v[:, 1]

    u[:, -1] = 0.0
    v[:, -1] = v[:, -2]

    # Top and Bottom horizontal walls: zero vertical velocity, mirror horizontal velocity
    v[0, :] = 0.0
    u[0, :] = u[1, :]

    v[-1, :] = 0.0
    u[-1, :] = u[-2, :]

    # 2. Interior Obstacles
    if obstacle_mask is not None and np.any(obstacle_mask):
        u[obstacle_mask] = 0.0
        v[obstacle_mask] = 0.0
        if dye is not None:
            dye[obstacle_mask] = 0.0

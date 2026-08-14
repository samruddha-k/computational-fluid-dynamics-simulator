"""
simulation/pressure.py - Pressure Poisson Solver & Velocity Projection.

Forces the velocity field to be divergence-free (incompressible flow),
satisfying the mass conservation principle:
    grad . u = 0
"""

import numpy as np


def compute_divergence(
    u: np.ndarray,
    v: np.ndarray,
    dx: float = 1.0
) -> np.ndarray:
    """
    Computes the 2D spatial divergence of the velocity field using central finite differences:
        div = du/dx + dv/dy

    Mathematical Concept:
    ---------------------
    Divergence measures the net flux of velocity out of a cell.
    - Positive divergence: fluid is expanding/created (source).
    - Negative divergence: fluid is compressing/disappearing (sink).
    - Zero divergence: fluid is incompressible (mass is conserved).

    Central difference scheme:
        du/dx ~ (u[y, x+1] - u[y, x-1]) / (2 * dx)
        dv/dy ~ (v[y+1, x] - v[y-1, x]) / (2 * dx)

    Parameters:
    -----------
    u : np.ndarray (ny, nx)
        Horizontal velocity component.
    v : np.ndarray (ny, nx)
        Vertical velocity component.
    dx : float
        Grid resolution step size.

    Returns:
    --------
    div : np.ndarray (ny, nx)
        Velocity field divergence grid.
    """
    ny, nx = u.shape
    div = np.zeros_like(u)

    # Internal grid central differences
    div[1:-1, 1:-1] = (
        (u[1:-1, 2:] - u[1:-1, :-2]) / (2.0 * dx) +
        (v[2:, 1:-1] - v[:-2, 1:-1]) / (2.0 * dx)
    )

    return div


def solve_pressure(
    div: np.ndarray,
    p: np.ndarray,
    obstacle_mask: np.ndarray | None = None,
    iterations: int = 40,
    dx: float = 1.0
) -> np.ndarray:
    """
    Solves the Pressure Poisson Equation using Jacobi Iterations:
        grad^2 p = div

    Mathematical Concept:
    ---------------------
    The pressure Poisson equation relates fluid pressure p to velocity divergence.
    Using standard 5-point Laplacian discretization:
        (p[y, x+1] + p[y, x-1] + p[y+1, x] + p[y-1, x] - 4*p[y, x]) / dx^2 = div[y, x]

    Solving for p[y, x] gives the Jacobi iteration update step:
        p_new[y, x] = (p[y, x+1] + p[y, x-1] + p[y+1, x] + p[y-1, x] - dx^2 * div[y, x]) / 4

    Parameters:
    -----------
    div : np.ndarray (ny, nx)
        Divergence field (RHS of Poisson equation).
    p : np.ndarray (ny, nx)
        Initial pressure array (modified or copied).
    obstacle_mask : np.ndarray or None (ny, nx)
        Boolean mask of solid cells.
    iterations : int
        Number of Jacobi relaxation iterations.
    dx : float
        Grid spacing.

    Returns:
    --------
    p : np.ndarray (ny, nx)
        Solved pressure field.
    """
    ny, nx = div.shape
    p = p.copy()
    dx2 = dx * dx

    for _ in range(iterations):
        p_old = p.copy()

        # Vectorized 5-point stencil Jacobi update
        p[1:-1, 1:-1] = 0.25 * (
            p_old[1:-1, 2:] +  # Right
            p_old[1:-1, :-2] +  # Left
            p_old[2:, 1:-1] +   # Bottom
            p_old[:-2, 1:-1] -  # Top
            dx2 * div[1:-1, 1:-1]
        )

        # Enforce Neumann boundary condition dp/dn = 0 on domain borders (copy adjacent neighbor)
        p[0, :] = p[1, :]
        p[-1, :] = p[-2, :]
        p[:, 0] = p[:, 1]
        p[:, -1] = p[:, -2]

        # Enforce boundary condition on interior obstacles
        if obstacle_mask is not None and np.any(obstacle_mask):
            p[obstacle_mask] = 0.0

    return p


def project_velocity(
    u: np.ndarray,
    v: np.ndarray,
    p: np.ndarray,
    obstacle_mask: np.ndarray | None = None,
    dx: float = 1.0
) -> tuple[np.ndarray, np.ndarray]:
    """
    Projects the velocity field to be divergence-free by subtracting the pressure gradient:
        u_new = u_star - grad(p)

    Mathematical Concept:
    ---------------------
    According to Helmholtz-Hodge decomposition, any vector field can be split into
    a divergence-free (solenoidal) field and a gradient of a scalar potential.
    By subtracting the pressure gradient, we remove non-zero divergence components:
        u_new = u - dp/dx
        v_new = v - dp/dy

    Parameters:
    -----------
    u : np.ndarray (ny, nx)
        Horizontal velocity.
    v : np.ndarray (ny, nx)
        Vertical velocity.
    p : np.ndarray (ny, nx)
        Pressure field.
    obstacle_mask : np.ndarray or None (ny, nx)
        Boolean mask of solid cells.
    dx : float
        Grid spacing.

    Returns:
    --------
    u_proj, v_proj : tuple of np.ndarray
        The updated, divergence-free velocity components.
    """
    u_proj = u.copy()
    v_proj = v.copy()

    # Central difference for pressure gradient
    u_proj[1:-1, 1:-1] -= (p[1:-1, 2:] - p[1:-1, :-2]) / (2.0 * dx)
    v_proj[1:-1, 1:-1] -= (p[2:, 1:-1] - p[:-2, 1:-1]) / (2.0 * dx)

    # Re-apply boundary conditions to preserve zero normal flow at boundaries
    u_proj[:, 0] = 0.0
    u_proj[:, -1] = 0.0
    v_proj[0, :] = 0.0
    v_proj[-1, :] = 0.0

    if obstacle_mask is not None and np.any(obstacle_mask):
        u_proj[obstacle_mask] = 0.0
        v_proj[obstacle_mask] = 0.0

    return u_proj, v_proj

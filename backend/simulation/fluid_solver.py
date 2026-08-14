"""
simulation/fluid_solver.py - Central Fluid Dynamics Solver orchestrating the simulation pipeline.

Executes the Eulerian 2D incompressible fluid dynamics pipeline:
1. Add external forces / velocity injections
2. Apply viscous diffusion (Jacobi solver)
3. Advect velocity field (Semi-Lagrangian)
4. Compute velocity field divergence
5. Solve pressure Poisson equation (Jacobi solver)
6. Project velocity field (subtract pressure gradient)
7. Advect scalar dye tracer field
8. Enforce solid wall and obstacle boundary conditions
"""

import numpy as np
from config import SimulationConfig
from .advection import advect
from .pressure import compute_divergence, solve_pressure, project_velocity
from .boundaries import apply_boundaries


class FluidSolver:
    """
    Manages state arrays and runs time steps for the 2D incompressible CFD simulator.
    """

    def __init__(self, config: SimulationConfig | None = None):
        """
        Initializes the grid arrays and parameters based on configuration.
        """
        self.config = config if config is not None else SimulationConfig()

        self.nx = self.config.nx
        self.ny = self.config.ny
        self.dx = self.config.dx
        self.dt = self.config.dt

        # Core fluid simulation grid state arrays (ny, nx)
        self.u = np.zeros((self.ny, self.nx), dtype=np.float64)       # Velocity X
        self.v = np.zeros((self.ny, self.nx), dtype=np.float64)       # Velocity Y
        self.p = np.zeros((self.ny, self.nx), dtype=np.float64)       # Pressure
        self.dye = np.zeros((self.ny, self.nx), dtype=np.float64)     # Dye / tracer density
        self.obstacle = np.zeros((self.ny, self.nx), dtype=bool)      # Solid obstacle mask

        # Stats tracking
        self.div_mean_before = 0.0
        self.div_max_before = 0.0
        self.div_mean_after = 0.0
        self.div_max_after = 0.0

    def reset(self) -> None:
        """
        Resets all fluid fields to zero while maintaining obstacle geometries.
        """
        self.u.fill(0.0)
        self.v.fill(0.0)
        self.p.fill(0.0)
        self.dye.fill(0.0)

    def diffuse(
        self,
        field: np.ndarray,
        viscosity: float,
        iterations: int
    ) -> np.ndarray:
        """
        Solves viscous diffusion using implicit Jacobi relaxation:
            (I - nu * dt * grad^2) field_new = field_old

        Discrete update:
            field_new[y, x] = (field_old[y, x] + a * (sum of 4 neighbors)) / (1 + 4*a)
            where a = viscosity * dt / dx^2
        """
        if viscosity <= 0.0 or iterations <= 0:
            return field.copy()

        a = viscosity * self.dt / (self.dx * self.dx)
        denom = 1.0 + 4.0 * a
        field_new = field.copy()

        for _ in range(iterations):
            field_old = field_new.copy()
            field_new[1:-1, 1:-1] = (
                field[1:-1, 1:-1] +
                a * (
                    field_old[1:-1, 2:] +
                    field_old[1:-1, :-2] +
                    field_old[2:, 1:-1] +
                    field_old[:-2, 1:-1]
                )
            ) / denom
            apply_boundaries(field_new, field_new, obstacle_mask=self.obstacle)

        return field_new

    def step() -> None:
        """
        Advances the CFD fluid simulation by one time step dt.
        """
        pass  # Implementation below

    def add_force(self, x: int, y: int, fx: float, fy: float, radius: int = 3) -> None:
        """
        Injects velocity force around a target grid cell (y, x).
        """
        y_min = max(0, y - radius)
        y_max = min(self.ny, y + radius + 1)
        x_min = max(0, x - radius)
        x_max = min(self.nx, x + radius + 1)

        for ry in range(y_min, y_max):
            for rx in range(x_min, x_max):
                dist_sq = (ry - y)**2 + (rx - x)**2
                if dist_sq <= radius**2:
                    factor = 1.0 - np.sqrt(dist_sq) / (radius + 1.0)
                    self.u[ry, rx] += fx * factor
                    self.v[ry, rx] += fy * factor

    def add_dye(self, x: int, y: int, amount: float = 1.0, radius: int = 3) -> None:
        """
        Injects tracer dye density around a target grid cell (y, x).
        """
        y_min = max(0, y - radius)
        y_max = min(self.ny, y + radius + 1)
        x_min = max(0, x - radius)
        x_max = min(self.nx, x + radius + 1)

        for ry in range(y_min, y_max):
            for rx in range(x_min, x_max):
                dist_sq = (ry - y)**2 + (rx - x)**2
                if dist_sq <= radius**2:
                    factor = 1.0 - np.sqrt(dist_sq) / (radius + 1.0)
                    self.dye[ry, rx] = min(5.0, self.dye[ry, rx] + amount * factor)

    def add_obstacle_rect(self, x0: int, y0: int, x1: int, y1: int) -> None:
        """
        Adds a rectangular solid obstacle block to the grid.
        """
        min_x, max_x = max(0, min(x0, x1)), min(self.nx, max(x0, x1) + 1)
        min_y, max_y = max(0, min(y0, y1)), min(self.ny, max(y0, y1) + 1)

        self.obstacle[min_y:max_y, min_x:max_x] = True
        self.u[self.obstacle] = 0.0
        self.v[self.obstacle] = 0.0
        self.dye[self.obstacle] = 0.0

    def remove_obstacle_rect(self, x0: int, y0: int, x1: int, y1: int) -> None:
        """
        Removes solid obstacle blocks from a region.
        """
        min_x, max_x = max(0, min(x0, x1)), min(self.nx, max(x0, x1) + 1)
        min_y, max_y = max(0, min(y0, y1)), min(self.ny, max(y0, y1) + 1)

        self.obstacle[min_y:max_y, min_x:max_x] = False

    def step(self) -> None:
        """
        Executes one full iteration of the 8-stage CFD numerical pipeline:

        Stage 1: Add external forces (Handled via mouse/API input before step)
        Stage 2: Apply viscous diffusion to velocity fields
        Stage 3: Advect velocity field via Semi-Lagrangian scheme
        Stage 4: Compute velocity field divergence
        Stage 5: Solve Pressure Poisson equation using Jacobi iteration
        Stage 6: Project velocity field to enforce zero divergence
        Stage 7: Advect dye/tracer density field
        Stage 8: Apply boundary conditions & slight dye decay
        """
        # Stage 2: Viscous Diffusion
        if self.config.viscosity > 0.0:
            self.u = self.diffuse(self.u, self.config.viscosity, self.config.diffusion_iterations)
            self.v = self.diffuse(self.v, self.config.viscosity, self.config.diffusion_iterations)

        # Stage 3: Velocity Advection
        self.u = advect(self.u, self.u, self.v, self.dt, self.dx, self.obstacle)
        self.v = advect(self.v, self.u, self.v, self.dt, self.dx, self.obstacle)
        apply_boundaries(self.u, self.v, obstacle_mask=self.obstacle)

        # Stage 4: Divergence Computation (Before projection stats)
        div_before = compute_divergence(self.u, self.v, self.dx)
        if self.obstacle is not None and np.any(self.obstacle):
            div_before[self.obstacle] = 0.0

        self.div_mean_before = float(np.mean(np.abs(div_before)))
        self.div_max_before = float(np.max(np.abs(div_before)))

        # Stage 5: Solve Pressure Poisson Equation
        self.p = solve_pressure(
            div_before,
            self.p,
            obstacle_mask=self.obstacle,
            iterations=self.config.pressure_iterations,
            dx=self.dx
        )

        # Stage 6: Pressure Projection (Subtract pressure gradient)
        self.u, self.v = project_velocity(self.u, self.v, self.p, self.obstacle, self.dx)
        apply_boundaries(self.u, self.v, obstacle_mask=self.obstacle)

        # Divergence Computation (After projection stats)
        div_after = compute_divergence(self.u, self.v, self.dx)
        if self.obstacle is not None and np.any(self.obstacle):
            div_after[self.obstacle] = 0.0

        self.div_mean_after = float(np.mean(np.abs(div_after)))
        self.div_max_after = float(np.max(np.abs(div_after)))

        # Stage 7: Dye Advection
        self.dye = advect(self.dye, self.u, self.v, self.dt, self.dx, self.obstacle)

        # Stage 8: Boundary & Decay Processing
        apply_boundaries(self.u, self.v, dye=self.dye, obstacle_mask=self.obstacle)
        if self.config.dye_decay < 1.0:
            self.dye *= self.config.dye_decay

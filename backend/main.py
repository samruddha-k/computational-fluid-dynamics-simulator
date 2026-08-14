"""
main.py - Main entry point for the interactive 2D Computational Fluid Dynamics (CFD) Simulator.
"""

import sys
import argparse
import numpy as np
import pygame

from config import SimulationConfig
from simulation.fluid_solver import FluidSolver
from visualization.renderer import Renderer


def parse_args():
    """
    Parses command-line arguments for grid sizing and execution mode.
    """
    parser = argparse.ArgumentParser(description="2D Computational Fluid Dynamics (CFD) Simulator")
    parser.add_argument("--nx", type=int, default=100, help="Grid width resolution (default: 100)")
    parser.add_argument("--ny", type=int, default=100, help="Grid height resolution (default: 100)")
    parser.add_argument("--viscosity", type=float, default=0.0001, help="Kinematic viscosity nu (default: 0.0001)")
    parser.add_argument("--iterations", type=int, default=40, help="Pressure solver Jacobi iterations (default: 40)")
    parser.add_argument("--headless", action="store_true", help="Run simulation in headless mode without GUI")
    return parser.parse_args()


def run_headless(config: SimulationConfig, steps: int = 100):
    """
    Runs the simulation in headless mode without a GUI (useful for CI/CD or automated validation).
    """
    print("=" * 60)
    print(" Running 2D CFD Fluid Simulation in Headless Mode")
    print(f" Grid Resolution : {config.nx} x {config.ny}")
    print(f" Viscosity (nu)  : {config.viscosity}")
    print(f" Pressure Iter   : {config.pressure_iterations}")
    print("=" * 60)

    solver = FluidSolver(config)

    # Inject an initial jet force and dye pulse in center
    cx, cy = config.nx // 2, config.ny // 2
    solver.add_dye(cx, cy, amount=5.0, radius=5)
    solver.add_force(cx, cy, fx=10.0, fy=-5.0, radius=5)

    print(f"{'Step':<8}{'Mean Div Before':<18}{'Mean Div After':<18}{'Div Reduction':<15}")
    print("-" * 60)

    for step_i in range(1, steps + 1):
        solver.step()
        if step_i % 10 == 0 or step_i == 1:
            red_pct = (1.0 - solver.div_mean_after / max(1e-9, solver.div_mean_before)) * 100.0
            print(f"{step_i:<8}{solver.div_mean_before:<18.6f}{solver.div_mean_after:<18.6f}{red_pct:<14.2f}%")

    print("=" * 60)
    print(" Headless simulation completed successfully.")


def run_interactive(config: SimulationConfig):
    """
    Runs the interactive Pygame GUI fluid simulator loop.
    """
    solver = FluidSolver(config)
    renderer = Renderer(solver, config)

    # Initial dye pulse in center
    cx, cy = config.nx // 2, config.ny // 2
    solver.add_dye(cx, cy, amount=4.0, radius=6)

    prev_mouse_pos = None
    is_paused = False
    running = True

    print("\nStarting Interactive 2D CFD Simulator UI...")
    print("Controls: Left-drag to inject fluid | Right-drag to draw obstacles | SPACE to pause | R to reset\n")

    while running:
        # Handle Pygame User Events
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_SPACE:
                    is_paused = not is_paused
                elif event.key == pygame.K_r:
                    solver.reset()
                elif event.key == pygame.K_c:
                    solver.dye.fill(0.0)
                elif event.key == pygame.K_v:
                    config.show_vectors = not config.show_vectors
                elif event.key == pygame.K_UP:
                    config.viscosity = min(0.01, config.viscosity + 0.0001)
                elif event.key == pygame.K_DOWN:
                    config.viscosity = max(0.0, config.viscosity - 0.0001)
                elif event.key == pygame.K_RIGHT:
                    config.pressure_iterations = min(200, config.pressure_iterations + 10)
                elif event.key == pygame.K_LEFT:
                    config.pressure_iterations = max(5, config.pressure_iterations - 10)
                elif event.key == pygame.K_1:
                    _change_resolution(config, solver, 50, 50)
                elif event.key == pygame.K_2:
                    _change_resolution(config, solver, 100, 100)
                elif event.key == pygame.K_3:
                    _change_resolution(config, solver, 150, 150)

        # Handle Mouse Interaction
        mouse_buttons = pygame.mouse.get_pressed()
        curr_mouse_pos = pygame.mouse.get_pos()

        if curr_mouse_pos and (0 <= curr_mouse_pos[0] < config.window_width) and (0 <= curr_mouse_pos[1] < config.window_height):
            # Convert screen coordinates to grid coordinates
            grid_x = int(curr_mouse_pos[0] / config.window_width * solver.nx)
            grid_y = int(curr_mouse_pos[1] / config.window_height * solver.ny)

            grid_x = np.clip(grid_x, 0, solver.nx - 1)
            grid_y = np.clip(grid_y, 0, solver.ny - 1)

            # Left Click: Inject Fluid Dye & Force
            if mouse_buttons[0]:
                if prev_mouse_pos is not None:
                    dx = curr_mouse_pos[0] - prev_mouse_pos[0]
                    dy = curr_mouse_pos[1] - prev_mouse_pos[1]
                    force_scale = 0.5
                    solver.add_force(grid_x, grid_y, dx * force_scale, dy * force_scale, radius=4)
                solver.add_dye(grid_x, grid_y, amount=3.0, radius=4)

            # Right Click: Draw Obstacle Block
            if mouse_buttons[2]:
                solver.add_obstacle_rect(grid_x - 2, grid_y - 2, grid_x + 2, grid_y + 2)

            # Middle Click: Clear Obstacle Block
            if mouse_buttons[1]:
                solver.remove_obstacle_rect(grid_x - 3, grid_y - 3, grid_x + 3, grid_y + 3)

        prev_mouse_pos = curr_mouse_pos

        # Step Simulation
        if not is_paused:
            solver.step()

        # Render Frame
        renderer.render(is_paused)

    pygame.quit()
    sys.exit()


def _change_resolution(config: SimulationConfig, solver: FluidSolver, new_nx: int, new_ny: int):
    """
    Resizes the simulation grid resolution dynamically at runtime.
    """
    config.nx = new_nx
    config.ny = new_ny
    solver.nx = new_nx
    solver.ny = new_ny
    solver.u = np.zeros((new_ny, new_nx), dtype=np.float64)
    solver.v = np.zeros((new_ny, new_nx), dtype=np.float64)
    solver.p = np.zeros((new_ny, new_nx), dtype=np.float64)
    solver.dye = np.zeros((new_ny, new_nx), dtype=np.float64)
    solver.obstacle = np.zeros((new_ny, new_nx), dtype=bool)


def main():
    args = parse_args()
    config = SimulationConfig(
        nx=args.nx,
        ny=args.ny,
        viscosity=args.viscosity,
        pressure_iterations=args.iterations
    )

    if args.headless:
        run_headless(config)
    else:
        run_interactive(config)


if __name__ == "__main__":
    main()

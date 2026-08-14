"""
config.py - Configuration settings for the 2D CFD Fluid Simulator.
"""

from dataclasses import dataclass


@dataclass
class SimulationConfig:
    """
    Data structure holding fluid simulation parameters and visualization settings.
    """
    # Grid dimensions (number of cells along X and Y axes)
    nx: int = 100
    ny: int = 100

    # Physical parameters
    dx: float = 1.0           # Grid cell spacing
    dt: float = 0.1           # Time step delta t
    viscosity: float = 0.0001  # Kinematic viscosity (nu)
    dye_decay: float = 0.998   # Slight dissipation over time to prevent saturation

    # Solver iterations
    pressure_iterations: int = 40   # Jacobi iterations for Pressure Poisson solver
    diffusion_iterations: int = 20  # Jacobi iterations for Velocity Diffusion

    # Interactive UI & Display settings
    window_width: int = 800
    window_height: int = 800
    target_fps: int = 60
    show_vectors: bool = False
    vector_spacing: int = 4         # Grid stride for drawing velocity arrows

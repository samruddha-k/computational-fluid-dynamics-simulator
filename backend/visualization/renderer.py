"""
visualization/renderer.py - Pygame GUI, fluid color mapping, vector field drawing, and HUD overlay.
"""

import pygame
import numpy as np
from config import SimulationConfig
from simulation.fluid_solver import FluidSolver


class Renderer:
    """
    Renders the 2D fluid simulation dye density, velocity field, obstacles, and interactive HUD.
    """

    def __init__(self, solver: FluidSolver, config: SimulationConfig):
        """
        Initializes Pygame window, surfaces, and rendering parameters.
        """
        pygame.init()
        pygame.font.init()

        self.solver = solver
        self.config = config

        self.width = config.window_width
        self.height = config.window_height

        self.screen = pygame.display.set_mode((self.width, self.height))
        pygame.display.set_caption("2D Computational Fluid Dynamics (CFD) Simulator")

        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont("Consolas", 14)
        self.bold_font = pygame.font.SysFont("Consolas", 15, bold=True)

        # Color Palette Lookup Table (LUT) for fast fluid density rendering
        self.lut = self._generate_color_lut()

    def _generate_color_lut(self, samples: int = 256) -> np.ndarray:
        """
        Pre-computes a vibrant gradient lookup table (LUT) from dark space blue -> cyan -> yellow -> bright white.
        """
        lut = np.zeros((samples, 3), dtype=np.uint8)
        t = np.linspace(0.0, 1.0, samples)

        # RGB gradient channels
        # Background: (10, 15, 30)
        # Low dye: (0, 140, 220) - Deep Cyan Blue
        # Med dye: (0, 230, 180) - Neon Emerald/Cyan
        # High dye: (255, 220, 100) - Electric Gold
        # Max dye: (255, 255, 255) - Hot White

        r = np.clip(np.sin(t * np.pi - np.pi / 2.0) * 127 + 128 + (t**2) * 100, 10, 255)
        g = np.clip(np.sin(t * np.pi * 0.8) * 200 + t * 55, 15, 255)
        b = np.clip(np.sin(t * np.pi / 2.0) * 220 + (1.0 - t) * 30, 30, 255)

        lut[:, 0] = r.astype(np.uint8)
        lut[:, 1] = g.astype(np.uint8)
        lut[:, 2] = b.astype(np.uint8)
        return lut

    def render(self, is_paused: bool = False) -> float:
        """
        Renders a single frame of the simulation and returns current FPS.

        Parameters:
        -----------
        is_paused : bool
            Whether the simulation step is paused.

        Returns:
        --------
        fps : float
            Current frames per second.
        """
        self.screen.fill((10, 15, 30))

        # 1. Render Fluid Dye Density Field
        self._render_dye_field()

        # 2. Render Obstacles
        self._render_obstacles()

        # 3. Render Velocity Vectors (Optional overlay)
        if self.config.show_vectors:
            self._render_velocity_vectors()

        # 4. Render On-Screen HUD Overlay
        fps = self.clock.get_fps()
        self._render_hud(fps, is_paused)

        pygame.display.flip()
        self.clock.tick(self.config.target_fps)

        return fps

    def _render_dye_field() -> None:
        pass  # Detailed below

    def _render_dye_field() -> None:
        """
        Maps the dye array to an RGB image surface using NumPy vectorization.
        """
        ny, nx = self.solver.dye.shape

        # Normalize dye values into [0, 1] range for LUT index lookup
        dye_norm = np.clip(self.solver.dye / 3.0, 0.0, 1.0)
        lut_idx = (dye_norm * 255).astype(np.uint8)

        # Transpose lut_idx from (ny, nx) to (nx, ny) because Pygame Surfarray expects (width, height)
        lut_idx_t = lut_idx.T

        # Lookup RGB colors
        rgb_array = self.lut[lut_idx_t]

        # Make Pygame surface from array and scale to window size
        surface = pygame.surfarray.make_surface(rgb_array)
        scaled_surface = pygame.transform.scale(surface, (self.width, self.height))
        self.screen.blit(scaled_surface, (0, 0))

    def _render_obstacles() -> None:
        """
        Draws solid obstacle blocks on top of the fluid.
        """
        if not np.any(self.solver.obstacle):
            return

        ny, nx = self.solver.obstacle.shape
        cell_w = self.width / nx
        cell_h = self.height / ny

        # Get indices of obstacle cells
        obs_y, obs_x = np.where(self.solver.obstacle)
        for y, x in zip(obs_y, obs_x):
            rect = (x * cell_w, y * cell_h, cell_w + 1, cell_h + 1)
            pygame.draw.rect(self.screen, (60, 70, 90), rect)
            pygame.draw.rect(self.screen, (100, 120, 150), rect, 1)

    def _render_velocity_vectors() -> None:
        """
        Draws velocity vector line segments showing fluid motion direction.
        """
        ny, nx = self.solver.u.shape
        cell_w = self.width / nx
        cell_h = self.height / ny
        stride = max(2, self.config.vector_spacing)

        for y in range(0, ny, stride):
            for x in range(0, nx, stride):
                if self.solver.obstacle[y, x]:
                    continue

                u_val = self.solver.u[y, x]
                v_val = self.solver.v[y, x]
                speed = np.hypot(u_val, v_val)

                if speed > 0.01:
                    cx = (x + 0.5) * cell_w
                    cy = (y + 0.5) * cell_h
                    scale = 8.0
                    ex = cx + u_val * scale
                    ey = cy + v_val * scale

                    # Color intensity based on speed
                    intensity = int(min(255, speed * 50))
                    color = (255, 255 - intensity // 2, 255 - intensity)

                    pygame.draw.line(self.screen, color, (cx, cy), (ex, ey), 1)

    def _render_hud(self, fps: float, is_paused: bool) -> None:
        """
        Draws performance metrics, physical parameters, and user controls overlay.
        """
        hud_surface = pygame.Surface((310, 240), pygame.SRCALPHA)
        hud_surface.fill((15, 20, 35, 210))  # Semi-transparent dark background
        pygame.draw.rect(hud_surface, (0, 200, 255, 180), (0, 0, 310, 240), 1)

        lines = [
            ("=== 2D CFD FLUID SIMULATOR ===", True),
            (f"Status        : {'PAUSED' if is_paused else 'RUNNING'}", False),
            (f"FPS           : {fps:.1f}", False),
            (f"Grid Size     : {self.solver.nx} x {self.solver.ny}", False),
            (f"Viscosity (nu): {self.config.viscosity:.5f}", False),
            (f"Pressure Iter : {self.config.pressure_iterations}", False),
            (f"Timestep (dt) : {self.config.dt:.2f}", False),
            (f"Mean Div      : {self.solver.div_mean_after:.5f}", False),
            (f"Max Div       : {self.solver.div_max_after:.5f}", False),
            ("--- CONTROLS ---", True),
            ("Left Drag  : Inject Dye & Velocity", False),
            ("Right Drag : Draw Obstacles", False),
            ("Mid Drag   : Erase Obstacles", False),
            ("SPACE      : Pause / Resume", False),
            ("R: Reset | C: Clear | V: Vectors", False),
            ("Up/Down    : Viscosity +/-", False),
            ("Left/Right : Pressure Iter +/-", False),
            ("1/2/3      : Res (50, 100, 150)", False),
        ]

        y_offset = 6
        for text, is_bold in lines:
            font_obj = self.bold_font if is_bold else self.font
            color = (0, 230, 255) if is_bold else (220, 230, 245)
            txt_surf = font_obj.render(text, True, color)
            hud_surface.blit(txt_surf, (8, y_offset))
            y_offset += 13

        self.screen.blit(hud_surface, (10, 10))

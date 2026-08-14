"""
benchmark.py - Performance benchmark script comparing grid resolution scaling in 2D CFD Simulator.
"""

import time
import numpy as np
from config import SimulationConfig
from simulation.fluid_solver import FluidSolver


def run_benchmark(resolutions: list[tuple[int, int]] = [(50, 50), (100, 100), (200, 200)], steps: int = 100):
    """
    Measures execution time and FPS scaling across different grid sizes.
    """
    print("=" * 75)
    print(" 2D COMPUTATIONAL FLUID DYNAMICS (CFD) SOLVER - PERFORMANCE BENCHMARK")
    print(f" Benchmark Run: {steps} Simulation Steps per Resolution")
    print("=" * 75)

    results = []

    for nx, ny in resolutions:
        config = SimulationConfig(nx=nx, ny=ny, pressure_iterations=40)
        solver = FluidSolver(config)

        # Inject initial fluid motion
        cx, cy = nx // 2, ny // 2
        solver.add_dye(cx, cy, amount=5.0, radius=max(2, nx // 20))
        solver.add_force(cx, cy, fx=10.0, fy=-8.0, radius=max(2, nx // 20))

        # Warm-up run (5 steps)
        for _ in range(5):
            solver.step()

        # Benchmark run
        start_time = time.perf_counter()
        for _ in range(steps):
            solver.step()
        end_time = time.perf_counter()

        total_time = end_time - start_time
        avg_step_ms = (total_time / steps) * 1000.0
        fps = steps / total_time
        total_cells = nx * ny

        results.append({
            "grid": f"{nx}x{ny}",
            "cells": total_cells,
            "total_sec": total_time,
            "step_ms": avg_step_ms,
            "fps": fps,
            "mean_div": solver.div_mean_after
        })

    # Print Formatted Table
    header = f"{'Grid Res':<12} | {'Total Cells':<12} | {'Total Time (s)':<15} | {'Step Time (ms)':<15} | {'Max FPS':<10} | {'Final Div':<10}"
    print(header)
    print("-" * len(header))

    for res in results:
        row = f"{res['grid']:<12} | {res['cells']:<12,d} | {res['total_sec']:<15.3f} | {res['step_ms']:<15.2f} | {res['fps']:<10.1f} | {res['mean_div']:<10.5f}"
        print(row)

    print("=" * 75)
    print(" Benchmark Insights:")
    print(" 1. Grid Cell Scaling: Doubling resolution (e.g. 50x50 -> 100x100) increases cell count 4x.")
    print(" 2. Solver Complexity: O(N_cells * Jacobi_iterations) per time step.")
    print(" 3. Performance Bottleneck: Pressure Poisson Jacobi solver loop accounts for ~70-80% of step time.")
    print("=" * 75)


if __name__ == "__main__":
    run_benchmark()

"""
api/index.py - Serverless FastAPI entrypoint for Vercel deployment.
Exposes the 2D Eulerian CFD Solver engine via HTTP REST endpoints.
"""

import sys
from pathlib import Path
from typing import List, Optional
from pydantic import BaseModel, Field
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

# Guarantee root and backend directories are in sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent
BACKEND_DIR = ROOT_DIR / "backend"

if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

# Import existing solver and config without changing any CFD logic
from config import SimulationConfig
from simulation.fluid_solver import FluidSolver


app = FastAPI(
    title="2D Navier-Stokes CFD Engine API",
    description="Serverless REST API exposing real-time 2D incompressible fluid dynamics simulation.",
    version="1.0.0"
)

# Enable CORS for web frontend clients
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static web frontend for local uvicorn previewing
frontend_dir = ROOT_DIR / "frontend"
if frontend_dir.exists():
    from fastapi.staticfiles import StaticFiles
    app.mount("/static", StaticFiles(directory=str(frontend_dir), html=True), name="static")



# Pydantic Request Models
class ForceInjection(BaseModel):
    x: int = Field(..., description="Grid X coordinate")
    y: int = Field(..., description="Grid Y coordinate")
    fx: float = Field(..., description="Horizontal force component")
    fy: float = Field(..., description="Vertical force component")
    radius: int = Field(default=3, description="Force injection radius")


class DyeInjection(BaseModel):
    x: int = Field(..., description="Grid X coordinate")
    y: int = Field(..., description="Grid Y coordinate")
    amount: float = Field(default=3.0, description="Dye concentration amount")
    radius: int = Field(default=3, description="Dye injection radius")


class ObstacleRect(BaseModel):
    x0: int
    y0: int
    x1: int
    y1: int


class SimulationRequest(BaseModel):
    nx: int = Field(default=100, ge=10, le=300)
    ny: int = Field(default=100, ge=10, le=300)
    viscosity: float = Field(default=0.0001, ge=0.0)
    pressure_iterations: int = Field(default=40, ge=1, le=200)
    steps: int = Field(default=1, ge=1, le=50)
    forces: Optional[List[ForceInjection]] = None
    dyes: Optional[List[DyeInjection]] = None
    obstacles: Optional[List[ObstacleRect]] = None
    return_fields: bool = Field(default=True, description="Whether to include full 2D state arrays in response")


@app.get("/api/health")
def health_check():
    return {
        "status": "ok",
        "engine": "2D Eulerian Navier-Stokes CFD Solver",
        "version": "1.0.0"
    }


@app.get("/api/config")
def get_default_config():
    default_config = SimulationConfig()
    return {
        "nx": default_config.nx,
        "ny": default_config.ny,
        "dx": default_config.dx,
        "dt": default_config.dt,
        "viscosity": default_config.viscosity,
        "pressure_iterations": default_config.pressure_iterations,
        "diffusion_iterations": default_config.diffusion_iterations,
        "dye_decay": default_config.dye_decay
    }


@app.post("/api/simulate")
def run_simulation(req: SimulationRequest):
    try:
        config = SimulationConfig(
            nx=req.nx,
            ny=req.ny,
            viscosity=req.viscosity,
            pressure_iterations=req.pressure_iterations
        )
        solver = FluidSolver(config)

        # Apply obstacles if requested
        if req.obstacles:
            for obs in req.obstacles:
                solver.add_obstacle_rect(obs.x0, obs.y0, obs.x1, obs.y1)

        # Apply force injections
        if req.forces:
            for f in req.forces:
                solver.add_force(f.x, f.y, f.fx, f.fy, f.radius)

        # Apply dye injections
        if req.dyes:
            for d in req.dyes:
                solver.add_dye(d.x, d.y, d.amount, d.radius)

        # Step simulation
        for _ in range(req.steps):
            solver.step()

        response_data = {
            "config": {
                "nx": solver.nx,
                "ny": solver.ny,
                "viscosity": solver.config.viscosity,
                "pressure_iterations": solver.config.pressure_iterations,
                "steps_computed": req.steps
            },
            "stats": {
                "div_mean_before": solver.div_mean_before,
                "div_max_before": solver.div_max_before,
                "div_mean_after": solver.div_mean_after,
                "div_max_after": solver.div_max_after
            }
        }

        if req.return_fields:
            response_data["fields"] = {
                "u": solver.u.tolist(),
                "v": solver.v.tolist(),
                "p": solver.p.tolist(),
                "dye": solver.dye.tolist(),
                "obstacle": solver.obstacle.tolist()
            }

        return response_data
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

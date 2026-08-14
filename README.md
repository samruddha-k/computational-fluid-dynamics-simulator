# 2D Computational Fluid Dynamics (CFD) Simulator

An interview-friendly, interactive 2D incompressible fluid dynamics simulator built from scratch in Python using **NumPy** for numerical computations and **Pygame** for real-time visualization.

This project implements the core Eulerian fluid pipeline based on Jos Stam's Stable Fluids formulation, providing an accessible yet mathematically sound demonstration of fluid mechanics and scientific computing.

---

## Architecture Diagram

```
                              +--------------------------+
                              |      User Input / UI     |
                              | (Mouse Drag / Key Event) |
                              +------------+-------------+
                                           |
                                           v
                              +--------------------------+
                              |  Stage 1: Add Forces     |
                              |  (Velocity / Dye Pulse)  |
                              +------------+-------------+
                                           |
                                           v
                              +--------------------------+
                              |  Stage 2: Viscous Diff   |
                              | (Jacobi Relaxation Eq)   |
                              +------------+-------------+
                                           |
                                           v
                              +--------------------------+
                              | Stage 3: Velocity Advect |
                              | (Semi-Lagrangian Scheme) |
                              +------------+-------------+
                                           |
                                           v
                              +--------------------------+
                              | Stage 4: Compute Div     |
                              |  div = du/dx + dv/dy     |
                              +------------+-------------+
                                           |
                                           v
                              +--------------------------+
                              | Stage 5: Solve Pressure  |
                              | (Jacobi Poisson Solver)  |
                              +------------+-------------+
                                           |
                                           v
                              +--------------------------+
                              | Stage 6: Project Vel     |
                              |  u_new = u - grad(p)     |
                              +------------+-------------+
                                           |
                                           v
                              +--------------------------+
                              | Stage 7: Dye Advection   |
                              |  (Transport Tracer Field)|
                              +------------+-------------+
                                           |
                                           v
                              +--------------------------+
                              | Stage 8: Apply Boundaries|
                              | (Container & Obstacles)  |
                              +------------+-------------+
                                           |
                                           v
                              +--------------------------+
                              | Render RGB Heatmap & HUD |
                              +--------------------------+
```

---

## Core Navier-Stokes Formulation

The physics of incompressible, viscous flow is governed by the **Navier-Stokes Equations**:

$$\frac{\partial \mathbf{u}}{\partial t} + (\mathbf{u} \cdot \nabla)\mathbf{u} = -\frac{1}{\rho}\nabla p + \nu \nabla^2 \mathbf{u} + \mathbf{f}$$

$$\nabla \cdot \mathbf{u} = 0$$

### Breakdown of Terms:
1. **Advection $\big((\mathbf{u} \cdot \nabla)\mathbf{u}\big)$**: Transport of velocity by the velocity field itself.
2. **Pressure Gradient $(-\frac{1}{\rho}\nabla p)$**: Forces fluid from high pressure to low pressure regions.
3. **Viscosity / Diffusion $(\nu \nabla^2 \mathbf{u})$**: Internal fluid friction smoothing out velocity variations.
4. **External Forces $(\mathbf{f})$**: Mouse forces, gravity, or buoyancy.
5. **Incompressibility ($\nabla \cdot \mathbf{u} = 0$)**: Conservation of volume (fluid density remains constant everywhere).

---

## Conceptual Steps & Mathematical Explanations

### 1. What is CFD?
Computational Fluid Dynamics (CFD) is the branch of physics and scientific computing that uses numerical analysis and data structures to analyze and solve fluid flow problems.

### 2. Incompressibility ($\nabla \cdot \mathbf{u} = 0$)
Incompressible flow means that liquid volume elements cannot compress or expand. Mathematically, the divergence of the velocity field must be zero everywhere ($\text{div} = \frac{\partial u}{\partial x} + \frac{\partial v}{\partial y} = 0$).

### 3. Semi-Lagrangian Advection
Traditional Eulerian advection uses explicit forward differences ($\frac{\partial q}{\partial t} = -u \frac{\partial q}{\partial x}$), which unstable when $\Delta t$ violates the Courant-Friedrichs-Lewy (CFL) condition ($u \frac{\Delta t}{\Delta x} > 1$).

**Semi-Lagrangian Advection** solves this by stepping *backward* in time along the velocity vector to find where the particle originated $\Delta t$ seconds ago:
$$\mathbf{x}_{\text{back}} = \mathbf{x} - \mathbf{u}(\mathbf{x}) \cdot \Delta t$$
Bilinear interpolation is then used to retrieve the quantity value at $\mathbf{x}_{\text{back}}$. This makes the scheme **unconditionally stable**, preventing simulation crashes even for large mouse drag velocities.

### 4. Viscous Diffusion
Fluid friction diffuses momentum over time according to $\frac{\partial \mathbf{u}}{\partial t} = \nu \nabla^2 \mathbf{u}$. We solve this implicitly using Jacobi iterations to prevent numerical instability at higher viscosities.

### 5. Divergence & Pressure Projection
External forces and advection introduce non-zero velocity divergence ($\nabla \cdot \mathbf{u} \neq 0$). To restore incompressibility:
1. Compute field divergence $d = \frac{\partial u}{\partial x} + \frac{\partial v}{\partial y}$.
2. Solve the **Pressure Poisson Equation** $\nabla^2 p = d$ via iterative Jacobi relaxation:
   $$p_{i,j}^{k+1} = \frac{p_{i+1,j}^k + p_{i-1,j}^k + p_{i,j+1}^k + p_{i,j-1}^k - \Delta x^2 \cdot d_{i,j}}{4}$$
3. Subtract the pressure gradient from velocity (Helmholtz-Hodge projection):
   $$u \leftarrow u - \frac{\partial p}{\partial x}, \quad v \leftarrow v - \frac{\partial p}{\partial y}$$

---

---

## Repository Structure & Segregation

The project is organized into segregated `frontend` and `backend` modules for clean deployment and decoupled development:

```
├── frontend/             # Client-side Web Application
│   ├── index.html        # HTML5 Canvas & Bento UI layout
│   ├── style.css         # Modern dark mode design system & HUD styling
│   └── script.js         # JavaScript Eulerian CFD solver & Web engine
├── backend/              # Python CFD Solver & Simulation Backend
│   ├── main.py           # Pygame interactive app & Headless CLI runner
│   ├── config.py         # Simulation parameters dataclass
│   ├── benchmark.py      # Solver benchmark & scaling suite
│   ├── requirements.txt  # Backend Python dependencies
│   ├── simulation/       # Core CFD physics modules (advection, pressure, boundaries)
│   ├── visualization/    # Pygame rendering engine
│   └── tests/            # Pytest automated unit test suite
└── README.md             # Project documentation & interview guide
```

---

## Installation & Running

### 1. Frontend Web Application Deployment & Local Serve

The `frontend/` directory contains a standalone client-side web application (HTML5 Canvas + vanilla JS CFD solver). It requires no backend dependencies to serve static files.

#### Deployment Options:
- **Static Web Host (Vercel / Netlify / GitHub Pages / Cloudflare Pages)**: Point your deployment root to the `frontend/` directory.
- **Local HTTP Server**:
  ```bash
  cd frontend
  python -m http.server 8080
  # Open http://localhost:8080 in your browser!
  ```
- **Direct Browser Viewing**: Double click or open `frontend/index.html` directly in any web browser.

---

### 2. Backend Python Simulator & Headless CLI

The `backend/` directory contains the complete Python CFD physics solver engine, interactive Pygame GUI, and test suite.

#### Requirements & Setup
- Python 3.10+

Install backend dependencies:
```bash
cd backend
pip install -r requirements.txt
```

#### Running Interactive Pygame GUI App
```bash
cd backend
python main.py
```

#### Running Headless Mode & CLI Flags
```bash
cd backend
# Run headless mode for automated validation
python main.py --headless --iterations 20

# Custom grid resolution and viscosity
python main.py --nx 150 --ny 150 --viscosity 0.0005
```

#### Running Backend Unit Tests
```bash
cd backend
pytest -v
```

#### Running Performance Benchmark
```bash
cd backend
python benchmark.py
```

---

## Benchmark & Performance Scaling

Measured on a standard CPU (100 simulation steps):

| Grid Resolution | Total Grid Cells | Total Time (s) | Step Time (ms) | Max FPS | Mean Divergence |
|-----------------|------------------|----------------|----------------|---------|-----------------|
| **50 × 50**     | 2,500            | 0.379 s        | 3.79 ms        | 263.7   | 0.00017         |
| **100 × 100**   | 10,000           | 0.944 s        | 9.44 ms        | 105.9   | 0.00037         |
| **200 × 200**   | 40,000           | 4.052 s        | 40.52 ms       | 24.7    | 0.00088         |

### Key Takeaway:
Doubling grid resolution increases grid cell count 4× ($N^2$), resulting in $O(N^2 \cdot \text{iters})$ compute scaling. The **Pressure Poisson Jacobi Solver** accounts for ~75% of total step execution time.

---

## Interview Concepts

Here is a curated reference guide to help developers discuss this project confidently in technical software engineering interviews:

### Q1: Why did you choose a grid-based (Eulerian) approach over a particle-based (Lagrangian) approach?
**A**: In fluid dynamics, there are two primary reference frames:
- **Eulerian (Grid-based)**: Fixed spatial grid cells where we measure fluid velocity, pressure, and density as fluid flows through them. Ideal for continuous fluids, pressure Poisson solving, and fast vectorization.
- **Lagrangian (Particle-based, e.g. SPH)**: Discrete particles moving through space. Great for free surface splashing (e.g. water drops), but calculating spatial pressure fields requires expensive neighbor searches ($O(N \log N)$ or spatial hashing).

### Q2: What is the Navier-Stokes equation, and what do its terms represent?
**A**: The Navier-Stokes equation is Newton's second law ($F = ma$) applied to fluids. It breaks down into:
- **Change in velocity over time** ($\frac{\partial \mathbf{u}}{\partial t}$)
- **Advection / Inertia** ($(\mathbf{u} \cdot \nabla)\mathbf{u}$)
- **Pressure Gradient Force** ($-\frac{1}{\rho}\nabla p$)
- **Viscous Dissipation / Friction** ($\nu \nabla^2 \mathbf{u}$)
- **External Forces** ($\mathbf{f}$)

### Q3: What does incompressibility mean, and why is it important?
**A**: Liquids like water have nearly constant density ($\nabla \cdot \mathbf{u} = 0$). Incompressibility means that any fluid entering a cell must equal the fluid leaving it. Enforcing this prevents artificial volume accumulation or loss.

### Q4: Why is Pressure Projection necessary in an Eulerian fluid solver?
**A**: Advection and external forces disrupt the mass conservation constraint, introducing divergence ($\nabla \cdot \mathbf{u} \neq 0$). Pressure projection solves a scalar Poisson equation $\nabla^2 p = \nabla \cdot \mathbf{u}$ and subtracts $\nabla p$ from the velocity field, projecting velocity onto a divergence-free space via Helmholtz-Hodge decomposition.

### Q5: Why did you use Semi-Lagrangian Advection instead of explicit finite differences?
**A**: Explicit forward Euler advection requires satisfying the CFL condition ($u \frac{\Delta t}{\Delta x} \le 1$). If a user drags the mouse fast, explicit schemes blow up (overflow to infinity). Semi-Lagrangian advection works backward in time and uses bilinear interpolation, making it unconditionally stable regardless of velocity magnitude.

### Q6: What is numerical diffusion, and why does Semi-Lagrangian advection introduce it?
**A**: Bilinear interpolation acts as a low-pass filter, averaging values from neighboring grid cells during backtracking. Over time, this smooths out sharp features and artificially dissipates energy—a phenomenon known as **numerical diffusion**.

### Q7: Why use Jacobi iteration for the Pressure Poisson solver?
**A**: Jacobi iteration is simple, matrix-free, and easy to vectorize using NumPy index slices. While it requires many iterations to resolve low-frequency error modes compared to Multigrid or Conjugate Gradient solvers, it is unconditionally stable and easy to explain.

### Q8: What happens when pressure iterations are increased?
**A**: Increasing pressure iterations reduces velocity field divergence closer to zero, resulting in more rigid, realistic fluid swirls and vortex preservation. However, it increases computation time linearly.

### Q9: What are the main limitations of this simulator?
1. **Collocated Grid**: Staggered MAC grids prevent grid-scale pressure-velocity decoupling ("checkerboard artifact").
2. **2D Flow**: Real fluids exhibit 3D vortex stretching ($\omega \cdot \nabla \mathbf{u}$).
3. **Jacobi Convergence**: High-resolution grids require hundreds of iterations for global pressure waves to propagate.

### Q10: How could this simulator be accelerated using GPU computing?
**A**: Stencil operations like Jacobi iterations and bilinear interpolations are embarrassingly parallel. Implementing the grid kernels in CUDA/OpenCL, Taichi, or PyTorch tensors would allow running $1000 \times 1000$ grids at 60+ FPS on contemporary GPUs.

---

## Future Improvements

1. **Staggered MAC Grid**: Store velocity components on cell edges ($u$ on vertical edges, $v$ on horizontal edges) to eliminate checkerboard artifacts.
2. **Multigrid Pressure Solver**: Implement V-cycle Multigrid to solve Poisson equation in $O(N)$ operations instead of $O(N \cdot \text{iters})$.
3. **Vorticity Confinement**: Add a vorticity boosting term to compensate for numerical diffusion and preserve crisp turbulent eddies.
4. **GPU Acceleration**: Re-implement solver kernels using PyTorch GPU tensors or Taichi for real-time 4K grid simulation.

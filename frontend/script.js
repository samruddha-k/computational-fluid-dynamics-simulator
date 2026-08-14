/**
 * script.js - 2D Computational Fluid Dynamics (CFD) Simulator Web Application
 * Fully vectorized JS implementation using Float32Arrays and HTML5 Canvas ImageData.
 */

class CFDSolver {
  constructor(nx = 100, ny = 100) {
    this.nx = nx;
    this.ny = ny;
    this.size = nx * ny;

    this.dx = 1.0;
    this.dt = 0.1;
    this.viscosity = 0.0001;
    this.pressureIterations = 40;
    this.diffusionIterations = 20;
    this.dyeDecay = 0.998;

    // Grid State Arrays (Float32Array for maximum JS performance)
    this.u = new Float32Array(this.size);         // Horizontal velocity
    this.v = new Float32Array(this.size);         // Vertical velocity
    this.p = new Float32Array(this.size);         // Pressure
    this.dye = new Float32Array(this.size);       // Tracer dye density
    this.div = new Float32Array(this.size);       // Divergence
    this.obstacle = new Uint8Array(this.size);    // Solid obstacle mask (1 = solid, 0 = fluid)

    // Divergence Statistics
    this.divMeanBefore = 0.0;
    this.divMaxBefore = 0.0;
    this.divMeanAfter = 0.0;
    this.divMaxAfter = 0.0;
  }

  reset() {
    this.u.fill(0);
    this.v.fill(0);
    this.p.fill(0);
    this.dye.fill(0);
    this.div.fill(0);
  }

  resize(nx, ny) {
    this.nx = nx;
    this.ny = ny;
    this.size = nx * ny;
    this.u = new Float32Array(this.size);
    this.v = new Float32Array(this.size);
    this.p = new Float32Array(this.size);
    this.dye = new Float32Array(this.size);
    this.div = new Float32Array(this.size);
    this.obstacle = new Uint8Array(this.size);
  }

  idx(x, y) {
    return y * this.nx + x;
  }

  addForce(x, y, fx, fy, radius = 4) {
    const minX = Math.max(0, x - radius);
    const maxX = Math.min(this.nx - 1, x + radius);
    const minY = Math.max(0, y - radius);
    const maxY = Math.min(this.ny - 1, y + radius);

    for (let ry = minY; ry <= maxY; ry++) {
      for (let rx = minX; rx <= maxX; rx++) {
        const distSq = (rx - x) ** 2 + (ry - y) ** 2;
        if (distSq <= radius ** 2) {
          const factor = 1.0 - Math.sqrt(distSq) / (radius + 1);
          const i = this.idx(rx, ry);
          if (!this.obstacle[i]) {
            this.u[i] += fx * factor;
            this.v[i] += fy * factor;
          }
        }
      }
    }
  }

  addDye(x, y, amount = 3.0, radius = 4) {
    const minX = Math.max(0, x - radius);
    const maxX = Math.min(this.nx - 1, x + radius);
    const minY = Math.max(0, y - radius);
    const maxY = Math.min(this.ny - 1, y + radius);

    for (let ry = minY; ry <= maxY; ry++) {
      for (let rx = minX; rx <= maxX; rx++) {
        const distSq = (rx - x) ** 2 + (ry - y) ** 2;
        if (distSq <= radius ** 2) {
          const factor = 1.0 - Math.sqrt(distSq) / (radius + 1);
          const i = this.idx(rx, ry);
          if (!this.obstacle[i]) {
            this.dye[i] = Math.min(5.0, this.dye[i] + amount * factor);
          }
        }
      }
    }
  }

  setObstacleRect(x0, y0, x1, y1, isSolid = true) {
    const minX = Math.max(0, Math.min(x0, x1));
    const maxX = Math.min(this.nx - 1, Math.max(x0, x1));
    const minY = Math.max(0, Math.min(y0, y1));
    const maxY = Math.min(this.ny - 1, Math.max(y0, y1));

    for (let ry = minY; ry <= maxY; ry++) {
      for (let rx = minX; rx <= maxX; rx++) {
        const i = this.idx(rx, ry);
        this.obstacle[i] = isSolid ? 1 : 0;
        if (isSolid) {
          this.u[i] = 0;
          this.v[i] = 0;
          this.dye[i] = 0;
        }
      }
    }
  }

  // Stage 3: Semi-Lagrangian Advection
  advect(field) {
    const out = new Float32Array(this.size);
    const dt0 = this.dt / this.dx;

    for (let y = 0; y < this.ny; y++) {
      for (let x = 0; x < this.nx; x++) {
        const i = this.idx(x, y);
        if (this.obstacle[i]) continue;

        // Backtrack coordinate
        let xBack = x - this.u[i] * dt0;
        let yBack = y - this.v[i] * dt0;

        // Clamp to domain bounds
        if (xBack < 0.5) xBack = 0.5;
        if (xBack > this.nx - 1.5) xBack = this.nx - 1.5;
        if (yBack < 0.5) yBack = 0.5;
        if (yBack > this.ny - 1.5) yBack = this.ny - 1.5;

        // Bilinear interpolation
        const x0 = Math.floor(xBack);
        const x1 = x0 + 1;
        const y0 = Math.floor(yBack);
        const y1 = y0 + 1;

        const wx = xBack - x0;
        const wy = yBack - y0;

        const q00 = field[this.idx(x0, y0)];
        const q10 = field[this.idx(x1, y0)];
        const q01 = field[this.idx(x0, y1)];
        const q11 = field[this.idx(x1, y1)];

        out[i] = (1 - wx) * (1 - wy) * q00 +
                 wx * (1 - wy) * q10 +
                 (1 - wx) * wy * q01 +
                 wx * wy * q11;
      }
    }
    return out;
  }

  // Stage 4: Divergence Computation
  computeDivergence() {
    let sumDiv = 0;
    let maxDiv = 0;
    let count = 0;

    for (let y = 1; y < this.ny - 1; y++) {
      for (let x = 1; x < this.nx - 1; x++) {
        const i = this.idx(x, y);
        if (this.obstacle[i]) {
          this.div[i] = 0;
          continue;
        }

        const du = (this.u[this.idx(x + 1, y)] - this.u[this.idx(x - 1, y)]) / (2.0 * this.dx);
        const dv = (this.v[this.idx(x, y + 1)] - this.v[this.idx(x, y - 1)]) / (2.0 * this.dx);
        const d = du + dv;

        this.div[i] = d;
        const absD = Math.abs(d);
        sumDiv += absD;
        if (absD > maxDiv) maxDiv = absD;
        count++;
      }
    }
    return { mean: count > 0 ? sumDiv / count : 0, max: maxDiv };
  }

  // Stage 5: Solve Pressure Poisson Equation
  solvePressure() {
    const pNew = new Float32Array(this.size);
    pNew.set(this.p);
    const dx2 = this.dx * this.dx;

    for (let iter = 0; iter < this.pressureIterations; iter++) {
      const pOld = pNew.slice();

      for (let y = 1; y < this.ny - 1; y++) {
        for (let x = 1; x < this.nx - 1; x++) {
          const i = this.idx(x, y);
          if (this.obstacle[i]) continue;

          pNew[i] = 0.25 * (
            pOld[this.idx(x + 1, y)] +
            pOld[this.idx(x - 1, y)] +
            pOld[this.idx(x, y + 1)] +
            pOld[this.idx(x, y - 1)] -
            dx2 * this.div[i]
          );
        }
      }

      // Enforce Neumann boundary conditions dp/dn = 0
      for (let x = 0; x < this.nx; x++) {
        pNew[this.idx(x, 0)] = pNew[this.idx(x, 1)];
        pNew[this.idx(x, this.ny - 1)] = pNew[this.idx(x, this.ny - 2)];
      }
      for (let y = 0; y < this.ny; y++) {
        pNew[this.idx(0, y)] = pNew[this.idx(1, y)];
        pNew[this.idx(this.nx - 1, y)] = pNew[this.idx(this.nx - 2, y)];
      }
    }
    this.p.set(pNew);
  }

  // Stage 6: Pressure Projection
  projectVelocity() {
    for (let y = 1; y < this.ny - 1; y++) {
      for (let x = 1; x < this.nx - 1; x++) {
        const i = this.idx(x, y);
        if (this.obstacle[i]) continue;

        const dpdx = (this.p[this.idx(x + 1, y)] - this.p[this.idx(x - 1, y)]) / (2.0 * this.dx);
        const dpdy = (this.p[this.idx(x, y + 1)] - this.p[this.idx(x, y - 1)]) / (2.0 * this.dx);

        this.u[i] -= dpdx;
        this.v[i] -= dpdy;
      }
    }
  }

  // Stage 8: Boundary Conditions
  applyBoundaries() {
    // Outer walls zero normal velocity
    for (let y = 0; y < this.ny; y++) {
      this.u[this.idx(0, y)] = 0;
      this.u[this.idx(this.nx - 1, y)] = 0;
    }
    for (let x = 0; x < this.nx; x++) {
      this.v[this.idx(x, 0)] = 0;
      this.v[this.idx(x, this.ny - 1)] = 0;
    }

    // Interior obstacles
    for (let i = 0; i < this.size; i++) {
      if (this.obstacle[i]) {
        this.u[i] = 0;
        this.v[i] = 0;
        this.dye[i] = 0;
      }
    }
  }

  // Full CFD Step Execution Pipeline
  step() {
    // 1. Advect velocity
    this.u = this.advect(this.u);
    this.v = this.advect(this.v);
    this.applyBoundaries();

    // 2. Divergence & Pressure Projection
    const statsBefore = this.computeDivergence();
    this.divMeanBefore = statsBefore.mean;
    this.divMaxBefore = statsBefore.max;

    this.solvePressure();
    this.projectVelocity();
    this.applyBoundaries();

    const statsAfter = this.computeDivergence();
    this.divMeanAfter = statsAfter.mean;
    this.divMaxAfter = statsAfter.max;

    // 3. Advect dye tracer
    this.dye = this.advect(this.dye);
    this.applyBoundaries();

    // 4. Slight dye dissipation over time
    if (this.dyeDecay < 1.0) {
      for (let i = 0; i < this.size; i++) {
        this.dye[i] *= this.dyeDecay;
      }
    }
  }
}

// GUI Controller & Renderer
class App {
  constructor() {
    this.canvas = document.getElementById("fluidCanvas");
    this.ctx = this.canvas.getContext("2d");
    this.solver = new CFDSolver(100, 100);

    this.isPaused = false;
    this.showVectors = false;
    this.colorPreset = "neon";

    this.isMouseDown = false;
    this.mouseButton = 0; // 0=Left, 2=Right
    this.lastMouseX = 0;
    this.lastMouseY = 0;

    this.fps = 0;
    this.frameCount = 0;
    this.lastFpsTime = performance.now();

    this.engineMode = "js"; // "js" or "api"
    this.isApiPending = false;

    this.initLut();
    this.bindEvents();
    this.loadPreset("obstacle");
    this.checkApiHealth();
    this.loop();
  }

  async checkApiHealth() {
    try {
      const res = await fetch("/api/health");
      if (res.ok) {
        const data = await res.json();
        console.log("Python FastAPI engine detected:", data);
        const statusEl = document.getElementById("statusText");
        if (statusEl && this.engineMode === "api") {
          statusEl.innerText = "PYTHON FASTAPI ENGINE ACTIVE";
        }
      }
    } catch (err) {
      console.log("Local browser JS engine active (API unavailable).");
    }
  }

  initLut() {
    this.luts = {
      neon: this.createGradientLut([
        [10, 15, 30],
        [0, 140, 220],
        [0, 230, 180],
        [255, 220, 100],
        [255, 255, 255]
      ]),
      fire: this.createGradientLut([
        [15, 5, 10],
        [180, 20, 40],
        [255, 120, 0],
        [255, 230, 50],
        [255, 255, 255]
      ]),
      emerald: this.createGradientLut([
        [5, 15, 10],
        [0, 160, 100],
        [0, 230, 200],
        [200, 255, 220],
        [255, 255, 255]
      ]),
      monochrome: this.createGradientLut([
        [10, 10, 15],
        [80, 90, 110],
        [160, 175, 200],
        [230, 240, 255],
        [255, 255, 255]
      ])
    };
  }

  createGradientLut(stops) {
    const lut = new Uint8ClampedArray(256 * 3);
    for (let i = 0; i < 256; i++) {
      const t = i / 255;
      const numStops = stops.length - 1;
      const idx = Math.min(Math.floor(t * numStops), numStops - 1);
      const localT = (t * numStops) - idx;

      const c1 = stops[idx];
      const c2 = stops[idx + 1];

      lut[i * 3 + 0] = Math.round(c1[0] + (c2[0] - c1[0]) * localT);
      lut[i * 3 + 1] = Math.round(c1[1] + (c2[1] - c1[1]) * localT);
      lut[i * 3 + 2] = Math.round(c1[2] + (c2[2] - c1[2]) * localT);
    }
    return lut;
  }

  bindEvents() {
    // Controls Inputs
    document.getElementById("engineModeSelect")?.addEventListener("change", (e) => {
      this.engineMode = e.target.value;
      const statusEl = document.getElementById("statusText");
      if (statusEl) {
        statusEl.innerText = this.engineMode === "api" ? "PYTHON FASTAPI ENGINE ACTIVE" : "BROWSER JS ENGINE ACTIVE";
      }
    });

    document.getElementById("btnPlayPause").addEventListener("click", () => {
      this.isPaused = !this.isPaused;
      document.getElementById("btnPlayPause").innerText = this.isPaused ? "▶ UNFREEZE" : "⏸ FREEZE";
    });

    document.getElementById("btnReset").addEventListener("click", () => this.solver.reset());
    document.getElementById("btnClearObs").addEventListener("click", () => this.solver.obstacle.fill(0));

    document.getElementById("resolutionSelect").addEventListener("change", (e) => {
      const res = parseInt(e.target.value);
      this.solver.resize(res, res);
    });

    document.getElementById("presetSelect").addEventListener("change", (e) => {
      this.loadPreset(e.target.value);
    });

    document.getElementById("colorPresetSelect").addEventListener("change", (e) => {
      this.colorPreset = e.target.value;
    });

    document.getElementById("viscositySlider").addEventListener("input", (e) => {
      const v = parseFloat(e.target.value);
      this.solver.viscosity = v;
      document.getElementById("viscosityVal").innerText = v.toFixed(4);
    });

    document.getElementById("iterSlider").addEventListener("input", (e) => {
      const iter = parseInt(e.target.value);
      this.solver.pressureIterations = iter;
      document.getElementById("iterVal").innerText = iter;
    });

    document.getElementById("chkVectors").addEventListener("change", (e) => {
      this.showVectors = e.target.checked;
    });

    // Canvas Interaction Mouse Events
    this.canvas.addEventListener("mousedown", (e) => {
      this.isMouseDown = true;
      this.mouseButton = e.button;
      const rect = this.canvas.getBoundingClientRect();
      this.lastMouseX = e.clientX - rect.left;
      this.lastMouseY = e.clientY - rect.top;
      this.handleMouseInteract(this.lastMouseX, this.lastMouseY, 0, 0);
    });

    window.addEventListener("mouseup", () => {
      this.isMouseDown = false;
    });

    this.canvas.addEventListener("mousemove", (e) => {
      if (!this.isMouseDown) return;
      const rect = this.canvas.getBoundingClientRect();
      const currX = e.clientX - rect.left;
      const currY = e.clientY - rect.top;
      const dx = currX - this.lastMouseX;
      const dy = currY - this.lastMouseY;

      this.handleMouseInteract(currX, currY, dx, dy);
      this.lastMouseX = currX;
      this.lastMouseY = currY;
    });

    // Prevent context menu on right click inside canvas
    this.canvas.addEventListener("contextmenu", (e) => e.preventDefault());
  }

  handleMouseInteract(canvasX, canvasY, dx, dy) {
    const gx = Math.floor((canvasX / this.canvas.clientWidth) * this.solver.nx);
    const gy = Math.floor((canvasY / this.canvas.clientHeight) * this.solver.ny);

    if (gx < 0 || gx >= this.solver.nx || gy < 0 || gy >= this.solver.ny) return;

    if (this.mouseButton === 0) {
      // Left Click: Inject dye + velocity force
      const forceScale = 0.4;
      this.solver.addForce(gx, gy, dx * forceScale, dy * forceScale, 4);
      this.solver.addDye(gx, gy, 3.5, 4);
    } else if (this.mouseButton === 2) {
      // Right Click: Draw solid obstacle
      this.solver.setObstacleRect(gx - 2, gy - 2, gx + 2, gy + 2, true);
    } else if (this.mouseButton === 1) {
      // Middle Click: Erase obstacle
      this.solver.setObstacleRect(gx - 3, gy - 3, gx + 3, gy + 3, false);
    }
  }

  loadPreset(presetName) {
    this.solver.reset();
    this.solver.obstacle.fill(0);

    const nx = this.solver.nx;
    const ny = this.solver.ny;

    if (presetName === "obstacle") {
      // Square block obstacle in center with steady fluid jet on left wall
      this.solver.setObstacleRect(
        Math.floor(nx * 0.45), Math.floor(ny * 0.4),
        Math.floor(nx * 0.55), Math.floor(ny * 0.6),
        true
      );
      this.solver.addDye(Math.floor(nx * 0.15), Math.floor(ny * 0.5), 5.0, 6);
      this.solver.addForce(Math.floor(nx * 0.15), Math.floor(ny * 0.5), 15.0, 0.0, 6);
    } else if (presetName === "jets") {
      // Colliding fluid streams
      this.solver.addDye(Math.floor(nx * 0.2), Math.floor(ny * 0.2), 5.0, 6);
      this.solver.addForce(Math.floor(nx * 0.2), Math.floor(ny * 0.2), 12.0, 12.0, 6);

      this.solver.addDye(Math.floor(nx * 0.8), Math.floor(ny * 0.8), 5.0, 6);
      this.solver.addForce(Math.floor(nx * 0.8), Math.floor(ny * 0.8), -12.0, -12.0, 6);
    } else if (presetName === "vortex") {
      // Circle obstacle with high speed jet
      const cx = Math.floor(nx * 0.35);
      const cy = Math.floor(ny * 0.5);
      const r = Math.floor(nx * 0.08);

      for (let y = 0; y < ny; y++) {
        for (let x = 0; x < nx; x++) {
          if ((x - cx) ** 2 + (y - cy) ** 2 <= r ** 2) {
            this.solver.obstacle[this.solver.idx(x, y)] = 1;
          }
        }
      }

      this.solver.addDye(Math.floor(nx * 0.1), Math.floor(ny * 0.5), 5.0, 8);
      this.solver.addForce(Math.floor(nx * 0.1), Math.floor(ny * 0.5), 20.0, 0.0, 8);
    }
  }

  render() {
    const width = this.canvas.width;
    const height = this.canvas.height;
    const nx = this.solver.nx;
    const ny = this.solver.ny;

    const imgData = this.ctx.createImageData(nx, ny);
    const data = imgData.data;
    const lut = this.luts[this.colorPreset] || this.luts.neon;

    // Render fluid dye & obstacles
    for (let i = 0; i < this.solver.size; i++) {
      const pixelIdx = i * 4;

      if (this.solver.obstacle[i]) {
        data[pixelIdx + 0] = 50;
        data[pixelIdx + 1] = 60;
        data[pixelIdx + 2] = 85;
        data[pixelIdx + 3] = 255;
      } else {
        const val = Math.min(1.0, this.solver.dye[i] / 3.0);
        const lutIdx = Math.floor(val * 255) * 3;

        data[pixelIdx + 0] = lut[lutIdx + 0];
        data[pixelIdx + 1] = lut[lutIdx + 1];
        data[pixelIdx + 2] = lut[lutIdx + 2];
        data[pixelIdx + 3] = 255;
      }
    }

    // Scale ImageData to canvas using offscreen rendering
    const offscreen = document.createElement("canvas");
    offscreen.width = nx;
    offscreen.height = ny;
    const offCtx = offscreen.getContext("2d");
    offCtx.putImageData(imgData, 0, 0);

    this.ctx.imageSmoothingEnabled = true;
    this.ctx.drawImage(offscreen, 0, 0, width, height);

    // Overlay Velocity Vector Arrows
    if (this.showVectors) {
      this.renderVectors();
    }
  }

  renderVectors() {
    const nx = this.solver.nx;
    const ny = this.solver.ny;
    const cellW = this.canvas.width / nx;
    const cellH = this.canvas.height / ny;
    const stride = Math.max(3, Math.floor(nx / 25));

    this.ctx.strokeStyle = "rgba(255, 69, 0, 0.85)";
    this.ctx.lineWidth = 1;

    for (let y = 0; y < ny; y += stride) {
      for (let x = 0; x < nx; x += stride) {
        const i = this.solver.idx(x, y);
        if (this.solver.obstacle[i]) continue;

        const uVal = this.solver.u[i];
        const vVal = this.solver.v[i];
        const speed = Math.hypot(uVal, vVal);

        if (speed > 0.05) {
          const cx = (x + 0.5) * cellW;
          const cy = (y + 0.5) * cellH;
          const scale = 4.0;

          this.ctx.beginPath();
          this.ctx.moveTo(cx, cy);
          this.ctx.lineTo(cx + uVal * scale, cy + vVal * scale);
          this.ctx.stroke();
        }
      }
    }
  }

  updateHud() {
    document.getElementById("hudFps").innerText = this.fps.toFixed(1);
    document.getElementById("hudGrid").innerText = `${this.solver.nx} × ${this.solver.ny}`;
    document.getElementById("hudDiv").innerText = this.solver.divMeanAfter.toFixed(5);
    document.getElementById("hudMaxDiv").innerText = this.solver.divMaxAfter.toFixed(5);
  }

  async stepApi() {
    if (this.isApiPending) return;
    this.isApiPending = true;

    try {
      const payload = {
        nx: this.solver.nx,
        ny: this.solver.ny,
        viscosity: this.solver.viscosity,
        pressure_iterations: this.solver.pressureIterations,
        steps: 1,
        return_fields: true
      };

      const res = await fetch("/api/simulate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload)
      });

      if (res.ok) {
        const data = await res.json();
        if (data.fields) {
          // Update solver fields from Python backend output
          for (let y = 0; y < this.solver.ny; y++) {
            for (let x = 0; x < this.solver.nx; x++) {
              const i = this.solver.idx(x, y);
              this.solver.u[i] = data.fields.u[y][x];
              this.solver.v[i] = data.fields.v[y][x];
              this.solver.p[i] = data.fields.p[y][x];
              this.solver.dye[i] = data.fields.dye[y][x];
              this.solver.obstacle[i] = data.fields.obstacle[y][x] ? 1 : 0;
            }
          }
        }
        if (data.stats) {
          this.solver.divMeanAfter = data.stats.div_mean_after;
          this.solver.divMaxAfter = data.stats.div_max_after;
        }
      }
    } catch (err) {
      console.warn("API simulation step failed, falling back to local JS engine:", err);
    } finally {
      this.isApiPending = false;
    }
  }

  loop() {
    const now = performance.now();
    this.frameCount++;
    if (now - this.lastFpsTime >= 1000) {
      this.fps = (this.frameCount * 1000) / (now - this.lastFpsTime);
      this.frameCount = 0;
      this.lastFpsTime = now;
      this.updateHud();
    }

    if (!this.isPaused) {
      if (this.engineMode === "api") {
        this.stepApi();
      } else {
        this.solver.step();
      }
    }

    this.render();
    requestAnimationFrame(() => this.loop());
  }
}

// Launch application on DOM Ready
window.addEventListener("DOMContentLoaded", () => {
  window.app = new App();
});

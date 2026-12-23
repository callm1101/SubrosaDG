<div align="center">

<img src="docs/assets/subrosadg-logo.png" alt="SubrosaDG Logo" width="260" />

# SubrosaDG

**A Header-Only C++26 High-Order Discontinuous Galerkin CFD Solver for CPUs and Multi-Vendor GPUs**

[![C++26](https://img.shields.io/badge/C%2B%2B-26-00599C?logo=cplusplus&logoColor=white)](CMakeLists.txt)
[![Backends](https://img.shields.io/badge/Backends-oneTBB%20%7C%20SYCL%20%7C%20CUDA%20%7C%20ROCm-76B900)](CMakePresets.json)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

[Showcase](#showcase) · [Highlights](#highlights) · [Capabilities](#capabilities) · [Performance](#gpu-performance) · [Quick Start](#quick-start) · [Documentation](#documentation) · [Roadmap](#roadmap)

</div>

---

SubrosaDG is an open-source computational fluid dynamics (CFD) solver built on the **high-order discontinuous Galerkin (DG)** method. Written as a pure compile-time C++26 template library, it eliminates virtual dispatch on the hot path and pairs **Eigen + oneTBB** on CPUs with a portable **SYCL 2020** backend targeting **Intel, NVIDIA, and AMD GPUs**.

## Showcase

<table>
  <tr>
    <td align="center" width="50%">
      <!-- Replace with MP4/GIF/PNG for examples/pbt_3d_incns.cpp -->
      <br />
      <em>[ Animation / Image Placeholder: 3D Pitched-Blade Turbine Mixer ]</em>
      <br /><br />
      <strong>3D Pitched-Blade Turbine Mixer</strong> (<a href="examples/pbt_3d_incns.cpp"><code>pbt_3d_incns.cpp</code></a>)<br />
      <sub>Hybrid Tet/Pyr/Hex · ALE Sliding Interface · Weakly Compressible NS (BR2 + SSPRK3)</sub>
    </td>
    <td align="center" width="50%">
      <img src="https://github.com/user-attachments/assets/d154d780-764a-4140-a729-ab226e1a2164" alt="2D Rayleigh–Bénard Thermal Convection (P5 Spectral DNS, Temperature Field)" width="100%" /><br />
      <strong>2D Rayleigh–Bénard Convection</strong> (<a href="examples/rayleighbenard_2d_incns.cpp"><code>rayleighbenard_2d_incns.cpp</code></a>)<br />
      <sub>2D P5 Spectral DNS · Temperature Field · Ra = 10⁸, Pr = 0.71 · Boussinesq (TRRS + BR2)</sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <!-- Replace with MP4/GIF/PNG for examples/delta_3d_cns.cpp -->
      <br />
      <em>[ Animation / Image Placeholder: 3D Slender Delta Wing ]</em>
      <br /><br />
      <strong>3D Slender Delta Wing</strong> (<a href="examples/delta_3d_cns.cpp"><code>delta_3d_cns.cpp</code></a>)<br />
      <sub>3D Compressible NS · Ma = 0.3, AoA = 12.5°, Re = 4000 · HLLC + BR2</sub>
    </td>
    <td align="center" width="50%">
      <img src="https://github.com/user-attachments/assets/9c9888e2-6efb-4892-884e-c11a366951b8" alt="Interactive Braille TUI Residual Monitor on RTX 4090" width="100%" /><br />
      <strong>Interactive Terminal UI</strong> (<a href="src/View/CommandLine.cpp"><code>CommandLine.cpp</code></a>)<br />
      <sub>Real-Time ANSI/Braille Residual Curves · Structured Agent JSONL Mode</sub>
    </td>
  </tr>
</table>

## Highlights

- **Zero-Overhead Compile-Time C++26 Architecture** — Header-only CMake `INTERFACE` library parameterized by `SimulationControl` policies (`SolveControl`, `NumericalControl`, and equation bundles) with compile-time element dispatch and zero virtual calls in solver loops.
- **High-Order Hybrid & Rotating Meshes** — Arbitrary-order `P1`–`P5` isoparametric curved elements (including Bergot pyramids) with ALE rigid-body rotation, cached non-conforming sliding interfaces, and zero-runtime-cost Skilling Hilbert reordering + deterministic face sorting.
- **Portable CPU & Multi-Vendor GPU Execution** — Column-major Eigen AoS + oneTBB on CPUs; SYCL 2020 kernels in FP64/FP32 built on three-tier USM layouts (`BlockedSoA` AoSoA `B = 4`, 32 B sector-aligned `FaceContiguousArray`), unified `ElementWorkGroup<4, T_e>`, bank-conflict-free `SharedMatrix` / `SharedFaceStaging`, and target-derived shared-memory budgets across Intel, NVIDIA, and AMD GPUs.
- **End-to-End High-Order Workflow** — Native arbitrary-order VTK Lagrange `.vtu` export (parallel LZ4 compression, integrated wall `Force`), asynchronous Zstandard `.zst` checkpoints (`LastStep` / `LowOrder`), full-screen Braille TUI, and structured Agent JSONL output.

## Capabilities

| Category | Supported Features |
|---|---|
| **Dimensions & Elements** | 1D (`Line`), 2D (`Triangle`, `Quadrangle`, hybrid), 3D (`Tetrahedron`, `Pyramid`, `Hexahedron`, hybrid); isoparametric curvilinear `P1`–`P5` nodal Lagrange basis via Gmsh |
| **Governing Equations** | Compressible Euler & Navier–Stokes (`IdealGas`, `Constant` / `Sutherland` transport); Weakly Compressible Euler & Navier–Stokes (`WeakCompressibleFluid`, optional `Boussinesq` buoyancy source term) |
| **Numerical Fluxes** | Convective: `Central`, `LaxFriedrichs`, `Roe`, `HLLC`, `TRRS` · Viscous: `BR1`, `BR2` (strong-form volume gradients, rank-1 face-gradient compression, forward-fused lifting) |
| **Time Integration & ALE** | `ForwardEuler`, `HeunRK2`, `SSPRK3` · ALE rigid-body rotation and non-conforming sliding interfaces with angular-envelope candidate caching |
| **Boundary Conditions** | `RiemannFarfield`, `VelocityInflow`, `PressureOutflow`, `AdiabaticSlipWall`, `AdiabaticNonSlipWall`, `IsoThermalNonSlipWall` (`Steady` / `TimeVarying`), `Periodic` |
| **Compute & I/O** | CPU (`Eigen` + `oneTBB`), GPU (`SYCL` / `CUDA` / `ROCm`, FP64 & FP32) · Async `.zst` checkpoints, arbitrary-order `.vtu` (LZ4, `Vorticity`, `QCriterion`, `Lambda2`, wall `Force`), `Tui` & `Agent` CLI |

Browse [`examples/`](examples/) for 35 ready-to-run cases spanning 1D–3D Euler/NS, curved airfoils, buoyancy convection, and rotating turbomachinery.

## GPU Performance

SubrosaDG's SYCL 2020 backend co-designs memory layouts, work-group geometry, and kernel fusion around high-order DG arithmetic intensity and target-derived shared-memory budgets:

- **Three-tier USM layout & mesh locality** — Blocked AoSoA (`BlockedSoA`, `B = 4`) aligned 1:1 with `ElementWorkGroup<4, T_e>` yields coalesced 32 B sectors and 128 B cache-line contractions, while 32 B sector-aligned `FaceContiguousArray` buffers with explicit zero-padding eliminate partial-sector Read-For-Ownership (RFO) traffic on unstructured face writes. Initialization-time per-zone Skilling Hilbert reordering and deterministic face sorting further cluster L1/L2 reuse at zero runtime cost.
- **Operator fusion & zero spills** — Quadrature-tiled volume flux/source fusion, strong-form volume gradients, rank-1 face-gradient compression (`d×` less face-gradient memory), and forward-fused BR1/BR2 lifting eliminate persistent intermediate fields and execute all 17 per-stage kernels with **strictly zero local-stack spills** and `< 0.2%` host launch overhead via an asynchronous in-order SYCL queue.
- **Verified algebraic fidelity** — FP64 CUDA GPU solutions match the Host CPU backend to O(10⁻¹⁶) relative L² across `p = 1`–`5`, BR1/BR2, hybrid meshes, and inviscid Euler, while non-CUDA SYCL (`spir64_x86_64` OpenCL) agrees to O(10⁻¹⁵).

<div align="center">
  <img src="docs/assets/sycl-memory-layout.png" alt="Host Eigen AoS vs. Device SYCL BlockedSoA (B=4) and FaceContiguousArray Memory Layouts" width="100%" />
  <br />
  <sub><strong>Host vs. Device Memory Layouts</strong> — Per-element column-major Eigen AoS on CPU paired with SYCL Tier 1 <code>BlockedSoA</code> (AoSoA <em>B</em> = 4, compile-time strides) and Tier 2 32 B sector-aligned <code>FaceContiguousArray</code> (zero RFO).</sub>
</div>

<br />

On the 3D rotating-sphere benchmark (`rotatingsphere_3d_incns`, 29,524 hexahedra, `p = 3`, BR2 + SSPRK3), empirical Roofline profiling on **NVIDIA RTX 4090** (`sm_89`) and **NVIDIA A100-SXM4-40GB** (`sm_80`) confirms three clean regimes: quadrature-tiled volume operators (`VolQuad`, `VolGrad`, AI ≈ 25–27 FLOP/B) saturate RTX 4090's FP64 pipeline (`1,291–1,345 GFLOP/s`, 95.9%–98.5% peak) and reach `2,718–3,923 GFLOP/s` on A100; surface fluxes (`IntAdjQuad`, `IntAdjGrad`) and fused `BR2Grad` occupy the `2.3–5.8 FLOP/B` transition band between the two GPUs' DFMA ridge points (`1.54` vs. `6.55`); and dense inverse-mass RK updates (`RKUpd`, AI ≈ 1.3 FLOP/B) remain memory-bandwidth-bound. On A100 (`p = 3`), ALE rotation and sliding-interface exchange take just `2.4%` of step time.

<div align="center">
  <img src="docs/assets/sycl-roofline.png" alt="Empirical FP64 Roofline on RTX 4090 vs. A100-SXM4-40GB (p=3)" width="90%" />
  <br />
  <sub><strong>Empirical FP64 Roofline (<code>rotatingsphere_3d_incns</code>, <em>p</em> = 3)</strong> — RTX 4090 (filled) vs. A100-SXM4-40GB (open) across Volume, Surface, and Mass / BR2 operators.</sub>
</div>

<br />

See [`docs/develop-note/sections/12-matrix-formulation-and-variable-storage.tex`](docs/develop-note/sections/12-matrix-formulation-and-variable-storage.tex) and [`docs/develop-note/sections/13-sycl-gpu-optimization.tex`](docs/develop-note/sections/13-sycl-gpu-optimization.tex) (built from [`docs/develop-note/develop-note.tex`](docs/develop-note/develop-note.tex)) for the full memory layout specification, Nsight Compute Roofline profile, cross-hardware benchmarks, and higher-order algorithmic outlook.

## Quick Start

### Prerequisites

- **Linux (Ubuntu / Fedora)** with Intel oneAPI DPC++/C++ Compiler (`icpx` >= 2024.0 with C++26 support), IntelSYCL, and oneTBB (required for both CPU and GPU builds)
- **CMake** >= 3.31, **Ninja**, `lld`, and **vcpkg** (`VCPKG_ROOT` set; dependencies in [`vcpkg.json`](vcpkg.json) are resolved automatically)
- **Containerized setup**: a ready-to-use environment is provided under [`.devcontainer/`](.devcontainer/)

### Build and Run an Example

```bash
# Initialize the Intel oneAPI environment
source /opt/intel/oneapi/setvars.sh

# Configure Release build for CPU (or use sycl-release / cuda-release / rocm-release for GPUs)
cmake --preset cpu-release
# Example GPU override:
# cmake --preset cuda-release -DSUBROSA_DG_CUDA_ARCH=sm_80

# Build and run a single case (35 cases available under examples/)
cmake --build --preset cpu-release --target vortex_2d_ceuler --parallel
./build/cpu-release/bin/vortex_2d_ceuler
```

## Documentation

| Document | Scope |
|---|---|
| [`ARCHITECTURE.md`](ARCHITECTURE.md) | Layered module map, compile-time wiring, simulation lifecycle, Host/Device boundary, and solver extension checklist |
| [`docs/develop-note/develop-note.tex`](docs/develop-note/develop-note.tex) | Modular XeLaTeX technical notes ([`docs/develop-note/sections/`](docs/develop-note/sections/)): governing equations, DG discretization, matrix layouts (`12`), and SYCL GPU Roofline optimization (`13`) |
| [`AGENTS.md`](AGENTS.md) | Build environment rules, Agent-mode validation workflow, code conventions, and change safety guidelines |

## Roadmap

Upcoming engineering and numerical milestones:

- [ ] Direct-DG (DDG) viscous discretization
- [ ] Tensor-product GLL quadrature for quadrangles and Duffy GLL/GRL quadrature for triangles
- [ ] Local Time Stepping (LTS) with time Gaussian integration
- [ ] Inviscid & viscous Magnetohydrodynamics (Ideal MHD / HLLD) and local divergence-free projector
- [ ] MPI + oneTBB hybrid multi-node CPU parallelization
- [ ] MPI + SYCL hybrid multi-GPU parallelization

<details>
<summary><strong>Completed Milestones</strong></summary>

- [x] Gmsh mesh reader (reconstruct adjacency information) with per-zone Skilling Hilbert volume reordering and deterministic face sorting
- [x] 1D / 2D / 3D Euler & Navier–Stokes equations (compressible & weakly compressible EOS)
- [x] Curvilinear isoparametric meshes & 2D/3D hybrid meshes (triangle/quadrangle, tetrahedron/pyramid/hexahedron with Bergot pyramid basis)
- [x] Nodal Lagrange basis functions & face-trace restriction optimization
- [x] GEMM-form operators with Eigen AoS on CPU and three-tier SYCL USM layouts (`BlockedSoA` AoSoA `B = 4`, 32 B sector-aligned `FaceContiguousArray`) on GPU
- [x] Convective fluxes: Central, Lax–Friedrichs, Roe, HLLC, and weakly compressible TRRS
- [x] Viscous fluxes: BR1 and BR2 schemes with strong-form volume gradients, rank-1 face-gradient compression, and forward-fused lifting
- [x] Source terms (Boussinesq approximation)
- [x] Boundary conditions: Riemann farfield, velocity inflow / pressure outflow, adiabatic & isothermal walls, time-varying BCs, periodic topology
- [x] Arbitrary Lagrangian–Eulerian (ALE) rotating meshes with cached non-conforming sliding interfaces
- [x] Parallel CPU execution (oneTBB) and portable FP64/FP32 GPU acceleration (SYCL 2020 with `UsmBuffer`, `ElementWorkGroup<4, T_e>`, `SharedMatrix`, `SharedFaceStaging`, and target-derived shared-memory budgets)
- [x] Asynchronous Zstandard (`.zst`) binary checkpoints and auto-initialization (`LastStep` / `LowOrder`)
- [x] Native arbitrary-order VTU visualization (VTK Lagrange cells, parallel LZ4 compression, integrated wall `Force`)
- [x] Terminal UI residual visualization (ANSI/Braille full-screen plot) and Agent JSON Lines CLI mode
- [x] Modular DG discretization, memory layout, and SYCL GPU Roofline documentation (`docs/develop-note/develop-note.tex` & `docs/develop-note/sections/`)
- [x] Dockerfile and `devcontainer.json`

</details>

## License

SubrosaDG is released under the [MIT License](LICENSE).

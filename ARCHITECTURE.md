# Architecture

See [AGENTS.md](AGENTS.md) for build and validation workflows and [STYLE.md](STYLE.md) for coding and refactoring conventions. The [development notes](docs/develop-note/develop-note.tex) cover the governing equations and DG discretization.

## 1. Build and Translation Units

SubrosaDG exposes a C++26 CMake `INTERFACE` library (`subrosa_dg`, alias `SubrosaDG::SubrosaDG`) for the templated numerical core, which transitively links a non-SYCL static host runtime library (`subrosa_dg_runtime`, alias `SubrosaDG::Runtime`) compiled once from `lib/*.cpp` for `SimulationControl`-independent I/O and terminal reporting. Each example compiles as a single translation unit. [GlobFiles.cmake](cmake/GlobFiles.cmake) collects the include-guarded `src/**/*.cpp` headers and headers generated from `cmake/source/` into `build/<preset>/generated/include/SubrosaDG.cpp`.

The [example cases](examples/) follow this declaration order.

1. Define `SubrosaDG::PhysicalModelData` before `#include "SubrosaDG.cpp"` to supply compile-time model constants.
2. Include `SubrosaDG.cpp`, then define the case's `SimulationControl` alias.
3. Define the initial and boundary condition hooks, mesh callbacks as needed, and `main()`. Time-varying boundaries on SYCL backends also need the `BoundaryConditionDevice` hook guarded with `#ifdef SUBROSA_DG_GPU`.

CMake defines `SUBROSA_DG_GPU` and enables `-fsycl` / `IntelSYCL::SYCL_CXX` for every backend except `CPU` (standard host C++ without SYCL); host-only setup and I/O paths are guarded with `#ifndef __SYCL_DEVICE_ONLY__`. In Release builds, `subrosa_dg_runtime` compiles at `-O2` without IPO. `SUBROSA_DG_SINGLE_PRECISION` selects `float` for `Real`, and `SUBROSA_DG_DEVELOP` limits host parallelism and selects a CPU SYCL device.

## 2. Module Map

```text
examples/*.cpp
    └── System<SimulationControl> (src/Utils/SystemControl.cpp)
        ├── Mesh   ── geometry and connectivity ──► Solver
        ├── Solver ── solution checkpoints ───────► View
        └── View   ── derived fields and forces ──► lib/ (subrosa_dg_runtime)
```

The table lists source file names without the `.cpp` suffix.

| Module | Responsibilities | Entry points |
|---|---|---|
| [Mesh](src/Mesh/) | Basis functions, quadrature, element geometry, affine bucketing, periodic and sliding interfaces | `ReadControl`, `Geometry`, `InterfaceGeometry` |
| [Solver](src/Solver/) | Physical models, numerical fluxes, DG operators, gradient reconstruction, rotating meshes and time integration | `SimulationControl`, `SolveControl`, `SpatialDiscrete`, `GradientReconstruction`, `RotatingInterface`, `TimeIntegration` |
| [View](src/View/) | Templated reporting wrappers, checkpoint serialization, derived fields and VTU assembly | `ViewRuntime`, `CommandLine`, `RawBinary`, `ViewSolver`, `Paraview` |
| [Utils](src/Utils/) | Simulation orchestration, shared types, execution environment, algebraic operators and device abstractions | `SystemControl`, `MatrixDevice`, `TensorOperator`, `MassOperator`, `WorkGroup`, `Transformation` |
| [Runtime](lib/) | Compiled host static library (`subrosa_dg_runtime`) for TUI/JSON reporting, terminal canvas, Zstandard checkpoints and LZ4 VTU output | `CommandLine`, `TerminalCanvas`, `RawBinary`, `Paraview` |

## 3. Compile-Time Configuration and Hybrid Meshes

[SimulationControl](src/Solver/SimulationControl.cpp) combines three policies and derives the conserved, computational, and primitive variable counts.

| Policy | Compile-time choices |
|---|---|
| `SolveControl` | Dimension, polynomial order, boundary time dependence and source term |
| `NumericalControl` | Mesh model, initialization strategy and time integration scheme |
| `EquationVariable` | Equation model, thermodynamics, equation of state, transport and fluxes |

The mesh model selects the permitted element shapes; the loaded mesh determines their counts and connectivity. Host and device containers are typed per shape, with node, basis, quadrature and face counts fixed by `VolumeElementTrait` and `AdjacencyElementTrait`. Tensor-product shapes (`IsTensorProductElement`, i.e., `Quadrangle` and `Hexahedron`) use lexicographic 1D tensor-product volume quadrature while keeping face quadrature unchanged. Under `SupportsAffineGeometry` (`IsTensorProductElement` and `IsSimplexElement`, i.e., `Quadrangle`, `Hexahedron`, `Triangle`, and `Tetrahedron`), volume elements are partitioned into four AoSoA-aligned buckets (`[Static-Affine | Static-NonAffine | Rotate-NonAffine | Rotate-Affine]`, `VolumeElementBucketLayout`), storing compact constant Jacobian cofactors for affine elements and packed Recursive Woodbury mass factors for high-order non-affine tensor-product elements (`UsesRecursiveWoodburyMassInverse`, P >= 3).

`forEachVolumeElementType`, `forEachAdjacencyElementType`, and `ActiveVolumeElementTuple` / `ActiveAdjacencyElementTuple` instantiate operations only for active shapes, and `getVolumeElement` / `getAdjacencyElement` return member pointers to avoid virtual dispatch.

## 4. Simulation Lifecycle

### Simulation Phases

[System](src/Utils/SystemControl.cpp) owns the simulation state and coordinates four phases.

1. **Configuration** loads or generates the mesh and sets physical groups, rotation, time controls, output settings and reporting mode (`Tui`, `Agent`, or `Close`).
2. **`synchronize()`** builds element connectivity, affine/non-affine buckets, periodic pairs, sliding-interface caches and mass inverse operators, then transfers mesh data to the device when enabled and preloads checkpoints for `LastStep` or `LowOrder`.
3. **`solve()`** initializes or restores coefficients on the host, applies initial rotation, computes the time step if unset, evaluates steady boundaries and transfers solver state to the device on SYCL.
4. **`view()`** post-processes saved checkpoints after `solve()` or independently. On SYCL builds, Navier–Stokes cases reconstruct gradients on the device via `SolverDevice::computeViewGradient` before transferring them to the host for derived fields, wall forces and VTU output; Euler cases and CPU builds run on the host.

### Runge–Kutta Stage Pipeline

Both implementations of [stepSolver](src/Solver/TimeIntegration.cpp) save starting coefficients once per step and run each stage at `getStageTime(i)`:

1. `rotateMesh` updates geometry and ALE mesh velocity.
2. `updateBoundaryVariable` refreshes time-varying boundaries.
3. `updateInterfaceVariable` interpolates donor states across sliding interfaces.
4. For `IsNS`, `computeVolumeGradientQuadrature` and `computeAdjacencyGradientQuadrature` assemble gradient terms; `updateGradientBasisFunctionCoefficient` reconstructs gradients before `updateInterfaceVariableGradient` exchanges them.
5. `computeVolumeQuadrature` evaluates volume fluxes and source terms.
6. `computeAdjacencyQuadrature` evaluates interior, boundary and interface fluxes.
7. `updateBasisFunctionCoefficient` applies the local inverse mass operator, advances the stage and writes back residuals when sampling.

### Checkpoints and Post-processing

At the residual sampling interval, `solve()` reports mean absolute residuals through `CommandLineRuntime` ([lib/CommandLine.cpp](lib/CommandLine.cpp)) and exits nonzero if any sample is non-finite. At the output interval it copies device coefficients back to the host if needed and writes `.zst` checkpoints asynchronously via `RawBinaryCompress` ([lib/RawBinary.cpp](lib/RawBinary.cpp)). `view()` reads these snapshots to compute derived fields and wall forces and writes LZ4-compressed `.vtu` files via `VtuLz4Writer` ([lib/Paraview.cpp](lib/Paraview.cpp)).

## 5. Host and Device Architecture

### Backend Organization

Paired types such as `Mesh`/`MeshDevice`, `Solver`/`SolverDevice`, `TensorOperator`/`TensorOperatorDevice` and `MassOperator`/`MassOperatorDevice` share a source file. `PhysicalModel` shares its implementation across backends and selects device math with `__SYCL_DEVICE_ONLY__`.

### Memory Layout and Operators

| Aspect | Host | SYCL device |
|---|---|---|
| Element data | Array of fixed-size column-major Eigen matrices (AoS) | Blocked AoSoA for matrices, linear arrays for scalars, face-contiguous buffers for selected face data |
| Ownership | Eigen containers | Move-only RAII buffers in unified shared memory (USM) |
| Execution | oneTBB over elements | Kernels capture trivially copyable, non-owning views by value |

[Transformation.cpp](src/Utils/Transformation.cpp) centralizes layout conversion in `transferToDevice` and `transferToHost`. See the [storage notes](docs/develop-note/sections/12-matrix-formulation-and-variable-storage.tex) for indexing and matrix dimensions.

Both backends reconstruct BR1 and BR2 gradients in [GradientReconstruction.cpp](src/Solver/GradientReconstruction.cpp) using the unified mass-inverse path (affine 1D factorization for `Quadrangle`/`Hexahedron`, shared reference inverse mass with decoupled BR2 face lifting for affine `Triangle`/`Tetrahedron`, P >= 3 Recursive Woodbury batched solves with decoupled BR2 face lifting, and dense fallback). BR2 face fluxes and sliding interfaces read precomputed **stabilized** face gradients; [ViewSolver](src/View/ViewSolver.cpp) reconstructs **unstabilized** boundary gradients for post-processing.

- **Volume quadrature ([TensorOperator.cpp](src/Utils/TensorOperator.cpp), [SpatialDiscrete.cpp](src/Solver/SpatialDiscrete.cpp))**: `Quadrangle` and `Hexahedron` volume kernels use sum-factorization via `TensorOperator` / `TensorOperatorDevice`, keeping global arrays in Gmsh node order and permuting at load/store boundaries; on SYCL, `VolumeElementBasisFunctionDataDevice` uploads compact 1D Lagrange and reference operator tables and omits all four dense volume basis tables. Non-tensor-product volume kernels stage `U`, `gradU`, and rotating mesh velocity in shared memory when budget permits; affine `Triangle` and `Tetrahedron` buckets additionally use compact constant Jacobian cofactors in volume flux quadrature and direct reference stiffness matrices (`reference_stiffness_matrix_`) in volume gradient quadrature without a quadrature loop.
- **Mass-matrix inversion and residuals ([MassOperator.cpp](src/Utils/MassOperator.cpp), [TimeIntegration.cpp](src/Solver/TimeIntegration.cpp))**: Affine tensor-product buckets apply the 1D factorized reference mass inverse (`mass_matrix_inverse_1d_`); affine simplex buckets (`IsSimplexElement`) apply the shared reference inverse mass matrix (`reference_mass_matrix_inverse_`) scaled by $|J_E|^{-1}$; P >= 3 non-affine tensor-product buckets (`UsesRecursiveWoodburyMassInverse`) omit `local_mass_matrix_inverse_` entirely and store packed Recursive Woodbury factors (`RecursiveWoodburyLayout`) plus, exclusively for `IsNS && ViscousFluxEnum::BR2`, packed face lifting operators (`recursive_woodbury_face_operator_`); remaining elements retain dense `local_mass_matrix_inverse_` sized to `non_affine_number_`. `computeMeanAbsoluteResidual` reuses the unified mass-inverse path, evaluates tensor-product elements via 1D contractions, and performs deterministic two-stage partial-sum reduction on SYCL devices.

### Execution and Synchronization

- Device kernels share a single in-order queue. `SolverDevice::stepSolver` submits work asynchronously; host reads synchronize as needed, and `System::solve()` waits for the queue and pending checkpoint writes before returning.
- [WorkGroup.cpp](src/Utils/WorkGroup.cpp) maps 1D SYCL work-groups over full ranges or `ElementBucketRange` slices (`VolumeWorkGroup` aligned to `kAoSoABlockSize`, `AdjacencyWorkGroup`, `TensorVolumeWorkGroup` / `TensorVolumeGradientWorkGroup` with 2D-slice streaming, and `RecursiveWoodburyWorkGroup`), budgeted from `kDeviceMaxSharedMemoryBytes` ([DeviceSharedMemory.cmake](cmake/DeviceSharedMemory.cmake)). Tail work-items with `!work_item.isValid()` must still reach every group barrier. See the [SYCL optimization notes](docs/develop-note/sections/13-sycl-gpu-optimization.tex).

## 6. Extension Checklist

Keep host and device behavior consistent unless the change explicitly targets one backend. Register new model or method choices in `src/Utils/Enum.cpp` where applicable.

| Extension | Primary files | Checks |
|---|---|---|
| Convective flux | `ConvectiveFlux` | Include ALE mesh velocity terms. |
| Viscous flux | `ViscousFlux`, `SolveControl`, `SpatialDiscrete`, `GradientReconstruction`, `TimeIntegration`, `ViewSolver` | Check gradient fluxes, lifting, storage and post-processing view gradients. |
| Boundary condition | `Concept`, `BoundaryCondition`, `Element`, `ViewSolver` | Add implementations and dispatch. Check `isWall`, topology and force integration. |
| Physical, EOS or transport model | `PhysicalModel` | Preserve device math dispatch and document required `PhysicalModelData` constants. |
| Source term | `SourceTerm`, `SystemControl`, `SpatialDiscrete` | Add specializations, expose `setSourceTerm` and connect volume kernels. |
| Equation model | `Concept`, `SimulationControl`, `VariableConvertor`, `ConvectiveFlux`, `ViscousFlux`, `BoundaryCondition`, `TimeIntegration`, `ViewSolver` | Check variable counts, policy bundle, concepts, conversions, wave speeds, fluxes, boundaries and derived fields. |

For a new header under `src/<Layer>/<Name>.cpp`, add include guards and verify CMake regenerates the umbrella header. Compiled host-only translation units under `lib/` are built into `subrosa_dg_runtime` without `-fsycl`.

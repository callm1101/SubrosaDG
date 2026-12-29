# Architecture

See [AGENTS.md](AGENTS.md) for build and validation workflows and [STYLE.md](STYLE.md) for coding and refactoring conventions. The [development notes](docs/develop-note/develop-note.tex) cover the governing equations and DG discretization.

## 1. Build and Translation Units

SubrosaDG is a C++26 CMake `INTERFACE` library (`subrosa_dg`, alias `SubrosaDG::SubrosaDG`). Each example compiles as a single translation unit. [GlobFiles.cmake](cmake/GlobFiles.cmake) collects the include-guarded `src/**/*.cpp` files and headers generated from `cmake/source/` into the include list for `build/<preset>/generated/include/SubrosaDG.cpp`.

The [example cases](examples/) follow this declaration order.

1. Define `SubrosaDG::PhysicalModelData` before `#include "SubrosaDG.cpp"` to supply compile-time model constants.
2. Include `SubrosaDG.cpp`, then define the case's `SimulationControl` alias.
3. Define the initial and boundary condition hooks, mesh callbacks as needed, and `main()`. Time-varying boundaries on the SYCL backend also need the `BoundaryConditionDevice` hook.

CMake defines `SUBROSA_DG_GPU` for every backend except `CPU`, including `SYCL_CPU`. `SUBROSA_DG_SINGLE_PRECISION` selects `float` for `Real`. `SUBROSA_DG_DEVELOP` limits host parallelism and selects a CPU SYCL device.

## 2. Module Map

```text
examples/*.cpp
    └── System<SimulationControl> (src/Utils/SystemControl.cpp)
        ├── Mesh   ── geometry and connectivity ──► Solver
        ├── Solver ── solution checkpoints ───────► View
        └── View   ── derived fields and forces ──► output
```

The tables use source file names without the `.cpp` suffix.

| Module | Responsibilities | Entry points |
|---|---|---|
| [Mesh](src/Mesh/) | Basis functions, quadrature, element geometry, periodic and sliding interfaces | `ReadControl`, `Geometry`, `InterfaceGeometry` |
| [Solver](src/Solver/) | Physical models, numerical fluxes, DG operators, rotating meshes and time integration | `SimulationControl`, `SolveControl`, `SpatialDiscrete`, `RotatingInterface`, `TimeIntegration` |
| [View](src/View/) | Runtime reporting, checkpoint I/O and post-processing | `CommandLine`, `RawBinary`, `ViewSolver`, `Paraview` |
| [Utils](src/Utils/) | Simulation control, shared types, execution environment and device abstractions | `SystemControl`, `MatrixDevice`, `TensorOperator`, `WorkGroup`, `Transformation` |

## 3. Compile-Time Configuration and Hybrid Meshes

[SimulationControl](src/Solver/SimulationControl.cpp) combines three policies and derives the conserved, computational, and primitive variable counts.

| Policy | Compile-time choices |
|---|---|
| `SolveControl` | Dimension, polynomial order, boundary time dependence and source term |
| `NumericalControl` | Mesh model, initialization strategy and time integration scheme |
| `EquationVariable` | Equation model, thermodynamics, equation of state, transport and fluxes |

The mesh model selects the permitted element shapes. The loaded mesh determines their counts and connectivity. Host and device mesh and solver data use separate typed containers per shape. `VolumeElementTrait` and `AdjacencyElementTrait` fix node, basis, quadrature and face counts at compile time. Tensor-product volume shapes (`IsTensorProductElement`, i.e., `Quadrangle` and `Hexahedron`) also expose 1D node/quadrature counts (`kNodeNumber1d`, `kQuadratureNumber1d`) and `kTensorToGmshNodeIndex` permutation tables, and use lexicographic tensor-product volume quadrature via `getElementGaussQuadrature<VolumeElementTrait>()` while leaving `AdjacencyElementTrait` face quadrature ordering unchanged.

`forEachVolumeElementType` and `forEachAdjacencyElementType` instantiate operations only for shapes selected by the mesh model. `getVolumeElement` and `getAdjacencyElement` return member pointers to the corresponding containers, avoiding virtual dispatch.

## 4. Simulation Lifecycle

### Simulation Phases

[System](src/Utils/SystemControl.cpp) owns the simulation state and coordinates four phases.

1. **Configuration** loads or generates the mesh and sets physical group mappings, rotation, time controls and output settings at runtime.
2. **`synchronize()`** builds element connectivity, periodic pairs and sliding-interface candidate caches. It transfers the mesh to the device when enabled and preloads checkpoints for `LastStep` or `LowOrder` initialization.
3. **`solve()`** initializes or restores the coefficients on the host, applies the initial rotation, computes the global time step if unset and evaluates steady boundary states. On SYCL it then transfers the source term and solver state to the device.
4. **`view()`** post-processes saved checkpoints on the host, either after the solve or independently.

### Runge–Kutta Stage Pipeline

Both implementations of [stepSolver](src/Solver/TimeIntegration.cpp) save the starting coefficients once per time step. Each stage uses `getStageTime(i)` for mesh motion and time-varying boundaries and follows the same sequence.

1. `rotateMesh` updates geometry and ALE mesh velocity.
2. `updateBoundaryVariable` refreshes time-varying boundary states only.
3. `updateInterfaceVariable` interpolates donor states across sliding interfaces.
4. For `IsNS`, `computeVolumeGradientQuadrature` and `computeAdjacencyGradientQuadrature` assemble gradient contributions. `updateGradientBasisFunctionCoefficient` reconstructs gradients before `updateInterfaceVariableGradient` exchanges them.
5. `computeVolumeQuadrature` evaluates volume fluxes and source terms.
6. `computeAdjacencyQuadrature` evaluates interior, boundary and interface fluxes.
7. `updateBasisFunctionCoefficient` applies the local inverse mass matrix and advances the stage.

### Checkpoints and Post-processing

At the residual sampling interval, `solve()` reports mean absolute residuals and stops with a nonzero exit status if any sample is non-finite. At the output interval it copies device coefficients back to the host if needed and writes a compressed `.zst` checkpoint asynchronously. `view()` reads these snapshots to compute derived fields and wall forces and write high-order `.vtu` files.

## 5. Host and Device Architecture

### Backend Organization

Paired types such as `Mesh`/`MeshDevice` and `Solver`/`SolverDevice` generally share a source file. `PhysicalModel` shares its implementation across backends and selects device math with `__SYCL_DEVICE_ONLY__`.

### Memory Layout and Ownership

| Aspect | Host | SYCL device |
|---|---|---|
| Element data | Array of fixed-size column-major Eigen matrices (AoS) | Blocked AoSoA for matrices, linear arrays for scalars, face-contiguous buffers for selected face data |
| Ownership | Eigen containers | Move-only RAII buffers in unified shared memory (USM) |
| Execution | oneTBB over elements | Kernels capture trivially copyable, non-owning views by value |

[Transformation.cpp](src/Utils/Transformation.cpp) centralizes layout conversion in `transferToDevice` and `transferToHost`. See the [storage notes](docs/develop-note/sections/12-matrix-formulation-and-variable-storage.tex) for indexing and matrix dimensions.

Both backends fuse base gradient and lifting assembly for BR1 and BR2. BR2 face fluxes and sliding interfaces read precomputed **stabilized** face gradients. [ViewSolver](src/View/ViewSolver.cpp) reconstructs **unstabilized** boundary gradients for post-processing.

For `Quadrangle` and `Hexahedron` volume elements, both backends evaluate `computeVolumeElementGradientQuadrature` and `computeVolumeElementQuadrature` with tensor-product sum-factorization via `TensorOperator` / `TensorOperatorDevice` in [TensorOperator.cpp](src/Utils/TensorOperator.cpp) while keeping all global arrays in Gmsh node order and permuting only at load/store boundaries. On SYCL, `VolumeElementSolverDevice` dispatches tensor-product elements to `computeTensorVolumeElementGradientQuadrature` and `computeTensorVolumeElementQuadrature` (sized by `TensorVolumeGradientPlan` and `TensorVolumeQuadraturePlan` in [TensorOperator.cpp](src/Utils/TensorOperator.cpp)), and `VolumeElementBasisFunctionDevice` specializes `VolumeElementBasisFunctionDataDevice` for `IsTensorProductElement` to upload compact 1D Lagrange tables (`basis_1d_`, `gradient_basis_1d_`) and omit the dense transpose and gradient volume basis tables (retaining `nodal_basis_function_` only for `computeVolumeElementMeanAbsoluteResidual`).

### Execution and Synchronization

- Device kernels share a single in-order queue. `SolverDevice::stepSolver` submits work asynchronously. Host reads for residuals and checkpoints synchronize as needed, and `System::solve()` waits for the queue and pending checkpoint writes before returning.
- [WorkGroup.cpp](src/Utils/WorkGroup.cpp) maps a 1D SYCL work-group to element and thread-within-element indices. Volume groups align with `kAoSoABlockSize`. Tensor-product volume kernels use `TensorVolumeWorkGroup`, `TensorVolumeGradientWorkGroup`, and `Device::SharedBasis1d` with compile-time shared-memory budgeting (`kTensorSharedMemoryBudget`) and 2D-slice streaming. Tail work-items with `!work_item.isValid()` must still reach every group barrier. See the [SYCL optimization notes](docs/develop-note/sections/13-sycl-gpu-optimization.tex) for work-group sizing and shared memory.

## 6. Extension Checklist

Keep host and device behavior consistent unless the change explicitly targets one backend. Register new model or method choices in `src/Utils/Enum.cpp` where applicable.

| Extension | Primary files | Checks |
|---|---|---|
| Convective flux | `ConvectiveFlux` | Include ALE mesh velocity terms. |
| Viscous flux | `ViscousFlux`, `SolveControl`, `SpatialDiscrete`, `TimeIntegration` | Check gradient fluxes, lifting and storage. |
| Boundary condition | `Concept`, `BoundaryCondition`, `Element`, `ViewSolver` | Add implementations and dispatch. Check `isWall`, topology and force integration. |
| Physical, EOS or transport model | `PhysicalModel` | Preserve device math dispatch and document required `PhysicalModelData` constants. |
| Source term | `SourceTerm`, `SystemControl`, `SpatialDiscrete` | Add specializations, expose `setSourceTerm` and connect volume kernels. |
| Equation model | `Concept`, `SimulationControl`, `VariableConvertor`, `ConvectiveFlux`, `ViscousFlux`, `BoundaryCondition`, `TimeIntegration`, `ViewSolver` | Check variable counts, policy bundle, concepts, conversions, wave speeds, fluxes, boundaries and derived fields. |

For a new `src/<Layer>/<Name>.cpp`, add include guards and verify that CMake regenerates the umbrella header with the new include.

# Architecture

See [AGENTS.md](AGENTS.md) for build/validation workflows, [STYLE.md](STYLE.md) for coding conventions, and the [development notes](docs/develop-note/develop-note.tex) for governing equations and DG discretization.

## 1. Build and Translation Units

- **Targets**: Header-only C++26 `INTERFACE` library `subrosa_dg` (`SubrosaDG::SubrosaDG`) for the templated solver core, transitively linking static host library `subrosa_dg_runtime` (`SubrosaDG::Runtime`, `lib/*.cpp`, compiled without SYCL or IPO) for I/O and reporting. [GlobFiles.cmake](cmake/GlobFiles.cmake) aggregates `src/**/*.cpp` and `cmake/source/` templates into `build/<preset>/generated/include/SubrosaDG.cpp`.
- **Example TU order** ([examples/](examples/)): (1) define `SubrosaDG::PhysicalModelData`, (2) `#include "SubrosaDG.cpp"` and alias `SimulationControl`, (3) define initial/boundary hooks (plus `#ifdef SUBROSA_DG_GPU` `BoundaryConditionDevice` for time-varying SYCL boundaries), optional mesh callback, and `main()`.
- **Build macros**: Non-`CPU` backends define `SUBROSA_DG_GPU` (`-fsycl`); host-only paths use `#ifndef __SYCL_DEVICE_ONLY__`. `SUBROSA_DG_SINGLE_PRECISION` selects `float` for `Real`; `SUBROSA_DG_DEVELOP` caps host parallelism and targets a CPU SYCL device.

## 2. Module Map

```text
examples/*.cpp
    └── System<SimulationControl> (src/Utils/SystemControl.cpp)
        ├── Mesh   ── geometry & connectivity ──► Solver
        ├── Solver ── solution checkpoints ─────► View
        └── View   ── derived fields & forces ──► lib/ (subrosa_dg_runtime)
```

| Module | Responsibilities | Key files (`.cpp` omitted) |
|---|---|---|
| [Mesh](src/Mesh/) | Basis functions, quadrature, geometry, affine bucketing, periodic & sliding interfaces | `ReadControl`, `Geometry`, `InterfaceGeometry` |
| [Solver](src/Solver/) | Physical models, local Riemann solvers, fluxes, DG operators, gradients, rotation, time integration | `SimulationControl`, `SolveControl`, `RiemannSolver`, `ConvectiveFlux`, `BoundaryCondition`, `SpatialDiscrete`, `GradientReconstruction`, `RotatingInterface`, `TimeIntegration` |
| [View](src/View/) | Reporting wrappers, checkpoints, derived fields, wall forces, VTU assembly | `ViewRuntime`, `CommandLine`, `RawBinary`, `ViewSolver`, `Paraview` |
| [Utils](src/Utils/) | Orchestration, types/concepts, environment, algebraic operators, device buffers/work-groups | `SystemControl`, `MatrixDevice`, `TensorOperator`, `MassOperator`, `WorkGroup`, `Transformation` |
| [Runtime](lib/) | Host static library for TUI/JSON reporting, Zstandard checkpoints, LZ4 VTU writer | `CommandLine`, `TerminalCanvas`, `RawBinary`, `Paraview` |

## 3. Compile-Time Configuration and Hybrid Meshes

[SimulationControl](src/Solver/SimulationControl.cpp) combines `SolveControl` (dimension, polynomial order, boundary time dependence, source term), `NumericalControl` (mesh model, initialization, time integrator), and `EquationVariable` (equation model, thermodynamics, EOS, transport, convective/viscous fluxes), deriving conserved, computational, and primitive variable counts. `IsSupportedConvectiveFlux` ([Concept.cpp](src/Utils/Concept.cpp)) enforces valid EOS/flux pairings at compile time (`IdealGas`: `LaxFriedrichs`, `HLLC`, `Roe`, `TRRS`; `WeakCompressibleFluid`: `LaxFriedrichs`, `TRRS`).

Containers are typed per element shape with static `VolumeElementTrait` / `AdjacencyElementTrait` sizes. `MeshModelEnum` ([Enum.cpp](src/Utils/Enum.cpp)) encodes active volume shapes as a 7-bit bitmask (`consteval operator|` and `hasMeshElement`, validated against `kDimension` by `static_assert`). `forEach*ElementType`, `Active*ElementTuple`, `ActiveAdjacencyParentVolumeTuple` (compile-time pruned parent dispatch with rare `Pyramid` ordered last in 3-way branches), and member-pointer getters dispatch only active shapes without virtual calls. Under `SupportsAffineGeometry` (`Quadrangle`, `Hexahedron`, `Triangle`, `Tetrahedron`, `Prism`), volume elements are bucketed into four AoSoA-aligned slices: `[Static-Affine | Static-NonAffine | Rotate-NonAffine | Rotate-Affine]`.

## 4. Simulation Lifecycle

[System](src/Utils/SystemControl.cpp) coordinates four phases:

1. **Configuration**: loads/generates mesh and sets physical groups, rotation, time controls, output config, and reporting mode (`Tui`, `Agent`, `Close`).
2. **`synchronize()`**: builds connectivity, affine buckets, periodic pairs, sliding-interface caches, and mass-inverse operators; uploads mesh data to device and preloads checkpoints (`LastStep`/`LowOrder`).
3. **`solve()`**: initializes/restores host coefficients, applies initial rotation, computes `dt` if unset, evaluates steady boundaries, and uploads solver state on SYCL. Reports mean absolute residuals via [lib/CommandLine.cpp](lib/CommandLine.cpp) (exiting nonzero on non-finite values) and writes `.zst` checkpoints asynchronously via [lib/RawBinary.cpp](lib/RawBinary.cpp).
4. **`view()`**: reads checkpoints to compute derived fields, wall forces, and LZ4 `.vtu` files ([lib/Paraview.cpp](lib/Paraview.cpp)). On SYCL Navier–Stokes runs, `SolverDevice::computeViewGradient` reconstructs gradients on device before host transfer.

**RK stage pipeline** ([stepSolver](src/Solver/TimeIntegration.cpp)) runs per stage at `getStageTime(i)`:
`rotateMesh` → `updateBoundaryVariable` → `updateInterfaceVariable` → (`IsNS`: volume/adjacency gradient quadrature → `updateGradientBasisFunctionCoefficient` → `updateInterfaceVariableGradient`) → `computeVolumeQuadrature` → `computeAdjacencyQuadrature` → `updateBasisFunctionCoefficient`.

## 5. Host and Device Architecture

- **Backend pairing & flux layering**: Paired types (`Mesh`/`MeshDevice`, `Solver`/`SolverDevice`, `RiemannSolver`/`RiemannSolverDevice`, `TensorOperator`/`TensorOperatorDevice`, `MassOperator`/`MassOperatorDevice`) share a source file (with `TensorOperator`/`TensorOperatorDevice` specialized across `IsFactorizedElement` = `IsTensorProductElement || IsSemiTensorProductElement`); `PhysicalModel` and `RiemannWaveSolver` share host/device scalar math via `SubrosaDG::Math` ([BasicDataType.cpp](src/Utils/BasicDataType.cpp)). Local wave solving is isolated in [RiemannSolver.cpp](src/Solver/RiemannSolver.cpp) (depending only on `PhysicalModel` and `VariableConvertor`): `ConvectiveFlux` owns single-state physical/ALE fluxes, `LaxFriedrichs`, and assembly of `HLLC`, `Roe`, and two-sided `TRRS`; `BoundaryCondition` builds $W_b$ (two-sided TRRS for `RiemannFarfield`, one-sided partial Riemann waves for `VelocityInflow`/`PressureOutflow`, unchanged wall projections and NS gradient rules), evaluated through the same single-state ALE flux.
- **Memory & execution**: Host stores column-major Eigen matrices (AoS) and runs oneTBB over elements. SYCL stores blocked AoSoA matrices, linear scalar arrays, and selected face-contiguous buffers in move-only USM containers, passing trivially copyable views to kernels on a single in-order queue (`System::solve()` drains queue and async checkpoints). [Transformation.cpp](src/Utils/Transformation.cpp) handles host↔device conversion (see [storage notes](docs/develop-note/sections/12-matrix-formulation-and-variable-storage.tex)).
- **Operator pathways**:
  - *Volume quadrature* ([TensorOperator.cpp](src/Utils/TensorOperator.cpp), [SpatialDiscrete.cpp](src/Solver/SpatialDiscrete.cpp)): `Quadrangle`/`Hexahedron` use 1D sum-factorization (Gmsh-order arrays, compact 1D tables on SYCL); `Prism` (`IsSemiTensorProductElement`) uses `Tri × Line` 2D-slice streaming with compact Tri+1D tables on SYCL; other shapes stage fields in shared memory, with constant Jacobian cofactors and reference stiffness matrices for affine simplices and affine prisms.
  - *Mass inverse, gradients & residuals* ([MassOperator.cpp](src/Utils/MassOperator.cpp), [GradientReconstruction.cpp](src/Solver/GradientReconstruction.cpp)): Unified path across affine 1D factorized inverse (`Quadrangle`/`Hexahedron`), affine `Tri × Line` factorized inverse and Tri/Quad face lifting (`Prism`), scaled reference inverse (affine simplices), packed P >= 3 Recursive Woodbury factors (`UsesRecursiveWoodburyMassInverse`, with decoupled BR2 face lifting), and dense fallback (with semi-tensor residual evaluation for non-affine `Prism`). BR2 fluxes/interfaces read **stabilized** face gradients; [ViewSolver](src/View/ViewSolver.cpp) reconstructs **unstabilized** boundary gradients. `computeMeanAbsoluteResidual` uses deterministic two-stage reduction on SYCL.
- **Work-groups**: [WorkGroup.cpp](src/Utils/WorkGroup.cpp) maps 1D SYCL work-groups over full ranges or `ElementBucketRange` slices within `kDeviceMaxSharedMemoryBytes` ([DeviceSharedMemory.cmake](cmake/DeviceSharedMemory.cmake)); invalid tail work-items must still reach every barrier (see [SYCL notes](docs/develop-note/sections/13-sycl-gpu-optimization.tex)).

## 6. Extension Checklist

Keep host/device consistent and register new enum choices in [Enum.cpp](src/Utils/Enum.cpp).

| Extension | Primary files | Key checks |
|---|---|---|
| Convective flux | `Concept`, `SimulationControl`, `RiemannSolver`, `ConvectiveFlux`, `CommandLine` | Register valid EOS combinations, isolate wave math in `RiemannSolver`, include ALE terms. |
| Viscous flux | `ViscousFlux`, `SolveControl`, `SpatialDiscrete`, `GradientReconstruction`, `TimeIntegration`, `ViewSolver` | Check gradient fluxes, lifting, storage, and view gradients. |
| Boundary condition | `Concept`, `RiemannSolver`, `BoundaryCondition`, `Element`, `ViewSolver` | Add dispatch; reuse `RiemannSolver` for flow boundaries; check `isWall`, topology, force integration. |
| Physical / EOS / transport | `PhysicalModel` | Use `SubrosaDG::Math` helpers for host/device math and preserve `PhysicalModelData` constants. |
| Source term | `SourceTerm`, `SystemControl`, `SpatialDiscrete` | Add specialization, expose `setSourceTerm`, connect volume kernels. |
| Equation model | `Concept`, `SimulationControl`, `VariableConvertor`, `RiemannSolver`, `ConvectiveFlux`, `ViscousFlux`, `BoundaryCondition`, `TimeIntegration`, `ViewSolver` | Check variable counts, policies, concepts, conversions, wave speeds, fluxes, boundaries, derived fields. |

For any new `src/<Layer>/<Name>.cpp` header, add include guards and verify CMake regenerates `SubrosaDG.cpp`.

## 7. Hotspot Symbol Map

Quick index for cross-module lookup (use to jump straight to target files/symbols instead of broad scans):

| Concern | Primary symbols | File(s) |
|---|---|---|
| Mesh bitmask & concepts | `MeshModelEnum`, `hasMeshElement`; `Has*`, `IsTensorProductElement`, `IsSemiTensorProductElement`, `IsFactorizedElement`, `SupportsAffineGeometry`, `UsesRecursiveWoodburyMassInverse` | [Enum.cpp](src/Utils/Enum.cpp), [Concept.cpp](src/Utils/Concept.cpp) |
| Active-shape & parent dispatch | `ActiveVolumeElementTuple`, `ActiveAdjacencyElementTuple`, `ActiveAdjacencyParentVolumeTuple`, `forEachVolumeElementType`, `forEachAdjacencyElementType`, `dispatchAdjacencyParentVolumeElement`, `forEachAdjacencyParentVolumeElement` | [SimulationControl.cpp](src/Solver/SimulationControl.cpp) |
| Bucketing, sorting & geometry | `ElementBucketRange`; 4-segment affine bucketing, Hilbert reordering, `AdjacencyElementMeshSupplemental::sortAdjacencyElementTag`; connectivity & metric assembly | [WorkGroup.cpp](src/Utils/WorkGroup.cpp), [Element.cpp](src/Mesh/Element.cpp), [Geometry.cpp](src/Mesh/Geometry.cpp) |
| Device face-to-volume packs | `AdjacencyFluxParentPackDevice`, `AdjacencyInterfaceParentPackDevice`, `VolumeElementSolverData*`, `AdjacencyElementSolverData*`; `AdjacencyElementVariableDevice`, `AdjacencyElementVariableGradientDevice` | [SolveControl.cpp](src/Solver/SolveControl.cpp), [VariableConvertor.cpp](src/Solver/VariableConvertor.cpp) |
| Algebraic & spatial operators | `TensorOperator` / `TensorOperatorDevice`; `MassOperator` / `MassOperatorDevice`; volume/adjacency quadrature; BR1/BR2 gradient reconstruction | [TensorOperator.cpp](src/Utils/TensorOperator.cpp), [MassOperator.cpp](src/Utils/MassOperator.cpp), [SpatialDiscrete.cpp](src/Solver/SpatialDiscrete.cpp), [GradientReconstruction.cpp](src/Solver/GradientReconstruction.cpp) |
| Wave solvers, fluxes & BCs | `RiemannWaveSolver`; `ConvectiveFlux*`; `ViscousFlux*`; `BoundaryCondition*` | [RiemannSolver.cpp](src/Solver/RiemannSolver.cpp), [ConvectiveFlux.cpp](src/Solver/ConvectiveFlux.cpp), [ViscousFlux.cpp](src/Solver/ViscousFlux.cpp), [BoundaryCondition.cpp](src/Solver/BoundaryCondition.cpp) |
| RK pipeline & sliding interfaces | `Solver::stepSolver` / `SolverDevice::stepSolver`; sliding-interface candidate cache & geometry; state/gradient exchange | [TimeIntegration.cpp](src/Solver/TimeIntegration.cpp), [InterfaceGeometry.cpp](src/Mesh/InterfaceGeometry.cpp), [RotatingInterface.cpp](src/Solver/RotatingInterface.cpp) |

**Large files (> 1,000 lines — outline before reading)**: `MassOperator.cpp` (~3.8k), `SpatialDiscrete.cpp` (~2.8k), `SimulationControl.cpp` (~2.0k), `TensorOperator.cpp` (~1.9k), `TimeIntegration.cpp` (~1.8k), `GradientReconstruction.cpp` (~1.8k), `InterfaceGeometry.cpp` (~1.4k), `SolveControl.cpp` (~1.3k), `ReadControl.cpp` (~1.2k), `RiemannSolver.cpp` (~1.1k).

# Coding Style and Refactoring Guide

Concrete C++26, SYCL, and code-organization rules for writing and refactoring SubrosaDG. See [ARCHITECTURE.md](ARCHITECTURE.md) for module architecture and [AGENTS.md](AGENTS.md) for build and validation workflows.

## 1. Core Principles

- **Clarity and uniformity over marginal micro-optimizations**: Prefer concise, uniform code over local complexity that brings negligible speedup. Do not keep speculative fallback branches, redundant strategy enums, dead code, or unconsumed USM buffers in production code.
- **Architecture-portable SYCL**: Parameterize GPU kernels via queried hardware limits (`kDeviceMaxSharedMemoryBytes`, `kGradientBatchSharedMemoryBudget`, `kTensorSharedMemoryBudget`) instead of hard-coding for one GPU model.
- **No ad-hoc preprocessor knobs**: Do not add `#ifdef` tuning macros outside [CMakeLists.txt](CMakeLists.txt). Express precision-dependent constants in C++ (e.g., `std::same_as<Real, float>`) in [Constant.cpp](src/Utils/Constant.cpp).
- **Zero-overhead compile-time dispatch**: Prefer `if constexpr`, C++20 `requires`, `template for`, and `consteval` over virtual dispatch, runtime branches on compile-time properties, or artificial wrapper layers.

## 2. File Structure and Placement

- **File boilerplate**: Start every `src/<Layer>/<Name>.cpp` file with the standard Doxygen banner (`@file`, `@brief`, `@author`, `@date`, `@version`, `@copyright`) and include guard `SUBROSA_DG_<UPPER_SNAKE_NAME>_CPP_` (with matching `#endif  // ...`). Comment `#else   // <cond>` and `#endif  // <cond>` on non-trivial `#if` blocks, and close namespaces with `// namespace SubrosaDG` or `// namespace SubrosaDG::Device`.
- **Includes**: Keep `#include` directives sorted/regrouped per [.clang-format](.clang-format) and clean under IWYU (system/third-party headers first, then project-relative `"<Layer>/<File>.cpp"`).
- **Placement rules** (see [ARCHITECTURE.md](ARCHITECTURE.md) for the module map):
  - Put all `enum class` types (`: std::uint8_t`) in [Enum.cpp](src/Utils/Enum.cpp); never define stray enums inside `Solver/*.cpp` or function bodies.
  - Put shared concepts in [Concept.cpp](src/Utils/Concept.cpp) and guard features with the semantically orthogonal concept (e.g., `SupportsAffineGeometry` for affine geometry paths, not `IsTensorProductElement`).
  - Centralize global constants and tolerances in [Constant.cpp](src/Utils/Constant.cpp).
  - Keep [BasicDataType.cpp](src/Utils/BasicDataType.cpp) strictly for scalar aliases (`Real`, `Isize`, `Usize`, `_r`) and generic C++ utilities — no domain structs.
  - Keep pure device containers/work-group tools in `namespace SubrosaDG::Device` ([MatrixDevice.cpp](src/Utils/MatrixDevice.cpp), [WorkGroup.cpp](src/Utils/WorkGroup.cpp)) and pure algebraic operators in [TensorOperator.cpp](src/Utils/TensorOperator.cpp) / [MassOperator.cpp](src/Utils/MassOperator.cpp), decoupled from mesh I/O and solver state.
  - Keep static element node/quadrature permutation tables on element traits in [SimulationControl.cpp](src/Solver/SimulationControl.cpp).
  - Attach class-specific helpers as `static` member functions on the owning struct (declared in [ReadControl.cpp](src/Mesh/ReadControl.cpp) or [SolveControl.cpp](src/Solver/SolveControl.cpp)) rather than scattering free functions across `Geometry.cpp`, `SpatialDiscrete.cpp`, or `TimeIntegration.cpp`.
  - Extract self-contained CMake probes/tooling from `CMakeLists.txt` into `cmake/*.cmake`.

## 3. Structs, Templates, and Member Design

- **Always `struct`, never `class`; no access specifiers**: Every type in `src/` is a `struct` with no `private:`, `protected:`, or `public:` labels.
- **Flat structures only — no nested `struct`s and no function-local helper `struct`s**:
  - Do not nest a `struct` inside another `struct`; promote it to a peer top-level `struct` (e.g., `RecursiveWoodburyWorkItem` beside `RecursiveWoodburyWorkGroup`, `TensorVolumeQuadraturePlan` beside `TensorOperatorDevice`) and expose a `using` alias inside the parent only if helpful.
  - Flatten data members directly onto the owning struct rather than wrapping a subset of fields in a single-use sub-struct.
  - Do not define helper `struct`s or `enum`s inside functions; promote reusable ones to namespace scope or use `std::array`, `Eigen`, or local variables.
- **Single-layer entry functions**: Do not split methods into artificial `foo()` + `fooImpl()` or `foo()` + `submitFoo()` layers. Use a local templated lambda (`[&]<bool Flag>() -> void`) inside the entry function for compile-time flag dispatch.
- **Fold repetitive template specializations**: Avoid duplicating partial specializations across equivalent enum values; fold them via default template arguments or shared `*Base`/`*Data` structs (see `VolumeElementSolverData` and `AdjacencyElementSolverData` in [SolveControl.cpp](src/Solver/SolveControl.cpp)).
- **Qualify member accesses with `this->`**: Consistently access member fields and methods via `this->` inside non-static member functions.

## 4. Naming and Constants

Casing rules are enforced by [.clang-tidy](.clang-tidy) (`CamelCase` types/enums/concepts/aliases with `*Enum` suffix, `camelBack` functions, `lower_case_` members, `lower_case` locals/parameters, `kCamelCase` global/`constexpr` constants, `UPPER_CASE` macros). In addition:

- **Use full domain names; avoid cryptic abbreviations**: Prefer `variable_basis_function_coefficient`, `component_offset`, `quadrature_i`, `jacobian_determinant_multiply_weight`, `inverse_jacobian_determinant`, `recursive_woodbury_*`, and `cholesky_succeeded` over `u_current`, `comp_offset`, `iq`, `det_weight`, `rw_*`, `cholesky_ok`, `half`, or `sub`.
- **No `*Impl` suffixes** on functions or structs.
- **Keep symmetric naming** across `Interior` / `Boundary` / `Interface` and across Host (`Foo`) / Device (`FooDevice`).
- **Match call-argument semantics**: Name variables passed to helpers consistently with parameter roles to avoid `readability-suspicious-call-argument` (e.g., pass `schur_matrix`, not `schur_inverse`, to a `matrix` parameter).
- **Avoid pure 1-to-1 `constexpr` forwarding aliases**: Do not introduce local or class-scope shorthand such as `constexpr int kDimension = VolumeElementTrait::kDimension;` or `kComponentCount = ComponentCount;`. Write `VolumeElementTrait::kDimension`, `SimulationControl::kConservedVariableNumber * SimulationControl::kDimension`, and `Plan::kBatchSize` in full; define a `constexpr` constant only for genuinely derived expressions (e.g., `kSliceQuadratureNumber`, `kBufferSize`).
- **Avoid redundant thin type aliases**: Do not invent extra wrapper aliases when existing types (`MatrixView<..., LayoutEnum::Dense>`, `DenseMatrixView`, etc.) are already explicit.

## 5. Types, Containers, Literals, and Formatting

- **Prefer explicit types over `auto`**: Spell out scalar, Eigen, and device view types (`const Isize`, `const Real`, `const Eigen::Matrix<...>&`). Restrict `auto` to lambdas and structured bindings (`const auto [a, b] = ...`).
- **Scalars and literals**: Use `Real`, `Isize`, and `Usize` consistently (use `Usize` for `std::array`/`std::vector` indices and buffer offsets). Use `_r` (`0.0_r`, `1.0_r`, `1.0e-6_r`) for `Real` constants and `_deg` for angles in examples. Use `double` explicitly only when double precision is mathematically required even in FP32 builds (such as Host affine geometry/GCL checks and 1D reference operator preprocessing).
- **Containers**:
  - **Host**: Prefer `Eigen::Matrix`, `Eigen::Vector`, and `Eigen::Array` for numerical buffers and per-element storage. Use `std::array` only for fixed axis-indexed tuples (size `kDimension`) or compile-time lookup tables, `std::inplace_vector` for small bounded variable-size lists, and `std::span` for non-owning contiguous views.
  - **Device**: Use `Device::StaticVector` and `Device::StaticMatrix` for register-resident fixed arrays; use `Device::Array`, `Device::Matrix`, `Device::FaceContiguousArray`, and their `*View` / `Shared*` counterparts for USM and local memory. **Never use raw C arrays** (`Real a[N]`, `Real (&a)[N]`).
- **Parameters and loops**: Mark unmodified value parameters `const`; pass Eigen matrices/vectors by `const Eigen::Matrix<...>&` or `const Eigen::Ref<...>&` (never accidentally by value in hot paths). Use post-increment (`i++`) in `for` loops.
- **Compact function bodies**: Format modified files with `clang-format -i --style=file`. Separate top-level declarations/functions with blank lines, and keep function bodies compact without unnecessary internal blank lines.

## 6. Control Flow, C++26 Idioms, and Error Handling

- **No nested ternary expressions**: Never nest `?:` (`readability-avoid-nested-conditional-operator`). Replace with `if constexpr` (or a small `consteval` helper/lambda) or explicit `if`/`else if`.
- **Explicit `else if constexpr` on dimensions and models**: Write `else if constexpr (VolumeElementTrait::kDimension == 3)` instead of a bare `else` after `kDimension == 2`. In non-`void` functions, terminate unhandled compile-time branches with `else { static_assert(false, "Unsupported ..."); }` rather than `return nullptr;`.
- **Safe `switch` branches**: Ensure every compile-time branch inside a `case` ends with `return` or `break;` so control never falls through silently. Use `using enum` inside functions/switches to keep case labels concise.
- **Modern C++20/23/26 idioms**:
  - Reuse `forEachVolumeElementType`, `forEachAdjacencyElementType`, `dispatchAdjacencyParentVolumeElement`, and `template for` instead of hand-unrolling element shapes.
  - Use C++23 deducing `this` with `std::forward_like<Self>(self.member_)` (avoid parenthesized `return (std::forward<Self>(self).member_);`).
  - Omit redundant `inline` on `constexpr` functions and redundant `typename` in type aliases.
  - Prefer `std::ranges::sort`, `std::format`/`std::print`, `std::numbers::pi_v<...>`, `std::to_underlying`, and `std::span` (add a `std::initializer_list` bridge overload only where brace-list callers need it under current `libstdc++`, with a 1-line comment).
  - Use `[[nodiscard]]` on pure getters/computations, `[[unlikely]]` on cold failure paths, and remove stale `[[maybe_unused]]`.
- **Disciplined `static_assert` and defensive checks**:
  - Keep only non-tautological `static_assert`s guarding real mathematical invariants, type/dimension contracts, or shared-memory budgets (using `makeStaticAssertMessage(...)` when numeric diagnostics help). Remove redundant assertions already enforced by callees or helper predicates.
  - Keep hot loops and device kernels free of exceptions and repeated defensive checks. Validate inputs (`throw std::runtime_error` or `command_line_.diagnostic` + `std::exit(EXIT_FAILURE)`) only at Host setup/I/O boundaries (mesh loading, Cholesky SPD preprocessing, configuration checks); use `assert(...)` for debug-only internal invariants.
  - Guard Device kernel launches on legitimately zero-sized dynamic ranges (`interior_number_ == 0`, `boundary_number_ == 0`, `interface_number_ == 0`, `rotate_number_ == 0`, `bucket.empty()`) since SYCL forbids empty `nd_range`; omit redundant `number_ == 0` guards where mesh loading guarantees non-empty volume types.

## 7. Host/Device Symmetry and SYCL Kernels

See [ARCHITECTURE.md](ARCHITECTURE.md) §5 for Host/Device memory layout, queue, and work-group architecture. When writing or refactoring kernels:

- **Align Host and Device interfaces/outputs without over-complicating Host**: Keep Host code idiomatic Eigen while matching Device-facing interfaces and observable outputs.
- **No `sycl::event` plumbing**: Submit directly to the global in-order `SubrosaDG::queue` without returning `sycl::event` or passing dependency vectors.
- **Single `shared_buffer` + `Plan` + `Workspace` pattern**: Allocate a single `sycl::local_accessor<Real, 1> shared_buffer{sycl::range<1>{Plan::kSharedBufferSize}, cgh};` per kernel instead of multiple independent `local_accessor`s. Centralize offsets and `static_assert(kSharedBufferBytes <= ...)` inside a `*Plan` struct, and slice typed views (`Device::SharedMatrix`, `Device::SharedBasis1d`, `Device::SharedSquareMatrix`, `Device::SharedFaceStaging`, or a `*Workspace` struct) from that buffer.
- **Explicit, minimal barrier ownership**: Helper functions execute only the barriers required between their own load and compute phases; callers place barriers before overwriting a reused shared buffer.
- **Preserve verified GPU codegen constraints**: Retain `[[gnu::always_inline]]` on device helpers/lambdas carrying `sycl::local_accessor` or large closures (preventing stack-frame out-of-lining), and retain deliberate `#pragma clang loop unroll(disable)` / `#pragma unroll` / `#pragma clang loop unroll_count(N)` directives that control register tiers or prevent spills. Avoid decorative `#pragma unroll` on non-hot paths, and briefly comment the hardware reason next to non-obvious loop constraints or omitted attributes (e.g., omitting `reqd_work_group_size`).

## 8. Comments and Examples

- **Explain current code, never optimization history**: Write concise English comments describing mathematical reasoning, invariants, or hardware constraints. **Never** put internal stage/plan labels (`S4`, `F0`, `F1`, `F2.1`, `A5`, `O1`, `Phase 4`) or git commit hashes in source comments or `docs/develop-note/`.
- **Example `generateGeometry()` style** (follow [ARCHITECTURE.md](ARCHITECTURE.md) §1 for overall example declaration order): Declare `constexpr` dimensions, cell counts, and progression factors at the top; store structured coordinates in `Eigen::Vector`/`Eigen::Matrix` (using `// clang-format off`/`on` for aligned tables) and Gmsh entity tags in `Eigen::Tensor<int, 3>`/`Eigen::Array`; collect physical group tags in `std::array<std::vector<int>, N> physical_group_tag`; use plain `int` loops and direct `gmsh::model::geo::*` calls without ad-hoc local helper structs, enums, or lambdas.

## 9. Refactoring Checklist

1. **Format**: Run `clang-format --dry-run --Werror --style=file` on all modified files.
2. **Static analysis**: Under `source /opt/intel/oneapi/setvars.sh`, run Intel oneAPI `clang-tidy` across relevant CPU and Device presets and confirm **0 warnings / 0 errors** in `src/`.
3. **Debug build**: Compile affected targets in Debug (`-Wall -Wshadow -Wextra -Wconversion -Wdocumentation`) with **0 warnings**.
4. **Validation**: Validate a representative Release example per [AGENTS.md](AGENTS.md), plus `ptxas` zero-spill / register-tier checks whenever Device kernels are modified.

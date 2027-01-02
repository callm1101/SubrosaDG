# SubrosaDG

## Project

SubrosaDG is a C++26 high-order discontinuous Galerkin (DG) CFD solver using Eigen, Gmsh, oneTBB, and SYCL.

Inspect the relevant source and CMake files first. Prefer current code over older notes. Read `ARCHITECTURE.md` before cross-module changes or extensions, and read `STYLE.md` before refactoring or adding new code.

## Build environment

- Linux builds require CMake >= 3.31, Ninja, `VCPKG_ROOT`, and Intel oneAPI `icpx` >= 2024.0. CPU builds also require IntelSYCL and oneTBB.
- Run `source /opt/intel/oneapi/setvars.sh` in the same shell before configuring, building, or running.
- Use `CMakePresets.json`. Presets build into `build/<preset>/` and share `build/vcpkg_installed/`.
- Reuse configurations matching the compiler, build type, backend, and targets. Avoid routine reconfiguration, deleting `build/`, or switching back to CPU after GPU validation.
- Read `develop/Colab.md` before running on Google Colab.

## Validation and running examples

- Respect the user's validation scope. Configuration, builds, one relevant example, and targeted formatting or static analysis need no extra approval.
- There is no CTest suite. Unless asked otherwise, validate solver changes with **one** representative Release example (`cpu-release` or the matching GPU preset). Avoid `all_examples`.
- Keep validation tiered and fast-failing: start with one small smoke target before expanding scope, and do not copy multi-hour historical milestone matrices (e.g., full Debug/tidy/ptxas/Release sweeps) unless explicitly requested. Split heavy SYCL template tests into small translation units so test-harness fixes do not trigger multi-minute full rebuilds.
- Offload heavy multi-target builds, regression suites, or profiling to an isolated test subagent (when available) so build/test logs stay out of the main context. Keep production `src/` read-only during verification (no unrequested tuning loops), serialize heavy builds and local GPU runs to avoid `build/` or GPU contention, and report back only a concise summary with key metrics, failure locations, and `.agent/` log paths.
- Enable Agent mode before running. If no CLI flag exists, use `SubrosaDG::System<SimulationControl> system{SubrosaDG::CommandLineEnum::Agent};`. Pass an explicit iteration range to `setTimeIntegration` and a positive interval or `-1` to `setViewConfig`.
- Redirect generated meshes and outputs from `build/out/` to a dedicated run directory under `.agent/`. Reuse reference meshes with the read-only `system.setMesh(mesh_file_path)` overload, without `generateMesh`.
- Restore temporary source edits after validation and report the settings used by the tested binary. Do not rebuild solely to refresh it.
- Check residuals, conservation, analytical errors, or lift/drag as applicable. Preserve numerical schemes, boundary conditions, and precision unless intentionally changing them. Explain any such changes.
- Before investigating unexpected cross-commit differences, verify identical meshes (e.g., `sha256sum`) and case parameters.
- For benchmarks, match case, mesh, polynomial order, hardware, compiler settings, and output. Exclude initialization and warm-up from steady-state timings. Recheck numerics after arithmetic, precision, layout, or parallelism changes.
- Report changes, checks actually run, and remaining gaps. If the environment blocks verification, provide exact follow-up commands.

## Code conventions

- Follow `STYLE.md`, `.clang-format`, `.clang-tidy`, and `.editorconfig`. Format only modified files; do not run the CMake `clang-format` target, which rewrites all files.
- Preserve include guards, header-style `.cpp` inclusion under `src/`, matrix dimensions/storage order, and device-copyability.
- Document behavior or API changes and update `ARCHITECTURE.md` when module boundaries, lifecycle, or extension points change.

## Generated files and change safety

- Keep agent artifacts in separate directories under `.agent/` and out of source changes. Preserve reference data.
- If the user specifies a worktree branch, work in that worktree and place generated project files in that branch's `.agent/` directory; otherwise, work in the current branch.
- Never edit headers under `build/<preset>/generated/include/` directly. Update `cmake/source/` templates or `cmake/GlobFiles.cmake`. Preserve user customizations in CMake-generated VS Code and GDB configurations.
- Change dependency versions or vcpkg overlays (`cmake/vcpkg-ports/`) only when required.
- Preserve unrelated local edits. Avoid destructive Git commands unless explicitly requested.

## Context budget and codebase research

- Offload broad codebase research (touching >= 3 source files or inspecting any > 1,000-line file such as `MassOperator.cpp`, `SpatialDiscrete.cpp`, `SimulationControl.cpp`, `TensorOperator.cpp`, `TimeIntegration.cpp`, or `GradientReconstruction.cpp`) to a `research` subagent (`Gemini Helium (High)`). Return only a concise 1–2 KB brief with exact paths, line ranges, symbols, and invariants; keep raw code slices out of the main conversation until editing.
- When inspecting > 1,000-line source files directly, extract a signature outline first (`rg -n "^(template|struct|inline|static)" <file>`) and read only the target function range.
- For `.agent/docs/` files larger than 20 KB, list headings first (`rg -n "^#{1,3} " <file>`) and read only the relevant section; never read the whole document or re-read overlapping byte/line ranges in the main conversation. Keep active phase specs <= 15 KB and archive completed validation ledgers separately.
- Scope source searches explicitly to `src/ examples/ lib/ cmake/` so ad-hoc `find` or scripts do not scan `worktree/` or `.agent/runs/`.

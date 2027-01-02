/**
 * @file SystemControl.cpp
 * @brief The header file of SystemControl.
 *
 * @author Yufei.Liu, Calm.Liu@outlook.com
 * @date 2023-11-07
 *
 * @version 0.1.0
 * @copyright Copyright (c) 2022 - 2027 by SubrosaDG developers. All rights reserved.
 * SubrosaDG is free software and is distributed under the MIT license.
 */

#ifndef SUBROSA_DG_SYSTEM_CONTROL_CPP_
#define SUBROSA_DG_SYSTEM_CONTROL_CPP_

#include <gmsh.h>

#include <Eigen/Core>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <functional>
#include <iostream>
#include <span>
#include <string>
#include <string_view>
#ifdef SUBROSA_DG_GPU
#include <sycl/sycl.hpp>
#endif  // SUBROSA_DG_GPU
#include <utility>

#include "Mesh/ReadControl.cpp"
#include "Solver/SolveControl.cpp"
#include "Solver/SourceTerm.cpp"
#include "Solver/TimeIntegration.cpp"
#include "Utils/BasicDataType.cpp"
#include "Utils/Concept.cpp"
#include "Utils/Enum.cpp"
#include "Utils/Environment.cpp"
#include "View/CommandLine.cpp"
#include "View/IOControl.cpp"
#include "View/RawBinary.cpp"

namespace SubrosaDG {

template <typename SimulationControl>
struct System {
  Environment environment_;
  CommandLine<SimulationControl> command_line_;
  Mesh<SimulationControl> mesh_;
  SourceTerm<SimulationControl> source_term_;
  TimeIntegration<SimulationControl> time_integration_;
  Solver<SimulationControl> solver_;
  View<SimulationControl> view_;

#ifdef SUBROSA_DG_GPU
  MeshDevice<SimulationControl> mesh_device_;
  SourceTermDevice<SimulationControl> source_term_device_;
  SolverDevice<SimulationControl> solver_device_;
#endif  // SUBROSA_DG_GPU

  void setMesh(const std::filesystem::path& mesh_file_path) {
#ifndef __SYCL_DEVICE_ONLY__
    this->command_line_.initializeMesh(mesh_file_path);
    this->mesh_.initializeMesh(mesh_file_path);
#else   // __SYCL_DEVICE_ONLY__
    static_cast<void>(mesh_file_path);
#endif  // __SYCL_DEVICE_ONLY__
  }

  void setMesh(const std::filesystem::path& mesh_file_path,
               const std::function_ref<void(const std::filesystem::path& mesh_file_path)> generate_mesh_function)
    requires(SimulationControl::kInitialCondition == InitialConditionEnum::Function ||
             SimulationControl::kInitialCondition == InitialConditionEnum::LastStep)
  {
#ifndef __SYCL_DEVICE_ONLY__
    this->command_line_.initializeMesh(mesh_file_path);
    if constexpr (SimulationControl::kInitialCondition == InitialConditionEnum::Function) {
      if (mesh_file_path.has_parent_path()) {
        std::filesystem::create_directories(mesh_file_path.parent_path());
      }
      generate_mesh_function(mesh_file_path);
    }
    this->mesh_.initializeMesh(mesh_file_path);
#else   // __SYCL_DEVICE_ONLY__
    static_cast<void>(mesh_file_path);
    static_cast<void>(generate_mesh_function);
#endif  // __SYCL_DEVICE_ONLY__
  }

  void setMesh(const std::filesystem::path& previous_mesh_file_path, const std::filesystem::path& mesh_file_path,
               const std::function_ref<void()> generate_geometry_function, const bool optimize_high_order = true)
    requires(SimulationControl::kInitialCondition == InitialConditionEnum::LowOrder &&
             SimulationControl::kPolynomialOrder > 1)
  {
#ifndef __SYCL_DEVICE_ONLY__
    this->command_line_.initializeMesh(mesh_file_path);
    generate_geometry_function();
    // Merging the source MSH restores its physical groups on the reconstructed entities.
    gmsh::model::removePhysicalGroups();
    gmsh::merge(previous_mesh_file_path);
    gmsh::model::mesh::setOrder(SimulationControl::kPolynomialOrder);
    if (optimize_high_order) {
      gmsh::model::mesh::optimize("HighOrder");
    }
    if (mesh_file_path.has_parent_path()) {
      std::filesystem::create_directories(mesh_file_path.parent_path());
    }
    gmsh::write(mesh_file_path);
    this->mesh_.initializeMesh(mesh_file_path);
#else   // __SYCL_DEVICE_ONLY__
    static_cast<void>(previous_mesh_file_path);
    static_cast<void>(mesh_file_path);
    static_cast<void>(generate_geometry_function);
    static_cast<void>(optimize_high_order);
#endif  // __SYCL_DEVICE_ONLY__
  }

  template <SourceTermEnum SourceTermType = SimulationControl::kSourceTerm>
    requires(SourceTermType == SourceTermEnum::Boussinesq)
  void setSourceTerm(const Real thermal_expansion_coefficient, const Real reference_temperature) {
    this->source_term_.thermal_expansion_coefficient_ = thermal_expansion_coefficient;
    this->source_term_.reference_temperature_ = reference_temperature;
  }

  template <InitialConditionEnum InitialConditionType = SimulationControl::kInitialCondition>
    requires(InitialConditionType == InitialConditionEnum::LowOrder)
  void addInitialCondition(const std::filesystem::path& initial_condition_file) {
    this->solver_.raw_binary_path_ = initial_condition_file;
  }

  template <int Dimension = SimulationControl::kDimension>
    requires(Dimension >= 2)
  void setRotation(const Eigen::Vector<Real, SimulationControl::kDimension>& rotation_center,
                   const Eigen::Vector<Real, 3>& angular_velocity) {
    this->solver_.rotation_center_ = rotation_center;
    this->solver_.rotation_axis_ = angular_velocity.normalized();
    this->solver_.rotation_angular_velocity_ = angular_velocity.norm();
  }

  template <InteriorConditionEnum InteriorConditionType>
  void addVolumeCondition(const Isize physical_index) {
    this->mesh_.physical_.information_[static_cast<Usize>(physical_index) - 1].interior_condition_type_ =
        InteriorConditionType;
  }

  template <BoundaryConditionEnum BoundaryConditionType>
  void addBoundaryCondition(const Isize physical_index) {
    this->mesh_.physical_.information_[static_cast<Usize>(physical_index) - 1].boundary_condition_type_ =
        BoundaryConditionType;
  }

  void setTimeIntegration(const Real courant_friedrichs_lewy_number, const std::pair<int, int> iteration_range = {0, 0},
                          const Real delta_time = 0.0_r) {
#ifndef __SYCL_DEVICE_ONLY__
    if (iteration_range.first == 0 && iteration_range.second == 0) {
      if (this->command_line_.command_line_type_ == CommandLineEnum::Agent) {
        this->command_line_.diagnostic("error", "configuration", "missing_parameter",
                                       "Agent mode requires an explicit iteration_range in setTimeIntegration().");
        std::exit(EXIT_FAILURE);
      }
      std::print(std::cout, "Set time integration end number: ");
      std::cin >> this->time_integration_.iteration_end_;
    } else {
      this->time_integration_.iteration_start_ = iteration_range.first;
      this->time_integration_.iteration_end_ = iteration_range.second;
    }
    if constexpr (SimulationControl::kInitialCondition != InitialConditionEnum::LastStep) {
      if (this->time_integration_.iteration_start_ != 0) {
        this->command_line_.diagnostic(
            "error", "configuration", "invalid_parameter",
            std::format("Non-zero iteration_start_ ({}) requires InitialConditionEnum::LastStep.",
                        this->time_integration_.iteration_start_));
        std::exit(EXIT_FAILURE);
      }
    }
    this->time_integration_.iteration_ = this->time_integration_.iteration_start_;
    this->time_integration_.courant_friedrichs_lewy_number_ = courant_friedrichs_lewy_number;
    this->time_integration_.delta_time_ = delta_time;
#else   // __SYCL_DEVICE_ONLY__
    static_cast<void>(courant_friedrichs_lewy_number);
    static_cast<void>(iteration_range);
    static_cast<void>(delta_time);
#endif  // __SYCL_DEVICE_ONLY__
  }

  void setViewConfig(const std::filesystem::path& output_directory, const std::string_view output_file_name_prefix,
                     const int io_interval = 0) {
#ifndef __SYCL_DEVICE_ONLY__
    if (io_interval == 0) {
      if (this->command_line_.command_line_type_ == CommandLineEnum::Agent) {
        this->command_line_.diagnostic("error", "configuration", "missing_parameter",
                                       "Agent mode requires an explicit io_interval in setViewConfig().");
        std::exit(EXIT_FAILURE);
      }
      std::print(std::cout, "Set view interval: ");
      std::cin >> this->view_.io_interval_;
    } else {
      this->view_.io_interval_ = io_interval;
    }
    if (this->view_.io_interval_ == -1) {
      this->view_.io_interval_ = this->time_integration_.iteration_end_;
    }
    this->view_.iteration_order_ = static_cast<int>(std::log10(this->time_integration_.iteration_end_) + 1);
    this->view_.output_directory_ = output_directory;
    this->view_.output_file_name_prefix_ = output_file_name_prefix;
#else   // __SYCL_DEVICE_ONLY__
    static_cast<void>(output_directory);
    static_cast<void>(output_file_name_prefix);
    static_cast<void>(io_interval);
#endif  // __SYCL_DEVICE_ONLY__
  }

  void addViewVariable(const std::span<const ViewVariableEnum> view_variable) {
#ifndef __SYCL_DEVICE_ONLY__
    this->view_.variable_type_.assign(view_variable.begin(), view_variable.end());
#else   // __SYCL_DEVICE_ONLY__
    static_cast<void>(view_variable);
#endif  // __SYCL_DEVICE_ONLY__
  }

  // Bridge braced-init-list callers until libstdc++ implements C++26 P2447R6 span(std::initializer_list).
  void addViewVariable(const std::initializer_list<ViewVariableEnum> view_variable) {
    this->addViewVariable(std::span<const ViewVariableEnum>{view_variable.begin(), view_variable.size()});
  }

  void synchronize() {
#ifndef __SYCL_DEVICE_ONLY__
    this->mesh_.readMeshElement(this->solver_.rotation_center_, this->solver_.rotation_axis_);
#ifdef SUBROSA_DG_GPU
    this->mesh_device_.transferMeshToDevice(this->mesh_);
#endif  // SUBROSA_DG_GPU
    if constexpr (SimulationControl::kInitialCondition == InitialConditionEnum::LastStep) {
      this->solver_.raw_binary_path_ =
          this->view_.output_directory_ /
          std::format("raw/{}_{}.zst", this->view_.output_file_name_prefix_, this->time_integration_.iteration_start_);
      RawBinaryCompress::read(this->solver_.raw_binary_path_, this->solver_.raw_binary_ss_);
    } else if constexpr (SimulationControl::kInitialCondition == InitialConditionEnum::LowOrder) {
      RawBinaryCompress::read(this->solver_.raw_binary_path_, this->solver_.raw_binary_ss_);
    }
    this->command_line_.finalizeMesh(this->mesh_.node_number_, this->mesh_.volume_element_number_,
                                     this->mesh_.dof_number_);
#endif  // __SYCL_DEVICE_ONLY__
  }

  void solve(const bool delete_dir = true) {
#ifndef __SYCL_DEVICE_ONLY__
    bool diverged = false;
    this->solver_.initializeSolver(this->mesh_);
    if constexpr (SimulationControl::kInitialCondition == InitialConditionEnum::LastStep ||
                  SimulationControl::kInitialCondition == InitialConditionEnum::LowOrder) {
      this->time_integration_.readTime(this->solver_);
    }
    this->solver_.initializeBasisFunctionCoefficient(this->mesh_);
    const Real initial_time = this->time_integration_.getStageTime(0);
    this->solver_.rotateMesh(this->mesh_, initial_time);
    if (this->time_integration_.delta_time_ == 0.0_r) {
      this->time_integration_.computeDeltaTime(this->mesh_, this->solver_);
    }
    if constexpr (SimulationControl::kBoundaryTime == BoundaryTimeEnum::Steady) {
      this->solver_.updateBoundaryVariable(this->mesh_, initial_time);
    }
#ifdef SUBROSA_DG_GPU
    this->source_term_device_.transferSourceTermToDevice(this->source_term_);
    this->solver_device_.transferSolverToDevice(this->solver_);
#endif  // SUBROSA_DG_GPU
    this->view_.initializeSolverFinout(this->solver_.error_finout_, delete_dir);
    this->solver_.raw_binary_ss_.str("");
    if constexpr (SimulationControl::kInitialCondition != InitialConditionEnum::LastStep) {
      this->solver_.writeRawBinary(
          this->view_.output_directory_ / std::format("raw/{}_{}.zst", this->view_.output_file_name_prefix_, 0),
          this->time_integration_.time_start_, this->time_integration_.delta_time_);
    }
    this->command_line_.initializeSolver(this->time_integration_, this->solver_.error_finout_,
                                         this->solver_.error_output_interval_, this->view_.output_directory_);
#else   // __SYCL_DEVICE_ONLY__
    static_cast<void>(delete_dir);
#endif  // __SYCL_DEVICE_ONLY__
    for (int i = this->time_integration_.iteration_start_ + 1; i <= this->time_integration_.iteration_end_; i++) {
      const bool store_residual = (i % this->solver_.error_output_interval_ == 0);
#ifndef SUBROSA_DG_GPU
      this->solver_.stepSolver(this->mesh_, this->source_term_, this->time_integration_, store_residual);
#else   // SUBROSA_DG_GPU
      this->solver_device_.stepSolver(this->mesh_device_, this->source_term_device_, this->time_integration_,
                                      store_residual);
#endif  // SUBROSA_DG_GPU
      this->time_integration_.iteration_ = i;
      if (i % this->solver_.error_output_interval_ == 0) {
#ifndef SUBROSA_DG_GPU
        this->solver_.computeMeanAbsoluteResidual(this->mesh_);
#else   // SUBROSA_DG_GPU
        this->solver_device_.computeMeanAbsoluteResidual(this->mesh_device_, this->solver_);
#endif  // SUBROSA_DG_GPU
#ifndef __SYCL_DEVICE_ONLY__
        this->command_line_.updateSolver(this->solver_.residual_, this->solver_.error_finout_, i);
        // Check only a freshly computed sample; any NaN or infinity stops this run.
        if (!this->solver_.residual_.allFinite()) [[unlikely]] {
          this->command_line_.reportNonfiniteResidual(this->solver_.residual_, i);
          diverged = true;
          break;
        }
#endif  // __SYCL_DEVICE_ONLY__
      }
#ifndef __SYCL_DEVICE_ONLY__
      if (i % this->view_.io_interval_ == 0) [[unlikely]] {
#ifdef SUBROSA_DG_GPU
        this->solver_device_.transferCoefficientToHost(this->solver_);
#endif  // SUBROSA_DG_GPU
        const Real time = this->time_integration_.getTime(i);
        this->solver_.writeRawBinary(
            this->view_.output_directory_ / std::format("raw/{}_{}.zst", this->view_.output_file_name_prefix_, i), time,
            this->time_integration_.delta_time_);
      }
#endif  // __SYCL_DEVICE_ONLY__
    }
#ifndef __SYCL_DEVICE_ONLY__
#ifdef SUBROSA_DG_GPU
    // Ensure queued device work finishes before reporting total solve wall time when the last step skips host reads.
    queue.wait();
#endif  // SUBROSA_DG_GPU
    if (this->solver_.write_raw_binary_future_.valid()) {
      this->solver_.write_raw_binary_future_.get();
    }
    this->view_.finalizeSolverFinout(this->solver_.error_finout_);
    this->command_line_.finalizeSolver(this->time_integration_.iteration_, !diverged);
    if (diverged) {
      std::exit(EXIT_FAILURE);
    }
#endif  // __SYCL_DEVICE_ONLY__
  }

  void view(const bool delete_dir = true) {
    const int start = this->time_integration_.iteration_start_;
    const int end = this->time_integration_.iteration_end_;
    const int interval = this->view_.io_interval_;
#ifndef __SYCL_DEVICE_ONLY__
    // Count the exact multiples visited by the loop, including zero when present.
    const int snapshots = end / interval - (start == 0 ? -1 : (start - 1) / interval);
    this->command_line_.initializeView(snapshots, this->view_.output_directory_ / "vtu");
    this->view_.initializeViewFout(delete_dir);
    this->solver_.initializeSolver(this->mesh_);
#ifdef SUBROSA_DG_GPU
    if constexpr (IsNS<SimulationControl::kEquationModel>) {
      if constexpr (SimulationControl::kBoundaryTime == BoundaryTimeEnum::Steady) {
        this->solver_.updateBoundaryVariable(this->mesh_, this->time_integration_.time_start_);
      }
      this->solver_device_.transferSolverToDevice(this->solver_);
    }
#endif  // SUBROSA_DG_GPU
    ViewSolver<SimulationControl> view_solver(this->mesh_);
#else   // __SYCL_DEVICE_ONLY__
    static_cast<void>(delete_dir);
#endif  // __SYCL_DEVICE_ONLY__
    for (int i = start; i <= end; i++) {
      if (i % interval == 0) {
#ifdef SUBROSA_DG_GPU
        if constexpr (IsNS<SimulationControl::kEquationModel>) {
          Real view_time = 0.0_r;
#ifndef __SYCL_DEVICE_ONLY__
          const std::filesystem::path raw_binary_path =
              this->view_.output_directory_ / std::format("raw/{}_{}.zst", this->view_.output_file_name_prefix_, i);
          this->solver_.readRawBinary(raw_binary_path, view_solver.time_);
          view_time = view_solver.time_;
          this->solver_.rotateMesh(this->mesh_, view_time);
          this->solver_device_.transferCoefficientToDevice(this->solver_);
#endif  // __SYCL_DEVICE_ONLY__
          this->solver_device_.computeViewGradient(this->mesh_device_, view_time);
#ifndef __SYCL_DEVICE_ONLY__
          this->solver_device_.transferGradientToHost(this->solver_);
          view_solver.computeViewVariable(this->mesh_, this->solver_);
          this->view_.writeView(this->mesh_, view_solver, i);
          this->command_line_.updateView();
#endif  // __SYCL_DEVICE_ONLY__
        } else {
#ifndef __SYCL_DEVICE_ONLY__
          this->view_.stepView(this->mesh_, this->solver_, view_solver, i);
          this->command_line_.updateView();
#endif  // __SYCL_DEVICE_ONLY__
        }
#else   // SUBROSA_DG_GPU
        this->view_.stepView(this->mesh_, this->solver_, view_solver, i);
        this->command_line_.updateView();
#endif  // SUBROSA_DG_GPU
      }
    }
#ifndef __SYCL_DEVICE_ONLY__
    this->command_line_.finalizeView();
#endif  // __SYCL_DEVICE_ONLY__
  }

  explicit System() : command_line_(CommandLineEnum::Tui) {}

  explicit System(const CommandLineEnum command_line_type) : command_line_(command_line_type) {}
};

}  // namespace SubrosaDG

#endif  // SUBROSA_DG_SYSTEM_CONTROL_CPP_

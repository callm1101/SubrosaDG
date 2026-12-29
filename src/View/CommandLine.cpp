/**
 * @file CommandLine.cpp
 * @brief The header file of SubrosaDG command line output.
 *
 * @author Yufei.Liu, Calm.Liu@outlook.com
 * @date 2023-12-06
 *
 * @version 0.1.0
 * @copyright Copyright (c) 2022 - 2027 by SubrosaDG developers. All rights reserved.
 * SubrosaDG is free software and is distributed under the MIT license.
 */

#ifndef SUBROSA_DG_COMMAND_LINE_CPP_
#define SUBROSA_DG_COMMAND_LINE_CPP_

#include <Eigen/Core>
#include <array>
#include <filesystem>
#include <fstream>
#include <magic_enum/magic_enum.hpp>
#include <span>
#include <string>
#include <string_view>
#ifdef SUBROSA_DG_GPU
#include <sycl/sycl.hpp>
#endif  // SUBROSA_DG_GPU

#include "Solver/TimeIntegration.cpp"
#include "Utils/BasicDataType.cpp"
#include "Utils/Concept.cpp"
#ifdef SUBROSA_DG_GPU
#include "Utils/Constant.cpp"
#endif  // SUBROSA_DG_GPU
#include "Utils/Enum.cpp"
#include "View/ViewRuntime.cpp"

namespace SubrosaDG {

template <typename SimulationControl>
[[nodiscard]] constexpr std::string_view getConservedVariableName(const int index) {
  constexpr std::array<std::string_view, 4> kNames{"rho", "rho*u", "rho*v", "rho*w"};
  if (index <= SimulationControl::kDimension) {
    return kNames[static_cast<Usize>(index)];
  }
  if constexpr (IsCompressible<SimulationControl::kEquationModel>) {
    return "rho*E";
  } else if constexpr (IsIncompressible<SimulationControl::kEquationModel>) {
    return "rho*e";
  } else {
    static_assert(false, "Unsupported EquationModelEnum.");
  }
}

template <typename SimulationControl>
[[nodiscard]] constexpr std::string_view getEquationModelShortName() {
  if constexpr (SimulationControl::kEquationModel == EquationModelEnum::CompressibleEuler) {
    return "CEuler";
  } else if constexpr (SimulationControl::kEquationModel == EquationModelEnum::CompressibleNS) {
    return "CNS";
  } else if constexpr (SimulationControl::kEquationModel == EquationModelEnum::IncompressibleEuler) {
    return "IncEuler";
  } else if constexpr (SimulationControl::kEquationModel == EquationModelEnum::IncompressibleNS) {
    return "IncNS";
  } else if constexpr (SimulationControl::kEquationModel == EquationModelEnum::CompressibleRANS) {
    return "CRANS";
  } else {
    return magic_enum::enum_name(SimulationControl::kEquationModel);
  }
}

template <typename SimulationControl>
[[nodiscard]] constexpr std::string_view getConvectiveFluxShortName() {
  if constexpr (SimulationControl::kConvectiveFlux == ConvectiveFluxEnum::LaxFriedrichs) {
    return "LF";
  } else if constexpr (SimulationControl::kConvectiveFlux == ConvectiveFluxEnum::HLLC) {
    return "HLLC";
  } else if constexpr (SimulationControl::kConvectiveFlux == ConvectiveFluxEnum::Roe) {
    return "Roe";
  } else if constexpr (SimulationControl::kConvectiveFlux == ConvectiveFluxEnum::Central) {
    return "Central";
  } else if constexpr (SimulationControl::kConvectiveFlux == ConvectiveFluxEnum::TRRS) {
    return "TRRS";
  } else {
    return magic_enum::enum_name(SimulationControl::kConvectiveFlux);
  }
}

template <typename SimulationControl>
[[nodiscard]] constexpr std::string_view getViscousFluxShortName() {
  if constexpr (IsNS<SimulationControl::kEquationModel> ||
                SimulationControl::kEquationModel == EquationModelEnum::CompressibleRANS) {
    if constexpr (SimulationControl::kViscousFlux == ViscousFluxEnum::BR1) {
      return "BR1";
    } else if constexpr (SimulationControl::kViscousFlux == ViscousFluxEnum::BR2) {
      return "BR2";
    }
  }
  return {};
}

template <typename SimulationControl>
[[nodiscard]] constexpr std::string_view getTimeIntegrationShortName() {
  if constexpr (SimulationControl::kTimeIntegration == TimeIntegrationEnum::ForwardEuler) {
    return "FE";
  } else if constexpr (SimulationControl::kTimeIntegration == TimeIntegrationEnum::HeunRK2) {
    return "RK2";
  } else if constexpr (SimulationControl::kTimeIntegration == TimeIntegrationEnum::SSPRK3) {
    return "SSPRK3";
  } else {
    return magic_enum::enum_name(SimulationControl::kTimeIntegration);
  }
}

template <typename SimulationControl>
struct CommandLine {
  static_assert(SimulationControl::kConservedVariableNumber <= kMaxConservedVariableNumber,
                "kConservedVariableNumber exceeds kMaxConservedVariableNumber.");

  CommandLineRuntime runtime_;
  CommandLineEnum command_line_type_;

  [[nodiscard]] static CommandLineMetadata buildMetadata() {
    CommandLineMetadata metadata{};
    metadata.dimension_ = SimulationControl::kDimension;
    metadata.polynomial_order_ = SimulationControl::kPolynomialOrder;
    metadata.conserved_variable_number_ = SimulationControl::kConservedVariableNumber;
    for (int i = 0; i < SimulationControl::kConservedVariableNumber; i++) {
      metadata.variable_names_[static_cast<Usize>(i)] = getConservedVariableName<SimulationControl>(i);
    }
    metadata.equation_model_short_name_ = getEquationModelShortName<SimulationControl>();
    metadata.convective_flux_short_name_ = getConvectiveFluxShortName<SimulationControl>();
    metadata.viscous_flux_short_name_ = getViscousFluxShortName<SimulationControl>();
    metadata.time_integration_short_name_ = getTimeIntegrationShortName<SimulationControl>();
#if defined(SUBROSA_DG_GPU) && !defined(__SYCL_DEVICE_ONLY__)
    metadata.device_name_ = kDevice.get_info<sycl::info::device::name>();
#endif  // defined(SUBROSA_DG_GPU) && !defined(__SYCL_DEVICE_ONLY__)
    return metadata;
  }

  void diagnostic(const std::string_view level, const std::string_view phase, const std::string_view code,
                  const std::string_view message) {
    this->runtime_.diagnostic(level, phase, code, message);
  }

  void initializeMesh(const std::filesystem::path& mesh_file_path) { this->runtime_.initializeMesh(mesh_file_path); }

  void finalizeMesh(const Isize node_number, const Isize volume_element_number, const Isize dof_number = 0) {
    this->runtime_.finalizeMesh(node_number, volume_element_number, dof_number);
  }

  void initializeSolver(const TimeIntegration<SimulationControl>& time_integration, std::fstream& error_finout,
                        const int error_output_interval, const std::filesystem::path& output_directory = {}) {
    const CommandLineSolverConfig config{
        .iteration_start_ = time_integration.iteration_start_,
        .iteration_end_ = time_integration.iteration_end_,
        .delta_time_ = time_integration.delta_time_,
        .time_start_ = time_integration.time_start_,
        .courant_friedrichs_lewy_number_ = time_integration.courant_friedrichs_lewy_number_,
        .error_output_interval_ = error_output_interval,
        .write_initial_header_ = SimulationControl::kInitialCondition != InitialConditionEnum::LastStep,
    };
    this->runtime_.initializeSolver(config, error_finout, output_directory);
  }

  void updateSolver(const Eigen::Vector<Real, SimulationControl::kConservedVariableNumber>& residual,
                    std::fstream& error_finout, const int step) {
    this->runtime_.updateSolver(std::span<const Real>{residual.data(), static_cast<Usize>(residual.size())},
                                error_finout, step);
  }

  void reportNonfiniteResidual(const Eigen::Vector<Real, SimulationControl::kConservedVariableNumber>& residual,
                               const int step) {
    this->runtime_.reportNonfiniteResidual(std::span<const Real>{residual.data(), static_cast<Usize>(residual.size())},
                                           step);
  }

  void finalizeSolver(const int step, const bool completed) { this->runtime_.finalizeSolver(step, completed); }

  void initializeView(const int snapshot_total, const std::filesystem::path& output_directory = {}) {
    this->runtime_.initializeView(snapshot_total, output_directory);
  }

  void updateView() { this->runtime_.updateView(); }

  void finalizeView() { this->runtime_.finalizeView(); }

  explicit CommandLine(const CommandLineEnum command_line_type)
      : runtime_(command_line_type, CommandLine::buildMetadata()),
        command_line_type_(this->runtime_.command_line_type_) {}

  CommandLine(const CommandLine&) = delete ("CommandLine manages active terminal output state and cannot be copied.");
  CommandLine& operator=(const CommandLine&) =
      delete ("CommandLine manages active terminal output state and cannot be copied.");
  CommandLine(CommandLine&&) = delete ("CommandLine manages active terminal output state and cannot be moved.");
  CommandLine& operator=(CommandLine&&) =
      delete ("CommandLine manages active terminal output state and cannot be moved.");

  ~CommandLine() = default;
};

}  // namespace SubrosaDG

#endif  // SUBROSA_DG_COMMAND_LINE_CPP_

/**
 * @file ViewRuntime.cpp
 * @brief Non-templated runtime interface declarations for SubrosaDG I/O and command-line reporting.
 *
 * @author Yufei.Liu, Calm.Liu@outlook.com
 * @date 2026-12-29
 *
 * @version 0.1.0
 * @copyright Copyright (c) 2022 - 2027 by SubrosaDG developers. All rights reserved.
 * SubrosaDG is free software and is distributed under the MIT license.
 */

#ifndef SUBROSA_DG_VIEW_RUNTIME_CPP_
#define SUBROSA_DG_VIEW_RUNTIME_CPP_

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "Utils/BasicDataType.cpp"
#include "Utils/Enum.cpp"

namespace SubrosaDG {

inline constexpr int kMaxConservedVariableNumber = 8;

struct RawBinaryCompress {
  static void write(const std::filesystem::path& raw_binary_path, const std::stringstream& raw_binary_ss);
  static void read(const std::filesystem::path& raw_binary_path, std::stringstream& raw_binary_ss);
};

struct VtuVariableData {
  std::string_view name_;
  bool is_vector_{false};
  std::span<const std::byte> bytes_;
};

struct VtuLz4Writer {
  static constexpr std::size_t kLz4BlockSize = 32768;

  std::string xml_body_;
  std::vector<std::vector<char>> appended_blocks_;
  std::uint64_t current_offset_{0};

  VtuLz4Writer();

  [[nodiscard]] std::uint64_t appendCompressedBytes(std::span<const std::byte> data);

  void writeFieldData(std::int32_t step, Real time, std::span<const Real, 3> force);

  void writePiece(std::int64_t point_number, std::int64_t cell_number, std::span<const VtuVariableData> variables,
                  std::span<const std::byte> node_coordinates, std::span<const std::byte> element_connectivity,
                  std::span<const std::byte> element_offsets, std::span<const std::byte> element_types);

  void save(const std::filesystem::path& file_path) const;
};

struct CommandLineMetadata {
  int dimension_{0};
  int polynomial_order_{0};
  int conserved_variable_number_{0};
  std::array<std::string_view, static_cast<std::size_t>(kMaxConservedVariableNumber)> variable_names_{};
  std::string_view equation_model_short_name_;
  std::string_view convective_flux_short_name_;
  std::string_view viscous_flux_short_name_;
  std::string_view time_integration_short_name_;
  std::string device_name_;
};

struct CommandLineSolverConfig {
  int iteration_start_{0};
  int iteration_end_{0};
  Real delta_time_{0.0_r};
  Real time_start_{0.0_r};
  Real courant_friedrichs_lewy_number_{0.0_r};
  int error_output_interval_{1};
  bool write_initial_header_{true};
};

struct CommandLineState;

struct CommandLineRuntime {
  CommandLineEnum command_line_type_;
  std::unique_ptr<CommandLineState> state_;

  CommandLineRuntime(CommandLineEnum command_line_type, CommandLineMetadata metadata);
  CommandLineRuntime(const CommandLineRuntime&) =
      delete ("CommandLineRuntime manages active terminal output state and cannot be copied.");
  CommandLineRuntime& operator=(const CommandLineRuntime&) =
      delete ("CommandLineRuntime manages active terminal output state and cannot be copied.");
  CommandLineRuntime(CommandLineRuntime&&) =
      delete ("CommandLineRuntime manages active terminal output state and cannot be moved.");
  CommandLineRuntime& operator=(CommandLineRuntime&&) =
      delete ("CommandLineRuntime manages active terminal output state and cannot be moved.");
  ~CommandLineRuntime();

  void diagnostic(std::string_view level, std::string_view phase, std::string_view code, std::string_view message);
  void initializeMesh(const std::filesystem::path& mesh_file_path);
  void finalizeMesh(Isize node_number, Isize volume_element_number, Isize dof_number = 0);
  void initializeSolver(const CommandLineSolverConfig& config, std::fstream& error_finout,
                        const std::filesystem::path& output_directory = {});
  void updateSolver(std::span<const Real> residual, std::fstream& error_finout, int step);
  void reportNonfiniteResidual(std::span<const Real> residual, int step);
  void finalizeSolver(int step, bool completed);
  void initializeView(int snapshot_total, const std::filesystem::path& output_directory = {});
  void updateView();
  void finalizeView();
};

}  // namespace SubrosaDG

#endif  // SUBROSA_DG_VIEW_RUNTIME_CPP_

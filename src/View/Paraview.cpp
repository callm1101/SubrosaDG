/**
 * @file Paraview.cpp
 * @brief The header file of SubrosaDG paraview output.
 *
 * @author Yufei.Liu, Calm.Liu@outlook.com
 * @date 2023-12-10
 *
 * @version 0.1.0
 * @copyright Copyright (c) 2022 - 2027 by SubrosaDG developers. All rights reserved.
 * SubrosaDG is free software and is distributed under the MIT license.
 */

#ifndef SUBROSA_DG_PARAVIEW_CPP_
#define SUBROSA_DG_PARAVIEW_CPP_

#include <oneapi/tbb.h>

#include <Eigen/Core>
#include <array>
#include <cstdint>
#include <filesystem>
#include <format>
#include <magic_enum/magic_enum.hpp>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

#include "Mesh/ReadControl.cpp"
#include "Solver/SimulationControl.cpp"
#include "Utils/BasicDataType.cpp"
#include "Utils/Enum.cpp"
#include "View/IOControl.cpp"
#include "View/ViewRuntime.cpp"

namespace SubrosaDG {

template <typename SimulationControl>
inline void writeViewPieceBuffer(VtuLz4Writer& writer, const std::int64_t point_number, const std::int64_t cell_number,
                                 const std::span<const ViewVariableEnum> variable_type,
                                 const ViewPieceBuffer<SimulationControl>& piece_buffer) {
  std::vector<VtuVariableData> variables;
  variables.reserve(variable_type.size());
  for (const auto [i, variable] : std::views::enumerate(variable_type)) {
    const Eigen::Vector<Real, Eigen::Dynamic>& values = piece_buffer.node_variable_(i);
    variables.push_back(VtuVariableData{
        .name_ = magic_enum::enum_name(variable),
        .is_vector_ = isVectorViewVariable<SimulationControl>(variable),
        .bytes_ = std::as_bytes(std::span<const Real>{values.data(), static_cast<Usize>(values.size())}),
    });
  }
  writer.writePiece(
      point_number, cell_number, variables,
      std::as_bytes(std::span<const Real>{piece_buffer.node_coordinate_.data(),
                                          static_cast<Usize>(piece_buffer.node_coordinate_.size())}),
      std::as_bytes(std::span<const std::int64_t>{piece_buffer.element_connectivity_.data(),
                                                  static_cast<Usize>(piece_buffer.element_connectivity_.size())}),
      std::as_bytes(std::span<const std::int64_t>{piece_buffer.element_offset_.data(),
                                                  static_cast<Usize>(piece_buffer.element_offset_.size())}),
      std::as_bytes(std::span<const std::uint8_t>{piece_buffer.element_type_.data(),
                                                  static_cast<Usize>(piece_buffer.element_type_.size())}));
}

template <typename SimulationControl>
inline std::string View<SimulationControl>::getBaseName(const std::string_view physical_name, const int step) const {
  // Use std::vformat to avoid a Clang + libstdc++ 15/early-16 C++26 consteval
  // __check_dynamic_spec error on dynamic width specifiers ({:0{}d}).
  return std::vformat("{}_{}_{:0{}d}.vtu", std::make_format_args(this->output_file_name_prefix_, physical_name, step,
                                                                 this->iteration_order_));
}

template <typename SimulationControl>
template <typename ElementTrait>
inline void View<SimulationControl>::accumulateNodeVariable(
    const ViewVariable<ElementTrait, SimulationControl>& view_variable,
    Eigen::Array<Eigen::Vector<Real, Eigen::Dynamic>, Eigen::Dynamic, 1>& node_variable, const Isize node_index,
    const Isize column) const {
  auto handle_variable = [&](const Eigen::Index i, const ViewVariableEnum variable_x, const ViewVariableEnum variable_y,
                             const ViewVariableEnum variable_z) -> void {
    if constexpr (SimulationControl::kDimension == 1) {
      node_variable(i)(node_index) = view_variable.get(variable_x, column);
    } else if constexpr (SimulationControl::kDimension == 2) {
      node_variable(i)(node_index * 3) = view_variable.get(variable_x, column);
      node_variable(i)(node_index * 3 + 1) = view_variable.get(variable_y, column);
      node_variable(i)(node_index * 3 + 2) = 0.0_r;
    } else if constexpr (SimulationControl::kDimension == 3) {
      node_variable(i)(node_index * 3) = view_variable.get(variable_x, column);
      node_variable(i)(node_index * 3 + 1) = view_variable.get(variable_y, column);
      node_variable(i)(node_index * 3 + 2) = view_variable.get(variable_z, column);
    }
  };
  using enum ViewVariableEnum;
  for (const auto [i, variable] : std::views::enumerate(this->variable_type_)) {
    if (variable == Velocity) {
      handle_variable(i, VelocityX, VelocityY, VelocityZ);
    } else if (variable == MachNumber) {
      handle_variable(i, MachNumberX, MachNumberY, MachNumberZ);
    } else if (variable == Vorticity && SimulationControl::kDimension == 3) {
      handle_variable(i, VorticityX, VorticityY, VorticityZ);
    } else if (variable == HeatFlux) {
      handle_variable(i, HeatFluxX, HeatFluxY, HeatFluxZ);
    } else {
      node_variable(i)(node_index) = view_variable.get(variable, column);
    }
  }
}

template <typename SimulationControl>
template <typename VolumeElementTrait>
inline void View<SimulationControl>::writeVolumePiece(
    const VolumeElementMesh<VolumeElementTrait>& volume_element_mesh,
    const VolumeElementViewSolver<VolumeElementTrait, SimulationControl>& volume_element_view_solver,
    VtuLz4Writer& writer) const {
  constexpr std::array<int, VolumeElementTrait::kVtkElementNumber> kVtkTypeNumber{
      getElementVtkTypeNumber<VolumeElementTrait::kElementType>()};
  constexpr std::array<int, VolumeElementTrait::kVtkElementNumber> kVtkPerNodeNumber{
      getElementVtkPerNodeNumber<VolumeElementTrait::kElementType, VolumeElementTrait::kPolynomialOrder>()};
  constexpr std::array<int, VolumeElementTrait::kVtkAllNodeNumber> kVtkConnectivity{
      getElementVTKConnectivity<VolumeElementTrait::kElementType, VolumeElementTrait::kPolynomialOrder>()};
  ViewPieceBuffer<SimulationControl> piece_buffer;
  piece_buffer.template resize<VolumeElementTrait>(volume_element_mesh.number_, this->variable_type_);
  tbb::parallel_for(
      tbb::blocked_range<Isize>(0, volume_element_mesh.number_), [&](const tbb::blocked_range<Isize>& range) -> void {
        for (Isize i = range.begin(); i < range.end(); i++) {
          const std::int64_t node_base = static_cast<std::int64_t>(i) * VolumeElementTrait::kAllNodeNumber;
          const std::int64_t connectivity_base = static_cast<std::int64_t>(i) * VolumeElementTrait::kVtkAllNodeNumber;
          const std::int64_t cell_base = static_cast<std::int64_t>(i) * VolumeElementTrait::kVtkElementNumber;
          for (Isize j = 0; j < VolumeElementTrait::kAllNodeNumber; j++) {
            const Isize node_index = static_cast<Isize>(node_base + j);
            piece_buffer.node_coordinate_(Eigen::seqN(Eigen::fix<0>, Eigen::fix<SimulationControl::kDimension>),
                                          node_index) = volume_element_mesh.node_coordinate_(i).col(j);
            this->accumulateNodeVariable(volume_element_view_solver.view_variable_(i), piece_buffer.node_variable_,
                                         node_index, j);
          }
          for (Isize j = 0; j < VolumeElementTrait::kVtkAllNodeNumber; j++) {
            piece_buffer.element_connectivity_(static_cast<Isize>(connectivity_base + j)) =
                node_base + static_cast<std::int64_t>(kVtkConnectivity[static_cast<Usize>(j)]);
          }
          std::int64_t running_offset = connectivity_base;
          for (Isize j = 0; j < VolumeElementTrait::kVtkElementNumber; j++) {
            running_offset += static_cast<std::int64_t>(kVtkPerNodeNumber[static_cast<Usize>(j)]);
            piece_buffer.element_offset_(static_cast<Isize>(cell_base + j)) = running_offset;
            piece_buffer.element_type_(static_cast<Isize>(cell_base + j)) =
                static_cast<std::uint8_t>(kVtkTypeNumber[static_cast<Usize>(j)]);
          }
        }
      });
  writeViewPieceBuffer(writer,
                       static_cast<std::int64_t>(volume_element_mesh.number_) * VolumeElementTrait::kAllNodeNumber,
                       static_cast<std::int64_t>(volume_element_mesh.number_) * VolumeElementTrait::kVtkElementNumber,
                       this->variable_type_, piece_buffer);
}

template <typename SimulationControl>
template <typename AdjacencyElementTrait>
inline void View<SimulationControl>::writeAdjacencyPiece(
    const AdjacencyElementMesh<AdjacencyElementTrait>& adjacency_element_mesh,
    const AdjacencyElementViewSolver<AdjacencyElementTrait, SimulationControl>& adjacency_element_view_solver,
    const std::span<const Isize> boundary_indices, VtuLz4Writer& writer) const {
  const Isize element_number = static_cast<Isize>(boundary_indices.size());
  constexpr std::array<int, AdjacencyElementTrait::kVtkElementNumber> kVtkTypeNumber{
      getElementVtkTypeNumber<AdjacencyElementTrait::kElementType>()};
  constexpr std::array<int, AdjacencyElementTrait::kVtkElementNumber> kVtkPerNodeNumber{
      getElementVtkPerNodeNumber<AdjacencyElementTrait::kElementType, AdjacencyElementTrait::kPolynomialOrder>()};
  constexpr std::array<int, AdjacencyElementTrait::kVtkAllNodeNumber> kVtkConnectivity{
      getElementVTKConnectivity<AdjacencyElementTrait::kElementType, AdjacencyElementTrait::kPolynomialOrder>()};
  ViewPieceBuffer<SimulationControl> piece_buffer;
  piece_buffer.template resize<AdjacencyElementTrait>(element_number, this->variable_type_);
  tbb::parallel_for(tbb::blocked_range<Isize>(0, element_number), [&](const tbb::blocked_range<Isize>& range) -> void {
    for (Isize i = range.begin(); i < range.end(); i++) {
      const Isize boundary_local_index = boundary_indices[static_cast<Usize>(i)];
      const Isize element_index = adjacency_element_mesh.interior_number_ + boundary_local_index;
      const std::int64_t node_base = static_cast<std::int64_t>(i) * AdjacencyElementTrait::kAllNodeNumber;
      const std::int64_t connectivity_base = static_cast<std::int64_t>(i) * AdjacencyElementTrait::kVtkAllNodeNumber;
      const std::int64_t cell_base = static_cast<std::int64_t>(i) * AdjacencyElementTrait::kVtkElementNumber;
      for (Isize j = 0; j < AdjacencyElementTrait::kAllNodeNumber; j++) {
        const Isize node_index = static_cast<Isize>(node_base + j);
        piece_buffer.node_coordinate_(Eigen::seqN(Eigen::fix<0>, Eigen::fix<SimulationControl::kDimension>),
                                      node_index) = adjacency_element_mesh.node_coordinate_(element_index).col(j);
        this->accumulateNodeVariable(adjacency_element_view_solver.view_variable_(boundary_local_index),
                                     piece_buffer.node_variable_, node_index, j);
      }
      for (Isize j = 0; j < AdjacencyElementTrait::kVtkAllNodeNumber; j++) {
        piece_buffer.element_connectivity_(static_cast<Isize>(connectivity_base + j)) =
            node_base + static_cast<std::int64_t>(kVtkConnectivity[static_cast<Usize>(j)]);
      }
      std::int64_t running_offset = connectivity_base;
      for (Isize j = 0; j < AdjacencyElementTrait::kVtkElementNumber; j++) {
        running_offset += static_cast<std::int64_t>(kVtkPerNodeNumber[static_cast<Usize>(j)]);
        piece_buffer.element_offset_(static_cast<Isize>(cell_base + j)) = running_offset;
        piece_buffer.element_type_(static_cast<Isize>(cell_base + j)) =
            static_cast<std::uint8_t>(kVtkTypeNumber[static_cast<Usize>(j)]);
      }
    }
  });
  writeViewPieceBuffer(writer, static_cast<std::int64_t>(element_number) * AdjacencyElementTrait::kAllNodeNumber,
                       static_cast<std::int64_t>(element_number) * AdjacencyElementTrait::kVtkElementNumber,
                       this->variable_type_, piece_buffer);
}

template <typename SimulationControl>
template <typename AdjacencyElementTrait>
inline Eigen::Vector<Real, SimulationControl::kDimension> View<SimulationControl>::computeBoundaryForce(
    const AdjacencyElementViewSolver<AdjacencyElementTrait, SimulationControl>& adjacency_element_view_solver,
    const std::span<const Isize> boundary_indices) const {
  const Eigen::Vector<Real, SimulationControl::kDimension> zero_force =
      Eigen::Vector<Real, SimulationControl::kDimension>::Zero();
  if (boundary_indices.empty()) {
    return zero_force;
  }
  return tbb::parallel_reduce(
      tbb::blocked_range<Usize>(0, static_cast<Usize>(boundary_indices.size())), zero_force,
      [&](const tbb::blocked_range<Usize>& range, Eigen::Vector<Real, SimulationControl::kDimension> sum)
          -> Eigen::Vector<Real, SimulationControl::kDimension> {
        for (Usize i = range.begin(); i < range.end(); i++) {
          sum += adjacency_element_view_solver.force_.col(boundary_indices[i]);
        }
        return sum;
      },
      [](const Eigen::Vector<Real, SimulationControl::kDimension>& a,
         const Eigen::Vector<Real, SimulationControl::kDimension>& b)
          -> Eigen::Vector<Real, SimulationControl::kDimension> { return a + b; });
}

template <typename SimulationControl>
inline void View<SimulationControl>::writeVolumeView(const Mesh<SimulationControl>& mesh,
                                                     const ViewSolver<SimulationControl>& view_solver,
                                                     const std::string& base_name, const int step) const {
  VtuLz4Writer writer;
  constexpr std::array<Real, 3> kZeroForce{0.0_r, 0.0_r, 0.0_r};
  writer.writeFieldData(static_cast<std::int32_t>(step), view_solver.time_, kZeroForce);
  forEachVolumeElementType<SimulationControl>([&]<typename VolumeElementTrait>() -> void {
    const VolumeElementMesh<VolumeElementTrait>& volume_element_mesh =
        mesh.*Mesh<SimulationControl>::template getVolumeElement<VolumeElementTrait>();
    const VolumeElementViewSolver<VolumeElementTrait, SimulationControl>& volume_element_view_solver =
        view_solver.*ViewSolver<SimulationControl>::template getVolumeElement<VolumeElementTrait>();
    this->template writeVolumePiece<VolumeElementTrait>(volume_element_mesh, volume_element_view_solver, writer);
  });
  writer.save(this->output_directory_ / "vtu" / base_name);
}

template <typename SimulationControl>
inline void View<SimulationControl>::writeAdjacencyView(const Mesh<SimulationControl>& mesh,
                                                        const ViewSolver<SimulationControl>& view_solver,
                                                        const PhysicalInformation& physical_information,
                                                        const std::string& base_name, const int step) const {
  Eigen::Vector<Real, SimulationControl::kDimension> local_force{
      Eigen::Vector<Real, SimulationControl::kDimension>::Zero()};
  if constexpr (SimulationControl::kDimension >= 2) {
    forEachAdjacencyElementType<SimulationControl>([&]<typename AdjacencyElementTrait>() -> void {
      const AdjacencyElementViewSolver<AdjacencyElementTrait, SimulationControl>& adjacency_element_view_solver =
          view_solver.*ViewSolver<SimulationControl>::template getAdjacencyElement<AdjacencyElementTrait>();
      local_force += this->template computeBoundaryForce<AdjacencyElementTrait>(
          adjacency_element_view_solver,
          physical_information.template getBoundaryIndex<AdjacencyElementTrait::kElementType>());
    });
  }
  std::array<Real, 3> force{0.0_r, 0.0_r, 0.0_r};
  for (Isize d = 0; d < SimulationControl::kDimension; d++) {
    force[static_cast<Usize>(d)] = local_force(d);
  }
  VtuLz4Writer writer;
  writer.writeFieldData(static_cast<std::int32_t>(step), view_solver.time_, force);
  if constexpr (SimulationControl::kDimension >= 2) {
    forEachAdjacencyElementType<SimulationControl>([&]<typename AdjacencyElementTrait>() -> void {
      const AdjacencyElementMesh<AdjacencyElementTrait>& adjacency_element_mesh =
          mesh.*Mesh<SimulationControl>::template getAdjacencyElement<AdjacencyElementTrait>();
      const AdjacencyElementViewSolver<AdjacencyElementTrait, SimulationControl>& adjacency_element_view_solver =
          view_solver.*ViewSolver<SimulationControl>::template getAdjacencyElement<AdjacencyElementTrait>();
      this->template writeAdjacencyPiece<AdjacencyElementTrait>(
          adjacency_element_mesh, adjacency_element_view_solver,
          physical_information.template getBoundaryIndex<AdjacencyElementTrait::kElementType>(), writer);
    });
  }
  writer.save(this->output_directory_ / "vtu" / base_name);
}

template <typename SimulationControl>
inline void View<SimulationControl>::writeView(const Mesh<SimulationControl>& mesh,
                                               const ViewSolver<SimulationControl>& view_solver, const int step) const {
  this->writeVolumeView(mesh, view_solver, this->getBaseName("vc-1", step), step);
  if constexpr (SimulationControl::kDimension >= 2) {
    for (Isize i = 0; i < mesh.physical_.number_; i++) {
      const PhysicalInformation& physical_information = mesh.physical_.information_[static_cast<Usize>(i)];
      if (physical_information.dimension_ == SimulationControl::kDimension - 1 &&
          isWall(physical_information.boundary_condition_type_)) {
        this->writeAdjacencyView(mesh, view_solver, physical_information,
                                 this->getBaseName(physical_information.name_, step), step);
      }
    }
  }
}

template <typename SimulationControl>
inline void View<SimulationControl>::stepView(Mesh<SimulationControl>& mesh, Solver<SimulationControl>& solver,
                                              ViewSolver<SimulationControl>& view_solver, const int step) {
  solver.stepView(mesh, view_solver,
                  this->output_directory_ / std::format("raw/{}_{}.zst", this->output_file_name_prefix_, step));
  this->writeView(mesh, view_solver, step);
}

}  // namespace SubrosaDG

#endif  // SUBROSA_DG_PARAVIEW_CPP_

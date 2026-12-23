/**
 * @file Paraview.cpp
 * @brief The header file of SubrosaDG paraview output.
 *
 * @author Yufei.Liu, Calm.Liu@outlook.com | Chenyu.Bao, bcynuaa@163.com
 * @date 2023-12-10
 *
 * @version 0.1.0
 * @copyright Copyright (c) 2022 - 2026 by SubrosaDG developers. All rights reserved.
 * SubrosaDG is free software and is distributed under the MIT license.
 */

#ifndef SUBROSA_DG_PARAVIEW_CPP_
#define SUBROSA_DG_PARAVIEW_CPP_

#include <lz4.h>
#include <oneapi/tbb.h>

#include <Eigen/Core>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <iterator>
#include <magic_enum/magic_enum.hpp>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "Mesh/ReadControl.cpp"
#include "Solver/SimulationControl.cpp"
#include "Utils/BasicDataType.cpp"
#include "Utils/Concept.cpp"
#include "Utils/Enum.cpp"
#include "View/IOControl.cpp"

namespace SubrosaDG {

struct VtuLz4Writer {
  static constexpr std::size_t kLz4BlockSize = 32768;

  std::string xml_body_;
  std::vector<std::vector<char>> appended_blocks_;
  std::uint64_t current_offset_{0};

  VtuLz4Writer() {
    constexpr std::string_view kByteOrder = std::endian::native == std::endian::little ? "LittleEndian" : "BigEndian";
    std::format_to(std::back_inserter(this->xml_body_),
                   "<?xml version=\"1.0\"?>\n"
                   "<VTKFile type=\"UnstructuredGrid\" version=\"1.0\" byte_order=\"{}\" header_type=\"UInt64\" "
                   "compressor=\"vtkLZ4DataCompressor\">\n"
                   "  <UnstructuredGrid>\n",
                   kByteOrder);
  }

  [[nodiscard]] std::uint64_t appendCompressedBytes(const std::span<const std::byte> data) {
    const std::uint64_t array_offset = this->current_offset_;
    std::vector<char> block;
    const std::size_t total_bytes = data.size();
    if (total_bytes == 0) {
      block.resize(3 * sizeof(std::uint64_t), '\0');
    } else {
      const std::size_t block_number = (total_bytes - 1) / kLz4BlockSize + 1;
      const std::size_t last_block_size = total_bytes - (block_number - 1) * kLz4BlockSize;
      if (block_number == 1) {
        constexpr std::size_t kHeaderBytes = 4 * sizeof(std::uint64_t);
        const int source_size = static_cast<int>(total_bytes);
        const int destination_capacity = LZ4_compressBound(source_size);
        block.resize(kHeaderBytes + static_cast<std::size_t>(destination_capacity));
        const int compressed_size = LZ4_compress_default(
            reinterpret_cast<const char*>(data.data()), block.data() + kHeaderBytes, source_size, destination_capacity);
        const std::array<std::uint64_t, 4> header{1, static_cast<std::uint64_t>(kLz4BlockSize),
                                                  static_cast<std::uint64_t>(last_block_size),
                                                  static_cast<std::uint64_t>(compressed_size)};
        std::memcpy(block.data(), header.data(), kHeaderBytes);
        block.resize(kHeaderBytes + static_cast<std::size_t>(compressed_size));
      } else {
        const std::size_t header_bytes = (3 + block_number) * sizeof(std::uint64_t);
        std::vector<std::uint64_t> header(3 + block_number);
        header[0] = static_cast<std::uint64_t>(block_number);
        header[1] = static_cast<std::uint64_t>(kLz4BlockSize);
        header[2] = static_cast<std::uint64_t>(last_block_size);
        const int max_compressed_block_size = LZ4_compressBound(static_cast<int>(kLz4BlockSize));
        const std::size_t block_stride = static_cast<std::size_t>(max_compressed_block_size);
        std::vector<char> staging(block_number * block_stride);
        tbb::parallel_for(tbb::blocked_range<std::size_t>(0, block_number),
                          [&](const tbb::blocked_range<std::size_t>& range) -> void {
                            for (std::size_t b = range.begin(); b < range.end(); b++) {
                              const std::size_t source_offset = b * kLz4BlockSize;
                              const int source_size =
                                  static_cast<int>(b + 1 == block_number ? last_block_size : kLz4BlockSize);
                              const int compressed_size = LZ4_compress_default(
                                  reinterpret_cast<const char*>(data.data() + source_offset),
                                  staging.data() + b * block_stride, source_size, max_compressed_block_size);
                              header[3 + b] = static_cast<std::uint64_t>(compressed_size);
                            }
                          });
        std::size_t total_compressed_bytes = 0;
        for (std::size_t b = 0; b < block_number; b++) {
          total_compressed_bytes += static_cast<std::size_t>(header[3 + b]);
        }
        block.resize(header_bytes + total_compressed_bytes);
        std::memcpy(block.data(), header.data(), header_bytes);
        std::size_t destination_offset = header_bytes;
        for (std::size_t b = 0; b < block_number; b++) {
          const std::size_t compressed_size = static_cast<std::size_t>(header[3 + b]);
          std::memcpy(block.data() + destination_offset, staging.data() + b * block_stride, compressed_size);
          destination_offset += compressed_size;
        }
      }
    }
    this->current_offset_ += static_cast<std::uint64_t>(block.size());
    this->appended_blocks_.emplace_back(std::move(block));
    return array_offset;
  }

  template <ArithmeticScalar Scalar>
  [[nodiscard]] std::uint64_t appendArray(const Scalar& value) {
    return this->appendCompressedBytes(std::as_bytes(std::span<const Scalar, 1>{&value, 1}));
  }

  template <typename Derived>
    requires ArithmeticScalar<typename Derived::Scalar>
  [[nodiscard]] std::uint64_t appendArray(const Eigen::PlainObjectBase<Derived>& array) {
    return this->appendCompressedBytes(
        std::as_bytes(std::span<const typename Derived::Scalar>{array.data(), static_cast<Usize>(array.size())}));
  }

  void writeFieldData(const std::int32_t step, const Real time, const Eigen::Vector<Real, 3>& force) {
    constexpr std::string_view kRealTypeName = getVtkTypeName<Real>();
    const std::uint64_t step_offset = this->appendArray(step);
    const std::uint64_t time_offset = this->appendArray(time);
    const std::uint64_t force_offset = this->appendArray(force);
    std::format_to(
        std::back_inserter(this->xml_body_),
        "    <FieldData>\n"
        "      <DataArray type=\"Int32\" Name=\"TMSTEP\" NumberOfTuples=\"1\" format=\"appended\" offset=\"{}\"/>\n"
        "      <DataArray type=\"{}\" Name=\"TimeValue\" NumberOfTuples=\"1\" format=\"appended\" offset=\"{}\"/>\n"
        "      <DataArray type=\"{}\" Name=\"Force\" NumberOfComponents=\"3\" NumberOfTuples=\"1\" format=\"appended\" "
        "offset=\"{}\"/>\n"
        "    </FieldData>\n",
        step_offset, kRealTypeName, time_offset, kRealTypeName, force_offset);
  }

  template <typename SimulationControl>
  void writePiece(const std::int64_t point_number, const std::int64_t cell_number,
                  const std::span<const ViewVariableEnum> variable_type,
                  const ViewPieceBuffer<SimulationControl>& piece_buffer) {
    constexpr std::string_view kRealTypeName = getVtkTypeName<Real>();
    std::format_to(std::back_inserter(this->xml_body_),
                   "    <Piece NumberOfPoints=\"{}\" NumberOfCells=\"{}\">\n"
                   "      <PointData>\n",
                   point_number, cell_number);
    for (const auto [i, variable] : std::views::enumerate(variable_type)) {
      const std::uint64_t variable_offset = this->appendArray(piece_buffer.node_variable_(i));
      if (isVectorViewVariable<SimulationControl>(variable)) {
        std::format_to(
            std::back_inserter(this->xml_body_),
            "        <DataArray type=\"{}\" Name=\"{}\" NumberOfComponents=\"3\" format=\"appended\" offset=\"{}\"/>\n",
            kRealTypeName, magic_enum::enum_name(variable), variable_offset);
      } else {
        std::format_to(std::back_inserter(this->xml_body_),
                       "        <DataArray type=\"{}\" Name=\"{}\" format=\"appended\" offset=\"{}\"/>\n",
                       kRealTypeName, magic_enum::enum_name(variable), variable_offset);
      }
    }
    const std::uint64_t points_offset = this->appendArray(piece_buffer.node_coordinate_);
    const std::uint64_t connectivity_offset = this->appendArray(piece_buffer.element_connectivity_);
    const std::uint64_t offsets_offset = this->appendArray(piece_buffer.element_offset_);
    const std::uint64_t types_offset = this->appendArray(piece_buffer.element_type_);
    std::format_to(std::back_inserter(this->xml_body_),
                   "      </PointData>\n"
                   "      <Points>\n"
                   "        <DataArray type=\"{}\" NumberOfComponents=\"3\" format=\"appended\" offset=\"{}\"/>\n"
                   "      </Points>\n"
                   "      <Cells>\n"
                   "        <DataArray type=\"Int64\" Name=\"connectivity\" format=\"appended\" offset=\"{}\"/>\n"
                   "        <DataArray type=\"Int64\" Name=\"offsets\" format=\"appended\" offset=\"{}\"/>\n"
                   "        <DataArray type=\"UInt8\" Name=\"types\" format=\"appended\" offset=\"{}\"/>\n"
                   "      </Cells>\n"
                   "    </Piece>\n",
                   kRealTypeName, points_offset, connectivity_offset, offsets_offset, types_offset);
  }

  void save(const std::filesystem::path& file_path) const {
    std::ofstream fout(file_path, std::ios::binary | std::ios::trunc);
    fout.exceptions(std::ios::failbit | std::ios::badbit);
    fout.write(this->xml_body_.data(), static_cast<std::streamsize>(this->xml_body_.size()));
    constexpr std::string_view kAppendedHeader = "  </UnstructuredGrid>\n  <AppendedData encoding=\"raw\">\n_";
    fout.write(kAppendedHeader.data(), static_cast<std::streamsize>(kAppendedHeader.size()));
    for (const std::vector<char>& block : this->appended_blocks_) {
      fout.write(block.data(), static_cast<std::streamsize>(block.size()));
    }
    constexpr std::string_view kAppendedFooter = "\n  </AppendedData>\n</VTKFile>\n";
    fout.write(kAppendedFooter.data(), static_cast<std::streamsize>(kAppendedFooter.size()));
    fout.close();
  }
};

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
  writer.writePiece(static_cast<std::int64_t>(volume_element_mesh.number_) * VolumeElementTrait::kAllNodeNumber,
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
  writer.writePiece(static_cast<std::int64_t>(element_number) * AdjacencyElementTrait::kAllNodeNumber,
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
  writer.writeFieldData(static_cast<std::int32_t>(step), view_solver.time_, Eigen::Vector<Real, 3>::Zero());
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
  Eigen::Vector<Real, 3> force{Eigen::Vector<Real, 3>::Zero()};
  force(Eigen::seqN(Eigen::fix<0>, Eigen::fix<SimulationControl::kDimension>)) = local_force;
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
inline void View<SimulationControl>::stepView(Mesh<SimulationControl>& mesh, Solver<SimulationControl>& solver,
                                              ViewSolver<SimulationControl>& view_solver, const int step) {
  solver.stepView(mesh, view_solver,
                  this->output_directory_ / std::format("raw/{}_{}.zst", this->output_file_name_prefix_, step));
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

}  // namespace SubrosaDG

#endif  // SUBROSA_DG_PARAVIEW_CPP_

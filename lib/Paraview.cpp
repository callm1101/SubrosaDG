/**
 * @file Paraview.cpp
 * @brief Runtime implementation of LZ4-compressed VTU file output for SubrosaDG.
 *
 * @author Yufei.Liu, Calm.Liu@outlook.com
 * @date 2023-12-10
 *
 * @version 0.1.0
 * @copyright Copyright (c) 2022 - 2027 by SubrosaDG developers. All rights reserved.
 * SubrosaDG is free software and is distributed under the MIT license.
 */

#include <lz4.h>
#include <oneapi/tbb.h>

#include <array>
#include <bit>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <iterator>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "Utils/BasicDataType.cpp"
#include "View/ViewRuntime.cpp"

namespace SubrosaDG {

namespace {

inline constexpr std::string_view kRealVtkTypeName = std::same_as<Real, float> ? "Float32" : "Float64";

}  // namespace

VtuLz4Writer::VtuLz4Writer() {
  constexpr std::string_view kByteOrder = std::endian::native == std::endian::little ? "LittleEndian" : "BigEndian";
  std::format_to(std::back_inserter(this->xml_body_),
                 "<?xml version=\"1.0\"?>\n"
                 "<VTKFile type=\"UnstructuredGrid\" version=\"1.0\" byte_order=\"{}\" header_type=\"UInt64\" "
                 "compressor=\"vtkLZ4DataCompressor\">\n"
                 "  <UnstructuredGrid>\n",
                 kByteOrder);
}

std::uint64_t VtuLz4Writer::appendCompressedBytes(const std::span<const std::byte> data) {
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
      const int compressed_size = LZ4_compress_default(reinterpret_cast<const char*>(data.data()),
                                                       block.data() + kHeaderBytes, source_size, destination_capacity);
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
      tbb::parallel_for(
          tbb::blocked_range<std::size_t>(0, block_number), [&](const tbb::blocked_range<std::size_t>& range) -> void {
            for (std::size_t b = range.begin(); b < range.end(); b++) {
              const std::size_t source_offset = b * kLz4BlockSize;
              const int source_size = static_cast<int>(b + 1 == block_number ? last_block_size : kLz4BlockSize);
              const int compressed_size =
                  LZ4_compress_default(reinterpret_cast<const char*>(data.data() + source_offset),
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

void VtuLz4Writer::writeFieldData(const std::int32_t step, const Real time, const std::span<const Real, 3> force) {
  const std::uint64_t step_offset =
      this->appendCompressedBytes(std::as_bytes(std::span<const std::int32_t, 1>{&step, 1}));
  const std::uint64_t time_offset = this->appendCompressedBytes(std::as_bytes(std::span<const Real, 1>{&time, 1}));
  const std::uint64_t force_offset = this->appendCompressedBytes(std::as_bytes(force));
  std::format_to(
      std::back_inserter(this->xml_body_),
      "    <FieldData>\n"
      "      <DataArray type=\"Int32\" Name=\"TMSTEP\" NumberOfTuples=\"1\" format=\"appended\" offset=\"{}\"/>\n"
      "      <DataArray type=\"{}\" Name=\"TimeValue\" NumberOfTuples=\"1\" format=\"appended\" offset=\"{}\"/>\n"
      "      <DataArray type=\"{}\" Name=\"Force\" NumberOfComponents=\"3\" NumberOfTuples=\"1\" format=\"appended\" "
      "offset=\"{}\"/>\n"
      "    </FieldData>\n",
      step_offset, kRealVtkTypeName, time_offset, kRealVtkTypeName, force_offset);
}

void VtuLz4Writer::writePiece(const std::int64_t point_number, const std::int64_t cell_number,
                              const std::span<const VtuVariableData> variables,
                              const std::span<const std::byte> node_coordinates,
                              const std::span<const std::byte> element_connectivity,
                              const std::span<const std::byte> element_offsets,
                              const std::span<const std::byte> element_types) {
  std::format_to(std::back_inserter(this->xml_body_),
                 "    <Piece NumberOfPoints=\"{}\" NumberOfCells=\"{}\">\n"
                 "      <PointData>\n",
                 point_number, cell_number);
  for (const VtuVariableData& variable : variables) {
    const std::uint64_t variable_offset = this->appendCompressedBytes(variable.bytes_);
    if (variable.is_vector_) {
      std::format_to(
          std::back_inserter(this->xml_body_),
          "        <DataArray type=\"{}\" Name=\"{}\" NumberOfComponents=\"3\" format=\"appended\" offset=\"{}\"/>\n",
          kRealVtkTypeName, variable.name_, variable_offset);
    } else {
      std::format_to(std::back_inserter(this->xml_body_),
                     "        <DataArray type=\"{}\" Name=\"{}\" format=\"appended\" offset=\"{}\"/>\n",
                     kRealVtkTypeName, variable.name_, variable_offset);
    }
  }
  const std::uint64_t points_offset = this->appendCompressedBytes(node_coordinates);
  const std::uint64_t connectivity_offset = this->appendCompressedBytes(element_connectivity);
  const std::uint64_t offsets_offset = this->appendCompressedBytes(element_offsets);
  const std::uint64_t types_offset = this->appendCompressedBytes(element_types);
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
                 kRealVtkTypeName, points_offset, connectivity_offset, offsets_offset, types_offset);
}

void VtuLz4Writer::save(const std::filesystem::path& file_path) const {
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

}  // namespace SubrosaDG

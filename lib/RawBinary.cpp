/**
 * @file RawBinary.cpp
 * @brief Runtime implementation of Zstandard checkpoint compression for SubrosaDG.
 *
 * @author Yufei.Liu, Calm.Liu@outlook.com
 * @date 2023-11-17
 *
 * @version 0.1.0
 * @copyright Copyright (c) 2022 - 2027 by SubrosaDG developers. All rights reserved.
 * SubrosaDG is free software and is distributed under the MIT license.
 */

#include <zstd.h>

#include <cstddef>
#include <filesystem>
#include <format>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "View/ViewRuntime.cpp"

namespace SubrosaDG {

void RawBinaryCompress::write(const std::filesystem::path& raw_binary_path, const std::stringstream& raw_binary_ss) {
  const std::string_view raw_data = raw_binary_ss.view();
  const std::size_t compressed_bound = ZSTD_compressBound(raw_data.size());
  std::vector<char> compressed(compressed_bound);
  const std::size_t compressed_size =
      ZSTD_compress(compressed.data(), compressed_bound, raw_data.data(), raw_data.size(), 1);
  if (ZSTD_isError(compressed_size) != 0U) [[unlikely]] {
    throw std::runtime_error(
        std::format("Failed to compress {}: {}.", raw_binary_path, ZSTD_getErrorName(compressed_size)));
  }
  std::ofstream raw_binary_fout(raw_binary_path, std::ios::binary | std::ios::trunc);
  raw_binary_fout.exceptions(std::ios::failbit | std::ios::badbit);
  raw_binary_fout.write(compressed.data(), static_cast<std::streamsize>(compressed_size));
  raw_binary_fout.close();
}

void RawBinaryCompress::read(const std::filesystem::path& raw_binary_path, std::stringstream& raw_binary_ss) {
  std::ifstream raw_binary_fin(raw_binary_path, std::ios::binary | std::ios::ate);
  const std::streamoff compressed_size = raw_binary_fin.tellg();
  raw_binary_fin.seekg(0, std::ios::beg);
  std::vector<char> compressed(static_cast<std::size_t>(compressed_size));
  raw_binary_fin.exceptions(std::ios::failbit | std::ios::badbit);
  raw_binary_fin.read(compressed.data(), compressed_size);
  const unsigned long long original_size = ZSTD_getFrameContentSize(compressed.data(), compressed.size());
  if (original_size == ZSTD_CONTENTSIZE_ERROR || original_size == ZSTD_CONTENTSIZE_UNKNOWN) [[unlikely]] {
    throw std::runtime_error(std::format("Invalid zstd frame content size in {}.", raw_binary_path));
  }
  std::size_t decompressed_size = 0UZ;
  std::string decompressed;
  decompressed.resize_and_overwrite(
      static_cast<std::size_t>(original_size), [&](char* buffer, const std::size_t capacity) -> std::size_t {
        decompressed_size = ZSTD_decompress(buffer, capacity, compressed.data(), compressed.size());
        return ZSTD_isError(decompressed_size) != 0U ? 0UZ : decompressed_size;
      });
  if (ZSTD_isError(decompressed_size) != 0U) [[unlikely]] {
    throw std::runtime_error(
        std::format("Failed to decompress {}: {}.", raw_binary_path, ZSTD_getErrorName(decompressed_size)));
  }
  raw_binary_ss.str(std::move(decompressed));
  raw_binary_ss.clear();
}

}  // namespace SubrosaDG

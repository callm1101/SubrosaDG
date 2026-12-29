/**
 * @file RawBinary.cpp
 * @brief The header file of SubrosaDG raw binary output.
 *
 * @author Yufei.Liu, Calm.Liu@outlook.com
 * @date 2023-11-17
 *
 * @version 0.1.0
 * @copyright Copyright (c) 2022 - 2027 by SubrosaDG developers. All rights reserved.
 * SubrosaDG is free software and is distributed under the MIT license.
 */

#ifndef SUBROSA_DG_RAW_BINARY_CPP_
#define SUBROSA_DG_RAW_BINARY_CPP_

#include <filesystem>
#include <functional>
#include <future>
#include <sstream>

#include "Solver/SolveControl.cpp"
#include "Utils/BasicDataType.cpp"
#include "Utils/Constant.cpp"
#include "View/ViewRuntime.cpp"

namespace SubrosaDG {

template <typename VolumeElementTrait, typename SimulationControl>
inline void VolumeElementSolver<VolumeElementTrait, SimulationControl>::readVolumeElementRawBinary(
    std::stringstream& raw_binary_ss) {
  for (Isize i = 0; i < this->number_; i++) {
    raw_binary_ss.read(
        reinterpret_cast<char*>(this->variable_basis_function_coefficient_(i).data()),
        SimulationControl::kConservedVariableNumber * VolumeElementTrait::kBasisFunctionNumber * kRealSize);
  }
}

template <typename SimulationControl>
inline void Solver<SimulationControl>::readRawBinary(const std::filesystem::path& raw_binary_path, Real& time) {
  RawBinaryCompress::read(raw_binary_path, this->raw_binary_ss_);
  this->raw_binary_ss_.seekg(0, std::ios::beg);
  this->raw_binary_ss_.read(reinterpret_cast<char*>(&time), kRealSize);
  this->raw_binary_ss_.seekg(2 * kRealSize, std::ios::beg);
  forEachVolumeElementType<SimulationControl>([&]<typename VolumeElementTrait>() -> void {
    VolumeElementSolver<VolumeElementTrait, SimulationControl>& volume_element_solver =
        this->*getVolumeElement<VolumeElementTrait>();
    volume_element_solver.readVolumeElementRawBinary(this->raw_binary_ss_);
  });
}

template <typename VolumeElementTrait, typename SimulationControl>
inline void VolumeElementSolver<VolumeElementTrait, SimulationControl>::writeVolumeElementRawBinary(
    std::stringstream& raw_binary_ss) const {
  for (Isize i = 0; i < this->number_; i++) {
    raw_binary_ss.write(
        reinterpret_cast<const char*>(this->variable_basis_function_coefficient_(i).data()),
        SimulationControl::kConservedVariableNumber * VolumeElementTrait::kBasisFunctionNumber * kRealSize);
  }
}

template <typename SimulationControl>
inline void Solver<SimulationControl>::writeRawBinary(const std::filesystem::path& raw_binary_path, const Real time,
                                                      const Real delta_time) {
  if (this->write_raw_binary_future_.valid()) {
    this->write_raw_binary_future_.get();
  }
  this->raw_binary_ss_.clear();
  // The mesh and polynomial order fix the payload size for every frame in this solve.
  this->raw_binary_ss_.seekp(0, std::ios::beg);
  this->raw_binary_ss_.write(reinterpret_cast<const char*>(&time), kRealSize);
  this->raw_binary_ss_.write(reinterpret_cast<const char*>(&delta_time), kRealSize);
  forEachVolumeElementType<SimulationControl>([&]<typename VolumeElementTrait>() -> void {
    const VolumeElementSolver<VolumeElementTrait, SimulationControl>& volume_element_solver =
        this->*getVolumeElement<VolumeElementTrait>();
    volume_element_solver.writeVolumeElementRawBinary(this->raw_binary_ss_);
  });
  this->write_raw_binary_future_ =
      std::async(std::launch::async, RawBinaryCompress::write, raw_binary_path, std::cref(this->raw_binary_ss_));
}

}  // namespace SubrosaDG

#endif  // SUBROSA_DG_RAW_BINARY_CPP_

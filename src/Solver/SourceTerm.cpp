/**
 * @file SourceTerm.cpp
 * @brief This file contains the implementation of the source term for the governing equations.
 *
 * @author Yufei.Liu, Calm.Liu@outlook.com
 * @date 2024-05-13
 *
 * @version 0.1.0
 * @copyright Copyright (c) 2022 - 2027 by SubrosaDG developers. All rights reserved.
 * SubrosaDG is free software and is distributed under the MIT license.
 */

#ifndef SUBROSA_DG_SOURCE_TERM_CPP_
#define SUBROSA_DG_SOURCE_TERM_CPP_

#include <Eigen/Core>

#include "Solver/PhysicalModel.cpp"
#include "Solver/VariableConvertor.cpp"
#include "Utils/BasicDataType.cpp"
#include "Utils/Enum.cpp"

namespace SubrosaDG {

template <typename SimulationControl>
struct SourceTerm<SimulationControl, SourceTermEnum::None> {};

template <typename SimulationControl>
struct SourceTerm<SimulationControl, SourceTermEnum::Boussinesq> {
  static constexpr Real kGravity = 1.0_r;
  Real thermal_expansion_coefficient_;
  Real reference_temperature_;

  void computeSourceQuadrature(
      const Eigen::Vector<Real, SimulationControl::kComputationalVariableNumber>&
          quadrature_node_computational_variable,
      Eigen::Ref<Eigen::Vector<Real, SimulationControl::kConservedVariableNumber>> quadrature_node_source_quadrature,
      const Real jacobian_determinant_multiply_weight) const {
    quadrature_node_source_quadrature.setZero();
    const Real temperature = PhysicalModel<SimulationControl, PhysicalModelData>::computeTemperatureFromInternalEnergy(
        Variable<SimulationControl>::template getScalar<ComputationalVariableEnum::InternalEnergy>(
            quadrature_node_computational_variable));
    if constexpr (SimulationControl::kDimension == 2) {
      NormalFlux<SimulationControl>::template getScalar<ConservedVariableEnum::MomentumY>(
          quadrature_node_source_quadrature) =
          Variable<SimulationControl>::template getScalar<ComputationalVariableEnum::Density>(
              quadrature_node_computational_variable) *
          this->thermal_expansion_coefficient_ * (temperature - this->reference_temperature_) * kGravity *
          jacobian_determinant_multiply_weight;
    } else if constexpr (SimulationControl::kDimension == 3) {
      NormalFlux<SimulationControl>::template getScalar<ConservedVariableEnum::MomentumZ>(
          quadrature_node_source_quadrature) =
          Variable<SimulationControl>::template getScalar<ComputationalVariableEnum::Density>(
              quadrature_node_computational_variable) *
          this->thermal_expansion_coefficient_ * (temperature - this->reference_temperature_) * kGravity *
          jacobian_determinant_multiply_weight;
    }
  }
};

#ifdef SUBROSA_DG_GPU
template <typename SimulationControl>
struct SourceTermDevice<SimulationControl, SourceTermEnum::None> {
  void transferSourceTermToDevice([[maybe_unused]] const SourceTerm<SimulationControl>& source_term) {}
};

template <typename SimulationControl>
struct SourceTermDevice<SimulationControl, SourceTermEnum::Boussinesq> {
  static constexpr Real kGravity = 1.0_r;
  Real thermal_expansion_coefficient_;
  Real reference_temperature_;

  void transferSourceTermToDevice(const SourceTerm<SimulationControl>& source_term) {
    this->thermal_expansion_coefficient_ = source_term.thermal_expansion_coefficient_;
    this->reference_temperature_ = source_term.reference_temperature_;
  }

  void computeSourceQuadrature(
      const Device::StaticVector<Real, SimulationControl::kComputationalVariableNumber>&
          quadrature_node_computational_variable,
      Device::StaticVector<Real, SimulationControl::kConservedVariableNumber>& quadrature_node_source_quadrature,
      const Real jacobian_determinant_multiply_weight) const {
    quadrature_node_source_quadrature.setZero();
    const Real temperature = PhysicalModel<SimulationControl, PhysicalModelData>::computeTemperatureFromInternalEnergy(
        VariableDevice<SimulationControl>::template getScalar<ComputationalVariableEnum::InternalEnergy>(
            quadrature_node_computational_variable));
    if constexpr (SimulationControl::kDimension == 2) {
      NormalFluxDevice<SimulationControl>::template getScalar<ConservedVariableEnum::MomentumY>(
          quadrature_node_source_quadrature) =
          VariableDevice<SimulationControl>::template getScalar<ComputationalVariableEnum::Density>(
              quadrature_node_computational_variable) *
          this->thermal_expansion_coefficient_ * (temperature - this->reference_temperature_) * kGravity *
          jacobian_determinant_multiply_weight;
    } else if constexpr (SimulationControl::kDimension == 3) {
      NormalFluxDevice<SimulationControl>::template getScalar<ConservedVariableEnum::MomentumZ>(
          quadrature_node_source_quadrature) =
          VariableDevice<SimulationControl>::template getScalar<ComputationalVariableEnum::Density>(
              quadrature_node_computational_variable) *
          this->thermal_expansion_coefficient_ * (temperature - this->reference_temperature_) * kGravity *
          jacobian_determinant_multiply_weight;
    }
  }
};

#endif  // SUBROSA_DG_GPU

}  // namespace SubrosaDG

#endif  // SUBROSA_DG_SOURCE_TERM_CPP_

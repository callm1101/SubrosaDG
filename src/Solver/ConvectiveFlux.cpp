/**
 * @file ConvectiveFlux.cpp
 * @brief The header file of ConvectiveFlux.
 *
 * @author Yufei.Liu, Calm.Liu@outlook.com
 * @date 2023-11-07
 *
 * @version 0.1.0
 * @copyright Copyright (c) 2022 - 2027 by SubrosaDG developers. All rights reserved.
 * SubrosaDG is free software and is distributed under the MIT license.
 */

#ifndef SUBROSA_DG_CONVECTIVE_FLUX_CPP_
#define SUBROSA_DG_CONVECTIVE_FLUX_CPP_

#include <Eigen/Core>
#include <algorithm>
#include <cmath>
#ifdef SUBROSA_DG_GPU
#include <sycl/sycl.hpp>
#endif  // SUBROSA_DG_GPU

#include "Solver/BoundaryCondition.cpp"
#include "Solver/PhysicalModel.cpp"
#include "Solver/RiemannSolver.cpp"
#include "Solver/VariableConvertor.cpp"
#include "Utils/BasicDataType.cpp"
#include "Utils/Concept.cpp"
#include "Utils/Enum.cpp"

namespace SubrosaDG {

template <typename SimulationControl>
struct ConvectiveFlux {
  static void computeRawFlux(const Eigen::Vector<Real, SimulationControl::kComputationalVariableNumber>&
                                 quadrature_node_computational_variable,
                             Eigen::Matrix<Real, SimulationControl::kDimension,
                                           SimulationControl::kConservedVariableNumber>& convective_raw_flux) {
    const Real density = Variable<SimulationControl>::template getScalar<ComputationalVariableEnum::Density>(
        quadrature_node_computational_variable);
    const Eigen::Ref<const Eigen::Vector<Real, SimulationControl::kDimension>> velocity =
        Variable<SimulationControl>::template getVector<ComputationalVariableEnum::Velocity>(
            quadrature_node_computational_variable);
    RawFlux<SimulationControl>::template getScalarDimension<ConservedVariableEnum::Density>(convective_raw_flux) =
        density * velocity;
    const Real pressure = Variable<SimulationControl>::template getScalar<ComputationalVariableEnum::Pressure>(
        quadrature_node_computational_variable);
    RawFlux<SimulationControl>::template getVectorDimension<ConservedVariableEnum::Momentum>(convective_raw_flux) =
        density * velocity * velocity.transpose() +
        pressure * Eigen::Matrix<Real, SimulationControl::kDimension, SimulationControl::kDimension>::Identity();
    const Real internal_energy =
        Variable<SimulationControl>::template getScalar<ComputationalVariableEnum::InternalEnergy>(
            quadrature_node_computational_variable);
    if constexpr (IsCompressible<SimulationControl::kEquationModel>) {
      const Real total_energy = internal_energy + velocity.squaredNorm() / 2.0_r;
      RawFlux<SimulationControl>::template getScalarDimension<ConservedVariableEnum::DensityTotalEnergy>(
          convective_raw_flux) = (density * total_energy + pressure) * velocity;
    } else if constexpr (IsIncompressible<SimulationControl::kEquationModel>) {
      RawFlux<SimulationControl>::template getScalarDimension<ConservedVariableEnum::DensityInternalEnergy>(
          convective_raw_flux) = density * internal_energy * velocity;
    }
  }

  static void minusRawALEFlux(
      const Eigen::Vector<Real, SimulationControl::kDimension>& quadrature_node_rotation_velocity,
      const Eigen::Vector<Real, SimulationControl::kConservedVariableNumber>& quadrature_node_conserved_variable,
      Eigen::Matrix<Real, SimulationControl::kDimension, SimulationControl::kConservedVariableNumber>&
          convective_raw_flux) {
    convective_raw_flux -= quadrature_node_rotation_velocity * quadrature_node_conserved_variable.transpose();
  }

  static void addNormalFlux(const Eigen::Vector<Real, SimulationControl::kDimension>& normal_vector,
                            const Eigen::Vector<Real, SimulationControl::kComputationalVariableNumber>&
                                quadrature_node_computational_variable,
                            Eigen::Vector<Real, SimulationControl::kConservedVariableNumber>& convective_normal_flux) {
    const Real density = Variable<SimulationControl>::template getScalar<ComputationalVariableEnum::Density>(
        quadrature_node_computational_variable);
    const Eigen::Ref<const Eigen::Vector<Real, SimulationControl::kDimension>> velocity =
        Variable<SimulationControl>::template getVector<ComputationalVariableEnum::Velocity>(
            quadrature_node_computational_variable);
    const Real normal_velocity = velocity.transpose() * normal_vector;
    NormalFlux<SimulationControl>::template getScalar<ConservedVariableEnum::Density>(convective_normal_flux) +=
        density * normal_velocity;
    const Real pressure = Variable<SimulationControl>::template getScalar<ComputationalVariableEnum::Pressure>(
        quadrature_node_computational_variable);
    NormalFlux<SimulationControl>::template getVector<ConservedVariableEnum::Momentum>(convective_normal_flux) +=
        density * normal_velocity * velocity + pressure * normal_vector;
    const Real internal_energy =
        Variable<SimulationControl>::template getScalar<ComputationalVariableEnum::InternalEnergy>(
            quadrature_node_computational_variable);
    if constexpr (IsCompressible<SimulationControl::kEquationModel>) {
      const Real total_energy = internal_energy + velocity.squaredNorm() / 2.0_r;
      NormalFlux<SimulationControl>::template getScalar<ConservedVariableEnum::DensityTotalEnergy>(
          convective_normal_flux) += (density * total_energy + pressure) * normal_velocity;
    } else if constexpr (IsIncompressible<SimulationControl::kEquationModel>) {
      NormalFlux<SimulationControl>::template getScalar<ConservedVariableEnum::DensityInternalEnergy>(
          convective_normal_flux) += density * internal_energy * normal_velocity;
    }
  }

  static void minusNormalALEFlux(
      const Eigen::Vector<Real, SimulationControl::kDimension>& normal_vector,
      const Eigen::Vector<Real, SimulationControl::kDimension>& quadrature_node_rotation_velocity,
      const Eigen::Vector<Real, SimulationControl::kConservedVariableNumber>& quadrature_node_conserved_variable,
      Eigen::Vector<Real, SimulationControl::kConservedVariableNumber>& convective_normal_flux) {
    const Real rotation_normal_velocity = quadrature_node_rotation_velocity.transpose() * normal_vector;
    convective_normal_flux -= rotation_normal_velocity * quadrature_node_conserved_variable;
  }

  static void computeLaxFriedrichsFlux(
      const Eigen::Vector<Real, SimulationControl::kDimension>& normal_vector,
      const Eigen::Vector<Real, SimulationControl::kDimension>& quadrature_node_rotation_velocity,
      const Eigen::Vector<Real, SimulationControl::kConservedVariableNumber>& left_quadrature_node_conserved_variable,
      const Eigen::Vector<Real, SimulationControl::kComputationalVariableNumber>&
          left_quadrature_node_computational_variable,
      const Eigen::Vector<Real, SimulationControl::kConservedVariableNumber>& right_quadrature_node_conserved_variable,
      const Eigen::Vector<Real, SimulationControl::kComputationalVariableNumber>&
          right_quadrature_node_computational_variable,
      Eigen::Vector<Real, SimulationControl::kConservedVariableNumber>& convective_normal_flux) {
    convective_normal_flux.setZero();
    ConvectiveFlux<SimulationControl>::addNormalFlux(normal_vector, left_quadrature_node_computational_variable,
                                                     convective_normal_flux);
    ConvectiveFlux<SimulationControl>::minusNormalALEFlux(normal_vector, quadrature_node_rotation_velocity,
                                                          left_quadrature_node_conserved_variable,
                                                          convective_normal_flux);
    ConvectiveFlux<SimulationControl>::addNormalFlux(normal_vector, right_quadrature_node_computational_variable,
                                                     convective_normal_flux);
    ConvectiveFlux<SimulationControl>::minusNormalALEFlux(normal_vector, quadrature_node_rotation_velocity,
                                                          right_quadrature_node_conserved_variable,
                                                          convective_normal_flux);
    const Real left_normal_velocity =
        Variable<SimulationControl>::template getVector<ComputationalVariableEnum::Velocity>(
            left_quadrature_node_computational_variable)
            .transpose() *
        normal_vector;
    const Real right_normal_velocity =
        Variable<SimulationControl>::template getVector<ComputationalVariableEnum::Velocity>(
            right_quadrature_node_computational_variable)
            .transpose() *
        normal_vector;
    const Real left_sound_speed =
        PhysicalModel<SimulationControl, PhysicalModelData>::computeSoundSpeedFromDensityPressure(
            Variable<SimulationControl>::template getScalar<ComputationalVariableEnum::Density>(
                left_quadrature_node_computational_variable),
            Variable<SimulationControl>::template getScalar<ComputationalVariableEnum::Pressure>(
                left_quadrature_node_computational_variable));
    const Real right_sound_speed =
        PhysicalModel<SimulationControl, PhysicalModelData>::computeSoundSpeedFromDensityPressure(
            Variable<SimulationControl>::template getScalar<ComputationalVariableEnum::Density>(
                right_quadrature_node_computational_variable),
            Variable<SimulationControl>::template getScalar<ComputationalVariableEnum::Pressure>(
                right_quadrature_node_computational_variable));
    const Real rotation_normal_velocity = quadrature_node_rotation_velocity.transpose() * normal_vector;
    const Real spectral_radius =
        std::max(std::fabs(left_normal_velocity - rotation_normal_velocity) + left_sound_speed,
                 std::fabs(right_normal_velocity - rotation_normal_velocity) + right_sound_speed);
    convective_normal_flux -=
        spectral_radius * (right_quadrature_node_conserved_variable - left_quadrature_node_conserved_variable);
    convective_normal_flux /= 2.0_r;
  }

  static void computeHLLCFlux(
      const Eigen::Vector<Real, SimulationControl::kDimension>& normal_vector,
      const Eigen::Vector<Real, SimulationControl::kDimension>& quadrature_node_rotation_velocity,
      const Eigen::Vector<Real, SimulationControl::kConservedVariableNumber>& left_quadrature_node_conserved_variable,
      const Eigen::Vector<Real, SimulationControl::kComputationalVariableNumber>&
          left_quadrature_node_computational_variable,
      const Eigen::Vector<Real, SimulationControl::kConservedVariableNumber>& right_quadrature_node_conserved_variable,
      const Eigen::Vector<Real, SimulationControl::kComputationalVariableNumber>&
          right_quadrature_node_computational_variable,
      Eigen::Vector<Real, SimulationControl::kConservedVariableNumber>& convective_normal_flux)
    requires(SimulationControl::kEquationOfState == EquationOfStateEnum::IdealGas &&
             IsCompressible<SimulationControl::kEquationModel>)
  {
    convective_normal_flux.setZero();
    Real left_wave_speed = 0.0_r;
    Real right_wave_speed = 0.0_r;
    RiemannSolver<SimulationControl>::computeHLLCWaveSpeeds(
        normal_vector, quadrature_node_rotation_velocity, left_quadrature_node_computational_variable,
        right_quadrature_node_computational_variable, left_wave_speed, right_wave_speed);
    if (left_wave_speed >= 0.0_r) {
      ConvectiveFlux<SimulationControl>::addNormalFlux(normal_vector, left_quadrature_node_computational_variable,
                                                       convective_normal_flux);
      ConvectiveFlux<SimulationControl>::minusNormalALEFlux(normal_vector, quadrature_node_rotation_velocity,
                                                            left_quadrature_node_conserved_variable,
                                                            convective_normal_flux);
      return;
    }
    if (right_wave_speed <= 0.0_r) {
      ConvectiveFlux<SimulationControl>::addNormalFlux(normal_vector, right_quadrature_node_computational_variable,
                                                       convective_normal_flux);
      ConvectiveFlux<SimulationControl>::minusNormalALEFlux(normal_vector, quadrature_node_rotation_velocity,
                                                            right_quadrature_node_conserved_variable,
                                                            convective_normal_flux);
      return;
    }
    Real contact_wave_speed = 0.0_r;
    Real contact_pressure = 0.0_r;
    Eigen::Vector<Real, SimulationControl::kConservedVariableNumber> contact_conserved_variable;
    RiemannSolver<SimulationControl>::computeHLLCStarVariable(
        normal_vector, quadrature_node_rotation_velocity, left_quadrature_node_computational_variable,
        right_quadrature_node_computational_variable, left_wave_speed, right_wave_speed, contact_wave_speed,
        contact_pressure, contact_conserved_variable);
    const Real rotation_normal_velocity = quadrature_node_rotation_velocity.transpose() * normal_vector;
    convective_normal_flux.noalias() = contact_wave_speed * contact_conserved_variable;
    NormalFlux<SimulationControl>::template getVector<ConservedVariableEnum::Momentum>(convective_normal_flux) +=
        contact_pressure * normal_vector;
    NormalFlux<SimulationControl>::template getScalar<ConservedVariableEnum::DensityTotalEnergy>(
        convective_normal_flux) += contact_pressure * (contact_wave_speed + rotation_normal_velocity);
  }

  static void computeRoeFlux(
      const Eigen::Vector<Real, SimulationControl::kDimension>& normal_vector,
      const Eigen::Vector<Real, SimulationControl::kDimension>& quadrature_node_rotation_velocity,
      const Eigen::Vector<Real, SimulationControl::kConservedVariableNumber>& left_quadrature_node_conserved_variable,
      const Eigen::Vector<Real, SimulationControl::kComputationalVariableNumber>&
          left_quadrature_node_computational_variable,
      const Eigen::Vector<Real, SimulationControl::kConservedVariableNumber>& right_quadrature_node_conserved_variable,
      const Eigen::Vector<Real, SimulationControl::kComputationalVariableNumber>&
          right_quadrature_node_computational_variable,
      Eigen::Vector<Real, SimulationControl::kConservedVariableNumber>& convective_normal_flux)
    requires(SimulationControl::kEquationOfState == EquationOfStateEnum::IdealGas &&
             IsCompressible<SimulationControl::kEquationModel>)
  {
    convective_normal_flux.setZero();
    ConvectiveFlux<SimulationControl>::addNormalFlux(normal_vector, left_quadrature_node_computational_variable,
                                                     convective_normal_flux);
    ConvectiveFlux<SimulationControl>::minusNormalALEFlux(normal_vector, quadrature_node_rotation_velocity,
                                                          left_quadrature_node_conserved_variable,
                                                          convective_normal_flux);
    ConvectiveFlux<SimulationControl>::addNormalFlux(normal_vector, right_quadrature_node_computational_variable,
                                                     convective_normal_flux);
    ConvectiveFlux<SimulationControl>::minusNormalALEFlux(normal_vector, quadrature_node_rotation_velocity,
                                                          right_quadrature_node_conserved_variable,
                                                          convective_normal_flux);
    Eigen::Vector<Real, SimulationControl::kConservedVariableNumber> roe_dissipation;
    RiemannSolver<SimulationControl>::computeRoeDissipation(
        normal_vector, quadrature_node_rotation_velocity, left_quadrature_node_computational_variable,
        right_quadrature_node_computational_variable, roe_dissipation);
    convective_normal_flux -= roe_dissipation;
    convective_normal_flux /= 2.0_r;
  }

  static void computeTRRSFlux(
      const Eigen::Vector<Real, SimulationControl::kDimension>& normal_vector,
      const Eigen::Vector<Real, SimulationControl::kDimension>& quadrature_node_rotation_velocity,
      [[maybe_unused]] const Eigen::Vector<Real, SimulationControl::kConservedVariableNumber>&
          left_quadrature_node_conserved_variable,
      const Eigen::Vector<Real, SimulationControl::kComputationalVariableNumber>&
          left_quadrature_node_computational_variable,
      [[maybe_unused]] const Eigen::Vector<Real, SimulationControl::kConservedVariableNumber>&
          right_quadrature_node_conserved_variable,
      const Eigen::Vector<Real, SimulationControl::kComputationalVariableNumber>&
          right_quadrature_node_computational_variable,
      Eigen::Vector<Real, SimulationControl::kConservedVariableNumber>& convective_normal_flux) {
    convective_normal_flux.setZero();
    Eigen::Vector<Real, SimulationControl::kComputationalVariableNumber> star_computational_variable;
    RiemannSolver<SimulationControl>::computeTRRSVariable(
        normal_vector, quadrature_node_rotation_velocity, left_quadrature_node_computational_variable,
        right_quadrature_node_computational_variable, star_computational_variable);
    Eigen::Vector<Real, SimulationControl::kConservedVariableNumber> star_conserved_variable;
    Variable<SimulationControl>::convertConservedFromComputational(star_computational_variable,
                                                                   star_conserved_variable);
    ConvectiveFlux<SimulationControl>::addNormalFlux(normal_vector, star_computational_variable,
                                                     convective_normal_flux);
    ConvectiveFlux<SimulationControl>::minusNormalALEFlux(normal_vector, quadrature_node_rotation_velocity,
                                                          star_conserved_variable, convective_normal_flux);
  }

  static void addVariableQuadratureRawFlux(
      const Eigen::Vector<Real, SimulationControl::kDimension>& quadrature_node_rotation_velocity,
      const Eigen::Vector<Real, SimulationControl::kConservedVariableNumber>& quadrature_node_conserved_variable,
      const Eigen::Vector<Real, SimulationControl::kComputationalVariableNumber>&
          quadrature_node_computational_variable,
      const Eigen::Matrix<Real, SimulationControl::kDimension, SimulationControl::kDimension>&
          jacobian_transpose_inverse_multiply_determinant_and_weight,
      Eigen::Ref<Eigen::Matrix<Real, SimulationControl::kConservedVariableNumber, SimulationControl::kDimension>>
          quadrature_node_variable_quadrature) {
    Eigen::Matrix<Real, SimulationControl::kDimension, SimulationControl::kConservedVariableNumber> convective_raw_flux;
    ConvectiveFlux<SimulationControl>::computeRawFlux(quadrature_node_computational_variable, convective_raw_flux);
    ConvectiveFlux<SimulationControl>::minusRawALEFlux(quadrature_node_rotation_velocity,
                                                       quadrature_node_conserved_variable, convective_raw_flux);
    quadrature_node_variable_quadrature.noalias() +=
        convective_raw_flux.transpose() * jacobian_transpose_inverse_multiply_determinant_and_weight;
  }

  static void addVariableInteriorAdjacencyQuadratureNormalFlux(
      const Eigen::Vector<Real, SimulationControl::kDimension>& normal_vector,
      const Eigen::Vector<Real, SimulationControl::kDimension>& quadrature_node_rotation_velocity,
      const Eigen::Vector<Real, SimulationControl::kConservedVariableNumber>& left_quadrature_node_conserved_variable,
      const Eigen::Vector<Real, SimulationControl::kComputationalVariableNumber>&
          left_quadrature_node_computational_variable,
      const Eigen::Vector<Real, SimulationControl::kConservedVariableNumber>& right_quadrature_node_conserved_variable,
      const Eigen::Vector<Real, SimulationControl::kComputationalVariableNumber>&
          right_quadrature_node_computational_variable,
      Eigen::Vector<Real, SimulationControl::kConservedVariableNumber>& quadrature_node_variable_adjacency_quadrature,
      const Real jacobian_determinant_multiply_weight) {
    Eigen::Vector<Real, SimulationControl::kConservedVariableNumber> convective_normal_flux;
    if constexpr (SimulationControl::kConvectiveFlux == ConvectiveFluxEnum::LaxFriedrichs) {
      ConvectiveFlux<SimulationControl>::computeLaxFriedrichsFlux(
          normal_vector, quadrature_node_rotation_velocity, left_quadrature_node_conserved_variable,
          left_quadrature_node_computational_variable, right_quadrature_node_conserved_variable,
          right_quadrature_node_computational_variable, convective_normal_flux);
    } else if constexpr (SimulationControl::kConvectiveFlux == ConvectiveFluxEnum::HLLC) {
      ConvectiveFlux<SimulationControl>::computeHLLCFlux(
          normal_vector, quadrature_node_rotation_velocity, left_quadrature_node_conserved_variable,
          left_quadrature_node_computational_variable, right_quadrature_node_conserved_variable,
          right_quadrature_node_computational_variable, convective_normal_flux);
    } else if constexpr (SimulationControl::kConvectiveFlux == ConvectiveFluxEnum::Roe) {
      ConvectiveFlux<SimulationControl>::computeRoeFlux(
          normal_vector, quadrature_node_rotation_velocity, left_quadrature_node_conserved_variable,
          left_quadrature_node_computational_variable, right_quadrature_node_conserved_variable,
          right_quadrature_node_computational_variable, convective_normal_flux);
    } else if constexpr (SimulationControl::kConvectiveFlux == ConvectiveFluxEnum::TRRS) {
      ConvectiveFlux<SimulationControl>::computeTRRSFlux(
          normal_vector, quadrature_node_rotation_velocity, left_quadrature_node_conserved_variable,
          left_quadrature_node_computational_variable, right_quadrature_node_conserved_variable,
          right_quadrature_node_computational_variable, convective_normal_flux);
    } else {
      static_assert(false, "Unsupported ConvectiveFluxEnum.");
    }
    quadrature_node_variable_adjacency_quadrature.noalias() +=
        convective_normal_flux * jacobian_determinant_multiply_weight;
  }

  static void addVariableBoundaryAdjacencyQuadratureNormalFlux(
      const Eigen::Vector<Real, SimulationControl::kDimension>& normal_vector,
      const Eigen::Vector<Real, SimulationControl::kDimension>& quadrature_node_rotation_velocity,
      const Eigen::Vector<Real, SimulationControl::kComputationalVariableNumber>&
          left_quadrature_node_computational_variable,
      const Eigen::Vector<Real, SimulationControl::kComputationalVariableNumber>&
          right_quadrature_node_computational_variable,
      Eigen::Vector<Real, SimulationControl::kComputationalVariableNumber>&
          boundary_quadrature_node_computational_variable,
      Eigen::Vector<Real, SimulationControl::kConservedVariableNumber>& quadrature_node_variable_adjacency_quadrature,
      const BoundaryConditionEnum boundary_condition_type, const Real jacobian_determinant_multiply_weight) {
    Eigen::Vector<Real, SimulationControl::kConservedVariableNumber> boundary_quadrature_node_conserved_variable;
    BoundaryCondition<SimulationControl>::computeBoundaryVariable(
        normal_vector, quadrature_node_rotation_velocity, left_quadrature_node_computational_variable,
        right_quadrature_node_computational_variable, boundary_quadrature_node_computational_variable,
        boundary_condition_type);
    Variable<SimulationControl>::convertConservedFromComputational(boundary_quadrature_node_computational_variable,
                                                                   boundary_quadrature_node_conserved_variable);
    Eigen::Vector<Real, SimulationControl::kConservedVariableNumber> convective_normal_flux;
    convective_normal_flux.setZero();
    ConvectiveFlux<SimulationControl>::addNormalFlux(normal_vector, boundary_quadrature_node_computational_variable,
                                                     convective_normal_flux);
    ConvectiveFlux<SimulationControl>::minusNormalALEFlux(normal_vector, quadrature_node_rotation_velocity,
                                                          boundary_quadrature_node_conserved_variable,
                                                          convective_normal_flux);
    quadrature_node_variable_adjacency_quadrature.noalias() +=
        convective_normal_flux * jacobian_determinant_multiply_weight;
  }
};

#ifdef SUBROSA_DG_GPU
template <typename SimulationControl>
struct ConvectiveFluxDevice {
  static void computeRawFlux(const Device::StaticVector<Real, SimulationControl::kComputationalVariableNumber>&
                                 quadrature_node_computational_variable,
                             Device::StaticMatrix<Real, SimulationControl::kDimension,
                                                  SimulationControl::kConservedVariableNumber>& convective_raw_flux) {
    const Real density = VariableDevice<SimulationControl>::template getScalar<ComputationalVariableEnum::Density>(
        quadrature_node_computational_variable);
    const Device::DenseVectorView<const Real, SimulationControl::kDimension> velocity =
        VariableDevice<SimulationControl>::template getVector<ComputationalVariableEnum::Velocity>(
            quadrature_node_computational_variable);
    const Device::DenseVectorView<Real, SimulationControl::kDimension> density_flux =
        RawFluxDevice<SimulationControl>::template getScalarDimension<ConservedVariableEnum::Density>(
            convective_raw_flux);
    for (Isize m = 0; m < SimulationControl::kDimension; m++) {
      density_flux(m) = density * velocity(m);
    }
    const Real pressure = VariableDevice<SimulationControl>::template getScalar<ComputationalVariableEnum::Pressure>(
        quadrature_node_computational_variable);
    const Device::DenseMatrixView<Real, SimulationControl::kDimension, SimulationControl::kDimension> momentum_flux =
        RawFluxDevice<SimulationControl>::template getVectorDimension<ConservedVariableEnum::Momentum>(
            convective_raw_flux);
    for (Isize m = 0; m < SimulationControl::kDimension; m++) {
      for (Isize n = 0; n < SimulationControl::kDimension; n++) {
        momentum_flux(m, n) = density * velocity(m) * velocity(n) + (m == n ? pressure : 0.0_r);
      }
    }
    const Real internal_energy =
        VariableDevice<SimulationControl>::template getScalar<ComputationalVariableEnum::InternalEnergy>(
            quadrature_node_computational_variable);
    if constexpr (IsCompressible<SimulationControl::kEquationModel>) {
      const Real total_energy = internal_energy + velocity.squaredNorm() / 2.0_r;
      const Device::DenseVectorView<Real, SimulationControl::kDimension> energy_flux =
          RawFluxDevice<SimulationControl>::template getScalarDimension<ConservedVariableEnum::DensityTotalEnergy>(
              convective_raw_flux);
      for (Isize m = 0; m < SimulationControl::kDimension; m++) {
        energy_flux(m) = (density * total_energy + pressure) * velocity(m);
      }
    } else if constexpr (IsIncompressible<SimulationControl::kEquationModel>) {
      const Device::DenseVectorView<Real, SimulationControl::kDimension> energy_flux =
          RawFluxDevice<SimulationControl>::template getScalarDimension<ConservedVariableEnum::DensityInternalEnergy>(
              convective_raw_flux);
      for (Isize m = 0; m < SimulationControl::kDimension; m++) {
        energy_flux(m) = density * internal_energy * velocity(m);
      }
    }
  }

  static void minusRawALEFlux(
      const Device::StaticVector<Real, SimulationControl::kDimension>& quadrature_node_rotation_velocity,
      const Device::StaticVector<Real, SimulationControl::kConservedVariableNumber>& quadrature_node_conserved_variable,
      Device::StaticMatrix<Real, SimulationControl::kDimension, SimulationControl::kConservedVariableNumber>&
          convective_raw_flux) {
    for (Isize m = 0; m < SimulationControl::kDimension; m++) {
      for (Isize n = 0; n < SimulationControl::kConservedVariableNumber; n++) {
        convective_raw_flux(m, n) -= quadrature_node_rotation_velocity(m) * quadrature_node_conserved_variable(n);
      }
    }
  }

  static void addNormalFlux(
      const Device::VectorView<const Real, SimulationControl::kDimension> normal_vector,
      const Device::StaticVector<Real, SimulationControl::kComputationalVariableNumber>&
          quadrature_node_computational_variable,
      Device::StaticVector<Real, SimulationControl::kConservedVariableNumber>& convective_normal_flux) {
    const Real density = VariableDevice<SimulationControl>::template getScalar<ComputationalVariableEnum::Density>(
        quadrature_node_computational_variable);
    const Device::DenseVectorView<const Real, SimulationControl::kDimension> velocity =
        VariableDevice<SimulationControl>::template getVector<ComputationalVariableEnum::Velocity>(
            quadrature_node_computational_variable);
    Real normal_velocity = 0.0_r;
    for (Isize m = 0; m < SimulationControl::kDimension; m++) {
      normal_velocity += velocity(m) * normal_vector(m);
    }
    NormalFluxDevice<SimulationControl>::template getScalar<ConservedVariableEnum::Density>(convective_normal_flux) +=
        density * normal_velocity;
    const Real pressure = VariableDevice<SimulationControl>::template getScalar<ComputationalVariableEnum::Pressure>(
        quadrature_node_computational_variable);
    const Device::DenseVectorView<Real, SimulationControl::kDimension> momentum_flux =
        NormalFluxDevice<SimulationControl>::template getVector<ConservedVariableEnum::Momentum>(
            convective_normal_flux);
    for (Isize m = 0; m < SimulationControl::kDimension; m++) {
      momentum_flux(m) += density * normal_velocity * velocity(m) + pressure * normal_vector(m);
    }
    const Real internal_energy =
        VariableDevice<SimulationControl>::template getScalar<ComputationalVariableEnum::InternalEnergy>(
            quadrature_node_computational_variable);
    if constexpr (IsCompressible<SimulationControl::kEquationModel>) {
      const Real total_energy = internal_energy + velocity.squaredNorm() / 2.0_r;
      NormalFluxDevice<SimulationControl>::template getScalar<ConservedVariableEnum::DensityTotalEnergy>(
          convective_normal_flux) += (density * total_energy + pressure) * normal_velocity;
    } else if constexpr (IsIncompressible<SimulationControl::kEquationModel>) {
      NormalFluxDevice<SimulationControl>::template getScalar<ConservedVariableEnum::DensityInternalEnergy>(
          convective_normal_flux) += density * internal_energy * normal_velocity;
    }
  }

  static void minusNormalALEFlux(
      const Device::VectorView<const Real, SimulationControl::kDimension> normal_vector,
      const Device::StaticVector<Real, SimulationControl::kDimension>& quadrature_node_rotation_velocity,
      const Device::StaticVector<Real, SimulationControl::kConservedVariableNumber>& quadrature_node_conserved_variable,
      Device::StaticVector<Real, SimulationControl::kConservedVariableNumber>& convective_normal_flux) {
    Real rotation_normal_velocity = 0.0_r;
    for (Isize m = 0; m < SimulationControl::kDimension; m++) {
      rotation_normal_velocity += quadrature_node_rotation_velocity(m) * normal_vector(m);
    }
    for (Isize m = 0; m < SimulationControl::kConservedVariableNumber; m++) {
      convective_normal_flux(m) -= rotation_normal_velocity * quadrature_node_conserved_variable(m);
    }
  }

  static void computeLaxFriedrichsFlux(
      const Device::VectorView<const Real, SimulationControl::kDimension> normal_vector,
      const Device::StaticVector<Real, SimulationControl::kDimension>& quadrature_node_rotation_velocity,
      const Device::StaticVector<Real, SimulationControl::kConservedVariableNumber>&
          left_quadrature_node_conserved_variable,
      const Device::StaticVector<Real, SimulationControl::kComputationalVariableNumber>&
          left_quadrature_node_computational_variable,
      const Device::StaticVector<Real, SimulationControl::kConservedVariableNumber>&
          right_quadrature_node_conserved_variable,
      const Device::StaticVector<Real, SimulationControl::kComputationalVariableNumber>&
          right_quadrature_node_computational_variable,
      Device::StaticVector<Real, SimulationControl::kConservedVariableNumber>& convective_normal_flux) {
    convective_normal_flux.setZero();
    ConvectiveFluxDevice<SimulationControl>::addNormalFlux(normal_vector, left_quadrature_node_computational_variable,
                                                           convective_normal_flux);
    ConvectiveFluxDevice<SimulationControl>::minusNormalALEFlux(normal_vector, quadrature_node_rotation_velocity,
                                                                left_quadrature_node_conserved_variable,
                                                                convective_normal_flux);
    ConvectiveFluxDevice<SimulationControl>::addNormalFlux(normal_vector, right_quadrature_node_computational_variable,
                                                           convective_normal_flux);
    ConvectiveFluxDevice<SimulationControl>::minusNormalALEFlux(normal_vector, quadrature_node_rotation_velocity,
                                                                right_quadrature_node_conserved_variable,
                                                                convective_normal_flux);
    const Device::DenseVectorView<const Real, SimulationControl::kDimension> left_velocity =
        VariableDevice<SimulationControl>::template getVector<ComputationalVariableEnum::Velocity>(
            left_quadrature_node_computational_variable);
    const Device::DenseVectorView<const Real, SimulationControl::kDimension> right_velocity =
        VariableDevice<SimulationControl>::template getVector<ComputationalVariableEnum::Velocity>(
            right_quadrature_node_computational_variable);
    Real left_normal_velocity = 0.0_r;
    Real right_normal_velocity = 0.0_r;
    for (Isize m = 0; m < SimulationControl::kDimension; m++) {
      left_normal_velocity += left_velocity(m) * normal_vector(m);
      right_normal_velocity += right_velocity(m) * normal_vector(m);
    }
    const Real left_sound_speed =
        PhysicalModel<SimulationControl, PhysicalModelData>::computeSoundSpeedFromDensityPressure(
            VariableDevice<SimulationControl>::template getScalar<ComputationalVariableEnum::Density>(
                left_quadrature_node_computational_variable),
            VariableDevice<SimulationControl>::template getScalar<ComputationalVariableEnum::Pressure>(
                left_quadrature_node_computational_variable));
    const Real right_sound_speed =
        PhysicalModel<SimulationControl, PhysicalModelData>::computeSoundSpeedFromDensityPressure(
            VariableDevice<SimulationControl>::template getScalar<ComputationalVariableEnum::Density>(
                right_quadrature_node_computational_variable),
            VariableDevice<SimulationControl>::template getScalar<ComputationalVariableEnum::Pressure>(
                right_quadrature_node_computational_variable));
    Real rotation_normal_velocity = 0.0_r;
    for (Isize m = 0; m < SimulationControl::kDimension; m++) {
      rotation_normal_velocity += quadrature_node_rotation_velocity(m) * normal_vector(m);
    }
    const Real spectral_radius =
        sycl::max(sycl::fabs(left_normal_velocity - rotation_normal_velocity) + left_sound_speed,
                  sycl::fabs(right_normal_velocity - rotation_normal_velocity) + right_sound_speed);
    for (Isize m = 0; m < SimulationControl::kConservedVariableNumber; m++) {
      convective_normal_flux(m) -=
          spectral_radius * (right_quadrature_node_conserved_variable(m) - left_quadrature_node_conserved_variable(m));
      convective_normal_flux(m) /= 2.0_r;
    }
  }

  static void computeHLLCFlux(
      const Device::VectorView<const Real, SimulationControl::kDimension> normal_vector,
      const Device::StaticVector<Real, SimulationControl::kDimension>& quadrature_node_rotation_velocity,
      const Device::StaticVector<Real, SimulationControl::kConservedVariableNumber>&
          left_quadrature_node_conserved_variable,
      const Device::StaticVector<Real, SimulationControl::kComputationalVariableNumber>&
          left_quadrature_node_computational_variable,
      const Device::StaticVector<Real, SimulationControl::kConservedVariableNumber>&
          right_quadrature_node_conserved_variable,
      const Device::StaticVector<Real, SimulationControl::kComputationalVariableNumber>&
          right_quadrature_node_computational_variable,
      Device::StaticVector<Real, SimulationControl::kConservedVariableNumber>& convective_normal_flux)
    requires(SimulationControl::kEquationOfState == EquationOfStateEnum::IdealGas &&
             IsCompressible<SimulationControl::kEquationModel>)
  {
    convective_normal_flux.setZero();
    Real left_wave_speed = 0.0_r;
    Real right_wave_speed = 0.0_r;
    RiemannSolverDevice<SimulationControl>::computeHLLCWaveSpeeds(
        normal_vector, quadrature_node_rotation_velocity, left_quadrature_node_computational_variable,
        right_quadrature_node_computational_variable, left_wave_speed, right_wave_speed);
    if (left_wave_speed >= 0.0_r) {
      ConvectiveFluxDevice<SimulationControl>::addNormalFlux(normal_vector, left_quadrature_node_computational_variable,
                                                             convective_normal_flux);
      ConvectiveFluxDevice<SimulationControl>::minusNormalALEFlux(normal_vector, quadrature_node_rotation_velocity,
                                                                  left_quadrature_node_conserved_variable,
                                                                  convective_normal_flux);
      return;
    }
    if (right_wave_speed <= 0.0_r) {
      ConvectiveFluxDevice<SimulationControl>::addNormalFlux(
          normal_vector, right_quadrature_node_computational_variable, convective_normal_flux);
      ConvectiveFluxDevice<SimulationControl>::minusNormalALEFlux(normal_vector, quadrature_node_rotation_velocity,
                                                                  right_quadrature_node_conserved_variable,
                                                                  convective_normal_flux);
      return;
    }
    Real contact_wave_speed = 0.0_r;
    Real contact_pressure = 0.0_r;
    Device::StaticVector<Real, SimulationControl::kConservedVariableNumber> contact_conserved_variable;
    RiemannSolverDevice<SimulationControl>::computeHLLCStarVariable(
        normal_vector, quadrature_node_rotation_velocity, left_quadrature_node_computational_variable,
        right_quadrature_node_computational_variable, left_wave_speed, right_wave_speed, contact_wave_speed,
        contact_pressure, contact_conserved_variable);
    Real rotation_normal_velocity = 0.0_r;
    for (Isize m = 0; m < SimulationControl::kDimension; m++) {
      rotation_normal_velocity += quadrature_node_rotation_velocity(m) * normal_vector(m);
    }
    for (Isize m = 0; m < SimulationControl::kConservedVariableNumber; m++) {
      convective_normal_flux(m) = contact_wave_speed * contact_conserved_variable(m);
    }
    const Device::DenseVectorView<Real, SimulationControl::kDimension> convective_normal_velocity_flux =
        NormalFluxDevice<SimulationControl>::template getVector<ConservedVariableEnum::Momentum>(
            convective_normal_flux);
    for (Isize m = 0; m < SimulationControl::kDimension; m++) {
      convective_normal_velocity_flux(m) += contact_pressure * normal_vector(m);
    }
    NormalFluxDevice<SimulationControl>::template getScalar<ConservedVariableEnum::DensityTotalEnergy>(
        convective_normal_flux) += contact_pressure * (contact_wave_speed + rotation_normal_velocity);
  }

  static void computeRoeFlux(
      const Device::VectorView<const Real, SimulationControl::kDimension> normal_vector,
      const Device::StaticVector<Real, SimulationControl::kDimension>& quadrature_node_rotation_velocity,
      const Device::StaticVector<Real, SimulationControl::kConservedVariableNumber>&
          left_quadrature_node_conserved_variable,
      const Device::StaticVector<Real, SimulationControl::kComputationalVariableNumber>&
          left_quadrature_node_computational_variable,
      const Device::StaticVector<Real, SimulationControl::kConservedVariableNumber>&
          right_quadrature_node_conserved_variable,
      const Device::StaticVector<Real, SimulationControl::kComputationalVariableNumber>&
          right_quadrature_node_computational_variable,
      Device::StaticVector<Real, SimulationControl::kConservedVariableNumber>& convective_normal_flux)
    requires(SimulationControl::kEquationOfState == EquationOfStateEnum::IdealGas &&
             IsCompressible<SimulationControl::kEquationModel>)
  {
    convective_normal_flux.setZero();
    ConvectiveFluxDevice<SimulationControl>::addNormalFlux(normal_vector, left_quadrature_node_computational_variable,
                                                           convective_normal_flux);
    ConvectiveFluxDevice<SimulationControl>::minusNormalALEFlux(normal_vector, quadrature_node_rotation_velocity,
                                                                left_quadrature_node_conserved_variable,
                                                                convective_normal_flux);
    ConvectiveFluxDevice<SimulationControl>::addNormalFlux(normal_vector, right_quadrature_node_computational_variable,
                                                           convective_normal_flux);
    ConvectiveFluxDevice<SimulationControl>::minusNormalALEFlux(normal_vector, quadrature_node_rotation_velocity,
                                                                right_quadrature_node_conserved_variable,
                                                                convective_normal_flux);
    Device::StaticVector<Real, SimulationControl::kConservedVariableNumber> roe_dissipation;
    RiemannSolverDevice<SimulationControl>::computeRoeDissipation(
        normal_vector, quadrature_node_rotation_velocity, left_quadrature_node_computational_variable,
        right_quadrature_node_computational_variable, roe_dissipation);
    for (Isize m = 0; m < SimulationControl::kConservedVariableNumber; m++) {
      convective_normal_flux(m) -= roe_dissipation(m);
      convective_normal_flux(m) /= 2.0_r;
    }
  }

  static void computeTRRSFlux(
      const Device::VectorView<const Real, SimulationControl::kDimension> normal_vector,
      const Device::StaticVector<Real, SimulationControl::kDimension>& quadrature_node_rotation_velocity,
      [[maybe_unused]] const Device::StaticVector<Real, SimulationControl::kConservedVariableNumber>&
          left_quadrature_node_conserved_variable,
      const Device::StaticVector<Real, SimulationControl::kComputationalVariableNumber>&
          left_quadrature_node_computational_variable,
      [[maybe_unused]] const Device::StaticVector<Real, SimulationControl::kConservedVariableNumber>&
          right_quadrature_node_conserved_variable,
      const Device::StaticVector<Real, SimulationControl::kComputationalVariableNumber>&
          right_quadrature_node_computational_variable,
      Device::StaticVector<Real, SimulationControl::kConservedVariableNumber>& convective_normal_flux) {
    convective_normal_flux.setZero();
    Device::StaticVector<Real, SimulationControl::kComputationalVariableNumber> star_computational_variable;
    RiemannSolverDevice<SimulationControl>::computeTRRSVariable(
        normal_vector, quadrature_node_rotation_velocity, left_quadrature_node_computational_variable,
        right_quadrature_node_computational_variable, star_computational_variable);
    Device::StaticVector<Real, SimulationControl::kConservedVariableNumber> star_conserved_variable;
    VariableDevice<SimulationControl>::convertConservedFromComputational(star_computational_variable,
                                                                         star_conserved_variable);
    ConvectiveFluxDevice<SimulationControl>::addNormalFlux(normal_vector, star_computational_variable,
                                                           convective_normal_flux);
    ConvectiveFluxDevice<SimulationControl>::minusNormalALEFlux(normal_vector, quadrature_node_rotation_velocity,
                                                                star_conserved_variable, convective_normal_flux);
  }

  static void addVariableQuadratureRawFlux(
      const Device::StaticVector<Real, SimulationControl::kDimension>& quadrature_node_rotation_velocity,
      const Device::StaticVector<Real, SimulationControl::kConservedVariableNumber>& quadrature_node_conserved_variable,
      const Device::StaticVector<Real, SimulationControl::kComputationalVariableNumber>&
          quadrature_node_computational_variable,
      const Device::MatrixView<const Real, SimulationControl::kDimension, SimulationControl::kDimension>
          jacobian_transpose_inverse_multiply_determinant_and_weight,
      const Device::DenseMatrixView<Real, SimulationControl::kConservedVariableNumber, SimulationControl::kDimension>
          quadrature_node_variable_quadrature) {
    Device::StaticMatrix<Real, SimulationControl::kDimension, SimulationControl::kConservedVariableNumber>
        convective_raw_flux;
    ConvectiveFluxDevice<SimulationControl>::computeRawFlux(quadrature_node_computational_variable,
                                                            convective_raw_flux);
    ConvectiveFluxDevice<SimulationControl>::minusRawALEFlux(quadrature_node_rotation_velocity,
                                                             quadrature_node_conserved_variable, convective_raw_flux);
    for (Isize m = 0; m < SimulationControl::kConservedVariableNumber; m++) {
      for (Isize n = 0; n < SimulationControl::kDimension; n++) {
        Real sum = 0.0_r;
        for (Isize k = 0; k < SimulationControl::kDimension; k++) {
          sum += convective_raw_flux(k, m) * jacobian_transpose_inverse_multiply_determinant_and_weight(k, n);
        }
        quadrature_node_variable_quadrature(m, n) += sum;
      }
    }
  }

  static void addVariableInteriorAdjacencyQuadratureNormalFlux(
      const Device::VectorView<const Real, SimulationControl::kDimension> normal_vector,
      const Device::StaticVector<Real, SimulationControl::kDimension>& quadrature_node_rotation_velocity,
      const Device::StaticVector<Real, SimulationControl::kConservedVariableNumber>&
          left_quadrature_node_conserved_variable,
      const Device::StaticVector<Real, SimulationControl::kComputationalVariableNumber>&
          left_quadrature_node_computational_variable,
      const Device::StaticVector<Real, SimulationControl::kConservedVariableNumber>&
          right_quadrature_node_conserved_variable,
      const Device::StaticVector<Real, SimulationControl::kComputationalVariableNumber>&
          right_quadrature_node_computational_variable,
      Device::StaticVector<Real, SimulationControl::kConservedVariableNumber>&
          quadrature_node_variable_adjacency_quadrature,
      const Real jacobian_determinant_multiply_weight) {
    Device::StaticVector<Real, SimulationControl::kConservedVariableNumber> convective_normal_flux;
    if constexpr (SimulationControl::kConvectiveFlux == ConvectiveFluxEnum::LaxFriedrichs) {
      ConvectiveFluxDevice<SimulationControl>::computeLaxFriedrichsFlux(
          normal_vector, quadrature_node_rotation_velocity, left_quadrature_node_conserved_variable,
          left_quadrature_node_computational_variable, right_quadrature_node_conserved_variable,
          right_quadrature_node_computational_variable, convective_normal_flux);
    } else if constexpr (SimulationControl::kConvectiveFlux == ConvectiveFluxEnum::HLLC) {
      ConvectiveFluxDevice<SimulationControl>::computeHLLCFlux(
          normal_vector, quadrature_node_rotation_velocity, left_quadrature_node_conserved_variable,
          left_quadrature_node_computational_variable, right_quadrature_node_conserved_variable,
          right_quadrature_node_computational_variable, convective_normal_flux);
    } else if constexpr (SimulationControl::kConvectiveFlux == ConvectiveFluxEnum::Roe) {
      ConvectiveFluxDevice<SimulationControl>::computeRoeFlux(
          normal_vector, quadrature_node_rotation_velocity, left_quadrature_node_conserved_variable,
          left_quadrature_node_computational_variable, right_quadrature_node_conserved_variable,
          right_quadrature_node_computational_variable, convective_normal_flux);
    } else if constexpr (SimulationControl::kConvectiveFlux == ConvectiveFluxEnum::TRRS) {
      ConvectiveFluxDevice<SimulationControl>::computeTRRSFlux(
          normal_vector, quadrature_node_rotation_velocity, left_quadrature_node_conserved_variable,
          left_quadrature_node_computational_variable, right_quadrature_node_conserved_variable,
          right_quadrature_node_computational_variable, convective_normal_flux);
    } else {
      static_assert(false, "Unsupported ConvectiveFluxEnum.");
    }
    for (Isize m = 0; m < SimulationControl::kConservedVariableNumber; m++) {
      quadrature_node_variable_adjacency_quadrature(m) +=
          convective_normal_flux(m) * jacobian_determinant_multiply_weight;
    }
  }

  static void addVariableBoundaryAdjacencyQuadratureNormalFlux(
      const Device::VectorView<const Real, SimulationControl::kDimension> normal_vector,
      const Device::StaticVector<Real, SimulationControl::kDimension>& quadrature_node_rotation_velocity,
      const Device::StaticVector<Real, SimulationControl::kComputationalVariableNumber>&
          left_quadrature_node_computational_variable,
      const Device::StaticVector<Real, SimulationControl::kComputationalVariableNumber>&
          right_quadrature_node_computational_variable,
      Device::StaticVector<Real, SimulationControl::kComputationalVariableNumber>&
          boundary_quadrature_node_computational_variable,
      Device::StaticVector<Real, SimulationControl::kConservedVariableNumber>&
          quadrature_node_variable_adjacency_quadrature,
      const BoundaryConditionEnum boundary_condition_type, const Real jacobian_determinant_multiply_weight) {
    Device::StaticVector<Real, SimulationControl::kConservedVariableNumber> boundary_quadrature_node_conserved_variable;
    BoundaryConditionDevice<SimulationControl>::computeBoundaryVariable(
        normal_vector, quadrature_node_rotation_velocity, left_quadrature_node_computational_variable,
        right_quadrature_node_computational_variable, boundary_quadrature_node_computational_variable,
        boundary_condition_type);
    VariableDevice<SimulationControl>::convertConservedFromComputational(
        boundary_quadrature_node_computational_variable, boundary_quadrature_node_conserved_variable);
    Device::StaticVector<Real, SimulationControl::kConservedVariableNumber> convective_normal_flux;
    convective_normal_flux.setZero();
    ConvectiveFluxDevice<SimulationControl>::addNormalFlux(
        normal_vector, boundary_quadrature_node_computational_variable, convective_normal_flux);
    ConvectiveFluxDevice<SimulationControl>::minusNormalALEFlux(normal_vector, quadrature_node_rotation_velocity,
                                                                boundary_quadrature_node_conserved_variable,
                                                                convective_normal_flux);
    for (Isize m = 0; m < SimulationControl::kConservedVariableNumber; m++) {
      quadrature_node_variable_adjacency_quadrature(m) +=
          convective_normal_flux(m) * jacobian_determinant_multiply_weight;
    }
  }
};
#endif  // SUBROSA_DG_GPU

}  // namespace SubrosaDG

#endif  // SUBROSA_DG_CONVECTIVE_FLUX_CPP_

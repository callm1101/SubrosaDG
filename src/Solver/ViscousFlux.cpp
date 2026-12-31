/**
 * @file ViscousFlux.cpp
 * @brief The header file of SubrosaDG viscous flux.
 *
 * @author Yufei.Liu, Calm.Liu@outlook.com
 * @date 2023-12-02
 *
 * @version 0.1.0
 * @copyright Copyright (c) 2022 - 2027 by SubrosaDG developers. All rights reserved.
 * SubrosaDG is free software and is distributed under the MIT license.
 */

#ifndef SUBROSA_DG_VISCOUS_FLUX_CPP_
#define SUBROSA_DG_VISCOUS_FLUX_CPP_

#include <Eigen/Core>

#include "Solver/BoundaryCondition.cpp"
#include "Solver/PhysicalModel.cpp"
#include "Solver/VariableConvertor.cpp"
#include "Utils/BasicDataType.cpp"
#include "Utils/Constant.cpp"
#include "Utils/Enum.cpp"

namespace SubrosaDG {

template <typename SimulationControl>
struct ViscousFlux {
  static void computeRawFlux(
      const Eigen::Vector<Real, SimulationControl::kComputationalVariableNumber>&
          quadrature_node_computational_variable,
      const Eigen::Vector<Real, SimulationControl::kPrimitiveVariableNumber * SimulationControl::kDimension>&
          quadrature_node_primitive_variable_gradient,
      Eigen::Matrix<Real, SimulationControl::kDimension, SimulationControl::kConservedVariableNumber>&
          viscous_raw_flux) {
    RawFlux<SimulationControl>::template getScalarDimension<ConservedVariableEnum::Density>(viscous_raw_flux) =
        Eigen::Vector<Real, SimulationControl::kDimension>::Zero();
    const Eigen::Ref<const Eigen::Matrix<Real, SimulationControl::kDimension, SimulationControl::kDimension>>
        velocity_gradient =
            VariableGradient<SimulationControl>::template getVectorGradient<PrimitiveVariableEnum::Velocity>(
                quadrature_node_primitive_variable_gradient);
    const Real temperature = PhysicalModel<SimulationControl, PhysicalModelData>::computeTemperatureFromInternalEnergy(
        Variable<SimulationControl>::template getScalar<ComputationalVariableEnum::InternalEnergy>(
            quadrature_node_computational_variable));
    const Real dynamic_viscosity =
        PhysicalModel<SimulationControl, PhysicalModelData>::computeDynamicViscosity(temperature);
    Eigen::Ref<Eigen::Matrix<Real, SimulationControl::kDimension, SimulationControl::kDimension>> viscous_stress =
        RawFlux<SimulationControl>::template getVectorDimension<ConservedVariableEnum::Momentum>(viscous_raw_flux);
    viscous_stress = dynamic_viscosity * (velocity_gradient + velocity_gradient.transpose()) -
                     2.0_r / 3.0_r * dynamic_viscosity * velocity_gradient.trace() *
                         Eigen::Matrix<Real, SimulationControl::kDimension, SimulationControl::kDimension>::Identity();
    const Eigen::Vector<Real, SimulationControl::kDimension> heat_conduction =
        PhysicalModel<SimulationControl, PhysicalModelData>::computeThermalConductivity(temperature) *
        VariableGradient<SimulationControl>::template getScalarGradient<PrimitiveVariableEnum::Temperature>(
            quadrature_node_primitive_variable_gradient);
    if constexpr (IsCompressible<SimulationControl::kEquationModel>) {
      RawFlux<SimulationControl>::template getScalarDimension<ConservedVariableEnum::DensityTotalEnergy>(
          viscous_raw_flux) =
          viscous_stress * Variable<SimulationControl>::template getVector<ComputationalVariableEnum::Velocity>(
                               quadrature_node_computational_variable) +
          heat_conduction;
    } else if constexpr (IsIncompressible<SimulationControl::kEquationModel>) {
      RawFlux<SimulationControl>::template getScalarDimension<ConservedVariableEnum::DensityInternalEnergy>(
          viscous_raw_flux) = heat_conduction;
    }
  }

  static void addNormalFlux(
      const Eigen::Vector<Real, SimulationControl::kDimension>& normal_vector,
      const Eigen::Vector<Real, SimulationControl::kComputationalVariableNumber>&
          quadrature_node_computational_variable,
      const Eigen::Vector<Real, SimulationControl::kPrimitiveVariableNumber * SimulationControl::kDimension>&
          quadrature_node_primitive_variable_gradient,
      Eigen::Vector<Real, SimulationControl::kConservedVariableNumber>& viscous_normal_flux) {
    const Eigen::Ref<const Eigen::Matrix<Real, SimulationControl::kDimension, SimulationControl::kDimension>>
        velocity_gradient =
            VariableGradient<SimulationControl>::template getVectorGradient<PrimitiveVariableEnum::Velocity>(
                quadrature_node_primitive_variable_gradient);
    const Real temperature = PhysicalModel<SimulationControl, PhysicalModelData>::computeTemperatureFromInternalEnergy(
        Variable<SimulationControl>::template getScalar<ComputationalVariableEnum::InternalEnergy>(
            quadrature_node_computational_variable));
    const Real dynamic_viscosity =
        PhysicalModel<SimulationControl, PhysicalModelData>::computeDynamicViscosity(temperature);
    const Eigen::Matrix<Real, SimulationControl::kDimension, SimulationControl::kDimension> viscous_stress =
        dynamic_viscosity * (velocity_gradient + velocity_gradient.transpose()) -
        (2.0_r / 3.0_r) * dynamic_viscosity * velocity_gradient.trace() *
            Eigen::Matrix<Real, SimulationControl::kDimension, SimulationControl::kDimension>::Identity();
    const Eigen::Vector<Real, SimulationControl::kDimension> stress_normal = viscous_stress * normal_vector;
    NormalFlux<SimulationControl>::template getVector<ConservedVariableEnum::Momentum>(viscous_normal_flux) +=
        stress_normal;
    const Real heat_normal_flux =
        PhysicalModel<SimulationControl, PhysicalModelData>::computeThermalConductivity(temperature) *
        VariableGradient<SimulationControl>::template getScalarGradient<PrimitiveVariableEnum::Temperature>(
            quadrature_node_primitive_variable_gradient)
            .dot(normal_vector);
    if constexpr (IsCompressible<SimulationControl::kEquationModel>) {
      NormalFlux<SimulationControl>::template getScalar<ConservedVariableEnum::DensityTotalEnergy>(
          viscous_normal_flux) +=
          stress_normal.dot(Variable<SimulationControl>::template getVector<ComputationalVariableEnum::Velocity>(
              quadrature_node_computational_variable)) +
          heat_normal_flux;
    } else if constexpr (IsIncompressible<SimulationControl::kEquationModel>) {
      NormalFlux<SimulationControl>::template getScalar<ConservedVariableEnum::DensityInternalEnergy>(
          viscous_normal_flux) += heat_normal_flux;
    }
  }

  static void minusVariableQuadratureRawFlux(
      const Eigen::Vector<Real, SimulationControl::kComputationalVariableNumber>&
          quadrature_node_computational_variable,
      const Eigen::Vector<Real, SimulationControl::kPrimitiveVariableNumber * SimulationControl::kDimension>&
          quadrature_node_primitive_variable_gradient,
      const Eigen::Matrix<Real, SimulationControl::kDimension, SimulationControl::kDimension>&
          jacobian_transpose_inverse_multiply_determinant_and_weight,
      Eigen::Ref<Eigen::Matrix<Real, SimulationControl::kConservedVariableNumber, SimulationControl::kDimension>>
          quadrature_node_variable_quadrature) {
    Eigen::Matrix<Real, SimulationControl::kDimension, SimulationControl::kConservedVariableNumber> viscous_raw_flux;
    ViscousFlux<SimulationControl>::computeRawFlux(quadrature_node_computational_variable,
                                                   quadrature_node_primitive_variable_gradient, viscous_raw_flux);
    quadrature_node_variable_quadrature.noalias() -=
        viscous_raw_flux.transpose() * jacobian_transpose_inverse_multiply_determinant_and_weight;
  }

  static void minusVariableInteriorAdjacencyQuadratureNormalFlux(
      const Eigen::Vector<Real, SimulationControl::kDimension>& normal_vector,
      const Eigen::Vector<Real, SimulationControl::kComputationalVariableNumber>&
          left_quadrature_node_computational_variable,
      const Eigen::Vector<Real, SimulationControl::kPrimitiveVariableNumber * SimulationControl::kDimension>&
          left_quadrature_node_primitive_variable_gradient,
      const Eigen::Vector<Real, SimulationControl::kComputationalVariableNumber>&
          right_quadrature_node_computational_variable,
      const Eigen::Vector<Real, SimulationControl::kPrimitiveVariableNumber * SimulationControl::kDimension>&
          right_quadrature_node_primitive_variable_gradient,
      Eigen::Vector<Real, SimulationControl::kConservedVariableNumber>& quadrature_node_variable_adjacency_quadrature,
      const Real jacobian_determinant_multiply_weight) {
    Eigen::Vector<Real, SimulationControl::kConservedVariableNumber> viscous_normal_flux;
    viscous_normal_flux.setZero();
    ViscousFlux<SimulationControl>::addNormalFlux(normal_vector, left_quadrature_node_computational_variable,
                                                  left_quadrature_node_primitive_variable_gradient,
                                                  viscous_normal_flux);
    ViscousFlux<SimulationControl>::addNormalFlux(normal_vector, right_quadrature_node_computational_variable,
                                                  right_quadrature_node_primitive_variable_gradient,
                                                  viscous_normal_flux);
    viscous_normal_flux /= 2.0_r;
    quadrature_node_variable_adjacency_quadrature.noalias() -=
        viscous_normal_flux * jacobian_determinant_multiply_weight;
  }

  static void minusVariableBoundaryAdjacencyQuadratureNormalFlux(
      const Eigen::Vector<Real, SimulationControl::kDimension>& normal_vector,
      Eigen::Vector<Real, SimulationControl::kComputationalVariableNumber>& left_quadrature_node_computational_variable,
      Eigen::Vector<Real, SimulationControl::kPrimitiveVariableNumber * SimulationControl::kDimension>&
          left_quadrature_node_primitive_variable_gradient,
      const Eigen::Vector<Real, SimulationControl::kComputationalVariableNumber>&
          boundary_quadrature_node_computational_variable,
      Eigen::Vector<Real, SimulationControl::kConservedVariableNumber>& quadrature_node_variable_adjacency_quadrature,
      const BoundaryConditionEnum boundary_condition_type, const Real jacobian_determinant_multiply_weight) {
    Eigen::Vector<Real, SimulationControl::kPrimitiveVariableNumber * SimulationControl::kDimension>
        boundary_quadrature_node_primitive_variable_gradient;
    BoundaryCondition<SimulationControl>::modifyBoundaryVariableForViscousFlux(
        left_quadrature_node_computational_variable, left_quadrature_node_primitive_variable_gradient,
        boundary_quadrature_node_computational_variable, boundary_quadrature_node_primitive_variable_gradient,
        boundary_condition_type);
    Eigen::Vector<Real, SimulationControl::kConservedVariableNumber> viscous_normal_flux;
    viscous_normal_flux.setZero();
    ViscousFlux<SimulationControl>::addNormalFlux(normal_vector, left_quadrature_node_computational_variable,
                                                  left_quadrature_node_primitive_variable_gradient,
                                                  viscous_normal_flux);
    ViscousFlux<SimulationControl>::addNormalFlux(normal_vector, boundary_quadrature_node_computational_variable,
                                                  boundary_quadrature_node_primitive_variable_gradient,
                                                  viscous_normal_flux);
    viscous_normal_flux /= 2.0_r;
    quadrature_node_variable_adjacency_quadrature.noalias() -=
        viscous_normal_flux * jacobian_determinant_multiply_weight;
  }
};

#ifdef SUBROSA_DG_GPU
template <typename SimulationControl>
struct ViscousFluxDevice {
  static void computeRawFlux(
      const Device::StaticVector<Real, SimulationControl::kComputationalVariableNumber>&
          quadrature_node_computational_variable,
      const Device::StaticVector<Real, SimulationControl::kPrimitiveVariableNumber * SimulationControl::kDimension>&
          quadrature_node_primitive_variable_gradient,
      Device::StaticMatrix<Real, SimulationControl::kDimension, SimulationControl::kConservedVariableNumber>&
          viscous_raw_flux) {
    const Device::DenseVectorView<Real, SimulationControl::kDimension> density_flux =
        RawFluxDevice<SimulationControl>::template getScalarDimension<ConservedVariableEnum::Density>(viscous_raw_flux);
    density_flux.setZero();
    const Device::DenseMatrixView<const Real, SimulationControl::kDimension, SimulationControl::kDimension>
        velocity_gradient =
            VariableGradientDevice<SimulationControl>::template getVectorGradient<PrimitiveVariableEnum::Velocity>(
                quadrature_node_primitive_variable_gradient);
    const Real temperature = PhysicalModel<SimulationControl, PhysicalModelData>::computeTemperatureFromInternalEnergy(
        VariableDevice<SimulationControl>::template getScalar<ComputationalVariableEnum::InternalEnergy>(
            quadrature_node_computational_variable));
    const Real dynamic_viscosity =
        PhysicalModel<SimulationControl, PhysicalModelData>::computeDynamicViscosity(temperature);
    const Device::DenseMatrixView<Real, SimulationControl::kDimension, SimulationControl::kDimension> viscous_stress =
        RawFluxDevice<SimulationControl>::template getVectorDimension<ConservedVariableEnum::Momentum>(
            viscous_raw_flux);
    Real velocity_gradient_trace = 0.0_r;
    for (Isize m = 0; m < SimulationControl::kDimension; m++) {
      velocity_gradient_trace += velocity_gradient(m, m);
    }
    const Real bulk_stress = (2.0_r / 3.0_r) * dynamic_viscosity * velocity_gradient_trace;
    for (Isize m = 0; m < SimulationControl::kDimension; m++) {
      for (Isize n = 0; n < SimulationControl::kDimension; n++) {
        viscous_stress(m, n) =
            dynamic_viscosity * (velocity_gradient(m, n) + velocity_gradient(n, m)) - (m == n ? bulk_stress : 0.0_r);
      }
    }
    const Device::DenseVectorView<const Real, SimulationControl::kDimension> temperature_gradient =
        VariableGradientDevice<SimulationControl>::template getScalarGradient<PrimitiveVariableEnum::Temperature>(
            quadrature_node_primitive_variable_gradient);
    const Real thermal_conductivity =
        PhysicalModel<SimulationControl, PhysicalModelData>::computeThermalConductivity(temperature);
    if constexpr (IsCompressible<SimulationControl::kEquationModel>) {
      const Device::DenseVectorView<const Real, SimulationControl::kDimension> velocity =
          VariableDevice<SimulationControl>::template getVector<ComputationalVariableEnum::Velocity>(
              quadrature_node_computational_variable);
      const Device::DenseVectorView<Real, SimulationControl::kDimension> energy_flux =
          RawFluxDevice<SimulationControl>::template getScalarDimension<ConservedVariableEnum::DensityTotalEnergy>(
              viscous_raw_flux);
      for (Isize m = 0; m < SimulationControl::kDimension; m++) {
        energy_flux(m) = 0.0_r;
        for (Isize n = 0; n < SimulationControl::kDimension; n++) {
          energy_flux(m) += viscous_stress(m, n) * velocity(n);
        }
        energy_flux(m) += thermal_conductivity * temperature_gradient(m);
      }
    } else if constexpr (IsIncompressible<SimulationControl::kEquationModel>) {
      const Device::DenseVectorView<Real, SimulationControl::kDimension> energy_flux =
          RawFluxDevice<SimulationControl>::template getScalarDimension<ConservedVariableEnum::DensityInternalEnergy>(
              viscous_raw_flux);
      for (Isize m = 0; m < SimulationControl::kDimension; m++) {
        energy_flux(m) = thermal_conductivity * temperature_gradient(m);
      }
    }
  }

  static void addNormalFlux(
      const Device::VectorView<const Real, SimulationControl::kDimension> normal_vector,
      const Device::StaticVector<Real, SimulationControl::kComputationalVariableNumber>&
          quadrature_node_computational_variable,
      const Device::StaticVector<Real, SimulationControl::kPrimitiveVariableNumber * SimulationControl::kDimension>&
          quadrature_node_primitive_variable_gradient,
      Device::StaticVector<Real, SimulationControl::kConservedVariableNumber>& viscous_normal_flux) {
    const Device::DenseMatrixView<const Real, SimulationControl::kDimension, SimulationControl::kDimension>
        velocity_gradient =
            VariableGradientDevice<SimulationControl>::template getVectorGradient<PrimitiveVariableEnum::Velocity>(
                quadrature_node_primitive_variable_gradient);
    const Real temperature = PhysicalModel<SimulationControl, PhysicalModelData>::computeTemperatureFromInternalEnergy(
        VariableDevice<SimulationControl>::template getScalar<ComputationalVariableEnum::InternalEnergy>(
            quadrature_node_computational_variable));
    const Real dynamic_viscosity =
        PhysicalModel<SimulationControl, PhysicalModelData>::computeDynamicViscosity(temperature);
    const Real thermal_conductivity =
        PhysicalModel<SimulationControl, PhysicalModelData>::computeThermalConductivity(temperature);
    Real velocity_gradient_trace = 0.0_r;
    for (Isize m = 0; m < SimulationControl::kDimension; m++) {
      velocity_gradient_trace += velocity_gradient(m, m);
    }
    const Real bulk_stress = (2.0_r / 3.0_r) * dynamic_viscosity * velocity_gradient_trace;
    const Device::DenseVectorView<Real, SimulationControl::kDimension> momentum_normal_flux =
        NormalFluxDevice<SimulationControl>::template getVector<ConservedVariableEnum::Momentum>(viscous_normal_flux);
    [[maybe_unused]] Real viscous_work_normal_flux = 0.0_r;
    for (Isize n = 0; n < SimulationControl::kDimension; n++) {
      Real stress_normal = 0.0_r;
      for (Isize m = 0; m < SimulationControl::kDimension; m++) {
        const Real stress_mn =
            dynamic_viscosity * (velocity_gradient(m, n) + velocity_gradient(n, m)) - (m == n ? bulk_stress : 0.0_r);
        stress_normal += stress_mn * normal_vector(m);
      }
      momentum_normal_flux(n) += stress_normal;
      if constexpr (IsCompressible<SimulationControl::kEquationModel>) {
        viscous_work_normal_flux +=
            stress_normal * VariableDevice<SimulationControl>::template getVector<ComputationalVariableEnum::Velocity>(
                                quadrature_node_computational_variable)(n);
      }
    }
    const Device::DenseVectorView<const Real, SimulationControl::kDimension> temperature_gradient =
        VariableGradientDevice<SimulationControl>::template getScalarGradient<PrimitiveVariableEnum::Temperature>(
            quadrature_node_primitive_variable_gradient);
    Real temperature_normal_gradient = 0.0_r;
    for (Isize m = 0; m < SimulationControl::kDimension; m++) {
      temperature_normal_gradient += temperature_gradient(m) * normal_vector(m);
    }
    const Real heat_normal_flux = thermal_conductivity * temperature_normal_gradient;
    if constexpr (IsCompressible<SimulationControl::kEquationModel>) {
      NormalFluxDevice<SimulationControl>::template getScalar<ConservedVariableEnum::DensityTotalEnergy>(
          viscous_normal_flux) += viscous_work_normal_flux + heat_normal_flux;
    } else if constexpr (IsIncompressible<SimulationControl::kEquationModel>) {
      NormalFluxDevice<SimulationControl>::template getScalar<ConservedVariableEnum::DensityInternalEnergy>(
          viscous_normal_flux) += heat_normal_flux;
    }
  }

  static void minusVariableQuadratureRawFlux(
      const Device::StaticVector<Real, SimulationControl::kComputationalVariableNumber>&
          quadrature_node_computational_variable,
      const Device::StaticVector<Real, SimulationControl::kPrimitiveVariableNumber * SimulationControl::kDimension>&
          quadrature_node_primitive_variable_gradient,
      const Device::MatrixView<const Real, SimulationControl::kDimension, SimulationControl::kDimension>
          jacobian_transpose_inverse_multiply_determinant_and_weight,
      const Device::DenseMatrixView<Real, SimulationControl::kConservedVariableNumber, SimulationControl::kDimension>
          quadrature_node_variable_quadrature) {
    Device::StaticMatrix<Real, SimulationControl::kDimension, SimulationControl::kConservedVariableNumber>
        viscous_raw_flux;
    ViscousFluxDevice<SimulationControl>::computeRawFlux(quadrature_node_computational_variable,
                                                         quadrature_node_primitive_variable_gradient, viscous_raw_flux);
    for (Isize m = 0; m < SimulationControl::kConservedVariableNumber; m++) {
      for (Isize n = 0; n < SimulationControl::kDimension; n++) {
        Real sum = 0.0_r;
        for (Isize k = 0; k < SimulationControl::kDimension; k++) {
          sum += viscous_raw_flux(k, m) * jacobian_transpose_inverse_multiply_determinant_and_weight(k, n);
        }
        quadrature_node_variable_quadrature(m, n) -= sum;
      }
    }
  }

  static void addNormalFluxFromConservedGradient(
      const Device::VectorView<const Real, SimulationControl::kDimension> normal_vector,
      const Device::StaticVector<Real, SimulationControl::kComputationalVariableNumber>&
          quadrature_node_computational_variable,
      const Device::StaticVector<Real, SimulationControl::kConservedVariableNumber * SimulationControl::kDimension>&
          quadrature_node_conserved_variable_gradient,
      Device::StaticVector<Real, SimulationControl::kConservedVariableNumber>& viscous_normal_flux) {
    Device::StaticVector<Real, SimulationControl::kPrimitiveVariableNumber * SimulationControl::kDimension>
        quadrature_node_primitive_variable_gradient;
    VariableGradientDevice<SimulationControl>::convertPrimitiveFromConserved(
        quadrature_node_computational_variable, quadrature_node_conserved_variable_gradient,
        quadrature_node_primitive_variable_gradient);
    ViscousFluxDevice<SimulationControl>::addNormalFlux(normal_vector, quadrature_node_computational_variable,
                                                        quadrature_node_primitive_variable_gradient,
                                                        viscous_normal_flux);
  }

  static void minusVariableBoundaryAdjacencyQuadratureNormalFlux(
      const Device::VectorView<const Real, SimulationControl::kDimension> normal_vector,
      Device::StaticVector<Real, SimulationControl::kComputationalVariableNumber>&
          left_quadrature_node_computational_variable,
      Device::StaticVector<Real, SimulationControl::kPrimitiveVariableNumber * SimulationControl::kDimension>&
          left_quadrature_node_primitive_variable_gradient,
      const Device::StaticVector<Real, SimulationControl::kComputationalVariableNumber>&
          boundary_quadrature_node_computational_variable,
      Device::StaticVector<Real, SimulationControl::kConservedVariableNumber>&
          quadrature_node_variable_adjacency_quadrature,
      const BoundaryConditionEnum boundary_condition_type, const Real jacobian_determinant_multiply_weight) {
    Device::StaticVector<Real, SimulationControl::kPrimitiveVariableNumber * SimulationControl::kDimension>
        boundary_quadrature_node_primitive_variable_gradient;
    BoundaryConditionDevice<SimulationControl>::modifyBoundaryVariableForViscousFlux(
        left_quadrature_node_computational_variable, left_quadrature_node_primitive_variable_gradient,
        boundary_quadrature_node_computational_variable, boundary_quadrature_node_primitive_variable_gradient,
        boundary_condition_type);
    Device::StaticVector<Real, SimulationControl::kConservedVariableNumber> viscous_normal_flux;
    viscous_normal_flux.setZero();
    ViscousFluxDevice<SimulationControl>::addNormalFlux(normal_vector, left_quadrature_node_computational_variable,
                                                        left_quadrature_node_primitive_variable_gradient,
                                                        viscous_normal_flux);
    ViscousFluxDevice<SimulationControl>::addNormalFlux(normal_vector, boundary_quadrature_node_computational_variable,
                                                        boundary_quadrature_node_primitive_variable_gradient,
                                                        viscous_normal_flux);
    for (Isize m = 0; m < SimulationControl::kConservedVariableNumber; m++) {
      viscous_normal_flux(m) /= 2.0_r;
      quadrature_node_variable_adjacency_quadrature(m) -= viscous_normal_flux(m) * jacobian_determinant_multiply_weight;
    }
  }
};
#endif  // SUBROSA_DG_GPU

template <typename SimulationControl>
struct GradientFlux {
  static void computeInteriorAdjacencyQuadratureJump(
      const Eigen::Vector<Real, SimulationControl::kConservedVariableNumber>& left_quadrature_node_conserved_variable,
      const Eigen::Vector<Real, SimulationControl::kConservedVariableNumber>& right_quadrature_node_conserved_variable,
      Eigen::Ref<Eigen::Vector<Real, SimulationControl::kConservedVariableNumber>> quadrature_node_gradient_jump,
      const Real jacobian_determinant_multiply_weight) {
    // Store rank-1 scalar factor s_L = (u^+ - u^-) / 2 * Jw (and s_R = -s_L at caller); paired with outward normals
    // n_R = -n_L, reconstructing n_E * s_E^T reproduces identical h_int = n_L * (u^+ - u^-)^T / 2 * Jw on both sides.
    quadrature_node_gradient_jump.noalias() =
        (right_quadrature_node_conserved_variable - left_quadrature_node_conserved_variable) / 2.0_r *
        jacobian_determinant_multiply_weight;
  }

  static void computeBoundaryAdjacencyQuadratureJump(
      const Eigen::Vector<Real, SimulationControl::kDimension>& normal_vector,
      const Eigen::Vector<Real, SimulationControl::kDimension>& quadrature_node_rotation_velocity,
      const Eigen::Vector<Real, SimulationControl::kConservedVariableNumber>& left_quadrature_node_conserved_variable,
      const Eigen::Vector<Real, SimulationControl::kComputationalVariableNumber>&
          right_quadrature_node_computational_variable,
      Eigen::Ref<Eigen::Vector<Real, SimulationControl::kConservedVariableNumber>> quadrature_node_gradient_jump,
      const BoundaryConditionEnum boundary_condition_type, const Real jacobian_determinant_multiply_weight) {
    Eigen::Vector<Real, SimulationControl::kConservedVariableNumber>
        boundary_quadrature_node_interface_gradient_variable;
    BoundaryCondition<SimulationControl>::computeBoundaryGradientVariable(
        normal_vector, quadrature_node_rotation_velocity, left_quadrature_node_conserved_variable,
        right_quadrature_node_computational_variable, boundary_quadrature_node_interface_gradient_variable,
        boundary_condition_type);
    quadrature_node_gradient_jump.noalias() =
        boundary_quadrature_node_interface_gradient_variable * jacobian_determinant_multiply_weight;
  }
};

#ifdef SUBROSA_DG_GPU
template <typename SimulationControl>
struct GradientFluxDevice {
  static void computeInteriorAdjacencyQuadratureJump(
      const Device::StaticVector<Real, SimulationControl::kConservedVariableNumber>&
          left_quadrature_node_conserved_variable,
      const Device::StaticVector<Real, SimulationControl::kConservedVariableNumber>&
          right_quadrature_node_conserved_variable,
      Device::StaticVector<Real, SimulationControl::kConservedVariableNumber>& quadrature_node_gradient_jump,
      const Real jacobian_determinant_multiply_weight) {
    // Store rank-1 scalar factor s_L = (u^+ - u^-) / 2 * Jw (and s_R = -s_L at caller); paired with n_R = -n_L,
    // n_E * s_E^T reproduces identical interface gradient fluxes on both sides.
    for (Isize n = 0; n < SimulationControl::kConservedVariableNumber; n++) {
      quadrature_node_gradient_jump(n) =
          (right_quadrature_node_conserved_variable(n) - left_quadrature_node_conserved_variable(n)) / 2.0_r *
          jacobian_determinant_multiply_weight;
    }
  }

  static void computeBoundaryAdjacencyQuadratureJump(
      const Device::VectorView<const Real, SimulationControl::kDimension> normal_vector,
      const Device::StaticVector<Real, SimulationControl::kDimension>& quadrature_node_rotation_velocity,
      const Device::StaticVector<Real, SimulationControl::kConservedVariableNumber>&
          left_quadrature_node_conserved_variable,
      const Device::StaticVector<Real, SimulationControl::kComputationalVariableNumber>&
          right_quadrature_node_computational_variable,
      Device::StaticVector<Real, SimulationControl::kConservedVariableNumber>& quadrature_node_gradient_jump,
      const BoundaryConditionEnum boundary_condition_type, const Real jacobian_determinant_multiply_weight) {
    Device::StaticVector<Real, SimulationControl::kConservedVariableNumber>
        boundary_quadrature_node_interface_gradient_variable;
    BoundaryConditionDevice<SimulationControl>::computeBoundaryGradientVariable(
        normal_vector, quadrature_node_rotation_velocity, left_quadrature_node_conserved_variable,
        right_quadrature_node_computational_variable, boundary_quadrature_node_interface_gradient_variable,
        boundary_condition_type);
    for (Isize n = 0; n < SimulationControl::kConservedVariableNumber; n++) {
      quadrature_node_gradient_jump(n) =
          boundary_quadrature_node_interface_gradient_variable(n) * jacobian_determinant_multiply_weight;
    }
  }
};
#endif  // SUBROSA_DG_GPU

}  // namespace SubrosaDG

#endif  // SUBROSA_DG_VISCOUS_FLUX_CPP_

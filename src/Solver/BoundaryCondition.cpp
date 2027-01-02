/**
 * @file BoundaryCondition.cpp
 * @brief The header file of BoundaryCondition.
 *
 * @author Yufei.Liu, Calm.Liu@outlook.com
 * @date 2023-11-07
 *
 * @version 0.1.0
 * @copyright Copyright (c) 2022 - 2027 by SubrosaDG developers. All rights reserved.
 * SubrosaDG is free software and is distributed under the MIT license.
 */

#ifndef SUBROSA_DG_BOUNDARY_CONDITION_CPP_
#define SUBROSA_DG_BOUNDARY_CONDITION_CPP_

#include <oneapi/tbb.h>

#include <Eigen/Core>
#ifdef SUBROSA_DG_GPU
#include <sycl/sycl.hpp>
#endif  // SUBROSA_DG_GPU

#include "Mesh/ReadControl.cpp"
#include "Solver/PhysicalModel.cpp"
#include "Solver/RiemannSolver.cpp"
#include "Solver/SolveControl.cpp"
#include "Solver/VariableConvertor.cpp"
#include "Utils/BasicDataType.cpp"
#include "Utils/Concept.cpp"
#include "Utils/Enum.cpp"
#include "Utils/WorkGroup.cpp"

namespace SubrosaDG {

template <typename SimulationControl, BoundaryConditionEnum BoundaryConditionType>
struct BoundaryConditionImpl;
#ifdef SUBROSA_DG_GPU
template <typename SimulationControl, BoundaryConditionEnum BoundaryConditionType>
struct BoundaryConditionDeviceImpl;
#endif  // SUBROSA_DG_GPU

template <typename Functor>
inline void dispatchBoundaryCondition(const BoundaryConditionEnum boundary_condition_type, Functor&& functor) {
  using enum BoundaryConditionEnum;
  switch (boundary_condition_type) {
  case RiemannFarfield:
    functor.template operator()<RiemannFarfield>();
    break;
  case VelocityInflow:
    functor.template operator()<VelocityInflow>();
    break;
  case PressureOutflow:
    functor.template operator()<PressureOutflow>();
    break;
  case AdiabaticSlipWall:
    functor.template operator()<AdiabaticSlipWall>();
    break;
  case IsoThermalNonSlipWall:
    functor.template operator()<IsoThermalNonSlipWall>();
    break;
  case AdiabaticNonSlipWall:
    functor.template operator()<AdiabaticNonSlipWall>();
    break;
  default:
    break;
  }
}

template <typename SimulationControl>
struct FlowBoundaryConditionBase {
  static void modifyBoundaryVariableForViscousFlux(
      [[maybe_unused]] Eigen::Vector<Real, SimulationControl::kComputationalVariableNumber>&
          left_quadrature_node_computational_variable,
      const Eigen::Vector<Real, SimulationControl::kPrimitiveVariableNumber * SimulationControl::kDimension>&
          left_quadrature_node_primitive_variable_gradient,
      [[maybe_unused]] const Eigen::Vector<Real, SimulationControl::kComputationalVariableNumber>&
          boundary_quadrature_node_computational_variable,
      Eigen::Vector<Real, SimulationControl::kPrimitiveVariableNumber * SimulationControl::kDimension>&
          boundary_quadrature_node_primitive_variable_gradient) {
    boundary_quadrature_node_primitive_variable_gradient = left_quadrature_node_primitive_variable_gradient;
  }

  static void computeBoundaryGradientVariable(
      [[maybe_unused]] const Eigen::Vector<Real, SimulationControl::kDimension>& normal_vector,
      [[maybe_unused]] const Eigen::Vector<Real, SimulationControl::kDimension>& quadrature_node_rotation_velocity,
      [[maybe_unused]] const Eigen::Vector<Real, SimulationControl::kConservedVariableNumber>&
          left_quadrature_node_conserved_variable,
      [[maybe_unused]] const Eigen::Vector<Real, SimulationControl::kComputationalVariableNumber>&
          right_quadrature_node_computational_variable,
      Eigen::Vector<Real, SimulationControl::kConservedVariableNumber>&
          boundary_quadrature_node_interface_gradient_variable) {
    boundary_quadrature_node_interface_gradient_variable.setZero();
  }
};

#ifdef SUBROSA_DG_GPU
template <typename SimulationControl>
struct FlowBoundaryConditionDeviceBase {
  static void modifyBoundaryVariableForViscousFlux(
      [[maybe_unused]] Device::StaticVector<Real, SimulationControl::kComputationalVariableNumber>&
          left_quadrature_node_computational_variable,
      const Device::StaticVector<Real, SimulationControl::kPrimitiveVariableNumber * SimulationControl::kDimension>&
          left_quadrature_node_primitive_variable_gradient,
      [[maybe_unused]] const Device::StaticVector<Real, SimulationControl::kComputationalVariableNumber>&
          boundary_quadrature_node_computational_variable,
      Device::StaticVector<Real, SimulationControl::kPrimitiveVariableNumber * SimulationControl::kDimension>&
          boundary_quadrature_node_primitive_variable_gradient) {
    for (Isize m = 0; m < SimulationControl::kPrimitiveVariableNumber * SimulationControl::kDimension; m++) {
      boundary_quadrature_node_primitive_variable_gradient(m) = left_quadrature_node_primitive_variable_gradient(m);
    }
  }

  static void computeBoundaryGradientVariable(
      [[maybe_unused]] const Device::VectorView<const Real, SimulationControl::kDimension> normal_vector,
      [[maybe_unused]] const Device::StaticVector<Real, SimulationControl::kDimension>&
          quadrature_node_rotation_velocity,
      [[maybe_unused]] const Device::StaticVector<Real, SimulationControl::kConservedVariableNumber>&
          left_quadrature_node_conserved_variable,
      [[maybe_unused]] const Device::StaticVector<Real, SimulationControl::kComputationalVariableNumber>&
          right_quadrature_node_computational_variable,
      Device::StaticVector<Real, SimulationControl::kConservedVariableNumber>&
          boundary_quadrature_node_interface_gradient_variable) {
    for (Isize m = 0; m < SimulationControl::kConservedVariableNumber; m++) {
      boundary_quadrature_node_interface_gradient_variable(m) = 0.0_r;
    }
  }
};
#endif  // SUBROSA_DG_GPU

template <typename SimulationControl, BoundaryConditionEnum BoundaryConditionType, bool IsAdiabatic>
struct WallBoundaryConditionBase {
  static void modifyBoundaryVariableForViscousFlux(
      Eigen::Vector<Real, SimulationControl::kComputationalVariableNumber>& left_quadrature_node_computational_variable,
      Eigen::Vector<Real, SimulationControl::kPrimitiveVariableNumber * SimulationControl::kDimension>&
          left_quadrature_node_primitive_variable_gradient,
      const Eigen::Vector<Real, SimulationControl::kComputationalVariableNumber>&
          boundary_quadrature_node_computational_variable,
      Eigen::Vector<Real, SimulationControl::kPrimitiveVariableNumber * SimulationControl::kDimension>&
          boundary_quadrature_node_primitive_variable_gradient) {
    left_quadrature_node_computational_variable = boundary_quadrature_node_computational_variable;
    if constexpr (IsAdiabatic) {
      VariableGradient<SimulationControl>::template getScalarGradient<PrimitiveVariableEnum::Temperature>(
          left_quadrature_node_primitive_variable_gradient)
          .setZero();
    }
    boundary_quadrature_node_primitive_variable_gradient = left_quadrature_node_primitive_variable_gradient;
  }

  static void computeBoundaryGradientVariable(
      const Eigen::Vector<Real, SimulationControl::kDimension>& normal_vector,
      const Eigen::Vector<Real, SimulationControl::kDimension>& quadrature_node_rotation_velocity,
      const Eigen::Vector<Real, SimulationControl::kConservedVariableNumber>& left_quadrature_node_conserved_variable,
      const Eigen::Vector<Real, SimulationControl::kComputationalVariableNumber>&
          right_quadrature_node_computational_variable,
      Eigen::Vector<Real, SimulationControl::kConservedVariableNumber>&
          boundary_quadrature_node_interface_gradient_variable) {
    Eigen::Vector<Real, SimulationControl::kComputationalVariableNumber> left_quadrature_node_computational_variable;
    Variable<SimulationControl>::convertComputationalFromConserved(left_quadrature_node_conserved_variable,
                                                                   left_quadrature_node_computational_variable);
    Eigen::Vector<Real, SimulationControl::kComputationalVariableNumber>
        boundary_quadrature_node_computational_variable;
    BoundaryConditionImpl<SimulationControl, BoundaryConditionType>::computeBoundaryVariable(
        normal_vector, quadrature_node_rotation_velocity, left_quadrature_node_computational_variable,
        right_quadrature_node_computational_variable, boundary_quadrature_node_computational_variable);
    Eigen::Vector<Real, SimulationControl::kConservedVariableNumber> boundary_quadrature_node_conserved_variable;
    Variable<SimulationControl>::convertConservedFromComputational(boundary_quadrature_node_computational_variable,
                                                                   boundary_quadrature_node_conserved_variable);
    boundary_quadrature_node_interface_gradient_variable =
        boundary_quadrature_node_conserved_variable - left_quadrature_node_conserved_variable;
  }
};

#ifdef SUBROSA_DG_GPU
template <typename SimulationControl, BoundaryConditionEnum BoundaryConditionType, bool IsAdiabatic>
struct WallBoundaryConditionDeviceBase {
  static void modifyBoundaryVariableForViscousFlux(
      Device::StaticVector<Real, SimulationControl::kComputationalVariableNumber>&
          left_quadrature_node_computational_variable,
      Device::StaticVector<Real, SimulationControl::kPrimitiveVariableNumber * SimulationControl::kDimension>&
          left_quadrature_node_primitive_variable_gradient,
      const Device::StaticVector<Real, SimulationControl::kComputationalVariableNumber>&
          boundary_quadrature_node_computational_variable,
      Device::StaticVector<Real, SimulationControl::kPrimitiveVariableNumber * SimulationControl::kDimension>&
          boundary_quadrature_node_primitive_variable_gradient) {
    for (Isize m = 0; m < SimulationControl::kComputationalVariableNumber; m++) {
      left_quadrature_node_computational_variable(m) = boundary_quadrature_node_computational_variable(m);
    }
    if constexpr (IsAdiabatic) {
      const Device::DenseVectorView<Real, SimulationControl::kDimension> left_temperature_gradient =
          VariableGradientDevice<SimulationControl>::template getScalarGradient<PrimitiveVariableEnum::Temperature>(
              left_quadrature_node_primitive_variable_gradient);
      left_temperature_gradient.setZero();
    }
    for (Isize m = 0; m < SimulationControl::kPrimitiveVariableNumber * SimulationControl::kDimension; m++) {
      boundary_quadrature_node_primitive_variable_gradient(m) = left_quadrature_node_primitive_variable_gradient(m);
    }
  }

  static void computeBoundaryGradientVariable(
      const Device::VectorView<const Real, SimulationControl::kDimension> normal_vector,
      const Device::StaticVector<Real, SimulationControl::kDimension>& quadrature_node_rotation_velocity,
      const Device::StaticVector<Real, SimulationControl::kConservedVariableNumber>&
          left_quadrature_node_conserved_variable,
      const Device::StaticVector<Real, SimulationControl::kComputationalVariableNumber>&
          right_quadrature_node_computational_variable,
      Device::StaticVector<Real, SimulationControl::kConservedVariableNumber>&
          boundary_quadrature_node_interface_gradient_variable) {
    Device::StaticVector<Real, SimulationControl::kComputationalVariableNumber>
        left_quadrature_node_computational_variable;
    VariableDevice<SimulationControl>::convertComputationalFromConserved(left_quadrature_node_conserved_variable,
                                                                         left_quadrature_node_computational_variable);
    Device::StaticVector<Real, SimulationControl::kComputationalVariableNumber>
        boundary_quadrature_node_computational_variable;
    BoundaryConditionDeviceImpl<SimulationControl, BoundaryConditionType>::computeBoundaryVariable(
        normal_vector, quadrature_node_rotation_velocity, left_quadrature_node_computational_variable,
        right_quadrature_node_computational_variable, boundary_quadrature_node_computational_variable);
    Device::StaticVector<Real, SimulationControl::kConservedVariableNumber> boundary_quadrature_node_conserved_variable;
    VariableDevice<SimulationControl>::convertConservedFromComputational(
        boundary_quadrature_node_computational_variable, boundary_quadrature_node_conserved_variable);
    for (Isize m = 0; m < SimulationControl::kConservedVariableNumber; m++) {
      boundary_quadrature_node_interface_gradient_variable(m) =
          boundary_quadrature_node_conserved_variable(m) - left_quadrature_node_conserved_variable(m);
    }
  }
};
#endif  // SUBROSA_DG_GPU

template <typename SimulationControl>
struct BoundaryConditionImpl<SimulationControl, BoundaryConditionEnum::RiemannFarfield>
    : FlowBoundaryConditionBase<SimulationControl> {
  static void computeBoundaryVariable(
      const Eigen::Vector<Real, SimulationControl::kDimension>& normal_vector,
      const Eigen::Vector<Real, SimulationControl::kDimension>& quadrature_node_rotation_velocity,
      const Eigen::Vector<Real, SimulationControl::kComputationalVariableNumber>&
          left_quadrature_node_computational_variable,
      const Eigen::Vector<Real, SimulationControl::kComputationalVariableNumber>&
          right_quadrature_node_computational_variable,
      Eigen::Vector<Real, SimulationControl::kComputationalVariableNumber>&
          boundary_quadrature_node_computational_variable) {
    RiemannSolver<SimulationControl>::computeTRRSVariable(
        normal_vector, quadrature_node_rotation_velocity, left_quadrature_node_computational_variable,
        right_quadrature_node_computational_variable, boundary_quadrature_node_computational_variable);
  }
};

#ifdef SUBROSA_DG_GPU
template <typename SimulationControl>
struct BoundaryConditionDeviceImpl<SimulationControl, BoundaryConditionEnum::RiemannFarfield>
    : FlowBoundaryConditionDeviceBase<SimulationControl> {
  static void computeBoundaryVariable(
      const Device::VectorView<const Real, SimulationControl::kDimension> normal_vector,
      const Device::StaticVector<Real, SimulationControl::kDimension>& quadrature_node_rotation_velocity,
      const Device::StaticVector<Real, SimulationControl::kComputationalVariableNumber>&
          left_quadrature_node_computational_variable,
      const Device::StaticVector<Real, SimulationControl::kComputationalVariableNumber>&
          right_quadrature_node_computational_variable,
      Device::StaticVector<Real, SimulationControl::kComputationalVariableNumber>&
          boundary_quadrature_node_computational_variable) {
    RiemannSolverDevice<SimulationControl>::computeTRRSVariable(
        normal_vector, quadrature_node_rotation_velocity, left_quadrature_node_computational_variable,
        right_quadrature_node_computational_variable, boundary_quadrature_node_computational_variable);
  }
};
#endif  // SUBROSA_DG_GPU

template <typename SimulationControl>
struct BoundaryConditionImpl<SimulationControl, BoundaryConditionEnum::VelocityInflow>
    : FlowBoundaryConditionBase<SimulationControl> {
  static void computeBoundaryVariable(
      const Eigen::Vector<Real, SimulationControl::kDimension>& normal_vector,
      const Eigen::Vector<Real, SimulationControl::kDimension>& quadrature_node_rotation_velocity,
      const Eigen::Vector<Real, SimulationControl::kComputationalVariableNumber>&
          left_quadrature_node_computational_variable,
      const Eigen::Vector<Real, SimulationControl::kComputationalVariableNumber>&
          right_quadrature_node_computational_variable,
      Eigen::Vector<Real, SimulationControl::kComputationalVariableNumber>&
          boundary_quadrature_node_computational_variable) {
    RiemannSolver<SimulationControl>::computeVelocityInflowVariable(
        normal_vector, quadrature_node_rotation_velocity, left_quadrature_node_computational_variable,
        right_quadrature_node_computational_variable, boundary_quadrature_node_computational_variable);
  }
};

#ifdef SUBROSA_DG_GPU
template <typename SimulationControl>
struct BoundaryConditionDeviceImpl<SimulationControl, BoundaryConditionEnum::VelocityInflow>
    : FlowBoundaryConditionDeviceBase<SimulationControl> {
  static void computeBoundaryVariable(
      const Device::VectorView<const Real, SimulationControl::kDimension> normal_vector,
      const Device::StaticVector<Real, SimulationControl::kDimension>& quadrature_node_rotation_velocity,
      const Device::StaticVector<Real, SimulationControl::kComputationalVariableNumber>&
          left_quadrature_node_computational_variable,
      const Device::StaticVector<Real, SimulationControl::kComputationalVariableNumber>&
          right_quadrature_node_computational_variable,
      Device::StaticVector<Real, SimulationControl::kComputationalVariableNumber>&
          boundary_quadrature_node_computational_variable) {
    RiemannSolverDevice<SimulationControl>::computeVelocityInflowVariable(
        normal_vector, quadrature_node_rotation_velocity, left_quadrature_node_computational_variable,
        right_quadrature_node_computational_variable, boundary_quadrature_node_computational_variable);
  }
};
#endif  // SUBROSA_DG_GPU

template <typename SimulationControl>
struct BoundaryConditionImpl<SimulationControl, BoundaryConditionEnum::PressureOutflow>
    : FlowBoundaryConditionBase<SimulationControl> {
  static void computeBoundaryVariable(
      const Eigen::Vector<Real, SimulationControl::kDimension>& normal_vector,
      const Eigen::Vector<Real, SimulationControl::kDimension>& quadrature_node_rotation_velocity,
      const Eigen::Vector<Real, SimulationControl::kComputationalVariableNumber>&
          left_quadrature_node_computational_variable,
      const Eigen::Vector<Real, SimulationControl::kComputationalVariableNumber>&
          right_quadrature_node_computational_variable,
      Eigen::Vector<Real, SimulationControl::kComputationalVariableNumber>&
          boundary_quadrature_node_computational_variable) {
    RiemannSolver<SimulationControl>::computePressureOutflowVariable(
        normal_vector, quadrature_node_rotation_velocity, left_quadrature_node_computational_variable,
        right_quadrature_node_computational_variable, boundary_quadrature_node_computational_variable);
  }
};

#ifdef SUBROSA_DG_GPU
template <typename SimulationControl>
struct BoundaryConditionDeviceImpl<SimulationControl, BoundaryConditionEnum::PressureOutflow>
    : FlowBoundaryConditionDeviceBase<SimulationControl> {
  static void computeBoundaryVariable(
      const Device::VectorView<const Real, SimulationControl::kDimension> normal_vector,
      const Device::StaticVector<Real, SimulationControl::kDimension>& quadrature_node_rotation_velocity,
      const Device::StaticVector<Real, SimulationControl::kComputationalVariableNumber>&
          left_quadrature_node_computational_variable,
      const Device::StaticVector<Real, SimulationControl::kComputationalVariableNumber>&
          right_quadrature_node_computational_variable,
      Device::StaticVector<Real, SimulationControl::kComputationalVariableNumber>&
          boundary_quadrature_node_computational_variable) {
    RiemannSolverDevice<SimulationControl>::computePressureOutflowVariable(
        normal_vector, quadrature_node_rotation_velocity, left_quadrature_node_computational_variable,
        right_quadrature_node_computational_variable, boundary_quadrature_node_computational_variable);
  }
};
#endif  // SUBROSA_DG_GPU

template <typename SimulationControl>
struct BoundaryConditionImpl<SimulationControl, BoundaryConditionEnum::AdiabaticSlipWall>
    : WallBoundaryConditionBase<SimulationControl, BoundaryConditionEnum::AdiabaticSlipWall, true> {
  static void computeBoundaryVariable(
      const Eigen::Vector<Real, SimulationControl::kDimension>& normal_vector,
      const Eigen::Vector<Real, SimulationControl::kDimension>& quadrature_node_rotation_velocity,
      const Eigen::Vector<Real, SimulationControl::kComputationalVariableNumber>&
          left_quadrature_node_computational_variable,
      [[maybe_unused]] const Eigen::Vector<Real, SimulationControl::kComputationalVariableNumber>&
          right_quadrature_node_computational_variable,
      Eigen::Vector<Real, SimulationControl::kComputationalVariableNumber>&
          boundary_quadrature_node_computational_variable) {
    boundary_quadrature_node_computational_variable = left_quadrature_node_computational_variable;
    const Eigen::Ref<const Eigen::Vector<Real, SimulationControl::kDimension>> left_velocity =
        Variable<SimulationControl>::template getVector<ComputationalVariableEnum::Velocity>(
            left_quadrature_node_computational_variable);
    const Real left_normal_velocity = left_velocity.transpose() * normal_vector;
    const Real quadrature_node_normal_velocity = quadrature_node_rotation_velocity.transpose() * normal_vector;
    Variable<SimulationControl>::template getVector<ComputationalVariableEnum::Velocity>(
        boundary_quadrature_node_computational_variable) =
        left_velocity - left_normal_velocity * normal_vector + quadrature_node_normal_velocity * normal_vector;
  }
};

#ifdef SUBROSA_DG_GPU
template <typename SimulationControl>
struct BoundaryConditionDeviceImpl<SimulationControl, BoundaryConditionEnum::AdiabaticSlipWall>
    : WallBoundaryConditionDeviceBase<SimulationControl, BoundaryConditionEnum::AdiabaticSlipWall, true> {
  static void computeBoundaryVariable(
      const Device::VectorView<const Real, SimulationControl::kDimension> normal_vector,
      const Device::StaticVector<Real, SimulationControl::kDimension>& quadrature_node_rotation_velocity,
      const Device::StaticVector<Real, SimulationControl::kComputationalVariableNumber>&
          left_quadrature_node_computational_variable,
      [[maybe_unused]] const Device::StaticVector<Real, SimulationControl::kComputationalVariableNumber>&
          right_quadrature_node_computational_variable,
      Device::StaticVector<Real, SimulationControl::kComputationalVariableNumber>&
          boundary_quadrature_node_computational_variable) {
    for (Isize m = 0; m < SimulationControl::kComputationalVariableNumber; m++) {
      boundary_quadrature_node_computational_variable(m) = left_quadrature_node_computational_variable(m);
    }
    const Device::DenseVectorView<const Real, SimulationControl::kDimension> left_velocity =
        VariableDevice<SimulationControl>::template getVector<ComputationalVariableEnum::Velocity>(
            left_quadrature_node_computational_variable);
    Real left_normal_velocity = 0.0_r;
    Real quadrature_node_normal_velocity = 0.0_r;
    for (Isize m = 0; m < SimulationControl::kDimension; m++) {
      left_normal_velocity += left_velocity(m) * normal_vector(m);
      quadrature_node_normal_velocity += quadrature_node_rotation_velocity(m) * normal_vector(m);
    }
    const Device::DenseVectorView<Real, SimulationControl::kDimension> boundary_velocity =
        VariableDevice<SimulationControl>::template getVector<ComputationalVariableEnum::Velocity>(
            boundary_quadrature_node_computational_variable);
    for (Isize m = 0; m < SimulationControl::kDimension; m++) {
      boundary_velocity(m) = left_velocity(m) - left_normal_velocity * normal_vector(m) +
                             quadrature_node_normal_velocity * normal_vector(m);
    }
  }
};
#endif  // SUBROSA_DG_GPU

template <typename SimulationControl>
struct BoundaryConditionImpl<SimulationControl, BoundaryConditionEnum::IsoThermalNonSlipWall>
    : WallBoundaryConditionBase<SimulationControl, BoundaryConditionEnum::IsoThermalNonSlipWall, false> {
  static void computeBoundaryVariable(
      [[maybe_unused]] const Eigen::Vector<Real, SimulationControl::kDimension>& normal_vector,
      const Eigen::Vector<Real, SimulationControl::kDimension>& quadrature_node_rotation_velocity,
      const Eigen::Vector<Real, SimulationControl::kComputationalVariableNumber>&
          left_quadrature_node_computational_variable,
      const Eigen::Vector<Real, SimulationControl::kComputationalVariableNumber>&
          right_quadrature_node_computational_variable,
      Eigen::Vector<Real, SimulationControl::kComputationalVariableNumber>&
          boundary_quadrature_node_computational_variable) {
    const Real boundary_density = Variable<SimulationControl>::template getScalar<ComputationalVariableEnum::Density>(
        left_quadrature_node_computational_variable);
    Variable<SimulationControl>::template getScalar<ComputationalVariableEnum::Density>(
        boundary_quadrature_node_computational_variable) = boundary_density;
    Variable<SimulationControl>::template getVector<ComputationalVariableEnum::Velocity>(
        boundary_quadrature_node_computational_variable) =
        Variable<SimulationControl>::template getVector<ComputationalVariableEnum::Velocity>(
            right_quadrature_node_computational_variable) +
        quadrature_node_rotation_velocity;
    const Real boundary_internal_energy =
        Variable<SimulationControl>::template getScalar<ComputationalVariableEnum::InternalEnergy>(
            right_quadrature_node_computational_variable);
    Variable<SimulationControl>::template getScalar<ComputationalVariableEnum::InternalEnergy>(
        boundary_quadrature_node_computational_variable) = boundary_internal_energy;
    Variable<SimulationControl>::template getScalar<ComputationalVariableEnum::Pressure>(
        boundary_quadrature_node_computational_variable) =
        PhysicalModel<SimulationControl, PhysicalModelData>::computePressureFromDensityInternalEnergy(
            boundary_density, boundary_internal_energy);
  }
};

#ifdef SUBROSA_DG_GPU
template <typename SimulationControl>
struct BoundaryConditionDeviceImpl<SimulationControl, BoundaryConditionEnum::IsoThermalNonSlipWall>
    : WallBoundaryConditionDeviceBase<SimulationControl, BoundaryConditionEnum::IsoThermalNonSlipWall, false> {
  static void computeBoundaryVariable(
      [[maybe_unused]] const Device::VectorView<const Real, SimulationControl::kDimension> normal_vector,
      const Device::StaticVector<Real, SimulationControl::kDimension>& quadrature_node_rotation_velocity,
      const Device::StaticVector<Real, SimulationControl::kComputationalVariableNumber>&
          left_quadrature_node_computational_variable,
      const Device::StaticVector<Real, SimulationControl::kComputationalVariableNumber>&
          right_quadrature_node_computational_variable,
      Device::StaticVector<Real, SimulationControl::kComputationalVariableNumber>&
          boundary_quadrature_node_computational_variable) {
    const Real boundary_density =
        VariableDevice<SimulationControl>::template getScalar<ComputationalVariableEnum::Density>(
            left_quadrature_node_computational_variable);
    VariableDevice<SimulationControl>::template getScalar<ComputationalVariableEnum::Density>(
        boundary_quadrature_node_computational_variable) = boundary_density;
    const Device::DenseVectorView<const Real, SimulationControl::kDimension> right_velocity =
        VariableDevice<SimulationControl>::template getVector<ComputationalVariableEnum::Velocity>(
            right_quadrature_node_computational_variable);
    const Device::DenseVectorView<Real, SimulationControl::kDimension> boundary_velocity =
        VariableDevice<SimulationControl>::template getVector<ComputationalVariableEnum::Velocity>(
            boundary_quadrature_node_computational_variable);
    for (Isize m = 0; m < SimulationControl::kDimension; m++) {
      boundary_velocity(m) = right_velocity(m) + quadrature_node_rotation_velocity(m);
    }
    const Real boundary_internal_energy =
        VariableDevice<SimulationControl>::template getScalar<ComputationalVariableEnum::InternalEnergy>(
            right_quadrature_node_computational_variable);
    VariableDevice<SimulationControl>::template getScalar<ComputationalVariableEnum::InternalEnergy>(
        boundary_quadrature_node_computational_variable) = boundary_internal_energy;
    VariableDevice<SimulationControl>::template getScalar<ComputationalVariableEnum::Pressure>(
        boundary_quadrature_node_computational_variable) =
        PhysicalModel<SimulationControl, PhysicalModelData>::computePressureFromDensityInternalEnergy(
            boundary_density, boundary_internal_energy);
  }
};
#endif  // SUBROSA_DG_GPU

template <typename SimulationControl>
struct BoundaryConditionImpl<SimulationControl, BoundaryConditionEnum::AdiabaticNonSlipWall>
    : WallBoundaryConditionBase<SimulationControl, BoundaryConditionEnum::AdiabaticNonSlipWall, true> {
  static void computeBoundaryVariable(
      [[maybe_unused]] const Eigen::Vector<Real, SimulationControl::kDimension>& normal_vector,
      const Eigen::Vector<Real, SimulationControl::kDimension>& quadrature_node_rotation_velocity,
      const Eigen::Vector<Real, SimulationControl::kComputationalVariableNumber>&
          left_quadrature_node_computational_variable,
      const Eigen::Vector<Real, SimulationControl::kComputationalVariableNumber>&
          right_quadrature_node_computational_variable,
      Eigen::Vector<Real, SimulationControl::kComputationalVariableNumber>&
          boundary_quadrature_node_computational_variable) {
    boundary_quadrature_node_computational_variable = left_quadrature_node_computational_variable;
    Variable<SimulationControl>::template getVector<ComputationalVariableEnum::Velocity>(
        boundary_quadrature_node_computational_variable) =
        Variable<SimulationControl>::template getVector<ComputationalVariableEnum::Velocity>(
            right_quadrature_node_computational_variable) +
        quadrature_node_rotation_velocity;
  }
};

#ifdef SUBROSA_DG_GPU
template <typename SimulationControl>
struct BoundaryConditionDeviceImpl<SimulationControl, BoundaryConditionEnum::AdiabaticNonSlipWall>
    : WallBoundaryConditionDeviceBase<SimulationControl, BoundaryConditionEnum::AdiabaticNonSlipWall, true> {
  static void computeBoundaryVariable(
      [[maybe_unused]] const Device::VectorView<const Real, SimulationControl::kDimension> normal_vector,
      const Device::StaticVector<Real, SimulationControl::kDimension>& quadrature_node_rotation_velocity,
      const Device::StaticVector<Real, SimulationControl::kComputationalVariableNumber>&
          left_quadrature_node_computational_variable,
      const Device::StaticVector<Real, SimulationControl::kComputationalVariableNumber>&
          right_quadrature_node_computational_variable,
      Device::StaticVector<Real, SimulationControl::kComputationalVariableNumber>&
          boundary_quadrature_node_computational_variable) {
    for (Isize m = 0; m < SimulationControl::kComputationalVariableNumber; m++) {
      boundary_quadrature_node_computational_variable(m) = left_quadrature_node_computational_variable(m);
    }
    const Device::DenseVectorView<const Real, SimulationControl::kDimension> right_velocity =
        VariableDevice<SimulationControl>::template getVector<ComputationalVariableEnum::Velocity>(
            right_quadrature_node_computational_variable);
    const Device::DenseVectorView<Real, SimulationControl::kDimension> boundary_velocity =
        VariableDevice<SimulationControl>::template getVector<ComputationalVariableEnum::Velocity>(
            boundary_quadrature_node_computational_variable);
    for (Isize m = 0; m < SimulationControl::kDimension; m++) {
      boundary_velocity(m) = right_velocity(m) + quadrature_node_rotation_velocity(m);
    }
  }
};
#endif  // SUBROSA_DG_GPU

template <typename SimulationControl>
struct BoundaryCondition {
  inline static void computePrimitiveFromCoordinate(
      const Eigen::Vector<Real, SimulationControl::kDimension>& coordinate,
      Eigen::Vector<Real, SimulationControl::kPrimitiveVariableNumber>& boundary_primitive_variable,
      /*const*/ Isize gmsh_physical_index);

  inline static void computePrimitiveFromCoordinate(
      const Eigen::Vector<Real, SimulationControl::kDimension>& coordinate,
      Eigen::Vector<Real, SimulationControl::kPrimitiveVariableNumber>& boundary_primitive_variable,
      /*const*/ Real time,
      /*const*/ Isize gmsh_physical_index);

  static void computeBoundaryVariable(
      const Eigen::Vector<Real, SimulationControl::kDimension>& normal_vector,
      const Eigen::Vector<Real, SimulationControl::kDimension>& quadrature_node_rotation_velocity,
      const Eigen::Vector<Real, SimulationControl::kComputationalVariableNumber>&
          left_quadrature_node_computational_variable,
      const Eigen::Vector<Real, SimulationControl::kComputationalVariableNumber>&
          right_quadrature_node_computational_variable,
      Eigen::Vector<Real, SimulationControl::kComputationalVariableNumber>&
          boundary_quadrature_node_computational_variable,
      const BoundaryConditionEnum boundary_condition_type) {
    dispatchBoundaryCondition(boundary_condition_type, [&]<BoundaryConditionEnum BoundaryConditionType>() -> void {
      BoundaryConditionImpl<SimulationControl, BoundaryConditionType>::computeBoundaryVariable(
          normal_vector, quadrature_node_rotation_velocity, left_quadrature_node_computational_variable,
          right_quadrature_node_computational_variable, boundary_quadrature_node_computational_variable);
    });
  }

  static void modifyBoundaryVariableForViscousFlux(
      Eigen::Vector<Real, SimulationControl::kComputationalVariableNumber>& left_quadrature_node_computational_variable,
      Eigen::Vector<Real, SimulationControl::kPrimitiveVariableNumber * SimulationControl::kDimension>&
          left_quadrature_node_primitive_variable_gradient,
      const Eigen::Vector<Real, SimulationControl::kComputationalVariableNumber>&
          boundary_quadrature_node_computational_variable,
      Eigen::Vector<Real, SimulationControl::kPrimitiveVariableNumber * SimulationControl::kDimension>&
          boundary_quadrature_node_primitive_variable_gradient,
      const BoundaryConditionEnum boundary_condition_type) {
    dispatchBoundaryCondition(boundary_condition_type, [&]<BoundaryConditionEnum BoundaryConditionType>() -> void {
      BoundaryConditionImpl<SimulationControl, BoundaryConditionType>::modifyBoundaryVariableForViscousFlux(
          left_quadrature_node_computational_variable, left_quadrature_node_primitive_variable_gradient,
          boundary_quadrature_node_computational_variable, boundary_quadrature_node_primitive_variable_gradient);
    });
  }

  static void computeBoundaryGradientVariable(
      const Eigen::Vector<Real, SimulationControl::kDimension>& normal_vector,
      const Eigen::Vector<Real, SimulationControl::kDimension>& quadrature_node_rotation_velocity,
      const Eigen::Vector<Real, SimulationControl::kConservedVariableNumber>& left_quadrature_node_conserved_variable,
      const Eigen::Vector<Real, SimulationControl::kComputationalVariableNumber>&
          right_quadrature_node_computational_variable,
      Eigen::Vector<Real, SimulationControl::kConservedVariableNumber>&
          boundary_quadrature_node_interface_gradient_variable,
      const BoundaryConditionEnum boundary_condition_type) {
    dispatchBoundaryCondition(boundary_condition_type, [&]<BoundaryConditionEnum BoundaryConditionType>() -> void {
      BoundaryConditionImpl<SimulationControl, BoundaryConditionType>::computeBoundaryGradientVariable(
          normal_vector, quadrature_node_rotation_velocity, left_quadrature_node_conserved_variable,
          right_quadrature_node_computational_variable, boundary_quadrature_node_interface_gradient_variable);
    });
  }
};

#ifdef SUBROSA_DG_GPU
template <typename SimulationControl>
struct BoundaryConditionDevice {
  inline static void computePrimitiveFromCoordinate(
      const Device::StaticVector<Real, SimulationControl::kDimension>& coordinate,
      Device::StaticVector<Real, SimulationControl::kPrimitiveVariableNumber>& boundary_primitive_variable,
      /*const*/ Real time,
      /*const*/ Isize gmsh_physical_index);

  static void computeBoundaryVariable(
      const Device::VectorView<const Real, SimulationControl::kDimension> normal_vector,
      const Device::StaticVector<Real, SimulationControl::kDimension>& quadrature_node_rotation_velocity,
      const Device::StaticVector<Real, SimulationControl::kComputationalVariableNumber>&
          left_quadrature_node_computational_variable,
      const Device::StaticVector<Real, SimulationControl::kComputationalVariableNumber>&
          right_quadrature_node_computational_variable,
      Device::StaticVector<Real, SimulationControl::kComputationalVariableNumber>&
          boundary_quadrature_node_computational_variable,
      const BoundaryConditionEnum boundary_condition_type) {
    dispatchBoundaryCondition(boundary_condition_type, [&]<BoundaryConditionEnum BoundaryConditionType>() -> void {
      BoundaryConditionDeviceImpl<SimulationControl, BoundaryConditionType>::computeBoundaryVariable(
          normal_vector, quadrature_node_rotation_velocity, left_quadrature_node_computational_variable,
          right_quadrature_node_computational_variable, boundary_quadrature_node_computational_variable);
    });
  }

  static void modifyBoundaryVariableForViscousFlux(
      Device::StaticVector<Real, SimulationControl::kComputationalVariableNumber>&
          left_quadrature_node_computational_variable,
      Device::StaticVector<Real, SimulationControl::kPrimitiveVariableNumber * SimulationControl::kDimension>&
          left_quadrature_node_primitive_variable_gradient,
      const Device::StaticVector<Real, SimulationControl::kComputationalVariableNumber>&
          boundary_quadrature_node_computational_variable,
      Device::StaticVector<Real, SimulationControl::kPrimitiveVariableNumber * SimulationControl::kDimension>&
          boundary_quadrature_node_primitive_variable_gradient,
      const BoundaryConditionEnum boundary_condition_type) {
    dispatchBoundaryCondition(boundary_condition_type, [&]<BoundaryConditionEnum BoundaryConditionType>() -> void {
      BoundaryConditionDeviceImpl<SimulationControl, BoundaryConditionType>::modifyBoundaryVariableForViscousFlux(
          left_quadrature_node_computational_variable, left_quadrature_node_primitive_variable_gradient,
          boundary_quadrature_node_computational_variable, boundary_quadrature_node_primitive_variable_gradient);
    });
  }

  static void computeBoundaryGradientVariable(
      const Device::VectorView<const Real, SimulationControl::kDimension> normal_vector,
      const Device::StaticVector<Real, SimulationControl::kDimension>& quadrature_node_rotation_velocity,
      const Device::StaticVector<Real, SimulationControl::kConservedVariableNumber>&
          left_quadrature_node_conserved_variable,
      const Device::StaticVector<Real, SimulationControl::kComputationalVariableNumber>&
          right_quadrature_node_computational_variable,
      Device::StaticVector<Real, SimulationControl::kConservedVariableNumber>&
          boundary_quadrature_node_interface_gradient_variable,
      const BoundaryConditionEnum boundary_condition_type) {
    dispatchBoundaryCondition(boundary_condition_type, [&]<BoundaryConditionEnum BoundaryConditionType>() -> void {
      BoundaryConditionDeviceImpl<SimulationControl, BoundaryConditionType>::computeBoundaryGradientVariable(
          normal_vector, quadrature_node_rotation_velocity, left_quadrature_node_conserved_variable,
          right_quadrature_node_computational_variable, boundary_quadrature_node_interface_gradient_variable);
    });
  }
};
#endif  // SUBROSA_DG_GPU

template <typename AdjacencyElementTrait, typename SimulationControl>
inline void AdjacencyElementSolver<AdjacencyElementTrait, SimulationControl>::updateAdjacencyElementBoundaryVariable(
    const AdjacencyElementMesh<AdjacencyElementTrait>& adjacency_element_mesh, [[maybe_unused]] const Real time) {
  tbb::parallel_for(
      tbb::blocked_range<Isize>(0, this->boundary_number_), [&](const tbb::blocked_range<Isize>& range) -> void {
        for (Isize i = range.begin(); i != range.end(); i++) {
          const Isize element_index = i + this->interior_number_;
          const Isize gmsh_physical_index = adjacency_element_mesh.gmsh_physical_index_(element_index);
          Eigen::Vector<Real, SimulationControl::kPrimitiveVariableNumber> boundary_primitive_variable;
          Eigen::Vector<Real, SimulationControl::kComputationalVariableNumber> boundary_computational_variable;
          for (Isize j = 0; j < AdjacencyElementTrait::kQuadratureNumber; j++) {
            if constexpr (SimulationControl::kBoundaryTime == BoundaryTimeEnum::Steady) {
              BoundaryCondition<SimulationControl>::computePrimitiveFromCoordinate(
                  adjacency_element_mesh.quadrature_node_coordinate_(element_index).col(j), boundary_primitive_variable,
                  gmsh_physical_index);
            } else if constexpr (SimulationControl::kBoundaryTime == BoundaryTimeEnum::TimeVarying) {
              BoundaryCondition<SimulationControl>::computePrimitiveFromCoordinate(
                  adjacency_element_mesh.quadrature_node_coordinate_(element_index).col(j), boundary_primitive_variable,
                  time, gmsh_physical_index);
            }
            Variable<SimulationControl>::convertComputationalFromPrimitive(boundary_primitive_variable,
                                                                           boundary_computational_variable);
            this->boundary_dummy_right_computational_variable_(i).col(j) = boundary_computational_variable;
          }
        }
      });
}

template <typename SimulationControl>
inline void Solver<SimulationControl>::updateBoundaryVariable(const Mesh<SimulationControl>& mesh, const Real time) {
  forEachAdjacencyElementType<SimulationControl>([&]<typename AdjacencyElementTrait>() -> void {
    AdjacencyElementSolver<AdjacencyElementTrait, SimulationControl>& adjacency_element_solver =
        this->*getAdjacencyElement<AdjacencyElementTrait>();
    const AdjacencyElementMesh<AdjacencyElementTrait>& adjacency_element_mesh =
        mesh.*Mesh<SimulationControl>::template getAdjacencyElement<AdjacencyElementTrait>();
    adjacency_element_solver.updateAdjacencyElementBoundaryVariable(adjacency_element_mesh, time);
  });
}

#ifdef SUBROSA_DG_GPU
template <typename AdjacencyElementTrait, typename SimulationControl>
inline void
AdjacencyElementSolverDevice<AdjacencyElementTrait, SimulationControl>::updateAdjacencyElementBoundaryVariable(
    const AdjacencyElementMeshDevice<AdjacencyElementTrait>& adjacency_element_mesh, const Real time) {
  if (this->boundary_number_ == 0) {
    return;
  }
  using WorkGroup = Device::AdjacencyWorkGroup<AdjacencyElementTrait::kQuadratureNumber>;
  const Isize boundary_number = this->boundary_number_;
  const Isize interior_number = this->interior_number_;
  const Device::ArrayView<const Isize> gmsh_physical_index_array = adjacency_element_mesh.gmsh_physical_index_.view();
  const Device::ArrayView<const Real, AdjacencyElementTrait::kDimension + 1, AdjacencyElementTrait::kQuadratureNumber>
      quadrature_node_coordinate_array = adjacency_element_mesh.quadrature_node_coordinate_.view();
  const Device::ArrayView<Real, SimulationControl::kComputationalVariableNumber,
                          AdjacencyElementTrait::kQuadratureNumber>
      boundary_dummy_right_computational_variable_array = this->boundary_dummy_right_computational_variable_.view();
  queue.submit([&](sycl::handler& cgh) -> void {
    cgh.parallel_for(WorkGroup::getNdRange(boundary_number), [=](sycl::nd_item<1> index) -> void {
      const typename WorkGroup::WorkItem work_item{index, boundary_number};
      const Isize j = work_item.local_thread_;
      if (!work_item.isValid() || j >= AdjacencyElementTrait::kQuadratureNumber) {
        return;
      }
      const Isize i = work_item.element_index_;
      const Isize element_index = i + interior_number;
      const Isize gmsh_physical_index = gmsh_physical_index_array(element_index);
      const Device::MatrixView<const Real, AdjacencyElementTrait::kDimension + 1,
                               AdjacencyElementTrait::kQuadratureNumber>
          quadrature_node_coordinate = quadrature_node_coordinate_array.view(element_index);
      const Device::MatrixView<Real, SimulationControl::kComputationalVariableNumber,
                               AdjacencyElementTrait::kQuadratureNumber>
          boundary_dummy_right_computational_variable = boundary_dummy_right_computational_variable_array.view(i);
      Device::StaticVector<Real, SimulationControl::kDimension> coordinate;
      for (Isize m = 0; m < SimulationControl::kDimension; m++) {
        coordinate(m) = quadrature_node_coordinate(m, j);
      }
      Device::StaticVector<Real, SimulationControl::kPrimitiveVariableNumber> boundary_primitive_variable;
      Device::StaticVector<Real, SimulationControl::kComputationalVariableNumber> boundary_computational_variable;
      BoundaryConditionDevice<SimulationControl>::computePrimitiveFromCoordinate(
          coordinate, boundary_primitive_variable, time, gmsh_physical_index);
      VariableDevice<SimulationControl>::convertComputationalFromPrimitive(boundary_primitive_variable,
                                                                           boundary_computational_variable);
      for (Isize m = 0; m < SimulationControl::kComputationalVariableNumber; m++) {
        boundary_dummy_right_computational_variable(m, j) = boundary_computational_variable(m);
      }
    });
  });
}

template <typename SimulationControl>
inline void SolverDevice<SimulationControl>::updateBoundaryVariable(const MeshDevice<SimulationControl>& mesh,
                                                                    const Real time) {
  forEachAdjacencyElementType<SimulationControl>([&]<typename AdjacencyElementTrait>() -> void {
    AdjacencyElementSolverDevice<AdjacencyElementTrait, SimulationControl>& adjacency_element_solver =
        this->*getAdjacencyElement<AdjacencyElementTrait>();
    const AdjacencyElementMeshDevice<AdjacencyElementTrait>& adjacency_element_mesh =
        mesh.*MeshDevice<SimulationControl>::template getAdjacencyElement<AdjacencyElementTrait>();
    adjacency_element_solver.updateAdjacencyElementBoundaryVariable(adjacency_element_mesh, time);
  });
}
#endif  // SUBROSA_DG_GPU

}  // namespace SubrosaDG

#endif  // SUBROSA_DG_BOUNDARY_CONDITION_CPP_

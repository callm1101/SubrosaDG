/**
 * @file InitialCondition.cpp
 * @brief The header file of SubrosaDG initial condition.
 *
 * @author Yufei.Liu, Calm.Liu@outlook.com
 * @date 2023-11-09
 *
 * @version 0.1.0
 * @copyright Copyright (c) 2022 - 2027 by SubrosaDG developers. All rights reserved.
 * SubrosaDG is free software and is distributed under the MIT license.
 */

#ifndef SUBROSA_DG_INITIAL_CONDITION_CPP_
#define SUBROSA_DG_INITIAL_CONDITION_CPP_

#include <oneapi/tbb.h>

#include <Eigen/Core>
#include <sstream>
#include <vector>

#include "Mesh/Quadrature.cpp"
#include "Mesh/ReadControl.cpp"
#include "Solver/BoundaryCondition.cpp"
#include "Solver/SimulationControl.cpp"
#include "Solver/SolveControl.cpp"
#include "Solver/VariableConvertor.cpp"
#include "Utils/BasicDataType.cpp"
#include "Utils/Concept.cpp"
#include "Utils/Constant.cpp"
#include "Utils/Enum.cpp"

namespace SubrosaDG {

template <typename SimulationControl>
struct InitialCondition {
  inline static void computePrimitiveFromCoordinate(
      const Eigen::Vector<Real, SimulationControl::kDimension>& coordinate,
      Eigen::Vector<Real, SimulationControl::kPrimitiveVariableNumber>& initial_primitive_variable);

  template <typename VolumeElementTrait>
  static void getVariableBasisFunctionCoefficient(
      const VolumeElementMesh<VolumeElementTrait>& volume_element_mesh,
      Eigen::Array<
          Eigen::Matrix<Real, SimulationControl::kConservedVariableNumber, VolumeElementTrait::kBasisFunctionNumber>,
          Eigen::Dynamic, 1>& variable_basis_function_coefficient,
      std::stringstream& raw_binary_ss) {
    if constexpr (SimulationControl::kInitialCondition == InitialConditionEnum::Function) {
      tbb::parallel_for(
          tbb::blocked_range<Isize>(0, volume_element_mesh.number_),
          [&](const tbb::blocked_range<Isize>& range) -> void {
            for (Isize i = range.begin(); i != range.end(); i++) {
              Eigen::Matrix<Real, SimulationControl::kConservedVariableNumber, VolumeElementTrait::kQuadratureNumber>
                  initial_all_conserved_variable;
              Eigen::Vector<Real, SimulationControl::kPrimitiveVariableNumber> initial_primitive_variable;
              Eigen::Vector<Real, SimulationControl::kComputationalVariableNumber> initial_computational_variable;
              Eigen::Vector<Real, SimulationControl::kConservedVariableNumber> initial_conserved_variable;
              for (Isize j = 0; j < VolumeElementTrait::kQuadratureNumber; j++) {
                InitialCondition<SimulationControl>::computePrimitiveFromCoordinate(
                    volume_element_mesh.quadrature_node_coordinate_(i).col(j), initial_primitive_variable);
                Variable<SimulationControl>::convertComputationalFromPrimitive(initial_primitive_variable,
                                                                               initial_computational_variable);
                Variable<SimulationControl>::convertConservedFromComputational(initial_computational_variable,
                                                                               initial_conserved_variable);
                initial_all_conserved_variable.col(j) = initial_conserved_variable;
              }
              variable_basis_function_coefficient(i).noalias() = initial_all_conserved_variable *
                                                                 volume_element_mesh.nodal_basis_function_ *
                                                                 volume_element_mesh.nodal_least_squares_inverse_;
            }
          });
    } else if constexpr (SimulationControl::kInitialCondition == InitialConditionEnum::LastStep) {
      for (Isize i = 0; i < volume_element_mesh.number_; i++) {
        raw_binary_ss.read(
            reinterpret_cast<char*>(variable_basis_function_coefficient(i).data()),
            SimulationControl::kConservedVariableNumber * VolumeElementTrait::kBasisFunctionNumber * kRealSize);
      }
    } else if constexpr (SimulationControl::kInitialCondition == InitialConditionEnum::LowOrder) {
      constexpr int kLowOrderBasisFunctionNumber{
          getElementBasisFunctionNumber<VolumeElementTrait::kElementType, SimulationControl::kPolynomialOrder - 1>()};
      Eigen::Matrix<Real, VolumeElementTrait::kQuadratureNumber, kLowOrderBasisFunctionNumber>
          low_order_nodal_basis_function;
      const auto& [local_coord, _] = getElementGaussQuadrature<VolumeElementTrait>();
      std::vector<double> low_order_nodal_basis_functions{
          getLagrangeBasisFunction<VolumeElementTrait::kElementType, VolumeElementTrait::kPolynomialOrder - 1>(
              local_coord, false)};
      for (Isize i = 0; i < VolumeElementTrait::kQuadratureNumber; i++) {
        for (Isize j = 0; j < kLowOrderBasisFunctionNumber; j++) {
          low_order_nodal_basis_function(i, j) = static_cast<Real>(
              low_order_nodal_basis_functions[static_cast<Usize>(i * kLowOrderBasisFunctionNumber + j)]);
        }
      }
      Eigen::Matrix<Real, SimulationControl::kConservedVariableNumber, kLowOrderBasisFunctionNumber>
          initial_variable_basis_function_coefficient;
      for (Isize i = 0; i < volume_element_mesh.number_; i++) {
        raw_binary_ss.read(reinterpret_cast<char*>(initial_variable_basis_function_coefficient.data()),
                           SimulationControl::kConservedVariableNumber * kLowOrderBasisFunctionNumber * kRealSize);
        variable_basis_function_coefficient(i).noalias() =
            initial_variable_basis_function_coefficient * low_order_nodal_basis_function.transpose() *
            volume_element_mesh.nodal_basis_function_ * volume_element_mesh.nodal_least_squares_inverse_;
      }
    }
  }
};

template <typename VolumeElementTrait, typename SimulationControl>
inline void VolumeElementSolver<VolumeElementTrait, SimulationControl>::initializeVolumeElementSolver(
    const VolumeElementMesh<VolumeElementTrait>& volume_element_mesh) {
  this->number_ = volume_element_mesh.number_;
  this->static_number_ = volume_element_mesh.static_number_;
  this->rotate_number_ = volume_element_mesh.rotate_number_;
  // VolumeElementSolverBase
  this->variable_basis_function_coefficient_last_.resize(this->number_);
  this->variable_basis_function_coefficient_.resize(this->number_);
  this->variable_adjacency_quadrature_.resize(this->number_);
  this->variable_residual_.resize(this->number_);
  this->variable_rotation_velocity_coefficient_.resize(this->number_);
  if constexpr (IsNS<SimulationControl::kEquationModel>) {
    this->variable_gradient_basis_function_coefficient_.resize(this->number_);
  }
  // VolumeElementGradientSolver
  this->variable_volume_gradient_residual_.resize(this->number_);
  if constexpr (IsEuler<SimulationControl::kEquationModel>) {
    this->variable_volume_gradient_basis_function_coefficient_.resize(this->number_);
  } else if constexpr (IsNS<SimulationControl::kEquationModel>) {
    this->variable_gradient_adjacency_quadrature_.resize(this->number_);
    if constexpr (SimulationControl::kViscousFlux == ViscousFluxEnum::BR2) {
      this->variable_interface_gradient_basis_function_coefficient_.resize(this->number_);
    }
  }
  for (Isize i = 0; i < this->number_; i++) {
    this->variable_rotation_velocity_coefficient_(i).setZero();
  }
}

#ifdef SUBROSA_DG_GPU
template <typename VolumeElementTrait, typename SimulationControl>
inline void VolumeElementSolverDevice<VolumeElementTrait, SimulationControl>::transferVolumeElementSolverToDevice(
    const VolumeElementSolver<VolumeElementTrait, SimulationControl>& volume_element_solver) {
  this->number_ = volume_element_solver.number_;
  this->static_number_ = volume_element_solver.static_number_;
  this->rotate_number_ = volume_element_solver.rotate_number_;
  // VolumeElementSolverBase
  this->variable_basis_function_coefficient_last_.resize(this->number_);
  this->variable_basis_function_coefficient_.resize(this->number_);
  this->variable_adjacency_quadrature_.resize(this->number_);
  this->variable_residual_.resize(this->number_);
  this->variable_rotation_velocity_coefficient_.resize(this->number_);
  if constexpr (IsNS<SimulationControl::kEquationModel>) {
    this->variable_gradient_basis_function_coefficient_.resize(this->number_);
  }
  // VolumeElementGradientSolver
  if constexpr (IsNS<SimulationControl::kEquationModel>) {
    this->variable_volume_gradient_residual_.resize(this->number_);
    this->variable_gradient_adjacency_quadrature_.resize(this->number_);
    if constexpr (SimulationControl::kViscousFlux == ViscousFluxEnum::BR2) {
      this->variable_interface_gradient_basis_function_coefficient_.resize(this->number_);
    }
  }
  Utils::transferToDevice(volume_element_solver.variable_basis_function_coefficient_,
                          this->variable_basis_function_coefficient_);
  Utils::transferToDevice(volume_element_solver.variable_rotation_velocity_coefficient_,
                          this->variable_rotation_velocity_coefficient_);
}
#endif  // SUBROSA_DG_GPU

template <typename AdjacencyElementTrait, typename SimulationControl>
inline void AdjacencyElementSolver<AdjacencyElementTrait, SimulationControl>::initializeAdjacencyElementSolver(
    const AdjacencyElementMesh<AdjacencyElementTrait>& adjacency_element_mesh) {
  this->number_ = adjacency_element_mesh.number_;
  this->interior_number_ = adjacency_element_mesh.interior_number_;
  this->boundary_number_ = adjacency_element_mesh.boundary_number_;
  this->interface_number_ = adjacency_element_mesh.interface_number_;
  this->interior_static_number_ = adjacency_element_mesh.interior_static_number_;
  this->boundary_static_number_ = adjacency_element_mesh.boundary_static_number_;
  this->rotate_number_ = adjacency_element_mesh.rotate_number_;
  this->interior_rotate_number_ = adjacency_element_mesh.interior_rotate_number_;
  this->boundary_rotate_number_ = adjacency_element_mesh.boundary_rotate_number_;
  // AdjacencyElementInterfaceSolver
  this->interface_right_conserved_variable_.resize(2 * this->interface_number_);
  if constexpr (IsNS<SimulationControl::kEquationModel>) {
    this->interface_right_conserved_variable_gradient_.resize(2 * this->interface_number_);
  }
  this->boundary_dummy_right_computational_variable_.resize(this->boundary_number_);
}

#ifdef SUBROSA_DG_GPU
template <typename AdjacencyElementTrait, typename SimulationControl>
inline void
AdjacencyElementSolverDevice<AdjacencyElementTrait, SimulationControl>::transferAdjacencyElementSolverToDevice(
    const AdjacencyElementSolver<AdjacencyElementTrait, SimulationControl>& adjacency_element_solver) {
  this->number_ = adjacency_element_solver.number_;
  this->interior_number_ = adjacency_element_solver.interior_number_;
  this->boundary_number_ = adjacency_element_solver.boundary_number_;
  this->interface_number_ = adjacency_element_solver.interface_number_;
  this->interior_static_number_ = adjacency_element_solver.interior_static_number_;
  this->boundary_static_number_ = adjacency_element_solver.boundary_static_number_;
  this->rotate_number_ = adjacency_element_solver.rotate_number_;
  this->interior_rotate_number_ = adjacency_element_solver.interior_rotate_number_;
  this->boundary_rotate_number_ = adjacency_element_solver.boundary_rotate_number_;
  if (this->number_ == 0) {
    return;
  }
  // AdjacencyElementInterfaceSolver
  this->interface_right_conserved_variable_.resize(2 * this->interface_number_);
  if constexpr (IsNS<SimulationControl::kEquationModel>) {
    this->interface_right_conserved_variable_gradient_.resize(2 * this->interface_number_);
  }
  this->boundary_dummy_right_computational_variable_.resize(this->boundary_number_);
  if constexpr (SimulationControl::kBoundaryTime == BoundaryTimeEnum::Steady) {
    Utils::transferToDevice(adjacency_element_solver.boundary_dummy_right_computational_variable_,
                            this->boundary_dummy_right_computational_variable_);
  }
}
#endif  // SUBROSA_DG_GPU

template <typename SimulationControl>
inline void Solver<SimulationControl>::initializeSolver(const Mesh<SimulationControl>& mesh) {
  this->has_rotate_ = false;
  forEachVolumeElementType<SimulationControl>([&]<typename VolumeElementTrait>() -> void {
    VolumeElementSolver<VolumeElementTrait, SimulationControl>& volume_element_solver =
        this->*getVolumeElement<VolumeElementTrait>();
    const VolumeElementMesh<VolumeElementTrait>& volume_element_mesh =
        mesh.*Mesh<SimulationControl>::template getVolumeElement<VolumeElementTrait>();
    volume_element_solver.initializeVolumeElementSolver(volume_element_mesh);
    if (volume_element_solver.rotate_number_ > 0) {
      this->has_rotate_ = true;
    }
  });
  forEachAdjacencyElementType<SimulationControl>([&]<typename AdjacencyElementTrait>() -> void {
    AdjacencyElementSolver<AdjacencyElementTrait, SimulationControl>& adjacency_element_solver =
        this->*getAdjacencyElement<AdjacencyElementTrait>();
    const AdjacencyElementMesh<AdjacencyElementTrait>& adjacency_element_mesh =
        mesh.*Mesh<SimulationControl>::template getAdjacencyElement<AdjacencyElementTrait>();
    adjacency_element_solver.initializeAdjacencyElementSolver(adjacency_element_mesh);
    if (adjacency_element_solver.rotate_number_ > 0) {
      this->has_rotate_ = true;
    }
  });
}

template <typename SimulationControl>
inline void Solver<SimulationControl>::initializeBasisFunctionCoefficient(const Mesh<SimulationControl>& mesh) {
  this->raw_binary_ss_.seekg(2 * kRealSize, std::ios::beg);
  forEachVolumeElementType<SimulationControl>([&]<typename VolumeElementTrait>() -> void {
    VolumeElementSolver<VolumeElementTrait, SimulationControl>& volume_element_solver =
        this->*getVolumeElement<VolumeElementTrait>();
    const VolumeElementMesh<VolumeElementTrait>& volume_element_mesh =
        mesh.*Mesh<SimulationControl>::template getVolumeElement<VolumeElementTrait>();
    InitialCondition<SimulationControl>::getVariableBasisFunctionCoefficient(
        volume_element_mesh, volume_element_solver.variable_basis_function_coefficient_, this->raw_binary_ss_);
  });
}

#ifdef SUBROSA_DG_GPU
template <typename SimulationControl>
inline void SolverDevice<SimulationControl>::transferSolverToDevice(const Solver<SimulationControl>& solver) {
  Isize max_partial_count = 0;
  forEachVolumeElementType<SimulationControl>([&]<typename VolumeElementTrait>() -> void {
    VolumeElementSolverDevice<VolumeElementTrait, SimulationControl>& volume_element_solver_device =
        this->*getVolumeElement<VolumeElementTrait>();
    const VolumeElementSolver<VolumeElementTrait, SimulationControl>& volume_element_solver =
        solver.*Solver<SimulationControl>::template getVolumeElement<VolumeElementTrait>();
    volume_element_solver_device.transferVolumeElementSolverToDevice(volume_element_solver);
    // Up to three buckets (Static-Affine, Non-Affine, Rotate-Affine) each padded to kAoSoABlockSize.
    max_partial_count += (volume_element_solver.number_ + Device::kAoSoABlockSize - 1) / Device::kAoSoABlockSize + 2;
  });
  forEachAdjacencyElementType<SimulationControl>([&]<typename AdjacencyElementTrait>() -> void {
    AdjacencyElementSolverDevice<AdjacencyElementTrait, SimulationControl>& adjacency_element_solver_device =
        this->*getAdjacencyElement<AdjacencyElementTrait>();
    const AdjacencyElementSolver<AdjacencyElementTrait, SimulationControl>& adjacency_element_solver =
        solver.*Solver<SimulationControl>::template getAdjacencyElement<AdjacencyElementTrait>();
    adjacency_element_solver_device.transferAdjacencyElementSolverToDevice(adjacency_element_solver);
  });
  this->has_rotate_ = solver.has_rotate_;
  Utils::transferToDevice(solver.rotation_center_, this->rotation_center_);
  Utils::transferToDevice(solver.rotation_axis_, this->rotation_axis_);
  this->rotation_angular_velocity_ = solver.rotation_angular_velocity_;
  Utils::transferToDevice(solver.rotation_matrix_, this->rotation_matrix_);
  this->residual_.allocate();
  this->residual_partial_buffer_.resize(max_partial_count);
}
#endif  // SUBROSA_DG_GPU

}  // namespace SubrosaDG

#endif  // SUBROSA_DG_INITIAL_CONDITION_CPP_

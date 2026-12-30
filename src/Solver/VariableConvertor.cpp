/**
 * @file VariableConvertor.cpp
 * @brief The header file of SubrosaDG variable convertor.
 *
 * @author Yufei.Liu, Calm.Liu@outlook.com
 * @date 2023-11-06
 *
 * @version 0.1.0
 * @copyright Copyright (c) 2022 - 2027 by SubrosaDG developers. All rights reserved.
 * SubrosaDG is free software and is distributed under the MIT license.
 */

#ifndef SUBROSA_DG_VARIABLE_CONVERTOR_CPP_
#define SUBROSA_DG_VARIABLE_CONVERTOR_CPP_

#include <Eigen/Core>
#ifdef SUBROSA_DG_GPU
#include <sycl/sycl.hpp>
#endif  // SUBROSA_DG_GPU

#include "Mesh/ReadControl.cpp"
#include "Solver/PhysicalModel.cpp"
#include "Solver/SimulationControl.cpp"
#include "Solver/SolveControl.cpp"
#include "Utils/BasicDataType.cpp"
#include "Utils/Concept.cpp"
#include "Utils/Enum.cpp"
#include "Utils/MatrixDevice.cpp"
#include "Utils/WorkGroup.cpp"

namespace SubrosaDG {

template <typename SimulationControl>
struct VariableIndex {
  template <ConservedVariableEnum ConservedVariableType>
  static consteval int get() {
    if constexpr (ConservedVariableType == ConservedVariableEnum::Density) {
      return 0;
    } else if constexpr (ConservedVariableType == ConservedVariableEnum::Momentum ||
                         ConservedVariableType == ConservedVariableEnum::MomentumX) {
      return 1;
    } else if constexpr (ConservedVariableType == ConservedVariableEnum::MomentumY) {
      return 2;
    } else if constexpr (ConservedVariableType == ConservedVariableEnum::MomentumZ) {
      return 3;
    } else if constexpr ((IsCompressible<SimulationControl::kEquationModel> &&
                          ConservedVariableType == ConservedVariableEnum::DensityTotalEnergy) ||
                         (IsIncompressible<SimulationControl::kEquationModel> &&
                          ConservedVariableType == ConservedVariableEnum::DensityInternalEnergy)) {
      return SimulationControl::kDimension + 1;
    } else {
      static_assert(false, "Unsupported ConservedVariableEnum.");
    }
  }

  template <ComputationalVariableEnum ComputationalVariableType>
  static consteval int get() {
    if constexpr (ComputationalVariableType == ComputationalVariableEnum::Density) {
      return 0;
    } else if constexpr (ComputationalVariableType == ComputationalVariableEnum::Velocity ||
                         ComputationalVariableType == ComputationalVariableEnum::VelocityX) {
      return 1;
    } else if constexpr (ComputationalVariableType == ComputationalVariableEnum::VelocityY) {
      return 2;
    } else if constexpr (ComputationalVariableType == ComputationalVariableEnum::VelocityZ) {
      return 3;
    } else if constexpr (ComputationalVariableType == ComputationalVariableEnum::InternalEnergy) {
      return SimulationControl::kDimension + 1;
    } else if constexpr (ComputationalVariableType == ComputationalVariableEnum::Pressure) {
      return SimulationControl::kDimension + 2;
    } else {
      static_assert(false, "Unsupported ComputationalVariableEnum.");
    }
  }

  template <PrimitiveVariableEnum PrimitiveVariableType>
  static consteval int get() {
    if constexpr (IsEuler<SimulationControl::kEquationModel> || IsNS<SimulationControl::kEquationModel>) {
      if constexpr (PrimitiveVariableType == PrimitiveVariableEnum::Density) {
        return 0;
      } else if constexpr (PrimitiveVariableType == PrimitiveVariableEnum::Velocity ||
                           PrimitiveVariableType == PrimitiveVariableEnum::VelocityX) {
        return 1;
      } else if constexpr (PrimitiveVariableType == PrimitiveVariableEnum::VelocityY) {
        return 2;
      } else if constexpr (PrimitiveVariableType == PrimitiveVariableEnum::VelocityZ) {
        return 3;
      } else if constexpr (PrimitiveVariableType == PrimitiveVariableEnum::Temperature) {
        return SimulationControl::kDimension + 1;
      } else {
        static_assert(false, "Unsupported PrimitiveVariableEnum.");
      }
    } else {
      static_assert(false, "Unsupported EquationModelEnum.");
    }
  }

  template <VariableGradientEnum VariableGradientType>
  static consteval int get() {
    if constexpr (VariableGradientType == VariableGradientEnum::X) {
      return 0;
    } else if constexpr (VariableGradientType == VariableGradientEnum::Y) {
      return 1;
    } else if constexpr (VariableGradientType == VariableGradientEnum::Z) {
      return 2;
    } else {
      static_assert(false, "Unsupported VariableGradientEnum.");
    }
  }
};

template <typename SimulationControl>
struct Variable {
  template <auto VariableType, typename VectorType>
  [[nodiscard]] static decltype(auto) getScalar(VectorType&& variable) {
    constexpr int kVariableIndex = VariableIndex<SimulationControl>::template get<VariableType>();
    return variable(kVariableIndex);
  }

  template <auto VariableType, typename VectorType>
  [[nodiscard]] static decltype(auto) getVector(VectorType&& variable) {
    constexpr int kVariableIndex = VariableIndex<SimulationControl>::template get<VariableType>();
    return variable(Eigen::seqN(Eigen::fix<kVariableIndex>, Eigen::fix<SimulationControl::kDimension>));
  }

  static void convertConservedFromComputational(
      const Eigen::Vector<Real, SimulationControl::kComputationalVariableNumber>& computational_variable,
      Eigen::Vector<Real, SimulationControl::kConservedVariableNumber>& conserved_variable) {
    const Real density =
        Variable<SimulationControl>::template getScalar<ComputationalVariableEnum::Density>(computational_variable);
    Variable<SimulationControl>::template getScalar<ConservedVariableEnum::Density>(conserved_variable) = density;
    const Eigen::Ref<const Eigen::Vector<Real, SimulationControl::kDimension>> velocity =
        Variable<SimulationControl>::template getVector<ComputationalVariableEnum::Velocity>(computational_variable);
    Variable<SimulationControl>::template getVector<ConservedVariableEnum::Momentum>(conserved_variable) =
        density * velocity;
    const Real internal_energy =
        Variable<SimulationControl>::template getScalar<ComputationalVariableEnum::InternalEnergy>(
            computational_variable);
    if constexpr (IsCompressible<SimulationControl::kEquationModel>) {
      Variable<SimulationControl>::template getScalar<ConservedVariableEnum::DensityTotalEnergy>(conserved_variable) =
          density * (internal_energy + velocity.squaredNorm() / 2.0_r);
    } else if constexpr (IsIncompressible<SimulationControl::kEquationModel>) {
      Variable<SimulationControl>::template getScalar<ConservedVariableEnum::DensityInternalEnergy>(
          conserved_variable) = density * internal_energy;
    }
  }

  static void convertComputationalFromConserved(
      const Eigen::Vector<Real, SimulationControl::kConservedVariableNumber>& conserved_variable,
      Eigen::Vector<Real, SimulationControl::kComputationalVariableNumber>& computational_variable) {
    const Real density =
        Variable<SimulationControl>::template getScalar<ConservedVariableEnum::Density>(conserved_variable);
    const Real inverse_density = 1.0_r / density;
    Variable<SimulationControl>::template getScalar<ComputationalVariableEnum::Density>(computational_variable) =
        density;
    const Eigen::Vector<Real, SimulationControl::kDimension> velocity =
        Variable<SimulationControl>::template getVector<ConservedVariableEnum::Momentum>(conserved_variable) *
        inverse_density;
    Variable<SimulationControl>::template getVector<ComputationalVariableEnum::Velocity>(computational_variable) =
        velocity;
    Real internal_energy = 0.0_r;
    if constexpr (IsCompressible<SimulationControl::kEquationModel>) {
      internal_energy = Variable<SimulationControl>::template getScalar<ConservedVariableEnum::DensityTotalEnergy>(
                            conserved_variable) *
                            inverse_density -
                        velocity.squaredNorm() / 2.0_r;
    } else if constexpr (IsIncompressible<SimulationControl::kEquationModel>) {
      internal_energy = Variable<SimulationControl>::template getScalar<ConservedVariableEnum::DensityInternalEnergy>(
                            conserved_variable) *
                        inverse_density;
    }
    Variable<SimulationControl>::template getScalar<ComputationalVariableEnum::InternalEnergy>(computational_variable) =
        internal_energy;
    Variable<SimulationControl>::template getScalar<ComputationalVariableEnum::Pressure>(computational_variable) =
        PhysicalModel<SimulationControl, PhysicalModelData>::computePressureFromDensityInternalEnergy(density,
                                                                                                      internal_energy);
  }

  static void convertComputationalFromPrimitive(
      const Eigen::Vector<Real, SimulationControl::kPrimitiveVariableNumber>& primitive_variable,
      Eigen::Vector<Real, SimulationControl::kComputationalVariableNumber>& computational_variable) {
    const Real density =
        Variable<SimulationControl>::template getScalar<PrimitiveVariableEnum::Density>(primitive_variable);
    Variable<SimulationControl>::template getScalar<ComputationalVariableEnum::Density>(computational_variable) =
        density;
    Variable<SimulationControl>::template getVector<ComputationalVariableEnum::Velocity>(computational_variable) =
        Variable<SimulationControl>::template getVector<PrimitiveVariableEnum::Velocity>(primitive_variable);
    const Real internal_energy =
        PhysicalModel<SimulationControl, PhysicalModelData>::computeInternalEnergyFromTemperature(
            Variable<SimulationControl>::template getScalar<PrimitiveVariableEnum::Temperature>(primitive_variable));
    Variable<SimulationControl>::template getScalar<ComputationalVariableEnum::InternalEnergy>(computational_variable) =
        internal_energy;
    Variable<SimulationControl>::template getScalar<ComputationalVariableEnum::Pressure>(computational_variable) =
        PhysicalModel<SimulationControl, PhysicalModelData>::computePressureFromDensityInternalEnergy(density,
                                                                                                      internal_energy);
  }
};

#ifdef SUBROSA_DG_GPU
template <typename SimulationControl>
struct VariableDevice {
  template <auto VariableType, typename VectorType>
  [[nodiscard]] static decltype(auto) getScalar(VectorType&& variable) {
    constexpr int kVariableIndex = VariableIndex<SimulationControl>::template get<VariableType>();
    return variable(kVariableIndex);
  }

  template <auto VariableType, typename VectorType>
  [[nodiscard]] static decltype(auto) getVector(VectorType&& variable) {
    constexpr int kVariableIndex = VariableIndex<SimulationControl>::template get<VariableType>();
    return variable.slice(Device::Slice<SimulationControl::kDimension>::seqN(kVariableIndex));
  }

  static void convertConservedFromComputational(
      const Device::StaticVector<Real, SimulationControl::kComputationalVariableNumber>& computational_variable,
      Device::StaticVector<Real, SimulationControl::kConservedVariableNumber>& conserved_variable) {
    const Real density = VariableDevice<SimulationControl>::template getScalar<ComputationalVariableEnum::Density>(
        computational_variable);
    VariableDevice<SimulationControl>::template getScalar<ConservedVariableEnum::Density>(conserved_variable) = density;
    const Device::DenseVectorView<const Real, SimulationControl::kDimension> velocity =
        VariableDevice<SimulationControl>::template getVector<ComputationalVariableEnum::Velocity>(
            computational_variable);
    const Device::DenseVectorView<Real, SimulationControl::kDimension> momentum =
        VariableDevice<SimulationControl>::template getVector<ConservedVariableEnum::Momentum>(conserved_variable);
    for (Isize m = 0; m < SimulationControl::kDimension; m++) {
      momentum(m) = density * velocity(m);
    }
    const Real internal_energy =
        VariableDevice<SimulationControl>::template getScalar<ComputationalVariableEnum::InternalEnergy>(
            computational_variable);
    if constexpr (IsCompressible<SimulationControl::kEquationModel>) {
      VariableDevice<SimulationControl>::template getScalar<ConservedVariableEnum::DensityTotalEnergy>(
          conserved_variable) = density * (internal_energy + velocity.squaredNorm() / 2.0_r);
    } else if constexpr (IsIncompressible<SimulationControl::kEquationModel>) {
      VariableDevice<SimulationControl>::template getScalar<ConservedVariableEnum::DensityInternalEnergy>(
          conserved_variable) = density * internal_energy;
    }
  }

  static void convertComputationalFromConserved(
      const Device::StaticVector<Real, SimulationControl::kConservedVariableNumber>& conserved_variable,
      Device::StaticVector<Real, SimulationControl::kComputationalVariableNumber>& computational_variable) {
    const Real density =
        VariableDevice<SimulationControl>::template getScalar<ConservedVariableEnum::Density>(conserved_variable);
    const Real inverse_density = 1.0_r / density;
    VariableDevice<SimulationControl>::template getScalar<ComputationalVariableEnum::Density>(computational_variable) =
        density;
    const Device::DenseVectorView<const Real, SimulationControl::kDimension> momentum =
        VariableDevice<SimulationControl>::template getVector<ConservedVariableEnum::Momentum>(conserved_variable);
    const Device::DenseVectorView<Real, SimulationControl::kDimension> velocity =
        VariableDevice<SimulationControl>::template getVector<ComputationalVariableEnum::Velocity>(
            computational_variable);
    for (Isize m = 0; m < SimulationControl::kDimension; m++) {
      velocity(m) = momentum(m) * inverse_density;
    }
    Real internal_energy = 0.0_r;
    if constexpr (IsCompressible<SimulationControl::kEquationModel>) {
      internal_energy =
          VariableDevice<SimulationControl>::template getScalar<ConservedVariableEnum::DensityTotalEnergy>(
              conserved_variable) *
              inverse_density -
          velocity.squaredNorm() / 2.0_r;
    } else if constexpr (IsIncompressible<SimulationControl::kEquationModel>) {
      internal_energy =
          VariableDevice<SimulationControl>::template getScalar<ConservedVariableEnum::DensityInternalEnergy>(
              conserved_variable) *
          inverse_density;
    }
    VariableDevice<SimulationControl>::template getScalar<ComputationalVariableEnum::InternalEnergy>(
        computational_variable) = internal_energy;
    VariableDevice<SimulationControl>::template getScalar<ComputationalVariableEnum::Pressure>(computational_variable) =
        PhysicalModel<SimulationControl, PhysicalModelData>::computePressureFromDensityInternalEnergy(density,
                                                                                                      internal_energy);
  }

  static void convertComputationalFromPrimitive(
      const Device::StaticVector<Real, SimulationControl::kPrimitiveVariableNumber>& primitive_variable,
      Device::StaticVector<Real, SimulationControl::kComputationalVariableNumber>& computational_variable) {
    const Real density =
        VariableDevice<SimulationControl>::template getScalar<PrimitiveVariableEnum::Density>(primitive_variable);
    VariableDevice<SimulationControl>::template getScalar<ComputationalVariableEnum::Density>(computational_variable) =
        density;
    const Device::DenseVectorView<const Real, SimulationControl::kDimension> velocity =
        VariableDevice<SimulationControl>::template getVector<PrimitiveVariableEnum::Velocity>(primitive_variable);
    const Device::DenseVectorView<Real, SimulationControl::kDimension> computational_velocity =
        VariableDevice<SimulationControl>::template getVector<ComputationalVariableEnum::Velocity>(
            computational_variable);
    for (Isize m = 0; m < SimulationControl::kDimension; m++) {
      computational_velocity(m) = velocity(m);
    }
    const Real internal_energy =
        PhysicalModel<SimulationControl, PhysicalModelData>::computeInternalEnergyFromTemperature(
            VariableDevice<SimulationControl>::template getScalar<PrimitiveVariableEnum::Temperature>(
                primitive_variable));
    VariableDevice<SimulationControl>::template getScalar<ComputationalVariableEnum::InternalEnergy>(
        computational_variable) = internal_energy;
    VariableDevice<SimulationControl>::template getScalar<ComputationalVariableEnum::Pressure>(computational_variable) =
        PhysicalModel<SimulationControl, PhysicalModelData>::computePressureFromDensityInternalEnergy(density,
                                                                                                      internal_energy);
  }
};
#endif  // SUBROSA_DG_GPU

template <typename VolumeElementTrait, typename SimulationControl>
struct VolumeElementVariable {
  static void get(const VolumeElementMesh<VolumeElementTrait>& volume_element_mesh,
                  const VolumeElementSolver<VolumeElementTrait, SimulationControl>& volume_element_solver,
                  Eigen::Vector<Real, SimulationControl::kConservedVariableNumber>& quadrature_node_conserved_variable,
                  const Isize element_index, const Isize quadrature_sequence) {
    quadrature_node_conserved_variable.noalias() =
        volume_element_solver.variable_basis_function_coefficient_(element_index) *
        volume_element_mesh.nodal_basis_function_.row(quadrature_sequence).transpose();
  }

  static void getRotationVelocity(
      const VolumeElementMesh<VolumeElementTrait>& volume_element_mesh,
      const VolumeElementSolver<VolumeElementTrait, SimulationControl>& volume_element_solver,
      Eigen::Vector<Real, SimulationControl::kDimension>& quadrature_node_rotation_velocity, const Isize element_index,
      const Isize quadrature_sequence) {
    quadrature_node_rotation_velocity.noalias() =
        volume_element_solver.variable_rotation_velocity_coefficient_(element_index) *
        volume_element_mesh.nodal_basis_function_.row(quadrature_sequence).transpose();
  }
};

#ifdef SUBROSA_DG_GPU
template <typename VolumeElementTrait, typename SimulationControl>
struct VolumeElementVariableDevice {
  static void get(
      const Device::DenseMatrixView<const Real, VolumeElementTrait::kQuadratureNumber,
                                    VolumeElementTrait::kBasisFunctionNumber>
          nodal_basis_function,
      const Device::ArrayView<const Real, SimulationControl::kConservedVariableNumber,
                              VolumeElementTrait::kBasisFunctionNumber>
          variable_basis_function_coefficient_array,
      Device::StaticVector<Real, SimulationControl::kConservedVariableNumber>& quadrature_node_conserved_variable,
      const Isize element_index, const Isize quadrature_sequence) {
    const Device::MatrixView<const Real, SimulationControl::kConservedVariableNumber,
                             VolumeElementTrait::kBasisFunctionNumber>
        variable_basis_function_coefficient = variable_basis_function_coefficient_array.view(element_index);
    quadrature_node_conserved_variable.setZero();
    // Prevent aggressive full unrolling on moderate N_p (e.g., P3 Tet N_p=20) under compile-time BlockedSoA strides.
#pragma clang loop unroll(disable)
    for (Isize n = 0; n < VolumeElementTrait::kBasisFunctionNumber; n++) {
      const Real basis_value = nodal_basis_function(quadrature_sequence, n);
#pragma unroll
      for (Isize m = 0; m < SimulationControl::kConservedVariableNumber; m++) {
        quadrature_node_conserved_variable(m) += variable_basis_function_coefficient(m, n) * basis_value;
      }
    }
  }

  static void getRotationVelocity(
      const Device::DenseMatrixView<const Real, VolumeElementTrait::kQuadratureNumber,
                                    VolumeElementTrait::kBasisFunctionNumber>
          nodal_basis_function,
      const Device::ArrayView<const Real, SimulationControl::kDimension, VolumeElementTrait::kAllNodeNumber>
          variable_rotation_velocity_coefficient_array,
      Device::StaticVector<Real, SimulationControl::kDimension>& quadrature_node_rotation_velocity,
      const Isize element_index, const Isize quadrature_sequence) {
    const Device::MatrixView<const Real, SimulationControl::kDimension, VolumeElementTrait::kAllNodeNumber>
        variable_rotation_velocity_coefficient = variable_rotation_velocity_coefficient_array.view(element_index);
    quadrature_node_rotation_velocity.setZero();
#pragma clang loop unroll(disable)
    for (Isize n = 0; n < VolumeElementTrait::kBasisFunctionNumber; n++) {
      const Real basis_value = nodal_basis_function(quadrature_sequence, n);
#pragma unroll
      for (Isize m = 0; m < SimulationControl::kDimension; m++) {
        quadrature_node_rotation_velocity(m) += variable_rotation_velocity_coefficient(m, n) * basis_value;
      }
    }
  }
};
#endif  // SUBROSA_DG_GPU

template <typename AdjacencyElementTrait, typename VolumeElementTrait, int RowCount>
inline void interpolateVolumeFaceNodes(
    const VolumeElementMesh<VolumeElementTrait>& volume_element_mesh,
    const Eigen::Matrix<Real, RowCount, VolumeElementTrait::kBasisFunctionNumber>& volume_coefficient,
    Eigen::Matrix<Real, RowCount, AdjacencyElementTrait::kQuadratureNumber>& quadrature_variable,
    const Isize adjacency_sequence_in_parent) {
  const Eigen::Map<const Eigen::Vector<Isize, AdjacencyElementTrait::kBasisFunctionNumber>> node_index(
      VolumeElementTrait::kPerAdjacencyNodeIndex.data() +
      VolumeElementTrait::kAdjacencyNodeSequence[static_cast<Usize>(adjacency_sequence_in_parent)]);
  const Eigen::Map<
      const Eigen::Matrix<Real, AdjacencyElementTrait::kQuadratureNumber, AdjacencyElementTrait::kBasisFunctionNumber>>
      nodal_adjacency_basis_function(
          volume_element_mesh.nodal_adjacency_basis_function_.data() +
          VolumeElementTrait::kAdjacencyBasisValueSequence[static_cast<Usize>(adjacency_sequence_in_parent)]);
  const Eigen::Matrix<Real, RowCount, AdjacencyElementTrait::kBasisFunctionNumber> face_coefficient =
      volume_coefficient(Eigen::placeholders::all, node_index);
  quadrature_variable.noalias() = face_coefficient * nodal_adjacency_basis_function.transpose();
}

template <typename AdjacencyElementTrait, typename SimulationControl>
struct AdjacencyElementVariable {
  static void get(const Mesh<SimulationControl>& mesh, const Solver<SimulationControl>& solver,
                  Eigen::Matrix<Real, SimulationControl::kConservedVariableNumber,
                                AdjacencyElementTrait::kQuadratureNumber>& conserved_variable,
                  const AdjacencyParent& parent) {
    dispatchAdjacencyParentVolumeElement<AdjacencyElementTrait, SimulationControl>(
        parent.gmsh_type_, [&]<typename VolumeElementTrait>() -> void {
          const VolumeElementMesh<VolumeElementTrait>& volume_element_mesh =
              mesh.*Mesh<SimulationControl>::template getVolumeElement<VolumeElementTrait>();
          const VolumeElementSolver<VolumeElementTrait, SimulationControl>& volume_element_solver =
              solver.*Solver<SimulationControl>::template getVolumeElement<VolumeElementTrait>();
          interpolateVolumeFaceNodes<AdjacencyElementTrait, VolumeElementTrait>(
              volume_element_mesh, volume_element_solver.variable_basis_function_coefficient_(parent.index_),
              conserved_variable, parent.adjacency_sequence_);
        });
  }

  static void getRotationVelocity(
      const Mesh<SimulationControl>& mesh, const Solver<SimulationControl>& solver,
      Eigen::Matrix<Real, SimulationControl::kDimension, AdjacencyElementTrait::kQuadratureNumber>& rotation_velocity,
      const AdjacencyParent& parent) {
    dispatchAdjacencyParentVolumeElement<AdjacencyElementTrait, SimulationControl>(
        parent.gmsh_type_, [&]<typename VolumeElementTrait>() -> void {
          const VolumeElementMesh<VolumeElementTrait>& volume_element_mesh =
              mesh.*Mesh<SimulationControl>::template getVolumeElement<VolumeElementTrait>();
          const VolumeElementSolver<VolumeElementTrait, SimulationControl>& volume_element_solver =
              solver.*Solver<SimulationControl>::template getVolumeElement<VolumeElementTrait>();
          interpolateVolumeFaceNodes<AdjacencyElementTrait, VolumeElementTrait>(
              volume_element_mesh, volume_element_solver.variable_rotation_velocity_coefficient_(parent.index_),
              rotation_velocity, parent.adjacency_sequence_);
        });
  }
};

#ifdef SUBROSA_DG_GPU
template <typename AdjacencyElementTrait, typename VolumeElementTrait, int RowCount, int ColCount, int ElementBlock,
          int ThreadPerElement>
inline void loadVolumeFaceNodesToShared(
    const Device::MatrixView<const Real, RowCount, ColCount> volume_coefficient,
    const Device::ElementWorkItem<ElementBlock, ThreadPerElement>& work_item, const Isize adjacency_sequence_in_parent,
    Device::SharedMatrix<Real, RowCount, AdjacencyElementTrait::kBasisFunctionNumber, ElementBlock>&
        shared_coefficient) {
  const Isize node_offset =
      VolumeElementTrait::kAdjacencyNodeSequence[static_cast<Usize>(adjacency_sequence_in_parent)];
  constexpr Isize kTotalCount = RowCount * AdjacencyElementTrait::kBasisFunctionNumber;
  for (Isize index = work_item.local_thread_; index < kTotalCount; index += ThreadPerElement) {
    const Isize component = index / AdjacencyElementTrait::kBasisFunctionNumber;
    const Isize face_node = index % AdjacencyElementTrait::kBasisFunctionNumber;
    const Isize volume_node = VolumeElementTrait::kPerAdjacencyNodeIndex[static_cast<Usize>(node_offset + face_node)];
    shared_coefficient(component, face_node) = volume_coefficient(component, volume_node);
  }
}

template <typename AdjacencyElementTrait, typename VolumeElementTrait, int RowCount, int ElementBlock>
inline void interpolateFaceFromShared(
    const Device::DenseVectorView<const Real, VolumeElementTrait::kAllAdjacencyBasisValueNumber>
        nodal_adjacency_basis_function,
    const Device::SharedMatrix<Real, RowCount, AdjacencyElementTrait::kBasisFunctionNumber, ElementBlock>&
        shared_coefficient,
    Device::StaticVector<Real, RowCount>& quadrature_node_variable, const Isize adjacency_sequence_in_parent,
    const Isize quadrature_sequence) {
  const Isize value_offset =
      VolumeElementTrait::kAdjacencyBasisValueSequence[static_cast<Usize>(adjacency_sequence_in_parent)] +
      quadrature_sequence;
#pragma unroll
  for (Isize component = 0; component < RowCount; component++) {
    quadrature_node_variable(component) = 0.0_r;
  }
  for (Isize face_node = 0; face_node < AdjacencyElementTrait::kBasisFunctionNumber; face_node++) {
    const Real basis_value =
        nodal_adjacency_basis_function(value_offset + face_node * AdjacencyElementTrait::kQuadratureNumber);
#pragma unroll
    for (Isize component = 0; component < RowCount; component++) {
      quadrature_node_variable(component) += shared_coefficient(component, face_node) * basis_value;
    }
  }
}

template <typename AdjacencyElementTrait, typename SimulationControl>
struct AdjacencyElementVariableDevice {
  template <int ElementBlock, int ThreadPerElement>
  static void loadToShared(
      const AdjacencyFluxParentPackDevice<AdjacencyElementTrait, SimulationControl>& parent_pack,
      const Device::ElementWorkItem<ElementBlock, ThreadPerElement>& work_item, const AdjacencyParent& parent,
      Device::SharedMatrix<Real, SimulationControl::kConservedVariableNumber,
                           AdjacencyElementTrait::kBasisFunctionNumber, ElementBlock>& shared_conserved) {
    parent_pack.dispatch(
        parent.gmsh_type_,
        [&]<typename VolumeElementTrait>(
            const AdjacencyFluxParentViewDevice<VolumeElementTrait, SimulationControl>& parent_view) -> void {
          const Device::MatrixView<const Real, SimulationControl::kConservedVariableNumber,
                                   VolumeElementTrait::kBasisFunctionNumber>
              variable_basis_function_coefficient =
                  parent_view.variable_basis_function_coefficient_.view(parent.index_);
          loadVolumeFaceNodesToShared<AdjacencyElementTrait, VolumeElementTrait>(
              variable_basis_function_coefficient, work_item, parent.adjacency_sequence_, shared_conserved);
        });
  }

  template <int ElementBlock>
  static void interpolateFromShared(
      const AdjacencyFluxParentPackDevice<AdjacencyElementTrait, SimulationControl>& parent_pack,
      const Device::SharedMatrix<Real, SimulationControl::kConservedVariableNumber,
                                 AdjacencyElementTrait::kBasisFunctionNumber, ElementBlock>& shared_conserved,
      Device::StaticVector<Real, SimulationControl::kConservedVariableNumber>& quadrature_node_conserved_variable,
      const AdjacencyParent& parent, const Isize quadrature_sequence) {
    parent_pack.dispatch(
        parent.gmsh_type_,
        [&]<typename VolumeElementTrait>(
            const AdjacencyFluxParentViewDevice<VolumeElementTrait, SimulationControl>& parent_view) -> void {
          interpolateFaceFromShared<AdjacencyElementTrait, VolumeElementTrait>(
              parent_view.nodal_adjacency_basis_function_, shared_conserved, quadrature_node_conserved_variable,
              parent.adjacency_sequence_, quadrature_sequence);
        });
  }

  template <int ElementBlock, int ThreadPerElement>
  static void loadRotationVelocityToShared(
      const AdjacencyFluxParentPackDevice<AdjacencyElementTrait, SimulationControl>& parent_pack,
      const Device::ElementWorkItem<ElementBlock, ThreadPerElement>& work_item, const AdjacencyParent& parent,
      Device::SharedMatrix<Real, SimulationControl::kDimension, AdjacencyElementTrait::kBasisFunctionNumber,
                           ElementBlock>& shared_velocity) {
    parent_pack.dispatch(
        parent.gmsh_type_,
        [&]<typename VolumeElementTrait>(
            const AdjacencyFluxParentViewDevice<VolumeElementTrait, SimulationControl>& parent_view) -> void {
          const Device::MatrixView<const Real, SimulationControl::kDimension, VolumeElementTrait::kAllNodeNumber>
              variable_rotation_velocity_coefficient =
                  parent_view.variable_rotation_velocity_coefficient_.view(parent.index_);
          loadVolumeFaceNodesToShared<AdjacencyElementTrait, VolumeElementTrait>(
              variable_rotation_velocity_coefficient, work_item, parent.adjacency_sequence_, shared_velocity);
        });
  }

  template <int ElementBlock>
  static void interpolateRotationVelocityFromShared(
      const AdjacencyFluxParentPackDevice<AdjacencyElementTrait, SimulationControl>& parent_pack,
      const Device::SharedMatrix<Real, SimulationControl::kDimension, AdjacencyElementTrait::kBasisFunctionNumber,
                                 ElementBlock>& shared_velocity,
      Device::StaticVector<Real, SimulationControl::kDimension>& quadrature_node_rotation_velocity,
      const AdjacencyParent& parent, const Isize quadrature_sequence) {
    parent_pack.dispatch(
        parent.gmsh_type_,
        [&]<typename VolumeElementTrait>(
            const AdjacencyFluxParentViewDevice<VolumeElementTrait, SimulationControl>& parent_view) -> void {
          interpolateFaceFromShared<AdjacencyElementTrait, VolumeElementTrait>(
              parent_view.nodal_adjacency_basis_function_, shared_velocity, quadrature_node_rotation_velocity,
              parent.adjacency_sequence_, quadrature_sequence);
        });
  }

  // Callers must insert a work-group barrier before reusing shared_buffer for another load.
  template <int ElementBlock, int ThreadPerElement>
  static void loadAndInterpolate(
      const AdjacencyFluxParentPackDevice<AdjacencyElementTrait, SimulationControl>& parent_pack,
      const Device::ElementWorkItem<ElementBlock, ThreadPerElement>& work_item,
      const sycl::local_accessor<Real, 1>& shared_buffer,
      Device::StaticVector<Real, SimulationControl::kConservedVariableNumber>& quadrature_node_conserved_variable,
      const AdjacencyParent& parent, const Isize quadrature_sequence, const bool valid_quadrature) {
    Device::SharedMatrix<Real, SimulationControl::kConservedVariableNumber, AdjacencyElementTrait::kBasisFunctionNumber,
                         ElementBlock>
        shared_conserved{shared_buffer, work_item.local_element_};
    if (work_item.isValid()) {
      loadToShared(parent_pack, work_item, parent, shared_conserved);
    }
    work_item.barrier();
    if (valid_quadrature) {
      interpolateFromShared(parent_pack, shared_conserved, quadrature_node_conserved_variable, parent,
                            quadrature_sequence);
    }
  }

  template <int ElementBlock, int ThreadPerElement>
  static void loadAndInterpolateRotationVelocity(
      const AdjacencyFluxParentPackDevice<AdjacencyElementTrait, SimulationControl>& parent_pack,
      const Device::ElementWorkItem<ElementBlock, ThreadPerElement>& work_item,
      const sycl::local_accessor<Real, 1>& shared_buffer,
      Device::StaticVector<Real, SimulationControl::kDimension>& quadrature_node_rotation_velocity,
      const AdjacencyParent& parent, const Isize quadrature_sequence, const bool valid_quadrature) {
    Device::SharedMatrix<Real, SimulationControl::kDimension, AdjacencyElementTrait::kBasisFunctionNumber, ElementBlock>
        shared_velocity{shared_buffer, work_item.local_element_};
    if (work_item.isValid()) {
      loadRotationVelocityToShared(parent_pack, work_item, parent, shared_velocity);
    }
    work_item.barrier();
    if (valid_quadrature) {
      interpolateRotationVelocityFromShared(parent_pack, shared_velocity, quadrature_node_rotation_velocity, parent,
                                            quadrature_sequence);
    }
  }
};
#endif  // SUBROSA_DG_GPU

template <typename SimulationControl>
struct VariableGradient {
  template <auto VariableType, VariableGradientEnum VariableGradientType, typename VectorType>
  [[nodiscard]] static decltype(auto) getScalar(VectorType&& variable_gradient) {
    constexpr int kVariableIndex = VariableIndex<SimulationControl>::template get<VariableType>();
    return variable_gradient(kVariableIndex * SimulationControl::kDimension +
                             VariableIndex<SimulationControl>::template get<VariableGradientType>());
  }

  template <auto VariableType, typename VectorType>
  [[nodiscard]] static decltype(auto) getScalarGradient(VectorType&& variable_gradient) {
    constexpr int kVariableIndex = VariableIndex<SimulationControl>::template get<VariableType>();
    return variable_gradient(Eigen::seqN(Eigen::fix<kVariableIndex * SimulationControl::kDimension>,
                                         Eigen::fix<SimulationControl::kDimension>));
  }

  template <auto VariableType, typename VectorType>
  [[nodiscard]] static decltype(auto) getVectorGradient(VectorType&& variable_gradient) {
    constexpr int kVariableIndex = VariableIndex<SimulationControl>::template get<VariableType>();
    return variable_gradient(Eigen::seqN(Eigen::fix<kVariableIndex * SimulationControl::kDimension>,
                                         Eigen::fix<SimulationControl::kDimension * SimulationControl::kDimension>))
        .reshaped(SimulationControl::kDimension, SimulationControl::kDimension);
  }

  static void convertPrimitiveFromConserved(
      const Eigen::Vector<Real, SimulationControl::kComputationalVariableNumber>& computational_variable,
      const Eigen::Vector<Real, SimulationControl::kConservedVariableNumber * SimulationControl::kDimension>&
          conserved_variable_gradient,
      Eigen::Vector<Real, SimulationControl::kPrimitiveVariableNumber * SimulationControl::kDimension>&
          primitive_variable_gradient) {
    const Real density =
        Variable<SimulationControl>::template getScalar<ComputationalVariableEnum::Density>(computational_variable);
    const Real inverse_density = 1.0_r / density;
    const Eigen::Ref<const Eigen::Vector<Real, SimulationControl::kDimension>> density_gradient =
        VariableGradient<SimulationControl>::template getScalarGradient<ConservedVariableEnum::Density>(
            conserved_variable_gradient);
    VariableGradient<SimulationControl>::template getScalarGradient<PrimitiveVariableEnum::Density>(
        primitive_variable_gradient) = density_gradient;
    const Eigen::Ref<const Eigen::Vector<Real, SimulationControl::kDimension>> velocity =
        Variable<SimulationControl>::template getVector<ComputationalVariableEnum::Velocity>(computational_variable);
    const Eigen::Matrix<Real, SimulationControl::kDimension, SimulationControl::kDimension> velocity_gradient =
        (VariableGradient<SimulationControl>::template getVectorGradient<ConservedVariableEnum::Momentum>(
             conserved_variable_gradient) -
         density_gradient * velocity.transpose()) *
        inverse_density;
    VariableGradient<SimulationControl>::template getVectorGradient<PrimitiveVariableEnum::Velocity>(
        primitive_variable_gradient) = velocity_gradient;
    const Real internal_energy =
        Variable<SimulationControl>::template getScalar<ComputationalVariableEnum::InternalEnergy>(
            computational_variable);
    Eigen::Vector<Real, SimulationControl::kDimension> internal_energy_gradient;
    if constexpr (IsCompressible<SimulationControl::kEquationModel>) {
      const Real total_energy = internal_energy + velocity.squaredNorm() / 2.0_r;
      internal_energy_gradient =
          (VariableGradient<SimulationControl>::template getScalarGradient<ConservedVariableEnum::DensityTotalEnergy>(
               conserved_variable_gradient) -
           density_gradient * total_energy) *
              inverse_density -
          velocity_gradient * velocity;
    } else if constexpr (IsIncompressible<SimulationControl::kEquationModel>) {
      internal_energy_gradient = (VariableGradient<SimulationControl>::template getScalarGradient<
                                      ConservedVariableEnum::DensityInternalEnergy>(conserved_variable_gradient) -
                                  density_gradient * internal_energy) *
                                 inverse_density;
    }
    Eigen::Vector<Real, SimulationControl::kDimension> temperature_gradient;
    for (Isize m = 0; m < SimulationControl::kDimension; m++) {
      temperature_gradient(m) =
          PhysicalModel<SimulationControl, PhysicalModelData>::computeTemperatureFromInternalEnergy(
              internal_energy_gradient(m));
    }
    VariableGradient<SimulationControl>::template getScalarGradient<PrimitiveVariableEnum::Temperature>(
        primitive_variable_gradient) = temperature_gradient;
  }
};

#ifdef SUBROSA_DG_GPU
template <typename SimulationControl>
struct VariableGradientDevice {
  template <auto VariableType, VariableGradientEnum VariableGradientType, typename VectorType>
  [[nodiscard]] static decltype(auto) getScalar(VectorType&& variable_gradient) {
    constexpr int kVariableIndex = VariableIndex<SimulationControl>::template get<VariableType>();
    return variable_gradient(kVariableIndex * SimulationControl::kDimension +
                             VariableIndex<SimulationControl>::template get<VariableGradientType>());
  }

  template <auto VariableType, typename VectorType>
  [[nodiscard]] static decltype(auto) getScalarGradient(VectorType&& variable_gradient) {
    constexpr int kVariableIndex = VariableIndex<SimulationControl>::template get<VariableType>();
    return variable_gradient.slice(
        Device::Slice<SimulationControl::kDimension>::seqN(kVariableIndex * SimulationControl::kDimension));
  }

  template <auto VariableType, typename VectorType>
  [[nodiscard]] static decltype(auto) getVectorGradient(VectorType&& variable_gradient) {
    constexpr int kVariableIndex = VariableIndex<SimulationControl>::template get<VariableType>();
    return variable_gradient
        .slice(Device::Slice<SimulationControl::kDimension * SimulationControl::kDimension>::seqN(
            kVariableIndex * SimulationControl::kDimension))
        .template reshaped<SimulationControl::kDimension, SimulationControl::kDimension>();
  }

  static void convertPrimitiveFromConserved(
      const Device::StaticVector<Real, SimulationControl::kComputationalVariableNumber>& computational_variable,
      const Device::StaticVector<Real, SimulationControl::kConservedVariableNumber * SimulationControl::kDimension>&
          conserved_variable_gradient,
      Device::StaticVector<Real, SimulationControl::kPrimitiveVariableNumber * SimulationControl::kDimension>&
          primitive_variable_gradient) {
    const Real density = VariableDevice<SimulationControl>::template getScalar<ComputationalVariableEnum::Density>(
        computational_variable);
    const Real inverse_density = 1.0_r / density;
    const Device::DenseVectorView<const Real, SimulationControl::kDimension> density_gradient =
        VariableGradientDevice<SimulationControl>::template getScalarGradient<ConservedVariableEnum::Density>(
            conserved_variable_gradient);
    const Device::DenseVectorView<Real, SimulationControl::kDimension> primitive_density_gradient =
        VariableGradientDevice<SimulationControl>::template getScalarGradient<PrimitiveVariableEnum::Density>(
            primitive_variable_gradient);
    for (Isize m = 0; m < SimulationControl::kDimension; m++) {
      primitive_density_gradient(m) = density_gradient(m);
    }
    const Device::DenseVectorView<const Real, SimulationControl::kDimension> velocity =
        VariableDevice<SimulationControl>::template getVector<ComputationalVariableEnum::Velocity>(
            computational_variable);
    const Device::DenseMatrixView<const Real, SimulationControl::kDimension, SimulationControl::kDimension>
        momentum_gradient =
            VariableGradientDevice<SimulationControl>::template getVectorGradient<ConservedVariableEnum::Momentum>(
                conserved_variable_gradient);
    const Device::DenseMatrixView<Real, SimulationControl::kDimension, SimulationControl::kDimension>
        velocity_gradient =
            VariableGradientDevice<SimulationControl>::template getVectorGradient<PrimitiveVariableEnum::Velocity>(
                primitive_variable_gradient);
    for (Isize m = 0; m < SimulationControl::kDimension; m++) {
      for (Isize n = 0; n < SimulationControl::kDimension; n++) {
        velocity_gradient(m, n) = (momentum_gradient(m, n) - density_gradient(m) * velocity(n)) * inverse_density;
      }
    }
    const Real internal_energy =
        VariableDevice<SimulationControl>::template getScalar<ComputationalVariableEnum::InternalEnergy>(
            computational_variable);
    const Device::DenseVectorView<Real, SimulationControl::kDimension> temperature_gradient =
        VariableGradientDevice<SimulationControl>::template getScalarGradient<PrimitiveVariableEnum::Temperature>(
            primitive_variable_gradient);
    if constexpr (IsCompressible<SimulationControl::kEquationModel>) {
      const Real total_energy = internal_energy + velocity.squaredNorm() / 2.0_r;
      const Device::DenseVectorView<const Real, SimulationControl::kDimension> density_total_energy_gradient =
          VariableGradientDevice<SimulationControl>::template getScalarGradient<
              ConservedVariableEnum::DensityTotalEnergy>(conserved_variable_gradient);
      for (Isize m = 0; m < SimulationControl::kDimension; m++) {
        Real velocity_gradient_dot_velocity = 0.0_r;
        for (Isize n = 0; n < SimulationControl::kDimension; n++) {
          velocity_gradient_dot_velocity += velocity_gradient(m, n) * velocity(n);
        }
        temperature_gradient(m) =
            PhysicalModel<SimulationControl, PhysicalModelData>::computeTemperatureFromInternalEnergy(
                (density_total_energy_gradient(m) - density_gradient(m) * total_energy) * inverse_density -
                velocity_gradient_dot_velocity);
      }
    } else if constexpr (IsIncompressible<SimulationControl::kEquationModel>) {
      const Device::DenseVectorView<const Real, SimulationControl::kDimension> density_internal_energy_gradient =
          VariableGradientDevice<SimulationControl>::template getScalarGradient<
              ConservedVariableEnum::DensityInternalEnergy>(conserved_variable_gradient);
      for (Isize m = 0; m < SimulationControl::kDimension; m++) {
        const Real internal_energy_gradient =
            (density_internal_energy_gradient(m) - density_gradient(m) * internal_energy) * inverse_density;
        temperature_gradient(m) =
            PhysicalModel<SimulationControl, PhysicalModelData>::computeTemperatureFromInternalEnergy(
                internal_energy_gradient);
      }
    }
  }
};
#endif  // SUBROSA_DG_GPU

template <typename VolumeElementTrait, typename SimulationControl>
struct VolumeElementVariableGradient {
  template <ViscousFluxEnum ViscousFluxType>
  static void get(const VolumeElementMesh<VolumeElementTrait>& volume_element_mesh,
                  const VolumeElementSolver<VolumeElementTrait, SimulationControl>& volume_element_solver,
                  Eigen::Vector<Real, SimulationControl::kConservedVariableNumber * SimulationControl::kDimension>&
                      quadrature_node_conserved_variable_gradient,
                  const Isize element_index, const Isize quadrature_sequence) {
    if constexpr (ViscousFluxType == ViscousFluxEnum::None) {
      quadrature_node_conserved_variable_gradient.noalias() =
          volume_element_solver.variable_volume_gradient_basis_function_coefficient_(element_index) *
          volume_element_mesh.nodal_basis_function_.row(quadrature_sequence).transpose();
    } else {
      quadrature_node_conserved_variable_gradient.noalias() =
          volume_element_solver.variable_gradient_basis_function_coefficient_(element_index) *
          volume_element_mesh.nodal_basis_function_.row(quadrature_sequence).transpose();
    }
  }
};

#ifdef SUBROSA_DG_GPU
template <typename VolumeElementTrait, typename SimulationControl>
struct VolumeElementVariableGradientDevice {
  static void get(
      const Device::DenseMatrixView<const Real, VolumeElementTrait::kQuadratureNumber,
                                    VolumeElementTrait::kBasisFunctionNumber>
          nodal_basis_function,
      const Device::ArrayView<const Real, SimulationControl::kConservedVariableNumber * SimulationControl::kDimension,
                              VolumeElementTrait::kBasisFunctionNumber>
          variable_gradient_basis_function_coefficient_array,
      Device::StaticVector<Real, SimulationControl::kConservedVariableNumber * SimulationControl::kDimension>&
          quadrature_node_conserved_variable_gradient,
      const Isize element_index, const Isize quadrature_sequence) {
    quadrature_node_conserved_variable_gradient.setZero();
    const Device::MatrixView<const Real, SimulationControl::kConservedVariableNumber * SimulationControl::kDimension,
                             VolumeElementTrait::kBasisFunctionNumber>
        variable_gradient_basis_function_coefficient =
            variable_gradient_basis_function_coefficient_array.view(element_index);
    for (Isize n = 0; n < VolumeElementTrait::kBasisFunctionNumber; n++) {
      const Real basis_value = nodal_basis_function(quadrature_sequence, n);
#pragma unroll
      for (Isize m = 0; m < SimulationControl::kConservedVariableNumber * SimulationControl::kDimension; m++) {
        quadrature_node_conserved_variable_gradient(m) +=
            variable_gradient_basis_function_coefficient(m, n) * basis_value;
      }
    }
  }
};
#endif  // SUBROSA_DG_GPU

template <typename AdjacencyElementTrait, typename SimulationControl>
struct AdjacencyElementVariableGradient {
  template <ViscousFluxEnum ViscousFluxType>
  static void get(const Mesh<SimulationControl>& mesh, const Solver<SimulationControl>& solver,
                  Eigen::Matrix<Real, SimulationControl::kConservedVariableNumber * SimulationControl::kDimension,
                                AdjacencyElementTrait::kQuadratureNumber>& conserved_variable_gradient,
                  const AdjacencyParent& parent) {
    dispatchAdjacencyParentVolumeElement<AdjacencyElementTrait, SimulationControl>(
        parent.gmsh_type_, [&]<typename VolumeElementTrait>() -> void {
          const VolumeElementMesh<VolumeElementTrait>& volume_element_mesh =
              mesh.*Mesh<SimulationControl>::template getVolumeElement<VolumeElementTrait>();
          const VolumeElementSolver<VolumeElementTrait, SimulationControl>& volume_element_solver =
              solver.*Solver<SimulationControl>::template getVolumeElement<VolumeElementTrait>();
          if constexpr (ViscousFluxType == ViscousFluxEnum::BR1) {
            interpolateVolumeFaceNodes<AdjacencyElementTrait, VolumeElementTrait>(
                volume_element_mesh, volume_element_solver.variable_gradient_basis_function_coefficient_(parent.index_),
                conserved_variable_gradient, parent.adjacency_sequence_);
          } else if constexpr (ViscousFluxType == ViscousFluxEnum::BR2) {
            const Isize node_offset =
                VolumeElementTrait::kAdjacencyNodeSequence[static_cast<Usize>(parent.adjacency_sequence_)];
            const Eigen::Map<const Eigen::Matrix<Real, AdjacencyElementTrait::kQuadratureNumber,
                                                 AdjacencyElementTrait::kBasisFunctionNumber>>
                nodal_adjacency_basis_function(
                    volume_element_mesh.nodal_adjacency_basis_function_.data() +
                    VolumeElementTrait::kAdjacencyBasisValueSequence[static_cast<Usize>(parent.adjacency_sequence_)]);
            conserved_variable_gradient.noalias() =
                volume_element_solver.variable_interface_gradient_basis_function_coefficient_(parent.index_)(
                    Eigen::placeholders::all,
                    Eigen::seqN(node_offset, Eigen::fix<AdjacencyElementTrait::kBasisFunctionNumber>)) *
                nodal_adjacency_basis_function.transpose();
          }
        });
  }
};

#ifdef SUBROSA_DG_GPU
template <typename AdjacencyElementTrait, typename SimulationControl>
struct AdjacencyElementVariableGradientDevice {
  // Callers must insert a work-group barrier before reusing shared_buffer for another load.
  template <ViscousFluxEnum ViscousFluxType, int ElementBlock, int ThreadPerElement>
  static void loadAndInterpolate(
      const AdjacencyFluxParentPackDevice<AdjacencyElementTrait, SimulationControl>& parent_pack,
      const Device::ElementWorkItem<ElementBlock, ThreadPerElement>& work_item,
      const sycl::local_accessor<Real, 1>& shared_buffer,
      Device::StaticVector<Real, SimulationControl::kConservedVariableNumber * SimulationControl::kDimension>&
          quadrature_node_conserved_variable_gradient,
      const AdjacencyParent& parent, const Isize quadrature_sequence, const bool valid_quadrature) {
    Device::SharedMatrix<Real, SimulationControl::kConservedVariableNumber * SimulationControl::kDimension,
                         AdjacencyElementTrait::kBasisFunctionNumber, ElementBlock>
        shared_gradient{shared_buffer, work_item.local_element_};
    if (work_item.isValid()) {
      parent_pack.dispatch(
          parent.gmsh_type_,
          [&]<typename VolumeElementTrait>(
              const AdjacencyFluxParentViewDevice<VolumeElementTrait, SimulationControl>& parent_view) -> void {
            if constexpr (ViscousFluxType == ViscousFluxEnum::BR1) {
              const Device::MatrixView<const Real,
                                       SimulationControl::kConservedVariableNumber * SimulationControl::kDimension,
                                       VolumeElementTrait::kBasisFunctionNumber>
                  variable_gradient_basis_function_coefficient =
                      parent_view.variable_gradient_basis_function_coefficient_.view(parent.index_);
              loadVolumeFaceNodesToShared<AdjacencyElementTrait, VolumeElementTrait>(
                  variable_gradient_basis_function_coefficient, work_item, parent.adjacency_sequence_, shared_gradient);
            } else if constexpr (ViscousFluxType == ViscousFluxEnum::BR2) {
              const Device::FaceMatrixView<const Real,
                                           SimulationControl::kConservedVariableNumber * SimulationControl::kDimension,
                                           AdjacencyElementTrait::kBasisFunctionNumber>
                  face_gradient = parent_view.variable_interface_gradient_basis_function_coefficient_
                                      .template face<AdjacencyElementTrait::kBasisFunctionNumber>(
                                          parent.index_, parent.adjacency_sequence_);
              constexpr Isize kTotalCount = SimulationControl::kConservedVariableNumber *
                                            SimulationControl::kDimension * AdjacencyElementTrait::kBasisFunctionNumber;
              for (Isize index = work_item.local_thread_; index < kTotalCount; index += ThreadPerElement) {
                const Isize component = index / AdjacencyElementTrait::kBasisFunctionNumber;
                const Isize face_node = index % AdjacencyElementTrait::kBasisFunctionNumber;
                shared_gradient(component, face_node) = face_gradient(component, face_node);
              }
            }
          });
    }
    work_item.barrier();
    if (valid_quadrature) {
      parent_pack.dispatch(
          parent.gmsh_type_,
          [&]<typename VolumeElementTrait>(
              const AdjacencyFluxParentViewDevice<VolumeElementTrait, SimulationControl>& parent_view) -> void {
            interpolateFaceFromShared<AdjacencyElementTrait, VolumeElementTrait>(
                parent_view.nodal_adjacency_basis_function_, shared_gradient,
                quadrature_node_conserved_variable_gradient, parent.adjacency_sequence_, quadrature_sequence);
          });
    }
  }
};
#endif  // SUBROSA_DG_GPU

template <typename SimulationControl>
struct NormalFlux {
  template <auto VariableType, typename VectorType>
  [[nodiscard]] static decltype(auto) getScalar(VectorType&& normal_flux) {
    constexpr int kVariableIndex = VariableIndex<SimulationControl>::template get<VariableType>();
    return normal_flux(kVariableIndex);
  }

  template <auto VariableType, typename VectorType>
  [[nodiscard]] static decltype(auto) getVector(VectorType&& normal_flux) {
    constexpr int kVariableIndex = VariableIndex<SimulationControl>::template get<VariableType>();
    return normal_flux(Eigen::seqN(Eigen::fix<kVariableIndex>, Eigen::fix<SimulationControl::kDimension>));
  }
};

#ifdef SUBROSA_DG_GPU
template <typename SimulationControl>
struct NormalFluxDevice {
  template <auto VariableType, typename VectorType>
  [[nodiscard]] static decltype(auto) getScalar(VectorType&& normal_flux) {
    constexpr int kVariableIndex = VariableIndex<SimulationControl>::template get<VariableType>();
    return normal_flux(kVariableIndex);
  }

  template <auto VariableType, typename VectorType>
  [[nodiscard]] static decltype(auto) getVector(VectorType&& normal_flux) {
    constexpr int kVariableIndex = VariableIndex<SimulationControl>::template get<VariableType>();
    return normal_flux.slice(Device::Slice<SimulationControl::kDimension>::seqN(kVariableIndex));
  }
};
#endif  // SUBROSA_DG_GPU

template <typename SimulationControl>
struct RawFlux {
  template <auto VariableType, typename VectorType>
  [[nodiscard]] static decltype(auto) getScalarDimension(VectorType&& raw_flux) {
    constexpr int kVariableIndex = VariableIndex<SimulationControl>::template get<VariableType>();
    return raw_flux.col(kVariableIndex);
  }

  template <auto VariableType, typename VectorType>
  [[nodiscard]] static decltype(auto) getVectorDimension(VectorType&& raw_flux) {
    constexpr int kVariableIndex = VariableIndex<SimulationControl>::template get<VariableType>();
    return raw_flux(Eigen::placeholders::all,
                    Eigen::seqN(Eigen::fix<kVariableIndex>, Eigen::fix<SimulationControl::kDimension>));
  }
};

#ifdef SUBROSA_DG_GPU
template <typename SimulationControl>
struct RawFluxDevice {
  template <auto VariableType, typename VectorType>
  [[nodiscard]] static decltype(auto) getScalarDimension(VectorType&& raw_flux) {
    constexpr int kVariableIndex = VariableIndex<SimulationControl>::template get<VariableType>();
    return raw_flux.slice(Device::Slice<SimulationControl::kDimension>::all(), Device::Slice<1>::seqN(kVariableIndex));
  }

  template <auto VariableType, typename VectorType>
  [[nodiscard]] static decltype(auto) getVectorDimension(VectorType&& raw_flux) {
    constexpr int kVariableIndex = VariableIndex<SimulationControl>::template get<VariableType>();
    return raw_flux.slice(Device::Slice<SimulationControl::kDimension>::all(),
                          Device::Slice<SimulationControl::kDimension>::seqN(kVariableIndex));
  }
};
#endif  // SUBROSA_DG_GPU

}  // namespace SubrosaDG

#endif  // SUBROSA_DG_VARIABLE_CONVERTOR_CPP_

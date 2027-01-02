/**
 * @file GradientReconstruction.cpp
 * @brief The header file of SubrosaDG gradient reconstruction.
 *
 * @author Yufei.Liu, Calm.Liu@outlook.com
 * @date 2026-12-29
 *
 * @version 0.1.0
 * @copyright Copyright (c) 2022 - 2027 by SubrosaDG developers. All rights reserved.
 * SubrosaDG is free software and is distributed under the MIT license.
 */

#ifndef SUBROSA_DG_GRADIENT_RECONSTRUCTION_CPP_
#define SUBROSA_DG_GRADIENT_RECONSTRUCTION_CPP_

#include <oneapi/tbb.h>

#include <Eigen/Core>
#include <cstdint>
#include <type_traits>
#include <utility>
#ifdef SUBROSA_DG_GPU
#include <sycl/sycl.hpp>
#endif  // SUBROSA_DG_GPU

#include "Cmake.cpp"
#include "Mesh/ReadControl.cpp"
#include "Solver/SimulationControl.cpp"
#include "Solver/SolveControl.cpp"
#include "Utils/BasicDataType.cpp"
#include "Utils/Concept.cpp"
#include "Utils/Constant.cpp"
#include "Utils/Enum.cpp"
#include "Utils/MassOperator.cpp"
#include "Utils/WorkGroup.cpp"

namespace SubrosaDG {

template <typename VolumeElementTrait, typename SimulationControl>
inline Real VolumeElementSolver<VolumeElementTrait, SimulationControl>::getBR2StabilizationFactor(
    [[maybe_unused]] const VolumeElementMesh<VolumeElementTrait>& volume_element_mesh,
    [[maybe_unused]] const Isize element_index, [[maybe_unused]] const Isize face_index) {
  if constexpr (VolumeElementTrait::kAdjacencyNumber < getMaxVolumeElementAdjacencyNumber<SimulationControl>()) {
    return kBR2StabilizationMultiplier *
           static_cast<Real>(volume_element_mesh.br2_face_multiplier_(element_index)(face_index));
  } else {
    return kBR2StabilizationMultiplier * static_cast<Real>(VolumeElementTrait::kAdjacencyNumber);
  }
}

template <typename VolumeElementTrait, typename SimulationControl>
template <Usize FaceIndex>
inline void VolumeElementSolver<VolumeElementTrait, SimulationControl>::applyBR2FaceOperator(
    const VolumeElementMesh<VolumeElementTrait>& volume_element_mesh, const Isize element_index,
    const Eigen::Matrix<Real, SimulationControl::kConservedVariableNumber * SimulationControl::kDimension,
                        VolumeElementTrait::kPerAdjacencyNodeNumber[FaceIndex]>& face_projection,
    Eigen::Matrix<Real, SimulationControl::kConservedVariableNumber * SimulationControl::kDimension,
                  VolumeElementTrait::kPerAdjacencyNodeNumber[FaceIndex]>& face_lift)
  requires(SupportsAffineGeometry<VolumeElementTrait> || UsesRecursiveWoodburyMassInverse<VolumeElementTrait>)
{
  if constexpr (SupportsAffineGeometry<VolumeElementTrait>) {
    if (volume_element_mesh.isAffineElement(element_index)) {
      if constexpr (IsTensorProductElement<VolumeElementTrait>) {
        MassOperator<VolumeElementTrait>::applyAffineFaceOperator(
            static_cast<Isize>(FaceIndex), face_projection, volume_element_mesh.mass_matrix_inverse_1d_,
            volume_element_mesh.affine_inverse_jacobian_determinant_(volume_element_mesh.getAffineIndex(element_index)),
            face_lift);
      } else if constexpr (IsSemiTensorProductElement<VolumeElementTrait>) {
        MassOperator<VolumeElementTrait>::template applyAffineFaceOperator<FaceIndex>(
            face_projection, volume_element_mesh.mass_matrix_inverse_1d_, volume_element_mesh.mass_matrix_inverse_tri_,
            volume_element_mesh.affine_inverse_jacobian_determinant_(volume_element_mesh.getAffineIndex(element_index)),
            face_lift);
      } else if constexpr (IsSimplexElement<VolumeElementTrait>) {
        MassOperator<VolumeElementTrait>::applyAffineFaceOperator(
            static_cast<Isize>(FaceIndex), face_projection, volume_element_mesh.reference_mass_matrix_inverse_,
            volume_element_mesh.affine_inverse_jacobian_determinant_(volume_element_mesh.getAffineIndex(element_index)),
            face_lift);
      } else {
        static_assert(false, "Unsupported affine-capable volume element.");
      }
      return;
    }
  }
  if constexpr (UsesRecursiveWoodburyMassInverse<VolumeElementTrait>) {
    MassOperator<VolumeElementTrait>::applyPackedFaceOperator(
        volume_element_mesh.recursive_woodbury_face_operator_(volume_element_mesh.getNonAffineIndex(element_index)),
        static_cast<Isize>(FaceIndex), face_projection, face_lift);
  }
}

template <typename VolumeElementTrait, typename SimulationControl>
template <Usize FaceIndex>
inline void VolumeElementSolver<VolumeElementTrait, SimulationControl>::computeAdjacencyGradientFaceProjection(
    const VolumeElementMesh<VolumeElementTrait>& volume_element_mesh, const Isize element_index,
    Eigen::Matrix<Real, SimulationControl::kConservedVariableNumber * SimulationControl::kDimension,
                  VolumeElementTrait::kPerAdjacencyNodeNumber[FaceIndex]>& projection) const {
  constexpr int kFaceQuadratureNumber = VolumeElementTrait::kPerAdjacencyQuadratureNumber[FaceIndex];
  constexpr int kQuadratureStart = VolumeElementTrait::kAdjacencyQuadratureSequence[FaceIndex];
  const Eigen::Map<
      const Eigen::Matrix<Real, kFaceQuadratureNumber, VolumeElementTrait::kPerAdjacencyNodeNumber[FaceIndex]>>
      nodal_adjacency_basis_function(volume_element_mesh.nodal_adjacency_basis_function_.data() +
                                     VolumeElementTrait::kAdjacencyBasisValueSequence[FaceIndex]);
  const Eigen::Ref<const Eigen::Matrix<Real, SimulationControl::kDimension, kFaceQuadratureNumber>> face_normal =
      volume_element_mesh.adjacency_normal_vector_(element_index)
          .template middleCols<kFaceQuadratureNumber>(kQuadratureStart);
  const Eigen::Ref<const Eigen::Matrix<Real, SimulationControl::kConservedVariableNumber, kFaceQuadratureNumber>>
      face_gradient_jump = this->variable_gradient_adjacency_quadrature_(element_index)
                               .template middleCols<kFaceQuadratureNumber>(kQuadratureStart);
  Eigen::Matrix<Real, SimulationControl::kConservedVariableNumber * SimulationControl::kDimension,
                kFaceQuadratureNumber>
      face_gradient_flux;
  for (Isize conserved = 0; conserved < SimulationControl::kConservedVariableNumber; conserved++) {
    for (Isize direction = 0; direction < SimulationControl::kDimension; direction++) {
      face_gradient_flux.row(conserved * SimulationControl::kDimension + direction) =
          face_normal.row(direction).cwiseProduct(face_gradient_jump.row(conserved));
    }
  }
  projection.noalias() = face_gradient_flux * nodal_adjacency_basis_function;
}

template <typename VolumeElementTrait, typename SimulationControl>
template <Usize FaceIndex>
inline void VolumeElementSolver<VolumeElementTrait, SimulationControl>::computeBR2BoundaryFaceGradient(
    const VolumeElementMesh<VolumeElementTrait>& volume_element_mesh, const Isize element_index,
    Eigen::Matrix<Real, SimulationControl::kConservedVariableNumber * SimulationControl::kDimension,
                  VolumeElementTrait::kPerAdjacencyNodeNumber[FaceIndex]>& boundary_gradient) const {
  const Eigen::Map<const Eigen::Vector<Isize, VolumeElementTrait::kPerAdjacencyNodeNumber[FaceIndex]>> node_index(
      VolumeElementTrait::kPerAdjacencyNodeIndex.data() + VolumeElementTrait::kAdjacencyNodeSequence[FaceIndex]);
  Eigen::Matrix<Real, SimulationControl::kConservedVariableNumber * SimulationControl::kDimension,
                VolumeElementTrait::kPerAdjacencyNodeNumber[FaceIndex]>
      projection;
  this->template computeAdjacencyGradientFaceProjection<FaceIndex>(volume_element_mesh, element_index, projection);
  const bool use_structured_face_operator =
      (SupportsAffineGeometry<VolumeElementTrait> && volume_element_mesh.isAffineElement(element_index)) ||
      UsesRecursiveWoodburyMassInverse<VolumeElementTrait>;
  if (use_structured_face_operator) {
    if constexpr (SupportsAffineGeometry<VolumeElementTrait> || UsesRecursiveWoodburyMassInverse<VolumeElementTrait>) {
      Eigen::Matrix<Real, SimulationControl::kConservedVariableNumber * SimulationControl::kDimension,
                    VolumeElementTrait::kBasisFunctionNumber>
          base_gradient;
      VolumeElementSolver::applyVolumeElementMassInverse(
          volume_element_mesh, element_index, this->variable_volume_gradient_residual_(element_index), base_gradient);
      Eigen::Matrix<Real, SimulationControl::kConservedVariableNumber * SimulationControl::kDimension,
                    VolumeElementTrait::kPerAdjacencyNodeNumber[FaceIndex]>
          face_lift;
      VolumeElementSolver::template applyBR2FaceOperator<FaceIndex>(volume_element_mesh, element_index, projection,
                                                                    face_lift);
      boundary_gradient.noalias() = base_gradient(Eigen::placeholders::all, node_index) + face_lift;
    }
  } else {
    if constexpr (!UsesRecursiveWoodburyMassInverse<VolumeElementTrait>) {
      const Isize non_affine_index = SupportsAffineGeometry<VolumeElementTrait>
                                         ? volume_element_mesh.getNonAffineIndex(element_index)
                                         : element_index;
      const Eigen::Matrix<Real, VolumeElementTrait::kBasisFunctionNumber, VolumeElementTrait::kBasisFunctionNumber>&
          mass_inverse = volume_element_mesh.local_mass_matrix_inverse_(non_affine_index);
      boundary_gradient.noalias() =
          this->variable_volume_gradient_residual_(element_index) * mass_inverse(Eigen::placeholders::all, node_index) +
          projection * mass_inverse(node_index, node_index);
    }
  }
}

template <typename VolumeElementTrait, typename SimulationControl>
inline void
VolumeElementSolver<VolumeElementTrait, SimulationControl>::updateVolumeElementGradientBasisFunctionCoefficient(
    const VolumeElementMesh<VolumeElementTrait>& volume_element_mesh) {
  tbb::parallel_for(tbb::blocked_range<Isize>(0, this->number_), [&](const tbb::blocked_range<Isize>& range) -> void {
    for (Isize i = range.begin(); i != range.end(); i++) {
      // Strong-form base gradient projects +int_{Omega_E} (grad u_h) phi_i dV directly against M_E^{-1}.
      if constexpr (IsEuler<SimulationControl::kEquationModel>) {
        VolumeElementSolver::applyVolumeElementMassInverse(
            volume_element_mesh, i, this->variable_volume_gradient_residual_(i),
            this->variable_volume_gradient_basis_function_coefficient_(i));
      } else if constexpr (IsNS<SimulationControl::kEquationModel>) {
        if constexpr (SimulationControl::kViscousFlux == ViscousFluxEnum::BR1) {
          Eigen::Matrix<Real, SimulationControl::kConservedVariableNumber * SimulationControl::kDimension,
                        VolumeElementTrait::kBasisFunctionNumber>
              variable_gradient_residual = this->variable_volume_gradient_residual_(i);
          static_for<VolumeElementTrait::kAdjacencyNumber>([&]<Usize I> {
            Eigen::Matrix<Real, SimulationControl::kConservedVariableNumber * SimulationControl::kDimension,
                          VolumeElementTrait::kPerAdjacencyNodeNumber[I]>
                projection;
            this->template computeAdjacencyGradientFaceProjection<I>(volume_element_mesh, i, projection);
            for (Isize a = 0; a < VolumeElementTrait::kPerAdjacencyNodeNumber[I]; a++) {
              const Isize n = VolumeElementTrait::kPerAdjacencyNodeIndex[static_cast<Usize>(
                  VolumeElementTrait::kAdjacencyNodeSequence[I] + a)];
              variable_gradient_residual.col(n) += projection.col(a);
            }
          });
          VolumeElementSolver::applyVolumeElementMassInverse(volume_element_mesh, i, variable_gradient_residual,
                                                             this->variable_gradient_basis_function_coefficient_(i));
        } else if constexpr (SimulationControl::kViscousFlux == ViscousFluxEnum::BR2) {
          const bool use_structured_face_operator =
              (SupportsAffineGeometry<VolumeElementTrait> && volume_element_mesh.isAffineElement(i)) ||
              UsesRecursiveWoodburyMassInverse<VolumeElementTrait>;
          if (use_structured_face_operator) {
            if constexpr (SupportsAffineGeometry<VolumeElementTrait> ||
                          UsesRecursiveWoodburyMassInverse<VolumeElementTrait>) {
              Eigen::Matrix<Real, SimulationControl::kConservedVariableNumber * SimulationControl::kDimension,
                            VolumeElementTrait::kBasisFunctionNumber>
                  base_gradient;
              VolumeElementSolver::applyVolumeElementMassInverse(
                  volume_element_mesh, i, this->variable_volume_gradient_residual_(i), base_gradient);
              Eigen::Matrix<Real, SimulationControl::kConservedVariableNumber * SimulationControl::kDimension,
                            VolumeElementTrait::kBasisFunctionNumber>
                  total_residual = this->variable_volume_gradient_residual_(i);
              static_for<VolumeElementTrait::kAdjacencyNumber>([&]<Usize I> {
                Eigen::Matrix<Real, SimulationControl::kConservedVariableNumber * SimulationControl::kDimension,
                              VolumeElementTrait::kPerAdjacencyNodeNumber[I]>
                    projection;
                this->template computeAdjacencyGradientFaceProjection<I>(volume_element_mesh, i, projection);
                const Eigen::Map<const Eigen::Vector<Isize, VolumeElementTrait::kPerAdjacencyNodeNumber[I]>> node_index(
                    VolumeElementTrait::kPerAdjacencyNodeIndex.data() + VolumeElementTrait::kAdjacencyNodeSequence[I]);
                for (Isize a = 0; a < VolumeElementTrait::kPerAdjacencyNodeNumber[I]; a++) {
                  total_residual.col(node_index(a)) += projection.col(a);
                }
                Eigen::Matrix<Real, SimulationControl::kConservedVariableNumber * SimulationControl::kDimension,
                              VolumeElementTrait::kPerAdjacencyNodeNumber[I]>
                    face_lift;
                VolumeElementSolver::template applyBR2FaceOperator<I>(volume_element_mesh, i, projection, face_lift);
                const Real stabilization_factor =
                    VolumeElementSolver::getBR2StabilizationFactor(volume_element_mesh, i, static_cast<Isize>(I));
                this->variable_interface_gradient_basis_function_coefficient_(i)(
                    Eigen::placeholders::all, Eigen::seqN(Eigen::fix<VolumeElementTrait::kAdjacencyNodeSequence[I]>,
                                                          Eigen::fix<VolumeElementTrait::kPerAdjacencyNodeNumber[I]>)) =
                    base_gradient(Eigen::placeholders::all, node_index) + stabilization_factor * face_lift;
              });
              VolumeElementSolver::applyVolumeElementMassInverse(
                  volume_element_mesh, i, total_residual, this->variable_gradient_basis_function_coefficient_(i));
            }
          } else {
            if constexpr (!UsesRecursiveWoodburyMassInverse<VolumeElementTrait>) {
              const Isize non_affine_index =
                  SupportsAffineGeometry<VolumeElementTrait> ? volume_element_mesh.getNonAffineIndex(i) : i;
              const Eigen::Matrix<Real, VolumeElementTrait::kBasisFunctionNumber,
                                  VolumeElementTrait::kBasisFunctionNumber>& mass_inverse =
                  volume_element_mesh.local_mass_matrix_inverse_(non_affine_index);
              const Eigen::Matrix<Real, SimulationControl::kConservedVariableNumber * SimulationControl::kDimension,
                                  VolumeElementTrait::kBasisFunctionNumber>
                  base_gradient = this->variable_volume_gradient_residual_(i) * mass_inverse;
              this->variable_gradient_basis_function_coefficient_(i) = base_gradient;
              static_for<VolumeElementTrait::kAdjacencyNumber>([&]<Usize I> {
                Eigen::Matrix<Real, SimulationControl::kConservedVariableNumber * SimulationControl::kDimension,
                              VolumeElementTrait::kPerAdjacencyNodeNumber[I]>
                    projection;
                this->template computeAdjacencyGradientFaceProjection<I>(volume_element_mesh, i, projection);
                const Eigen::Map<const Eigen::Vector<Isize, VolumeElementTrait::kPerAdjacencyNodeNumber[I]>> node_index(
                    VolumeElementTrait::kPerAdjacencyNodeIndex.data() + VolumeElementTrait::kAdjacencyNodeSequence[I]);
                Eigen::Matrix<Real, SimulationControl::kConservedVariableNumber * SimulationControl::kDimension,
                              VolumeElementTrait::kBasisFunctionNumber>
                    face_lifting;
                face_lifting.noalias() = projection * mass_inverse(node_index, Eigen::placeholders::all);
                const Real stabilization_factor =
                    VolumeElementSolver::getBR2StabilizationFactor(volume_element_mesh, i, static_cast<Isize>(I));
                this->variable_interface_gradient_basis_function_coefficient_(i)(
                    Eigen::placeholders::all, Eigen::seqN(Eigen::fix<VolumeElementTrait::kAdjacencyNodeSequence[I]>,
                                                          Eigen::fix<VolumeElementTrait::kPerAdjacencyNodeNumber[I]>)) =
                    base_gradient(Eigen::placeholders::all, node_index) +
                    stabilization_factor * face_lifting(Eigen::placeholders::all, node_index);
                this->variable_gradient_basis_function_coefficient_(i) += face_lifting;
              });
            }
          }
        }
      }
    }
  });
}

template <typename SimulationControl>
inline void Solver<SimulationControl>::updateGradientBasisFunctionCoefficient(const Mesh<SimulationControl>& mesh) {
  forEachVolumeElementType<SimulationControl>([&]<typename VolumeElementTrait>() -> void {
    VolumeElementSolver<VolumeElementTrait, SimulationControl>& volume_element_solver =
        this->*getVolumeElement<VolumeElementTrait>();
    const VolumeElementMesh<VolumeElementTrait>& volume_element_mesh =
        mesh.*Mesh<SimulationControl>::template getVolumeElement<VolumeElementTrait>();
    volume_element_solver.updateVolumeElementGradientBasisFunctionCoefficient(volume_element_mesh);
  });
}

#ifdef SUBROSA_DG_GPU
template <typename VolumeElementTrait, typename SimulationControl>
[[gnu::always_inline]] inline Real
VolumeElementSolverDevice<VolumeElementTrait, SimulationControl>::getBR2StabilizationFactor(
    [[maybe_unused]] const Device::ArrayView<const std::uint8_t, VolumeElementTrait::kAdjacencyNumber>
        br2_face_multiplier_array,
    [[maybe_unused]] const Isize element_index, [[maybe_unused]] const Isize face_index) {
  if constexpr (VolumeElementTrait::kAdjacencyNumber < getMaxVolumeElementAdjacencyNumber<SimulationControl>()) {
    return kBR2StabilizationMultiplier * static_cast<Real>(br2_face_multiplier_array.view(element_index)(face_index));
  } else {
    return kBR2StabilizationMultiplier * static_cast<Real>(VolumeElementTrait::kAdjacencyNumber);
  }
}

template <typename VolumeElementTrait, typename SimulationControl>
template <int NodesPerThread, int ElementBlock, int ThreadPerElement>
[[gnu::always_inline]] inline void
VolumeElementSolverDevice<VolumeElementTrait, SimulationControl>::accumulateFaceProjectionToThreadResidual(
    const Device::ElementWorkItem<ElementBlock, ThreadPerElement>& work_item, const Isize face_index,
    const Device::SharedMatrix<Real, SimulationControl::kConservedVariableNumber * SimulationControl::kDimension,
                               VolumeElementTrait::kMaxAdjacencyNodeNumber, ElementBlock>& shared_face_projection,
    Device::StaticMatrix<Real, SimulationControl::kConservedVariableNumber * SimulationControl::kDimension,
                         NodesPerThread>& face_residual_sum) {
#pragma unroll
  for (Isize slot = 0; slot < NodesPerThread; slot++) {
    const Isize basis_index = work_item.local_thread_ + slot * ThreadPerElement;
    if (basis_index < VolumeElementTrait::kBasisFunctionNumber) {
      const Isize face_node = VolumeElementTrait::kVolumeToAdjacencyNodeIndex[static_cast<Usize>(
          face_index * VolumeElementTrait::kBasisFunctionNumber + basis_index)];
      if (face_node >= 0) {
#pragma unroll
        for (Isize component = 0;
             component < SimulationControl::kConservedVariableNumber * SimulationControl::kDimension; component++) {
          face_residual_sum(component, slot) += shared_face_projection(component, face_node);
        }
      }
    }
  }
}

template <typename VolumeElementTrait, typename SimulationControl>
template <int NodesPerThread, int ElementBlock, int ThreadPerElement>
[[gnu::always_inline]] inline void
VolumeElementSolverDevice<VolumeElementTrait, SimulationControl>::writeVolumePlusFaceResidual(
    const Device::ElementWorkItem<ElementBlock, ThreadPerElement>& work_item,
    const Device::ArrayView<const Real, SimulationControl::kConservedVariableNumber * SimulationControl::kDimension,
                            VolumeElementTrait::kBasisFunctionNumber>
        variable_volume_gradient_residual_array,
    const Device::StaticMatrix<Real, SimulationControl::kConservedVariableNumber * SimulationControl::kDimension,
                               NodesPerThread>& face_residual_sum,
    const Device::ArrayView<Real, SimulationControl::kConservedVariableNumber * SimulationControl::kDimension,
                            VolumeElementTrait::kBasisFunctionNumber>
        variable_gradient_basis_function_coefficient_array) {
  if (work_item.isValid()) {
    const Device::MatrixView<const Real, SimulationControl::kConservedVariableNumber * SimulationControl::kDimension,
                             VolumeElementTrait::kBasisFunctionNumber>
        volume_gradient_residual = variable_volume_gradient_residual_array.view(work_item.element_index_);
    const Device::MatrixView<Real, SimulationControl::kConservedVariableNumber * SimulationControl::kDimension,
                             VolumeElementTrait::kBasisFunctionNumber>
        variable_gradient_basis_function_coefficient =
            variable_gradient_basis_function_coefficient_array.view(work_item.element_index_);
#pragma unroll
    for (Isize slot = 0; slot < NodesPerThread; slot++) {
      const Isize basis_index = work_item.local_thread_ + slot * ThreadPerElement;
      if (basis_index < VolumeElementTrait::kBasisFunctionNumber) {
#pragma unroll
        for (Isize component = 0;
             component < SimulationControl::kConservedVariableNumber * SimulationControl::kDimension; component++) {
          variable_gradient_basis_function_coefficient(component, basis_index) =
              volume_gradient_residual(component, basis_index) + face_residual_sum(component, slot);
        }
      }
    }
  }
}

template <typename VolumeElementTrait, typename SimulationControl>
template <bool AccumulateToVolume, bool ToTensorLex, bool StageFace, int BatchSize, int SharedCols, int ElementBlock,
          int ThreadPerElement>
[[gnu::always_inline]] inline void
VolumeElementSolverDevice<VolumeElementTrait, SimulationControl>::projectRank1FaceGradientToShared(
    const Device::ElementWorkItem<ElementBlock, ThreadPerElement>& work_item,
    [[maybe_unused]] const ElementBucketRange bucket,
    const Device::DenseVectorView<const Real, VolumeElementTrait::kAllAdjacencyBasisValueNumber>
        nodal_adjacency_basis_function,
    const Device::FaceContiguousArrayView<const Real, VolumeElementTrait, SimulationControl::kConservedVariableNumber>
        gradient_adjacency_quadrature_array,
    const Device::FaceContiguousArrayView<const Real, VolumeElementTrait, VolumeElementTrait::kDimension>
        adjacency_normal_array,
    const Usize face, [[maybe_unused]] const Isize component_base,
    [[maybe_unused]] const Device::SharedFaceStaging<
        Real, ElementBlock,
        (SimulationControl::kConservedVariableNumber + VolumeElementTrait::kDimension) *
            VolumeElementTrait::kMaxAdjacencyQuadratureNumber>& shared_face,
    Device::SharedMatrix<Real, BatchSize, SharedCols, ElementBlock>& shared_target) {
  constexpr Isize kScalarCapacity = static_cast<Isize>(SimulationControl::kConservedVariableNumber) *
                                    static_cast<Isize>(VolumeElementTrait::kMaxAdjacencyQuadratureNumber);
  const Isize face_index = static_cast<Isize>(face);
  const Isize quadrature_number = VolumeElementTrait::kPerAdjacencyQuadratureNumber[face];
  const Isize basis_start = VolumeElementTrait::kAdjacencyBasisValueSequence[face];
  const Isize node_number = VolumeElementTrait::kPerAdjacencyNodeNumber[face];
  if constexpr (StageFace) {
    shared_face.loadPair(work_item, bucket, gradient_adjacency_quadrature_array, adjacency_normal_array, face_index,
                         quadrature_number, kScalarCapacity);
    work_item.barrier();
  }
  if (work_item.isValid()) {
    auto get_target_column = [&] [[gnu::always_inline]] (const Isize face_node) -> Isize {
      if constexpr (AccumulateToVolume) {
        if constexpr (ToTensorLex) {
          return VolumeElementTrait::kFaceNodeToTensorNodeIndex[static_cast<Usize>(
              VolumeElementTrait::kAdjacencyNodeSequence[face] + face_node)];
        } else {
          return VolumeElementTrait::kPerAdjacencyNodeIndex[static_cast<Usize>(
              VolumeElementTrait::kAdjacencyNodeSequence[face] + face_node)];
        }
      } else {
        return face_node;
      }
    };
    if constexpr (BatchSize == SimulationControl::kConservedVariableNumber * SimulationControl::kDimension) {
      // Factor n(direction, q) * phi(face_node, q) once across all conserved variables.
      const Isize total_entries = SimulationControl::kDimension * node_number;
      for (Isize entry = work_item.local_thread_; entry < total_entries; entry += ThreadPerElement) {
        const Isize direction = entry / node_number;
        const Isize face_node = entry % node_number;
        const Isize target_col = get_target_column(face_node);
        const Isize value_start = basis_start + face_node * quadrature_number;
        Device::StaticVector<Real, SimulationControl::kConservedVariableNumber> face_sums;
        face_sums.setZero();
        if constexpr (StageFace) {
          const Usize element_base = shared_face.elementOffset(work_item.local_element_);
          const Usize normal_row_base =
              element_base + static_cast<Usize>(kScalarCapacity + direction * quadrature_number);
#pragma clang loop unroll_count(4)
          for (Isize quadrature_index = 0; quadrature_index < quadrature_number; quadrature_index++) {
            const Real normal_basis = shared_face.buffer_[normal_row_base + static_cast<Usize>(quadrature_index)] *
                                      nodal_adjacency_basis_function(value_start + quadrature_index);
#pragma unroll
            for (Isize conserved = 0; conserved < SimulationControl::kConservedVariableNumber; conserved++) {
              face_sums(conserved) +=
                  shared_face
                      .buffer_[element_base + static_cast<Usize>(conserved * quadrature_number + quadrature_index)] *
                  normal_basis;
            }
          }
        } else {
          const Device::FaceMatrixView<const Real, SimulationControl::kConservedVariableNumber> scalar_face =
              gradient_adjacency_quadrature_array.face(work_item.element_index_, face_index);
          const Device::FaceMatrixView<const Real, VolumeElementTrait::kDimension> normal_face =
              adjacency_normal_array.face(work_item.element_index_, face_index);
#pragma clang loop unroll_count(4)
          for (Isize quadrature_index = 0; quadrature_index < quadrature_number; quadrature_index++) {
            const Real normal_basis = normal_face(direction, quadrature_index) *
                                      nodal_adjacency_basis_function(value_start + quadrature_index);
#pragma unroll
            for (Isize conserved = 0; conserved < SimulationControl::kConservedVariableNumber; conserved++) {
              face_sums(conserved) += scalar_face(conserved, quadrature_index) * normal_basis;
            }
          }
        }
#pragma unroll
        for (Isize conserved = 0; conserved < SimulationControl::kConservedVariableNumber; conserved++) {
          const Isize component = conserved * SimulationControl::kDimension + direction;
          if constexpr (AccumulateToVolume) {
            shared_target(component, target_col) += face_sums(conserved);
          } else {
            shared_target(component, target_col) = face_sums(conserved);
          }
        }
      }
    } else {
      const Isize total_entries = BatchSize * node_number;
      for (Isize entry = work_item.local_thread_; entry < total_entries; entry += ThreadPerElement) {
        const Isize local_component = entry / node_number;
        const Isize face_node = entry % node_number;
        const Isize target_col = get_target_column(face_node);
        const Isize component = component_base + local_component;
        const Isize conserved = component / SimulationControl::kDimension;
        const Isize direction = component % SimulationControl::kDimension;
        const Isize value_start = basis_start + face_node * quadrature_number;
        Real face_sum = 0.0_r;
        if constexpr (StageFace) {
          const Usize element_base = shared_face.elementOffset(work_item.local_element_);
          const Usize scalar_row_base = element_base + static_cast<Usize>(conserved * quadrature_number);
          const Usize normal_row_base =
              element_base + static_cast<Usize>(kScalarCapacity + direction * quadrature_number);
#pragma clang loop unroll_count(4)
          for (Isize quadrature_index = 0; quadrature_index < quadrature_number; quadrature_index++) {
            const Real normal_value = shared_face.buffer_[normal_row_base + static_cast<Usize>(quadrature_index)];
            const Real scalar_value = shared_face.buffer_[scalar_row_base + static_cast<Usize>(quadrature_index)];
            face_sum += (normal_value * scalar_value) * nodal_adjacency_basis_function(value_start + quadrature_index);
          }
        } else {
          const Device::FaceMatrixView<const Real, SimulationControl::kConservedVariableNumber> scalar_face =
              gradient_adjacency_quadrature_array.face(work_item.element_index_, face_index);
          const Device::FaceMatrixView<const Real, VolumeElementTrait::kDimension> normal_face =
              adjacency_normal_array.face(work_item.element_index_, face_index);
#pragma clang loop unroll_count(4)
          for (Isize quadrature_index = 0; quadrature_index < quadrature_number; quadrature_index++) {
            const Real normal_value = normal_face(direction, quadrature_index);
            const Real scalar_value = scalar_face(conserved, quadrature_index);
            face_sum += (normal_value * scalar_value) * nodal_adjacency_basis_function(value_start + quadrature_index);
          }
        }
        if constexpr (AccumulateToVolume) {
          shared_target(local_component, target_col) += face_sum;
        } else {
          shared_target(local_component, target_col) = face_sum;
        }
      }
    }
  }
  work_item.barrier();
}

template <typename VolumeElementTrait, typename SimulationControl>
template <Isize ComponentGroup, Isize TotalComponents, typename Body>
[[gnu::always_inline]] inline void
VolumeElementSolverDevice<VolumeElementTrait, SimulationControl>::forEachValidSingleSlotComponent(
    const Isize component_start, Body&& body) {
  constexpr bool kExactDivision{(TotalComponents % ComponentGroup) == 0};
#pragma unroll
  for (Isize delta_component = 0; delta_component < ComponentGroup; delta_component++) {
    if constexpr (kExactDivision) {
      body(delta_component, component_start + delta_component);
    } else {
      if (delta_component + 1 < ComponentGroup || component_start + delta_component < TotalComponents) {
        body(delta_component, component_start + delta_component);
      }
    }
  }
}

template <typename VolumeElementTrait, typename SimulationControl>
template <int FaceNodeNumber, int BatchSize, int ElementBlock, int ThreadPerElement>
[[gnu::always_inline]] inline void
VolumeElementSolverDevice<VolumeElementTrait, SimulationControl>::writeStagedFaceGradientToGlobal(
    const Device::ElementWorkItem<ElementBlock, ThreadPerElement>& work_item, const ElementBucketRange bucket,
    const sycl::local_accessor<Real, 1>& shared_buffer, const Usize staging_offset, const Isize face_index,
    const Isize component_base,
    const Device::FaceContiguousArrayView<Real, VolumeElementTrait,
                                          SimulationControl::kConservedVariableNumber * SimulationControl::kDimension,
                                          FaceExtentEnum::Node>
        variable_interface_gradient_basis_function_coefficient_array) {
  constexpr Isize kBatchFaceScalars{BatchSize * FaceNodeNumber};
  const Isize local_id = work_item.localId();
  const Isize write_local_element = local_id / ThreadPerElement;
  const Isize write_lane = local_id % ThreadPerElement;
  const Isize write_bucket_element = work_item.groupElementBase() + write_local_element;
  if (write_bucket_element < bucket.count_) {
    const Device::FaceMatrixView<Real, SimulationControl::kConservedVariableNumber * SimulationControl::kDimension,
                                 FaceNodeNumber>
        face_gradient = variable_interface_gradient_basis_function_coefficient_array.template face<FaceNodeNumber>(
            bucket.global_offset_ + write_bucket_element, face_index);
    Real* const destination = face_gradient.data() + component_base * FaceNodeNumber;
    const Usize staging_base = staging_offset + static_cast<Usize>(write_local_element * kBatchFaceScalars);
    for (Isize scalar_index = write_lane; scalar_index < kBatchFaceScalars; scalar_index += ThreadPerElement) {
      destination[scalar_index] = shared_buffer[staging_base + static_cast<Usize>(scalar_index)];
    }
  }
}

template <typename VolumeElementTrait, typename SimulationControl>
inline void
VolumeElementSolverDevice<VolumeElementTrait, SimulationControl>::updateAffineFactorizedVolumeElementBR1Gradient(
    const VolumeElementMeshDevice<VolumeElementTrait>& volume_element_mesh, const ElementBucketRange bucket)
  requires IsFactorizedElement<VolumeElementTrait>
{
  using Plan = AffineFactorizedGradientPlan<VolumeElementTrait, SimulationControl::kConservedVariableNumber,
                                            ViscousFluxEnum::BR1>;
  using WorkGroup = Plan::WorkGroup;
  using SharedBatch = Plan::SharedBatch;
  using SharedFace = Plan::SharedFace;
  const Device::DenseVectorView<const Real, VolumeElementTrait::kAllAdjacencyBasisValueNumber>
      nodal_adjacency_basis_function = volume_element_mesh.nodal_adjacency_basis_function_.view();
  const AffineMassInverseDeviceView<VolumeElementTrait> mass_inverse_view =
      [&]() -> AffineMassInverseDeviceView<VolumeElementTrait> {
    if constexpr (IsTensorProductElement<VolumeElementTrait>) {
      return {.mass_matrix_inverse_1d_ = volume_element_mesh.mass_matrix_inverse_1d_.view()};
    } else {
      return {.mass_matrix_inverse_1d_ = volume_element_mesh.mass_matrix_inverse_1d_.view(),
              .mass_matrix_inverse_tri_ = volume_element_mesh.mass_matrix_inverse_tri_.view()};
    }
  }();
  const Device::ArrayView<const Real> affine_inverse_jacobian_determinant_array =
      volume_element_mesh.affine_inverse_jacobian_determinant_.view();
  const Device::ArrayView<const Real, SimulationControl::kConservedVariableNumber * SimulationControl::kDimension,
                          VolumeElementTrait::kBasisFunctionNumber>
      variable_volume_gradient_residual_array = this->variable_volume_gradient_residual_.view();
  const Device::FaceContiguousArrayView<const Real, VolumeElementTrait, SimulationControl::kConservedVariableNumber>
      variable_gradient_adjacency_quadrature_array = this->variable_gradient_adjacency_quadrature_.view();
  const Device::FaceContiguousArrayView<const Real, VolumeElementTrait, VolumeElementTrait::kDimension>
      adjacency_normal_vector_array = volume_element_mesh.adjacency_normal_vector_.view();
  const Device::ArrayView<Real, SimulationControl::kConservedVariableNumber * SimulationControl::kDimension,
                          VolumeElementTrait::kBasisFunctionNumber>
      variable_gradient_basis_function_coefficient_array = this->variable_gradient_basis_function_coefficient_.view();
  queue.submit([&](sycl::handler& cgh) -> void {
    sycl::local_accessor<Real, 1> shared_buffer{sycl::range<1>{Plan::kSharedBufferSize}, cgh};
    cgh.parallel_for(WorkGroup::getNdRange(bucket.count_), [=] [[gnu::always_inline]] (sycl::nd_item<1> index) -> void {
      const typename WorkGroup::WorkItem work_item{index, bucket};
      mass_inverse_view.loadToShared(work_item, shared_buffer);
      SharedBatch buffer_a{shared_buffer, work_item.local_element_, Plan::kBufferAOffset};
      SharedBatch buffer_b{shared_buffer, work_item.local_element_, Plan::kBufferBOffset};
      const SharedFace shared_face{shared_buffer, Plan::kStageFace ? Plan::kFaceOffset : Usize{0}};
      const Real inverse_jacobian_determinant =
          work_item.isValid() ? affine_inverse_jacobian_determinant_array(work_item.bucketIndex(bucket)) : 0.0_r;
      for (Isize component_base = 0;
           component_base < SimulationControl::kConservedVariableNumber * SimulationControl::kDimension;
           component_base += Plan::kBatchSize) {
        if (work_item.isValid()) {
          const Device::MatrixView<const Real,
                                   SimulationControl::kConservedVariableNumber * SimulationControl::kDimension,
                                   VolumeElementTrait::kBasisFunctionNumber>
              volume_gradient_residual = variable_volume_gradient_residual_array.view(work_item.element_index_);
          for (Isize factorized_node = work_item.local_thread_;
               factorized_node < VolumeElementTrait::kBasisFunctionNumber;
               factorized_node += WorkGroup::kThreadPerElement) {
            const Isize gmsh_node = VolumeElementTrait::kTensorToGmshNodeIndex[static_cast<Usize>(factorized_node)];
#pragma unroll
            for (Isize local_component = 0; local_component < Plan::kBatchSize; local_component++) {
              buffer_a(local_component, factorized_node) =
                  volume_gradient_residual(component_base + local_component, gmsh_node);
            }
          }
        }
        work_item.barrier();
#pragma clang loop unroll(disable)
        for (Usize face = 0; face < VolumeElementTrait::kAdjacencyNumber; face++) {
          VolumeElementSolverDevice::template projectRank1FaceGradientToShared<true, true, Plan::kStageFace>(
              work_item, bucket, nodal_adjacency_basis_function, variable_gradient_adjacency_quadrature_array,
              adjacency_normal_vector_array, face, component_base, shared_face, buffer_a);
        }
        const SharedBatch solution_shared =
            MassOperatorDevice<VolumeElementTrait>::template applyAffineMassInverseInShared<Plan::kBatchSize>(
                work_item, inverse_jacobian_determinant, shared_buffer, buffer_a, buffer_b);
        if (work_item.isValid()) {
          const Device::MatrixView<Real, SimulationControl::kConservedVariableNumber * SimulationControl::kDimension,
                                   VolumeElementTrait::kBasisFunctionNumber>
              variable_gradient_basis_function_coefficient =
                  variable_gradient_basis_function_coefficient_array.view(work_item.element_index_);
          for (Isize factorized_node = work_item.local_thread_;
               factorized_node < VolumeElementTrait::kBasisFunctionNumber;
               factorized_node += WorkGroup::kThreadPerElement) {
            const Isize gmsh_node = VolumeElementTrait::kTensorToGmshNodeIndex[static_cast<Usize>(factorized_node)];
#pragma unroll
            for (Isize local_component = 0; local_component < Plan::kBatchSize; local_component++) {
              variable_gradient_basis_function_coefficient(component_base + local_component, gmsh_node) =
                  solution_shared(local_component, factorized_node);
            }
          }
        }
        if constexpr (Plan::kBatchSize < SimulationControl::kConservedVariableNumber * SimulationControl::kDimension) {
          if (component_base + Plan::kBatchSize <
              SimulationControl::kConservedVariableNumber * SimulationControl::kDimension) {
            work_item.barrier();
          }
        }
      }
    });
  });
}

template <typename VolumeElementTrait, typename SimulationControl>
inline void
VolumeElementSolverDevice<VolumeElementTrait, SimulationControl>::updateAffineTensorVolumeElementBR2Gradient(
    const VolumeElementMeshDevice<VolumeElementTrait>& volume_element_mesh, const ElementBucketRange bucket)
  requires IsTensorProductElement<VolumeElementTrait>
{
  using Plan = AffineFactorizedGradientPlan<VolumeElementTrait, SimulationControl::kConservedVariableNumber,
                                            ViscousFluxEnum::BR2>;
  using WorkGroup = Plan::WorkGroup;
  using SharedMassInverse1d = Plan::SharedMassInverse1d;
  using SharedBatch = Plan::SharedBatch;
  using SharedFaceProjection = Plan::SharedFaceProjection;
  using SharedFace = Plan::SharedFace;
  const Device::DenseVectorView<const Real, VolumeElementTrait::kAllAdjacencyBasisValueNumber>
      nodal_adjacency_basis_function = volume_element_mesh.nodal_adjacency_basis_function_.view();
  const Device::DenseMatrixView<const Real, VolumeElementTrait::kNodeNumber1d, VolumeElementTrait::kNodeNumber1d>
      mass_matrix_inverse_1d = volume_element_mesh.mass_matrix_inverse_1d_.view();
  const Device::ArrayView<const Real> affine_inverse_jacobian_determinant_array =
      volume_element_mesh.affine_inverse_jacobian_determinant_.view();
  const Device::ArrayView<const Real, SimulationControl::kConservedVariableNumber * SimulationControl::kDimension,
                          VolumeElementTrait::kBasisFunctionNumber>
      variable_volume_gradient_residual_array = this->variable_volume_gradient_residual_.view();
  const Device::FaceContiguousArrayView<const Real, VolumeElementTrait, SimulationControl::kConservedVariableNumber>
      variable_gradient_adjacency_quadrature_array = this->variable_gradient_adjacency_quadrature_.view();
  const Device::FaceContiguousArrayView<const Real, VolumeElementTrait, VolumeElementTrait::kDimension>
      adjacency_normal_vector_array = volume_element_mesh.adjacency_normal_vector_.view();
  const Device::ArrayView<const std::uint8_t, VolumeElementTrait::kAdjacencyNumber> br2_face_multiplier_array =
      volume_element_mesh.br2_face_multiplier_.view();
  const Device::FaceContiguousArrayView<Real, VolumeElementTrait,
                                        SimulationControl::kConservedVariableNumber * SimulationControl::kDimension,
                                        FaceExtentEnum::Node>
      variable_interface_gradient_basis_function_coefficient_array =
          this->variable_interface_gradient_basis_function_coefficient_.view();
  const Device::ArrayView<Real, SimulationControl::kConservedVariableNumber * SimulationControl::kDimension,
                          VolumeElementTrait::kBasisFunctionNumber>
      variable_gradient_basis_function_coefficient_array = this->variable_gradient_basis_function_coefficient_.view();
  queue.submit([&](sycl::handler& cgh) -> void {
    sycl::local_accessor<Real, 1> shared_buffer{sycl::range<1>{Plan::kSharedBufferSize}, cgh};
    cgh.parallel_for(WorkGroup::getNdRange(bucket.count_), [=] [[gnu::always_inline]] (sycl::nd_item<1> index) -> void {
      const typename WorkGroup::WorkItem work_item{index, bucket};
      const SharedMassInverse1d shared_mass_inverse_1d{shared_buffer, Plan::kMassInverseOffset};
      shared_mass_inverse_1d.load(work_item, mass_matrix_inverse_1d);
      SharedBatch buffer_a{shared_buffer, work_item.local_element_, Plan::kBufferAOffset};
      SharedBatch buffer_b{shared_buffer, work_item.local_element_, Plan::kBufferBOffset};
      SharedBatch shared_base{shared_buffer, work_item.local_element_, Plan::kBaseOffset};
      SharedFaceProjection shared_face_projection{shared_buffer, work_item.local_element_, Plan::kFaceProjectionOffset};
      const SharedFace shared_face{shared_buffer, Plan::kStageFace ? Plan::kFaceOffset : Usize{0}};
      const Real inverse_jacobian_determinant =
          work_item.isValid() ? affine_inverse_jacobian_determinant_array(work_item.bucketIndex(bucket)) : 0.0_r;
      auto load_volume_residual = [&] [[gnu::always_inline]] (SharedBatch& destination,
                                                              const Isize component_base) -> void {
        if (work_item.isValid()) {
          const Device::MatrixView<const Real,
                                   SimulationControl::kConservedVariableNumber * SimulationControl::kDimension,
                                   VolumeElementTrait::kBasisFunctionNumber>
              volume_gradient_residual = variable_volume_gradient_residual_array.view(work_item.element_index_);
          for (Isize tensor_node = work_item.local_thread_; tensor_node < VolumeElementTrait::kBasisFunctionNumber;
               tensor_node += WorkGroup::kThreadPerElement) {
            const Isize gmsh_node = VolumeElementTrait::kTensorToGmshNodeIndex[static_cast<Usize>(tensor_node)];
#pragma unroll
            for (Isize local_component = 0; local_component < Plan::kBatchSize; local_component++) {
              destination(local_component, tensor_node) =
                  volume_gradient_residual(component_base + local_component, gmsh_node);
            }
          }
        }
        work_item.barrier();
      };
      for (Isize component_base = 0;
           component_base < SimulationControl::kConservedVariableNumber * SimulationControl::kDimension;
           component_base += Plan::kBatchSize) {
        // Load r_b once into buffer_a and compute g_b = M_E^{-1} r_b out-of-place into shared_base.
        load_volume_residual(buffer_a, component_base);
        MassOperatorDevice<VolumeElementTrait>::template applyAffineMassInverseInShared<Plan::kBatchSize>(
            work_item, inverse_jacobian_determinant, shared_mass_inverse_1d, buffer_a, buffer_b, shared_base);
        const Real corner_mass_inverse_1d = shared_mass_inverse_1d(0, 0);
#pragma clang loop unroll(disable)
        for (Usize face = 0; face < VolumeElementTrait::kAdjacencyNumber; face++) {
          const Isize face_index = static_cast<Isize>(face);
          VolumeElementSolverDevice::template projectRank1FaceGradientToShared<false, false, Plan::kStageFace>(
              work_item, bucket, nodal_adjacency_basis_function, variable_gradient_adjacency_quadrature_array,
              adjacency_normal_vector_array, face, component_base, shared_face, shared_face_projection);
          const Real face_lift_scale = work_item.isValid()
                                           ? (VolumeElementSolverDevice::getBR2StabilizationFactor(
                                                  br2_face_multiplier_array, work_item.element_index_, face_index) *
                                              corner_mass_inverse_1d * inverse_jacobian_determinant)
                                           : 0.0_r;
          MassOperatorDevice<VolumeElementTrait>::template applyAffineFaceOperatorInShared<Plan::kBatchSize>(
              work_item, face_index, shared_mass_inverse_1d, shared_face_projection, Plan::kFaceTempOffset,
              [&] [[gnu::always_inline]] (const Isize adjacency_node, const Isize tensor_node) -> void {
#pragma unroll
                for (Isize local_component = 0; local_component < Plan::kBatchSize; local_component++) {
                  buffer_a(local_component, tensor_node) += shared_face_projection(local_component, adjacency_node);
                }
              },
              [&] [[gnu::always_inline]] (const Isize adjacency_node, const Isize tensor_node,
                                          const Device::StaticVector<Real, Plan::kBatchSize>& lift_sums) -> void {
                const Usize staging_base =
                    Plan::kFaceWritebackOffset + static_cast<Usize>(work_item.local_element_ * Plan::kBatchFaceScalars);
#pragma unroll
                for (Isize local_component = 0; local_component < Plan::kBatchSize; local_component++) {
                  shared_buffer[staging_base +
                                static_cast<Usize>(local_component * VolumeElementTrait::kMaxAdjacencyNodeNumber +
                                                   adjacency_node)] =
                      shared_base(local_component, tensor_node) + face_lift_scale * lift_sums(local_component);
                }
              });
          // Coalesced warp-contiguous writeback of the current batch's face gradient slice to FaceContiguousArray.
          VolumeElementSolverDevice::template writeStagedFaceGradientToGlobal<
              VolumeElementTrait::kMaxAdjacencyNodeNumber, Plan::kBatchSize>(
              work_item, bucket, shared_buffer, Plan::kFaceWritebackOffset, face_index, component_base,
              variable_interface_gradient_basis_function_coefficient_array);
          work_item.barrier();
        }
        const SharedBatch total_solution =
            MassOperatorDevice<VolumeElementTrait>::template applyAffineMassInverseInShared<Plan::kBatchSize>(
                work_item, inverse_jacobian_determinant, shared_mass_inverse_1d, buffer_a, buffer_b);
        if (work_item.isValid()) {
          const Device::MatrixView<Real, SimulationControl::kConservedVariableNumber * SimulationControl::kDimension,
                                   VolumeElementTrait::kBasisFunctionNumber>
              variable_gradient_basis_function_coefficient =
                  variable_gradient_basis_function_coefficient_array.view(work_item.element_index_);
          for (Isize tensor_node = work_item.local_thread_; tensor_node < VolumeElementTrait::kBasisFunctionNumber;
               tensor_node += WorkGroup::kThreadPerElement) {
            const Isize gmsh_node = VolumeElementTrait::kTensorToGmshNodeIndex[static_cast<Usize>(tensor_node)];
#pragma unroll
            for (Isize local_component = 0; local_component < Plan::kBatchSize; local_component++) {
              variable_gradient_basis_function_coefficient(component_base + local_component, gmsh_node) =
                  total_solution(local_component, tensor_node);
            }
          }
        }
        if constexpr (Plan::kBatchSize < SimulationControl::kConservedVariableNumber * SimulationControl::kDimension) {
          if (component_base + Plan::kBatchSize <
              SimulationControl::kConservedVariableNumber * SimulationControl::kDimension) {
            work_item.barrier();
          }
        }
      }
    });
  });
}

template <typename VolumeElementTrait, typename SimulationControl>
inline void
VolumeElementSolverDevice<VolumeElementTrait, SimulationControl>::updateAffineSemiTensorVolumeElementBR2Gradient(
    const VolumeElementMeshDevice<VolumeElementTrait>& volume_element_mesh, const ElementBucketRange bucket)
  requires IsSemiTensorProductElement<VolumeElementTrait>
{
  using Plan = AffineFactorizedGradientPlan<VolumeElementTrait, SimulationControl::kConservedVariableNumber,
                                            ViscousFluxEnum::BR2>;
  using WorkGroup = Plan::WorkGroup;
  using SharedMassInverse1d = Plan::SharedMassInverse1d;
  using SharedMassInverseTri = Plan::SharedMassInverseTri;
  using SharedBatch = Plan::SharedBatch;
  using SharedFaceProjection = Plan::SharedFaceProjection;
  using SharedFace = Plan::SharedFace;
  const Device::DenseVectorView<const Real, VolumeElementTrait::kAllAdjacencyBasisValueNumber>
      nodal_adjacency_basis_function = volume_element_mesh.nodal_adjacency_basis_function_.view();
  const Device::DenseMatrixView<const Real, VolumeElementTrait::kNodeNumber1d, VolumeElementTrait::kNodeNumber1d>
      mass_matrix_inverse_1d = volume_element_mesh.mass_matrix_inverse_1d_.view();
  const Device::DenseMatrixView<const Real, VolumeElementTrait::kNodeNumberTri, VolumeElementTrait::kNodeNumberTri>
      mass_matrix_inverse_tri = volume_element_mesh.mass_matrix_inverse_tri_.view();
  const Device::ArrayView<const Real> affine_inverse_jacobian_determinant_array =
      volume_element_mesh.affine_inverse_jacobian_determinant_.view();
  const Device::ArrayView<const Real, SimulationControl::kConservedVariableNumber * SimulationControl::kDimension,
                          VolumeElementTrait::kBasisFunctionNumber>
      variable_volume_gradient_residual_array = this->variable_volume_gradient_residual_.view();
  const Device::FaceContiguousArrayView<const Real, VolumeElementTrait, SimulationControl::kConservedVariableNumber>
      variable_gradient_adjacency_quadrature_array = this->variable_gradient_adjacency_quadrature_.view();
  const Device::FaceContiguousArrayView<const Real, VolumeElementTrait, VolumeElementTrait::kDimension>
      adjacency_normal_vector_array = volume_element_mesh.adjacency_normal_vector_.view();
  const Device::ArrayView<const std::uint8_t, VolumeElementTrait::kAdjacencyNumber> br2_face_multiplier_array =
      volume_element_mesh.br2_face_multiplier_.view();
  const Device::FaceContiguousArrayView<Real, VolumeElementTrait,
                                        SimulationControl::kConservedVariableNumber * SimulationControl::kDimension,
                                        FaceExtentEnum::Node>
      variable_interface_gradient_basis_function_coefficient_array =
          this->variable_interface_gradient_basis_function_coefficient_.view();
  const Device::ArrayView<Real, SimulationControl::kConservedVariableNumber * SimulationControl::kDimension,
                          VolumeElementTrait::kBasisFunctionNumber>
      variable_gradient_basis_function_coefficient_array = this->variable_gradient_basis_function_coefficient_.view();
  queue.submit([&](sycl::handler& cgh) -> void {
    sycl::local_accessor<Real, 1> shared_buffer{sycl::range<1>{Plan::kSharedBufferSize}, cgh};
    cgh.parallel_for(WorkGroup::getNdRange(bucket.count_), [=] [[gnu::always_inline]] (sycl::nd_item<1> index) -> void {
      const typename WorkGroup::WorkItem work_item{index, bucket};
      const SharedMassInverse1d shared_mass_inverse_1d{shared_buffer, Plan::kMassInverse1dOffset};
      const SharedMassInverseTri shared_mass_inverse_tri{shared_buffer, Plan::kMassInverseTriOffset};
      shared_mass_inverse_1d.load(work_item, mass_matrix_inverse_1d);
      shared_mass_inverse_tri.load(work_item, mass_matrix_inverse_tri);
      SharedBatch buffer_a{shared_buffer, work_item.local_element_, Plan::kBufferAOffset};
      SharedBatch buffer_b{shared_buffer, work_item.local_element_, Plan::kBufferBOffset};
      SharedBatch shared_base{shared_buffer, work_item.local_element_, Plan::kBaseOffset};
      SharedFaceProjection shared_face_projection{shared_buffer, work_item.local_element_, Plan::kFaceProjectionOffset};
      const SharedFace shared_face{shared_buffer, Plan::kStageFace ? Plan::kFaceOffset : Usize{0}};
      const Real inverse_jacobian_determinant =
          work_item.isValid() ? affine_inverse_jacobian_determinant_array(work_item.bucketIndex(bucket)) : 0.0_r;
      for (Isize component_base = 0;
           component_base < SimulationControl::kConservedVariableNumber * SimulationControl::kDimension;
           component_base += Plan::kBatchSize) {
        if (work_item.isValid()) {
          const Device::MatrixView<const Real,
                                   SimulationControl::kConservedVariableNumber * SimulationControl::kDimension,
                                   VolumeElementTrait::kBasisFunctionNumber>
              volume_gradient_residual = variable_volume_gradient_residual_array.view(work_item.element_index_);
          for (Isize semi_tensor_node = work_item.local_thread_;
               semi_tensor_node < VolumeElementTrait::kBasisFunctionNumber;
               semi_tensor_node += WorkGroup::kThreadPerElement) {
            const Isize gmsh_node = VolumeElementTrait::kTensorToGmshNodeIndex[static_cast<Usize>(semi_tensor_node)];
#pragma unroll
            for (Isize local_component = 0; local_component < Plan::kBatchSize; local_component++) {
              buffer_a(local_component, semi_tensor_node) =
                  volume_gradient_residual(component_base + local_component, gmsh_node);
            }
          }
        }
        work_item.barrier();
        MassOperatorDevice<VolumeElementTrait>::template applyAffineMassInverseInShared<Plan::kBatchSize>(
            work_item, inverse_jacobian_determinant, shared_mass_inverse_1d, shared_mass_inverse_tri, buffer_a,
            buffer_b, shared_base);
        const Real corner_mass_inverse_1d = shared_mass_inverse_1d(0, 0);
#pragma clang loop unroll(disable)
        for (Usize face = 0; face < 2; face++) {
          const Isize face_index = static_cast<Isize>(face);
          VolumeElementSolverDevice::template projectRank1FaceGradientToShared<false, false, Plan::kStageFace>(
              work_item, bucket, nodal_adjacency_basis_function, variable_gradient_adjacency_quadrature_array,
              adjacency_normal_vector_array, face, component_base, shared_face, shared_face_projection);
          const Real face_lift_scale = work_item.isValid()
                                           ? (VolumeElementSolverDevice::getBR2StabilizationFactor(
                                                  br2_face_multiplier_array, work_item.element_index_, face_index) *
                                              corner_mass_inverse_1d * inverse_jacobian_determinant)
                                           : 0.0_r;
          MassOperatorDevice<VolumeElementTrait>::template applyAffineTriFaceOperatorInShared<Plan::kBatchSize>(
              work_item, face_index, shared_mass_inverse_tri, shared_face_projection,
              [&] [[gnu::always_inline]] (const Isize adjacency_node, const Isize semi_tensor_node) -> void {
#pragma unroll
                for (Isize local_component = 0; local_component < Plan::kBatchSize; local_component++) {
                  buffer_a(local_component, semi_tensor_node) +=
                      shared_face_projection(local_component, adjacency_node);
                }
              },
              [&] [[gnu::always_inline]] (const Isize adjacency_node, const Isize semi_tensor_node,
                                          const Device::StaticVector<Real, Plan::kBatchSize>& lift_sums) -> void {
                const Usize staging_base = Plan::kTriFaceWritebackOffset +
                                           static_cast<Usize>(work_item.local_element_ * Plan::kBatchTriFaceScalars);
#pragma unroll
                for (Isize local_component = 0; local_component < Plan::kBatchSize; local_component++) {
                  shared_buffer[staging_base + static_cast<Usize>(local_component * VolumeElementTrait::kNodeNumberTri +
                                                                  adjacency_node)] =
                      shared_base(local_component, semi_tensor_node) + face_lift_scale * lift_sums(local_component);
                }
              });
          VolumeElementSolverDevice::template writeStagedFaceGradientToGlobal<VolumeElementTrait::kNodeNumberTri,
                                                                              Plan::kBatchSize>(
              work_item, bucket, shared_buffer, Plan::kTriFaceWritebackOffset, face_index, component_base,
              variable_interface_gradient_basis_function_coefficient_array);
          work_item.barrier();
        }
#pragma clang loop unroll(disable)
        for (Usize face = 2; face < VolumeElementTrait::kAdjacencyNumber; face++) {
          const Isize face_index = static_cast<Isize>(face);
          VolumeElementSolverDevice::template projectRank1FaceGradientToShared<false, false, Plan::kStageFace>(
              work_item, bucket, nodal_adjacency_basis_function, variable_gradient_adjacency_quadrature_array,
              adjacency_normal_vector_array, face, component_base, shared_face, shared_face_projection);
          const Real face_lift_scale = work_item.isValid()
                                           ? (VolumeElementSolverDevice::getBR2StabilizationFactor(
                                                  br2_face_multiplier_array, work_item.element_index_, face_index) *
                                              inverse_jacobian_determinant)
                                           : 0.0_r;
          MassOperatorDevice<VolumeElementTrait>::template applyAffineQuadFaceOperatorInShared<Plan::kBatchSize>(
              work_item, face_index, shared_mass_inverse_1d, shared_mass_inverse_tri, shared_face_projection,
              Plan::kFaceTempOffset,
              [&] [[gnu::always_inline]] (const Isize adjacency_node, const Isize semi_tensor_node) -> void {
#pragma unroll
                for (Isize local_component = 0; local_component < Plan::kBatchSize; local_component++) {
                  buffer_a(local_component, semi_tensor_node) +=
                      shared_face_projection(local_component, adjacency_node);
                }
              },
              [&] [[gnu::always_inline]] (const Isize adjacency_node, const Isize semi_tensor_node,
                                          const Device::StaticVector<Real, Plan::kBatchSize>& lift_sums) -> void {
                const Usize staging_base = Plan::kQuadFaceWritebackOffset +
                                           static_cast<Usize>(work_item.local_element_ * Plan::kBatchQuadFaceScalars);
#pragma unroll
                for (Isize local_component = 0; local_component < Plan::kBatchSize; local_component++) {
                  shared_buffer[staging_base +
                                static_cast<Usize>(local_component * Plan::kQuadFaceNodeNumber + adjacency_node)] =
                      shared_base(local_component, semi_tensor_node) + face_lift_scale * lift_sums(local_component);
                }
              });
          VolumeElementSolverDevice::template writeStagedFaceGradientToGlobal<Plan::kQuadFaceNodeNumber,
                                                                              Plan::kBatchSize>(
              work_item, bucket, shared_buffer, Plan::kQuadFaceWritebackOffset, face_index, component_base,
              variable_interface_gradient_basis_function_coefficient_array);
          work_item.barrier();
        }
        const SharedBatch total_solution =
            MassOperatorDevice<VolumeElementTrait>::template applyAffineMassInverseInShared<Plan::kBatchSize>(
                work_item, inverse_jacobian_determinant, shared_mass_inverse_1d, shared_mass_inverse_tri, buffer_a,
                buffer_b);
        if (work_item.isValid()) {
          const Device::MatrixView<Real, SimulationControl::kConservedVariableNumber * SimulationControl::kDimension,
                                   VolumeElementTrait::kBasisFunctionNumber>
              variable_gradient_basis_function_coefficient =
                  variable_gradient_basis_function_coefficient_array.view(work_item.element_index_);
          for (Isize semi_tensor_node = work_item.local_thread_;
               semi_tensor_node < VolumeElementTrait::kBasisFunctionNumber;
               semi_tensor_node += WorkGroup::kThreadPerElement) {
            const Isize gmsh_node = VolumeElementTrait::kTensorToGmshNodeIndex[static_cast<Usize>(semi_tensor_node)];
#pragma unroll
            for (Isize local_component = 0; local_component < Plan::kBatchSize; local_component++) {
              variable_gradient_basis_function_coefficient(component_base + local_component, gmsh_node) =
                  total_solution(local_component, semi_tensor_node);
            }
          }
        }
        if constexpr (Plan::kBatchSize < SimulationControl::kConservedVariableNumber * SimulationControl::kDimension) {
          if (component_base + Plan::kBatchSize <
              SimulationControl::kConservedVariableNumber * SimulationControl::kDimension) {
            work_item.barrier();
          }
        }
      }
    });
  });
}

template <typename VolumeElementTrait, typename SimulationControl>
inline void
VolumeElementSolverDevice<VolumeElementTrait, SimulationControl>::updateAffineSimplexVolumeElementBR2Gradient(
    const VolumeElementMeshDevice<VolumeElementTrait>& volume_element_mesh, const ElementBucketRange bucket)
  requires IsSimplexElement<VolumeElementTrait>
{
  using Plan =
      AffineSimplexGradientPlan<VolumeElementTrait, SimulationControl::kConservedVariableNumber, ViscousFluxEnum::BR2>;
  using WorkGroup = Plan::WorkGroup;
  using SharedBatch = Plan::SharedBatch;
  using SharedFaceProjection = Plan::SharedFaceProjection;
  using SharedFace = Plan::SharedFace;
  const Device::DenseVectorView<const Real, VolumeElementTrait::kAllAdjacencyBasisValueNumber>
      nodal_adjacency_basis_function = volume_element_mesh.nodal_adjacency_basis_function_.view();
  const Device::DenseMatrixView<const Real, VolumeElementTrait::kBasisFunctionNumber,
                                VolumeElementTrait::kBasisFunctionNumber>
      reference_mass_matrix_inverse = volume_element_mesh.reference_mass_matrix_inverse_.view();
  const Device::ArrayView<const Real> affine_inverse_jacobian_determinant_array =
      volume_element_mesh.affine_inverse_jacobian_determinant_.view();
  const Device::ArrayView<const Real, SimulationControl::kConservedVariableNumber * SimulationControl::kDimension,
                          VolumeElementTrait::kBasisFunctionNumber>
      variable_volume_gradient_residual_array = this->variable_volume_gradient_residual_.view();
  const Device::FaceContiguousArrayView<const Real, VolumeElementTrait, SimulationControl::kConservedVariableNumber>
      variable_gradient_adjacency_quadrature_array = this->variable_gradient_adjacency_quadrature_.view();
  const Device::FaceContiguousArrayView<const Real, VolumeElementTrait, VolumeElementTrait::kDimension>
      adjacency_normal_vector_array = volume_element_mesh.adjacency_normal_vector_.view();
  [[maybe_unused]] const Device::ArrayView<const std::uint8_t, VolumeElementTrait::kAdjacencyNumber>
      br2_face_multiplier_array = volume_element_mesh.br2_face_multiplier_.view();
  const Device::FaceContiguousArrayView<Real, VolumeElementTrait,
                                        SimulationControl::kConservedVariableNumber * SimulationControl::kDimension,
                                        FaceExtentEnum::Node>
      variable_interface_gradient_basis_function_coefficient_array =
          this->variable_interface_gradient_basis_function_coefficient_.view();
  const Device::ArrayView<Real, SimulationControl::kConservedVariableNumber * SimulationControl::kDimension,
                          VolumeElementTrait::kBasisFunctionNumber>
      variable_gradient_basis_function_coefficient_array = this->variable_gradient_basis_function_coefficient_.view();
  queue.submit([&](sycl::handler& cgh) -> void {
    sycl::local_accessor<Real, 1> shared_buffer{sycl::range<1>{Plan::kSharedBufferSize}, cgh};
    cgh.parallel_for(WorkGroup::getNdRange(bucket.count_), [=] [[gnu::always_inline]] (sycl::nd_item<1> index) -> void {
      const typename WorkGroup::WorkItem work_item{index, bucket};
      SharedBatch shared_residual{shared_buffer, work_item.local_element_, Plan::kResidualOffset};
      SharedBatch shared_base{shared_buffer, work_item.local_element_, Plan::kBaseOffset};
      SharedFaceProjection shared_face_projection{shared_buffer, work_item.local_element_, Plan::kFaceProjectionOffset};
      [[maybe_unused]] const SharedFace shared_face{shared_buffer, Plan::kStageFace ? Plan::kFaceOffset : Usize{0}};
      const Real inverse_jacobian_determinant =
          work_item.isValid() ? affine_inverse_jacobian_determinant_array(work_item.bucketIndex(bucket)) : 0.0_r;
      for (Isize component_base = 0;
           component_base < SimulationControl::kConservedVariableNumber * SimulationControl::kDimension;
           component_base += Plan::kBatchSize) {
        if (work_item.isValid()) {
          Device::loadMatrixToShared(work_item, variable_volume_gradient_residual_array.view(work_item.element_index_),
                                     shared_residual, component_base);
        }
        work_item.barrier();
        if (work_item.isValid()) {
          for (Isize basis_index = work_item.local_thread_; basis_index < VolumeElementTrait::kBasisFunctionNumber;
               basis_index += WorkGroup::kThreadPerElement) {
            Device::StaticVector<Real, Plan::kBatchSize> base_sums;
            MassOperatorDevice<VolumeElementTrait>::multiplySharedBySymmetricDenseColumn(
                shared_residual, reference_mass_matrix_inverse, basis_index, base_sums);
#pragma unroll
            for (Isize local_component = 0; local_component < Plan::kBatchSize; local_component++) {
              shared_base(local_component, basis_index) = base_sums(local_component) * inverse_jacobian_determinant;
            }
          }
        }
        work_item.barrier();
#pragma clang loop unroll(disable)
        for (Usize face = 0; face < VolumeElementTrait::kAdjacencyNumber; face++) {
          const Isize face_index = static_cast<Isize>(face);
          const Isize node_start = VolumeElementTrait::kAdjacencyNodeSequence[face];
          VolumeElementSolverDevice::template projectRank1FaceGradientToShared<false, false, Plan::kStageFace>(
              work_item, bucket, nodal_adjacency_basis_function, variable_gradient_adjacency_quadrature_array,
              adjacency_normal_vector_array, face, component_base, shared_face, shared_face_projection);
          Device::StaticVector<Real, Plan::kComponentGroup> face_gradient_values;
          if (work_item.isValid()) {
            const Isize task = work_item.local_thread_;
            if (task < Plan::kLiftTaskCount) {
              const Isize face_node_a = task % VolumeElementTrait::kMaxAdjacencyNodeNumber;
              const Isize component_group = task / VolumeElementTrait::kMaxAdjacencyNodeNumber;
              const Isize component_start = component_group * Plan::kComponentGroup;
              const Isize volume_node_a =
                  VolumeElementTrait::kPerAdjacencyNodeIndex[static_cast<Usize>(node_start + face_node_a)];
              VolumeElementSolverDevice::template forEachValidSingleSlotComponent<Plan::kComponentGroup,
                                                                                  Plan::kBatchSize>(
                  component_start,
                  [&] [[gnu::always_inline]] (const Isize /*delta_component*/, const Isize local_component) -> void {
                    shared_residual(local_component, volume_node_a) +=
                        shared_face_projection(local_component, face_node_a);
                  });
              Device::StaticVector<Real, Plan::kComponentGroup> lift_sums;
              lift_sums.setZero();
#pragma clang loop unroll_count(4)
              for (Isize face_node_b = 0; face_node_b < VolumeElementTrait::kMaxAdjacencyNodeNumber; face_node_b++) {
                const Isize volume_node_b =
                    VolumeElementTrait::kPerAdjacencyNodeIndex[static_cast<Usize>(node_start + face_node_b)];
                const Real mass_inverse = reference_mass_matrix_inverse(volume_node_a, volume_node_b);
                VolumeElementSolverDevice::template forEachValidSingleSlotComponent<Plan::kComponentGroup,
                                                                                    Plan::kBatchSize>(
                    component_start,
                    [&] [[gnu::always_inline]] (const Isize delta_component, const Isize local_component) -> void {
                      lift_sums(delta_component) += shared_face_projection(local_component, face_node_b) * mass_inverse;
                    });
              }
              const Real face_lift_scale = VolumeElementSolverDevice::getBR2StabilizationFactor(
                                               br2_face_multiplier_array, work_item.element_index_, face_index) *
                                           inverse_jacobian_determinant;
              VolumeElementSolverDevice::template forEachValidSingleSlotComponent<Plan::kComponentGroup,
                                                                                  Plan::kBatchSize>(
                  component_start,
                  [&] [[gnu::always_inline]] (const Isize delta_component, const Isize local_component) -> void {
                    face_gradient_values(delta_component) =
                        shared_base(local_component, volume_node_a) + face_lift_scale * lift_sums(delta_component);
                  });
            }
          }
          // Repurpose shared_face_projection storage as per-element row-major staging for coalesced G_face writeback.
          work_item.barrier();
          if (work_item.isValid()) {
            const Isize task = work_item.local_thread_;
            if (task < Plan::kLiftTaskCount) {
              const Isize face_node_a = task % VolumeElementTrait::kMaxAdjacencyNodeNumber;
              const Isize component_group = task / VolumeElementTrait::kMaxAdjacencyNodeNumber;
              const Isize component_start = component_group * Plan::kComponentGroup;
              const Usize staging_base =
                  Plan::kFaceProjectionOffset + static_cast<Usize>(work_item.local_element_ * Plan::kBatchFaceScalars);
              VolumeElementSolverDevice::template forEachValidSingleSlotComponent<Plan::kComponentGroup,
                                                                                  Plan::kBatchSize>(
                  component_start,
                  [&] [[gnu::always_inline]] (const Isize delta_component, const Isize local_component) -> void {
                    shared_buffer[staging_base +
                                  static_cast<Usize>(local_component * VolumeElementTrait::kMaxAdjacencyNodeNumber +
                                                     face_node_a)] = face_gradient_values(delta_component);
                  });
            }
          }
          work_item.barrier();
          VolumeElementSolverDevice::template writeStagedFaceGradientToGlobal<
              VolumeElementTrait::kMaxAdjacencyNodeNumber, Plan::kBatchSize>(
              work_item, bucket, shared_buffer, Plan::kFaceProjectionOffset, face_index, component_base,
              variable_interface_gradient_basis_function_coefficient_array);
          work_item.barrier();
        }
        // Apply M_E^{-1} to the accumulated total residual R_total = R_base + sum_f E_f P_f.
        if (work_item.isValid()) {
          const Device::MatrixView<Real, SimulationControl::kConservedVariableNumber * SimulationControl::kDimension,
                                   VolumeElementTrait::kBasisFunctionNumber>
              variable_gradient_basis_function_coefficient =
                  variable_gradient_basis_function_coefficient_array.view(work_item.element_index_);
          for (Isize basis_index = work_item.local_thread_; basis_index < VolumeElementTrait::kBasisFunctionNumber;
               basis_index += WorkGroup::kThreadPerElement) {
            Device::StaticVector<Real, Plan::kBatchSize> total_sums;
            MassOperatorDevice<VolumeElementTrait>::multiplySharedBySymmetricDenseColumn(
                shared_residual, reference_mass_matrix_inverse, basis_index, total_sums);
#pragma unroll
            for (Isize local_component = 0; local_component < Plan::kBatchSize; local_component++) {
              variable_gradient_basis_function_coefficient(component_base + local_component, basis_index) =
                  total_sums(local_component) * inverse_jacobian_determinant;
            }
          }
        }
        if constexpr (Plan::kBatchSize < SimulationControl::kConservedVariableNumber * SimulationControl::kDimension) {
          if (component_base + Plan::kBatchSize <
              SimulationControl::kConservedVariableNumber * SimulationControl::kDimension) {
            work_item.barrier();
          }
        }
      }
    });
  });
}

template <typename VolumeElementTrait, typename SimulationControl>
inline void VolumeElementSolverDevice<VolumeElementTrait, SimulationControl>::
    assembleRecursiveWoodburyVolumeElementBR1GradientResidual(
        const VolumeElementMeshDevice<VolumeElementTrait>& volume_element_mesh, const ElementBucketRange bucket)
  requires UsesRecursiveWoodburyMassInverse<VolumeElementTrait>
{
  using Plan = BR1FaceProjectionPlan<VolumeElementTrait, SimulationControl::kConservedVariableNumber>;
  using WorkGroup = Plan::WorkGroup;
  using SharedFaceProjection = Plan::SharedFaceProjection;
  using SharedFace = Plan::SharedFace;
  const Device::DenseVectorView<const Real, VolumeElementTrait::kAllAdjacencyBasisValueNumber>
      nodal_adjacency_basis_function = volume_element_mesh.nodal_adjacency_basis_function_.view();
  const Device::ArrayView<const Real, SimulationControl::kConservedVariableNumber * SimulationControl::kDimension,
                          VolumeElementTrait::kBasisFunctionNumber>
      variable_volume_gradient_residual_array = this->variable_volume_gradient_residual_.view();
  const Device::FaceContiguousArrayView<const Real, VolumeElementTrait, SimulationControl::kConservedVariableNumber>
      variable_gradient_adjacency_quadrature_array = this->variable_gradient_adjacency_quadrature_.view();
  const Device::FaceContiguousArrayView<const Real, VolumeElementTrait, VolumeElementTrait::kDimension>
      adjacency_normal_vector_array = volume_element_mesh.adjacency_normal_vector_.view();
  const Device::ArrayView<Real, SimulationControl::kConservedVariableNumber * SimulationControl::kDimension,
                          VolumeElementTrait::kBasisFunctionNumber>
      variable_gradient_basis_function_coefficient_array = this->variable_gradient_basis_function_coefficient_.view();
  queue.submit([&](sycl::handler& cgh) -> void {
    sycl::local_accessor<Real, 1> shared_buffer{sycl::range<1>{Plan::kSharedBufferSize}, cgh};
    cgh.parallel_for(WorkGroup::getNdRange(bucket.count_), [=] [[gnu::always_inline]] (sycl::nd_item<1> index) -> void {
      const typename WorkGroup::WorkItem work_item{index, bucket};
      SharedFaceProjection shared_face_projection{shared_buffer, work_item.local_element_, Plan::kFaceProjectionOffset};
      [[maybe_unused]] const SharedFace shared_face{shared_buffer, Plan::kStageFace ? Plan::kFaceOffset : Usize{0}};
      // Accumulate sum_f E_f p_f in registers to eliminate initial r_b copy and scattered global RMW across faces.
      Device::StaticMatrix<Real, SimulationControl::kConservedVariableNumber * SimulationControl::kDimension,
                           Plan::kNodesPerThread>
          face_residual_sum;
      face_residual_sum.setZero();
#pragma clang loop unroll(disable)
      for (Usize face = 0; face < VolumeElementTrait::kAdjacencyNumber; face++) {
        VolumeElementSolverDevice::template projectRank1FaceGradientToShared<false, false, Plan::kStageFace>(
            work_item, bucket, nodal_adjacency_basis_function, variable_gradient_adjacency_quadrature_array,
            adjacency_normal_vector_array, face, 0, shared_face, shared_face_projection);
        if (work_item.isValid()) {
          VolumeElementSolverDevice::accumulateFaceProjectionToThreadResidual(
              work_item, static_cast<Isize>(face), shared_face_projection, face_residual_sum);
        }
        if (face + 1 < VolumeElementTrait::kAdjacencyNumber) {
          work_item.barrier();
        }
      }
      VolumeElementSolverDevice::writeVolumePlusFaceResidual(work_item, variable_volume_gradient_residual_array,
                                                             face_residual_sum,
                                                             variable_gradient_basis_function_coefficient_array);
    });
  });
}

template <typename VolumeElementTrait, typename SimulationControl>
inline void
VolumeElementSolverDevice<VolumeElementTrait, SimulationControl>::assembleRecursiveWoodburyVolumeElementBR2FaceGradient(
    const VolumeElementMeshDevice<VolumeElementTrait>& volume_element_mesh, const ElementBucketRange bucket)
  requires UsesRecursiveWoodburyMassInverse<VolumeElementTrait>
{
  using Layout = RecursiveWoodburyLayout<VolumeElementTrait>;
  using Plan = RecursiveWoodburyBR2LiftPlan<VolumeElementTrait, SimulationControl::kConservedVariableNumber>;
  using WorkGroup = Plan::WorkGroup;
  using SharedFaceProjection = Plan::SharedFaceProjection;
  using SharedFaceOperator = Plan::SharedFaceOperator;
  using SharedFace = Plan::SharedFace;
  const Device::DenseVectorView<const Real, VolumeElementTrait::kAllAdjacencyBasisValueNumber>
      nodal_adjacency_basis_function = volume_element_mesh.nodal_adjacency_basis_function_.view();
  const Device::ArrayView<const Real, Layout::kFaceOperatorScalars> recursive_woodbury_face_operator_array =
      volume_element_mesh.recursive_woodbury_face_operator_.view();
  const Device::ArrayView<const Real, SimulationControl::kConservedVariableNumber * SimulationControl::kDimension,
                          VolumeElementTrait::kBasisFunctionNumber>
      variable_volume_gradient_residual_array = this->variable_volume_gradient_residual_.view();
  const Device::FaceContiguousArrayView<const Real, VolumeElementTrait, SimulationControl::kConservedVariableNumber>
      variable_gradient_adjacency_quadrature_array = this->variable_gradient_adjacency_quadrature_.view();
  const Device::FaceContiguousArrayView<const Real, VolumeElementTrait, VolumeElementTrait::kDimension>
      adjacency_normal_vector_array = volume_element_mesh.adjacency_normal_vector_.view();
  [[maybe_unused]] const Device::ArrayView<const std::uint8_t, VolumeElementTrait::kAdjacencyNumber>
      br2_face_multiplier_array = volume_element_mesh.br2_face_multiplier_.view();
  const Device::FaceContiguousArrayView<Real, VolumeElementTrait,
                                        SimulationControl::kConservedVariableNumber * SimulationControl::kDimension,
                                        FaceExtentEnum::Node>
      variable_interface_gradient_basis_function_coefficient_array =
          this->variable_interface_gradient_basis_function_coefficient_.view();
  const Device::ArrayView<Real, SimulationControl::kConservedVariableNumber * SimulationControl::kDimension,
                          VolumeElementTrait::kBasisFunctionNumber>
      variable_gradient_basis_function_coefficient_array = this->variable_gradient_basis_function_coefficient_.view();
  queue.submit([&](sycl::handler& cgh) -> void {
    sycl::local_accessor<Real, 1> shared_buffer{sycl::range<1>{Plan::kSharedBufferSize}, cgh};
    cgh.parallel_for(WorkGroup::getNdRange(bucket.count_), [=] [[gnu::always_inline]] (sycl::nd_item<1> index) -> void {
      const typename WorkGroup::WorkItem work_item{index, bucket};
      const Isize local_id = work_item.localId();
      const Isize group_element_base = work_item.groupElementBase();
      SharedFaceProjection shared_face_projection{shared_buffer, work_item.local_element_, Plan::kFaceProjectionOffset};
      SharedFaceOperator shared_face_operator{shared_buffer, work_item.local_element_, Plan::kFaceOperatorOffset};
      [[maybe_unused]] const SharedFace shared_face{shared_buffer, Plan::kStageFace ? Plan::kFaceOffset : Usize{0}};
      Device::StaticMatrix<Real, SimulationControl::kConservedVariableNumber * SimulationControl::kDimension,
                           Plan::kNodesPerThread>
          face_residual_sum;
      face_residual_sum.setZero();
      constexpr Isize kTotalComponents{SimulationControl::kConservedVariableNumber * SimulationControl::kDimension};
#pragma clang loop unroll(disable)
      for (Usize face = 0; face < VolumeElementTrait::kAdjacencyNumber; face++) {
        const Isize face_index = static_cast<Isize>(face);
        const Isize face_operator_offset = Layout::offsetFaceOperator(face_index);
        const Isize node_start = VolumeElementTrait::kAdjacencyNodeSequence[face];
        // Cooperatively load packed H_f into SMEM; synchronized by projectRank1FaceGradientToShared's trailing barrier.
        constexpr Isize kTotalOperatorScalars = WorkGroup::kElementBlock * Layout::kFaceOperatorBlockScalars;
        for (Isize entry_index = local_id; entry_index < kTotalOperatorScalars;
             entry_index += WorkGroup::kWorkGroupSize) {
          const Isize local_element = entry_index % WorkGroup::kElementBlock;
          const Isize scalar_index = entry_index / WorkGroup::kElementBlock;
          const Isize bucket_element = group_element_base + local_element;
          SharedFaceOperator target_operator{shared_buffer, local_element, Plan::kFaceOperatorOffset};
          target_operator(0, scalar_index) =
              (bucket_element < bucket.count_)
                  ? recursive_woodbury_face_operator_array.view(bucket.bucket_offset_ +
                                                                bucket_element)(face_operator_offset + scalar_index)
                  : 0.0_r;
        }
        VolumeElementSolverDevice::template projectRank1FaceGradientToShared<false, false, Plan::kStageFace>(
            work_item, bucket, nodal_adjacency_basis_function, variable_gradient_adjacency_quadrature_array,
            adjacency_normal_vector_array, face, 0, shared_face, shared_face_projection);
        Device::StaticVector<Real, Plan::kComponentGroup> face_gradient_values;
        if (work_item.isValid()) {
          VolumeElementSolverDevice::accumulateFaceProjectionToThreadResidual(
              work_item, face_index, shared_face_projection, face_residual_sum);
          // Single-slot H_f * p_f with face_node_a innermost keeps component_group warp-uniform for conflict-free
          // shared_face_projection broadcasts.
          const Isize task = work_item.local_thread_;
          if (task < Plan::kLiftTaskCount) {
            const Isize face_node_a = task % Layout::kFaceNodeNumber;
            const Isize component_group = task / Layout::kFaceNodeNumber;
            const Isize component_start = component_group * Plan::kComponentGroup;
            const Isize volume_gmsh_node =
                VolumeElementTrait::kPerAdjacencyNodeIndex[static_cast<Usize>(node_start + face_node_a)];
            Device::StaticVector<Real, Plan::kComponentGroup> lift_sums;
            lift_sums.setZero();
#pragma clang loop unroll_count(4)
            for (Isize face_node_b = 0; face_node_b < Layout::kFaceNodeNumber; face_node_b++) {
              const Real operator_value = shared_face_operator(0, packedSymmetricIndex(face_node_a, face_node_b));
              VolumeElementSolverDevice::template forEachValidSingleSlotComponent<Plan::kComponentGroup,
                                                                                  kTotalComponents>(
                  component_start,
                  [&] [[gnu::always_inline]] (const Isize delta_component, const Isize component) -> void {
                    lift_sums(delta_component) += shared_face_projection(component, face_node_b) * operator_value;
                  });
            }
            // Read-only g_b stored in variable_gradient_basis_function_coefficient_ by the preceding base solve.
            const Device::MatrixView<const Real,
                                     SimulationControl::kConservedVariableNumber * SimulationControl::kDimension,
                                     VolumeElementTrait::kBasisFunctionNumber>
                base_gradient = variable_gradient_basis_function_coefficient_array.view(work_item.element_index_);
            const Real stabilization_factor = VolumeElementSolverDevice::getBR2StabilizationFactor(
                br2_face_multiplier_array, work_item.element_index_, face_index);
            VolumeElementSolverDevice::template forEachValidSingleSlotComponent<Plan::kComponentGroup,
                                                                                kTotalComponents>(
                component_start,
                [&] [[gnu::always_inline]] (const Isize delta_component, const Isize component) -> void {
                  face_gradient_values(delta_component) =
                      base_gradient(component, volume_gmsh_node) + stabilization_factor * lift_sums(delta_component);
                });
          }
        }
        // Repurpose shared_face_projection storage as per-element row-major staging for coalesced G_face writeback.
        work_item.barrier();
        if (work_item.isValid()) {
          const Isize task = work_item.local_thread_;
          if (task < Plan::kLiftTaskCount) {
            const Isize face_node_a = task % Layout::kFaceNodeNumber;
            const Isize component_group = task / Layout::kFaceNodeNumber;
            const Isize component_start = component_group * Plan::kComponentGroup;
            const Usize staging_base =
                Plan::kFaceProjectionOffset + static_cast<Usize>(work_item.local_element_ * Plan::kFaceScalars);
            VolumeElementSolverDevice::template forEachValidSingleSlotComponent<Plan::kComponentGroup,
                                                                                kTotalComponents>(
                component_start,
                [&] [[gnu::always_inline]] (const Isize delta_component, const Isize component) -> void {
                  shared_buffer[staging_base + static_cast<Usize>(component * Layout::kFaceNodeNumber + face_node_a)] =
                      face_gradient_values(delta_component);
                });
          }
        }
        work_item.barrier();
        VolumeElementSolverDevice::template writeStagedFaceGradientToGlobal<Layout::kFaceNodeNumber, kTotalComponents>(
            work_item, bucket, shared_buffer, Plan::kFaceProjectionOffset, face_index, 0,
            variable_interface_gradient_basis_function_coefficient_array);
        work_item.barrier();
      }
      // Write r_total = r_b + sum_f E_f p_f to variable_gradient_basis_function_coefficient_ for the final solve.
      VolumeElementSolverDevice::writeVolumePlusFaceResidual(work_item, variable_volume_gradient_residual_array,
                                                             face_residual_sum,
                                                             variable_gradient_basis_function_coefficient_array);
    });
  });
}

template <typename VolumeElementTrait, typename SimulationControl>
template <bool ReadFromGradientOutput>
inline void
VolumeElementSolverDevice<VolumeElementTrait, SimulationControl>::solveRecursiveWoodburyVolumeElementGradientBatch(
    const VolumeElementMeshDevice<VolumeElementTrait>& volume_element_mesh, const ElementBucketRange bucket)
  requires UsesRecursiveWoodburyMassInverse<VolumeElementTrait>
{
  using Layout = RecursiveWoodburyLayout<VolumeElementTrait>;
  using Plan = RecursiveWoodburyGradientSolvePlan<VolumeElementTrait, SimulationControl::kConservedVariableNumber *
                                                                          SimulationControl::kDimension>;
  using Workspace = RecursiveWoodburyWorkspace<VolumeElementTrait, Plan>;
  using WorkGroup = Plan::WorkGroup;
  const Device::DenseMatrixView<const Real, VolumeElementTrait::kNodeNumber1d, VolumeElementTrait::kNodeNumber1d>
      transform_1d = volume_element_mesh.recursive_woodbury_transform_1d_.view();
  const Device::ArrayView<const Real, Layout::kBaseScalars> recursive_woodbury_factor_array =
      volume_element_mesh.recursive_woodbury_factor_.view();
  const Device::ArrayView<const Real, SimulationControl::kConservedVariableNumber * SimulationControl::kDimension,
                          VolumeElementTrait::kBasisFunctionNumber>
      source_array = [&]()
      -> Device::ArrayView<const Real, SimulationControl::kConservedVariableNumber * SimulationControl::kDimension,
                           VolumeElementTrait::kBasisFunctionNumber> {
    if constexpr (ReadFromGradientOutput) {
      return std::as_const(this->variable_gradient_basis_function_coefficient_).view();
    } else {
      return std::as_const(this->variable_volume_gradient_residual_).view();
    }
  }();
  const Device::ArrayView<Real, SimulationControl::kConservedVariableNumber * SimulationControl::kDimension,
                          VolumeElementTrait::kBasisFunctionNumber>
      variable_gradient_basis_function_coefficient_array = this->variable_gradient_basis_function_coefficient_.view();
  queue.submit([&](sycl::handler& cgh) -> void {
    sycl::local_accessor<Real, 1> shared_buffer{sycl::range<1>{Plan::kSharedBufferSize}, cgh};
    cgh.parallel_for(
        WorkGroup::getNdRange(bucket.count_),
        [=] [[gnu::always_inline]] (sycl::nd_item<1> index) [[sycl::reqd_work_group_size(
            WorkGroup::kWorkGroupSize)]] [[sycl::reqd_sub_group_size(32)]] -> void {
          const typename WorkGroup::WorkItem work_item{index, bucket};
          const Workspace workspace{shared_buffer, work_item.local_element_};
          MassOperatorDevice<VolumeElementTrait>::loadRecursiveWoodburySharedTail(
              work_item, bucket, recursive_woodbury_factor_array, workspace);
          workspace.transform1d().load(work_item, transform_1d);
          RecursiveWoodburyThreadFactors<VolumeElementTrait> thread_factors;
          MassOperatorDevice<VolumeElementTrait>::loadRecursiveWoodburyThreadFactors(
              work_item, bucket, recursive_woodbury_factor_array, thread_factors);
          work_item.barrier();
          if constexpr (VolumeElementTrait::kDimension == 2) {
#pragma clang loop unroll(disable)
            for (Isize component = 0;
                 component < SimulationControl::kConservedVariableNumber * SimulationControl::kDimension; component++) {
              Device::StaticVector<Real, VolumeElementTrait::kNodeNumber1d> rhs_vector;
              rhs_vector.setZero();
              const Isize base_tensor_node = VolumeElementTrait::kNodeNumber1d * work_item.node_j_;
              if (work_item.isValid()) {
                const Device::MatrixView<const Real,
                                         SimulationControl::kConservedVariableNumber * SimulationControl::kDimension,
                                         VolumeElementTrait::kBasisFunctionNumber>
                    source_view = source_array.view(work_item.element_index_);
#pragma unroll
                for (Isize node_i = 0; node_i < VolumeElementTrait::kNodeNumber1d; node_i++) {
                  const Isize gmsh_node =
                      VolumeElementTrait::kTensorToGmshNodeIndex[static_cast<Usize>(base_tensor_node + node_i)];
                  rhs_vector(node_i) = source_view(component, gmsh_node);
                }
              }
              Device::StaticVector<Real, VolumeElementTrait::kNodeNumber1d> solution_vector;
              MassOperatorDevice<VolumeElementTrait>::solveRecursiveWoodbury2dSingle(
                  work_item, thread_factors, workspace, rhs_vector, solution_vector);
              if (work_item.isValid()) {
                const Device::MatrixView<Real,
                                         SimulationControl::kConservedVariableNumber * SimulationControl::kDimension,
                                         VolumeElementTrait::kBasisFunctionNumber>
                    output_view = variable_gradient_basis_function_coefficient_array.view(work_item.element_index_);
#pragma unroll
                for (Isize node_i = 0; node_i < VolumeElementTrait::kNodeNumber1d; node_i++) {
                  const Isize gmsh_node =
                      VolumeElementTrait::kTensorToGmshNodeIndex[static_cast<Usize>(base_tensor_node + node_i)];
                  output_view(component, gmsh_node) = solution_vector(node_i);
                }
              }
            }
          } else if constexpr (VolumeElementTrait::kDimension == 3) {
            typename Workspace::SharedBatchVector shared_vector = workspace.vector();
            const Isize base_tensor_node = VolumeElementTrait::kNodeNumber1d *
                                           (work_item.node_j_ + VolumeElementTrait::kNodeNumber1d * work_item.node_k_);
#pragma clang loop unroll(disable)
            for (Isize component_base = 0;
                 component_base < SimulationControl::kConservedVariableNumber * SimulationControl::kDimension;
                 component_base += Plan::kBatchSize) {
              if (work_item.isValid()) {
                const Device::MatrixView<const Real,
                                         SimulationControl::kConservedVariableNumber * SimulationControl::kDimension,
                                         VolumeElementTrait::kBasisFunctionNumber>
                    source_view = source_array.view(work_item.element_index_);
#pragma clang loop unroll(disable)
                for (Isize batch = 0; batch < Plan::kBatchSize; batch++) {
#pragma unroll
                  for (Isize node_i = 0; node_i < VolumeElementTrait::kNodeNumber1d; node_i++) {
                    const Isize tensor_node = base_tensor_node + node_i;
                    const Isize gmsh_node = VolumeElementTrait::kTensorToGmshNodeIndex[static_cast<Usize>(tensor_node)];
                    shared_vector(batch, tensor_node) = source_view(component_base + batch, gmsh_node);
                  }
                }
              }
              work_item.barrier();
              MassOperatorDevice<VolumeElementTrait>::solveRecursiveWoodbury3dBatch(
                  work_item, bucket, recursive_woodbury_factor_array, thread_factors, workspace,
                  [&] [[gnu::always_inline]] (
                      const Isize batch_index,
                      const Device::StaticVector<Real, VolumeElementTrait::kNodeNumber1d>& solution_vector) -> void {
                    const Device::MatrixView<
                        Real, SimulationControl::kConservedVariableNumber * SimulationControl::kDimension,
                        VolumeElementTrait::kBasisFunctionNumber>
                        output_view = variable_gradient_basis_function_coefficient_array.view(work_item.element_index_);
#pragma unroll
                    for (Isize node_i = 0; node_i < VolumeElementTrait::kNodeNumber1d; node_i++) {
                      const Isize gmsh_node =
                          VolumeElementTrait::kTensorToGmshNodeIndex[static_cast<Usize>(base_tensor_node + node_i)];
                      output_view(component_base + batch_index, gmsh_node) = solution_vector(node_i);
                    }
                  });
              if (component_base + Plan::kBatchSize <
                  SimulationControl::kConservedVariableNumber * SimulationControl::kDimension) {
                work_item.barrier();
              }
            }
          }
        });
  });
}

template <typename VolumeElementTrait, typename SimulationControl>
template <bool IsAffine>
inline void VolumeElementSolverDevice<VolumeElementTrait, SimulationControl>::updateDenseVolumeElementBR1Gradient(
    const VolumeElementMeshDevice<VolumeElementTrait>& volume_element_mesh, const ElementBucketRange bucket)
  requires(!UsesRecursiveWoodburyMassInverse<VolumeElementTrait> && (!IsAffine || IsSimplexElement<VolumeElementTrait>))
{
  using Plan = decltype([]() consteval {
    if constexpr (IsAffine) {
      return std::type_identity<AffineSimplexGradientPlan<
          VolumeElementTrait, SimulationControl::kConservedVariableNumber, ViscousFluxEnum::BR1>>{};
    } else {
      return std::type_identity<
          DenseBR1GradientPlan<VolumeElementTrait, SimulationControl::kConservedVariableNumber>>{};
    }
  }())::type;
  using WorkGroup = Plan::WorkGroup;
  using SharedResidual = Plan::SharedResidual;
  using SharedFace = Plan::SharedFace;
  const Device::DenseVectorView<const Real, VolumeElementTrait::kAllAdjacencyBasisValueNumber>
      nodal_adjacency_basis_function = volume_element_mesh.nodal_adjacency_basis_function_.view();
  [[maybe_unused]] Device::DenseMatrixView<const Real, VolumeElementTrait::kBasisFunctionNumber,
                                           VolumeElementTrait::kBasisFunctionNumber> reference_mass_matrix_inverse;
  [[maybe_unused]] Device::ArrayView<const Real> affine_inverse_jacobian_determinant_array;
  [[maybe_unused]] Device::ArrayView<const Real, VolumeElementTrait::kBasisFunctionNumber,
                                     VolumeElementTrait::kBasisFunctionNumber> local_mass_matrix_inverse_array;
  if constexpr (IsAffine) {
    reference_mass_matrix_inverse = volume_element_mesh.reference_mass_matrix_inverse_.view();
    affine_inverse_jacobian_determinant_array = volume_element_mesh.affine_inverse_jacobian_determinant_.view();
  } else {
    local_mass_matrix_inverse_array = volume_element_mesh.local_mass_matrix_inverse_.view();
  }
  const Device::ArrayView<const Real, SimulationControl::kConservedVariableNumber * SimulationControl::kDimension,
                          VolumeElementTrait::kBasisFunctionNumber>
      variable_volume_gradient_residual_array = this->variable_volume_gradient_residual_.view();
  const Device::FaceContiguousArrayView<const Real, VolumeElementTrait, SimulationControl::kConservedVariableNumber>
      variable_gradient_adjacency_quadrature_array = this->variable_gradient_adjacency_quadrature_.view();
  const Device::FaceContiguousArrayView<const Real, VolumeElementTrait, VolumeElementTrait::kDimension>
      adjacency_normal_vector_array = volume_element_mesh.adjacency_normal_vector_.view();
  const Device::ArrayView<Real, SimulationControl::kConservedVariableNumber * SimulationControl::kDimension,
                          VolumeElementTrait::kBasisFunctionNumber>
      variable_gradient_basis_function_coefficient_array = this->variable_gradient_basis_function_coefficient_.view();
  queue.submit([&](sycl::handler& cgh) -> void {
    sycl::local_accessor<Real, 1> shared_buffer{sycl::range<1>{Plan::kSharedBufferSize}, cgh};
    cgh.parallel_for(WorkGroup::getNdRange(bucket.count_), [=] [[gnu::always_inline]] (sycl::nd_item<1> index) -> void {
      const typename WorkGroup::WorkItem work_item{index, bucket};
      SharedResidual shared_residual{shared_buffer, work_item.local_element_, Plan::kResidualOffset};
      [[maybe_unused]] const SharedFace shared_face{shared_buffer, Plan::kStageFace ? Plan::kFaceOffset : Usize{0}};
      [[maybe_unused]] Real inverse_jacobian_determinant = 1.0_r;
      if constexpr (IsAffine) {
        if (work_item.isValid()) {
          inverse_jacobian_determinant = affine_inverse_jacobian_determinant_array(work_item.bucketIndex(bucket));
        }
      }
      for (Isize component_base = 0;
           component_base < SimulationControl::kConservedVariableNumber * SimulationControl::kDimension;
           component_base += Plan::kBatchSize) {
        if (work_item.isValid()) {
          Device::loadMatrixToShared(work_item, variable_volume_gradient_residual_array.view(work_item.element_index_),
                                     shared_residual, component_base);
        }
        work_item.barrier();
#pragma clang loop unroll(disable)
        for (Usize face = 0; face < VolumeElementTrait::kAdjacencyNumber; face++) {
          VolumeElementSolverDevice::template projectRank1FaceGradientToShared<true, false, Plan::kStageFace>(
              work_item, bucket, nodal_adjacency_basis_function, variable_gradient_adjacency_quadrature_array,
              adjacency_normal_vector_array, face, component_base, shared_face, shared_residual);
        }
        if (work_item.isValid()) {
          [[maybe_unused]] Device::MatrixView<const Real, VolumeElementTrait::kBasisFunctionNumber,
                                              VolumeElementTrait::kBasisFunctionNumber> local_mass_matrix_inverse;
          if constexpr (!IsAffine) {
            local_mass_matrix_inverse = local_mass_matrix_inverse_array.view(work_item.bucketIndex(bucket));
          }
          const Device::MatrixView<Real, SimulationControl::kConservedVariableNumber * SimulationControl::kDimension,
                                   VolumeElementTrait::kBasisFunctionNumber>
              variable_gradient_basis_function_coefficient =
                  variable_gradient_basis_function_coefficient_array.view(work_item.element_index_);
          for (Isize basis_index = work_item.local_thread_; basis_index < VolumeElementTrait::kBasisFunctionNumber;
               basis_index += WorkGroup::kThreadPerElement) {
            Device::StaticVector<Real, Plan::kBatchSize> mass_sums;
            if constexpr (IsAffine) {
              MassOperatorDevice<VolumeElementTrait>::multiplySharedBySymmetricDenseColumn(
                  shared_residual, reference_mass_matrix_inverse, basis_index, mass_sums);
            } else {
              Device::multiplySharedByMatrixColumn(shared_residual, local_mass_matrix_inverse, basis_index, mass_sums);
            }
#pragma unroll
            for (Isize local_component = 0; local_component < Plan::kBatchSize; local_component++) {
              if constexpr (IsAffine) {
                variable_gradient_basis_function_coefficient(component_base + local_component, basis_index) =
                    mass_sums(local_component) * inverse_jacobian_determinant;
              } else {
                variable_gradient_basis_function_coefficient(component_base + local_component, basis_index) =
                    mass_sums(local_component);
              }
            }
          }
        }
        if constexpr (Plan::kBatchSize < SimulationControl::kConservedVariableNumber * SimulationControl::kDimension) {
          if (component_base + Plan::kBatchSize <
              SimulationControl::kConservedVariableNumber * SimulationControl::kDimension) {
            work_item.barrier();
          }
        }
      }
    });
  });
}

template <typename VolumeElementTrait, typename SimulationControl>
inline void VolumeElementSolverDevice<VolumeElementTrait, SimulationControl>::updateDenseVolumeElementBR2Gradient(
    const VolumeElementMeshDevice<VolumeElementTrait>& volume_element_mesh, const ElementBucketRange bucket)
  requires(!UsesRecursiveWoodburyMassInverse<VolumeElementTrait>)
{
  using Plan = DenseBR2GradientPlan<VolumeElementTrait, SimulationControl::kConservedVariableNumber>;
  using WorkGroup = Plan::WorkGroup;
  using SharedVolume = Plan::SharedVolume;
  using SharedFaceProjection = Plan::SharedFaceProjection;
  using SharedFace = Plan::SharedFace;
  const Device::DenseVectorView<const Real, VolumeElementTrait::kAllAdjacencyBasisValueNumber>
      nodal_adjacency_basis_function = volume_element_mesh.nodal_adjacency_basis_function_.view();
  const Device::ArrayView<const Real, VolumeElementTrait::kBasisFunctionNumber,
                          VolumeElementTrait::kBasisFunctionNumber>
      local_mass_matrix_inverse_array = volume_element_mesh.local_mass_matrix_inverse_.view();
  const Device::ArrayView<const Real, SimulationControl::kConservedVariableNumber * SimulationControl::kDimension,
                          VolumeElementTrait::kBasisFunctionNumber>
      variable_volume_gradient_residual_array = this->variable_volume_gradient_residual_.view();
  const Device::FaceContiguousArrayView<const Real, VolumeElementTrait, SimulationControl::kConservedVariableNumber>
      variable_gradient_adjacency_quadrature_array = this->variable_gradient_adjacency_quadrature_.view();
  const Device::FaceContiguousArrayView<const Real, VolumeElementTrait, VolumeElementTrait::kDimension>
      adjacency_normal_vector_array = volume_element_mesh.adjacency_normal_vector_.view();
  [[maybe_unused]] const Device::ArrayView<const std::uint8_t, VolumeElementTrait::kAdjacencyNumber>
      br2_face_multiplier_array = volume_element_mesh.br2_face_multiplier_.view();
  const Device::FaceContiguousArrayView<Real, VolumeElementTrait,
                                        SimulationControl::kConservedVariableNumber * SimulationControl::kDimension,
                                        FaceExtentEnum::Node>
      variable_interface_gradient_basis_function_coefficient_array =
          this->variable_interface_gradient_basis_function_coefficient_.view();
  const Device::ArrayView<Real, SimulationControl::kConservedVariableNumber * SimulationControl::kDimension,
                          VolumeElementTrait::kBasisFunctionNumber>
      variable_gradient_basis_function_coefficient_array = this->variable_gradient_basis_function_coefficient_.view();
  queue.submit([&](sycl::handler& cgh) -> void {
    sycl::local_accessor<Real, 1> shared_buffer{sycl::range<1>{Plan::kSharedBufferSize}, cgh};
    cgh.parallel_for(WorkGroup::getNdRange(bucket.count_), [=] [[gnu::always_inline]] (sycl::nd_item<1> index) -> void {
      const typename WorkGroup::WorkItem work_item{index, bucket};
      SharedVolume shared_base{shared_buffer, work_item.local_element_, Plan::kBaseOffset};
      SharedVolume shared_total{shared_buffer, work_item.local_element_, Plan::kTotalOffset};
      SharedFaceProjection shared_face_projection{shared_buffer, work_item.local_element_, Plan::kFaceProjectionOffset};
      [[maybe_unused]] const SharedFace shared_face_stage{shared_buffer,
                                                          Plan::kStageFace ? Plan::kFaceOffset : Usize{0}};
      for (Isize component_base = 0;
           component_base < SimulationControl::kConservedVariableNumber * SimulationControl::kDimension;
           component_base += Plan::kBatchSize) {
        if (work_item.isValid()) {
          Device::loadMatrixToShared(work_item, variable_volume_gradient_residual_array.view(work_item.element_index_),
                                     shared_total, component_base);
        }
        work_item.barrier();
        if (work_item.isValid()) {
          const Device::MatrixView<const Real, VolumeElementTrait::kBasisFunctionNumber,
                                   VolumeElementTrait::kBasisFunctionNumber>
              local_mass_matrix_inverse = local_mass_matrix_inverse_array.view(work_item.bucketIndex(bucket));
          for (Isize basis_index = work_item.local_thread_; basis_index < VolumeElementTrait::kBasisFunctionNumber;
               basis_index += WorkGroup::kThreadPerElement) {
            Device::StaticVector<Real, Plan::kBatchSize> base_sums;
            Device::multiplySharedByMatrixColumn(shared_total, local_mass_matrix_inverse, basis_index, base_sums);
#pragma unroll
            for (Isize local_component = 0; local_component < Plan::kBatchSize; local_component++) {
              shared_base(local_component, basis_index) = base_sums(local_component);
            }
          }
        }
        work_item.barrier();
#pragma clang loop unroll(disable)
        for (Usize face = 0; face < VolumeElementTrait::kAdjacencyNumber; face++) {
          const Isize face_index = static_cast<Isize>(face);
          const Isize node_start = VolumeElementTrait::kAdjacencyNodeSequence[face];
          const Isize node_number = VolumeElementTrait::kPerAdjacencyNodeNumber[face];
          VolumeElementSolverDevice::template projectRank1FaceGradientToShared<false, false, Plan::kStageFace>(
              work_item, bucket, nodal_adjacency_basis_function, variable_gradient_adjacency_quadrature_array,
              adjacency_normal_vector_array, face, component_base, shared_face_stage, shared_face_projection);
          if (work_item.isValid()) {
            const Device::MatrixView<const Real, VolumeElementTrait::kBasisFunctionNumber,
                                     VolumeElementTrait::kBasisFunctionNumber>
                local_mass_matrix_inverse = local_mass_matrix_inverse_array.view(work_item.bucketIndex(bucket));
            const Device::FaceMatrixView<Real,
                                         SimulationControl::kConservedVariableNumber * SimulationControl::kDimension>
                face_gradient = variable_interface_gradient_basis_function_coefficient_array.face(
                    work_item.element_index_, face_index);
            const Real stabilization_factor = VolumeElementSolverDevice::getBR2StabilizationFactor(
                br2_face_multiplier_array, work_item.element_index_, face_index);
            for (Isize basis_index = work_item.local_thread_; basis_index < VolumeElementTrait::kBasisFunctionNumber;
                 basis_index += WorkGroup::kThreadPerElement) {
              Device::StaticVector<Real, Plan::kBatchSize> lift_sums;
              lift_sums.setZero();
#pragma clang loop unroll_count(4)
              for (Isize face_node = 0; face_node < node_number; face_node++) {
                const Isize row_index =
                    VolumeElementTrait::kPerAdjacencyNodeIndex[static_cast<Usize>(node_start + face_node)];
                const Real mass_inverse = local_mass_matrix_inverse(row_index, basis_index);
#pragma unroll
                for (Isize local_component = 0; local_component < Plan::kBatchSize; local_component++) {
                  lift_sums(local_component) += shared_face_projection(local_component, face_node) * mass_inverse;
                }
              }
#pragma unroll
              for (Isize local_component = 0; local_component < Plan::kBatchSize; local_component++) {
                if (face == 0) {
                  shared_total(local_component, basis_index) =
                      shared_base(local_component, basis_index) + lift_sums(local_component);
                } else {
                  shared_total(local_component, basis_index) += lift_sums(local_component);
                }
              }
              const Isize face_node = VolumeElementTrait::kVolumeToAdjacencyNodeIndex[static_cast<Usize>(
                  face_index * VolumeElementTrait::kBasisFunctionNumber + basis_index)];
              if (face_node >= 0) {
#pragma unroll
                for (Isize local_component = 0; local_component < Plan::kBatchSize; local_component++) {
                  face_gradient(component_base + local_component, face_node) =
                      shared_base(local_component, basis_index) + stabilization_factor * lift_sums(local_component);
                }
              }
            }
          }
          if (face + 1 < VolumeElementTrait::kAdjacencyNumber) {
            work_item.barrier();
          }
        }
        if (work_item.isValid()) {
          const Device::MatrixView<Real, SimulationControl::kConservedVariableNumber * SimulationControl::kDimension,
                                   VolumeElementTrait::kBasisFunctionNumber>
              variable_gradient_basis_function_coefficient =
                  variable_gradient_basis_function_coefficient_array.view(work_item.element_index_);
          for (Isize basis_index = work_item.local_thread_; basis_index < VolumeElementTrait::kBasisFunctionNumber;
               basis_index += WorkGroup::kThreadPerElement) {
#pragma unroll
            for (Isize local_component = 0; local_component < Plan::kBatchSize; local_component++) {
              variable_gradient_basis_function_coefficient(component_base + local_component, basis_index) =
                  shared_total(local_component, basis_index);
            }
          }
        }
        if constexpr (Plan::kBatchSize < SimulationControl::kConservedVariableNumber * SimulationControl::kDimension) {
          if (component_base + Plan::kBatchSize <
              SimulationControl::kConservedVariableNumber * SimulationControl::kDimension) {
            work_item.barrier();
          }
        }
      }
    });
  });
}

template <typename VolumeElementTrait, typename SimulationControl>
inline void
VolumeElementSolverDevice<VolumeElementTrait, SimulationControl>::updateVolumeElementGradientBasisFunctionCoefficient(
    const VolumeElementMeshDevice<VolumeElementTrait>& volume_element_mesh) {
  if constexpr (IsNS<SimulationControl::kEquationModel>) {
    if constexpr (SimulationControl::kViscousFlux == ViscousFluxEnum::BR1) {
      if constexpr (SupportsAffineGeometry<VolumeElementTrait>) {
        volume_element_mesh.forEachAffineBucket([&](const ElementBucketRange bucket) -> void {
          if constexpr (IsFactorizedElement<VolumeElementTrait>) {
            this->updateAffineFactorizedVolumeElementBR1Gradient(volume_element_mesh, bucket);
          } else if constexpr (IsSimplexElement<VolumeElementTrait>) {
            this->template updateDenseVolumeElementBR1Gradient<true>(volume_element_mesh, bucket);
          } else {
            static_assert(false, "Unsupported affine-capable volume element.");
          }
        });
      }
      const ElementBucketRange non_affine_bucket = volume_element_mesh.nonAffineBucket();
      if (!non_affine_bucket.empty()) {
        if constexpr (UsesRecursiveWoodburyMassInverse<VolumeElementTrait>) {
          this->assembleRecursiveWoodburyVolumeElementBR1GradientResidual(volume_element_mesh, non_affine_bucket);
          this->template solveRecursiveWoodburyVolumeElementGradientBatch<true>(volume_element_mesh, non_affine_bucket);
        } else {
          this->template updateDenseVolumeElementBR1Gradient<false>(volume_element_mesh, non_affine_bucket);
        }
      }
    } else if constexpr (SimulationControl::kViscousFlux == ViscousFluxEnum::BR2) {
      if constexpr (SupportsAffineGeometry<VolumeElementTrait>) {
        volume_element_mesh.forEachAffineBucket([&](const ElementBucketRange bucket) -> void {
          if constexpr (IsTensorProductElement<VolumeElementTrait>) {
            this->updateAffineTensorVolumeElementBR2Gradient(volume_element_mesh, bucket);
          } else if constexpr (IsSemiTensorProductElement<VolumeElementTrait>) {
            this->updateAffineSemiTensorVolumeElementBR2Gradient(volume_element_mesh, bucket);
          } else if constexpr (IsSimplexElement<VolumeElementTrait>) {
            this->updateAffineSimplexVolumeElementBR2Gradient(volume_element_mesh, bucket);
          } else {
            static_assert(false, "Unsupported affine-capable volume element.");
          }
        });
      }
      const ElementBucketRange non_affine_bucket = volume_element_mesh.nonAffineBucket();
      if (!non_affine_bucket.empty()) {
        if constexpr (UsesRecursiveWoodburyMassInverse<VolumeElementTrait>) {
          this->template solveRecursiveWoodburyVolumeElementGradientBatch<false>(volume_element_mesh,
                                                                                 non_affine_bucket);
          this->assembleRecursiveWoodburyVolumeElementBR2FaceGradient(volume_element_mesh, non_affine_bucket);
          this->template solveRecursiveWoodburyVolumeElementGradientBatch<true>(volume_element_mesh, non_affine_bucket);
        } else {
          this->updateDenseVolumeElementBR2Gradient(volume_element_mesh, non_affine_bucket);
        }
      }
    }
  }
}

template <typename SimulationControl>
inline void SolverDevice<SimulationControl>::updateGradientBasisFunctionCoefficient(
    const MeshDevice<SimulationControl>& mesh) {
  forEachVolumeElementType<SimulationControl>([&]<typename VolumeElementTrait>() -> void {
    VolumeElementSolverDevice<VolumeElementTrait, SimulationControl>& volume_element_solver =
        this->*getVolumeElement<VolumeElementTrait>();
    const VolumeElementMeshDevice<VolumeElementTrait>& volume_element_mesh =
        mesh.*MeshDevice<SimulationControl>::template getVolumeElement<VolumeElementTrait>();
    volume_element_solver.updateVolumeElementGradientBasisFunctionCoefficient(volume_element_mesh);
  });
}
#endif  // SUBROSA_DG_GPU

}  // namespace SubrosaDG

#endif  // SUBROSA_DG_GRADIENT_RECONSTRUCTION_CPP_

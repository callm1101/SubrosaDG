/**
 * @file SpatialDiscrete.cpp
 * @brief The header file of SubrosaDG spatial discrete.
 *
 * @author Yufei.Liu, Calm.Liu@outlook.com
 * @date 2023-11-16
 *
 * @version 0.1.0
 * @copyright Copyright (c) 2022 - 2027 by SubrosaDG developers. All rights reserved.
 * SubrosaDG is free software and is distributed under the MIT license.
 */

#ifndef SUBROSA_DG_SPATIAL_DISCRETE_CPP_
#define SUBROSA_DG_SPATIAL_DISCRETE_CPP_

#include <oneapi/tbb.h>

#include <Eigen/Core>
#include <algorithm>
#include <array>
#include <cstdint>
#ifdef SUBROSA_DG_GPU
#include <sycl/sycl.hpp>
#endif  // SUBROSA_DG_GPU

#include "Cmake.cpp"
#include "Mesh/ReadControl.cpp"
#include "Solver/ConvectiveFlux.cpp"
#include "Solver/SimulationControl.cpp"
#include "Solver/SolveControl.cpp"
#include "Solver/SourceTerm.cpp"
#include "Solver/VariableConvertor.cpp"
#include "Solver/ViscousFlux.cpp"
#include "Utils/BasicDataType.cpp"
#include "Utils/Concept.cpp"
#include "Utils/Constant.cpp"
#include "Utils/Enum.cpp"
#include "Utils/MassOperator.cpp"
#include "Utils/TensorOperator.cpp"
#include "Utils/WorkGroup.cpp"

namespace SubrosaDG {

template <typename SimulationControl, int ConservedSlotCount>
consteval Isize getAdjacencySharedRowNumber() {
  constexpr Isize kCombinedVariableRows =
      ConservedSlotCount * SimulationControl::kConservedVariableNumber + SimulationControl::kDimension;
  if constexpr (IsNS<SimulationControl::kEquationModel>) {
    return std::max(kCombinedVariableRows, SimulationControl::kConservedVariableNumber * SimulationControl::kDimension);
  } else {
    return kCombinedVariableRows;
  }
}

template <typename AdjacencyElementTrait, typename SimulationControl>
[[nodiscard]] inline Isize getAdjacencyElementAccumulateQuadratureNumber(const AdjacencyParent& parent) {
  return dispatchAdjacencyParentVolumeElement<AdjacencyElementTrait, SimulationControl>(
      parent.gmsh_type_, [&]<typename VolumeElementTrait>() -> Isize {
        return VolumeElementTrait::kAdjacencyQuadratureSequence[static_cast<Usize>(parent.adjacency_sequence_)];
      });
}

template <typename VolumeElementTrait, typename SimulationControl>
inline void VolumeElementSolver<VolumeElementTrait, SimulationControl>::evaluateVolumeQuadraturePointFlux(
    const Eigen::Vector<Real, SimulationControl::kDimension>& quadrature_node_rotation_velocity,
    const Eigen::Vector<Real, SimulationControl::kConservedVariableNumber>& quadrature_node_conserved_variable,
    [[maybe_unused]] const Eigen::Vector<Real,
                                         SimulationControl::kConservedVariableNumber * SimulationControl::kDimension>&
        quadrature_node_conserved_variable_gradient,
    const Eigen::Matrix<Real, SimulationControl::kDimension, SimulationControl::kDimension>&
        jacobian_transpose_inverse_multiply_determinant_and_weight,
    [[maybe_unused]] const Real jacobian_determinant_multiply_weight,
    [[maybe_unused]] const SourceTerm<SimulationControl>& source_term,
    Eigen::Matrix<Real, SimulationControl::kConservedVariableNumber, SimulationControl::kDimension>&
        quadrature_node_variable_quadrature,
    [[maybe_unused]] const Eigen::Ref<Eigen::Vector<Real, SimulationControl::kConservedVariableNumber>>&
        quadrature_node_source_quadrature) {
  Eigen::Vector<Real, SimulationControl::kComputationalVariableNumber> quadrature_node_computational_variable;
  Variable<SimulationControl>::convertComputationalFromConserved(quadrature_node_conserved_variable,
                                                                 quadrature_node_computational_variable);
  quadrature_node_variable_quadrature.setZero();
  ConvectiveFlux<SimulationControl>::addVariableQuadratureRawFlux(
      quadrature_node_rotation_velocity, quadrature_node_conserved_variable, quadrature_node_computational_variable,
      jacobian_transpose_inverse_multiply_determinant_and_weight, quadrature_node_variable_quadrature);
  if constexpr (IsNS<SimulationControl::kEquationModel>) {
    Eigen::Vector<Real, SimulationControl::kPrimitiveVariableNumber * SimulationControl::kDimension>
        quadrature_node_primitive_variable_gradient;
    VariableGradient<SimulationControl>::convertPrimitiveFromConserved(quadrature_node_computational_variable,
                                                                       quadrature_node_conserved_variable_gradient,
                                                                       quadrature_node_primitive_variable_gradient);
    ViscousFlux<SimulationControl>::minusVariableQuadratureRawFlux(
        quadrature_node_computational_variable, quadrature_node_primitive_variable_gradient,
        jacobian_transpose_inverse_multiply_determinant_and_weight, quadrature_node_variable_quadrature);
  }
  if constexpr (SimulationControl::kSourceTerm != SourceTermEnum::None) {
    source_term.computeSourceQuadrature(quadrature_node_computational_variable, quadrature_node_source_quadrature,
                                        jacobian_determinant_multiply_weight);
  }
}

template <typename VolumeElementTrait, typename SimulationControl>
inline void VolumeElementSolver<VolumeElementTrait, SimulationControl>::computeVolumeElementQuadrature(
    const VolumeElementMesh<VolumeElementTrait>& volume_element_mesh,
    [[maybe_unused]] const SourceTerm<SimulationControl>& source_term) {
  tbb::parallel_for(tbb::blocked_range<Isize>(0, this->number_), [&](const tbb::blocked_range<Isize>& range) -> void {
    for (Isize i = range.begin(); i != range.end(); i++) {
      if constexpr (IsTensorProductElement<VolumeElementTrait>) {
        Eigen::Matrix<Real, SimulationControl::kConservedVariableNumber, VolumeElementTrait::kQuadratureNumber>
            conserved_variable_quadrature;
        TensorOperator<VolumeElementTrait>::evaluateFromGmsh(this->variable_basis_function_coefficient_(i),
                                                             volume_element_mesh.basis_1d_,
                                                             conserved_variable_quadrature);
        Eigen::Matrix<Real, SimulationControl::kDimension, VolumeElementTrait::kQuadratureNumber>
            rotation_velocity_quadrature;
        if (i >= this->static_number_) {
          TensorOperator<VolumeElementTrait>::evaluateFromGmsh(this->variable_rotation_velocity_coefficient_(i),
                                                               volume_element_mesh.basis_1d_,
                                                               rotation_velocity_quadrature);
        } else {
          rotation_velocity_quadrature.setZero();
        }
        [[maybe_unused]] Eigen::Matrix<Real,
                                       SimulationControl::kConservedVariableNumber * SimulationControl::kDimension,
                                       VolumeElementTrait::kQuadratureNumber> conserved_variable_gradient_quadrature;
        if constexpr (IsNS<SimulationControl::kEquationModel>) {
          if constexpr (SimulationControl::kViscousFlux == ViscousFluxEnum::None) {
            TensorOperator<VolumeElementTrait>::evaluateFromGmsh(
                this->variable_volume_gradient_basis_function_coefficient_(i), volume_element_mesh.basis_1d_,
                conserved_variable_gradient_quadrature);
          } else {
            TensorOperator<VolumeElementTrait>::evaluateFromGmsh(this->variable_gradient_basis_function_coefficient_(i),
                                                                 volume_element_mesh.basis_1d_,
                                                                 conserved_variable_gradient_quadrature);
          }
        }
        std::array<
            Eigen::Matrix<Real, SimulationControl::kConservedVariableNumber, VolumeElementTrait::kQuadratureNumber>,
            SimulationControl::kDimension>
            flux_quadrature;
        [[maybe_unused]] Eigen::Matrix<Real, SimulationControl::kConservedVariableNumber,
                                       VolumeElementTrait::kQuadratureNumber> source_quadrature;
        const bool is_affine = SupportsAffineGeometry<VolumeElementTrait> && volume_element_mesh.isAffineElement(i);
        [[maybe_unused]] const Isize affine_index = is_affine ? volume_element_mesh.getAffineIndex(i) : 0;
        const Isize non_affine_index =
            (SupportsAffineGeometry<VolumeElementTrait> && !is_affine) ? volume_element_mesh.getNonAffineIndex(i) : i;
        for (Isize j = 0; j < VolumeElementTrait::kQuadratureNumber; j++) {
          const Eigen::Vector<Real, SimulationControl::kDimension> quadrature_node_rotation_velocity =
              rotation_velocity_quadrature.col(j);
          const Eigen::Vector<Real, SimulationControl::kConservedVariableNumber> quadrature_node_conserved_variable =
              conserved_variable_quadrature.col(j);
          [[maybe_unused]] Eigen::Vector<Real,
                                         SimulationControl::kConservedVariableNumber * SimulationControl::kDimension>
              quadrature_node_conserved_variable_gradient;
          if constexpr (IsNS<SimulationControl::kEquationModel>) {
            quadrature_node_conserved_variable_gradient = conserved_variable_gradient_quadrature.col(j);
          }
          Eigen::Matrix<Real, SimulationControl::kDimension, SimulationControl::kDimension>
              jacobian_transpose_inverse_multiply_determinant_and_weight;
          Real jacobian_determinant_multiply_weight = 0.0_r;
          if (is_affine) {
            if constexpr (SupportsAffineGeometry<VolumeElementTrait>) {
              const Real quadrature_weight = volume_element_mesh.quadrature_weight_(j);
              jacobian_transpose_inverse_multiply_determinant_and_weight.noalias() =
                  volume_element_mesh.affine_jacobian_cofactor_(affine_index) * quadrature_weight;
              jacobian_determinant_multiply_weight =
                  volume_element_mesh.affine_jacobian_determinant_(affine_index) * quadrature_weight;
            }
          } else {
            jacobian_transpose_inverse_multiply_determinant_and_weight =
                volume_element_mesh.jacobian_transpose_inverse_multiply_determinant_and_weight_(non_affine_index)(
                    Eigen::placeholders::all,
                    Eigen::seqN(j * SimulationControl::kDimension, Eigen::fix<SimulationControl::kDimension>));
            jacobian_determinant_multiply_weight =
                volume_element_mesh.jacobian_determinant_multiply_weight_(non_affine_index)(j);
          }
          Eigen::Matrix<Real, SimulationControl::kConservedVariableNumber, SimulationControl::kDimension>
              quadrature_node_variable_quadrature;
          VolumeElementSolver::evaluateVolumeQuadraturePointFlux(
              quadrature_node_rotation_velocity, quadrature_node_conserved_variable,
              quadrature_node_conserved_variable_gradient, jacobian_transpose_inverse_multiply_determinant_and_weight,
              jacobian_determinant_multiply_weight, source_term, quadrature_node_variable_quadrature,
              source_quadrature.col(j));
          for (Isize direction = 0; direction < SimulationControl::kDimension; direction++) {
            flux_quadrature[static_cast<Usize>(direction)].col(j) = quadrature_node_variable_quadrature.col(direction);
          }
        }
        if constexpr (SimulationControl::kSourceTerm != SourceTermEnum::None) {
          TensorOperator<VolumeElementTrait>::projectFluxToGmsh(flux_quadrature, volume_element_mesh.basis_1d_,
                                                                volume_element_mesh.gradient_basis_1d_,
                                                                this->variable_residual_(i), source_quadrature);
        } else {
          TensorOperator<VolumeElementTrait>::projectFluxToGmsh(flux_quadrature, volume_element_mesh.basis_1d_,
                                                                volume_element_mesh.gradient_basis_1d_,
                                                                this->variable_residual_(i));
        }
      } else {
        Eigen::Matrix<Real, SimulationControl::kConservedVariableNumber,
                      VolumeElementTrait::kQuadratureNumber * SimulationControl::kDimension>
            variable_quadrature;
        [[maybe_unused]] Eigen::Matrix<Real, SimulationControl::kConservedVariableNumber,
                                       VolumeElementTrait::kQuadratureNumber> variable_source_quadrature;
        for (Isize j = 0; j < VolumeElementTrait::kQuadratureNumber; j++) {
          Eigen::Vector<Real, SimulationControl::kDimension> quadrature_node_rotation_velocity;
          Eigen::Vector<Real, SimulationControl::kConservedVariableNumber> quadrature_node_conserved_variable;
          if (i >= this->static_number_) {
            VolumeElementVariable<VolumeElementTrait, SimulationControl>::getRotationVelocity(
                volume_element_mesh, *this, quadrature_node_rotation_velocity, i, j);
          } else {
            quadrature_node_rotation_velocity.setZero();
          }
          VolumeElementVariable<VolumeElementTrait, SimulationControl>::get(volume_element_mesh, *this,
                                                                            quadrature_node_conserved_variable, i, j);
          [[maybe_unused]] Eigen::Vector<Real,
                                         SimulationControl::kConservedVariableNumber * SimulationControl::kDimension>
              quadrature_node_conserved_variable_gradient;
          if constexpr (IsNS<SimulationControl::kEquationModel>) {
            VolumeElementVariableGradient<VolumeElementTrait, SimulationControl>::template get<
                SimulationControl::kViscousFlux>(volume_element_mesh, *this,
                                                 quadrature_node_conserved_variable_gradient, i, j);
          }
          const Eigen::Matrix<Real, SimulationControl::kDimension, SimulationControl::kDimension>&
              jacobian_transpose_inverse_multiply_determinant_and_weight =
                  volume_element_mesh.jacobian_transpose_inverse_multiply_determinant_and_weight_(i)(
                      Eigen::placeholders::all,
                      Eigen::seqN(j * SimulationControl::kDimension, Eigen::fix<SimulationControl::kDimension>));
          Eigen::Matrix<Real, SimulationControl::kConservedVariableNumber, SimulationControl::kDimension>
              quadrature_node_variable_quadrature;
          VolumeElementSolver::evaluateVolumeQuadraturePointFlux(
              quadrature_node_rotation_velocity, quadrature_node_conserved_variable,
              quadrature_node_conserved_variable_gradient, jacobian_transpose_inverse_multiply_determinant_and_weight,
              volume_element_mesh.jacobian_determinant_multiply_weight_(i)(j), source_term,
              quadrature_node_variable_quadrature, variable_source_quadrature.col(j));
          for (Isize direction = 0; direction < SimulationControl::kDimension; direction++) {
            variable_quadrature.col(direction * VolumeElementTrait::kQuadratureNumber + j) =
                quadrature_node_variable_quadrature.col(direction);
          }
        }
        this->variable_residual_(i).noalias() =
            variable_quadrature * volume_element_mesh.nodal_gradient_basis_function_;
        if constexpr (SimulationControl::kSourceTerm != SourceTermEnum::None) {
          this->variable_residual_(i).noalias() +=
              variable_source_quadrature * volume_element_mesh.nodal_basis_function_;
        }
      }
    }
  });
}

template <typename SimulationControl>
inline void Solver<SimulationControl>::computeVolumeQuadrature(
    const Mesh<SimulationControl>& mesh, [[maybe_unused]] const SourceTerm<SimulationControl>& source_term) {
  forEachVolumeElementType<SimulationControl>([&]<typename VolumeElementTrait>() -> void {
    VolumeElementSolver<VolumeElementTrait, SimulationControl>& volume_element_solver =
        this->*getVolumeElement<VolumeElementTrait>();
    const VolumeElementMesh<VolumeElementTrait>& volume_element_mesh =
        mesh.*Mesh<SimulationControl>::template getVolumeElement<VolumeElementTrait>();
    volume_element_solver.computeVolumeElementQuadrature(volume_element_mesh, source_term);
  });
}

#ifdef SUBROSA_DG_GPU
template <typename VolumeElementTrait, typename SimulationControl>
template <bool Accumulate, bool Negate, bool ScaleWeight, int QuadratureRows, int SliceQuadratureNumber,
          int ElementBlock>
[[gnu::always_inline]] inline void
VolumeElementSolverDevice<VolumeElementTrait, SimulationControl>::projectRawFluxToSliceQuadrature(
    const Device::StaticMatrix<Real, SimulationControl::kDimension, SimulationControl::kConservedVariableNumber>&
        raw_flux,
    const Device::MatrixView<const Real, SimulationControl::kDimension, SimulationControl::kDimension> jacobian_matrix,
    const Isize slice_quadrature_index,
    Device::SharedMatrix<Real, QuadratureRows, SliceQuadratureNumber, ElementBlock>& slice_quadrature,
    [[maybe_unused]] const Real quadrature_weight)
  requires IsTensorProductElement<VolumeElementTrait>
{
  // Avoid unrolling direction so only one kDimension-scalar column of J_q^w (or affine cofactor view) is live at a
  // time (zero stack, zero extra regs).
#pragma clang loop unroll(disable)
  for (Isize direction = 0; direction < SimulationControl::kDimension; direction++) {
    Device::StaticVector<Real, SimulationControl::kDimension> jacobian_column;
#pragma unroll
    for (Isize physical_axis = 0; physical_axis < SimulationControl::kDimension; physical_axis++) {
      jacobian_column(physical_axis) = jacobian_matrix(physical_axis, direction);
    }
#pragma unroll
    for (Isize component = 0; component < SimulationControl::kConservedVariableNumber; component++) {
      Real projected_flux = 0.0_r;
#pragma unroll
      for (Isize physical_axis = 0; physical_axis < SimulationControl::kDimension; physical_axis++) {
        projected_flux += raw_flux(physical_axis, component) * jacobian_column(physical_axis);
      }
      const Isize slice_row = direction * SimulationControl::kConservedVariableNumber + component;
      Real signed_flux = Negate ? -projected_flux : projected_flux;
      if constexpr (ScaleWeight) {
        signed_flux *= quadrature_weight;
      }
      if constexpr (Accumulate) {
        slice_quadrature(slice_row, slice_quadrature_index) += signed_flux;
      } else {
        slice_quadrature(slice_row, slice_quadrature_index) = signed_flux;
      }
    }
  }
}

template <typename VolumeElementTrait, typename SimulationControl>
template <bool IsAffine>
inline void
VolumeElementSolverDevice<VolumeElementTrait, SimulationControl>::computeTensorVolumeElementQuadratureBucket(
    const VolumeElementMeshDevice<VolumeElementTrait>& volume_element_mesh,
    [[maybe_unused]] const SourceTermDevice<SimulationControl>& source_term, const ElementBucketRange bucket)
  requires(IsTensorProductElement<VolumeElementTrait> && (!IsAffine || SupportsAffineGeometry<VolumeElementTrait>))
{
  using TensorOperator = TensorOperatorDevice<VolumeElementTrait>;
  using Plan = TensorVolumeQuadraturePlan<VolumeElementTrait, SimulationControl::kConservedVariableNumber,
                                          IsNS<SimulationControl::kEquationModel>,
                                          SimulationControl::kSourceTerm != SourceTermEnum::None, IsAffine>;
  using WorkGroup = Plan::WorkGroup;
  using SharedBasis1d = TensorOperator::SharedBasis1d;
  using SharedConservedVariable = Plan::SharedConservedVariable;
  using SliceWorkspace = TensorSliceWorkspace<VolumeElementTrait, WorkGroup::kElementBlock>;
  const Isize static_number = this->static_number_;
  const Device::DenseMatrixView<const Real, VolumeElementTrait::kQuadratureNumber1d, VolumeElementTrait::kNodeNumber1d>
      basis_1d = volume_element_mesh.basis_1d_.view();
  const Device::DenseMatrixView<const Real, VolumeElementTrait::kQuadratureNumber1d, VolumeElementTrait::kNodeNumber1d>
      gradient_basis_1d = volume_element_mesh.gradient_basis_1d_.view();
  [[maybe_unused]] Device::DenseVectorView<const Real, VolumeElementTrait::kQuadratureNumber1d> quadrature_weight_1d;
  [[maybe_unused]] Device::ArrayView<const Real, SimulationControl::kDimension, SimulationControl::kDimension>
      affine_jacobian_cofactor_array;
  [[maybe_unused]] Device::ArrayView<const Real> affine_jacobian_determinant_array;
  [[maybe_unused]] Device::ArrayView<const Real, SimulationControl::kDimension,
                                     SimulationControl::kDimension * VolumeElementTrait::kQuadratureNumber>
      jacobian_transpose_inverse_array;
  [[maybe_unused]] Device::ArrayView<const Real, VolumeElementTrait::kQuadratureNumber>
      jacobian_determinant_multiply_weight_array;
  if constexpr (IsAffine) {
    quadrature_weight_1d = volume_element_mesh.quadrature_weight_1d_.view();
    affine_jacobian_cofactor_array = volume_element_mesh.affine_jacobian_cofactor_.view();
    if constexpr (SimulationControl::kSourceTerm != SourceTermEnum::None) {
      affine_jacobian_determinant_array = volume_element_mesh.affine_jacobian_determinant_.view();
    }
  } else {
    jacobian_transpose_inverse_array =
        volume_element_mesh.jacobian_transpose_inverse_multiply_determinant_and_weight_.view();
    if constexpr (SimulationControl::kSourceTerm != SourceTermEnum::None) {
      jacobian_determinant_multiply_weight_array = volume_element_mesh.jacobian_determinant_multiply_weight_.view();
    }
  }
  const Device::ArrayView<const Real, SimulationControl::kConservedVariableNumber,
                          VolumeElementTrait::kBasisFunctionNumber>
      variable_basis_function_coefficient_array = this->variable_basis_function_coefficient_.view();
  const Device::ArrayView<const Real, SimulationControl::kDimension, VolumeElementTrait::kAllNodeNumber>
      variable_rotation_velocity_coefficient_array = this->variable_rotation_velocity_coefficient_.view();
  [[maybe_unused]] Device::ArrayView<
      const Real, SimulationControl::kConservedVariableNumber * SimulationControl::kDimension,
      VolumeElementTrait::kBasisFunctionNumber> variable_gradient_basis_function_coefficient_array;
  if constexpr (IsNS<SimulationControl::kEquationModel>) {
    variable_gradient_basis_function_coefficient_array = this->variable_gradient_basis_function_coefficient_.view();
  }
  const Device::ArrayView<Real, SimulationControl::kConservedVariableNumber, VolumeElementTrait::kBasisFunctionNumber>
      variable_residual_array = this->variable_residual_.view();
  queue.submit([&](sycl::handler& cgh) -> void {
    sycl::local_accessor<Real, 1> shared_buffer{sycl::range<1>{Plan::kSharedBufferSize}, cgh};
    cgh.parallel_for(
        WorkGroup::getNdRange(bucket.count_),
        [=] [[gnu::always_inline]] (
            sycl::nd_item<1> index) [[sycl::reqd_work_group_size(WorkGroup::kWorkGroupSize)]] -> void {
          const typename WorkGroup::WorkItem work_item{index, bucket};
          const SharedBasis1d shared_basis_1d{shared_buffer, 0};
          shared_basis_1d.load(work_item, basis_1d, gradient_basis_1d);
          if constexpr (IsAffine) {
            const Isize local_id = work_item.localId();
            if (local_id < VolumeElementTrait::kQuadratureNumber1d) {
              shared_buffer[Plan::kWeightOffset + static_cast<Usize>(local_id)] = quadrature_weight_1d(local_id);
            }
          }
          if constexpr (Plan::kCanStageConservedVariable) {
            if (work_item.isValid()) {
              SharedConservedVariable shared_conserved_variable{shared_buffer, work_item.local_element_,
                                                                Plan::kConservedVariableOffset};
              TensorOperator::loadGmshToSharedTensor(
                  work_item, variable_basis_function_coefficient_array.view(work_item.element_index_),
                  shared_conserved_variable);
            }
          }
          work_item.barrier();
          const SliceWorkspace slice_workspace{shared_buffer, work_item.local_element_, Plan::kScratchOffset};
          // Group-uniform check avoids placing work-group barriers under per-element static/rotating divergence.
          const Isize group_element_begin =
              bucket.global_offset_ + static_cast<Isize>(index.get_group_linear_id()) * WorkGroup::kElementBlock;
          const Isize bucket_global_end = bucket.global_offset_ + bucket.count_;
          const Isize group_element_end = (group_element_begin + WorkGroup::kElementBlock < bucket_global_end)
                                              ? (group_element_begin + WorkGroup::kElementBlock)
                                              : bucket_global_end;
          const bool group_has_rotating_element = (group_element_end > static_number);
          Device::StaticMatrix<Real, SimulationControl::kConservedVariableNumber, Plan::kNodesPerThread>
              residual_accumulator;
          residual_accumulator.setZero();
          for (Isize quadrature_k = 0; quadrature_k < TensorOperator::kSliceCountZ; quadrature_k++) {
            Device::StaticVector<Real, SimulationControl::kConservedVariableNumber> quadrature_node_conserved_variable;
            if constexpr (Plan::kCanStageConservedVariable) {
              const SharedConservedVariable shared_conserved_variable{shared_buffer, work_item.local_element_,
                                                                      Plan::kConservedVariableOffset};
              TensorOperator::template evaluateSliceFromShared<Plan::kConservedForwardBatch>(
                  work_item, shared_basis_1d, shared_conserved_variable, slice_workspace, quadrature_k,
                  quadrature_node_conserved_variable);
            } else {
              TensorOperator::template evaluateSliceFromGlobal<Plan::kConservedForwardBatch>(
                  work_item, shared_basis_1d, variable_basis_function_coefficient_array, slice_workspace, quadrature_k,
                  quadrature_node_conserved_variable);
            }
            Device::StaticVector<Real, SimulationControl::kDimension> quadrature_node_rotation_velocity;
            if (group_has_rotating_element) {
              const typename WorkGroup::WorkItem rotating_work_item =
                  work_item.withValid(work_item.element_index_ >= static_number);
              if (!rotating_work_item.isValid()) {
                quadrature_node_rotation_velocity.setZero();
              }
              work_item.barrier();
              TensorOperator::template evaluateSliceFromGlobal<Plan::kRotationForwardBatch>(
                  rotating_work_item, shared_basis_1d, variable_rotation_velocity_coefficient_array, slice_workspace,
                  quadrature_k, quadrature_node_rotation_velocity);
            } else {
              quadrature_node_rotation_velocity.setZero();
            }
            [[maybe_unused]] Device::StaticVector<Real, SimulationControl::kConservedVariableNumber *
                                                            SimulationControl::kDimension>
                quadrature_node_conserved_variable_gradient;
            if constexpr (IsNS<SimulationControl::kEquationModel>) {
              work_item.barrier();
              TensorOperator::template evaluateSliceFromGlobal<Plan::kGradientForwardBatch>(
                  work_item, shared_basis_1d, variable_gradient_basis_function_coefficient_array, slice_workspace,
                  quadrature_k, quadrature_node_conserved_variable_gradient);
            }
            // Wait until all threads finish reading forward slice_mixed before overwriting Plan::kScratchOffset.
            work_item.barrier();
            [[maybe_unused]] Real affine_quadrature_weight = 0.0_r;
            if constexpr (IsAffine) {
              if (work_item.local_thread_ < TensorOperator::kSliceQuadratureNumber) {
                const Isize quadrature_i = work_item.local_thread_ % VolumeElementTrait::kQuadratureNumber1d;
                const Isize quadrature_j = work_item.local_thread_ / VolumeElementTrait::kQuadratureNumber1d;
                affine_quadrature_weight = shared_buffer[Plan::kWeightOffset + static_cast<Usize>(quadrature_i)] *
                                           shared_buffer[Plan::kWeightOffset + static_cast<Usize>(quadrature_j)];
                if constexpr (VolumeElementTrait::kDimension == 3) {
                  affine_quadrature_weight *= shared_buffer[Plan::kWeightOffset + static_cast<Usize>(quadrature_k)];
                }
              }
            }
            if constexpr (Plan::kFluxBackwardBatch == SimulationControl::kConservedVariableNumber) {
              using QuadratureSlice = SliceWorkspace::template BackwardFluxQuadratureSlice<
                  SimulationControl::kConservedVariableNumber, SimulationControl::kSourceTerm != SourceTermEnum::None>;
              if constexpr (IsNS<SimulationControl::kEquationModel>) {
                // Evaluate viscous flux first so gradU_q (C*d scalars) dies before convective raw-flux evaluation;
                // keep computational_variable local to each phase so it does not stay live across the barrier with U.
                if (work_item.isValid() && work_item.local_thread_ < TensorOperator::kSliceQuadratureNumber) {
                  Device::StaticVector<Real, SimulationControl::kComputationalVariableNumber>
                      quadrature_node_computational_variable;
                  VariableDevice<SimulationControl>::convertComputationalFromConserved(
                      quadrature_node_conserved_variable, quadrature_node_computational_variable);
                  Device::StaticVector<Real,
                                       SimulationControl::kPrimitiveVariableNumber * SimulationControl::kDimension>
                      quadrature_node_primitive_variable_gradient;
                  VariableGradientDevice<SimulationControl>::convertPrimitiveFromConserved(
                      quadrature_node_computational_variable, quadrature_node_conserved_variable_gradient,
                      quadrature_node_primitive_variable_gradient);
                  Device::StaticMatrix<Real, SimulationControl::kDimension, SimulationControl::kConservedVariableNumber>
                      viscous_raw_flux;
                  ViscousFluxDevice<SimulationControl>::computeRawFlux(quadrature_node_computational_variable,
                                                                       quadrature_node_primitive_variable_gradient,
                                                                       viscous_raw_flux);
                  QuadratureSlice slice_quadrature =
                      slice_workspace.template backwardFluxQuadratureSlice<SimulationControl::kConservedVariableNumber,
                                                                           SimulationControl::kSourceTerm !=
                                                                               SourceTermEnum::None>();
                  if constexpr (IsAffine) {
                    VolumeElementSolverDevice::template projectRawFluxToSliceQuadrature<false, true, true>(
                        viscous_raw_flux, affine_jacobian_cofactor_array.view(work_item.bucketIndex(bucket)),
                        work_item.local_thread_, slice_quadrature, affine_quadrature_weight);
                  } else {
                    const Isize quadrature_index =
                        work_item.local_thread_ + quadrature_k * TensorOperator::kSliceQuadratureNumber;
                    const Device::MatrixView<const Real, SimulationControl::kDimension, SimulationControl::kDimension>
                        jacobian_transpose_inverse_multiply_determinant_and_weight =
                            jacobian_transpose_inverse_array.slice(
                                work_item.bucketIndex(bucket), Device::Slice<SimulationControl::kDimension>::all(),
                                Device::Slice<SimulationControl::kDimension>::seqN(quadrature_index *
                                                                                   SimulationControl::kDimension));
                    VolumeElementSolverDevice::template projectRawFluxToSliceQuadrature<false, true>(
                        viscous_raw_flux, jacobian_transpose_inverse_multiply_determinant_and_weight,
                        work_item.local_thread_, slice_quadrature);
                  }
                }
                // Barrier prevents LLVM from fusing viscous and convective raw-flux live ranges across
                // slice_quadrature.
                work_item.barrier();
              }
              if (work_item.isValid() && work_item.local_thread_ < TensorOperator::kSliceQuadratureNumber) {
                Device::StaticVector<Real, SimulationControl::kComputationalVariableNumber>
                    quadrature_node_computational_variable;
                VariableDevice<SimulationControl>::convertComputationalFromConserved(
                    quadrature_node_conserved_variable, quadrature_node_computational_variable);
                Device::StaticMatrix<Real, SimulationControl::kDimension, SimulationControl::kConservedVariableNumber>
                    convective_raw_flux;
                ConvectiveFluxDevice<SimulationControl>::computeRawFlux(quadrature_node_computational_variable,
                                                                        convective_raw_flux);
                ConvectiveFluxDevice<SimulationControl>::minusRawALEFlux(
                    quadrature_node_rotation_velocity, quadrature_node_conserved_variable, convective_raw_flux);
                QuadratureSlice slice_quadrature =
                    slice_workspace
                        .template backwardFluxQuadratureSlice<SimulationControl::kConservedVariableNumber,
                                                              SimulationControl::kSourceTerm != SourceTermEnum::None>();
                if constexpr (IsAffine) {
                  VolumeElementSolverDevice::template projectRawFluxToSliceQuadrature<
                      IsNS<SimulationControl::kEquationModel>, false, true>(
                      convective_raw_flux, affine_jacobian_cofactor_array.view(work_item.bucketIndex(bucket)),
                      work_item.local_thread_, slice_quadrature, affine_quadrature_weight);
                } else {
                  const Isize quadrature_index =
                      work_item.local_thread_ + quadrature_k * TensorOperator::kSliceQuadratureNumber;
                  const Device::MatrixView<const Real, SimulationControl::kDimension, SimulationControl::kDimension>
                      jacobian_transpose_inverse_multiply_determinant_and_weight =
                          jacobian_transpose_inverse_array.slice(work_item.bucketIndex(bucket),
                                                                 Device::Slice<SimulationControl::kDimension>::all(),
                                                                 Device::Slice<SimulationControl::kDimension>::seqN(
                                                                     quadrature_index * SimulationControl::kDimension));
                  VolumeElementSolverDevice::template projectRawFluxToSliceQuadrature<
                      IsNS<SimulationControl::kEquationModel>, false>(
                      convective_raw_flux, jacobian_transpose_inverse_multiply_determinant_and_weight,
                      work_item.local_thread_, slice_quadrature);
                }
                if constexpr (SimulationControl::kSourceTerm != SourceTermEnum::None) {
                  Device::StaticVector<Real, SimulationControl::kConservedVariableNumber> local_source;
                  Real jacobian_determinant_multiply_weight = 0.0_r;
                  if constexpr (IsAffine) {
                    jacobian_determinant_multiply_weight =
                        affine_jacobian_determinant_array(work_item.bucketIndex(bucket)) * affine_quadrature_weight;
                  } else {
                    const Isize quadrature_index =
                        work_item.local_thread_ + quadrature_k * TensorOperator::kSliceQuadratureNumber;
                    jacobian_determinant_multiply_weight = jacobian_determinant_multiply_weight_array.view(
                        work_item.bucketIndex(bucket))(quadrature_index);
                  }
                  source_term.computeSourceQuadrature(quadrature_node_computational_variable, local_source,
                                                      jacobian_determinant_multiply_weight);
#pragma unroll
                  for (Isize component = 0; component < SimulationControl::kConservedVariableNumber; component++) {
                    slice_quadrature(
                        SimulationControl::kDimension * SimulationControl::kConservedVariableNumber + component,
                        work_item.local_thread_) = local_source(component);
                  }
                }
              }
              work_item.barrier();
              TensorOperator::template projectSliceFluxAndAccumulate<
                  SimulationControl::kConservedVariableNumber, SimulationControl::kSourceTerm != SourceTermEnum::None>(
                  work_item, shared_basis_1d, slice_workspace, quadrature_k, 0, residual_accumulator);
            } else {
              Device::StaticMatrix<Real, SimulationControl::kConservedVariableNumber, SimulationControl::kDimension>
                  local_flux;
              [[maybe_unused]] Device::StaticVector<Real, (SimulationControl::kSourceTerm != SourceTermEnum::None)
                                                              ? SimulationControl::kConservedVariableNumber
                                                              : 1> local_source;
              if (work_item.isValid() && work_item.local_thread_ < TensorOperator::kSliceQuadratureNumber) {
                Device::StaticVector<Real, SimulationControl::kComputationalVariableNumber>
                    quadrature_node_computational_variable;
                VariableDevice<SimulationControl>::convertComputationalFromConserved(
                    quadrature_node_conserved_variable, quadrature_node_computational_variable);
                local_flux.setZero();
                const Device::MatrixView<const Real, SimulationControl::kDimension, SimulationControl::kDimension>
                    jacobian_matrix = [&]() {
                      if constexpr (IsAffine) {
                        return affine_jacobian_cofactor_array.view(work_item.bucketIndex(bucket));
                      } else {
                        const Isize quadrature_index =
                            work_item.local_thread_ + quadrature_k * TensorOperator::kSliceQuadratureNumber;
                        return jacobian_transpose_inverse_array.slice(
                            work_item.bucketIndex(bucket), Device::Slice<SimulationControl::kDimension>::all(),
                            Device::Slice<SimulationControl::kDimension>::seqN(quadrature_index *
                                                                               SimulationControl::kDimension));
                      }
                    }();
                const Device::DenseMatrixView<Real, SimulationControl::kConservedVariableNumber,
                                              SimulationControl::kDimension>
                    local_flux_view = local_flux.view();
                ConvectiveFluxDevice<SimulationControl>::addVariableQuadratureRawFlux(
                    quadrature_node_rotation_velocity, quadrature_node_conserved_variable,
                    quadrature_node_computational_variable, jacobian_matrix, local_flux_view);
                if constexpr (IsNS<SimulationControl::kEquationModel>) {
                  Device::StaticVector<Real,
                                       SimulationControl::kPrimitiveVariableNumber * SimulationControl::kDimension>
                      quadrature_node_primitive_variable_gradient;
                  VariableGradientDevice<SimulationControl>::convertPrimitiveFromConserved(
                      quadrature_node_computational_variable, quadrature_node_conserved_variable_gradient,
                      quadrature_node_primitive_variable_gradient);
                  ViscousFluxDevice<SimulationControl>::minusVariableQuadratureRawFlux(
                      quadrature_node_computational_variable, quadrature_node_primitive_variable_gradient,
                      jacobian_matrix, local_flux_view);
                }
                if constexpr (IsAffine) {
                  for (Isize component = 0; component < SimulationControl::kConservedVariableNumber; component++) {
                    for (Isize direction = 0; direction < SimulationControl::kDimension; direction++) {
                      local_flux(component, direction) *= affine_quadrature_weight;
                    }
                  }
                }
                if constexpr (SimulationControl::kSourceTerm != SourceTermEnum::None) {
                  Real jacobian_determinant_multiply_weight = 0.0_r;
                  if constexpr (IsAffine) {
                    jacobian_determinant_multiply_weight =
                        affine_jacobian_determinant_array(work_item.bucketIndex(bucket)) * affine_quadrature_weight;
                  } else {
                    const Isize quadrature_index =
                        work_item.local_thread_ + quadrature_k * TensorOperator::kSliceQuadratureNumber;
                    jacobian_determinant_multiply_weight = jacobian_determinant_multiply_weight_array.view(
                        work_item.bucketIndex(bucket))(quadrature_index);
                  }
                  source_term.computeSourceQuadrature(quadrature_node_computational_variable, local_source,
                                                      jacobian_determinant_multiply_weight);
                }
              }
              for (Isize row_offset = 0; row_offset < SimulationControl::kConservedVariableNumber;
                   row_offset += Plan::kFluxBackwardBatch) {
                if constexpr (SimulationControl::kSourceTerm != SourceTermEnum::None) {
                  TensorOperator::template stageSliceFlux<Plan::kFluxBackwardBatch>(
                      work_item, slice_workspace, row_offset, local_flux, local_source);
                } else {
                  TensorOperator::template stageSliceFlux<Plan::kFluxBackwardBatch>(work_item, slice_workspace,
                                                                                    row_offset, local_flux);
                }
                TensorOperator::template projectSliceFluxAndAccumulate<
                    Plan::kFluxBackwardBatch, SimulationControl::kSourceTerm != SourceTermEnum::None>(
                    work_item, shared_basis_1d, slice_workspace, quadrature_k, row_offset, residual_accumulator);
                if (row_offset + Plan::kFluxBackwardBatch < SimulationControl::kConservedVariableNumber) {
                  work_item.barrier();
                }
              }
            }
            if constexpr (TensorOperator::kSliceCountZ > 1) {
              if (quadrature_k + 1 < TensorOperator::kSliceCountZ) {
                work_item.barrier();
              }
            }
          }
          if (work_item.isValid()) {
            TensorOperator::storeRegisterTensorToGmsh(work_item, residual_accumulator,
                                                      variable_residual_array.view(work_item.element_index_));
          }
        });
  });
}

template <typename VolumeElementTrait, typename SimulationControl>
inline void VolumeElementSolverDevice<VolumeElementTrait, SimulationControl>::computeTensorVolumeElementQuadrature(
    const VolumeElementMeshDevice<VolumeElementTrait>& volume_element_mesh,
    [[maybe_unused]] const SourceTermDevice<SimulationControl>& source_term)
  requires IsTensorProductElement<VolumeElementTrait>
{
  if constexpr (SupportsAffineGeometry<VolumeElementTrait>) {
    volume_element_mesh.forEachAffineBucket([&](const ElementBucketRange bucket) -> void {
      this->template computeTensorVolumeElementQuadratureBucket<true>(volume_element_mesh, source_term, bucket);
    });
  }
  const ElementBucketRange non_affine_bucket = volume_element_mesh.nonAffineBucket();
  if (!non_affine_bucket.empty()) {
    this->template computeTensorVolumeElementQuadratureBucket<false>(volume_element_mesh, source_term,
                                                                     non_affine_bucket);
  }
}

template <typename VolumeElementTrait, typename SimulationControl>
inline void VolumeElementSolverDevice<VolumeElementTrait, SimulationControl>::computeDenseVolumeElementQuadrature(
    const VolumeElementMeshDevice<VolumeElementTrait>& volume_element_mesh,
    [[maybe_unused]] const SourceTermDevice<SimulationControl>& source_term)
  requires(!IsTensorProductElement<VolumeElementTrait>)
{
  using WorkGroup = Device::VolumeWorkGroup<VolumeElementTrait::kBasisFunctionNumber>;
  constexpr Isize kQuadratureTile = WorkGroup::kThreadPerElement;
  constexpr Isize kColumnsPerThread = WorkGroup::getColumnsPerThread(VolumeElementTrait::kBasisFunctionNumber);
  constexpr Isize kSharedFluxRows = SimulationControl::kConservedVariableNumber * SimulationControl::kDimension;
  constexpr Isize kSharedTotalRows = (SimulationControl::kSourceTerm != SourceTermEnum::None)
                                         ? (kSharedFluxRows + SimulationControl::kConservedVariableNumber)
                                         : kSharedFluxRows;
  using SharedFlux = Device::SharedMatrix<Real, kSharedTotalRows, kQuadratureTile, WorkGroup::kElementBlock>;
  const Isize element_number = this->number_;
  const Isize static_number = this->static_number_;
  const Device::DenseMatrixView<const Real, VolumeElementTrait::kQuadratureNumber,
                                VolumeElementTrait::kBasisFunctionNumber>
      nodal_basis_function = volume_element_mesh.nodal_basis_function_.view();
  const Device::DenseMatrixView<const Real, VolumeElementTrait::kBasisFunctionNumber,
                                VolumeElementTrait::kDimension * VolumeElementTrait::kQuadratureNumber>
      nodal_gradient_basis_function_transpose = volume_element_mesh.nodal_gradient_basis_function_transpose_.view();
  const Device::ArrayView<const Real, VolumeElementTrait::kDimension,
                          VolumeElementTrait::kDimension * VolumeElementTrait::kQuadratureNumber>
      jacobian_transpose_inverse_array =
          volume_element_mesh.jacobian_transpose_inverse_multiply_determinant_and_weight_.view();
  [[maybe_unused]] const Device::ArrayView<const Real, VolumeElementTrait::kQuadratureNumber>
      jacobian_determinant_multiply_weight_array = volume_element_mesh.jacobian_determinant_multiply_weight_.view();
  const Device::ArrayView<const Real, SimulationControl::kConservedVariableNumber,
                          VolumeElementTrait::kBasisFunctionNumber>
      variable_basis_function_coefficient_array = this->variable_basis_function_coefficient_.view();
  const Device::ArrayView<const Real, SimulationControl::kDimension, VolumeElementTrait::kAllNodeNumber>
      variable_rotation_velocity_coefficient_array = this->variable_rotation_velocity_coefficient_.view();
  [[maybe_unused]] Device::ArrayView<
      const Real, SimulationControl::kConservedVariableNumber * SimulationControl::kDimension,
      VolumeElementTrait::kBasisFunctionNumber> variable_gradient_basis_function_coefficient_array;
  if constexpr (IsNS<SimulationControl::kEquationModel>) {
    variable_gradient_basis_function_coefficient_array = this->variable_gradient_basis_function_coefficient_.view();
  }
  const Device::ArrayView<Real, SimulationControl::kConservedVariableNumber, VolumeElementTrait::kBasisFunctionNumber>
      variable_residual_array = this->variable_residual_.view();
  queue.submit([&](sycl::handler& cgh) -> void {
    sycl::local_accessor<Real, 1> shared_flux_buffer{sycl::range<1>{SharedFlux::kBufferSize}, cgh};
    cgh.parallel_for(WorkGroup::getNdRange(element_number), [=](sycl::nd_item<1> index) -> void {
      const typename WorkGroup::WorkItem work_item{index, element_number};
      SharedFlux shared_flux{shared_flux_buffer, work_item.local_element_};
      Device::StaticMatrix<Real, SimulationControl::kConservedVariableNumber, kColumnsPerThread> residual_accumulator;
      residual_accumulator.setZero();
      for (Isize quadrature_base = 0; quadrature_base < VolumeElementTrait::kQuadratureNumber;
           quadrature_base += kQuadratureTile) {
        const Isize quadrature_index = quadrature_base + work_item.local_thread_;
        if (work_item.isValid() && quadrature_index < VolumeElementTrait::kQuadratureNumber) {
          Device::StaticVector<Real, SimulationControl::kDimension> quadrature_node_rotation_velocity;
          Device::StaticVector<Real, SimulationControl::kConservedVariableNumber> quadrature_node_conserved_variable;
          Device::StaticVector<Real, SimulationControl::kComputationalVariableNumber>
              quadrature_node_computational_variable;
          if (work_item.element_index_ >= static_number) {
            VolumeElementVariableDevice<VolumeElementTrait, SimulationControl>::getRotationVelocity(
                nodal_basis_function, variable_rotation_velocity_coefficient_array, quadrature_node_rotation_velocity,
                work_item.element_index_, quadrature_index);
          } else {
            quadrature_node_rotation_velocity.setZero();
          }
          VolumeElementVariableDevice<VolumeElementTrait, SimulationControl>::get(
              nodal_basis_function, variable_basis_function_coefficient_array, quadrature_node_conserved_variable,
              work_item.element_index_, quadrature_index);
          VariableDevice<SimulationControl>::convertComputationalFromConserved(quadrature_node_conserved_variable,
                                                                               quadrature_node_computational_variable);
          const Device::MatrixView<const Real, SimulationControl::kDimension, SimulationControl::kDimension>
              jacobian_transpose_inverse_multiply_determinant_and_weight = jacobian_transpose_inverse_array.slice(
                  work_item.element_index_, Device::Slice<SimulationControl::kDimension>::all(),
                  Device::Slice<SimulationControl::kDimension>::seqN(quadrature_index * SimulationControl::kDimension));
          Device::StaticMatrix<Real, SimulationControl::kConservedVariableNumber, SimulationControl::kDimension>
              local_flux;
          local_flux.setZero();
          const Device::DenseMatrixView<Real, SimulationControl::kConservedVariableNumber,
                                        SimulationControl::kDimension>
              local_flux_view = local_flux.view();
          ConvectiveFluxDevice<SimulationControl>::addVariableQuadratureRawFlux(
              quadrature_node_rotation_velocity, quadrature_node_conserved_variable,
              quadrature_node_computational_variable, jacobian_transpose_inverse_multiply_determinant_and_weight,
              local_flux_view);
          if constexpr (IsNS<SimulationControl::kEquationModel>) {
            Device::StaticVector<Real, SimulationControl::kConservedVariableNumber * SimulationControl::kDimension>
                quadrature_node_conserved_variable_gradient;
            Device::StaticVector<Real, SimulationControl::kPrimitiveVariableNumber * SimulationControl::kDimension>
                quadrature_node_primitive_variable_gradient;
            VolumeElementVariableGradientDevice<VolumeElementTrait, SimulationControl>::get(
                nodal_basis_function, variable_gradient_basis_function_coefficient_array,
                quadrature_node_conserved_variable_gradient, work_item.element_index_, quadrature_index);
            VariableGradientDevice<SimulationControl>::convertPrimitiveFromConserved(
                quadrature_node_computational_variable, quadrature_node_conserved_variable_gradient,
                quadrature_node_primitive_variable_gradient);
            ViscousFluxDevice<SimulationControl>::minusVariableQuadratureRawFlux(
                quadrature_node_computational_variable, quadrature_node_primitive_variable_gradient,
                jacobian_transpose_inverse_multiply_determinant_and_weight, local_flux_view);
          }
#pragma unroll
          for (Isize component = 0; component < SimulationControl::kConservedVariableNumber; component++) {
#pragma unroll
            for (Isize direction = 0; direction < SimulationControl::kDimension; direction++) {
              shared_flux(component * SimulationControl::kDimension + direction, work_item.local_thread_) =
                  local_flux(component, direction);
            }
          }
          if constexpr (SimulationControl::kSourceTerm != SourceTermEnum::None) {
            Device::StaticVector<Real, SimulationControl::kConservedVariableNumber> local_source;
            const Device::VectorView<const Real, VolumeElementTrait::kQuadratureNumber>
                jacobian_determinant_multiply_weight =
                    jacobian_determinant_multiply_weight_array.view(work_item.element_index_);
            source_term.computeSourceQuadrature(quadrature_node_computational_variable, local_source,
                                                jacobian_determinant_multiply_weight(quadrature_index));
#pragma unroll
            for (Isize component = 0; component < SimulationControl::kConservedVariableNumber; component++) {
              shared_flux(kSharedFluxRows + component, work_item.local_thread_) = local_source(component);
            }
          }
        }
        work_item.barrier();
        const Isize tile_quadrature_count = (quadrature_base + kQuadratureTile <= VolumeElementTrait::kQuadratureNumber)
                                                ? kQuadratureTile
                                                : (VolumeElementTrait::kQuadratureNumber - quadrature_base);
        if (work_item.isValid()) {
          for (Isize local_quadrature = 0; local_quadrature < tile_quadrature_count; local_quadrature++) {
            const Isize quadrature_point = quadrature_base + local_quadrature;
            for (Isize direction = 0; direction < SimulationControl::kDimension; direction++) {
              const Isize gradient_row = direction * VolumeElementTrait::kQuadratureNumber + quadrature_point;
              Device::StaticVector<Real, SimulationControl::kConservedVariableNumber> flux_values;
#pragma unroll
              for (Isize component = 0; component < SimulationControl::kConservedVariableNumber; component++) {
                flux_values(component) =
                    shared_flux(component * SimulationControl::kDimension + direction, local_quadrature);
              }
#pragma unroll
              for (Isize column_index = 0; column_index < kColumnsPerThread; column_index++) {
                const Isize basis_index = work_item.local_thread_ + column_index * WorkGroup::kThreadPerElement;
                if (basis_index < VolumeElementTrait::kBasisFunctionNumber) {
                  const Real gradient_basis = nodal_gradient_basis_function_transpose(basis_index, gradient_row);
#pragma unroll
                  for (Isize component = 0; component < SimulationControl::kConservedVariableNumber; component++) {
                    residual_accumulator(component, column_index) += flux_values(component) * gradient_basis;
                  }
                }
              }
            }
            if constexpr (SimulationControl::kSourceTerm != SourceTermEnum::None) {
              Device::StaticVector<Real, SimulationControl::kConservedVariableNumber> source_values;
#pragma unroll
              for (Isize component = 0; component < SimulationControl::kConservedVariableNumber; component++) {
                source_values(component) = shared_flux(kSharedFluxRows + component, local_quadrature);
              }
#pragma unroll
              for (Isize column_index = 0; column_index < kColumnsPerThread; column_index++) {
                const Isize basis_index = work_item.local_thread_ + column_index * WorkGroup::kThreadPerElement;
                if (basis_index < VolumeElementTrait::kBasisFunctionNumber) {
                  const Real basis_value = nodal_basis_function(quadrature_point, basis_index);
#pragma unroll
                  for (Isize component = 0; component < SimulationControl::kConservedVariableNumber; component++) {
                    residual_accumulator(component, column_index) += source_values(component) * basis_value;
                  }
                }
              }
            }
          }
        }
        if (quadrature_base + kQuadratureTile < VolumeElementTrait::kQuadratureNumber) {
          work_item.barrier();
        }
      }
      if (work_item.isValid()) {
        const Device::MatrixView<Real, SimulationControl::kConservedVariableNumber,
                                 VolumeElementTrait::kBasisFunctionNumber>
            variable_residual = variable_residual_array.view(work_item.element_index_);
        for (Isize column_index = 0; column_index < kColumnsPerThread; column_index++) {
          const Isize basis_index = work_item.local_thread_ + column_index * WorkGroup::kThreadPerElement;
          if (basis_index < VolumeElementTrait::kBasisFunctionNumber) {
            for (Isize component = 0; component < SimulationControl::kConservedVariableNumber; component++) {
              variable_residual(component, basis_index) = residual_accumulator(component, column_index);
            }
          }
        }
      }
    });
  });
}

template <typename VolumeElementTrait, typename SimulationControl>
inline void VolumeElementSolverDevice<VolumeElementTrait, SimulationControl>::computeVolumeElementQuadrature(
    const VolumeElementMeshDevice<VolumeElementTrait>& volume_element_mesh,
    [[maybe_unused]] const SourceTermDevice<SimulationControl>& source_term) {
  if constexpr (IsTensorProductElement<VolumeElementTrait>) {
    this->computeTensorVolumeElementQuadrature(volume_element_mesh, source_term);
  } else {
    this->computeDenseVolumeElementQuadrature(volume_element_mesh, source_term);
  }
}

template <typename SimulationControl>
inline void SolverDevice<SimulationControl>::computeVolumeQuadrature(
    const MeshDevice<SimulationControl>& mesh,
    [[maybe_unused]] const SourceTermDevice<SimulationControl>& source_term) {
  forEachVolumeElementType<SimulationControl>([&]<typename VolumeElementTrait>() -> void {
    VolumeElementSolverDevice<VolumeElementTrait, SimulationControl>& volume_element_solver =
        this->*getVolumeElement<VolumeElementTrait>();
    const VolumeElementMeshDevice<VolumeElementTrait>& volume_element_mesh =
        mesh.*MeshDevice<SimulationControl>::template getVolumeElement<VolumeElementTrait>();
    volume_element_solver.computeVolumeElementQuadrature(volume_element_mesh, source_term);
  });
}
#endif  // SUBROSA_DG_GPU

template <typename VolumeElementTrait, typename SimulationControl>
inline void VolumeElementSolver<VolumeElementTrait, SimulationControl>::computeVolumeElementGradientQuadrature(
    const VolumeElementMesh<VolumeElementTrait>& volume_element_mesh) {
  tbb::parallel_for(tbb::blocked_range<Isize>(0, this->number_), [&](const tbb::blocked_range<Isize>& range) -> void {
    for (Isize i = range.begin(); i != range.end(); i++) {
      // Strong form: R_E^base = int_{Omega_E} (grad u_h) phi_i dV = sum_q [J_q^w * grad_xi(u_h(xi_q))] phi_i(xi_q).
      if constexpr (IsTensorProductElement<VolumeElementTrait>) {
        if constexpr (SupportsAffineGeometry<VolumeElementTrait>) {
          if (volume_element_mesh.isAffineElement(i)) {
            const Isize affine_index = volume_element_mesh.getAffineIndex(i);
            MassOperator<VolumeElementTrait>::applyAffineVolumeGradientFromGmsh(
                this->variable_basis_function_coefficient_(i), volume_element_mesh.mass_matrix_1d_,
                volume_element_mesh.stiffness_matrix_1d_, volume_element_mesh.affine_jacobian_cofactor_(affine_index),
                this->variable_volume_gradient_residual_(i));
            continue;
          }
        }
        const Isize non_affine_index =
            SupportsAffineGeometry<VolumeElementTrait> ? volume_element_mesh.getNonAffineIndex(i) : i;
        std::array<
            Eigen::Matrix<Real, SimulationControl::kConservedVariableNumber, VolumeElementTrait::kQuadratureNumber>,
            SimulationControl::kDimension>
            reference_gradient;
        TensorOperator<VolumeElementTrait>::evaluateReferenceGradientFromGmsh(
            this->variable_basis_function_coefficient_(i), volume_element_mesh.basis_1d_,
            volume_element_mesh.gradient_basis_1d_, reference_gradient);
        Eigen::Matrix<Real, SimulationControl::kConservedVariableNumber * SimulationControl::kDimension,
                      VolumeElementTrait::kQuadratureNumber>
            weighted_physical_gradient;
        for (Isize j = 0; j < VolumeElementTrait::kQuadratureNumber; j++) {
          const Eigen::Matrix<Real, SimulationControl::kDimension, SimulationControl::kDimension>&
              jacobian_transpose_inverse_multiply_determinant_and_weight =
                  volume_element_mesh.jacobian_transpose_inverse_multiply_determinant_and_weight_(non_affine_index)(
                      Eigen::placeholders::all,
                      Eigen::seqN(j * SimulationControl::kDimension, Eigen::fix<SimulationControl::kDimension>));
          Eigen::Matrix<Real, SimulationControl::kDimension, SimulationControl::kConservedVariableNumber>
              quadrature_node_reference_gradient;
          for (Isize direction = 0; direction < SimulationControl::kDimension; direction++) {
            quadrature_node_reference_gradient.row(direction) =
                reference_gradient[static_cast<Usize>(direction)].col(j).transpose();
          }
          Eigen::Matrix<Real, SimulationControl::kDimension, SimulationControl::kConservedVariableNumber>
              physical_gradient;
          physical_gradient.noalias() =
              jacobian_transpose_inverse_multiply_determinant_and_weight * quadrature_node_reference_gradient;
          // Column-major reshaped() of (d x C) aligns with row index (c * d + a).
          weighted_physical_gradient.col(j) = physical_gradient.reshaped();
        }
        TensorOperator<VolumeElementTrait>::projectValueToGmsh(
            weighted_physical_gradient, volume_element_mesh.basis_1d_, this->variable_volume_gradient_residual_(i));
      } else {
        const Eigen::Matrix<Real, VolumeElementTrait::kDimension * VolumeElementTrait::kQuadratureNumber,
                            SimulationControl::kConservedVariableNumber>
            reference_gradient = volume_element_mesh.nodal_gradient_basis_function_ *
                                 this->variable_basis_function_coefficient_(i).transpose();
        Eigen::Matrix<Real, SimulationControl::kConservedVariableNumber * SimulationControl::kDimension,
                      VolumeElementTrait::kQuadratureNumber>
            weighted_physical_gradient;
        for (Isize j = 0; j < VolumeElementTrait::kQuadratureNumber; j++) {
          const Eigen::Matrix<Real, SimulationControl::kDimension, SimulationControl::kDimension>&
              jacobian_transpose_inverse_multiply_determinant_and_weight =
                  volume_element_mesh.jacobian_transpose_inverse_multiply_determinant_and_weight_(i)(
                      Eigen::placeholders::all,
                      Eigen::seqN(j * SimulationControl::kDimension, Eigen::fix<SimulationControl::kDimension>));
          Eigen::Matrix<Real, SimulationControl::kDimension, SimulationControl::kConservedVariableNumber>
              physical_gradient;
          physical_gradient.noalias() =
              jacobian_transpose_inverse_multiply_determinant_and_weight *
              reference_gradient(Eigen::seqN(j, Eigen::fix<SimulationControl::kDimension>,
                                             Eigen::fix<VolumeElementTrait::kQuadratureNumber>),
                                 Eigen::placeholders::all);
          // Column-major reshaped() of (d x C) aligns with row index (c * d + a).
          weighted_physical_gradient.col(j) = physical_gradient.reshaped();
        }
        this->variable_volume_gradient_residual_(i).noalias() =
            weighted_physical_gradient * volume_element_mesh.nodal_basis_function_;
      }
    }
  });
}

template <typename SimulationControl>
inline void Solver<SimulationControl>::computeVolumeGradientQuadrature(const Mesh<SimulationControl>& mesh) {
  forEachVolumeElementType<SimulationControl>([&]<typename VolumeElementTrait>() -> void {
    VolumeElementSolver<VolumeElementTrait, SimulationControl>& volume_element_solver =
        this->*getVolumeElement<VolumeElementTrait>();
    const VolumeElementMesh<VolumeElementTrait>& volume_element_mesh =
        mesh.*Mesh<SimulationControl>::template getVolumeElement<VolumeElementTrait>();
    volume_element_solver.computeVolumeElementGradientQuadrature(volume_element_mesh);
  });
}

#ifdef SUBROSA_DG_GPU
template <typename VolumeElementTrait, typename SimulationControl>
template <typename StoreCallback>
[[gnu::always_inline]] inline void
VolumeElementSolverDevice<VolumeElementTrait, SimulationControl>::applyWeightedJacobianToReferenceGradient(
    const Device::StaticMatrix<Real, SimulationControl::kConservedVariableNumber, SimulationControl::kDimension>&
        reference_gradient,
    const Device::MatrixView<const Real, SimulationControl::kDimension, SimulationControl::kDimension>
        jacobian_transpose_inverse_multiply_determinant_and_weight,
    StoreCallback&& store_weighted_gradient)
  requires IsTensorProductElement<VolumeElementTrait>
{
  // Avoid unrolling direction so only one kDimension-scalar row of J_q^w is live alongside reference_gradient.
#pragma clang loop unroll(disable)
  for (Isize direction = 0; direction < SimulationControl::kDimension; direction++) {
    Device::StaticVector<Real, SimulationControl::kDimension> jacobian_row;
#pragma unroll
    for (Isize reference_axis = 0; reference_axis < SimulationControl::kDimension; reference_axis++) {
      jacobian_row(reference_axis) =
          jacobian_transpose_inverse_multiply_determinant_and_weight(direction, reference_axis);
    }
#pragma unroll
    for (Isize component = 0; component < SimulationControl::kConservedVariableNumber; component++) {
      Real weighted_gradient = 0.0_r;
#pragma unroll
      for (Isize reference_axis = 0; reference_axis < SimulationControl::kDimension; reference_axis++) {
        weighted_gradient += jacobian_row(reference_axis) * reference_gradient(component, reference_axis);
      }
      store_weighted_gradient(component * SimulationControl::kDimension + direction, weighted_gradient);
    }
  }
}

template <typename VolumeElementTrait, typename SimulationControl>
inline void
VolumeElementSolverDevice<VolumeElementTrait, SimulationControl>::computeAffineTensorVolumeElementGradientQuadrature(
    const VolumeElementMeshDevice<VolumeElementTrait>& volume_element_mesh, const ElementBucketRange bucket)
  requires(IsTensorProductElement<VolumeElementTrait> && SupportsAffineGeometry<VolumeElementTrait>)
{
  // Direct 1D (M_1d, S_1d) contractions pulling the constant affine cofactor matrix outside the reference contractions
  // (zero quadrature loop, <= 28 KiB SMEM even at 3D P5 FP64).
  using Plan = AffineVolumeGradientPlan<VolumeElementTrait, SimulationControl::kConservedVariableNumber>;
  using WorkGroup = Plan::WorkGroup;
  using SharedOperator1d = Plan::SharedOperator1d;
  const Device::DenseMatrixView<const Real, VolumeElementTrait::kNodeNumber1d, VolumeElementTrait::kNodeNumber1d>
      mass_matrix_1d = volume_element_mesh.mass_matrix_1d_.view();
  const Device::DenseMatrixView<const Real, VolumeElementTrait::kNodeNumber1d, VolumeElementTrait::kNodeNumber1d>
      stiffness_matrix_1d = volume_element_mesh.stiffness_matrix_1d_.view();
  const Device::ArrayView<const Real, VolumeElementTrait::kDimension, VolumeElementTrait::kDimension>
      affine_jacobian_cofactor_array = volume_element_mesh.affine_jacobian_cofactor_.view();
  const Device::ArrayView<const Real, SimulationControl::kConservedVariableNumber,
                          VolumeElementTrait::kBasisFunctionNumber>
      variable_basis_function_coefficient_array = this->variable_basis_function_coefficient_.view();
  const Device::ArrayView<Real, SimulationControl::kConservedVariableNumber * VolumeElementTrait::kDimension,
                          VolumeElementTrait::kBasisFunctionNumber>
      variable_volume_gradient_residual_array = this->variable_volume_gradient_residual_.view();
  queue.submit([&](sycl::handler& cgh) -> void {
    sycl::local_accessor<Real, 1> shared_buffer{sycl::range<1>{Plan::kSharedBufferSize}, cgh};
    cgh.parallel_for(
        WorkGroup::getNdRange(bucket.count_),
        [=] [[gnu::always_inline]] (
            sycl::nd_item<1> index) [[sycl::reqd_work_group_size(WorkGroup::kWorkGroupSize)]] -> void {
          const typename WorkGroup::WorkItem work_item{index, bucket};
          const SharedOperator1d shared_mass_1d{shared_buffer, Plan::kMass1dOffset};
          const SharedOperator1d shared_stiffness_1d{shared_buffer, Plan::kStiffness1dOffset};
          shared_mass_1d.load(work_item, mass_matrix_1d);
          shared_stiffness_1d.load(work_item, stiffness_matrix_1d);
          Device::StaticMatrix<Real, VolumeElementTrait::kDimension, VolumeElementTrait::kDimension> affine_cofactor;
          if (work_item.isValid()) {
            const Device::MatrixView<const Real, VolumeElementTrait::kDimension, VolumeElementTrait::kDimension>
                cofactor_view = affine_jacobian_cofactor_array.view(work_item.bucketIndex(bucket));
#pragma unroll
            for (Isize col = 0; col < VolumeElementTrait::kDimension; col++) {
#pragma unroll
              for (Isize row = 0; row < VolumeElementTrait::kDimension; row++) {
                affine_cofactor(row, col) = cofactor_view(row, col);
              }
            }
          }
          MassOperatorDevice<VolumeElementTrait>::template applyAffineVolumeGradientInShared<
              SimulationControl::kConservedVariableNumber>(
              work_item, shared_buffer, shared_mass_1d, shared_stiffness_1d, affine_cofactor,
              variable_basis_function_coefficient_array, variable_volume_gradient_residual_array);
        });
  });
}

template <typename VolumeElementTrait, typename SimulationControl>
inline void
VolumeElementSolverDevice<VolumeElementTrait, SimulationControl>::computeNonAffineTensorVolumeElementGradientQuadrature(
    const VolumeElementMeshDevice<VolumeElementTrait>& volume_element_mesh, const ElementBucketRange bucket)
  requires IsTensorProductElement<VolumeElementTrait>
{
  using TensorOperator = TensorOperatorDevice<VolumeElementTrait>;
  using Plan = TensorVolumeGradientPlan<VolumeElementTrait, SimulationControl::kConservedVariableNumber>;
  using WorkGroup = Plan::WorkGroup;
  using SharedBasis1d = TensorOperator::SharedBasis1d;
  using SharedConservedVariable = Plan::SharedConservedVariable;
  using SliceWorkspace = TensorSliceWorkspace<VolumeElementTrait, WorkGroup::kElementBlock>;
  const Device::DenseMatrixView<const Real, VolumeElementTrait::kQuadratureNumber1d, VolumeElementTrait::kNodeNumber1d>
      basis_1d = volume_element_mesh.basis_1d_.view();
  const Device::DenseMatrixView<const Real, VolumeElementTrait::kQuadratureNumber1d, VolumeElementTrait::kNodeNumber1d>
      gradient_basis_1d = volume_element_mesh.gradient_basis_1d_.view();
  const Device::ArrayView<const Real, VolumeElementTrait::kDimension,
                          VolumeElementTrait::kDimension * VolumeElementTrait::kQuadratureNumber>
      jacobian_transpose_inverse_array =
          volume_element_mesh.jacobian_transpose_inverse_multiply_determinant_and_weight_.view();
  const Device::ArrayView<const Real, SimulationControl::kConservedVariableNumber,
                          VolumeElementTrait::kBasisFunctionNumber>
      variable_basis_function_coefficient_array = this->variable_basis_function_coefficient_.view();
  const Device::ArrayView<Real, SimulationControl::kConservedVariableNumber * SimulationControl::kDimension,
                          VolumeElementTrait::kBasisFunctionNumber>
      variable_volume_gradient_residual_array = this->variable_volume_gradient_residual_.view();
  // Keep a single compact non-affine element index live across the slice loop (adding global_offset only at
  // load/store) to prevent FP32 register spill on sm_80.
  const Isize global_offset = bucket.global_offset_;
  const Isize element_count = bucket.count_;
  queue.submit([&](sycl::handler& cgh) -> void {
    sycl::local_accessor<Real, 1> shared_buffer{sycl::range<1>{Plan::kSharedBufferSize}, cgh};
    cgh.parallel_for(
        WorkGroup::getNdRange(element_count),
        [=] [[gnu::always_inline]] (
            sycl::nd_item<1> index) [[sycl::reqd_work_group_size(WorkGroup::kWorkGroupSize)]] -> void {
          const typename WorkGroup::WorkItem work_item{index, element_count};
          const SharedBasis1d shared_basis_1d{shared_buffer, 0};
          shared_basis_1d.load(work_item, basis_1d, gradient_basis_1d);
          if constexpr (Plan::kCanStageConservedVariable) {
            if (work_item.isValid()) {
              SharedConservedVariable shared_conserved_variable{shared_buffer, work_item.local_element_,
                                                                SharedBasis1d::kBufferSize};
              TensorOperator::loadGmshToSharedTensor(
                  work_item, variable_basis_function_coefficient_array.view(global_offset + work_item.element_index_),
                  shared_conserved_variable);
            }
          }
          work_item.barrier();
          const SliceWorkspace slice_workspace{shared_buffer, work_item.local_element_, Plan::kScratchOffset};
          Device::StaticMatrix<Real, SimulationControl::kConservedVariableNumber * SimulationControl::kDimension,
                               Plan::kNodesPerThread>
              residual_accumulator;
          residual_accumulator.setZero();
          for (Isize quadrature_k = 0; quadrature_k < TensorOperator::kSliceCountZ; quadrature_k++) {
            Device::StaticMatrix<Real, SimulationControl::kConservedVariableNumber, SimulationControl::kDimension>
                reference_gradient;
            if constexpr (Plan::kCanStageConservedVariable) {
              const SharedConservedVariable shared_conserved_variable{shared_buffer, work_item.local_element_,
                                                                      SharedBasis1d::kBufferSize};
              TensorOperator::template evaluateSliceReferenceGradientFromShared<Plan::kForwardBatch>(
                  work_item, shared_basis_1d, shared_conserved_variable, slice_workspace, quadrature_k,
                  reference_gradient);
            } else {
              const typename WorkGroup::WorkItem global_work_item{index, bucket};
              TensorOperator::template evaluateSliceReferenceGradientFromGlobal<Plan::kForwardBatch>(
                  global_work_item, shared_basis_1d, variable_basis_function_coefficient_array, slice_workspace,
                  quadrature_k, reference_gradient);
            }
            if constexpr (Plan::kBackwardBatch ==
                          SimulationControl::kConservedVariableNumber * SimulationControl::kDimension) {
              // Wait until all threads finish reading forward slice_mixed, then stream J_q^w * grad_xi(u_h) directly
              // into slice_quadrature in SMEM to avoid holding both reference_gradient and weighted_physical_gradient
              // in registers.
              work_item.barrier();
              if (work_item.isValid() && work_item.local_thread_ < TensorOperator::kSliceQuadratureNumber) {
                const Isize quadrature_index =
                    work_item.local_thread_ + quadrature_k * TensorOperator::kSliceQuadratureNumber;
                const Device::MatrixView<const Real, SimulationControl::kDimension, SimulationControl::kDimension>
                    jacobian_transpose_inverse_multiply_determinant_and_weight = jacobian_transpose_inverse_array.slice(
                        work_item.element_index_, Device::Slice<SimulationControl::kDimension>::all(),
                        Device::Slice<SimulationControl::kDimension>::seqN(quadrature_index *
                                                                           SimulationControl::kDimension));
                using QuadratureSlice =
                    SliceWorkspace::template BackwardValueQuadratureSlice<SimulationControl::kConservedVariableNumber *
                                                                          SimulationControl::kDimension>;
                QuadratureSlice slice_quadrature =
                    slice_workspace.template backwardValueQuadratureSlice<SimulationControl::kConservedVariableNumber *
                                                                          SimulationControl::kDimension>();
                VolumeElementSolverDevice::applyWeightedJacobianToReferenceGradient(
                    reference_gradient, jacobian_transpose_inverse_multiply_determinant_and_weight,
                    [&] [[gnu::always_inline]] (const Isize gradient_row, const Real weighted_gradient) -> void {
                      slice_quadrature(gradient_row, work_item.local_thread_) = weighted_gradient;
                    });
              }
              work_item.barrier();
              TensorOperator::template projectSliceValueAndAccumulate<SimulationControl::kConservedVariableNumber *
                                                                      SimulationControl::kDimension>(
                  work_item, shared_basis_1d, slice_workspace, quadrature_k, 0, residual_accumulator);
            } else {
              Device::StaticVector<Real, SimulationControl::kConservedVariableNumber * SimulationControl::kDimension>
                  weighted_physical_gradient;
              if (work_item.isValid() && work_item.local_thread_ < TensorOperator::kSliceQuadratureNumber) {
                const Isize quadrature_index =
                    work_item.local_thread_ + quadrature_k * TensorOperator::kSliceQuadratureNumber;
                const Device::MatrixView<const Real, SimulationControl::kDimension, SimulationControl::kDimension>
                    jacobian_transpose_inverse_multiply_determinant_and_weight = jacobian_transpose_inverse_array.slice(
                        work_item.element_index_, Device::Slice<SimulationControl::kDimension>::all(),
                        Device::Slice<SimulationControl::kDimension>::seqN(quadrature_index *
                                                                           SimulationControl::kDimension));
                VolumeElementSolverDevice::applyWeightedJacobianToReferenceGradient(
                    reference_gradient, jacobian_transpose_inverse_multiply_determinant_and_weight,
                    [&] [[gnu::always_inline]] (const Isize gradient_row, const Real weighted_gradient) -> void {
                      weighted_physical_gradient(gradient_row) = weighted_gradient;
                    });
              }
              // Wait until all threads finish reading forward slice_mixed before backward projection overwrites
              // scratch.
              work_item.barrier();
              for (Isize row_offset = 0;
                   row_offset < SimulationControl::kConservedVariableNumber * SimulationControl::kDimension;
                   row_offset += Plan::kBackwardBatch) {
                TensorOperator::template stageSliceValue<Plan::kBackwardBatch>(work_item, slice_workspace, row_offset,
                                                                               weighted_physical_gradient);
                TensorOperator::template projectSliceValueAndAccumulate<Plan::kBackwardBatch>(
                    work_item, shared_basis_1d, slice_workspace, quadrature_k, row_offset, residual_accumulator);
                if (row_offset + Plan::kBackwardBatch <
                    SimulationControl::kConservedVariableNumber * SimulationControl::kDimension) {
                  work_item.barrier();
                }
              }
            }
            if constexpr (TensorOperator::kSliceCountZ > 1) {
              if (quadrature_k + 1 < TensorOperator::kSliceCountZ) {
                work_item.barrier();
              }
            }
          }
          if (work_item.isValid()) {
            TensorOperator::storeRegisterTensorToGmsh(
                work_item, residual_accumulator,
                variable_volume_gradient_residual_array.view(global_offset + work_item.element_index_));
          }
        });
  });
}

template <typename VolumeElementTrait, typename SimulationControl>
inline void
VolumeElementSolverDevice<VolumeElementTrait, SimulationControl>::computeTensorVolumeElementGradientQuadrature(
    const VolumeElementMeshDevice<VolumeElementTrait>& volume_element_mesh)
  requires IsTensorProductElement<VolumeElementTrait>
{
  if constexpr (SupportsAffineGeometry<VolumeElementTrait>) {
    volume_element_mesh.forEachAffineBucket([&](const ElementBucketRange bucket) -> void {
      this->computeAffineTensorVolumeElementGradientQuadrature(volume_element_mesh, bucket);
    });
  }
  const ElementBucketRange non_affine_bucket = volume_element_mesh.nonAffineBucket();
  if (!non_affine_bucket.empty()) {
    this->computeNonAffineTensorVolumeElementGradientQuadrature(volume_element_mesh, non_affine_bucket);
  }
}

template <typename VolumeElementTrait, typename SimulationControl>
inline void
VolumeElementSolverDevice<VolumeElementTrait, SimulationControl>::computeDenseVolumeElementGradientQuadrature(
    const VolumeElementMeshDevice<VolumeElementTrait>& volume_element_mesh)
  requires(!IsTensorProductElement<VolumeElementTrait>)
{
  using WorkGroup = Device::VolumeWorkGroup<VolumeElementTrait::kBasisFunctionNumber>;
  constexpr Isize kQuadratureTile = WorkGroup::kThreadPerElement;
  constexpr Isize kColumnsPerThread = WorkGroup::getColumnsPerThread(VolumeElementTrait::kBasisFunctionNumber);
  using SharedWeightedGradient =
      Device::SharedMatrix<Real, SimulationControl::kConservedVariableNumber * SimulationControl::kDimension,
                           kQuadratureTile, WorkGroup::kElementBlock>;
  const Isize element_number = this->number_;
  const Device::DenseMatrixView<const Real, VolumeElementTrait::kBasisFunctionNumber,
                                VolumeElementTrait::kQuadratureNumber>
      nodal_basis_function_transpose = volume_element_mesh.nodal_basis_function_transpose_.view();
  const Device::DenseMatrixView<const Real, VolumeElementTrait::kDimension * VolumeElementTrait::kQuadratureNumber,
                                VolumeElementTrait::kBasisFunctionNumber>
      nodal_gradient_basis_function = volume_element_mesh.nodal_gradient_basis_function_.view();
  const Device::ArrayView<const Real, VolumeElementTrait::kDimension,
                          VolumeElementTrait::kDimension * VolumeElementTrait::kQuadratureNumber>
      jacobian_transpose_inverse_array =
          volume_element_mesh.jacobian_transpose_inverse_multiply_determinant_and_weight_.view();
  const Device::ArrayView<const Real, SimulationControl::kConservedVariableNumber,
                          VolumeElementTrait::kBasisFunctionNumber>
      variable_basis_function_coefficient_array = this->variable_basis_function_coefficient_.view();
  const Device::ArrayView<Real, SimulationControl::kConservedVariableNumber * SimulationControl::kDimension,
                          VolumeElementTrait::kBasisFunctionNumber>
      variable_volume_gradient_residual_array = this->variable_volume_gradient_residual_.view();
  queue.submit([&](sycl::handler& cgh) -> void {
    sycl::local_accessor<Real, 1> shared_weighted_gradient_buffer{sycl::range<1>{SharedWeightedGradient::kBufferSize},
                                                                  cgh};
    cgh.parallel_for(WorkGroup::getNdRange(element_number), [=](sycl::nd_item<1> index) -> void {
      const typename WorkGroup::WorkItem work_item{index, element_number};
      SharedWeightedGradient shared_weighted_gradient{shared_weighted_gradient_buffer, work_item.local_element_};
      Device::StaticMatrix<Real, SimulationControl::kConservedVariableNumber * SimulationControl::kDimension,
                           kColumnsPerThread>
          residual_accumulator;
      residual_accumulator.setZero();
      for (Isize quadrature_base = 0; quadrature_base < VolumeElementTrait::kQuadratureNumber;
           quadrature_base += kQuadratureTile) {
        const Isize quadrature_index = quadrature_base + work_item.local_thread_;
        if (work_item.isValid() && quadrature_index < VolumeElementTrait::kQuadratureNumber) {
          const Device::MatrixView<const Real, SimulationControl::kConservedVariableNumber,
                                   VolumeElementTrait::kBasisFunctionNumber>
              variable_basis_function_coefficient =
                  variable_basis_function_coefficient_array.view(work_item.element_index_);
          Device::StaticMatrix<Real, SimulationControl::kConservedVariableNumber, SimulationControl::kDimension>
              reference_gradient;
          reference_gradient.setZero();
          for (Isize basis_index = 0; basis_index < VolumeElementTrait::kBasisFunctionNumber; basis_index++) {
            Device::StaticVector<Real, SimulationControl::kDimension> gradient_basis;
#pragma unroll
            for (Isize reference_direction = 0; reference_direction < SimulationControl::kDimension;
                 reference_direction++) {
              gradient_basis(reference_direction) = nodal_gradient_basis_function(
                  reference_direction * VolumeElementTrait::kQuadratureNumber + quadrature_index, basis_index);
            }
#pragma unroll
            for (Isize component = 0; component < SimulationControl::kConservedVariableNumber; component++) {
              const Real coefficient = variable_basis_function_coefficient(component, basis_index);
#pragma unroll
              for (Isize reference_direction = 0; reference_direction < SimulationControl::kDimension;
                   reference_direction++) {
                reference_gradient(component, reference_direction) += coefficient * gradient_basis(reference_direction);
              }
            }
          }
          const Device::MatrixView<const Real, SimulationControl::kDimension, SimulationControl::kDimension>
              jacobian_transpose_inverse_multiply_determinant_and_weight = jacobian_transpose_inverse_array.slice(
                  work_item.element_index_, Device::Slice<SimulationControl::kDimension>::all(),
                  Device::Slice<SimulationControl::kDimension>::seqN(quadrature_index * SimulationControl::kDimension));
          // Transform reference gradients to J_q^w * grad_xi(u_h) in SMEM, eliminating SharedJacobian.
#pragma unroll
          for (Isize direction = 0; direction < SimulationControl::kDimension; direction++) {
            Device::StaticVector<Real, SimulationControl::kDimension> jacobian_row;
#pragma unroll
            for (Isize col = 0; col < SimulationControl::kDimension; col++) {
              jacobian_row(col) = jacobian_transpose_inverse_multiply_determinant_and_weight(direction, col);
            }
#pragma unroll
            for (Isize component = 0; component < SimulationControl::kConservedVariableNumber; component++) {
              Real weighted_gradient = 0.0_r;
#pragma unroll
              for (Isize col = 0; col < SimulationControl::kDimension; col++) {
                weighted_gradient += jacobian_row(col) * reference_gradient(component, col);
              }
              shared_weighted_gradient(component * SimulationControl::kDimension + direction, work_item.local_thread_) =
                  weighted_gradient;
            }
          }
        }
        work_item.barrier();
        const Isize tile_quadrature_count = (quadrature_base + kQuadratureTile <= VolumeElementTrait::kQuadratureNumber)
                                                ? kQuadratureTile
                                                : (VolumeElementTrait::kQuadratureNumber - quadrature_base);
        if (work_item.isValid()) {
          for (Isize local_quadrature = 0; local_quadrature < tile_quadrature_count; local_quadrature++) {
            const Isize quadrature_point = quadrature_base + local_quadrature;
            Device::StaticVector<Real, kColumnsPerThread> basis_values;
#pragma unroll
            for (Isize column_index = 0; column_index < kColumnsPerThread; column_index++) {
              const Isize basis_index = work_item.local_thread_ + column_index * WorkGroup::kThreadPerElement;
              basis_values(column_index) = (basis_index < VolumeElementTrait::kBasisFunctionNumber)
                                               ? nodal_basis_function_transpose(basis_index, quadrature_point)
                                               : 0.0_r;
            }
#pragma unroll
            for (Isize gradient_component = 0;
                 gradient_component < SimulationControl::kConservedVariableNumber * SimulationControl::kDimension;
                 gradient_component++) {
              const Real weighted_gradient = shared_weighted_gradient(gradient_component, local_quadrature);
#pragma unroll
              for (Isize column_index = 0; column_index < kColumnsPerThread; column_index++) {
                residual_accumulator(gradient_component, column_index) +=
                    weighted_gradient * basis_values(column_index);
              }
            }
          }
        }
        if (quadrature_base + kQuadratureTile < VolumeElementTrait::kQuadratureNumber) {
          work_item.barrier();
        }
      }
      if (work_item.isValid()) {
        const Device::MatrixView<Real, SimulationControl::kConservedVariableNumber * SimulationControl::kDimension,
                                 VolumeElementTrait::kBasisFunctionNumber>
            volume_gradient_residual = variable_volume_gradient_residual_array.view(work_item.element_index_);
        for (Isize column_index = 0; column_index < kColumnsPerThread; column_index++) {
          const Isize basis_index = work_item.local_thread_ + column_index * WorkGroup::kThreadPerElement;
          if (basis_index < VolumeElementTrait::kBasisFunctionNumber) {
            for (Isize gradient_component = 0;
                 gradient_component < SimulationControl::kConservedVariableNumber * SimulationControl::kDimension;
                 gradient_component++) {
              volume_gradient_residual(gradient_component, basis_index) =
                  residual_accumulator(gradient_component, column_index);
            }
          }
        }
      }
    });
  });
}

template <typename VolumeElementTrait, typename SimulationControl>
inline void VolumeElementSolverDevice<VolumeElementTrait, SimulationControl>::computeVolumeElementGradientQuadrature(
    const VolumeElementMeshDevice<VolumeElementTrait>& volume_element_mesh) {
  if constexpr (IsTensorProductElement<VolumeElementTrait>) {
    this->computeTensorVolumeElementGradientQuadrature(volume_element_mesh);
  } else {
    this->computeDenseVolumeElementGradientQuadrature(volume_element_mesh);
  }
}

template <typename SimulationControl>
inline void SolverDevice<SimulationControl>::computeVolumeGradientQuadrature(
    const MeshDevice<SimulationControl>& mesh) {
  forEachVolumeElementType<SimulationControl>([&]<typename VolumeElementTrait>() -> void {
    VolumeElementSolverDevice<VolumeElementTrait, SimulationControl>& volume_element_solver =
        this->*getVolumeElement<VolumeElementTrait>();
    const VolumeElementMeshDevice<VolumeElementTrait>& volume_element_mesh =
        mesh.*MeshDevice<SimulationControl>::template getVolumeElement<VolumeElementTrait>();
    volume_element_solver.computeVolumeElementGradientQuadrature(volume_element_mesh);
  });
}
#endif  // SUBROSA_DG_GPU

template <typename AdjacencyElementTrait, typename SimulationControl>
[[nodiscard]] inline Eigen::Ref<Eigen::Vector<Real, SimulationControl::kConservedVariableNumber>>
AdjacencyElementSolver<AdjacencyElementTrait, SimulationControl>::getVariableAdjacencyQuadrature(
    Solver<SimulationControl>& solver, const AdjacencyParent& parent, const Isize quadrature_node_sequence_in_parent) {
  return dispatchAdjacencyParentVolumeElement<AdjacencyElementTrait, SimulationControl>(
      parent.gmsh_type_,
      [&]<typename VolumeElementTrait>()
          -> Eigen::Ref<Eigen::Vector<Real, SimulationControl::kConservedVariableNumber>> {
        VolumeElementSolver<VolumeElementTrait, SimulationControl>& volume_element_solver =
            solver.*Solver<SimulationControl>::template getVolumeElement<VolumeElementTrait>();
        return volume_element_solver.variable_adjacency_quadrature_(parent.index_)
            .col(quadrature_node_sequence_in_parent);
      });
}

template <typename AdjacencyElementTrait, typename SimulationControl>
inline void AdjacencyElementSolver<AdjacencyElementTrait, SimulationControl>::computeInteriorAdjacencyElementQuadrature(
    const Mesh<SimulationControl>& mesh, Solver<SimulationControl>& solver) {
  const AdjacencyElementMesh<AdjacencyElementTrait>& adjacency_element_mesh =
      mesh.*Mesh<SimulationControl>::template getAdjacencyElement<AdjacencyElementTrait>();
  tbb::parallel_for(
      tbb::blocked_range<Isize>(0, this->interior_number_), [&](const tbb::blocked_range<Isize>& range) -> void {
        for (Isize i = range.begin(); i != range.end(); i++) {
          const Isize element_index = i;
          const Isize right_rotation = AdjacencyElementTrait::kRotationNumber > 1
                                           ? adjacency_element_mesh.adjacency_right_rotation_(element_index)
                                           : 0;
          const std::array<int, AdjacencyElementTrait::kQuadratureNumber>& adjacency_element_quadrature_sequence =
              AdjacencyElementTrait::kRightQuadratureSequence[static_cast<Usize>(right_rotation)];
          const AdjacencyParent& left_parent = adjacency_element_mesh.left_parent_(element_index);
          const AdjacencyParent& right_parent = adjacency_element_mesh.right_parent_(element_index);
          const Isize left_adjacency_accumulate_quadrature_number =
              getAdjacencyElementAccumulateQuadratureNumber<AdjacencyElementTrait, SimulationControl>(left_parent);
          const Isize right_adjacency_accumulate_quadrature_number =
              getAdjacencyElementAccumulateQuadratureNumber<AdjacencyElementTrait, SimulationControl>(right_parent);
          Eigen::Matrix<Real, SimulationControl::kConservedVariableNumber, AdjacencyElementTrait::kQuadratureNumber>
              left_conserved_variable;
          AdjacencyElementVariable<AdjacencyElementTrait, SimulationControl>::get(mesh, solver, left_conserved_variable,
                                                                                  left_parent);
          Eigen::Matrix<Real, SimulationControl::kDimension, AdjacencyElementTrait::kQuadratureNumber>
              rotation_velocity;
          if (i >= this->interior_static_number_) {
            AdjacencyElementVariable<AdjacencyElementTrait, SimulationControl>::getRotationVelocity(
                mesh, solver, rotation_velocity, left_parent);
          } else {
            rotation_velocity.setZero();
          }
          Eigen::Matrix<Real, SimulationControl::kConservedVariableNumber, AdjacencyElementTrait::kQuadratureNumber>
              right_conserved_variable;
          AdjacencyElementVariable<AdjacencyElementTrait, SimulationControl>::get(
              mesh, solver, right_conserved_variable, right_parent);
          [[maybe_unused]] Eigen::Matrix<Real,
                                         SimulationControl::kConservedVariableNumber * SimulationControl::kDimension,
                                         AdjacencyElementTrait::kQuadratureNumber> left_conserved_variable_gradient;
          [[maybe_unused]] Eigen::Matrix<Real,
                                         SimulationControl::kConservedVariableNumber * SimulationControl::kDimension,
                                         AdjacencyElementTrait::kQuadratureNumber> right_conserved_variable_gradient;
          if constexpr (IsNS<SimulationControl::kEquationModel>) {
            AdjacencyElementVariableGradient<AdjacencyElementTrait, SimulationControl>::template get<
                SimulationControl::kViscousFlux>(mesh, solver, left_conserved_variable_gradient, left_parent);
            AdjacencyElementVariableGradient<AdjacencyElementTrait, SimulationControl>::template get<
                SimulationControl::kViscousFlux>(mesh, solver, right_conserved_variable_gradient, right_parent);
          }
          for (Isize j = 0; j < AdjacencyElementTrait::kQuadratureNumber; j++) {
            Eigen::Vector<Real, SimulationControl::kComputationalVariableNumber>
                left_quadrature_node_computational_variable;
            Eigen::Vector<Real, SimulationControl::kComputationalVariableNumber>
                right_quadrature_node_computational_variable;
            Eigen::Vector<Real, SimulationControl::kConservedVariableNumber>
                quadrature_node_variable_adjacency_quadrature;
            const Isize right_quadrature_sequence =
                static_cast<Isize>(adjacency_element_quadrature_sequence[static_cast<Usize>(j)]);
            Variable<SimulationControl>::convertComputationalFromConserved(left_conserved_variable.col(j),
                                                                           left_quadrature_node_computational_variable);
            Variable<SimulationControl>::convertComputationalFromConserved(
                right_conserved_variable.col(right_quadrature_sequence), right_quadrature_node_computational_variable);
            const Eigen::Vector<Real, SimulationControl::kDimension>& normal_vector =
                adjacency_element_mesh.normal_vector_(element_index).col(j);
            const Real jacobian_determinant_multiply_weight =
                adjacency_element_mesh.jacobian_determinant_multiply_weight_(element_index)(j);
            quadrature_node_variable_adjacency_quadrature.setZero();
            ConvectiveFlux<SimulationControl>::addVariableInteriorAdjacencyQuadratureNormalFlux(
                normal_vector, rotation_velocity.col(j), left_conserved_variable.col(j),
                left_quadrature_node_computational_variable, right_conserved_variable.col(right_quadrature_sequence),
                right_quadrature_node_computational_variable, quadrature_node_variable_adjacency_quadrature,
                jacobian_determinant_multiply_weight);
            if constexpr (IsNS<SimulationControl::kEquationModel>) {
              Eigen::Vector<Real, SimulationControl::kPrimitiveVariableNumber * SimulationControl::kDimension>
                  left_quadrature_node_primitive_variable_gradient;
              Eigen::Vector<Real, SimulationControl::kPrimitiveVariableNumber * SimulationControl::kDimension>
                  right_quadrature_node_primitive_variable_gradient;
              VariableGradient<SimulationControl>::convertPrimitiveFromConserved(
                  left_quadrature_node_computational_variable, left_conserved_variable_gradient.col(j),
                  left_quadrature_node_primitive_variable_gradient);
              VariableGradient<SimulationControl>::convertPrimitiveFromConserved(
                  right_quadrature_node_computational_variable,
                  right_conserved_variable_gradient.col(right_quadrature_sequence),
                  right_quadrature_node_primitive_variable_gradient);
              ViscousFlux<SimulationControl>::minusVariableInteriorAdjacencyQuadratureNormalFlux(
                  normal_vector, left_quadrature_node_computational_variable,
                  left_quadrature_node_primitive_variable_gradient, right_quadrature_node_computational_variable,
                  right_quadrature_node_primitive_variable_gradient, quadrature_node_variable_adjacency_quadrature,
                  jacobian_determinant_multiply_weight);
            }
            Eigen::Ref<Eigen::Vector<Real, SimulationControl::kConservedVariableNumber>>
                left_quadrature_node_variable_adjacency_quadrature = this->getVariableAdjacencyQuadrature(
                    solver, left_parent, left_adjacency_accumulate_quadrature_number + j);
            Eigen::Ref<Eigen::Vector<Real, SimulationControl::kConservedVariableNumber>>
                right_quadrature_node_variable_adjacency_quadrature = this->getVariableAdjacencyQuadrature(
                    solver, right_parent, right_adjacency_accumulate_quadrature_number + right_quadrature_sequence);
            left_quadrature_node_variable_adjacency_quadrature = quadrature_node_variable_adjacency_quadrature;
            right_quadrature_node_variable_adjacency_quadrature = -quadrature_node_variable_adjacency_quadrature;
          }
        }
      });
}

template <typename AdjacencyElementTrait, typename SimulationControl>
inline void AdjacencyElementSolver<AdjacencyElementTrait, SimulationControl>::computeBoundaryAdjacencyElementQuadrature(
    const Mesh<SimulationControl>& mesh, Solver<SimulationControl>& solver) {
  const AdjacencyElementMesh<AdjacencyElementTrait>& adjacency_element_mesh =
      mesh.*Mesh<SimulationControl>::template getAdjacencyElement<AdjacencyElementTrait>();
  tbb::parallel_for(
      tbb::blocked_range<Isize>(0, this->boundary_number_), [&](const tbb::blocked_range<Isize>& range) -> void {
        for (Isize i = range.begin(); i != range.end(); i++) {
          const Isize element_index = i + this->interior_number_;
          const AdjacencyParent& left_parent = adjacency_element_mesh.left_parent_(element_index);
          const Isize left_adjacency_accumulate_quadrature_number =
              getAdjacencyElementAccumulateQuadratureNumber<AdjacencyElementTrait, SimulationControl>(left_parent);
          const BoundaryConditionEnum boundary_condition_type =
              adjacency_element_mesh.boundary_condition_type_(element_index);
          Eigen::Matrix<Real, SimulationControl::kConservedVariableNumber, AdjacencyElementTrait::kQuadratureNumber>
              left_conserved_variable;
          AdjacencyElementVariable<AdjacencyElementTrait, SimulationControl>::get(mesh, solver, left_conserved_variable,
                                                                                  left_parent);
          Eigen::Matrix<Real, SimulationControl::kDimension, AdjacencyElementTrait::kQuadratureNumber>
              rotation_velocity;
          if (i >= this->boundary_static_number_) {
            AdjacencyElementVariable<AdjacencyElementTrait, SimulationControl>::getRotationVelocity(
                mesh, solver, rotation_velocity, left_parent);
          } else {
            rotation_velocity.setZero();
          }
          [[maybe_unused]] Eigen::Matrix<Real,
                                         SimulationControl::kConservedVariableNumber * SimulationControl::kDimension,
                                         AdjacencyElementTrait::kQuadratureNumber> left_conserved_variable_gradient;
          if constexpr (IsNS<SimulationControl::kEquationModel>) {
            AdjacencyElementVariableGradient<AdjacencyElementTrait, SimulationControl>::template get<
                SimulationControl::kViscousFlux>(mesh, solver, left_conserved_variable_gradient, left_parent);
          }
          for (Isize j = 0; j < AdjacencyElementTrait::kQuadratureNumber; j++) {
            Eigen::Vector<Real, SimulationControl::kComputationalVariableNumber>
                left_quadrature_node_computational_variable;
            Eigen::Vector<Real, SimulationControl::kComputationalVariableNumber>
                boundary_quadrature_node_computational_variable;
            Eigen::Vector<Real, SimulationControl::kConservedVariableNumber>
                quadrature_node_variable_adjacency_quadrature;
            Variable<SimulationControl>::convertComputationalFromConserved(left_conserved_variable.col(j),
                                                                           left_quadrature_node_computational_variable);
            const Eigen::Vector<Real, SimulationControl::kComputationalVariableNumber>&
                right_quadrature_node_computational_variable =
                    this->boundary_dummy_right_computational_variable_(i).col(j);  // the index use i not element_index
            const Eigen::Vector<Real, SimulationControl::kDimension>& normal_vector =
                adjacency_element_mesh.normal_vector_(element_index).col(j);
            const Real jacobian_determinant_multiply_weight =
                adjacency_element_mesh.jacobian_determinant_multiply_weight_(element_index)(j);
            quadrature_node_variable_adjacency_quadrature.setZero();
            ConvectiveFlux<SimulationControl>::addVariableBoundaryAdjacencyQuadratureNormalFlux(
                normal_vector, rotation_velocity.col(j), left_quadrature_node_computational_variable,
                right_quadrature_node_computational_variable, boundary_quadrature_node_computational_variable,
                quadrature_node_variable_adjacency_quadrature, boundary_condition_type,
                jacobian_determinant_multiply_weight);
            if constexpr (IsNS<SimulationControl::kEquationModel>) {
              Eigen::Vector<Real, SimulationControl::kPrimitiveVariableNumber * SimulationControl::kDimension>
                  left_quadrature_node_primitive_variable_gradient;
              VariableGradient<SimulationControl>::convertPrimitiveFromConserved(
                  left_quadrature_node_computational_variable, left_conserved_variable_gradient.col(j),
                  left_quadrature_node_primitive_variable_gradient);
              ViscousFlux<SimulationControl>::minusVariableBoundaryAdjacencyQuadratureNormalFlux(
                  normal_vector, left_quadrature_node_computational_variable,
                  left_quadrature_node_primitive_variable_gradient, boundary_quadrature_node_computational_variable,
                  quadrature_node_variable_adjacency_quadrature, boundary_condition_type,
                  jacobian_determinant_multiply_weight);
            }
            Eigen::Ref<Eigen::Vector<Real, SimulationControl::kConservedVariableNumber>>
                left_quadrature_node_variable_adjacency_quadrature = this->getVariableAdjacencyQuadrature(
                    solver, left_parent, left_adjacency_accumulate_quadrature_number + j);
            left_quadrature_node_variable_adjacency_quadrature = quadrature_node_variable_adjacency_quadrature;
          }
        }
      });
}

template <typename AdjacencyElementTrait, typename SimulationControl>
inline void
AdjacencyElementSolver<AdjacencyElementTrait, SimulationControl>::computeInterfaceAdjacencyElementQuadrature(
    const Mesh<SimulationControl>& mesh, Solver<SimulationControl>& solver) {
  const AdjacencyElementMesh<AdjacencyElementTrait>& adjacency_element_mesh =
      mesh.*Mesh<SimulationControl>::template getAdjacencyElement<AdjacencyElementTrait>();
  tbb::parallel_for(
      tbb::blocked_range<Isize>(0, 2 * this->interface_number_), [&](const tbb::blocked_range<Isize>& range) -> void {
        for (Isize i = range.begin(); i != range.end(); i++) {
          const Isize element_index = i + this->interior_number_ + this->boundary_number_;
          const AdjacencyParent& left_parent = adjacency_element_mesh.left_parent_(element_index);
          const Isize left_adjacency_accumulate_quadrature_number =
              getAdjacencyElementAccumulateQuadratureNumber<AdjacencyElementTrait, SimulationControl>(left_parent);
          Eigen::Matrix<Real, SimulationControl::kConservedVariableNumber, AdjacencyElementTrait::kQuadratureNumber>
              left_conserved_variable;
          AdjacencyElementVariable<AdjacencyElementTrait, SimulationControl>::get(mesh, solver, left_conserved_variable,
                                                                                  left_parent);
          Eigen::Matrix<Real, SimulationControl::kDimension, AdjacencyElementTrait::kQuadratureNumber>
              rotation_velocity;
          if (i >= this->interface_number_) {
            AdjacencyElementVariable<AdjacencyElementTrait, SimulationControl>::getRotationVelocity(
                mesh, solver, rotation_velocity, left_parent);
          } else {
            rotation_velocity.setZero();
          }
          [[maybe_unused]] Eigen::Matrix<Real,
                                         SimulationControl::kConservedVariableNumber * SimulationControl::kDimension,
                                         AdjacencyElementTrait::kQuadratureNumber> left_conserved_variable_gradient;
          if constexpr (IsNS<SimulationControl::kEquationModel>) {
            AdjacencyElementVariableGradient<AdjacencyElementTrait, SimulationControl>::template get<
                SimulationControl::kViscousFlux>(mesh, solver, left_conserved_variable_gradient, left_parent);
          }
          for (Isize j = 0; j < AdjacencyElementTrait::kQuadratureNumber; j++) {
            Eigen::Vector<Real, SimulationControl::kComputationalVariableNumber>
                left_quadrature_node_computational_variable;
            Eigen::Vector<Real, SimulationControl::kComputationalVariableNumber>
                right_quadrature_node_computational_variable;
            Eigen::Vector<Real, SimulationControl::kConservedVariableNumber>
                quadrature_node_variable_adjacency_quadrature;
            const Eigen::Vector<Real, SimulationControl::kConservedVariableNumber>&
                right_quadrature_node_conserved_variable =
                    this->interface_right_conserved_variable_(i).col(j);  // the index use i not element_index
            Variable<SimulationControl>::convertComputationalFromConserved(left_conserved_variable.col(j),
                                                                           left_quadrature_node_computational_variable);
            Variable<SimulationControl>::convertComputationalFromConserved(
                right_quadrature_node_conserved_variable, right_quadrature_node_computational_variable);
            const Eigen::Vector<Real, SimulationControl::kDimension>& normal_vector =
                adjacency_element_mesh.normal_vector_(element_index).col(j);
            const Real jacobian_determinant_multiply_weight =
                adjacency_element_mesh.jacobian_determinant_multiply_weight_(element_index)(j);
            quadrature_node_variable_adjacency_quadrature.setZero();
            ConvectiveFlux<SimulationControl>::addVariableInteriorAdjacencyQuadratureNormalFlux(
                normal_vector, rotation_velocity.col(j), left_conserved_variable.col(j),
                left_quadrature_node_computational_variable, right_quadrature_node_conserved_variable,
                right_quadrature_node_computational_variable, quadrature_node_variable_adjacency_quadrature,
                jacobian_determinant_multiply_weight);
            if constexpr (IsNS<SimulationControl::kEquationModel>) {
              const Eigen::Vector<Real, SimulationControl::kConservedVariableNumber * SimulationControl::kDimension>&
                  right_quadrature_node_conserved_variable_gradient =
                      this->interface_right_conserved_variable_gradient_(i).col(
                          j);  // the index use i not element_index
              Eigen::Vector<Real, SimulationControl::kPrimitiveVariableNumber * SimulationControl::kDimension>
                  left_quadrature_node_primitive_variable_gradient;
              Eigen::Vector<Real, SimulationControl::kPrimitiveVariableNumber * SimulationControl::kDimension>
                  right_quadrature_node_primitive_variable_gradient;
              VariableGradient<SimulationControl>::convertPrimitiveFromConserved(
                  left_quadrature_node_computational_variable, left_conserved_variable_gradient.col(j),
                  left_quadrature_node_primitive_variable_gradient);
              VariableGradient<SimulationControl>::convertPrimitiveFromConserved(
                  right_quadrature_node_computational_variable, right_quadrature_node_conserved_variable_gradient,
                  right_quadrature_node_primitive_variable_gradient);
              ViscousFlux<SimulationControl>::minusVariableInteriorAdjacencyQuadratureNormalFlux(
                  normal_vector, left_quadrature_node_computational_variable,
                  left_quadrature_node_primitive_variable_gradient, right_quadrature_node_computational_variable,
                  right_quadrature_node_primitive_variable_gradient, quadrature_node_variable_adjacency_quadrature,
                  jacobian_determinant_multiply_weight);
            }
            Eigen::Ref<Eigen::Vector<Real, SimulationControl::kConservedVariableNumber>>
                left_quadrature_node_variable_adjacency_quadrature = this->getVariableAdjacencyQuadrature(
                    solver, left_parent, left_adjacency_accumulate_quadrature_number + j);
            left_quadrature_node_variable_adjacency_quadrature = quadrature_node_variable_adjacency_quadrature;
          }
        }
      });
}

template <typename SimulationControl>
inline void Solver<SimulationControl>::computeAdjacencyQuadrature(const Mesh<SimulationControl>& mesh) {
  forEachAdjacencyElementType<SimulationControl>([&]<typename AdjacencyElementTrait>() -> void {
    AdjacencyElementSolver<AdjacencyElementTrait, SimulationControl>& adjacency_element_solver =
        this->*getAdjacencyElement<AdjacencyElementTrait>();
    adjacency_element_solver.computeInteriorAdjacencyElementQuadrature(mesh, *this);
    adjacency_element_solver.computeBoundaryAdjacencyElementQuadrature(mesh, *this);
    if constexpr (AdjacencyElementTrait::kElementType == ElementEnum::Line ||
                  AdjacencyElementTrait::kElementType == ElementEnum::Quadrangle) {
      adjacency_element_solver.computeInterfaceAdjacencyElementQuadrature(mesh, *this);
    }
  });
}

#ifdef SUBROSA_DG_GPU
template <typename AdjacencyElementTrait, typename SimulationControl>
inline void
AdjacencyElementSolverDevice<AdjacencyElementTrait, SimulationControl>::computeInteriorAdjacencyElementQuadrature(
    const MeshDevice<SimulationControl>& mesh, SolverDevice<SimulationControl>& solver) {
  if (this->interior_number_ == 0) {
    return;
  }
  const AdjacencyElementMeshDevice<AdjacencyElementTrait>& adjacency_element_mesh =
      mesh.*MeshDevice<SimulationControl>::template getAdjacencyElement<AdjacencyElementTrait>();
  using WorkGroup = Device::AdjacencyWorkGroup<AdjacencyElementTrait::kQuadratureNumber>;
  using SharedBufferMatrix =
      Device::SharedMatrix<Real, getAdjacencySharedRowNumber<SimulationControl, 2>(),
                           AdjacencyElementTrait::kBasisFunctionNumber, WorkGroup::kElementBlock>;
  using SharedConserved = Device::SharedMatrix<Real, SimulationControl::kConservedVariableNumber,
                                               AdjacencyElementTrait::kBasisFunctionNumber, WorkGroup::kElementBlock>;
  using SharedRotationVelocity =
      Device::SharedMatrix<Real, SimulationControl::kDimension, AdjacencyElementTrait::kBasisFunctionNumber,
                           WorkGroup::kElementBlock>;
  const Isize interior_number = this->interior_number_;
  const Isize interior_static_number = this->interior_static_number_;
  const Isize interior_rotate_number = this->interior_rotate_number_;
  const Device::ArrayView<const AdjacencyParent> left_parent_array = adjacency_element_mesh.left_parent_.view();
  const Device::ArrayView<const AdjacencyParent> right_parent_array = adjacency_element_mesh.right_parent_.view();
  const Device::ArrayView<const Isize> adjacency_right_rotation_array =
      adjacency_element_mesh.adjacency_right_rotation_.view();
  const Device::ArrayView<const Real, AdjacencyElementTrait::kDimension + 1, AdjacencyElementTrait::kQuadratureNumber>
      normal_vector_array = adjacency_element_mesh.normal_vector_.view();
  const Device::ArrayView<const Real, AdjacencyElementTrait::kQuadratureNumber>
      jacobian_determinant_multiply_weight_array = adjacency_element_mesh.jacobian_determinant_multiply_weight_.view();
  const AdjacencyFluxParentPackDevice<AdjacencyElementTrait, SimulationControl> parent_pack =
      AdjacencyFluxParentPackDevice<AdjacencyElementTrait, SimulationControl>::make(mesh, solver);
  queue.submit([&](sycl::handler& cgh) -> void {
    sycl::local_accessor<Real, 1> shared_buffer{sycl::range<1>{SharedBufferMatrix::kBufferSize}, cgh};
    cgh.parallel_for(WorkGroup::getNdRange(interior_number), [=](sycl::nd_item<1> index) -> void {
      const typename WorkGroup::WorkItem work_item{index, interior_number};
      const Isize element_index = work_item.element_index_;
      const Isize quadrature_index = work_item.local_thread_;
      const bool valid_element = work_item.isValid();
      const bool valid_quadrature = valid_element && (quadrature_index < AdjacencyElementTrait::kQuadratureNumber);
      const AdjacencyParent left_parent = valid_element ? left_parent_array(element_index) : AdjacencyParent{};
      const AdjacencyParent right_parent = valid_element ? right_parent_array(element_index) : AdjacencyParent{};
      Isize right_quadrature_sequence = 0;
      if (valid_quadrature) {
        const Isize right_rotation =
            AdjacencyElementTrait::kRotationNumber > 1 ? adjacency_right_rotation_array(element_index) : 0;
        right_quadrature_sequence =
            static_cast<Isize>(AdjacencyElementTrait::kRightQuadratureSequence[static_cast<Usize>(right_rotation)]
                                                                              [static_cast<Usize>(quadrature_index)]);
      }
      const Isize group_end = (static_cast<Isize>(index.get_group_linear_id()) + 1) * WorkGroup::kElementBlock;
      const bool has_rotation = interior_rotate_number > 0 && group_end > interior_static_number;
      SharedConserved shared_left_conserved{shared_buffer, work_item.local_element_, 0};
      SharedConserved shared_right_conserved{shared_buffer, work_item.local_element_, SharedConserved::kBufferSize};
      SharedRotationVelocity shared_rotation_velocity{shared_buffer, work_item.local_element_,
                                                      2 * SharedConserved::kBufferSize};
      if (valid_element) {
        AdjacencyElementVariableDevice<AdjacencyElementTrait, SimulationControl>::loadToShared(
            parent_pack, work_item, left_parent, shared_left_conserved);
        AdjacencyElementVariableDevice<AdjacencyElementTrait, SimulationControl>::loadToShared(
            parent_pack, work_item, right_parent, shared_right_conserved);
        if (has_rotation) {
          AdjacencyElementVariableDevice<AdjacencyElementTrait, SimulationControl>::loadRotationVelocityToShared(
              parent_pack, work_item, left_parent, shared_rotation_velocity);
        }
      }
      work_item.barrier();
      Device::StaticVector<Real, SimulationControl::kComputationalVariableNumber>
          left_quadrature_node_computational_variable;
      Device::StaticVector<Real, SimulationControl::kComputationalVariableNumber>
          right_quadrature_node_computational_variable;
      Device::StaticVector<Real, SimulationControl::kConservedVariableNumber>
          quadrature_node_variable_adjacency_quadrature;
      Real jacobian_determinant_multiply_weight = 0.0_r;
      if (valid_quadrature) {
        Device::StaticVector<Real, SimulationControl::kConservedVariableNumber> left_quadrature_node_conserved_variable;
        Device::StaticVector<Real, SimulationControl::kConservedVariableNumber>
            right_quadrature_node_conserved_variable;
        Device::StaticVector<Real, SimulationControl::kDimension> quadrature_node_rotation_velocity;
        AdjacencyElementVariableDevice<AdjacencyElementTrait, SimulationControl>::interpolateFromShared(
            parent_pack, shared_left_conserved, left_quadrature_node_conserved_variable, left_parent, quadrature_index);
        AdjacencyElementVariableDevice<AdjacencyElementTrait, SimulationControl>::interpolateFromShared(
            parent_pack, shared_right_conserved, right_quadrature_node_conserved_variable, right_parent,
            right_quadrature_sequence);
        if (has_rotation) {
          AdjacencyElementVariableDevice<AdjacencyElementTrait, SimulationControl>::
              interpolateRotationVelocityFromShared(parent_pack, shared_rotation_velocity,
                                                    quadrature_node_rotation_velocity, left_parent, quadrature_index);
        } else {
          quadrature_node_rotation_velocity.setZero();
        }
        VariableDevice<SimulationControl>::convertComputationalFromConserved(
            left_quadrature_node_conserved_variable, left_quadrature_node_computational_variable);
        VariableDevice<SimulationControl>::convertComputationalFromConserved(
            right_quadrature_node_conserved_variable, right_quadrature_node_computational_variable);
        const Device::VectorView<const Real, SimulationControl::kDimension> normal_vector =
            normal_vector_array.slice(element_index, Device::Slice<SimulationControl::kDimension>::all(),
                                      Device::Slice<1>::seqN(quadrature_index));
        jacobian_determinant_multiply_weight =
            jacobian_determinant_multiply_weight_array.view(element_index)(quadrature_index);
        quadrature_node_variable_adjacency_quadrature.setZero();
        ConvectiveFluxDevice<SimulationControl>::addVariableInteriorAdjacencyQuadratureNormalFlux(
            normal_vector, quadrature_node_rotation_velocity, left_quadrature_node_conserved_variable,
            left_quadrature_node_computational_variable, right_quadrature_node_conserved_variable,
            right_quadrature_node_computational_variable, quadrature_node_variable_adjacency_quadrature,
            jacobian_determinant_multiply_weight);
      }
      if constexpr (IsNS<SimulationControl::kEquationModel>) {
        Device::StaticVector<Real, SimulationControl::kConservedVariableNumber> viscous_normal_flux;
        viscous_normal_flux.setZero();
        Device::StaticVector<Real, SimulationControl::kConservedVariableNumber * SimulationControl::kDimension>
            conserved_variable_gradient;
        // Ensure conserved-variable reads from shared_buffer complete before loading gradients.
        work_item.barrier();
        AdjacencyElementVariableGradientDevice<AdjacencyElementTrait, SimulationControl>::template loadAndInterpolate<
            SimulationControl::kViscousFlux>(parent_pack, work_item, shared_buffer, conserved_variable_gradient,
                                             left_parent, quadrature_index, valid_quadrature);
        if (valid_quadrature) {
          const Device::VectorView<const Real, SimulationControl::kDimension> normal_vector =
              normal_vector_array.slice(element_index, Device::Slice<SimulationControl::kDimension>::all(),
                                        Device::Slice<1>::seqN(quadrature_index));
          ViscousFluxDevice<SimulationControl>::addNormalFluxFromConservedGradient(
              normal_vector, left_quadrature_node_computational_variable, conserved_variable_gradient,
              viscous_normal_flux);
        }
        // Ensure left-gradient reads from shared_buffer complete before loading right gradients.
        work_item.barrier();
        AdjacencyElementVariableGradientDevice<AdjacencyElementTrait, SimulationControl>::template loadAndInterpolate<
            SimulationControl::kViscousFlux>(parent_pack, work_item, shared_buffer, conserved_variable_gradient,
                                             right_parent, right_quadrature_sequence, valid_quadrature);
        if (valid_quadrature) {
          const Device::VectorView<const Real, SimulationControl::kDimension> normal_vector =
              normal_vector_array.slice(element_index, Device::Slice<SimulationControl::kDimension>::all(),
                                        Device::Slice<1>::seqN(quadrature_index));
          ViscousFluxDevice<SimulationControl>::addNormalFluxFromConservedGradient(
              normal_vector, right_quadrature_node_computational_variable, conserved_variable_gradient,
              viscous_normal_flux);
          for (Isize m = 0; m < SimulationControl::kConservedVariableNumber; m++) {
            quadrature_node_variable_adjacency_quadrature(m) -=
                (viscous_normal_flux(m) / 2.0_r) * jacobian_determinant_multiply_weight;
          }
        }
      }
      if (valid_quadrature) {
        const Device::FaceMatrixView<Real, SimulationControl::kConservedVariableNumber,
                                     AdjacencyElementTrait::kQuadratureNumber>
            left_face = parent_pack.getVariableAdjacencyQuadratureFace(left_parent);
        const Device::FaceMatrixView<Real, SimulationControl::kConservedVariableNumber,
                                     AdjacencyElementTrait::kQuadratureNumber>
            right_face = parent_pack.getVariableAdjacencyQuadratureFace(right_parent);
        left_face.storeQuadrature(quadrature_index, quadrature_node_variable_adjacency_quadrature);
        right_face.storeNegatedQuadrature(right_quadrature_sequence, quadrature_node_variable_adjacency_quadrature);
      }
    });
  });
}

template <typename AdjacencyElementTrait, typename SimulationControl>
inline void
AdjacencyElementSolverDevice<AdjacencyElementTrait, SimulationControl>::computeBoundaryAdjacencyElementQuadrature(
    const MeshDevice<SimulationControl>& mesh, SolverDevice<SimulationControl>& solver) {
  if (this->boundary_number_ == 0) {
    return;
  }
  const AdjacencyElementMeshDevice<AdjacencyElementTrait>& adjacency_element_mesh =
      mesh.*MeshDevice<SimulationControl>::template getAdjacencyElement<AdjacencyElementTrait>();
  using WorkGroup = Device::AdjacencyWorkGroup<AdjacencyElementTrait::kQuadratureNumber>;
  using SharedBufferMatrix =
      Device::SharedMatrix<Real, getAdjacencySharedRowNumber<SimulationControl, 1>(),
                           AdjacencyElementTrait::kBasisFunctionNumber, WorkGroup::kElementBlock>;
  using SharedConserved = Device::SharedMatrix<Real, SimulationControl::kConservedVariableNumber,
                                               AdjacencyElementTrait::kBasisFunctionNumber, WorkGroup::kElementBlock>;
  using SharedRotationVelocity =
      Device::SharedMatrix<Real, SimulationControl::kDimension, AdjacencyElementTrait::kBasisFunctionNumber,
                           WorkGroup::kElementBlock>;
  const Isize boundary_number = this->boundary_number_;
  const Isize interior_number = this->interior_number_;
  const Isize boundary_static_number = this->boundary_static_number_;
  const Isize boundary_rotate_number = this->boundary_rotate_number_;
  const Device::ArrayView<const AdjacencyParent> left_parent_array = adjacency_element_mesh.left_parent_.view();
  const Device::ArrayView<const BoundaryConditionEnum> boundary_condition_type_array =
      adjacency_element_mesh.boundary_condition_type_.view();
  const Device::ArrayView<const Real, AdjacencyElementTrait::kDimension + 1, AdjacencyElementTrait::kQuadratureNumber>
      normal_vector_array = adjacency_element_mesh.normal_vector_.view();
  const Device::ArrayView<const Real, AdjacencyElementTrait::kQuadratureNumber>
      jacobian_determinant_multiply_weight_array = adjacency_element_mesh.jacobian_determinant_multiply_weight_.view();
  const Device::ArrayView<const Real, SimulationControl::kComputationalVariableNumber,
                          AdjacencyElementTrait::kQuadratureNumber>
      boundary_dummy_right_computational_variable_array = this->boundary_dummy_right_computational_variable_.view();
  const AdjacencyFluxParentPackDevice<AdjacencyElementTrait, SimulationControl> parent_pack =
      AdjacencyFluxParentPackDevice<AdjacencyElementTrait, SimulationControl>::make(mesh, solver);
  queue.submit([&](sycl::handler& cgh) -> void {
    sycl::local_accessor<Real, 1> shared_buffer{sycl::range<1>{SharedBufferMatrix::kBufferSize}, cgh};
    cgh.parallel_for(WorkGroup::getNdRange(boundary_number), [=](sycl::nd_item<1> index) -> void {
      const typename WorkGroup::WorkItem work_item{index, boundary_number};
      const Isize boundary_index = work_item.element_index_;
      const Isize element_index = boundary_index + interior_number;
      const Isize quadrature_index = work_item.local_thread_;
      const bool valid_element = work_item.isValid();
      const bool valid_quadrature = valid_element && (quadrature_index < AdjacencyElementTrait::kQuadratureNumber);
      const AdjacencyParent left_parent = valid_element ? left_parent_array(element_index) : AdjacencyParent{};
      const Isize group_end = (static_cast<Isize>(index.get_group_linear_id()) + 1) * WorkGroup::kElementBlock;
      const bool has_rotation = boundary_rotate_number > 0 && group_end > boundary_static_number;
      SharedConserved shared_left_conserved{shared_buffer, work_item.local_element_, 0};
      SharedRotationVelocity shared_rotation_velocity{shared_buffer, work_item.local_element_,
                                                      SharedConserved::kBufferSize};
      if (valid_element) {
        AdjacencyElementVariableDevice<AdjacencyElementTrait, SimulationControl>::loadToShared(
            parent_pack, work_item, left_parent, shared_left_conserved);
        if (has_rotation) {
          AdjacencyElementVariableDevice<AdjacencyElementTrait, SimulationControl>::loadRotationVelocityToShared(
              parent_pack, work_item, left_parent, shared_rotation_velocity);
        }
      }
      work_item.barrier();
      Device::StaticVector<Real, SimulationControl::kComputationalVariableNumber>
          left_quadrature_node_computational_variable;
      Device::StaticVector<Real, SimulationControl::kComputationalVariableNumber>
          boundary_quadrature_node_computational_variable;
      Device::StaticVector<Real, SimulationControl::kConservedVariableNumber>
          quadrature_node_variable_adjacency_quadrature;
      BoundaryConditionEnum boundary_condition_type = BoundaryConditionEnum::RiemannFarfield;
      Real jacobian_determinant_multiply_weight = 0.0_r;
      if (valid_quadrature) {
        Device::StaticVector<Real, SimulationControl::kConservedVariableNumber> left_quadrature_node_conserved_variable;
        Device::StaticVector<Real, SimulationControl::kDimension> quadrature_node_rotation_velocity;
        AdjacencyElementVariableDevice<AdjacencyElementTrait, SimulationControl>::interpolateFromShared(
            parent_pack, shared_left_conserved, left_quadrature_node_conserved_variable, left_parent, quadrature_index);
        if (has_rotation) {
          AdjacencyElementVariableDevice<AdjacencyElementTrait, SimulationControl>::
              interpolateRotationVelocityFromShared(parent_pack, shared_rotation_velocity,
                                                    quadrature_node_rotation_velocity, left_parent, quadrature_index);
        } else {
          quadrature_node_rotation_velocity.setZero();
        }
        VariableDevice<SimulationControl>::convertComputationalFromConserved(
            left_quadrature_node_conserved_variable, left_quadrature_node_computational_variable);
        const Device::VectorView<const Real, SimulationControl::kComputationalVariableNumber>
            boundary_dummy_right_computational_variable = boundary_dummy_right_computational_variable_array.slice(
                boundary_index, Device::Slice<SimulationControl::kComputationalVariableNumber>::all(),
                Device::Slice<1>::seqN(quadrature_index));
        Device::StaticVector<Real, SimulationControl::kComputationalVariableNumber>
            right_quadrature_node_computational_variable;
        for (Isize m = 0; m < SimulationControl::kComputationalVariableNumber; m++) {
          right_quadrature_node_computational_variable(m) = boundary_dummy_right_computational_variable(m);
        }
        boundary_condition_type = boundary_condition_type_array(element_index);
        const Device::VectorView<const Real, SimulationControl::kDimension> normal_vector =
            normal_vector_array.slice(element_index, Device::Slice<SimulationControl::kDimension>::all(),
                                      Device::Slice<1>::seqN(quadrature_index));
        jacobian_determinant_multiply_weight =
            jacobian_determinant_multiply_weight_array.view(element_index)(quadrature_index);
        quadrature_node_variable_adjacency_quadrature.setZero();
        ConvectiveFluxDevice<SimulationControl>::addVariableBoundaryAdjacencyQuadratureNormalFlux(
            normal_vector, quadrature_node_rotation_velocity, left_quadrature_node_computational_variable,
            right_quadrature_node_computational_variable, boundary_quadrature_node_computational_variable,
            quadrature_node_variable_adjacency_quadrature, boundary_condition_type,
            jacobian_determinant_multiply_weight);
      }
      if constexpr (IsNS<SimulationControl::kEquationModel>) {
        work_item.barrier();
        Device::StaticVector<Real, SimulationControl::kConservedVariableNumber * SimulationControl::kDimension>
            left_quadrature_node_conserved_variable_gradient;
        AdjacencyElementVariableGradientDevice<AdjacencyElementTrait, SimulationControl>::template loadAndInterpolate<
            SimulationControl::kViscousFlux>(parent_pack, work_item, shared_buffer,
                                             left_quadrature_node_conserved_variable_gradient, left_parent,
                                             quadrature_index, valid_quadrature);
        if (valid_quadrature) {
          Device::StaticVector<Real, SimulationControl::kPrimitiveVariableNumber * SimulationControl::kDimension>
              left_quadrature_node_primitive_variable_gradient;
          VariableGradientDevice<SimulationControl>::convertPrimitiveFromConserved(
              left_quadrature_node_computational_variable, left_quadrature_node_conserved_variable_gradient,
              left_quadrature_node_primitive_variable_gradient);
          const Device::VectorView<const Real, SimulationControl::kDimension> normal_vector =
              normal_vector_array.slice(element_index, Device::Slice<SimulationControl::kDimension>::all(),
                                        Device::Slice<1>::seqN(quadrature_index));
          ViscousFluxDevice<SimulationControl>::minusVariableBoundaryAdjacencyQuadratureNormalFlux(
              normal_vector, left_quadrature_node_computational_variable,
              left_quadrature_node_primitive_variable_gradient, boundary_quadrature_node_computational_variable,
              quadrature_node_variable_adjacency_quadrature, boundary_condition_type,
              jacobian_determinant_multiply_weight);
        }
      }
      if (valid_quadrature) {
        const Device::FaceMatrixView<Real, SimulationControl::kConservedVariableNumber,
                                     AdjacencyElementTrait::kQuadratureNumber>
            left_face = parent_pack.getVariableAdjacencyQuadratureFace(left_parent);
        left_face.storeQuadrature(quadrature_index, quadrature_node_variable_adjacency_quadrature);
      }
    });
  });
}

template <typename AdjacencyElementTrait, typename SimulationControl>
inline void
AdjacencyElementSolverDevice<AdjacencyElementTrait, SimulationControl>::computeInterfaceAdjacencyElementQuadrature(
    const MeshDevice<SimulationControl>& mesh, SolverDevice<SimulationControl>& solver) {
  if (this->interface_number_ == 0) {
    return;
  }
  const AdjacencyElementMeshDevice<AdjacencyElementTrait>& adjacency_element_mesh =
      mesh.*MeshDevice<SimulationControl>::template getAdjacencyElement<AdjacencyElementTrait>();
  using WorkGroup = Device::AdjacencyWorkGroup<AdjacencyElementTrait::kQuadratureNumber>;
  using SharedBufferMatrix =
      Device::SharedMatrix<Real, getAdjacencySharedRowNumber<SimulationControl, 1>(),
                           AdjacencyElementTrait::kBasisFunctionNumber, WorkGroup::kElementBlock>;
  using SharedConserved = Device::SharedMatrix<Real, SimulationControl::kConservedVariableNumber,
                                               AdjacencyElementTrait::kBasisFunctionNumber, WorkGroup::kElementBlock>;
  using SharedRotationVelocity =
      Device::SharedMatrix<Real, SimulationControl::kDimension, AdjacencyElementTrait::kBasisFunctionNumber,
                           WorkGroup::kElementBlock>;
  const Isize interface_number = this->interface_number_;
  const Isize total_interface_number = 2 * this->interface_number_;
  const Isize interface_element_offset = this->interior_number_ + this->boundary_number_;
  const Device::ArrayView<const AdjacencyParent> left_parent_array = adjacency_element_mesh.left_parent_.view();
  const Device::ArrayView<const Real, AdjacencyElementTrait::kDimension + 1, AdjacencyElementTrait::kQuadratureNumber>
      normal_vector_array = adjacency_element_mesh.normal_vector_.view();
  const Device::ArrayView<const Real, AdjacencyElementTrait::kQuadratureNumber>
      jacobian_determinant_multiply_weight_array = adjacency_element_mesh.jacobian_determinant_multiply_weight_.view();
  const Device::ArrayView<const Real, SimulationControl::kConservedVariableNumber,
                          AdjacencyElementTrait::kQuadratureNumber>
      interface_right_conserved_variable_array = this->interface_right_conserved_variable_.view();
  [[maybe_unused]] Device::ArrayView<
      const Real, SimulationControl::kConservedVariableNumber * SimulationControl::kDimension,
      AdjacencyElementTrait::kQuadratureNumber> interface_right_conserved_variable_gradient_array;
  if constexpr (IsNS<SimulationControl::kEquationModel>) {
    interface_right_conserved_variable_gradient_array = this->interface_right_conserved_variable_gradient_.view();
  }
  const AdjacencyFluxParentPackDevice<AdjacencyElementTrait, SimulationControl> parent_pack =
      AdjacencyFluxParentPackDevice<AdjacencyElementTrait, SimulationControl>::make(mesh, solver);
  queue.submit([&](sycl::handler& cgh) -> void {
    sycl::local_accessor<Real, 1> shared_buffer{sycl::range<1>{SharedBufferMatrix::kBufferSize}, cgh};
    cgh.parallel_for(WorkGroup::getNdRange(total_interface_number), [=](sycl::nd_item<1> index) -> void {
      const typename WorkGroup::WorkItem work_item{index, total_interface_number};
      const Isize interface_index = work_item.element_index_;
      const Isize element_index = interface_index + interface_element_offset;
      const Isize quadrature_index = work_item.local_thread_;
      const bool valid_element = work_item.isValid();
      const bool valid_quadrature = valid_element && (quadrature_index < AdjacencyElementTrait::kQuadratureNumber);
      const AdjacencyParent left_parent = valid_element ? left_parent_array(element_index) : AdjacencyParent{};
      const Isize group_end = (static_cast<Isize>(index.get_group_linear_id()) + 1) * WorkGroup::kElementBlock;
      const bool has_rotation = group_end > interface_number;
      SharedConserved shared_left_conserved{shared_buffer, work_item.local_element_, 0};
      SharedRotationVelocity shared_rotation_velocity{shared_buffer, work_item.local_element_,
                                                      SharedConserved::kBufferSize};
      if (valid_element) {
        AdjacencyElementVariableDevice<AdjacencyElementTrait, SimulationControl>::loadToShared(
            parent_pack, work_item, left_parent, shared_left_conserved);
        if (has_rotation) {
          AdjacencyElementVariableDevice<AdjacencyElementTrait, SimulationControl>::loadRotationVelocityToShared(
              parent_pack, work_item, left_parent, shared_rotation_velocity);
        }
      }
      work_item.barrier();
      Device::StaticVector<Real, SimulationControl::kComputationalVariableNumber>
          left_quadrature_node_computational_variable;
      Device::StaticVector<Real, SimulationControl::kComputationalVariableNumber>
          right_quadrature_node_computational_variable;
      Device::StaticVector<Real, SimulationControl::kConservedVariableNumber>
          quadrature_node_variable_adjacency_quadrature;
      Real jacobian_determinant_multiply_weight = 0.0_r;
      if (valid_quadrature) {
        Device::StaticVector<Real, SimulationControl::kConservedVariableNumber> left_quadrature_node_conserved_variable;
        Device::StaticVector<Real, SimulationControl::kDimension> quadrature_node_rotation_velocity;
        AdjacencyElementVariableDevice<AdjacencyElementTrait, SimulationControl>::interpolateFromShared(
            parent_pack, shared_left_conserved, left_quadrature_node_conserved_variable, left_parent, quadrature_index);
        if (has_rotation) {
          AdjacencyElementVariableDevice<AdjacencyElementTrait, SimulationControl>::
              interpolateRotationVelocityFromShared(parent_pack, shared_rotation_velocity,
                                                    quadrature_node_rotation_velocity, left_parent, quadrature_index);
        } else {
          quadrature_node_rotation_velocity.setZero();
        }
        const Device::VectorView<const Real, SimulationControl::kConservedVariableNumber>
            interface_right_conserved_variable = interface_right_conserved_variable_array.slice(
                interface_index, Device::Slice<SimulationControl::kConservedVariableNumber>::all(),
                Device::Slice<1>::seqN(quadrature_index));
        Device::StaticVector<Real, SimulationControl::kConservedVariableNumber>
            right_quadrature_node_conserved_variable;
        for (Isize m = 0; m < SimulationControl::kConservedVariableNumber; m++) {
          right_quadrature_node_conserved_variable(m) = interface_right_conserved_variable(m);
        }
        VariableDevice<SimulationControl>::convertComputationalFromConserved(
            left_quadrature_node_conserved_variable, left_quadrature_node_computational_variable);
        VariableDevice<SimulationControl>::convertComputationalFromConserved(
            right_quadrature_node_conserved_variable, right_quadrature_node_computational_variable);
        const Device::VectorView<const Real, SimulationControl::kDimension> normal_vector =
            normal_vector_array.slice(element_index, Device::Slice<SimulationControl::kDimension>::all(),
                                      Device::Slice<1>::seqN(quadrature_index));
        jacobian_determinant_multiply_weight =
            jacobian_determinant_multiply_weight_array.view(element_index)(quadrature_index);
        quadrature_node_variable_adjacency_quadrature.setZero();
        ConvectiveFluxDevice<SimulationControl>::addVariableInteriorAdjacencyQuadratureNormalFlux(
            normal_vector, quadrature_node_rotation_velocity, left_quadrature_node_conserved_variable,
            left_quadrature_node_computational_variable, right_quadrature_node_conserved_variable,
            right_quadrature_node_computational_variable, quadrature_node_variable_adjacency_quadrature,
            jacobian_determinant_multiply_weight);
      }
      if constexpr (IsNS<SimulationControl::kEquationModel>) {
        work_item.barrier();
        Device::StaticVector<Real, SimulationControl::kConservedVariableNumber * SimulationControl::kDimension>
            conserved_variable_gradient;
        AdjacencyElementVariableGradientDevice<AdjacencyElementTrait, SimulationControl>::template loadAndInterpolate<
            SimulationControl::kViscousFlux>(parent_pack, work_item, shared_buffer, conserved_variable_gradient,
                                             left_parent, quadrature_index, valid_quadrature);
        if (valid_quadrature) {
          const Device::VectorView<const Real, SimulationControl::kDimension> normal_vector =
              normal_vector_array.slice(element_index, Device::Slice<SimulationControl::kDimension>::all(),
                                        Device::Slice<1>::seqN(quadrature_index));
          Device::StaticVector<Real, SimulationControl::kConservedVariableNumber> viscous_normal_flux;
          viscous_normal_flux.setZero();
          ViscousFluxDevice<SimulationControl>::addNormalFluxFromConservedGradient(
              normal_vector, left_quadrature_node_computational_variable, conserved_variable_gradient,
              viscous_normal_flux);
          const Device::VectorView<const Real,
                                   SimulationControl::kConservedVariableNumber * SimulationControl::kDimension>
              interface_right_conserved_variable_gradient = interface_right_conserved_variable_gradient_array.slice(
                  interface_index,
                  Device::Slice<SimulationControl::kConservedVariableNumber * SimulationControl::kDimension>::all(),
                  Device::Slice<1>::seqN(quadrature_index));
          for (Isize m = 0; m < SimulationControl::kConservedVariableNumber * SimulationControl::kDimension; m++) {
            conserved_variable_gradient(m) = interface_right_conserved_variable_gradient(m);
          }
          ViscousFluxDevice<SimulationControl>::addNormalFluxFromConservedGradient(
              normal_vector, right_quadrature_node_computational_variable, conserved_variable_gradient,
              viscous_normal_flux);
          for (Isize m = 0; m < SimulationControl::kConservedVariableNumber; m++) {
            quadrature_node_variable_adjacency_quadrature(m) -=
                (viscous_normal_flux(m) / 2.0_r) * jacobian_determinant_multiply_weight;
          }
        }
      }
      if (valid_quadrature) {
        const Device::FaceMatrixView<Real, SimulationControl::kConservedVariableNumber,
                                     AdjacencyElementTrait::kQuadratureNumber>
            left_face = parent_pack.getVariableAdjacencyQuadratureFace(left_parent);
        left_face.storeQuadrature(quadrature_index, quadrature_node_variable_adjacency_quadrature);
      }
    });
  });
}

template <typename SimulationControl>
inline void SolverDevice<SimulationControl>::computeAdjacencyQuadrature(const MeshDevice<SimulationControl>& mesh) {
  forEachAdjacencyElementType<SimulationControl>([&]<typename AdjacencyElementTrait>() -> void {
    AdjacencyElementSolverDevice<AdjacencyElementTrait, SimulationControl>& adjacency_element_solver =
        this->*getAdjacencyElement<AdjacencyElementTrait>();
    adjacency_element_solver.computeInteriorAdjacencyElementQuadrature(mesh, *this);
    adjacency_element_solver.computeBoundaryAdjacencyElementQuadrature(mesh, *this);
    if constexpr (AdjacencyElementTrait::kElementType == ElementEnum::Line ||
                  AdjacencyElementTrait::kElementType == ElementEnum::Quadrangle) {
      adjacency_element_solver.computeInterfaceAdjacencyElementQuadrature(mesh, *this);
    }
  });
}
#endif  // SUBROSA_DG_GPU

template <typename AdjacencyElementTrait, typename SimulationControl>
[[nodiscard]] inline Eigen::Ref<Eigen::Vector<Real, SimulationControl::kConservedVariableNumber>>
AdjacencyElementSolver<AdjacencyElementTrait, SimulationControl>::getVariableGradientAdjacencyQuadrature(
    Solver<SimulationControl>& solver, const AdjacencyParent& parent, const Isize quadrature_node_sequence_in_parent) {
  return dispatchAdjacencyParentVolumeElement<AdjacencyElementTrait, SimulationControl>(
      parent.gmsh_type_,
      [&]<typename VolumeElementTrait>()
          -> Eigen::Ref<Eigen::Vector<Real, SimulationControl::kConservedVariableNumber>> {
        VolumeElementSolver<VolumeElementTrait, SimulationControl>& volume_element_solver =
            solver.*Solver<SimulationControl>::template getVolumeElement<VolumeElementTrait>();
        return volume_element_solver.variable_gradient_adjacency_quadrature_(parent.index_)
            .col(quadrature_node_sequence_in_parent);
      });
}

template <typename AdjacencyElementTrait, typename SimulationControl>
inline void
AdjacencyElementSolver<AdjacencyElementTrait, SimulationControl>::computeInteriorAdjacencyElementGradientQuadrature(
    const Mesh<SimulationControl>& mesh, Solver<SimulationControl>& solver) {
  const AdjacencyElementMesh<AdjacencyElementTrait>& adjacency_element_mesh =
      mesh.*Mesh<SimulationControl>::template getAdjacencyElement<AdjacencyElementTrait>();
  tbb::parallel_for(
      tbb::blocked_range<Isize>(0, this->interior_number_), [&](const tbb::blocked_range<Isize>& range) -> void {
        for (Isize i = range.begin(); i != range.end(); i++) {
          const Isize element_index = i;
          const Isize right_rotation = AdjacencyElementTrait::kRotationNumber > 1
                                           ? adjacency_element_mesh.adjacency_right_rotation_(element_index)
                                           : 0;
          const std::array<int, AdjacencyElementTrait::kQuadratureNumber>& adjacency_element_quadrature_sequence =
              AdjacencyElementTrait::kRightQuadratureSequence[static_cast<Usize>(right_rotation)];
          const AdjacencyParent& left_parent = adjacency_element_mesh.left_parent_(element_index);
          const AdjacencyParent& right_parent = adjacency_element_mesh.right_parent_(element_index);
          const Isize left_adjacency_accumulate_quadrature_number =
              getAdjacencyElementAccumulateQuadratureNumber<AdjacencyElementTrait, SimulationControl>(left_parent);
          const Isize right_adjacency_accumulate_quadrature_number =
              getAdjacencyElementAccumulateQuadratureNumber<AdjacencyElementTrait, SimulationControl>(right_parent);
          Eigen::Matrix<Real, SimulationControl::kConservedVariableNumber, AdjacencyElementTrait::kQuadratureNumber>
              left_conserved_variable;
          AdjacencyElementVariable<AdjacencyElementTrait, SimulationControl>::get(mesh, solver, left_conserved_variable,
                                                                                  left_parent);
          Eigen::Matrix<Real, SimulationControl::kConservedVariableNumber, AdjacencyElementTrait::kQuadratureNumber>
              right_conserved_variable;
          AdjacencyElementVariable<AdjacencyElementTrait, SimulationControl>::get(
              mesh, solver, right_conserved_variable, right_parent);
          for (Isize j = 0; j < AdjacencyElementTrait::kQuadratureNumber; j++) {
            const Isize right_quadrature_sequence =
                static_cast<Isize>(adjacency_element_quadrature_sequence[static_cast<Usize>(j)]);
            const Real jacobian_determinant_multiply_weight =
                adjacency_element_mesh.jacobian_determinant_multiply_weight_(element_index)(j);
            Eigen::Vector<Real, SimulationControl::kConservedVariableNumber> quadrature_node_gradient_jump;
            GradientFlux<SimulationControl>::computeInteriorAdjacencyQuadratureJump(
                left_conserved_variable.col(j), right_conserved_variable.col(right_quadrature_sequence),
                quadrature_node_gradient_jump, jacobian_determinant_multiply_weight);
            Eigen::Ref<Eigen::Vector<Real, SimulationControl::kConservedVariableNumber>>
                left_quadrature_node_gradient_jump = this->getVariableGradientAdjacencyQuadrature(
                    solver, left_parent, left_adjacency_accumulate_quadrature_number + j);
            Eigen::Ref<Eigen::Vector<Real, SimulationControl::kConservedVariableNumber>>
                right_quadrature_node_gradient_jump = this->getVariableGradientAdjacencyQuadrature(
                    solver, right_parent, right_adjacency_accumulate_quadrature_number + right_quadrature_sequence);
            left_quadrature_node_gradient_jump = quadrature_node_gradient_jump;
            right_quadrature_node_gradient_jump = -quadrature_node_gradient_jump;
          }
        }
      });
}

template <typename AdjacencyElementTrait, typename SimulationControl>
inline void
AdjacencyElementSolver<AdjacencyElementTrait, SimulationControl>::computeBoundaryAdjacencyElementGradientQuadrature(
    const Mesh<SimulationControl>& mesh, Solver<SimulationControl>& solver) {
  const AdjacencyElementMesh<AdjacencyElementTrait>& adjacency_element_mesh =
      mesh.*Mesh<SimulationControl>::template getAdjacencyElement<AdjacencyElementTrait>();
  tbb::parallel_for(
      tbb::blocked_range<Isize>(0, this->boundary_number_), [&](const tbb::blocked_range<Isize>& range) -> void {
        for (Isize i = range.begin(); i != range.end(); i++) {
          const Isize element_index = i + this->interior_number_;
          const AdjacencyParent& left_parent = adjacency_element_mesh.left_parent_(element_index);
          const Isize left_adjacency_accumulate_quadrature_number =
              getAdjacencyElementAccumulateQuadratureNumber<AdjacencyElementTrait, SimulationControl>(left_parent);
          const BoundaryConditionEnum boundary_condition_type =
              adjacency_element_mesh.boundary_condition_type_(element_index);
          Eigen::Matrix<Real, SimulationControl::kConservedVariableNumber, AdjacencyElementTrait::kQuadratureNumber>
              left_conserved_variable;
          AdjacencyElementVariable<AdjacencyElementTrait, SimulationControl>::get(mesh, solver, left_conserved_variable,
                                                                                  left_parent);
          Eigen::Matrix<Real, SimulationControl::kDimension, AdjacencyElementTrait::kQuadratureNumber>
              rotation_velocity;
          if (i >= this->boundary_static_number_) {
            AdjacencyElementVariable<AdjacencyElementTrait, SimulationControl>::getRotationVelocity(
                mesh, solver, rotation_velocity, left_parent);
          } else {
            rotation_velocity.setZero();
          }
          for (Isize j = 0; j < AdjacencyElementTrait::kQuadratureNumber; j++) {
            const Eigen::Vector<Real, SimulationControl::kDimension>& normal_vector =
                adjacency_element_mesh.normal_vector_(element_index).col(j);
            const Real jacobian_determinant_multiply_weight =
                adjacency_element_mesh.jacobian_determinant_multiply_weight_(element_index)(j);
            const Eigen::Vector<Real, SimulationControl::kComputationalVariableNumber>&
                right_quadrature_node_computational_variable =
                    this->boundary_dummy_right_computational_variable_(i).col(j);
            Eigen::Ref<Eigen::Vector<Real, SimulationControl::kConservedVariableNumber>>
                left_quadrature_node_gradient_jump = this->getVariableGradientAdjacencyQuadrature(
                    solver, left_parent, left_adjacency_accumulate_quadrature_number + j);
            GradientFlux<SimulationControl>::computeBoundaryAdjacencyQuadratureJump(
                normal_vector, rotation_velocity.col(j), left_conserved_variable.col(j),
                right_quadrature_node_computational_variable, left_quadrature_node_gradient_jump,
                boundary_condition_type, jacobian_determinant_multiply_weight);
          }
        }
      });
}

template <typename AdjacencyElementTrait, typename SimulationControl>
inline void
AdjacencyElementSolver<AdjacencyElementTrait, SimulationControl>::computeInterfaceAdjacencyElementGradientQuadrature(
    const Mesh<SimulationControl>& mesh, Solver<SimulationControl>& solver) {
  const AdjacencyElementMesh<AdjacencyElementTrait>& adjacency_element_mesh =
      mesh.*Mesh<SimulationControl>::template getAdjacencyElement<AdjacencyElementTrait>();
  tbb::parallel_for(
      tbb::blocked_range<Isize>(0, 2 * this->interface_number_), [&](const tbb::blocked_range<Isize>& range) -> void {
        for (Isize i = range.begin(); i != range.end(); i++) {
          const Isize element_index = i + this->interior_number_ + this->boundary_number_;
          const AdjacencyParent& left_parent = adjacency_element_mesh.left_parent_(element_index);
          const Isize left_adjacency_accumulate_quadrature_number =
              getAdjacencyElementAccumulateQuadratureNumber<AdjacencyElementTrait, SimulationControl>(left_parent);
          Eigen::Matrix<Real, SimulationControl::kConservedVariableNumber, AdjacencyElementTrait::kQuadratureNumber>
              left_conserved_variable;
          AdjacencyElementVariable<AdjacencyElementTrait, SimulationControl>::get(mesh, solver, left_conserved_variable,
                                                                                  left_parent);
          for (Isize j = 0; j < AdjacencyElementTrait::kQuadratureNumber; j++) {
            const Real jacobian_determinant_multiply_weight =
                adjacency_element_mesh.jacobian_determinant_multiply_weight_(element_index)(j);
            const Eigen::Vector<Real, SimulationControl::kConservedVariableNumber>&
                right_quadrature_node_conserved_variable = this->interface_right_conserved_variable_(i).col(j);
            Eigen::Ref<Eigen::Vector<Real, SimulationControl::kConservedVariableNumber>>
                left_quadrature_node_gradient_jump = this->getVariableGradientAdjacencyQuadrature(
                    solver, left_parent, left_adjacency_accumulate_quadrature_number + j);
            GradientFlux<SimulationControl>::computeInteriorAdjacencyQuadratureJump(
                left_conserved_variable.col(j), right_quadrature_node_conserved_variable,
                left_quadrature_node_gradient_jump, jacobian_determinant_multiply_weight);
          }
        }
      });
}

template <typename SimulationControl>
inline void Solver<SimulationControl>::computeAdjacencyGradientQuadrature(const Mesh<SimulationControl>& mesh) {
  forEachAdjacencyElementType<SimulationControl>([&]<typename AdjacencyElementTrait>() -> void {
    AdjacencyElementSolver<AdjacencyElementTrait, SimulationControl>& adjacency_element_solver =
        this->*getAdjacencyElement<AdjacencyElementTrait>();
    adjacency_element_solver.computeInteriorAdjacencyElementGradientQuadrature(mesh, *this);
    adjacency_element_solver.computeBoundaryAdjacencyElementGradientQuadrature(mesh, *this);
    if constexpr (AdjacencyElementTrait::kElementType == ElementEnum::Line ||
                  AdjacencyElementTrait::kElementType == ElementEnum::Quadrangle) {
      adjacency_element_solver.computeInterfaceAdjacencyElementGradientQuadrature(mesh, *this);
    }
  });
}

#ifdef SUBROSA_DG_GPU
template <typename AdjacencyElementTrait, typename SimulationControl>
inline void AdjacencyElementSolverDevice<AdjacencyElementTrait, SimulationControl>::
    computeInteriorAdjacencyElementGradientQuadrature(const MeshDevice<SimulationControl>& mesh,
                                                      SolverDevice<SimulationControl>& solver) {
  if (this->interior_number_ == 0) {
    return;
  }
  const AdjacencyElementMeshDevice<AdjacencyElementTrait>& adjacency_element_mesh =
      mesh.*MeshDevice<SimulationControl>::template getAdjacencyElement<AdjacencyElementTrait>();
  using WorkGroup = Device::AdjacencyWorkGroup<AdjacencyElementTrait::kQuadratureNumber>;
  using SharedConserved = Device::SharedMatrix<Real, SimulationControl::kConservedVariableNumber,
                                               AdjacencyElementTrait::kBasisFunctionNumber, WorkGroup::kElementBlock>;
  const Isize interior_number = this->interior_number_;
  const Device::ArrayView<const AdjacencyParent> left_parent_array = adjacency_element_mesh.left_parent_.view();
  const Device::ArrayView<const AdjacencyParent> right_parent_array = adjacency_element_mesh.right_parent_.view();
  const Device::ArrayView<const Isize> adjacency_right_rotation_array =
      adjacency_element_mesh.adjacency_right_rotation_.view();
  const Device::ArrayView<const Real, AdjacencyElementTrait::kQuadratureNumber>
      jacobian_determinant_multiply_weight_array = adjacency_element_mesh.jacobian_determinant_multiply_weight_.view();
  const AdjacencyFluxParentPackDevice<AdjacencyElementTrait, SimulationControl> parent_pack =
      AdjacencyFluxParentPackDevice<AdjacencyElementTrait, SimulationControl>::make(mesh, solver);
  queue.submit([&](sycl::handler& cgh) -> void {
    sycl::local_accessor<Real, 1> shared_buffer{sycl::range<1>{SharedConserved::kBufferSize}, cgh};
    cgh.parallel_for(WorkGroup::getNdRange(interior_number), [=](sycl::nd_item<1> index) -> void {
      const typename WorkGroup::WorkItem work_item{index, interior_number};
      const Isize element_index = work_item.element_index_;
      const Isize quadrature_index = work_item.local_thread_;
      const bool valid_element = work_item.isValid();
      const bool valid_quadrature = valid_element && (quadrature_index < AdjacencyElementTrait::kQuadratureNumber);
      const AdjacencyParent left_parent = valid_element ? left_parent_array(element_index) : AdjacencyParent{};
      const AdjacencyParent right_parent = valid_element ? right_parent_array(element_index) : AdjacencyParent{};
      Isize right_quadrature_sequence = 0;
      if (valid_quadrature) {
        const Isize right_rotation =
            AdjacencyElementTrait::kRotationNumber > 1 ? adjacency_right_rotation_array(element_index) : 0;
        right_quadrature_sequence =
            static_cast<Isize>(AdjacencyElementTrait::kRightQuadratureSequence[static_cast<Usize>(right_rotation)]
                                                                              [static_cast<Usize>(quadrature_index)]);
      }
      Device::StaticVector<Real, SimulationControl::kConservedVariableNumber> left_quadrature_node_conserved_variable;
      AdjacencyElementVariableDevice<AdjacencyElementTrait, SimulationControl>::loadAndInterpolate(
          parent_pack, work_item, shared_buffer, left_quadrature_node_conserved_variable, left_parent, quadrature_index,
          valid_quadrature);
      work_item.barrier();
      Device::StaticVector<Real, SimulationControl::kConservedVariableNumber> right_quadrature_node_conserved_variable;
      AdjacencyElementVariableDevice<AdjacencyElementTrait, SimulationControl>::loadAndInterpolate(
          parent_pack, work_item, shared_buffer, right_quadrature_node_conserved_variable, right_parent,
          right_quadrature_sequence, valid_quadrature);
      if (valid_quadrature) {
        const Real jacobian_determinant_multiply_weight =
            jacobian_determinant_multiply_weight_array.view(element_index)(quadrature_index);
        Device::StaticVector<Real, SimulationControl::kConservedVariableNumber> quadrature_node_gradient_jump;
        GradientFluxDevice<SimulationControl>::computeInteriorAdjacencyQuadratureJump(
            left_quadrature_node_conserved_variable, right_quadrature_node_conserved_variable,
            quadrature_node_gradient_jump, jacobian_determinant_multiply_weight);
        const Device::FaceMatrixView<Real, SimulationControl::kConservedVariableNumber,
                                     AdjacencyElementTrait::kQuadratureNumber>
            left_face = parent_pack.getVariableGradientAdjacencyQuadratureFace(left_parent);
        const Device::FaceMatrixView<Real, SimulationControl::kConservedVariableNumber,
                                     AdjacencyElementTrait::kQuadratureNumber>
            right_face = parent_pack.getVariableGradientAdjacencyQuadratureFace(right_parent);
        left_face.storeQuadrature(quadrature_index, quadrature_node_gradient_jump);
        right_face.storeNegatedQuadrature(right_quadrature_sequence, quadrature_node_gradient_jump);
      }
    });
  });
}

template <typename AdjacencyElementTrait, typename SimulationControl>
inline void AdjacencyElementSolverDevice<AdjacencyElementTrait, SimulationControl>::
    computeBoundaryAdjacencyElementGradientQuadrature(const MeshDevice<SimulationControl>& mesh,
                                                      SolverDevice<SimulationControl>& solver) {
  if (this->boundary_number_ == 0) {
    return;
  }
  const AdjacencyElementMeshDevice<AdjacencyElementTrait>& adjacency_element_mesh =
      mesh.*MeshDevice<SimulationControl>::template getAdjacencyElement<AdjacencyElementTrait>();
  using WorkGroup = Device::AdjacencyWorkGroup<AdjacencyElementTrait::kQuadratureNumber>;
  using SharedConserved = Device::SharedMatrix<Real, SimulationControl::kConservedVariableNumber,
                                               AdjacencyElementTrait::kBasisFunctionNumber, WorkGroup::kElementBlock>;
  const Isize boundary_number = this->boundary_number_;
  const Isize interior_number = this->interior_number_;
  const Isize boundary_static_number = this->boundary_static_number_;
  const Isize boundary_rotate_number = this->boundary_rotate_number_;
  const Device::ArrayView<const AdjacencyParent> left_parent_array = adjacency_element_mesh.left_parent_.view();
  const Device::ArrayView<const BoundaryConditionEnum> boundary_condition_type_array =
      adjacency_element_mesh.boundary_condition_type_.view();
  const Device::ArrayView<const Real, AdjacencyElementTrait::kDimension + 1, AdjacencyElementTrait::kQuadratureNumber>
      normal_vector_array = adjacency_element_mesh.normal_vector_.view();
  const Device::ArrayView<const Real, AdjacencyElementTrait::kQuadratureNumber>
      jacobian_determinant_multiply_weight_array = adjacency_element_mesh.jacobian_determinant_multiply_weight_.view();
  const Device::ArrayView<const Real, SimulationControl::kComputationalVariableNumber,
                          AdjacencyElementTrait::kQuadratureNumber>
      boundary_dummy_right_computational_variable_array = this->boundary_dummy_right_computational_variable_.view();
  const AdjacencyFluxParentPackDevice<AdjacencyElementTrait, SimulationControl> parent_pack =
      AdjacencyFluxParentPackDevice<AdjacencyElementTrait, SimulationControl>::make(mesh, solver);
  queue.submit([&](sycl::handler& cgh) -> void {
    sycl::local_accessor<Real, 1> shared_buffer{sycl::range<1>{SharedConserved::kBufferSize}, cgh};
    cgh.parallel_for(WorkGroup::getNdRange(boundary_number), [=](sycl::nd_item<1> index) -> void {
      const typename WorkGroup::WorkItem work_item{index, boundary_number};
      const Isize boundary_index = work_item.element_index_;
      const Isize element_index = boundary_index + interior_number;
      const Isize quadrature_index = work_item.local_thread_;
      const bool valid_element = work_item.isValid();
      const bool valid_quadrature = valid_element && (quadrature_index < AdjacencyElementTrait::kQuadratureNumber);
      const AdjacencyParent left_parent = valid_element ? left_parent_array(element_index) : AdjacencyParent{};
      Device::StaticVector<Real, SimulationControl::kConservedVariableNumber> left_quadrature_node_conserved_variable;
      AdjacencyElementVariableDevice<AdjacencyElementTrait, SimulationControl>::loadAndInterpolate(
          parent_pack, work_item, shared_buffer, left_quadrature_node_conserved_variable, left_parent, quadrature_index,
          valid_quadrature);
      Device::StaticVector<Real, SimulationControl::kDimension> quadrature_node_rotation_velocity;
      const Isize group_end = (static_cast<Isize>(index.get_group_linear_id()) + 1) * WorkGroup::kElementBlock;
      // Keep the condition workgroup-uniform because reusing shared_buffer requires group barriers.
      if (boundary_rotate_number > 0 && group_end > boundary_static_number) {
        work_item.barrier();
        AdjacencyElementVariableDevice<AdjacencyElementTrait, SimulationControl>::loadAndInterpolateRotationVelocity(
            parent_pack, work_item, shared_buffer, quadrature_node_rotation_velocity, left_parent, quadrature_index,
            valid_quadrature);
      } else if (valid_quadrature) {
        quadrature_node_rotation_velocity.setZero();
      }
      if (valid_quadrature) {
        const Device::VectorView<const Real, SimulationControl::kDimension> normal_vector =
            normal_vector_array.slice(element_index, Device::Slice<SimulationControl::kDimension>::all(),
                                      Device::Slice<1>::seqN(quadrature_index));
        const Real jacobian_determinant_multiply_weight =
            jacobian_determinant_multiply_weight_array.view(element_index)(quadrature_index);
        const Device::VectorView<const Real, SimulationControl::kComputationalVariableNumber>
            boundary_dummy_right_computational_variable = boundary_dummy_right_computational_variable_array.slice(
                boundary_index, Device::Slice<SimulationControl::kComputationalVariableNumber>::all(),
                Device::Slice<1>::seqN(quadrature_index));
        Device::StaticVector<Real, SimulationControl::kComputationalVariableNumber>
            right_quadrature_node_computational_variable;
        for (Isize m = 0; m < SimulationControl::kComputationalVariableNumber; m++) {
          right_quadrature_node_computational_variable(m) = boundary_dummy_right_computational_variable(m);
        }
        const BoundaryConditionEnum boundary_condition_type = boundary_condition_type_array(element_index);
        Device::StaticVector<Real, SimulationControl::kConservedVariableNumber> quadrature_node_gradient_jump;
        GradientFluxDevice<SimulationControl>::computeBoundaryAdjacencyQuadratureJump(
            normal_vector, quadrature_node_rotation_velocity, left_quadrature_node_conserved_variable,
            right_quadrature_node_computational_variable, quadrature_node_gradient_jump, boundary_condition_type,
            jacobian_determinant_multiply_weight);
        const Device::FaceMatrixView<Real, SimulationControl::kConservedVariableNumber,
                                     AdjacencyElementTrait::kQuadratureNumber>
            left_face = parent_pack.getVariableGradientAdjacencyQuadratureFace(left_parent);
        left_face.storeQuadrature(quadrature_index, quadrature_node_gradient_jump);
      }
    });
  });
}

template <typename AdjacencyElementTrait, typename SimulationControl>
inline void AdjacencyElementSolverDevice<AdjacencyElementTrait, SimulationControl>::
    computeInterfaceAdjacencyElementGradientQuadrature(const MeshDevice<SimulationControl>& mesh,
                                                       SolverDevice<SimulationControl>& solver) {
  if (this->interface_number_ == 0) {
    return;
  }
  const AdjacencyElementMeshDevice<AdjacencyElementTrait>& adjacency_element_mesh =
      mesh.*MeshDevice<SimulationControl>::template getAdjacencyElement<AdjacencyElementTrait>();
  using WorkGroup = Device::AdjacencyWorkGroup<AdjacencyElementTrait::kQuadratureNumber>;
  using SharedConserved = Device::SharedMatrix<Real, SimulationControl::kConservedVariableNumber,
                                               AdjacencyElementTrait::kBasisFunctionNumber, WorkGroup::kElementBlock>;
  const Isize total_interface_number = 2 * this->interface_number_;
  const Isize interface_element_offset = this->interior_number_ + this->boundary_number_;
  const Device::ArrayView<const AdjacencyParent> left_parent_array = adjacency_element_mesh.left_parent_.view();
  const Device::ArrayView<const Real, AdjacencyElementTrait::kQuadratureNumber>
      jacobian_determinant_multiply_weight_array = adjacency_element_mesh.jacobian_determinant_multiply_weight_.view();
  const Device::ArrayView<const Real, SimulationControl::kConservedVariableNumber,
                          AdjacencyElementTrait::kQuadratureNumber>
      interface_right_conserved_variable_array = this->interface_right_conserved_variable_.view();
  const AdjacencyFluxParentPackDevice<AdjacencyElementTrait, SimulationControl> parent_pack =
      AdjacencyFluxParentPackDevice<AdjacencyElementTrait, SimulationControl>::make(mesh, solver);
  queue.submit([&](sycl::handler& cgh) -> void {
    sycl::local_accessor<Real, 1> shared_buffer{sycl::range<1>{SharedConserved::kBufferSize}, cgh};
    cgh.parallel_for(WorkGroup::getNdRange(total_interface_number), [=](sycl::nd_item<1> index) -> void {
      const typename WorkGroup::WorkItem work_item{index, total_interface_number};
      const Isize interface_index = work_item.element_index_;
      const Isize element_index = interface_index + interface_element_offset;
      const Isize quadrature_index = work_item.local_thread_;
      const bool valid_element = work_item.isValid();
      const bool valid_quadrature = valid_element && (quadrature_index < AdjacencyElementTrait::kQuadratureNumber);
      const AdjacencyParent left_parent = valid_element ? left_parent_array(element_index) : AdjacencyParent{};
      Device::StaticVector<Real, SimulationControl::kConservedVariableNumber> left_quadrature_node_conserved_variable;
      AdjacencyElementVariableDevice<AdjacencyElementTrait, SimulationControl>::loadAndInterpolate(
          parent_pack, work_item, shared_buffer, left_quadrature_node_conserved_variable, left_parent, quadrature_index,
          valid_quadrature);
      if (valid_quadrature) {
        const Real jacobian_determinant_multiply_weight =
            jacobian_determinant_multiply_weight_array.view(element_index)(quadrature_index);
        const Device::VectorView<const Real, SimulationControl::kConservedVariableNumber>
            interface_right_conserved_variable = interface_right_conserved_variable_array.slice(
                interface_index, Device::Slice<SimulationControl::kConservedVariableNumber>::all(),
                Device::Slice<1>::seqN(quadrature_index));
        Device::StaticVector<Real, SimulationControl::kConservedVariableNumber>
            right_quadrature_node_conserved_variable;
        for (Isize m = 0; m < SimulationControl::kConservedVariableNumber; m++) {
          right_quadrature_node_conserved_variable(m) = interface_right_conserved_variable(m);
        }
        Device::StaticVector<Real, SimulationControl::kConservedVariableNumber> quadrature_node_gradient_jump;
        GradientFluxDevice<SimulationControl>::computeInteriorAdjacencyQuadratureJump(
            left_quadrature_node_conserved_variable, right_quadrature_node_conserved_variable,
            quadrature_node_gradient_jump, jacobian_determinant_multiply_weight);
        const Device::FaceMatrixView<Real, SimulationControl::kConservedVariableNumber,
                                     AdjacencyElementTrait::kQuadratureNumber>
            left_face = parent_pack.getVariableGradientAdjacencyQuadratureFace(left_parent);
        left_face.storeQuadrature(quadrature_index, quadrature_node_gradient_jump);
      }
    });
  });
}

template <typename SimulationControl>
inline void SolverDevice<SimulationControl>::computeAdjacencyGradientQuadrature(
    const MeshDevice<SimulationControl>& mesh) {
  forEachAdjacencyElementType<SimulationControl>([&]<typename AdjacencyElementTrait>() -> void {
    AdjacencyElementSolverDevice<AdjacencyElementTrait, SimulationControl>& adjacency_element_solver =
        this->*getAdjacencyElement<AdjacencyElementTrait>();
    adjacency_element_solver.computeInteriorAdjacencyElementGradientQuadrature(mesh, *this);
    adjacency_element_solver.computeBoundaryAdjacencyElementGradientQuadrature(mesh, *this);
    if constexpr (AdjacencyElementTrait::kElementType == ElementEnum::Line ||
                  AdjacencyElementTrait::kElementType == ElementEnum::Quadrangle) {
      adjacency_element_solver.computeInterfaceAdjacencyElementGradientQuadrature(mesh, *this);
    }
  });
}
#endif  // SUBROSA_DG_GPU

template <typename VolumeElementTrait, typename SimulationControl>
template <Usize FaceIndex>
inline void VolumeElementSolver<VolumeElementTrait, SimulationControl>::computeAdjacencyGradientFaceProjection(
    const VolumeElementMesh<VolumeElementTrait>& volume_element_mesh, const Isize element_index,
    Eigen::Matrix<Real, SimulationControl::kConservedVariableNumber * SimulationControl::kDimension,
                  VolumeElementTrait::kPerAdjacencyNodeNumber[FaceIndex]>& projection) const {
  constexpr int kFaceQuadratureNumber = VolumeElementTrait::kPerAdjacencyQuadratureNumber[FaceIndex];
  constexpr int kFaceNodeNumber = VolumeElementTrait::kPerAdjacencyNodeNumber[FaceIndex];
  constexpr int kQuadratureStart = VolumeElementTrait::kAdjacencyQuadratureSequence[FaceIndex];
  const Eigen::Map<const Eigen::Matrix<Real, kFaceQuadratureNumber, kFaceNodeNumber>> nodal_adjacency_basis_function(
      volume_element_mesh.nodal_adjacency_basis_function_.data() +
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
inline void
VolumeElementSolver<VolumeElementTrait, SimulationControl>::updateVolumeElementGradientBasisFunctionCoefficient(
    const VolumeElementMesh<VolumeElementTrait>& volume_element_mesh) {
  tbb::parallel_for(tbb::blocked_range<Isize>(0, this->number_), [&](const tbb::blocked_range<Isize>& range) -> void {
    for (Isize i = range.begin(); i != range.end(); i++) {
      const Eigen::Matrix<Real, VolumeElementTrait::kBasisFunctionNumber, VolumeElementTrait::kBasisFunctionNumber>&
          mass_inverse = volume_element_mesh.local_mass_matrix_inverse_(i);
      // Strong-form base gradient projects +int_{Omega_E} (grad u_h) phi_i dV directly against M_E^{-1}.
      if constexpr (IsEuler<SimulationControl::kEquationModel>) {
        this->variable_volume_gradient_basis_function_coefficient_(i).noalias() =
            this->variable_volume_gradient_residual_(i) * mass_inverse;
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
          this->variable_gradient_basis_function_coefficient_(i).noalias() = variable_gradient_residual * mass_inverse;
        } else if constexpr (SimulationControl::kViscousFlux == ViscousFluxEnum::BR2) {
          constexpr bool kUsePerElementBR2FaceMultiplier =
              VolumeElementTrait::kAdjacencyNumber < getMaxVolumeElementAdjacencyNumber<SimulationControl>();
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
            Real stabilization_factor =
                kBR2StabilizationMultiplier * static_cast<Real>(VolumeElementTrait::kAdjacencyNumber);
            if constexpr (kUsePerElementBR2FaceMultiplier) {
              stabilization_factor =
                  kBR2StabilizationMultiplier *
                  static_cast<Real>(volume_element_mesh.br2_face_multiplier_(i)(static_cast<Isize>(I)));
            }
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
template <bool AccumulateToVolume, bool StageFace, int BatchSize, int SharedCols, int ElementBlock,
          int ThreadPerElement>
inline void VolumeElementSolverDevice<VolumeElementTrait, SimulationControl>::projectRank1FaceGradientToShared(
    const Device::ElementWorkItem<ElementBlock, ThreadPerElement>& work_item,
    [[maybe_unused]] const Isize element_number,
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
    shared_face.load(work_item, element_number, gradient_adjacency_quadrature_array, face_index, quadrature_number, 0);
    shared_face.load(work_item, element_number, adjacency_normal_array, face_index, quadrature_number, kScalarCapacity);
    work_item.barrier();
  }
  if (work_item.isValid()) {
    if constexpr (BatchSize == SimulationControl::kConservedVariableNumber * SimulationControl::kDimension) {
      // Factor n(direction, q) * phi(face_node, q) once across all conserved variables.
      const Isize total_entries = SimulationControl::kDimension * node_number;
      for (Isize entry = work_item.local_thread_; entry < total_entries; entry += ThreadPerElement) {
        const Isize direction = entry / node_number;
        const Isize face_node = entry % node_number;
        const Isize target_col = [&]() -> Isize {
          if constexpr (AccumulateToVolume) {
            return VolumeElementTrait::kPerAdjacencyNodeIndex[static_cast<Usize>(
                VolumeElementTrait::kAdjacencyNodeSequence[face] + face_node)];
          } else {
            return face_node;
          }
        }();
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
        const Isize target_col = [&]() -> Isize {
          if constexpr (AccumulateToVolume) {
            return VolumeElementTrait::kPerAdjacencyNodeIndex[static_cast<Usize>(
                VolumeElementTrait::kAdjacencyNodeSequence[face] + face_node)];
          } else {
            return face_node;
          }
        }();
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
inline void VolumeElementSolverDevice<VolumeElementTrait, SimulationControl>::updateVolumeElementBR1Gradient(
    const VolumeElementMeshDevice<VolumeElementTrait>& volume_element_mesh) {
  constexpr Isize kGradientComponentNumber =
      SimulationControl::kConservedVariableNumber * SimulationControl::kDimension;
  using WorkGroup = Device::GradientWorkGroup<VolumeElementTrait::kBasisFunctionNumber>;
  constexpr Isize kBatchSize =
      Device::getGradientBatchSize<SimulationControl::kConservedVariableNumber, SimulationControl::kDimension,
                                   VolumeElementTrait::kBasisFunctionNumber, WorkGroup::kElementBlock>();
  using SharedResidual =
      Device::SharedMatrix<Real, kBatchSize, VolumeElementTrait::kBasisFunctionNumber, WorkGroup::kElementBlock>;
  using SharedFace =
      Device::SharedFaceStaging<Real, WorkGroup::kElementBlock,
                                (SimulationControl::kConservedVariableNumber + VolumeElementTrait::kDimension) *
                                    VolumeElementTrait::kMaxAdjacencyQuadratureNumber>;
  constexpr bool kStageFace = Device::canStageFaceInShared<SharedResidual::kBufferBytes, SharedFace::kBufferBytes,
                                                           VolumeElementTrait::kMaxAdjacencyQuadratureNumber>();
  const Isize element_number = this->number_;
  const Device::DenseVectorView<const Real, VolumeElementTrait::kAllAdjacencyBasisValueNumber>
      nodal_adjacency_basis_function = volume_element_mesh.nodal_adjacency_basis_function_.view();
  const Device::ArrayView<const Real, VolumeElementTrait::kBasisFunctionNumber,
                          VolumeElementTrait::kBasisFunctionNumber>
      local_mass_matrix_inverse_array = volume_element_mesh.local_mass_matrix_inverse_.view();
  const Device::ArrayView<const Real, kGradientComponentNumber, VolumeElementTrait::kBasisFunctionNumber>
      variable_volume_gradient_residual_array = this->variable_volume_gradient_residual_.view();
  const Device::FaceContiguousArrayView<const Real, VolumeElementTrait, SimulationControl::kConservedVariableNumber>
      variable_gradient_adjacency_quadrature_array = this->variable_gradient_adjacency_quadrature_.view();
  const Device::FaceContiguousArrayView<const Real, VolumeElementTrait, VolumeElementTrait::kDimension>
      adjacency_normal_vector_array = volume_element_mesh.adjacency_normal_vector_.view();
  const Device::ArrayView<Real, kGradientComponentNumber, VolumeElementTrait::kBasisFunctionNumber>
      variable_gradient_basis_function_coefficient_array = this->variable_gradient_basis_function_coefficient_.view();
  queue.submit([&](sycl::handler& cgh) -> void {
    sycl::local_accessor<Real, 1> shared_residual_buffer{sycl::range<1>{SharedResidual::kBufferSize}, cgh};
    sycl::local_accessor<Real, 1> shared_face_buffer{sycl::range<1>{kStageFace ? SharedFace::kBufferSize : Usize{1}},
                                                     cgh};
    cgh.parallel_for(WorkGroup::getNdRange(element_number), [=](sycl::nd_item<1> index) -> void {
      const typename WorkGroup::WorkItem work_item{index, element_number};
      SharedResidual shared_residual{shared_residual_buffer, work_item.local_element_};
      const SharedFace shared_face{shared_face_buffer};
      for (Isize component_base = 0; component_base < kGradientComponentNumber; component_base += kBatchSize) {
        if (work_item.isValid()) {
          const Device::MatrixView<const Real, kGradientComponentNumber, VolumeElementTrait::kBasisFunctionNumber>
              volume_gradient_residual = variable_volume_gradient_residual_array.view(work_item.element_index_);
          for (Isize basis_index = work_item.local_thread_; basis_index < VolumeElementTrait::kBasisFunctionNumber;
               basis_index += WorkGroup::kThreadPerElement) {
#pragma unroll
            for (Isize local_component = 0; local_component < kBatchSize; local_component++) {
              shared_residual(local_component, basis_index) =
                  volume_gradient_residual(component_base + local_component, basis_index);
            }
          }
        }
        work_item.barrier();
#pragma clang loop unroll(disable)
        for (Usize face = 0; face < VolumeElementTrait::kAdjacencyNumber; face++) {
          VolumeElementSolverDevice::template projectRank1FaceGradientToShared<true, kStageFace>(
              work_item, element_number, nodal_adjacency_basis_function, variable_gradient_adjacency_quadrature_array,
              adjacency_normal_vector_array, face, component_base, shared_face, shared_residual);
        }
        if (work_item.isValid()) {
          const Device::MatrixView<const Real, VolumeElementTrait::kBasisFunctionNumber,
                                   VolumeElementTrait::kBasisFunctionNumber>
              local_mass_matrix_inverse = local_mass_matrix_inverse_array.view(work_item.element_index_);
          const Device::MatrixView<Real, kGradientComponentNumber, VolumeElementTrait::kBasisFunctionNumber>
              variable_gradient_basis_function_coefficient =
                  variable_gradient_basis_function_coefficient_array.view(work_item.element_index_);
          for (Isize basis_index = work_item.local_thread_; basis_index < VolumeElementTrait::kBasisFunctionNumber;
               basis_index += WorkGroup::kThreadPerElement) {
            Device::StaticVector<Real, kBatchSize> mass_sums;
            Device::multiplySharedByMatrixColumn(shared_residual, local_mass_matrix_inverse, basis_index, mass_sums);
#pragma unroll
            for (Isize local_component = 0; local_component < kBatchSize; local_component++) {
              variable_gradient_basis_function_coefficient(component_base + local_component, basis_index) =
                  mass_sums(local_component);
            }
          }
        }
        if constexpr (kBatchSize < kGradientComponentNumber) {
          if (component_base + kBatchSize < kGradientComponentNumber) {
            work_item.barrier();
          }
        }
      }
    });
  });
}

template <typename VolumeElementTrait, typename SimulationControl>
inline void VolumeElementSolverDevice<VolumeElementTrait, SimulationControl>::updateVolumeElementBR2Gradient(
    const VolumeElementMeshDevice<VolumeElementTrait>& volume_element_mesh) {
  constexpr Isize kGradientComponentNumber =
      SimulationControl::kConservedVariableNumber * SimulationControl::kDimension;
  constexpr Isize kSharedCols =
      2 * VolumeElementTrait::kBasisFunctionNumber + VolumeElementTrait::kMaxAdjacencyNodeNumber;
  using WorkGroup = Device::GradientWorkGroup<VolumeElementTrait::kBasisFunctionNumber>;
  constexpr Isize kBatchSize =
      Device::getGradientBatchSize<SimulationControl::kConservedVariableNumber, SimulationControl::kDimension,
                                   kSharedCols, WorkGroup::kElementBlock>();
  using SharedVolume =
      Device::SharedMatrix<Real, kBatchSize, VolumeElementTrait::kBasisFunctionNumber, WorkGroup::kElementBlock>;
  using SharedFaceProjection =
      Device::SharedMatrix<Real, kBatchSize, VolumeElementTrait::kMaxAdjacencyNodeNumber, WorkGroup::kElementBlock>;
  using SharedFace =
      Device::SharedFaceStaging<Real, WorkGroup::kElementBlock,
                                (SimulationControl::kConservedVariableNumber + VolumeElementTrait::kDimension) *
                                    VolumeElementTrait::kMaxAdjacencyQuadratureNumber>;
  constexpr Usize kRequiredSharedBytes = 2 * SharedVolume::kBufferBytes + SharedFaceProjection::kBufferBytes;
  constexpr bool kStageFace = Device::canStageFaceInShared<kRequiredSharedBytes, SharedFace::kBufferBytes,
                                                           VolumeElementTrait::kMaxAdjacencyQuadratureNumber>();
  static_assert(kRequiredSharedBytes <= kDeviceMaxSharedMemoryBytes,
                makeStaticAssertMessage("Fused BR2 gradient shared memory (", kRequiredSharedBytes,
                                        " bytes) exceeds kDeviceMaxSharedMemoryBytes (", kDeviceMaxSharedMemoryBytes,
                                        " bytes)."));
  constexpr bool kUsePerElementBR2FaceMultiplier =
      VolumeElementTrait::kAdjacencyNumber < getMaxVolumeElementAdjacencyNumber<SimulationControl>();
  const Isize element_number = this->number_;
  const Device::DenseVectorView<const Real, VolumeElementTrait::kAllAdjacencyBasisValueNumber>
      nodal_adjacency_basis_function = volume_element_mesh.nodal_adjacency_basis_function_.view();
  const Device::ArrayView<const Real, VolumeElementTrait::kBasisFunctionNumber,
                          VolumeElementTrait::kBasisFunctionNumber>
      local_mass_matrix_inverse_array = volume_element_mesh.local_mass_matrix_inverse_.view();
  const Device::ArrayView<const Real, kGradientComponentNumber, VolumeElementTrait::kBasisFunctionNumber>
      variable_volume_gradient_residual_array = this->variable_volume_gradient_residual_.view();
  const Device::FaceContiguousArrayView<const Real, VolumeElementTrait, SimulationControl::kConservedVariableNumber>
      variable_gradient_adjacency_quadrature_array = this->variable_gradient_adjacency_quadrature_.view();
  const Device::FaceContiguousArrayView<const Real, VolumeElementTrait, VolumeElementTrait::kDimension>
      adjacency_normal_vector_array = volume_element_mesh.adjacency_normal_vector_.view();
  [[maybe_unused]] const Device::ArrayView<const std::uint8_t, VolumeElementTrait::kAdjacencyNumber>
      br2_face_multiplier_array = volume_element_mesh.br2_face_multiplier_.view();
  const Device::FaceContiguousArrayView<Real, VolumeElementTrait, kGradientComponentNumber, FaceExtentEnum::Node>
      variable_interface_gradient_basis_function_coefficient_array =
          this->variable_interface_gradient_basis_function_coefficient_.view();
  const Device::ArrayView<Real, kGradientComponentNumber, VolumeElementTrait::kBasisFunctionNumber>
      variable_gradient_basis_function_coefficient_array = this->variable_gradient_basis_function_coefficient_.view();
  queue.submit([&](sycl::handler& cgh) -> void {
    sycl::local_accessor<Real, 1> shared_base_buffer{sycl::range<1>{SharedVolume::kBufferSize}, cgh};
    sycl::local_accessor<Real, 1> shared_total_buffer{sycl::range<1>{SharedVolume::kBufferSize}, cgh};
    sycl::local_accessor<Real, 1> shared_face_buffer{sycl::range<1>{SharedFaceProjection::kBufferSize}, cgh};
    sycl::local_accessor<Real, 1> shared_face_stage_buffer{
        sycl::range<1>{kStageFace ? SharedFace::kBufferSize : Usize{1}}, cgh};
    cgh.parallel_for(WorkGroup::getNdRange(element_number), [=](sycl::nd_item<1> index) -> void {
      const typename WorkGroup::WorkItem work_item{index, element_number};
      SharedVolume shared_base{shared_base_buffer, work_item.local_element_};
      SharedVolume shared_total{shared_total_buffer, work_item.local_element_};
      SharedFaceProjection shared_face_projection{shared_face_buffer, work_item.local_element_};
      const SharedFace shared_face_stage{shared_face_stage_buffer};
      for (Isize component_base = 0; component_base < kGradientComponentNumber; component_base += kBatchSize) {
        if (work_item.isValid()) {
          const Device::MatrixView<const Real, kGradientComponentNumber, VolumeElementTrait::kBasisFunctionNumber>
              volume_gradient_residual = variable_volume_gradient_residual_array.view(work_item.element_index_);
          for (Isize basis_index = work_item.local_thread_; basis_index < VolumeElementTrait::kBasisFunctionNumber;
               basis_index += WorkGroup::kThreadPerElement) {
#pragma unroll
            for (Isize local_component = 0; local_component < kBatchSize; local_component++) {
              shared_total(local_component, basis_index) =
                  volume_gradient_residual(component_base + local_component, basis_index);
            }
          }
        }
        work_item.barrier();
        if (work_item.isValid()) {
          const Device::MatrixView<const Real, VolumeElementTrait::kBasisFunctionNumber,
                                   VolumeElementTrait::kBasisFunctionNumber>
              local_mass_matrix_inverse = local_mass_matrix_inverse_array.view(work_item.element_index_);
          for (Isize basis_index = work_item.local_thread_; basis_index < VolumeElementTrait::kBasisFunctionNumber;
               basis_index += WorkGroup::kThreadPerElement) {
            Device::StaticVector<Real, kBatchSize> base_sums;
            Device::multiplySharedByMatrixColumn(shared_total, local_mass_matrix_inverse, basis_index, base_sums);
#pragma unroll
            for (Isize local_component = 0; local_component < kBatchSize; local_component++) {
              shared_base(local_component, basis_index) = base_sums(local_component);
            }
          }
        }
        work_item.barrier();
#pragma clang loop unroll(disable)
        for (Usize face = 0; face < VolumeElementTrait::kAdjacencyNumber; face++) {
          const Isize node_start = VolumeElementTrait::kAdjacencyNodeSequence[face];
          const Isize node_number = VolumeElementTrait::kPerAdjacencyNodeNumber[face];
          VolumeElementSolverDevice::template projectRank1FaceGradientToShared<false, kStageFace>(
              work_item, element_number, nodal_adjacency_basis_function, variable_gradient_adjacency_quadrature_array,
              adjacency_normal_vector_array, face, component_base, shared_face_stage, shared_face_projection);
          if (work_item.isValid()) {
            const Device::MatrixView<const Real, VolumeElementTrait::kBasisFunctionNumber,
                                     VolumeElementTrait::kBasisFunctionNumber>
                local_mass_matrix_inverse = local_mass_matrix_inverse_array.view(work_item.element_index_);
            const Device::FaceMatrixView<Real, kGradientComponentNumber> face_gradient =
                variable_interface_gradient_basis_function_coefficient_array.face(work_item.element_index_,
                                                                                  static_cast<Isize>(face));
            Real stabilization_factor =
                kBR2StabilizationMultiplier * static_cast<Real>(VolumeElementTrait::kAdjacencyNumber);
            if constexpr (kUsePerElementBR2FaceMultiplier) {
              stabilization_factor =
                  kBR2StabilizationMultiplier *
                  static_cast<Real>(br2_face_multiplier_array.view(work_item.element_index_)(static_cast<Isize>(face)));
            }
            for (Isize basis_index = work_item.local_thread_; basis_index < VolumeElementTrait::kBasisFunctionNumber;
                 basis_index += WorkGroup::kThreadPerElement) {
              Device::StaticVector<Real, kBatchSize> lift_sums;
              lift_sums.setZero();
#pragma clang loop unroll_count(4)
              for (Isize face_node = 0; face_node < node_number; face_node++) {
                const Isize row_index =
                    VolumeElementTrait::kPerAdjacencyNodeIndex[static_cast<Usize>(node_start + face_node)];
                const Real mass_inverse = local_mass_matrix_inverse(row_index, basis_index);
#pragma unroll
                for (Isize local_component = 0; local_component < kBatchSize; local_component++) {
                  lift_sums(local_component) += shared_face_projection(local_component, face_node) * mass_inverse;
                }
              }
#pragma unroll
              for (Isize local_component = 0; local_component < kBatchSize; local_component++) {
                if (face == 0) {
                  shared_total(local_component, basis_index) =
                      shared_base(local_component, basis_index) + lift_sums(local_component);
                } else {
                  shared_total(local_component, basis_index) += lift_sums(local_component);
                }
              }
              const Isize face_node = VolumeElementTrait::kVolumeToAdjacencyNodeIndex[static_cast<Usize>(
                  static_cast<Isize>(face) * VolumeElementTrait::kBasisFunctionNumber + basis_index)];
              if (face_node >= 0) {
#pragma unroll
                for (Isize local_component = 0; local_component < kBatchSize; local_component++) {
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
          const Device::MatrixView<Real, kGradientComponentNumber, VolumeElementTrait::kBasisFunctionNumber>
              variable_gradient_basis_function_coefficient =
                  variable_gradient_basis_function_coefficient_array.view(work_item.element_index_);
          for (Isize basis_index = work_item.local_thread_; basis_index < VolumeElementTrait::kBasisFunctionNumber;
               basis_index += WorkGroup::kThreadPerElement) {
#pragma unroll
            for (Isize local_component = 0; local_component < kBatchSize; local_component++) {
              variable_gradient_basis_function_coefficient(component_base + local_component, basis_index) =
                  shared_total(local_component, basis_index);
            }
          }
        }
        if constexpr (kBatchSize < kGradientComponentNumber) {
          if (component_base + kBatchSize < kGradientComponentNumber) {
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
      this->updateVolumeElementBR1Gradient(volume_element_mesh);
    } else if constexpr (SimulationControl::kViscousFlux == ViscousFluxEnum::BR2) {
      this->updateVolumeElementBR2Gradient(volume_element_mesh);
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

#endif  // SUBROSA_DG_SPATIAL_DISCRETE_CPP_

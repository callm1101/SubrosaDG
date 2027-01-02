/**
 * @file Geometry.cpp
 * @brief The header file of SubrosaDG Geometry.
 *
 * @author Yufei.Liu, Calm.Liu@outlook.com
 * @date 2023-12-17
 *
 * @version 0.1.0
 * @copyright Copyright (c) 2022 - 2027 by SubrosaDG developers. All rights reserved.
 * SubrosaDG is free software and is distributed under the MIT license.
 */

#ifndef SUBROSA_DG_GEOMETRY_CPP_
#define SUBROSA_DG_GEOMETRY_CPP_

#include <oneapi/tbb.h>

#include <Eigen/Core>
#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <format>
#include <limits>
#include <magic_enum/magic_enum.hpp>
#include <stdexcept>
#ifdef SUBROSA_DG_GPU
#include <sycl/sycl.hpp>
#endif  // SUBROSA_DG_GPU

#include "Mesh/ReadControl.cpp"
#include "Utils/BasicDataType.cpp"
#include "Utils/Concept.cpp"
#include "Utils/Constant.cpp"
#include "Utils/MassOperator.cpp"
#include "Utils/TensorOperator.cpp"
#include "Utils/WorkGroup.cpp"

namespace SubrosaDG {

// Translation-invariant double-precision evaluation of Jacobian variation and discrete GCL residual for
// affine-capable volume elements (1D sum-factorization for Quadrangle/Hexahedron, semi-tensor factorization for Prism,
// dense reference gradients for Triangle/Tetrahedron).
template <typename VolumeElementTrait>
inline AffineGeometryMetrics<VolumeElementTrait::kDimension>
VolumeElementMesh<VolumeElementTrait>::evaluateAffineGeometryMetrics(
    const Eigen::Matrix<Real, VolumeElementTrait::kDimension, VolumeElementTrait::kBasisFunctionNumber>&
        gmsh_node_coordinate,
    const bool compute_gcl_error, const double variation_tolerance) const
  requires SupportsAffineGeometry<VolumeElementTrait>
{
  const Eigen::Vector<double, VolumeElementTrait::kDimension> origin =
      gmsh_node_coordinate.col(0).template cast<double>();
  const Eigen::Matrix<double, VolumeElementTrait::kDimension, VolumeElementTrait::kBasisFunctionNumber>
      shifted_gmsh_coordinate = gmsh_node_coordinate.template cast<double>().colwise() - origin;
  Eigen::Array<Eigen::Matrix<double, VolumeElementTrait::kDimension, VolumeElementTrait::kDimension>,
               VolumeElementTrait::kQuadratureNumber, 1>
      jacobian_list;
  Eigen::Array<Eigen::Matrix<double, VolumeElementTrait::kDimension, VolumeElementTrait::kDimension>,
               VolumeElementTrait::kQuadratureNumber, 1>
      cofactor_list;
  Eigen::Vector<double, VolumeElementTrait::kQuadratureNumber> weight_list;
  if constexpr (IsTensorProductElement<VolumeElementTrait>) {
    std::array<Eigen::Matrix<double, VolumeElementTrait::kDimension, VolumeElementTrait::kQuadratureNumber>,
               VolumeElementTrait::kDimension>
        jacobian_axis;
    TensorOperator<VolumeElementTrait>::evaluateReferenceGradientFromGmsh(
        shifted_gmsh_coordinate, this->basis_1d_double_, this->gradient_basis_1d_double_, jacobian_axis);
    for (Isize quadrature_index = 0; quadrature_index < VolumeElementTrait::kQuadratureNumber; quadrature_index++) {
      for (Isize reference_axis = 0; reference_axis < VolumeElementTrait::kDimension; reference_axis++) {
        jacobian_list(quadrature_index).col(reference_axis) =
            jacobian_axis[static_cast<Usize>(reference_axis)].col(quadrature_index);
      }
      const Isize quadrature_i = quadrature_index % VolumeElementTrait::kQuadratureNumber1d;
      const Isize quadrature_j =
          (quadrature_index / VolumeElementTrait::kQuadratureNumber1d) % VolumeElementTrait::kQuadratureNumber1d;
      double quadrature_weight =
          this->quadrature_weight_1d_double_(quadrature_i) * this->quadrature_weight_1d_double_(quadrature_j);
      if constexpr (VolumeElementTrait::kDimension == 3) {
        const Isize quadrature_k =
            quadrature_index / (VolumeElementTrait::kQuadratureNumber1d * VolumeElementTrait::kQuadratureNumber1d);
        quadrature_weight *= this->quadrature_weight_1d_double_(quadrature_k);
      }
      weight_list(quadrature_index) = quadrature_weight;
    }
  } else if constexpr (IsSemiTensorProductElement<VolumeElementTrait>) {
    std::array<Eigen::Matrix<double, VolumeElementTrait::kDimension, VolumeElementTrait::kQuadratureNumber>,
               VolumeElementTrait::kDimension>
        jacobian_axis;
    TensorOperator<VolumeElementTrait>::evaluateReferenceGradientFromGmsh(
        shifted_gmsh_coordinate, this->basis_1d_double_, this->gradient_basis_1d_double_, this->basis_tri_double_,
        this->gradient_basis_tri_u_double_, this->gradient_basis_tri_v_double_, jacobian_axis);
    for (Isize quadrature_index = 0; quadrature_index < VolumeElementTrait::kQuadratureNumber; quadrature_index++) {
      for (Isize reference_axis = 0; reference_axis < VolumeElementTrait::kDimension; reference_axis++) {
        jacobian_list(quadrature_index).col(reference_axis) =
            jacobian_axis[static_cast<Usize>(reference_axis)].col(quadrature_index);
      }
      const Isize quadrature_tri = quadrature_index % VolumeElementTrait::kQuadratureNumberTri;
      const Isize quadrature_line = quadrature_index / VolumeElementTrait::kQuadratureNumberTri;
      weight_list(quadrature_index) =
          this->quadrature_weight_tri_double_(quadrature_tri) * this->quadrature_weight_1d_double_(quadrature_line);
    }
  } else if constexpr (IsSimplexElement<VolumeElementTrait>) {
    for (Isize quadrature_index = 0; quadrature_index < VolumeElementTrait::kQuadratureNumber; quadrature_index++) {
      jacobian_list(quadrature_index).noalias() =
          shifted_gmsh_coordinate * this->nodal_gradient_basis_function_double_(
                                            Eigen::seqN(quadrature_index, Eigen::fix<VolumeElementTrait::kDimension>,
                                                        Eigen::fix<VolumeElementTrait::kQuadratureNumber>),
                                            Eigen::placeholders::all)
                                        .transpose();
    }
    weight_list = this->quadrature_weight_double_;
  } else {
    static_assert(false, "Unsupported affine-capable volume element.");
  }
  Eigen::Matrix<double, VolumeElementTrait::kDimension, VolumeElementTrait::kDimension> jacobian_sum =
      Eigen::Matrix<double, VolumeElementTrait::kDimension, VolumeElementTrait::kDimension>::Zero();
  Eigen::Matrix<double, VolumeElementTrait::kDimension, VolumeElementTrait::kDimension> weighted_cofactor_sum =
      Eigen::Matrix<double, VolumeElementTrait::kDimension, VolumeElementTrait::kDimension>::Zero();
  double weighted_determinant_sum = 0.0;
  double weight_sum = 0.0;
  double min_determinant = std::numeric_limits<double>::max();
  for (Isize quadrature_index = 0; quadrature_index < VolumeElementTrait::kQuadratureNumber; quadrature_index++) {
    const Eigen::Matrix<double, VolumeElementTrait::kDimension, VolumeElementTrait::kDimension>& jacobian =
        jacobian_list(quadrature_index);
    Eigen::Matrix<double, VolumeElementTrait::kDimension, VolumeElementTrait::kDimension> cofactor;
    double determinant = 0.0;
    if constexpr (VolumeElementTrait::kDimension == 2) {
      determinant = jacobian(0, 0) * jacobian(1, 1) - jacobian(0, 1) * jacobian(1, 0);
      cofactor(0, 0) = jacobian(1, 1);
      cofactor(0, 1) = -jacobian(1, 0);
      cofactor(1, 0) = -jacobian(0, 1);
      cofactor(1, 1) = jacobian(0, 0);
    } else if constexpr (VolumeElementTrait::kDimension == 3) {
      cofactor.col(0) = jacobian.col(1).cross(jacobian.col(2));
      cofactor.col(1) = jacobian.col(2).cross(jacobian.col(0));
      cofactor.col(2) = jacobian.col(0).cross(jacobian.col(1));
      determinant = cofactor.col(0).dot(jacobian.col(0));
    }
    const double quadrature_weight = weight_list(quadrature_index);
    cofactor_list(quadrature_index) = cofactor;
    jacobian_sum += jacobian;
    weighted_cofactor_sum += quadrature_weight * cofactor;
    weighted_determinant_sum += quadrature_weight * determinant;
    weight_sum += quadrature_weight;
    min_determinant = std::min(min_determinant, determinant);
  }
  const Eigen::Matrix<double, VolumeElementTrait::kDimension, VolumeElementTrait::kDimension> jacobian_mean =
      jacobian_sum / static_cast<double>(VolumeElementTrait::kQuadratureNumber);
  AffineGeometryMetrics<VolumeElementTrait::kDimension> metrics;
  metrics.mean_cofactor_ = weighted_cofactor_sum / weight_sum;
  metrics.mean_determinant_ = weighted_determinant_sum / weight_sum;
  metrics.min_determinant_ = min_determinant;
  double max_jacobian_diff = 0.0;
  for (Isize quadrature_index = 0; quadrature_index < VolumeElementTrait::kQuadratureNumber; quadrature_index++) {
    max_jacobian_diff = std::max(max_jacobian_diff, (jacobian_list(quadrature_index) - jacobian_mean).norm());
  }
  const double jacobian_norm = jacobian_mean.norm();
  metrics.jacobian_variation_ = (jacobian_norm > 0.0) ? (max_jacobian_diff / jacobian_norm) : 1.0;
  if (compute_gcl_error && metrics.min_determinant_ > 0.0 && metrics.jacobian_variation_ <= variation_tolerance) {
    Eigen::Matrix<double, VolumeElementTrait::kDimension, VolumeElementTrait::kBasisFunctionNumber> gcl_residual;
    if constexpr (IsFactorizedElement<VolumeElementTrait>) {
      std::array<Eigen::Matrix<double, VolumeElementTrait::kDimension, VolumeElementTrait::kQuadratureNumber>,
                 VolumeElementTrait::kDimension>
          weighted_cofactor_error;
      for (Isize quadrature_index = 0; quadrature_index < VolumeElementTrait::kQuadratureNumber; quadrature_index++) {
        const Eigen::Matrix<double, VolumeElementTrait::kDimension, VolumeElementTrait::kDimension> cofactor_diff =
            weight_list(quadrature_index) * (cofactor_list(quadrature_index) - metrics.mean_cofactor_);
        for (Isize reference_axis = 0; reference_axis < VolumeElementTrait::kDimension; reference_axis++) {
          weighted_cofactor_error[static_cast<Usize>(reference_axis)].col(quadrature_index) =
              cofactor_diff.col(reference_axis);
        }
      }
      if constexpr (IsTensorProductElement<VolumeElementTrait>) {
        TensorOperator<VolumeElementTrait>::projectFluxToTensor(weighted_cofactor_error, this->basis_1d_double_,
                                                                this->gradient_basis_1d_double_, gcl_residual);
      } else {
        TensorOperator<VolumeElementTrait>::projectFluxToSemiTensor(
            weighted_cofactor_error, this->basis_1d_double_, this->gradient_basis_1d_double_, this->basis_tri_double_,
            this->gradient_basis_tri_u_double_, this->gradient_basis_tri_v_double_, gcl_residual);
      }
    } else if constexpr (IsSimplexElement<VolumeElementTrait>) {
      Eigen::Matrix<double, VolumeElementTrait::kDimension,
                    VolumeElementTrait::kDimension * VolumeElementTrait::kQuadratureNumber>
          weighted_cofactor_error;
      for (Isize quadrature_index = 0; quadrature_index < VolumeElementTrait::kQuadratureNumber; quadrature_index++) {
        const Eigen::Matrix<double, VolumeElementTrait::kDimension, VolumeElementTrait::kDimension> cofactor_diff =
            weight_list(quadrature_index) * (cofactor_list(quadrature_index) - metrics.mean_cofactor_);
        for (Isize reference_axis = 0; reference_axis < VolumeElementTrait::kDimension; reference_axis++) {
          weighted_cofactor_error.col(reference_axis * VolumeElementTrait::kQuadratureNumber + quadrature_index) =
              cofactor_diff.col(reference_axis);
        }
      }
      gcl_residual.noalias() = weighted_cofactor_error * this->nodal_gradient_basis_function_double_;
    }
    const double cofactor_norm = metrics.mean_cofactor_.norm();
    metrics.discrete_gcl_error_ = (cofactor_norm > 0.0) ? (gcl_residual.cwiseAbs().maxCoeff() / cofactor_norm) : 1.0;
  }
  return metrics;
}

template <typename VolumeElementTrait>
inline void VolumeElementMesh<VolumeElementTrait>::computeVolumeElementQuadratureNodeCoordinate() {
  tbb::parallel_for(tbb::blocked_range<Isize>(0, this->number_), [&](const tbb::blocked_range<Isize>& range) -> void {
    for (Isize i = range.begin(); i != range.end(); i++) {
      for (Isize j = 0; j < VolumeElementTrait::kQuadratureNumber; j++) {
        this->quadrature_node_coordinate_(i).col(j) =
            this->node_coordinate_(i) * this->nodal_basis_function_.row(j).transpose();
      }
    }
  });
}

template <typename VolumeElementTrait>
inline void VolumeElementMesh<VolumeElementTrait>::computeVolumeElementJacobian() {
  tbb::parallel_for(tbb::blocked_range<Isize>(0, this->number_), [&](const tbb::blocked_range<Isize>& range) -> void {
    for (Isize i = range.begin(); i != range.end(); i++) {
      if constexpr (SupportsAffineGeometry<VolumeElementTrait>) {
        if (this->isAffineElement(i)) {
          const AffineGeometryMetrics<VolumeElementTrait::kDimension> metrics =
              this->evaluateAffineGeometryMetrics(this->node_coordinate_(i), false);
          const Isize affine_index = this->getAffineIndex(i);
          this->affine_jacobian_cofactor_(affine_index) = metrics.mean_cofactor_.template cast<Real>();
          this->affine_jacobian_determinant_(affine_index) = static_cast<Real>(metrics.mean_determinant_);
          this->affine_inverse_jacobian_determinant_(affine_index) = static_cast<Real>(1.0 / metrics.mean_determinant_);
          if (i >= this->static_number_) {
            const Isize rotate_affine_index = affine_index - this->static_affine_number_;
            this->affine_jacobian_cofactor_initial_(rotate_affine_index) =
                this->affine_jacobian_cofactor_(affine_index);
          }
          continue;
        }
      }
      const Isize non_affine_index = SupportsAffineGeometry<VolumeElementTrait> ? this->getNonAffineIndex(i) : i;
      const Eigen::Matrix<Real, VolumeElementTrait::kDimension, VolumeElementTrait::kAllNodeNumber>
          shifted_node_coordinate = this->node_coordinate_(i).colwise() - this->node_coordinate_(i).col(0);
      Eigen::Matrix<Real, VolumeElementTrait::kDimension, VolumeElementTrait::kDimension> jacobian;
      Real jacobian_determinant;
      Eigen::Matrix<Real, VolumeElementTrait::kDimension, VolumeElementTrait::kDimension>
          jacobian_inverse_multiply_determinant;
      for (Isize j = 0; j < VolumeElementTrait::kQuadratureNumber; j++) {
        jacobian.noalias() =
            shifted_node_coordinate *
            this->nodal_gradient_basis_function_(Eigen::seqN(j, Eigen::fix<VolumeElementTrait::kDimension>,
                                                             Eigen::fix<VolumeElementTrait::kQuadratureNumber>),
                                                 Eigen::placeholders::all)
                .transpose();
        if constexpr (Is1dElement<VolumeElementTrait>) {
          jacobian_determinant = jacobian(0, 0);
          jacobian_inverse_multiply_determinant(0, 0) = 1.0_r;
        } else if constexpr (Is2dElement<VolumeElementTrait>) {
          jacobian_determinant = jacobian(0, 0) * jacobian(1, 1) - jacobian(0, 1) * jacobian(1, 0);
          jacobian_inverse_multiply_determinant(0, 0) = jacobian(1, 1);
          jacobian_inverse_multiply_determinant(0, 1) = -jacobian(0, 1);
          jacobian_inverse_multiply_determinant(1, 0) = -jacobian(1, 0);
          jacobian_inverse_multiply_determinant(1, 1) = jacobian(0, 0);
        } else if constexpr (Is3dElement<VolumeElementTrait>) {
          jacobian_inverse_multiply_determinant.row(0) = jacobian.col(1).cross(jacobian.col(2));
          jacobian_inverse_multiply_determinant.row(1) = jacobian.col(2).cross(jacobian.col(0));
          jacobian_inverse_multiply_determinant.row(2) = jacobian.col(0).cross(jacobian.col(1));
          jacobian_determinant = jacobian_inverse_multiply_determinant.row(0) * jacobian.col(0);
        }
        this->jacobian_determinant_multiply_weight_(non_affine_index)(j) =
            jacobian_determinant * this->quadrature_weight_(j);
        this->jacobian_transpose_inverse_multiply_determinant_and_weight_(non_affine_index)(
                Eigen::placeholders::all,
                Eigen::seqN(j * VolumeElementTrait::kDimension, Eigen::fix<VolumeElementTrait::kDimension>))
            .noalias() = jacobian_inverse_multiply_determinant.transpose() * this->quadrature_weight_(j);
      }
      if (i >= this->static_number_) {
        this->jacobian_transpose_inverse_multiply_determinant_and_weight_initial_(i - this->static_number_) =
            this->jacobian_transpose_inverse_multiply_determinant_and_weight_(non_affine_index);
      }
    }
  });
}

template <typename VolumeElementTrait>
template <bool HasAdjacencyNormal>
inline void VolumeElementMesh<VolumeElementTrait>::rotateVolumeElementGeometry(
    const Eigen::Matrix<Real, VolumeElementTrait::kDimension, VolumeElementTrait::kDimension>& rotation_matrix) {
  if (this->rotate_number_ == 0) {
    return;
  }
  if constexpr (SupportsAffineGeometry<VolumeElementTrait>) {
    if (this->rotate_non_affine_number_ > 0) {
      tbb::parallel_for(
          tbb::blocked_range<Isize>(0, this->rotate_non_affine_number_),
          [&](const tbb::blocked_range<Isize>& range) -> void {
            for (Isize i = range.begin(); i != range.end(); i++) {
              const Isize non_affine_index = this->static_non_affine_number_ + i;
              this->jacobian_transpose_inverse_multiply_determinant_and_weight_(non_affine_index).noalias() =
                  rotation_matrix * this->jacobian_transpose_inverse_multiply_determinant_and_weight_initial_(i);
            }
          });
    }
    if (this->rotate_affine_number_ > 0) {
      tbb::parallel_for(tbb::blocked_range<Isize>(0, this->rotate_affine_number_),
                        [&](const tbb::blocked_range<Isize>& range) -> void {
                          for (Isize i = range.begin(); i != range.end(); i++) {
                            const Isize affine_index = this->static_affine_number_ + i;
                            this->affine_jacobian_cofactor_(affine_index).noalias() =
                                rotation_matrix * this->affine_jacobian_cofactor_initial_(i);
                          }
                        });
    }
    if constexpr (HasAdjacencyNormal) {
      tbb::parallel_for(tbb::blocked_range<Isize>(0, this->rotate_number_),
                        [&](const tbb::blocked_range<Isize>& range) -> void {
                          for (Isize i = range.begin(); i != range.end(); i++) {
                            const Isize element_index = i + this->static_number_;
                            this->adjacency_normal_vector_(element_index).noalias() =
                                rotation_matrix * this->adjacency_normal_vector_initial_(i);
                          }
                        });
    }
  } else {
    tbb::parallel_for(
        tbb::blocked_range<Isize>(0, this->rotate_number_), [&](const tbb::blocked_range<Isize>& range) -> void {
          for (Isize i = range.begin(); i != range.end(); i++) {
            const Isize element_index = i + this->static_number_;
            this->jacobian_transpose_inverse_multiply_determinant_and_weight_(element_index).noalias() =
                rotation_matrix * this->jacobian_transpose_inverse_multiply_determinant_and_weight_initial_(i);
            if constexpr (HasAdjacencyNormal) {
              this->adjacency_normal_vector_(element_index).noalias() =
                  rotation_matrix * this->adjacency_normal_vector_initial_(i);
            }
          }
        });
  }
}

#ifdef SUBROSA_DG_GPU
template <typename VolumeElementTrait>
[[nodiscard]]
[[gnu::always_inline]] inline Device::StaticMatrix<Real, VolumeElementTrait::kDimension, VolumeElementTrait::kDimension>
VolumeElementMeshDevice<VolumeElementTrait>::loadRotationMatrix(
    const Device::DenseMatrixView<const Real, VolumeElementTrait::kDimension, VolumeElementTrait::kDimension>
        rotation_matrix_view) {
  Device::StaticMatrix<Real, VolumeElementTrait::kDimension, VolumeElementTrait::kDimension> rotation;
  for (Isize row = 0; row < VolumeElementTrait::kDimension; row++) {
    for (Isize col = 0; col < VolumeElementTrait::kDimension; col++) {
      rotation(row, col) = rotation_matrix_view(row, col);
    }
  }
  return rotation;
}

template <typename VolumeElementTrait>
template <typename SourceMatrixView, typename DestinationMatrixView>
[[gnu::always_inline]] inline void VolumeElementMeshDevice<VolumeElementTrait>::rotateMatrixColumns(
    const Device::StaticMatrix<Real, VolumeElementTrait::kDimension, VolumeElementTrait::kDimension>& rotation,
    const SourceMatrixView source, const DestinationMatrixView destination, const Isize column_begin,
    const Isize column_end, const Isize column_stride) {
  for (Isize col = column_begin; col < column_end; col += column_stride) {
    Device::StaticVector<Real, VolumeElementTrait::kDimension> initial_column;
    for (Isize n = 0; n < VolumeElementTrait::kDimension; n++) {
      initial_column(n) = source(n, col);
    }
    for (Isize m = 0; m < VolumeElementTrait::kDimension; m++) {
      Real sum = 0.0_r;
      for (Isize n = 0; n < VolumeElementTrait::kDimension; n++) {
        sum += rotation(m, n) * initial_column(n);
      }
      destination(m, col) = sum;
    }
  }
}

template <typename VolumeElementTrait>
template <int ThreadPerElement>
[[gnu::always_inline]] inline void VolumeElementMeshDevice<VolumeElementTrait>::rotateAdjacencyNormals(
    const Device::StaticMatrix<Real, VolumeElementTrait::kDimension, VolumeElementTrait::kDimension>& rotation,
    const Device::FaceContiguousArrayView<const Real, VolumeElementTrait, VolumeElementTrait::kDimension>
        adjacency_normal_initial_array,
    const Device::FaceContiguousArrayView<Real, VolumeElementTrait, VolumeElementTrait::kDimension>
        adjacency_normal_current_array,
    const Isize rotate_index, const Isize element_index, const Isize local_thread) {
  for (Usize face = 0; face < VolumeElementTrait::kAdjacencyNumber; face++) {
    const Isize face_index = static_cast<Isize>(face);
    const Isize quadrature_number = VolumeElementTrait::kPerAdjacencyQuadratureNumber[face];
    VolumeElementMeshDevice::rotateMatrixColumns(rotation,
                                                 adjacency_normal_initial_array.face(rotate_index, face_index),
                                                 adjacency_normal_current_array.face(element_index, face_index),
                                                 local_thread, quadrature_number, ThreadPerElement);
  }
}

template <typename VolumeElementTrait>
template <bool HasAdjacencyNormal>
inline void VolumeElementMeshDevice<VolumeElementTrait>::rotateVolumeElementGeometry(
    const Device::Matrix<Real, VolumeElementTrait::kDimension, VolumeElementTrait::kDimension>& rotation_matrix) {
  if (this->rotate_number_ == 0) {
    return;
  }
  constexpr Isize kMetricColumnNumber = VolumeElementTrait::kDimension * VolumeElementTrait::kQuadratureNumber;
  const Isize static_number = this->static_number_;
  const Device::DenseMatrixView<const Real, VolumeElementTrait::kDimension, VolumeElementTrait::kDimension>
      rotation_matrix_view = rotation_matrix.view();
  [[maybe_unused]] const Device::FaceContiguousArrayView<const Real, VolumeElementTrait, VolumeElementTrait::kDimension>
      adjacency_normal_initial_array = this->adjacency_normal_vector_initial_.view();
  [[maybe_unused]] const Device::FaceContiguousArrayView<Real, VolumeElementTrait, VolumeElementTrait::kDimension>
      adjacency_normal_current_array = this->adjacency_normal_vector_.view();
  const Isize rotate_non_affine_number =
      SupportsAffineGeometry<VolumeElementTrait> ? this->rotate_non_affine_number_ : this->rotate_number_;
  const Isize non_affine_offset =
      SupportsAffineGeometry<VolumeElementTrait> ? this->static_non_affine_number_ : this->static_number_;
  if (rotate_non_affine_number > 0) {
    using WorkGroup = Device::VolumeWorkGroup<VolumeElementTrait::kQuadratureNumber>;
    const Device::ArrayView<const Real, VolumeElementTrait::kDimension, kMetricColumnNumber> jacobian_initial_array =
        this->jacobian_transpose_inverse_multiply_determinant_and_weight_initial_.view();
    const Device::ArrayView<Real, VolumeElementTrait::kDimension, kMetricColumnNumber> jacobian_current_array =
        this->jacobian_transpose_inverse_multiply_determinant_and_weight_.view();
    queue.submit([&](sycl::handler& cgh) -> void {
      cgh.parallel_for(WorkGroup::getNdRange(rotate_non_affine_number), [=](sycl::nd_item<1> index) -> void {
        const typename WorkGroup::WorkItem work_item{index, rotate_non_affine_number};
        if (!work_item.isValid()) {
          return;
        }
        const Isize rotate_index = work_item.element_index_;
        const Device::StaticMatrix<Real, VolumeElementTrait::kDimension, VolumeElementTrait::kDimension> rotation =
            VolumeElementMeshDevice::loadRotationMatrix(rotation_matrix_view);
        VolumeElementMeshDevice::rotateMatrixColumns(rotation, jacobian_initial_array.view(rotate_index),
                                                     jacobian_current_array.view(non_affine_offset + rotate_index),
                                                     work_item.local_thread_, kMetricColumnNumber,
                                                     WorkGroup::kThreadPerElement);
        if constexpr (HasAdjacencyNormal) {
          VolumeElementMeshDevice::template rotateAdjacencyNormals<WorkGroup::kThreadPerElement>(
              rotation, adjacency_normal_initial_array, adjacency_normal_current_array, rotate_index,
              static_number + rotate_index, work_item.local_thread_);
        }
      });
    });
  }
  if constexpr (SupportsAffineGeometry<VolumeElementTrait>) {
    if (this->rotate_affine_number_ > 0) {
      using AffineWorkGroup = Device::VolumeWorkGroup<1>;
      const Isize rotate_affine_number = this->rotate_affine_number_;
      const Isize static_affine_number = this->static_affine_number_;
      const Isize rotate_normal_offset = this->rotate_non_affine_number_;
      const Device::ArrayView<const Real, VolumeElementTrait::kDimension, VolumeElementTrait::kDimension>
          affine_cofactor_initial_array = this->affine_jacobian_cofactor_initial_.view();
      const Device::ArrayView<Real, VolumeElementTrait::kDimension, VolumeElementTrait::kDimension>
          affine_cofactor_current_array = this->affine_jacobian_cofactor_.view();
      queue.submit([&](sycl::handler& cgh) -> void {
        cgh.parallel_for(AffineWorkGroup::getNdRange(rotate_affine_number), [=](sycl::nd_item<1> index) -> void {
          const typename AffineWorkGroup::WorkItem work_item{index, rotate_affine_number};
          if (!work_item.isValid()) {
            return;
          }
          const Isize rotate_affine_index = work_item.element_index_;
          const Device::StaticMatrix<Real, VolumeElementTrait::kDimension, VolumeElementTrait::kDimension> rotation =
              VolumeElementMeshDevice::loadRotationMatrix(rotation_matrix_view);
          if (work_item.local_thread_ == 0) {
            VolumeElementMeshDevice::rotateMatrixColumns(
                rotation, affine_cofactor_initial_array.view(rotate_affine_index),
                affine_cofactor_current_array.view(static_affine_number + rotate_affine_index), 0,
                VolumeElementTrait::kDimension, 1);
          }
          if constexpr (HasAdjacencyNormal) {
            const Isize rotate_index = rotate_normal_offset + rotate_affine_index;
            VolumeElementMeshDevice::template rotateAdjacencyNormals<AffineWorkGroup::kThreadPerElement>(
                rotation, adjacency_normal_initial_array, adjacency_normal_current_array, rotate_index,
                static_number + rotate_index, work_item.local_thread_);
          }
        });
      });
    }
  }
}
#endif  // SUBROSA_DG_GPU

template <typename VolumeElementTrait>
inline void VolumeElementMesh<VolumeElementTrait>::computeVolumeElementLocalMassMatrixInverse(
    [[maybe_unused]] const bool build_recursive_woodbury_face_operator) {
  if constexpr (UsesRecursiveWoodburyMassInverse<VolumeElementTrait>) {
    this->recursive_woodbury_factor_.resize(this->non_affine_number_);
    this->recursive_woodbury_face_operator_.resize(build_recursive_woodbury_face_operator ? this->non_affine_number_
                                                                                          : 0);
    if (this->non_affine_number_ == 0) {
      return;
    }
    std::atomic<Isize> first_failed_non_affine_index{-1};
    tbb::parallel_for(
        tbb::blocked_range<Isize>(0, this->non_affine_number_), [&](const tbb::blocked_range<Isize>& range) -> void {
          for (Isize i = range.begin(); i != range.end(); i++) {
            const Eigen::Vector<double, VolumeElementTrait::kQuadratureNumber>
                jacobian_determinant_multiply_weight_double =
                    this->jacobian_determinant_multiply_weight_(i).template cast<double>();
            Eigen::Vector<double, RecursiveWoodburyLayout<VolumeElementTrait>::kBaseScalars> packed_base_double;
            const bool cholesky_succeeded =
                MassOperator<VolumeElementTrait>::template setupRecursiveWoodburyBase<double>(
                    jacobian_determinant_multiply_weight_double, this->basis_1d_double_,
                    this->recursive_woodbury_keep_quadrature_index_,
                    this->recursive_woodbury_extra_interpolation_weight_, packed_base_double);
            if (cholesky_succeeded) {
              this->recursive_woodbury_factor_(i) = packed_base_double.template cast<Real>();
              if (build_recursive_woodbury_face_operator) {
                MassOperator<VolumeElementTrait>::setupRecursiveWoodburyFaceOperators(
                    packed_base_double, this->recursive_woodbury_transform_1d_double_,
                    this->recursive_woodbury_face_operator_(i));
              }
            } else [[unlikely]] {
              Isize expected = -1;
              first_failed_non_affine_index.compare_exchange_strong(expected, i);
            }
          }
        });
    const Isize failed_non_affine_index = first_failed_non_affine_index.load();
    if (failed_non_affine_index >= 0) [[unlikely]] {
      const Isize element_index = this->static_affine_number_ + failed_non_affine_index;
      const double min_weight =
          static_cast<double>(this->jacobian_determinant_multiply_weight_(failed_non_affine_index).minCoeff());
      throw std::runtime_error(std::format(
          "Recursive Woodbury Cholesky factorization failed for {} element {} (non-affine index {}, min weight {}).",
          magic_enum::enum_name(VolumeElementTrait::kElementType), element_index, failed_non_affine_index, min_weight));
    }
  } else {
    tbb::parallel_for(
        tbb::blocked_range<Isize>(0, this->non_affine_number_), [&](const tbb::blocked_range<Isize>& range) -> void {
          for (Isize i = range.begin(); i != range.end(); i++) {
            this->local_mass_matrix_inverse_(i).noalias() =
                (this->nodal_basis_function_.transpose() * (this->nodal_basis_function_.array().colwise() *
                                                            this->jacobian_determinant_multiply_weight_(i).array())
                                                               .matrix())
                    .inverse();
          }
        });
  }
}

template <typename AdjacencyElementTrait>
inline void AdjacencyElementMesh<AdjacencyElementTrait>::computeAdjacencyElementQuadratureNodeCoordinate() {
  tbb::parallel_for(tbb::blocked_range<Isize>(0, this->number_), [&](const tbb::blocked_range<Isize>& range) -> void {
    for (Isize i = range.begin(); i != range.end(); i++) {
      for (Isize j = 0; j < AdjacencyElementTrait::kQuadratureNumber; j++) {
        this->quadrature_node_coordinate_(i).col(j) =
            this->node_coordinate_(i) * this->nodal_basis_function_.row(j).transpose();
      }
    }
  });
  if (this->rotate_number_ > 0) {
    tbb::parallel_for(tbb::blocked_range<Isize>(0, this->rotate_number_),
                      [&](const tbb::blocked_range<Isize>& range) -> void {
                        for (Isize i = range.begin(); i != range.end(); i++) {
                          this->quadrature_node_coordinate_initial_(i) =
                              this->quadrature_node_coordinate_(this->getRotateElementIndex(i));
                        }
                      });
  }
}

template <typename AdjacencyElementTrait>
inline void AdjacencyElementMesh<AdjacencyElementTrait>::computeAdjacencyElementJacobianDeterminant() {
  tbb::parallel_for(tbb::blocked_range<Isize>(0, this->number_), [&](const tbb::blocked_range<Isize>& range) -> void {
    for (Isize i = range.begin(); i != range.end(); i++) {
      if constexpr (Is0dElement<AdjacencyElementTrait>) {
        this->jacobian_determinant_multiply_weight_(i)(0) = 1.0_r * this->quadrature_weight_(0);
      } else {
        const Eigen::Vector<double, AdjacencyElementTrait::kDimension + 1> origin =
            this->node_coordinate_(i).col(0).template cast<double>();
        const Eigen::Matrix<double, AdjacencyElementTrait::kDimension + 1, AdjacencyElementTrait::kAllNodeNumber>
            shifted_node_coordinate = this->node_coordinate_(i).template cast<double>().colwise() - origin;
        Eigen::Matrix<double, AdjacencyElementTrait::kDimension + 1, AdjacencyElementTrait::kDimension> jacobian;
        double jacobian_determinant = 0.0;
        for (Isize j = 0; j < AdjacencyElementTrait::kQuadratureNumber; j++) {
          jacobian.noalias() =
              shifted_node_coordinate * this->nodal_gradient_basis_function_double_(
                                                Eigen::seqN(j, Eigen::fix<AdjacencyElementTrait::kDimension>,
                                                            Eigen::fix<AdjacencyElementTrait::kQuadratureNumber>),
                                                Eigen::placeholders::all)
                                            .transpose();
          if constexpr (Is1dElement<AdjacencyElementTrait>) {
            jacobian_determinant = jacobian.norm();
          } else if constexpr (Is2dElement<AdjacencyElementTrait>) {
            jacobian_determinant = jacobian.col(0).cross(jacobian.col(1)).norm();
          }
          this->jacobian_determinant_multiply_weight_(i)(j) =
              static_cast<Real>(jacobian_determinant * this->quadrature_weight_double_(j));
        }
      }
    }
  });
}

template <typename AdjacencyElementTrait>
inline void AdjacencyElementMesh<AdjacencyElementTrait>::computeAdjacencyElementNormalVector() {
  tbb::parallel_for(tbb::blocked_range<Isize>(0, this->number_), [&](const tbb::blocked_range<Isize>& range) -> void {
    for (Isize i = range.begin(); i != range.end(); i++) {
      if constexpr (Is0dElement<AdjacencyElementTrait>) {
        const Isize adjacency_sequence = this->left_parent_(i).adjacency_sequence_;
        if (adjacency_sequence == 0) {
          this->normal_vector_(i)(0, 0) = -1.0_r;
        } else if (adjacency_sequence == 1) {
          this->normal_vector_(i)(0, 0) = 1.0_r;
        }
      } else if constexpr (Is1dElement<AdjacencyElementTrait>) {
        const Eigen::Vector<double, 2> origin = this->node_coordinate_(i).col(0).template cast<double>();
        const Eigen::Matrix<double, 2, AdjacencyElementTrait::kAllNodeNumber> shifted_node_coordinate =
            this->node_coordinate_(i).template cast<double>().colwise() - origin;
        for (Isize j = 0; j < AdjacencyElementTrait::kQuadratureNumber; j++) {
          const Eigen::Vector<double, 2> partial_xi =
              shifted_node_coordinate * this->nodal_gradient_basis_function_double_.row(j).transpose();
          const Eigen::Vector<double, 2> normal_double{partial_xi(1), -partial_xi(0)};
          this->normal_vector_(i).col(j) = normal_double.normalized().template cast<Real>();
        }
      } else if constexpr (Is2dElement<AdjacencyElementTrait>) {
        const Eigen::Vector<double, 3> origin = this->node_coordinate_(i).col(0).template cast<double>();
        const Eigen::Matrix<double, 3, AdjacencyElementTrait::kAllNodeNumber> shifted_node_coordinate =
            this->node_coordinate_(i).template cast<double>().colwise() - origin;
        for (Isize j = 0; j < AdjacencyElementTrait::kQuadratureNumber; j++) {
          const Eigen::Vector<double, 3> partial_xi =
              shifted_node_coordinate * this->nodal_gradient_basis_function_double_.row(j).transpose();
          const Eigen::Vector<double, 3> partial_eta =
              shifted_node_coordinate *
              this->nodal_gradient_basis_function_double_.row(AdjacencyElementTrait::kQuadratureNumber + j).transpose();
          this->normal_vector_(i).col(j) = partial_xi.cross(partial_eta).normalized().template cast<Real>();
        }
      }
    }
  });
  if (this->rotate_number_ > 0) {
    tbb::parallel_for(tbb::blocked_range<Isize>(0, this->rotate_number_),
                      [&](const tbb::blocked_range<Isize>& range) -> void {
                        for (Isize i = range.begin(); i != range.end(); i++) {
                          this->normal_vector_initial_(i) = this->normal_vector_(this->getRotateElementIndex(i));
                        }
                      });
  }
}

template <typename AdjacencyElementTrait>
inline void AdjacencyElementMesh<AdjacencyElementTrait>::rotateAdjacencyElementGeometry(
    const Eigen::Vector<Real, AdjacencyElementTrait::kDimension + 1>& rotation_center,
    const Eigen::Matrix<Real, AdjacencyElementTrait::kDimension + 1, AdjacencyElementTrait::kDimension + 1>&
        rotation_matrix) {
  if (this->rotate_number_ == 0) {
    return;
  }
  tbb::parallel_for(
      tbb::blocked_range<Isize>(0, this->rotate_number_), [&](const tbb::blocked_range<Isize>& range) -> void {
        for (Isize i = range.begin(); i != range.end(); i++) {
          const Isize element_index = this->getRotateElementIndex(i);
          this->quadrature_node_coordinate_(element_index).noalias() =
              (rotation_matrix * (this->quadrature_node_coordinate_initial_(i).colwise() - rotation_center)).colwise() +
              rotation_center;
          this->normal_vector_(element_index).noalias() = rotation_matrix * this->normal_vector_initial_(i);
        }
      });
}

#ifdef SUBROSA_DG_GPU
template <typename AdjacencyElementTrait>
inline void AdjacencyElementMeshDevice<AdjacencyElementTrait>::rotateAdjacencyElementGeometry(
    const Device::Vector<Real, AdjacencyElementTrait::kDimension + 1>& rotation_center,
    const Device::Matrix<Real, AdjacencyElementTrait::kDimension + 1, AdjacencyElementTrait::kDimension + 1>&
        rotation_matrix) {
  if (this->rotate_number_ == 0) {
    return;
  }
  using WorkGroup = Device::AdjacencyWorkGroup<AdjacencyElementTrait::kQuadratureNumber>;
  constexpr Isize kSpaceDimension = AdjacencyElementTrait::kDimension + 1;
  const Isize rotate_number = this->rotate_number_;
  const AdjacencyRotateIndexViewDevice rotate_index_view = this->rotateIndexView();
  const Device::DenseVectorView<const Real, kSpaceDimension> rotation_center_view = rotation_center.view();
  const Device::DenseMatrixView<const Real, kSpaceDimension, kSpaceDimension> rotation_matrix_view =
      rotation_matrix.view();
  const Device::ArrayView<const Real, kSpaceDimension, AdjacencyElementTrait::kQuadratureNumber>
      quadrature_node_coordinate_initial_array = this->quadrature_node_coordinate_initial_.view();
  const Device::ArrayView<Real, kSpaceDimension, AdjacencyElementTrait::kQuadratureNumber>
      quadrature_node_coordinate_array = this->quadrature_node_coordinate_.view();
  const Device::ArrayView<const Real, kSpaceDimension, AdjacencyElementTrait::kQuadratureNumber>
      normal_vector_initial_array = this->normal_vector_initial_.view();
  const Device::ArrayView<Real, kSpaceDimension, AdjacencyElementTrait::kQuadratureNumber> normal_vector_array =
      this->normal_vector_.view();
  queue.submit([&](sycl::handler& cgh) -> void {
    cgh.parallel_for(WorkGroup::getNdRange(rotate_number), [=](sycl::nd_item<1> index) -> void {
      const typename WorkGroup::WorkItem work_item{index, rotate_number};
      const Isize j = work_item.local_thread_;
      if (!work_item.isValid() || j >= AdjacencyElementTrait::kQuadratureNumber) {
        return;
      }
      const Isize rotate_index = work_item.element_index_;
      const Isize element_index = rotate_index_view.getRotateElementIndex(rotate_index);
      Device::StaticVector<Real, kSpaceDimension> center;
      Device::StaticMatrix<Real, kSpaceDimension, kSpaceDimension> rotation;
      for (Isize m = 0; m < kSpaceDimension; m++) {
        center(m) = rotation_center_view(m);
        for (Isize n = 0; n < kSpaceDimension; n++) {
          rotation(m, n) = rotation_matrix_view(m, n);
        }
      }
      const Device::MatrixView<const Real, kSpaceDimension, AdjacencyElementTrait::kQuadratureNumber>
          quadrature_node_coordinate_initial = quadrature_node_coordinate_initial_array.view(rotate_index);
      const Device::MatrixView<Real, kSpaceDimension, AdjacencyElementTrait::kQuadratureNumber>
          quadrature_node_coordinate = quadrature_node_coordinate_array.view(element_index);
      const Device::MatrixView<const Real, kSpaceDimension, AdjacencyElementTrait::kQuadratureNumber>
          normal_vector_initial = normal_vector_initial_array.view(rotate_index);
      const Device::MatrixView<Real, kSpaceDimension, AdjacencyElementTrait::kQuadratureNumber> normal_vector =
          normal_vector_array.view(element_index);
      Device::StaticVector<Real, kSpaceDimension> initial_offset;
      Device::StaticVector<Real, kSpaceDimension> initial_normal;
      for (Isize n = 0; n < kSpaceDimension; n++) {
        initial_offset(n) = quadrature_node_coordinate_initial(n, j) - center(n);
        initial_normal(n) = normal_vector_initial(n, j);
      }
      for (Isize m = 0; m < kSpaceDimension; m++) {
        Real rotated_coordinate = center(m);
        Real rotated_normal = 0.0_r;
        for (Isize n = 0; n < kSpaceDimension; n++) {
          rotated_coordinate += rotation(m, n) * initial_offset(n);
          rotated_normal += rotation(m, n) * initial_normal(n);
        }
        quadrature_node_coordinate(m, j) = rotated_coordinate;
        normal_vector(m, j) = rotated_normal;
      }
    });
  });
}
#endif  // SUBROSA_DG_GPU

template <typename SimulationControl>
inline void Mesh<SimulationControl>::computeVolumeElementAdjacencyNormalVector() {
  template for ([[maybe_unused]] const auto element_tag : ActiveVolumeElementTuple<SimulationControl>{}) {
    using VolumeElementTrait = decltype(element_tag)::type;
    VolumeElementMesh<VolumeElementTrait>& volume_mesh = this->*getVolumeElement<VolumeElementTrait>();
    volume_mesh.adjacency_normal_vector_.resize(volume_mesh.number_);
    volume_mesh.adjacency_normal_vector_initial_.resize(volume_mesh.rotate_number_);
  }
  template for ([[maybe_unused]] const auto element_tag : ActiveAdjacencyElementTuple<SimulationControl>{}) {
    using AdjacencyElementTrait = decltype(element_tag)::type;
    const AdjacencyElementMesh<AdjacencyElementTrait>& adjacency_mesh =
        this->*getAdjacencyElement<AdjacencyElementTrait>();
    constexpr int kDim = AdjacencyElementTrait::kDimension + 1;
    constexpr int kFaceQuadratureNumber = AdjacencyElementTrait::kQuadratureNumber;
    for (Isize i = 0; i < adjacency_mesh.number_; i++) {
      const Eigen::Matrix<Real, kDim, kFaceQuadratureNumber>& normal_matrix = adjacency_mesh.normal_vector_(i);
      const AdjacencyParent& left_parent = adjacency_mesh.left_parent_(i);
      dispatchAdjacencyParentVolumeElement<AdjacencyElementTrait, SimulationControl>(
          left_parent.gmsh_type_, [&]<typename VolumeElementTrait>() -> void {
            VolumeElementMesh<VolumeElementTrait>& volume_mesh = this->*getVolumeElement<VolumeElementTrait>();
            const Isize quadrature_offset =
                VolumeElementTrait::kAdjacencyQuadratureSequence[static_cast<Usize>(left_parent.adjacency_sequence_)];
            volume_mesh.adjacency_normal_vector_(left_parent.index_)
                .template middleCols<kFaceQuadratureNumber>(quadrature_offset) = normal_matrix;
          });
      if (i < adjacency_mesh.interior_number_) {
        const AdjacencyParent& right_parent = adjacency_mesh.right_parent_(i);
        const Isize right_rotation =
            AdjacencyElementTrait::kRotationNumber > 1 ? adjacency_mesh.adjacency_right_rotation_(i) : 0;
        const std::array<int, kFaceQuadratureNumber>& right_quadrature_sequence =
            AdjacencyElementTrait::kRightQuadratureSequence[static_cast<Usize>(right_rotation)];
        dispatchAdjacencyParentVolumeElement<AdjacencyElementTrait, SimulationControl>(
            right_parent.gmsh_type_, [&]<typename VolumeElementTrait>() -> void {
              VolumeElementMesh<VolumeElementTrait>& volume_mesh = this->*getVolumeElement<VolumeElementTrait>();
              const Isize quadrature_offset = VolumeElementTrait::kAdjacencyQuadratureSequence[static_cast<Usize>(
                  right_parent.adjacency_sequence_)];
              for (Isize j = 0; j < kFaceQuadratureNumber; j++) {
                const Isize right_quadrature = static_cast<Isize>(right_quadrature_sequence[static_cast<Usize>(j)]);
                volume_mesh.adjacency_normal_vector_(right_parent.index_).col(quadrature_offset + right_quadrature) =
                    -normal_matrix.col(j);
              }
            });
      }
    }
  }
  template for ([[maybe_unused]] const auto element_tag : ActiveVolumeElementTuple<SimulationControl>{}) {
    using VolumeElementTrait = decltype(element_tag)::type;
    VolumeElementMesh<VolumeElementTrait>& volume_mesh = this->*getVolumeElement<VolumeElementTrait>();
    for (Isize i = 0; i < volume_mesh.rotate_number_; i++) {
      volume_mesh.adjacency_normal_vector_initial_(i) =
          volume_mesh.adjacency_normal_vector_(i + volume_mesh.static_number_);
    }
  }
}

template <typename SimulationControl>
inline void Mesh<SimulationControl>::computeVolumeElementBR2FaceMultiplier() {
  constexpr int kMaxAdjacencyNumber = getMaxVolumeElementAdjacencyNumber<SimulationControl>();
  bool has_variable_multiplier_type = false;
  template for ([[maybe_unused]] const auto element_tag : ActiveVolumeElementTuple<SimulationControl>{}) {
    using VolumeElementTrait = decltype(element_tag)::type;
    if constexpr (VolumeElementTrait::kAdjacencyNumber < kMaxAdjacencyNumber) {
      VolumeElementMesh<VolumeElementTrait>& volume_mesh = this->*getVolumeElement<VolumeElementTrait>();
      volume_mesh.br2_face_multiplier_.resize(volume_mesh.number_);
      for (Isize i = 0; i < volume_mesh.number_; i++) {
        volume_mesh.br2_face_multiplier_(i).setConstant(
            static_cast<std::uint8_t>(VolumeElementTrait::kAdjacencyNumber));
      }
      has_variable_multiplier_type = true;
    }
  }
  if (!has_variable_multiplier_type) {
    return;
  }
  template for ([[maybe_unused]] const auto element_tag : ActiveAdjacencyElementTuple<SimulationControl>{}) {
    using AdjacencyElementTrait = decltype(element_tag)::type;
    const AdjacencyElementMesh<AdjacencyElementTrait>& adjacency_mesh =
        this->*getAdjacencyElement<AdjacencyElementTrait>();
    for (Isize i = 0; i < adjacency_mesh.interior_number_; i++) {
      const AdjacencyParent& left_parent = adjacency_mesh.left_parent_(i);
      const AdjacencyParent& right_parent = adjacency_mesh.right_parent_(i);
      const int left_face_number = dispatchAdjacencyParentVolumeElement<AdjacencyElementTrait, SimulationControl>(
          left_parent.gmsh_type_,
          []<typename VolumeElementTrait>() -> int { return VolumeElementTrait::kAdjacencyNumber; });
      const int right_face_number = dispatchAdjacencyParentVolumeElement<AdjacencyElementTrait, SimulationControl>(
          right_parent.gmsh_type_,
          []<typename VolumeElementTrait>() -> int { return VolumeElementTrait::kAdjacencyNumber; });
      const std::uint8_t face_multiplier = static_cast<std::uint8_t>(std::max(left_face_number, right_face_number));
      dispatchAdjacencyParentVolumeElement<AdjacencyElementTrait, SimulationControl>(
          left_parent.gmsh_type_, [&]<typename VolumeElementTrait>() -> void {
            if constexpr (VolumeElementTrait::kAdjacencyNumber < kMaxAdjacencyNumber) {
              VolumeElementMesh<VolumeElementTrait>& volume_mesh = this->*getVolumeElement<VolumeElementTrait>();
              volume_mesh.br2_face_multiplier_(left_parent.index_)(left_parent.adjacency_sequence_) = face_multiplier;
            }
          });
      dispatchAdjacencyParentVolumeElement<AdjacencyElementTrait, SimulationControl>(
          right_parent.gmsh_type_, [&]<typename VolumeElementTrait>() -> void {
            if constexpr (VolumeElementTrait::kAdjacencyNumber < kMaxAdjacencyNumber) {
              VolumeElementMesh<VolumeElementTrait>& volume_mesh = this->*getVolumeElement<VolumeElementTrait>();
              volume_mesh.br2_face_multiplier_(right_parent.index_)(right_parent.adjacency_sequence_) = face_multiplier;
            }
          });
    }
    const Isize interface_start = adjacency_mesh.interior_number_ + adjacency_mesh.boundary_number_;
    for (Isize i = interface_start; i < adjacency_mesh.number_; i++) {
      const AdjacencyParent& left_parent = adjacency_mesh.left_parent_(i);
      dispatchAdjacencyParentVolumeElement<AdjacencyElementTrait, SimulationControl>(
          left_parent.gmsh_type_, [&]<typename VolumeElementTrait>() -> void {
            if constexpr (VolumeElementTrait::kAdjacencyNumber < kMaxAdjacencyNumber) {
              VolumeElementMesh<VolumeElementTrait>& volume_mesh = this->*getVolumeElement<VolumeElementTrait>();
              volume_mesh.br2_face_multiplier_(left_parent.index_)(left_parent.adjacency_sequence_) =
                  static_cast<std::uint8_t>(kMaxAdjacencyNumber);
            }
          });
    }
  }
}

}  // namespace SubrosaDG

#endif  // SUBROSA_DG_GEOMETRY_CPP_

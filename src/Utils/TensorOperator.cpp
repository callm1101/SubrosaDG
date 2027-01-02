/**
 * @file TensorOperator.cpp
 * @brief The header file of SubrosaDG tensor operator.
 *
 * @author Yufei.Liu, Calm.Liu@outlook.com
 * @date 2026-12-25
 *
 * @version 0.1.0
 * @copyright Copyright (c) 2022 - 2027 by SubrosaDG developers. All rights reserved.
 * SubrosaDG is free software and is distributed under the MIT license.
 */

#ifndef SUBROSA_DG_TENSOR_OPERATOR_CPP_
#define SUBROSA_DG_TENSOR_OPERATOR_CPP_

#include <Eigen/Core>
#include <algorithm>
#include <array>
#include <concepts>

#ifdef SUBROSA_DG_GPU
#include <sycl/sycl.hpp>

#include "Utils/MatrixDevice.cpp"
#include "Utils/WorkGroup.cpp"
#endif  // SUBROSA_DG_GPU

#include "Utils/BasicDataType.cpp"
#include "Utils/Concept.cpp"
#include "Utils/Enum.cpp"

namespace SubrosaDG {

struct TensorContractionShape {
  int input_size_;
  int output_columns_;
  Isize inner_rows_;
  Isize outer_count_;
};

template <typename VolumeElementTrait>
  requires IsFactorizedElement<VolumeElementTrait>
struct FactorizedOperatorBase {
  // Reorder Gmsh-ordered nodal values into lexicographic tensor (i + n1 * j [+ n1^2 * k]) or semi-tensor
  // (tri + n_tri * k) node order.
  template <typename Scalar, int Rows>
  static void gatherGmshToFactorized(
      const Eigen::Matrix<Scalar, Rows, VolumeElementTrait::kBasisFunctionNumber>& gmsh_values,
      Eigen::Matrix<Scalar, Rows, VolumeElementTrait::kBasisFunctionNumber>& factorized_values) {
    for (Isize factorized_node = 0; factorized_node < VolumeElementTrait::kBasisFunctionNumber; factorized_node++) {
      const Isize gmsh_node =
          static_cast<Isize>(VolumeElementTrait::kTensorToGmshNodeIndex[static_cast<Usize>(factorized_node)]);
      factorized_values.col(factorized_node) = gmsh_values.col(gmsh_node);
    }
  }

  template <typename Scalar, int Rows>
  static void scatterFactorizedToGmsh(
      const Eigen::Matrix<Scalar, Rows, VolumeElementTrait::kBasisFunctionNumber>& factorized_values,
      Eigen::Matrix<Scalar, Rows, VolumeElementTrait::kBasisFunctionNumber>& gmsh_values) {
    for (Isize factorized_node = 0; factorized_node < VolumeElementTrait::kBasisFunctionNumber; factorized_node++) {
      const Isize gmsh_node =
          static_cast<Isize>(VolumeElementTrait::kTensorToGmshNodeIndex[static_cast<Usize>(factorized_node)]);
      gmsh_values.col(gmsh_node) = factorized_values.col(factorized_node);
    }
  }

  // Contract one mode of a column-major (Rows x Extent0 x Extent1 x Extent2) array by operator_matrix
  // (OutputSize x InputSize) along Axis in {0, 1, 2}; two-mode semi-tensor arrays use Extent2 = 1. Because Rows is
  // innermost, every mode contraction maps to kShape.outer_count_ contiguous Eigen matrix products of shape
  // (kShape.inner_rows_ x InputSize) * operator_matrix.transpose().
  template <int Axis, int Extent0, int Extent1, int Extent2 = 1, bool Accumulate = false, typename Scalar, int Rows,
            int OutputColumns, typename MatrixDerived>
  static void contractAxis(const Eigen::Matrix<Scalar, Rows, Extent0 * Extent1 * Extent2>& input,
                           const Eigen::MatrixBase<MatrixDerived>& operator_matrix,
                           Eigen::Matrix<Scalar, Rows, OutputColumns>& output) {
    constexpr TensorContractionShape kShape = []() consteval -> TensorContractionShape {
      if constexpr (Axis == 0) {
        return {.input_size_ = Extent0,
                .output_columns_ = MatrixDerived::RowsAtCompileTime * Extent1 * Extent2,
                .inner_rows_ = Rows,
                .outer_count_ = Extent1 * Extent2};
      } else if constexpr (Axis == 1) {
        return {.input_size_ = Extent1,
                .output_columns_ = Extent0 * MatrixDerived::RowsAtCompileTime * Extent2,
                .inner_rows_ = Rows * Extent0,
                .outer_count_ = Extent2};
      } else if constexpr (Axis == 2) {
        return {.input_size_ = Extent2,
                .output_columns_ = Extent0 * Extent1 * MatrixDerived::RowsAtCompileTime,
                .inner_rows_ = Rows * Extent0 * Extent1,
                .outer_count_ = 1};
      } else {
        static_assert(false, "Unsupported contraction axis.");
      }
    }();
    static_assert(std::same_as<typename MatrixDerived::Scalar, Scalar>,
                  "contractAxis operator scalar type must match input scalar type.");
    static_assert(MatrixDerived::ColsAtCompileTime == kShape.input_size_ && OutputColumns == kShape.output_columns_,
                  "contractAxis dimensions must match contracted shape.");
    for (Isize outer = 0; outer < kShape.outer_count_; outer++) {
      const Eigen::Map<const Eigen::Matrix<Scalar, kShape.inner_rows_, MatrixDerived::ColsAtCompileTime>> source(
          input.data() + outer * kShape.inner_rows_ * MatrixDerived::ColsAtCompileTime);
      Eigen::Map<Eigen::Matrix<Scalar, kShape.inner_rows_, MatrixDerived::RowsAtCompileTime>> destination(
          output.data() + outer * kShape.inner_rows_ * MatrixDerived::RowsAtCompileTime);
      if constexpr (Accumulate) {
        destination.noalias() += source * operator_matrix.transpose();
      } else {
        destination.noalias() = source * operator_matrix.transpose();
      }
    }
  }
};

template <typename VolumeElementTrait>
struct TensorOperator;

template <typename VolumeElementTrait>
  requires IsTensorProductElement<VolumeElementTrait>
struct TensorOperator<VolumeElementTrait> : FactorizedOperatorBase<VolumeElementTrait> {
  using FactorizedOperatorBase<VolumeElementTrait>::gatherGmshToFactorized;
  using FactorizedOperatorBase<VolumeElementTrait>::scatterFactorizedToGmsh;
  using FactorizedOperatorBase<VolumeElementTrait>::contractAxis;

  template <typename Scalar, int Rows>
  static void evaluateFromTensor(
      const Eigen::Matrix<Scalar, Rows, VolumeElementTrait::kBasisFunctionNumber>& tensor_values,
      const Eigen::Matrix<Scalar, VolumeElementTrait::kQuadratureNumber1d, VolumeElementTrait::kNodeNumber1d>& basis_1d,
      Eigen::Matrix<Scalar, Rows, VolumeElementTrait::kQuadratureNumber>& quadrature_values) {
    if constexpr (VolumeElementTrait::kDimension == 2) {
      Eigen::Matrix<Scalar, Rows, VolumeElementTrait::kNodeNumber1d * VolumeElementTrait::kQuadratureNumber1d> stage_1;
      FactorizedOperatorBase<VolumeElementTrait>::template contractAxis<1, VolumeElementTrait::kNodeNumber1d,
                                                                        VolumeElementTrait::kNodeNumber1d, 1>(
          tensor_values, basis_1d, stage_1);
      FactorizedOperatorBase<VolumeElementTrait>::template contractAxis<0, VolumeElementTrait::kNodeNumber1d,
                                                                        VolumeElementTrait::kQuadratureNumber1d, 1>(
          stage_1, basis_1d, quadrature_values);
    } else if constexpr (VolumeElementTrait::kDimension == 3) {
      Eigen::Matrix<Scalar, Rows,
                    VolumeElementTrait::kNodeNumber1d * VolumeElementTrait::kNodeNumber1d *
                        VolumeElementTrait::kQuadratureNumber1d>
          stage_1;
      Eigen::Matrix<Scalar, Rows,
                    VolumeElementTrait::kNodeNumber1d * VolumeElementTrait::kQuadratureNumber1d *
                        VolumeElementTrait::kQuadratureNumber1d>
          stage_2;
      FactorizedOperatorBase<VolumeElementTrait>::template contractAxis<
          2, VolumeElementTrait::kNodeNumber1d, VolumeElementTrait::kNodeNumber1d, VolumeElementTrait::kNodeNumber1d>(
          tensor_values, basis_1d, stage_1);
      FactorizedOperatorBase<VolumeElementTrait>::template contractAxis<1, VolumeElementTrait::kNodeNumber1d,
                                                                        VolumeElementTrait::kNodeNumber1d,
                                                                        VolumeElementTrait::kQuadratureNumber1d>(
          stage_1, basis_1d, stage_2);
      FactorizedOperatorBase<VolumeElementTrait>::template contractAxis<0, VolumeElementTrait::kNodeNumber1d,
                                                                        VolumeElementTrait::kQuadratureNumber1d,
                                                                        VolumeElementTrait::kQuadratureNumber1d>(
          stage_2, basis_1d, quadrature_values);
    }
  }

  template <typename Scalar, int Rows>
  static void evaluateFromGmsh(
      const Eigen::Matrix<Scalar, Rows, VolumeElementTrait::kBasisFunctionNumber>& gmsh_values,
      const Eigen::Matrix<Scalar, VolumeElementTrait::kQuadratureNumber1d, VolumeElementTrait::kNodeNumber1d>& basis_1d,
      Eigen::Matrix<Scalar, Rows, VolumeElementTrait::kQuadratureNumber>& quadrature_values) {
    Eigen::Matrix<Scalar, Rows, VolumeElementTrait::kBasisFunctionNumber> tensor_values;
    gatherGmshToFactorized(gmsh_values, tensor_values);
    evaluateFromTensor(tensor_values, basis_1d, quadrature_values);
  }

  template <typename Scalar, int Rows>
  static void evaluateReferenceGradientFromTensor(
      const Eigen::Matrix<Scalar, Rows, VolumeElementTrait::kBasisFunctionNumber>& tensor_values,
      const Eigen::Matrix<Scalar, VolumeElementTrait::kQuadratureNumber1d, VolumeElementTrait::kNodeNumber1d>& basis_1d,
      const Eigen::Matrix<Scalar, VolumeElementTrait::kQuadratureNumber1d, VolumeElementTrait::kNodeNumber1d>&
          gradient_basis_1d,
      std::array<Eigen::Matrix<Scalar, Rows, VolumeElementTrait::kQuadratureNumber>, VolumeElementTrait::kDimension>&
          reference_gradient) {
    if constexpr (VolumeElementTrait::kDimension == 2) {
      Eigen::Matrix<Scalar, Rows, VolumeElementTrait::kNodeNumber1d * VolumeElementTrait::kQuadratureNumber1d>
          stage_1_basis;
      Eigen::Matrix<Scalar, Rows, VolumeElementTrait::kNodeNumber1d * VolumeElementTrait::kQuadratureNumber1d>
          stage_1_gradient;
      FactorizedOperatorBase<VolumeElementTrait>::template contractAxis<1, VolumeElementTrait::kNodeNumber1d,
                                                                        VolumeElementTrait::kNodeNumber1d, 1>(
          tensor_values, basis_1d, stage_1_basis);
      FactorizedOperatorBase<VolumeElementTrait>::template contractAxis<1, VolumeElementTrait::kNodeNumber1d,
                                                                        VolumeElementTrait::kNodeNumber1d, 1>(
          tensor_values, gradient_basis_1d, stage_1_gradient);
      FactorizedOperatorBase<VolumeElementTrait>::template contractAxis<0, VolumeElementTrait::kNodeNumber1d,
                                                                        VolumeElementTrait::kQuadratureNumber1d, 1>(
          stage_1_basis, gradient_basis_1d, reference_gradient[0]);
      FactorizedOperatorBase<VolumeElementTrait>::template contractAxis<0, VolumeElementTrait::kNodeNumber1d,
                                                                        VolumeElementTrait::kQuadratureNumber1d, 1>(
          stage_1_gradient, basis_1d, reference_gradient[1]);
    } else if constexpr (VolumeElementTrait::kDimension == 3) {
      Eigen::Matrix<Scalar, Rows,
                    VolumeElementTrait::kNodeNumber1d * VolumeElementTrait::kNodeNumber1d *
                        VolumeElementTrait::kQuadratureNumber1d>
          stage_1_basis;
      Eigen::Matrix<Scalar, Rows,
                    VolumeElementTrait::kNodeNumber1d * VolumeElementTrait::kNodeNumber1d *
                        VolumeElementTrait::kQuadratureNumber1d>
          stage_1_gradient;
      FactorizedOperatorBase<VolumeElementTrait>::template contractAxis<
          2, VolumeElementTrait::kNodeNumber1d, VolumeElementTrait::kNodeNumber1d, VolumeElementTrait::kNodeNumber1d>(
          tensor_values, basis_1d, stage_1_basis);
      FactorizedOperatorBase<VolumeElementTrait>::template contractAxis<
          2, VolumeElementTrait::kNodeNumber1d, VolumeElementTrait::kNodeNumber1d, VolumeElementTrait::kNodeNumber1d>(
          tensor_values, gradient_basis_1d, stage_1_gradient);
      Eigen::Matrix<Scalar, Rows,
                    VolumeElementTrait::kNodeNumber1d * VolumeElementTrait::kQuadratureNumber1d *
                        VolumeElementTrait::kQuadratureNumber1d>
          stage_2_basis_basis;
      Eigen::Matrix<Scalar, Rows,
                    VolumeElementTrait::kNodeNumber1d * VolumeElementTrait::kQuadratureNumber1d *
                        VolumeElementTrait::kQuadratureNumber1d>
          stage_2_basis_gradient;
      Eigen::Matrix<Scalar, Rows,
                    VolumeElementTrait::kNodeNumber1d * VolumeElementTrait::kQuadratureNumber1d *
                        VolumeElementTrait::kQuadratureNumber1d>
          stage_2_gradient_basis;
      FactorizedOperatorBase<VolumeElementTrait>::template contractAxis<1, VolumeElementTrait::kNodeNumber1d,
                                                                        VolumeElementTrait::kNodeNumber1d,
                                                                        VolumeElementTrait::kQuadratureNumber1d>(
          stage_1_basis, basis_1d, stage_2_basis_basis);
      FactorizedOperatorBase<VolumeElementTrait>::template contractAxis<1, VolumeElementTrait::kNodeNumber1d,
                                                                        VolumeElementTrait::kNodeNumber1d,
                                                                        VolumeElementTrait::kQuadratureNumber1d>(
          stage_1_basis, gradient_basis_1d, stage_2_basis_gradient);
      FactorizedOperatorBase<VolumeElementTrait>::template contractAxis<1, VolumeElementTrait::kNodeNumber1d,
                                                                        VolumeElementTrait::kNodeNumber1d,
                                                                        VolumeElementTrait::kQuadratureNumber1d>(
          stage_1_gradient, basis_1d, stage_2_gradient_basis);
      FactorizedOperatorBase<VolumeElementTrait>::template contractAxis<0, VolumeElementTrait::kNodeNumber1d,
                                                                        VolumeElementTrait::kQuadratureNumber1d,
                                                                        VolumeElementTrait::kQuadratureNumber1d>(
          stage_2_basis_basis, gradient_basis_1d, reference_gradient[0]);
      FactorizedOperatorBase<VolumeElementTrait>::template contractAxis<0, VolumeElementTrait::kNodeNumber1d,
                                                                        VolumeElementTrait::kQuadratureNumber1d,
                                                                        VolumeElementTrait::kQuadratureNumber1d>(
          stage_2_basis_gradient, basis_1d, reference_gradient[1]);
      FactorizedOperatorBase<VolumeElementTrait>::template contractAxis<0, VolumeElementTrait::kNodeNumber1d,
                                                                        VolumeElementTrait::kQuadratureNumber1d,
                                                                        VolumeElementTrait::kQuadratureNumber1d>(
          stage_2_gradient_basis, basis_1d, reference_gradient[2]);
    }
  }

  template <typename Scalar, int Rows>
  static void evaluateReferenceGradientFromGmsh(
      const Eigen::Matrix<Scalar, Rows, VolumeElementTrait::kBasisFunctionNumber>& gmsh_values,
      const Eigen::Matrix<Scalar, VolumeElementTrait::kQuadratureNumber1d, VolumeElementTrait::kNodeNumber1d>& basis_1d,
      const Eigen::Matrix<Scalar, VolumeElementTrait::kQuadratureNumber1d, VolumeElementTrait::kNodeNumber1d>&
          gradient_basis_1d,
      std::array<Eigen::Matrix<Scalar, Rows, VolumeElementTrait::kQuadratureNumber>, VolumeElementTrait::kDimension>&
          reference_gradient) {
    Eigen::Matrix<Scalar, Rows, VolumeElementTrait::kBasisFunctionNumber> tensor_values;
    gatherGmshToFactorized(gmsh_values, tensor_values);
    evaluateReferenceGradientFromTensor(tensor_values, basis_1d, gradient_basis_1d, reference_gradient);
  }

  template <typename Scalar, int Rows>
  static void projectValueToTensor(
      const Eigen::Matrix<Scalar, Rows, VolumeElementTrait::kQuadratureNumber>& quadrature_values,
      const Eigen::Matrix<Scalar, VolumeElementTrait::kQuadratureNumber1d, VolumeElementTrait::kNodeNumber1d>& basis_1d,
      Eigen::Matrix<Scalar, Rows, VolumeElementTrait::kBasisFunctionNumber>& tensor_residual) {
    if constexpr (VolumeElementTrait::kDimension == 2) {
      Eigen::Matrix<Scalar, Rows, VolumeElementTrait::kNodeNumber1d * VolumeElementTrait::kQuadratureNumber1d> stage_1;
      FactorizedOperatorBase<VolumeElementTrait>::template contractAxis<0, VolumeElementTrait::kQuadratureNumber1d,
                                                                        VolumeElementTrait::kQuadratureNumber1d, 1>(
          quadrature_values, basis_1d.transpose(), stage_1);
      FactorizedOperatorBase<VolumeElementTrait>::template contractAxis<1, VolumeElementTrait::kNodeNumber1d,
                                                                        VolumeElementTrait::kQuadratureNumber1d, 1>(
          stage_1, basis_1d.transpose(), tensor_residual);
    } else if constexpr (VolumeElementTrait::kDimension == 3) {
      Eigen::Matrix<Scalar, Rows,
                    VolumeElementTrait::kNodeNumber1d * VolumeElementTrait::kQuadratureNumber1d *
                        VolumeElementTrait::kQuadratureNumber1d>
          stage_1;
      Eigen::Matrix<Scalar, Rows,
                    VolumeElementTrait::kNodeNumber1d * VolumeElementTrait::kNodeNumber1d *
                        VolumeElementTrait::kQuadratureNumber1d>
          stage_2;
      FactorizedOperatorBase<VolumeElementTrait>::template contractAxis<0, VolumeElementTrait::kQuadratureNumber1d,
                                                                        VolumeElementTrait::kQuadratureNumber1d,
                                                                        VolumeElementTrait::kQuadratureNumber1d>(
          quadrature_values, basis_1d.transpose(), stage_1);
      FactorizedOperatorBase<VolumeElementTrait>::template contractAxis<1, VolumeElementTrait::kNodeNumber1d,
                                                                        VolumeElementTrait::kQuadratureNumber1d,
                                                                        VolumeElementTrait::kQuadratureNumber1d>(
          stage_1, basis_1d.transpose(), stage_2);
      FactorizedOperatorBase<VolumeElementTrait>::template contractAxis<2, VolumeElementTrait::kNodeNumber1d,
                                                                        VolumeElementTrait::kNodeNumber1d,
                                                                        VolumeElementTrait::kQuadratureNumber1d>(
          stage_2, basis_1d.transpose(), tensor_residual);
    }
  }

  template <typename Scalar, int Rows>
  static void projectValueToGmsh(
      const Eigen::Matrix<Scalar, Rows, VolumeElementTrait::kQuadratureNumber>& quadrature_values,
      const Eigen::Matrix<Scalar, VolumeElementTrait::kQuadratureNumber1d, VolumeElementTrait::kNodeNumber1d>& basis_1d,
      Eigen::Matrix<Scalar, Rows, VolumeElementTrait::kBasisFunctionNumber>& gmsh_residual) {
    Eigen::Matrix<Scalar, Rows, VolumeElementTrait::kBasisFunctionNumber> tensor_residual;
    projectValueToTensor(quadrature_values, basis_1d, tensor_residual);
    scatterFactorizedToGmsh(tensor_residual, gmsh_residual);
  }

  template <typename Scalar, int Rows, int Axis0Columns>
  static void finishProjectFluxToTensor(
      const Eigen::Matrix<Scalar, Rows, Axis0Columns>& axis_x,
      const std::array<Eigen::Matrix<Scalar, Rows, VolumeElementTrait::kQuadratureNumber>,
                       VolumeElementTrait::kDimension>& flux_quadrature,
      const Eigen::Matrix<Scalar, VolumeElementTrait::kQuadratureNumber1d, VolumeElementTrait::kNodeNumber1d>& basis_1d,
      const Eigen::Matrix<Scalar, VolumeElementTrait::kQuadratureNumber1d, VolumeElementTrait::kNodeNumber1d>&
          gradient_basis_1d,
      Eigen::Matrix<Scalar, Rows, VolumeElementTrait::kBasisFunctionNumber>& tensor_residual) {
    if constexpr (VolumeElementTrait::kDimension == 2) {
      Eigen::Matrix<Scalar, Rows, VolumeElementTrait::kNodeNumber1d * VolumeElementTrait::kQuadratureNumber1d> axis_y;
      FactorizedOperatorBase<VolumeElementTrait>::template contractAxis<0, VolumeElementTrait::kQuadratureNumber1d,
                                                                        VolumeElementTrait::kQuadratureNumber1d, 1>(
          flux_quadrature[1], basis_1d.transpose(), axis_y);
      FactorizedOperatorBase<VolumeElementTrait>::template contractAxis<1, VolumeElementTrait::kNodeNumber1d,
                                                                        VolumeElementTrait::kQuadratureNumber1d, 1>(
          axis_x, basis_1d.transpose(), tensor_residual);
      FactorizedOperatorBase<VolumeElementTrait>::template contractAxis<
          1, VolumeElementTrait::kNodeNumber1d, VolumeElementTrait::kQuadratureNumber1d, 1, true>(
          axis_y, gradient_basis_1d.transpose(), tensor_residual);
    } else if constexpr (VolumeElementTrait::kDimension == 3) {
      Eigen::Matrix<Scalar, Rows,
                    VolumeElementTrait::kNodeNumber1d * VolumeElementTrait::kQuadratureNumber1d *
                        VolumeElementTrait::kQuadratureNumber1d>
          axis_y;
      Eigen::Matrix<Scalar, Rows,
                    VolumeElementTrait::kNodeNumber1d * VolumeElementTrait::kQuadratureNumber1d *
                        VolumeElementTrait::kQuadratureNumber1d>
          axis_z;
      FactorizedOperatorBase<VolumeElementTrait>::template contractAxis<0, VolumeElementTrait::kQuadratureNumber1d,
                                                                        VolumeElementTrait::kQuadratureNumber1d,
                                                                        VolumeElementTrait::kQuadratureNumber1d>(
          flux_quadrature[1], basis_1d.transpose(), axis_y);
      FactorizedOperatorBase<VolumeElementTrait>::template contractAxis<0, VolumeElementTrait::kQuadratureNumber1d,
                                                                        VolumeElementTrait::kQuadratureNumber1d,
                                                                        VolumeElementTrait::kQuadratureNumber1d>(
          flux_quadrature[2], basis_1d.transpose(), axis_z);
      Eigen::Matrix<Scalar, Rows,
                    VolumeElementTrait::kNodeNumber1d * VolumeElementTrait::kNodeNumber1d *
                        VolumeElementTrait::kQuadratureNumber1d>
          plane_xy;
      Eigen::Matrix<Scalar, Rows,
                    VolumeElementTrait::kNodeNumber1d * VolumeElementTrait::kNodeNumber1d *
                        VolumeElementTrait::kQuadratureNumber1d>
          plane_z;
      FactorizedOperatorBase<VolumeElementTrait>::template contractAxis<1, VolumeElementTrait::kNodeNumber1d,
                                                                        VolumeElementTrait::kQuadratureNumber1d,
                                                                        VolumeElementTrait::kQuadratureNumber1d>(
          axis_x, basis_1d.transpose(), plane_xy);
      FactorizedOperatorBase<VolumeElementTrait>::template contractAxis<1, VolumeElementTrait::kNodeNumber1d,
                                                                        VolumeElementTrait::kQuadratureNumber1d,
                                                                        VolumeElementTrait::kQuadratureNumber1d, true>(
          axis_y, gradient_basis_1d.transpose(), plane_xy);
      FactorizedOperatorBase<VolumeElementTrait>::template contractAxis<1, VolumeElementTrait::kNodeNumber1d,
                                                                        VolumeElementTrait::kQuadratureNumber1d,
                                                                        VolumeElementTrait::kQuadratureNumber1d>(
          axis_z, basis_1d.transpose(), plane_z);
      FactorizedOperatorBase<VolumeElementTrait>::template contractAxis<2, VolumeElementTrait::kNodeNumber1d,
                                                                        VolumeElementTrait::kNodeNumber1d,
                                                                        VolumeElementTrait::kQuadratureNumber1d>(
          plane_xy, basis_1d.transpose(), tensor_residual);
      FactorizedOperatorBase<VolumeElementTrait>::template contractAxis<2, VolumeElementTrait::kNodeNumber1d,
                                                                        VolumeElementTrait::kNodeNumber1d,
                                                                        VolumeElementTrait::kQuadratureNumber1d, true>(
          plane_z, gradient_basis_1d.transpose(), tensor_residual);
    }
  }

  // Project reference-frame fluxes to tensor-ordered nodes.
  template <typename Scalar, int Rows>
  static void projectFluxToTensor(
      const std::array<Eigen::Matrix<Scalar, Rows, VolumeElementTrait::kQuadratureNumber>,
                       VolumeElementTrait::kDimension>& flux_quadrature,
      const Eigen::Matrix<Scalar, VolumeElementTrait::kQuadratureNumber1d, VolumeElementTrait::kNodeNumber1d>& basis_1d,
      const Eigen::Matrix<Scalar, VolumeElementTrait::kQuadratureNumber1d, VolumeElementTrait::kNodeNumber1d>&
          gradient_basis_1d,
      Eigen::Matrix<Scalar, Rows, VolumeElementTrait::kBasisFunctionNumber>& tensor_residual) {
    constexpr int kAxis2Extent{(VolumeElementTrait::kDimension == 3) ? VolumeElementTrait::kQuadratureNumber1d : 1};
    constexpr int kAxis0Columns{VolumeElementTrait::kNodeNumber1d * VolumeElementTrait::kQuadratureNumber1d *
                                kAxis2Extent};
    Eigen::Matrix<Scalar, Rows, kAxis0Columns> axis_x;
    FactorizedOperatorBase<VolumeElementTrait>::template contractAxis<
        0, VolumeElementTrait::kQuadratureNumber1d, VolumeElementTrait::kQuadratureNumber1d, kAxis2Extent>(
        flux_quadrature[0], gradient_basis_1d.transpose(), axis_x);
    finishProjectFluxToTensor(axis_x, flux_quadrature, basis_1d, gradient_basis_1d, tensor_residual);
  }

  // Project reference-frame fluxes with a volume source term folded into the first axis contraction.
  template <typename Scalar, int Rows>
  static void projectFluxToTensor(
      const std::array<Eigen::Matrix<Scalar, Rows, VolumeElementTrait::kQuadratureNumber>,
                       VolumeElementTrait::kDimension>& flux_quadrature,
      const Eigen::Matrix<Scalar, VolumeElementTrait::kQuadratureNumber1d, VolumeElementTrait::kNodeNumber1d>& basis_1d,
      const Eigen::Matrix<Scalar, VolumeElementTrait::kQuadratureNumber1d, VolumeElementTrait::kNodeNumber1d>&
          gradient_basis_1d,
      Eigen::Matrix<Scalar, Rows, VolumeElementTrait::kBasisFunctionNumber>& tensor_residual,
      const Eigen::Matrix<Scalar, Rows, VolumeElementTrait::kQuadratureNumber>& source_quadrature) {
    constexpr int kAxis2Extent{(VolumeElementTrait::kDimension == 3) ? VolumeElementTrait::kQuadratureNumber1d : 1};
    constexpr int kAxis0Columns{VolumeElementTrait::kNodeNumber1d * VolumeElementTrait::kQuadratureNumber1d *
                                kAxis2Extent};
    Eigen::Matrix<Scalar, Rows, kAxis0Columns> axis_x;
    FactorizedOperatorBase<VolumeElementTrait>::template contractAxis<
        0, VolumeElementTrait::kQuadratureNumber1d, VolumeElementTrait::kQuadratureNumber1d, kAxis2Extent>(
        flux_quadrature[0], gradient_basis_1d.transpose(), axis_x);
    FactorizedOperatorBase<VolumeElementTrait>::template contractAxis<
        0, VolumeElementTrait::kQuadratureNumber1d, VolumeElementTrait::kQuadratureNumber1d, kAxis2Extent, true>(
        source_quadrature, basis_1d.transpose(), axis_x);
    finishProjectFluxToTensor(axis_x, flux_quadrature, basis_1d, gradient_basis_1d, tensor_residual);
  }

  template <typename Scalar, int Rows>
  static void projectFluxToGmsh(
      const std::array<Eigen::Matrix<Scalar, Rows, VolumeElementTrait::kQuadratureNumber>,
                       VolumeElementTrait::kDimension>& flux_quadrature,
      const Eigen::Matrix<Scalar, VolumeElementTrait::kQuadratureNumber1d, VolumeElementTrait::kNodeNumber1d>& basis_1d,
      const Eigen::Matrix<Scalar, VolumeElementTrait::kQuadratureNumber1d, VolumeElementTrait::kNodeNumber1d>&
          gradient_basis_1d,
      Eigen::Matrix<Scalar, Rows, VolumeElementTrait::kBasisFunctionNumber>& gmsh_residual) {
    Eigen::Matrix<Scalar, Rows, VolumeElementTrait::kBasisFunctionNumber> tensor_residual;
    projectFluxToTensor(flux_quadrature, basis_1d, gradient_basis_1d, tensor_residual);
    scatterFactorizedToGmsh(tensor_residual, gmsh_residual);
  }

  template <typename Scalar, int Rows>
  static void projectFluxToGmsh(
      const std::array<Eigen::Matrix<Scalar, Rows, VolumeElementTrait::kQuadratureNumber>,
                       VolumeElementTrait::kDimension>& flux_quadrature,
      const Eigen::Matrix<Scalar, VolumeElementTrait::kQuadratureNumber1d, VolumeElementTrait::kNodeNumber1d>& basis_1d,
      const Eigen::Matrix<Scalar, VolumeElementTrait::kQuadratureNumber1d, VolumeElementTrait::kNodeNumber1d>&
          gradient_basis_1d,
      Eigen::Matrix<Scalar, Rows, VolumeElementTrait::kBasisFunctionNumber>& gmsh_residual,
      const Eigen::Matrix<Scalar, Rows, VolumeElementTrait::kQuadratureNumber>& source_quadrature) {
    Eigen::Matrix<Scalar, Rows, VolumeElementTrait::kBasisFunctionNumber> tensor_residual;
    projectFluxToTensor(flux_quadrature, basis_1d, gradient_basis_1d, tensor_residual, source_quadrature);
    scatterFactorizedToGmsh(tensor_residual, gmsh_residual);
  }
};

template <typename VolumeElementTrait>
  requires IsSemiTensorProductElement<VolumeElementTrait>
struct TensorOperator<VolumeElementTrait> : FactorizedOperatorBase<VolumeElementTrait> {
  using FactorizedOperatorBase<VolumeElementTrait>::gatherGmshToFactorized;
  using FactorizedOperatorBase<VolumeElementTrait>::scatterFactorizedToGmsh;
  using FactorizedOperatorBase<VolumeElementTrait>::contractAxis;

  template <typename Scalar, int Rows>
  static void evaluateFromSemiTensor(
      const Eigen::Matrix<Scalar, Rows, VolumeElementTrait::kBasisFunctionNumber>& semi_tensor_values,
      const Eigen::Matrix<Scalar, VolumeElementTrait::kQuadratureNumber1d, VolumeElementTrait::kNodeNumber1d>& basis_1d,
      const Eigen::Matrix<Scalar, VolumeElementTrait::kQuadratureNumberTri, VolumeElementTrait::kNodeNumberTri>&
          basis_tri,
      Eigen::Matrix<Scalar, Rows, VolumeElementTrait::kQuadratureNumber>& quadrature_values) {
    Eigen::Matrix<Scalar, Rows, VolumeElementTrait::kNodeNumberTri * VolumeElementTrait::kQuadratureNumber1d> stage_1;
    FactorizedOperatorBase<VolumeElementTrait>::template contractAxis<1, VolumeElementTrait::kNodeNumberTri,
                                                                      VolumeElementTrait::kNodeNumber1d>(
        semi_tensor_values, basis_1d, stage_1);
    FactorizedOperatorBase<VolumeElementTrait>::template contractAxis<0, VolumeElementTrait::kNodeNumberTri,
                                                                      VolumeElementTrait::kQuadratureNumber1d>(
        stage_1, basis_tri, quadrature_values);
  }

  template <typename Scalar, int Rows>
  static void evaluateFromGmsh(
      const Eigen::Matrix<Scalar, Rows, VolumeElementTrait::kBasisFunctionNumber>& gmsh_values,
      const Eigen::Matrix<Scalar, VolumeElementTrait::kQuadratureNumber1d, VolumeElementTrait::kNodeNumber1d>& basis_1d,
      const Eigen::Matrix<Scalar, VolumeElementTrait::kQuadratureNumberTri, VolumeElementTrait::kNodeNumberTri>&
          basis_tri,
      Eigen::Matrix<Scalar, Rows, VolumeElementTrait::kQuadratureNumber>& quadrature_values) {
    Eigen::Matrix<Scalar, Rows, VolumeElementTrait::kBasisFunctionNumber> semi_tensor_values;
    gatherGmshToFactorized(gmsh_values, semi_tensor_values);
    evaluateFromSemiTensor(semi_tensor_values, basis_1d, basis_tri, quadrature_values);
  }

  template <typename Scalar, int Rows>
  static void evaluateReferenceGradientFromSemiTensor(
      const Eigen::Matrix<Scalar, Rows, VolumeElementTrait::kBasisFunctionNumber>& semi_tensor_values,
      const Eigen::Matrix<Scalar, VolumeElementTrait::kQuadratureNumber1d, VolumeElementTrait::kNodeNumber1d>& basis_1d,
      const Eigen::Matrix<Scalar, VolumeElementTrait::kQuadratureNumber1d, VolumeElementTrait::kNodeNumber1d>&
          gradient_basis_1d,
      const Eigen::Matrix<Scalar, VolumeElementTrait::kQuadratureNumberTri, VolumeElementTrait::kNodeNumberTri>&
          basis_tri,
      const Eigen::Matrix<Scalar, VolumeElementTrait::kQuadratureNumberTri, VolumeElementTrait::kNodeNumberTri>&
          gradient_basis_tri_u,
      const Eigen::Matrix<Scalar, VolumeElementTrait::kQuadratureNumberTri, VolumeElementTrait::kNodeNumberTri>&
          gradient_basis_tri_v,
      std::array<Eigen::Matrix<Scalar, Rows, VolumeElementTrait::kQuadratureNumber>, VolumeElementTrait::kDimension>&
          reference_gradient) {
    Eigen::Matrix<Scalar, Rows, VolumeElementTrait::kNodeNumberTri * VolumeElementTrait::kQuadratureNumber1d>
        stage_1_basis;
    Eigen::Matrix<Scalar, Rows, VolumeElementTrait::kNodeNumberTri * VolumeElementTrait::kQuadratureNumber1d>
        stage_1_gradient;
    FactorizedOperatorBase<VolumeElementTrait>::template contractAxis<1, VolumeElementTrait::kNodeNumberTri,
                                                                      VolumeElementTrait::kNodeNumber1d>(
        semi_tensor_values, basis_1d, stage_1_basis);
    FactorizedOperatorBase<VolumeElementTrait>::template contractAxis<1, VolumeElementTrait::kNodeNumberTri,
                                                                      VolumeElementTrait::kNodeNumber1d>(
        semi_tensor_values, gradient_basis_1d, stage_1_gradient);
    FactorizedOperatorBase<VolumeElementTrait>::template contractAxis<0, VolumeElementTrait::kNodeNumberTri,
                                                                      VolumeElementTrait::kQuadratureNumber1d>(
        stage_1_basis, gradient_basis_tri_u, reference_gradient[0]);
    FactorizedOperatorBase<VolumeElementTrait>::template contractAxis<0, VolumeElementTrait::kNodeNumberTri,
                                                                      VolumeElementTrait::kQuadratureNumber1d>(
        stage_1_basis, gradient_basis_tri_v, reference_gradient[1]);
    FactorizedOperatorBase<VolumeElementTrait>::template contractAxis<0, VolumeElementTrait::kNodeNumberTri,
                                                                      VolumeElementTrait::kQuadratureNumber1d>(
        stage_1_gradient, basis_tri, reference_gradient[2]);
  }

  template <typename Scalar, int Rows>
  static void evaluateReferenceGradientFromGmsh(
      const Eigen::Matrix<Scalar, Rows, VolumeElementTrait::kBasisFunctionNumber>& gmsh_values,
      const Eigen::Matrix<Scalar, VolumeElementTrait::kQuadratureNumber1d, VolumeElementTrait::kNodeNumber1d>& basis_1d,
      const Eigen::Matrix<Scalar, VolumeElementTrait::kQuadratureNumber1d, VolumeElementTrait::kNodeNumber1d>&
          gradient_basis_1d,
      const Eigen::Matrix<Scalar, VolumeElementTrait::kQuadratureNumberTri, VolumeElementTrait::kNodeNumberTri>&
          basis_tri,
      const Eigen::Matrix<Scalar, VolumeElementTrait::kQuadratureNumberTri, VolumeElementTrait::kNodeNumberTri>&
          gradient_basis_tri_u,
      const Eigen::Matrix<Scalar, VolumeElementTrait::kQuadratureNumberTri, VolumeElementTrait::kNodeNumberTri>&
          gradient_basis_tri_v,
      std::array<Eigen::Matrix<Scalar, Rows, VolumeElementTrait::kQuadratureNumber>, VolumeElementTrait::kDimension>&
          reference_gradient) {
    Eigen::Matrix<Scalar, Rows, VolumeElementTrait::kBasisFunctionNumber> semi_tensor_values;
    gatherGmshToFactorized(gmsh_values, semi_tensor_values);
    evaluateReferenceGradientFromSemiTensor(semi_tensor_values, basis_1d, gradient_basis_1d, basis_tri,
                                            gradient_basis_tri_u, gradient_basis_tri_v, reference_gradient);
  }

  template <typename Scalar, int Rows>
  static void projectValueToSemiTensor(
      const Eigen::Matrix<Scalar, Rows, VolumeElementTrait::kQuadratureNumber>& quadrature_values,
      const Eigen::Matrix<Scalar, VolumeElementTrait::kQuadratureNumber1d, VolumeElementTrait::kNodeNumber1d>& basis_1d,
      const Eigen::Matrix<Scalar, VolumeElementTrait::kQuadratureNumberTri, VolumeElementTrait::kNodeNumberTri>&
          basis_tri,
      Eigen::Matrix<Scalar, Rows, VolumeElementTrait::kBasisFunctionNumber>& semi_tensor_residual) {
    Eigen::Matrix<Scalar, Rows, VolumeElementTrait::kNodeNumberTri * VolumeElementTrait::kQuadratureNumber1d> stage_1;
    FactorizedOperatorBase<VolumeElementTrait>::template contractAxis<0, VolumeElementTrait::kQuadratureNumberTri,
                                                                      VolumeElementTrait::kQuadratureNumber1d>(
        quadrature_values, basis_tri.transpose(), stage_1);
    FactorizedOperatorBase<VolumeElementTrait>::template contractAxis<1, VolumeElementTrait::kNodeNumberTri,
                                                                      VolumeElementTrait::kQuadratureNumber1d>(
        stage_1, basis_1d.transpose(), semi_tensor_residual);
  }

  template <typename Scalar, int Rows>
  static void projectValueToGmsh(
      const Eigen::Matrix<Scalar, Rows, VolumeElementTrait::kQuadratureNumber>& quadrature_values,
      const Eigen::Matrix<Scalar, VolumeElementTrait::kQuadratureNumber1d, VolumeElementTrait::kNodeNumber1d>& basis_1d,
      const Eigen::Matrix<Scalar, VolumeElementTrait::kQuadratureNumberTri, VolumeElementTrait::kNodeNumberTri>&
          basis_tri,
      Eigen::Matrix<Scalar, Rows, VolumeElementTrait::kBasisFunctionNumber>& gmsh_residual) {
    Eigen::Matrix<Scalar, Rows, VolumeElementTrait::kBasisFunctionNumber> semi_tensor_residual;
    projectValueToSemiTensor(quadrature_values, basis_1d, basis_tri, semi_tensor_residual);
    scatterFactorizedToGmsh(semi_tensor_residual, gmsh_residual);
  }

  template <typename Scalar, int Rows>
  static void finishProjectFluxToSemiTensor(
      const Eigen::Matrix<Scalar, Rows, VolumeElementTrait::kNodeNumberTri * VolumeElementTrait::kQuadratureNumber1d>&
          plane_uv,
      const std::array<Eigen::Matrix<Scalar, Rows, VolumeElementTrait::kQuadratureNumber>,
                       VolumeElementTrait::kDimension>& flux_quadrature,
      const Eigen::Matrix<Scalar, VolumeElementTrait::kQuadratureNumber1d, VolumeElementTrait::kNodeNumber1d>& basis_1d,
      const Eigen::Matrix<Scalar, VolumeElementTrait::kQuadratureNumber1d, VolumeElementTrait::kNodeNumber1d>&
          gradient_basis_1d,
      const Eigen::Matrix<Scalar, VolumeElementTrait::kQuadratureNumberTri, VolumeElementTrait::kNodeNumberTri>&
          basis_tri,
      Eigen::Matrix<Scalar, Rows, VolumeElementTrait::kBasisFunctionNumber>& semi_tensor_residual) {
    Eigen::Matrix<Scalar, Rows, VolumeElementTrait::kNodeNumberTri * VolumeElementTrait::kQuadratureNumber1d> plane_w;
    FactorizedOperatorBase<VolumeElementTrait>::template contractAxis<0, VolumeElementTrait::kQuadratureNumberTri,
                                                                      VolumeElementTrait::kQuadratureNumber1d>(
        flux_quadrature[2], basis_tri.transpose(), plane_w);
    FactorizedOperatorBase<VolumeElementTrait>::template contractAxis<1, VolumeElementTrait::kNodeNumberTri,
                                                                      VolumeElementTrait::kQuadratureNumber1d>(
        plane_uv, basis_1d.transpose(), semi_tensor_residual);
    FactorizedOperatorBase<VolumeElementTrait>::template contractAxis<1, VolumeElementTrait::kNodeNumberTri,
                                                                      VolumeElementTrait::kQuadratureNumber1d, 1, true>(
        plane_w, gradient_basis_1d.transpose(), semi_tensor_residual);
  }

  template <typename Scalar, int Rows>
  static void projectFluxToSemiTensor(
      const std::array<Eigen::Matrix<Scalar, Rows, VolumeElementTrait::kQuadratureNumber>,
                       VolumeElementTrait::kDimension>& flux_quadrature,
      const Eigen::Matrix<Scalar, VolumeElementTrait::kQuadratureNumber1d, VolumeElementTrait::kNodeNumber1d>& basis_1d,
      const Eigen::Matrix<Scalar, VolumeElementTrait::kQuadratureNumber1d, VolumeElementTrait::kNodeNumber1d>&
          gradient_basis_1d,
      const Eigen::Matrix<Scalar, VolumeElementTrait::kQuadratureNumberTri, VolumeElementTrait::kNodeNumberTri>&
          basis_tri,
      const Eigen::Matrix<Scalar, VolumeElementTrait::kQuadratureNumberTri, VolumeElementTrait::kNodeNumberTri>&
          gradient_basis_tri_u,
      const Eigen::Matrix<Scalar, VolumeElementTrait::kQuadratureNumberTri, VolumeElementTrait::kNodeNumberTri>&
          gradient_basis_tri_v,
      Eigen::Matrix<Scalar, Rows, VolumeElementTrait::kBasisFunctionNumber>& semi_tensor_residual) {
    Eigen::Matrix<Scalar, Rows, VolumeElementTrait::kNodeNumberTri * VolumeElementTrait::kQuadratureNumber1d> plane_uv;
    FactorizedOperatorBase<VolumeElementTrait>::template contractAxis<0, VolumeElementTrait::kQuadratureNumberTri,
                                                                      VolumeElementTrait::kQuadratureNumber1d>(
        flux_quadrature[0], gradient_basis_tri_u.transpose(), plane_uv);
    FactorizedOperatorBase<VolumeElementTrait>::template contractAxis<0, VolumeElementTrait::kQuadratureNumberTri,
                                                                      VolumeElementTrait::kQuadratureNumber1d, 1, true>(
        flux_quadrature[1], gradient_basis_tri_v.transpose(), plane_uv);
    finishProjectFluxToSemiTensor(plane_uv, flux_quadrature, basis_1d, gradient_basis_1d, basis_tri,
                                  semi_tensor_residual);
  }

  template <typename Scalar, int Rows>
  static void projectFluxToSemiTensor(
      const std::array<Eigen::Matrix<Scalar, Rows, VolumeElementTrait::kQuadratureNumber>,
                       VolumeElementTrait::kDimension>& flux_quadrature,
      const Eigen::Matrix<Scalar, VolumeElementTrait::kQuadratureNumber1d, VolumeElementTrait::kNodeNumber1d>& basis_1d,
      const Eigen::Matrix<Scalar, VolumeElementTrait::kQuadratureNumber1d, VolumeElementTrait::kNodeNumber1d>&
          gradient_basis_1d,
      const Eigen::Matrix<Scalar, VolumeElementTrait::kQuadratureNumberTri, VolumeElementTrait::kNodeNumberTri>&
          basis_tri,
      const Eigen::Matrix<Scalar, VolumeElementTrait::kQuadratureNumberTri, VolumeElementTrait::kNodeNumberTri>&
          gradient_basis_tri_u,
      const Eigen::Matrix<Scalar, VolumeElementTrait::kQuadratureNumberTri, VolumeElementTrait::kNodeNumberTri>&
          gradient_basis_tri_v,
      Eigen::Matrix<Scalar, Rows, VolumeElementTrait::kBasisFunctionNumber>& semi_tensor_residual,
      const Eigen::Matrix<Scalar, Rows, VolumeElementTrait::kQuadratureNumber>& source_quadrature) {
    Eigen::Matrix<Scalar, Rows, VolumeElementTrait::kNodeNumberTri * VolumeElementTrait::kQuadratureNumber1d> plane_uv;
    FactorizedOperatorBase<VolumeElementTrait>::template contractAxis<0, VolumeElementTrait::kQuadratureNumberTri,
                                                                      VolumeElementTrait::kQuadratureNumber1d>(
        flux_quadrature[0], gradient_basis_tri_u.transpose(), plane_uv);
    FactorizedOperatorBase<VolumeElementTrait>::template contractAxis<0, VolumeElementTrait::kQuadratureNumberTri,
                                                                      VolumeElementTrait::kQuadratureNumber1d, 1, true>(
        flux_quadrature[1], gradient_basis_tri_v.transpose(), plane_uv);
    FactorizedOperatorBase<VolumeElementTrait>::template contractAxis<0, VolumeElementTrait::kQuadratureNumberTri,
                                                                      VolumeElementTrait::kQuadratureNumber1d, 1, true>(
        source_quadrature, basis_tri.transpose(), plane_uv);
    finishProjectFluxToSemiTensor(plane_uv, flux_quadrature, basis_1d, gradient_basis_1d, basis_tri,
                                  semi_tensor_residual);
  }

  template <typename Scalar, int Rows>
  static void projectFluxToGmsh(
      const std::array<Eigen::Matrix<Scalar, Rows, VolumeElementTrait::kQuadratureNumber>,
                       VolumeElementTrait::kDimension>& flux_quadrature,
      const Eigen::Matrix<Scalar, VolumeElementTrait::kQuadratureNumber1d, VolumeElementTrait::kNodeNumber1d>& basis_1d,
      const Eigen::Matrix<Scalar, VolumeElementTrait::kQuadratureNumber1d, VolumeElementTrait::kNodeNumber1d>&
          gradient_basis_1d,
      const Eigen::Matrix<Scalar, VolumeElementTrait::kQuadratureNumberTri, VolumeElementTrait::kNodeNumberTri>&
          basis_tri,
      const Eigen::Matrix<Scalar, VolumeElementTrait::kQuadratureNumberTri, VolumeElementTrait::kNodeNumberTri>&
          gradient_basis_tri_u,
      const Eigen::Matrix<Scalar, VolumeElementTrait::kQuadratureNumberTri, VolumeElementTrait::kNodeNumberTri>&
          gradient_basis_tri_v,
      Eigen::Matrix<Scalar, Rows, VolumeElementTrait::kBasisFunctionNumber>& gmsh_residual) {
    Eigen::Matrix<Scalar, Rows, VolumeElementTrait::kBasisFunctionNumber> semi_tensor_residual;
    projectFluxToSemiTensor(flux_quadrature, basis_1d, gradient_basis_1d, basis_tri, gradient_basis_tri_u,
                            gradient_basis_tri_v, semi_tensor_residual);
    scatterFactorizedToGmsh(semi_tensor_residual, gmsh_residual);
  }

  template <typename Scalar, int Rows>
  static void projectFluxToGmsh(
      const std::array<Eigen::Matrix<Scalar, Rows, VolumeElementTrait::kQuadratureNumber>,
                       VolumeElementTrait::kDimension>& flux_quadrature,
      const Eigen::Matrix<Scalar, VolumeElementTrait::kQuadratureNumber1d, VolumeElementTrait::kNodeNumber1d>& basis_1d,
      const Eigen::Matrix<Scalar, VolumeElementTrait::kQuadratureNumber1d, VolumeElementTrait::kNodeNumber1d>&
          gradient_basis_1d,
      const Eigen::Matrix<Scalar, VolumeElementTrait::kQuadratureNumberTri, VolumeElementTrait::kNodeNumberTri>&
          basis_tri,
      const Eigen::Matrix<Scalar, VolumeElementTrait::kQuadratureNumberTri, VolumeElementTrait::kNodeNumberTri>&
          gradient_basis_tri_u,
      const Eigen::Matrix<Scalar, VolumeElementTrait::kQuadratureNumberTri, VolumeElementTrait::kNodeNumberTri>&
          gradient_basis_tri_v,
      Eigen::Matrix<Scalar, Rows, VolumeElementTrait::kBasisFunctionNumber>& gmsh_residual,
      const Eigen::Matrix<Scalar, Rows, VolumeElementTrait::kQuadratureNumber>& source_quadrature) {
    Eigen::Matrix<Scalar, Rows, VolumeElementTrait::kBasisFunctionNumber> semi_tensor_residual;
    projectFluxToSemiTensor(flux_quadrature, basis_1d, gradient_basis_1d, basis_tri, gradient_basis_tri_u,
                            gradient_basis_tri_v, semi_tensor_residual, source_quadrature);
    scatterFactorizedToGmsh(semi_tensor_residual, gmsh_residual);
  }
};

#ifdef SUBROSA_DG_GPU

struct TensorBatchTaskIndex {
  Isize batch_row_;
  Isize local_index_;
};

// Flat device-copyable basis view bundles unifying Tensor (1D) and SemiTensor (1D + Tri) kernel loads.
template <typename VolumeElementTrait>
struct TensorBasisDeviceView;

template <typename VolumeElementTrait>
  requires IsTensorProductElement<VolumeElementTrait>
struct TensorBasisDeviceView<VolumeElementTrait> {
  Device::DenseMatrixView<const Real, VolumeElementTrait::kQuadratureNumber1d, VolumeElementTrait::kNodeNumber1d>
      basis_1d_;
  Device::DenseMatrixView<const Real, VolumeElementTrait::kQuadratureNumber1d, VolumeElementTrait::kNodeNumber1d>
      gradient_basis_1d_;

  template <int ElementBlock, int ThreadPerElement>
  [[gnu::always_inline]] void loadToShared(
      const Device::ElementWorkItem<ElementBlock, ThreadPerElement>& work_item,
      const Device::SharedBasis1d<Real, VolumeElementTrait::kQuadratureNumber1d, VolumeElementTrait::kNodeNumber1d>&
          shared_basis) const {
    shared_basis.load(work_item, this->basis_1d_, this->gradient_basis_1d_);
  }
};

template <typename VolumeElementTrait>
  requires IsSemiTensorProductElement<VolumeElementTrait>
struct TensorBasisDeviceView<VolumeElementTrait> {
  Device::DenseMatrixView<const Real, VolumeElementTrait::kQuadratureNumber1d, VolumeElementTrait::kNodeNumber1d>
      basis_1d_;
  Device::DenseMatrixView<const Real, VolumeElementTrait::kQuadratureNumber1d, VolumeElementTrait::kNodeNumber1d>
      gradient_basis_1d_;
  Device::DenseMatrixView<const Real, VolumeElementTrait::kQuadratureNumberTri, VolumeElementTrait::kNodeNumberTri>
      basis_tri_;
  Device::DenseMatrixView<const Real, VolumeElementTrait::kQuadratureNumberTri, VolumeElementTrait::kNodeNumberTri>
      gradient_basis_tri_u_;
  Device::DenseMatrixView<const Real, VolumeElementTrait::kQuadratureNumberTri, VolumeElementTrait::kNodeNumberTri>
      gradient_basis_tri_v_;

  template <int ElementBlock, int ThreadPerElement>
  [[gnu::always_inline]] void loadToShared(
      const Device::ElementWorkItem<ElementBlock, ThreadPerElement>& work_item,
      const Device::SharedSemiTensorBasis<Real, VolumeElementTrait::kQuadratureNumber1d,
                                          VolumeElementTrait::kNodeNumber1d, VolumeElementTrait::kQuadratureNumberTri,
                                          VolumeElementTrait::kNodeNumberTri>& shared_basis) const {
    shared_basis.load(work_item, this->basis_1d_, this->gradient_basis_1d_, this->basis_tri_,
                      this->gradient_basis_tri_u_, this->gradient_basis_tri_v_);
  }
};

// Flat device-copyable affine quadrature-weight view bundles shared across volume quadrature and residual kernels.
template <typename VolumeElementTrait>
struct TensorAffineWeightDeviceView;

template <typename VolumeElementTrait>
  requires IsTensorProductElement<VolumeElementTrait>
struct TensorAffineWeightDeviceView<VolumeElementTrait> {
  Device::DenseVectorView<const Real, VolumeElementTrait::kQuadratureNumber1d> quadrature_weight_1d_;

  template <typename Plan, typename WorkItemType>
  [[gnu::always_inline]] void loadToShared(const WorkItemType& work_item,
                                           const sycl::local_accessor<Real, 1>& shared_buffer) const {
    const Device::SharedDenseMatrix<Real, VolumeElementTrait::kQuadratureNumber1d, 1> shared_weight_1d{
        shared_buffer, Plan::kWeight1dOffset};
    shared_weight_1d.load(work_item, this->quadrature_weight_1d_);
  }
};

template <typename VolumeElementTrait>
  requires IsSemiTensorProductElement<VolumeElementTrait>
struct TensorAffineWeightDeviceView<VolumeElementTrait> {
  Device::DenseVectorView<const Real, VolumeElementTrait::kQuadratureNumber1d> quadrature_weight_1d_;
  Device::DenseVectorView<const Real, VolumeElementTrait::kQuadratureNumberTri> quadrature_weight_tri_;

  template <typename Plan, typename WorkItemType>
  [[gnu::always_inline]] void loadToShared(const WorkItemType& work_item,
                                           const sycl::local_accessor<Real, 1>& shared_buffer) const {
    const Device::SharedDenseMatrix<Real, VolumeElementTrait::kQuadratureNumber1d, 1> shared_weight_1d{
        shared_buffer, Plan::kWeight1dOffset};
    const Device::SharedDenseMatrix<Real, VolumeElementTrait::kQuadratureNumberTri, 1> shared_weight_tri{
        shared_buffer, Plan::kWeightTriOffset};
    shared_weight_1d.load(work_item, this->quadrature_weight_1d_);
    shared_weight_tri.load(work_item, this->quadrature_weight_tri_);
  }
};

// Zero-overhead view factory for per-slice shared-memory staging and in-place overwrite reuse across factorized
// (tensor-product and semi-tensor-product) elements.
template <typename VolumeElementTrait, int ElementBlock>
  requires IsFactorizedElement<VolumeElementTrait>
struct TensorSliceWorkspace {
  static constexpr int kSliceQuadratureNumber = []() consteval -> int {
    if constexpr (IsTensorProductElement<VolumeElementTrait>) {
      return VolumeElementTrait::kQuadratureNumber1d * VolumeElementTrait::kQuadratureNumber1d;
    } else {
      return VolumeElementTrait::kQuadratureNumberTri;
    }
  }();

  template <int Rows, int Columns>
  using Slice = Device::SharedMatrix<Real, Rows, Columns, ElementBlock>;

  template <int BatchRows>
  using BackwardValueQuadratureSlice = Slice<BatchRows, kSliceQuadratureNumber>;

  template <int BatchRows, bool HasSourceTerm>
  using BackwardFluxQuadratureSlice =
      Slice<(VolumeElementTrait::kDimension + (HasSourceTerm ? 1 : 0)) * BatchRows, kSliceQuadratureNumber>;

  const sycl::local_accessor<Real, 1>& buffer_;
  const Isize local_element_;
  const Usize base_offset_;

  template <int Rows, int Columns>
  [[nodiscard]] Slice<Rows, Columns> slice(const Usize relative_offset = 0) const {
    return Slice<Rows, Columns>{this->buffer_, this->local_element_, this->base_offset_ + relative_offset};
  }

  template <int NewRows, int NewColumns, int OldRows, int OldColumns>
  [[nodiscard]] Slice<NewRows, NewColumns> reuse(
      [[maybe_unused]] const Slice<OldRows, OldColumns>& overwritten_slice) const {
    static_assert(Slice<NewRows, NewColumns>::kBufferSize <= Slice<OldRows, OldColumns>::kBufferSize,
                  "Reused slice view must fit inside the overwritten slice footprint.");
    return this->template slice<NewRows, NewColumns>(0);
  }

  template <int BatchRows>
  [[nodiscard]] BackwardValueQuadratureSlice<BatchRows> backwardValueQuadratureSlice() const {
    return this->template slice<BatchRows, kSliceQuadratureNumber>(0);
  }

  template <int BatchRows, bool HasSourceTerm>
  [[nodiscard]] BackwardFluxQuadratureSlice<BatchRows, HasSourceTerm> backwardFluxQuadratureSlice() const {
    return this->template slice<(VolumeElementTrait::kDimension + (HasSourceTerm ? 1 : 0)) * BatchRows,
                                kSliceQuadratureNumber>(0);
  }
};

// Shared device slice-streaming geometry, scratch sizing, Gmsh-to-factorized staging, and slice-staging primitives.
template <typename VolumeElementTrait>
  requires IsFactorizedElement<VolumeElementTrait>
struct FactorizedOperatorDeviceBase {
  static constexpr int kSliceNodeNumber = []() consteval -> int {
    if constexpr (IsTensorProductElement<VolumeElementTrait>) {
      return VolumeElementTrait::kNodeNumber1d * VolumeElementTrait::kNodeNumber1d;
    } else {
      return VolumeElementTrait::kNodeNumberTri;
    }
  }();
  static constexpr int kSliceQuadratureNumber = []() consteval -> int {
    if constexpr (IsTensorProductElement<VolumeElementTrait>) {
      return VolumeElementTrait::kQuadratureNumber1d * VolumeElementTrait::kQuadratureNumber1d;
    } else {
      return VolumeElementTrait::kQuadratureNumberTri;
    }
  }();
  static constexpr int kSliceCountZ{(VolumeElementTrait::kDimension == 3) ? VolumeElementTrait::kQuadratureNumber1d
                                                                          : 1};
  static constexpr int kForwardValueScalarsPerRow = []() consteval -> int {
    if constexpr (IsTensorProductElement<VolumeElementTrait>) {
      return kSliceNodeNumber + VolumeElementTrait::kNodeNumber1d * VolumeElementTrait::kQuadratureNumber1d;
    } else {
      return kSliceNodeNumber;
    }
  }();
  static constexpr int kForwardGradientScalarsPerRow = []() consteval -> int {
    if constexpr (IsTensorProductElement<VolumeElementTrait>) {
      constexpr int kMixed{VolumeElementTrait::kNodeNumber1d * VolumeElementTrait::kQuadratureNumber1d};
      if constexpr (VolumeElementTrait::kDimension == 2) {
        return kSliceNodeNumber + 2 * kMixed;
      } else {
        return 2 * kSliceNodeNumber + 3 * kMixed;
      }
    } else {
      return 2 * kSliceNodeNumber;
    }
  }();
  static constexpr int kBackwardValueScalarsPerRow = []() consteval -> int {
    if constexpr (IsTensorProductElement<VolumeElementTrait>) {
      return kSliceQuadratureNumber + VolumeElementTrait::kNodeNumber1d * VolumeElementTrait::kQuadratureNumber1d;
    } else {
      return kSliceQuadratureNumber + kSliceNodeNumber;
    }
  }();
  template <bool HasSourceTerm>
  static constexpr int kBackwardFluxScalarsPerRow = []() consteval -> int {
    constexpr int kQuadratureScalars{(VolumeElementTrait::kDimension + (HasSourceTerm ? 1 : 0)) *
                                     kSliceQuadratureNumber};
    if constexpr (IsTensorProductElement<VolumeElementTrait>) {
      return kQuadratureScalars + VolumeElementTrait::kDimension * VolumeElementTrait::kNodeNumber1d *
                                      VolumeElementTrait::kQuadratureNumber1d;
    } else {
      return kQuadratureScalars + 2 * kSliceNodeNumber;
    }
  }();

  template <int BatchRows, int Stride, bool RowFastest = false>
  [[nodiscard]] static constexpr TensorBatchTaskIndex decomposeBatchTask(const Isize task_index) {
    if constexpr (BatchRows == 1) {
      return TensorBatchTaskIndex{.batch_row_ = 0, .local_index_ = task_index};
    } else if constexpr (RowFastest) {
      return TensorBatchTaskIndex{.batch_row_ = task_index % BatchRows, .local_index_ = task_index / BatchRows};
    } else {
      return TensorBatchTaskIndex{.batch_row_ = task_index / Stride, .local_index_ = task_index % Stride};
    }
  }

  template <int BatchRows, int ElementBlock>
  [[nodiscard]] static consteval Usize forwardValueScratchSize() {
    return static_cast<Usize>(BatchRows * kForwardValueScalarsPerRow * ElementBlock);
  }

  template <int BatchRows, int ElementBlock>
  [[nodiscard]] static consteval Usize forwardGradientScratchSize() {
    return static_cast<Usize>(BatchRows * kForwardGradientScalarsPerRow * ElementBlock);
  }

  template <int BatchRows, int ElementBlock>
  [[nodiscard]] static consteval Usize backwardValueScratchSize() {
    return static_cast<Usize>(BatchRows * kBackwardValueScalarsPerRow * ElementBlock);
  }

  template <int BatchRows, bool HasSourceTerm, int ElementBlock>
  [[nodiscard]] static consteval Usize backwardFluxScratchSize() {
    return static_cast<Usize>(BatchRows * kBackwardFluxScalarsPerRow<HasSourceTerm> * ElementBlock);
  }

  template <int Rows, LayoutEnum Layout, int ElementBlock, int ThreadPerElement>
  [[gnu::always_inline]] static void loadGmshToShared(
      const Device::ElementWorkItem<ElementBlock, ThreadPerElement>& work_item,
      const Device::MatrixView<const Real, Rows, VolumeElementTrait::kBasisFunctionNumber, Layout> global_gmsh,
      Device::SharedMatrix<Real, Rows, VolumeElementTrait::kBasisFunctionNumber, ElementBlock>& shared_factorized) {
    if (!work_item.isValid()) {
      return;
    }
    for (Isize factorized_node = work_item.local_thread_; factorized_node < VolumeElementTrait::kBasisFunctionNumber;
         factorized_node += ThreadPerElement) {
      const Isize gmsh_node =
          static_cast<Isize>(VolumeElementTrait::kTensorToGmshNodeIndex[static_cast<Usize>(factorized_node)]);
#pragma unroll
      for (Isize row = 0; row < Rows; row++) {
        shared_factorized(row, factorized_node) = global_gmsh(row, gmsh_node);
      }
    }
  }

  template <int Rows, int NodesPerThread, LayoutEnum Layout, int ElementBlock, int ThreadPerElement>
  [[gnu::always_inline]] static void storeRegisterToGmsh(
      const Device::ElementWorkItem<ElementBlock, ThreadPerElement>& work_item,
      const Device::StaticMatrix<Real, Rows, NodesPerThread>& register_factorized,
      const Device::MatrixView<Real, Rows, VolumeElementTrait::kBasisFunctionNumber, Layout> global_gmsh) {
    if (!work_item.isValid()) {
      return;
    }
#pragma unroll
    for (Isize local_column = 0; local_column < NodesPerThread; local_column++) {
      const Isize factorized_node = work_item.local_thread_ + local_column * ThreadPerElement;
      if (factorized_node < VolumeElementTrait::kBasisFunctionNumber) {
        const Isize gmsh_node =
            static_cast<Isize>(VolumeElementTrait::kTensorToGmshNodeIndex[static_cast<Usize>(factorized_node)]);
#pragma unroll
        for (Isize row = 0; row < Rows; row++) {
          global_gmsh(row, gmsh_node) = register_factorized(row, local_column);
        }
      }
    }
  }

  // Stage register slice quadrature values into BackwardValueQuadratureSlice and synchronize before projection.
  template <int BatchRows, int TotalRows, int ElementBlock, int ThreadPerElement>
  [[gnu::always_inline]] static void stageSliceValue(
      const Device::ElementWorkItem<ElementBlock, ThreadPerElement>& work_item,
      const TensorSliceWorkspace<VolumeElementTrait, ElementBlock>& workspace, const Isize row_offset,
      const Device::StaticVector<Real, TotalRows>& slice_quadrature_values) {
    using QuadratureSlice =
        TensorSliceWorkspace<VolumeElementTrait, ElementBlock>::template BackwardValueQuadratureSlice<BatchRows>;
    QuadratureSlice slice_quadrature = workspace.template backwardValueQuadratureSlice<BatchRows>();
    if (work_item.isValid() && work_item.local_thread_ < kSliceQuadratureNumber) {
#pragma unroll
      for (Isize batch_row = 0; batch_row < BatchRows; batch_row++) {
        slice_quadrature(batch_row, work_item.local_thread_) = slice_quadrature_values(row_offset + batch_row);
      }
    }
    work_item.barrier();
  }

  // Stage register slice flux (and optional source) into BackwardFluxQuadratureSlice and synchronize before
  // projectSliceFluxAndAccumulate.
  template <int BatchRows, int TotalRows, int ElementBlock, int ThreadPerElement>
  [[gnu::always_inline]] static void stageSliceFlux(
      const Device::ElementWorkItem<ElementBlock, ThreadPerElement>& work_item,
      const TensorSliceWorkspace<VolumeElementTrait, ElementBlock>& workspace, const Isize row_offset,
      const Device::StaticMatrix<Real, TotalRows, VolumeElementTrait::kDimension>& local_flux) {
    using QuadratureSlice =
        TensorSliceWorkspace<VolumeElementTrait, ElementBlock>::template BackwardFluxQuadratureSlice<BatchRows, false>;
    QuadratureSlice slice_quadrature = workspace.template backwardFluxQuadratureSlice<BatchRows, false>();
    if (work_item.isValid() && work_item.local_thread_ < kSliceQuadratureNumber) {
#pragma unroll
      for (Isize direction = 0; direction < VolumeElementTrait::kDimension; direction++) {
#pragma unroll
        for (Isize batch_row = 0; batch_row < BatchRows; batch_row++) {
          slice_quadrature(direction * BatchRows + batch_row, work_item.local_thread_) =
              local_flux(row_offset + batch_row, direction);
        }
      }
    }
    work_item.barrier();
  }

  template <int BatchRows, int TotalRows, int ElementBlock, int ThreadPerElement>
  [[gnu::always_inline]] static void stageSliceFlux(
      const Device::ElementWorkItem<ElementBlock, ThreadPerElement>& work_item,
      const TensorSliceWorkspace<VolumeElementTrait, ElementBlock>& workspace, const Isize row_offset,
      const Device::StaticMatrix<Real, TotalRows, VolumeElementTrait::kDimension>& local_flux,
      const Device::StaticVector<Real, TotalRows>& local_source) {
    using QuadratureSlice =
        TensorSliceWorkspace<VolumeElementTrait, ElementBlock>::template BackwardFluxQuadratureSlice<BatchRows, true>;
    QuadratureSlice slice_quadrature = workspace.template backwardFluxQuadratureSlice<BatchRows, true>();
    if (work_item.isValid() && work_item.local_thread_ < kSliceQuadratureNumber) {
#pragma unroll
      for (Isize direction = 0; direction < VolumeElementTrait::kDimension; direction++) {
#pragma unroll
        for (Isize batch_row = 0; batch_row < BatchRows; batch_row++) {
          slice_quadrature(direction * BatchRows + batch_row, work_item.local_thread_) =
              local_flux(row_offset + batch_row, direction);
        }
      }
#pragma unroll
      for (Isize batch_row = 0; batch_row < BatchRows; batch_row++) {
        slice_quadrature(VolumeElementTrait::kDimension * BatchRows + batch_row, work_item.local_thread_) =
            local_source(row_offset + batch_row);
      }
    }
    work_item.barrier();
  }
};

// Device 2D-Slice Streaming primitives specialized for tensor-product (Quadrangle/Hexahedron) and semi-tensor-product
// (Prism) elements. Explicit barrier convention: primitives only place barriers required between their own internal
// write and read phases; callers own barriers before reading newly staged inputs or overwriting shared scratch.
template <typename VolumeElementTrait>
struct TensorOperatorDevice;

template <typename VolumeElementTrait>
  requires IsTensorProductElement<VolumeElementTrait>
struct TensorOperatorDevice<VolumeElementTrait> : FactorizedOperatorDeviceBase<VolumeElementTrait> {
  using FactorizedOperatorDeviceBase<VolumeElementTrait>::kSliceNodeNumber;
  using FactorizedOperatorDeviceBase<VolumeElementTrait>::kSliceQuadratureNumber;
  using FactorizedOperatorDeviceBase<VolumeElementTrait>::decomposeBatchTask;

  static constexpr int kSliceMixedNumber{VolumeElementTrait::kNodeNumber1d * VolumeElementTrait::kQuadratureNumber1d};

  using SharedBasis =
      Device::SharedBasis1d<Real, VolumeElementTrait::kQuadratureNumber1d, VolumeElementTrait::kNodeNumber1d>;

  // Extract a 2D node slice (and optional 3D z-derivative slice) at quadrature_k from either staged shared_tensor
  // (3D only, tensor node-fastest) or global Gmsh-ordered AoSoA MatrixView (row-fastest for 32-byte coalescing).
  template <int BatchRows, bool ComputeZDerivative, typename SourceMatrix, int ElementBlock, int ThreadPerElement>
  [[gnu::always_inline]] static void extractSlice(
      const Device::ElementWorkItem<ElementBlock, ThreadPerElement>& work_item,
      [[maybe_unused]] const SharedBasis& shared_basis_1d, const SourceMatrix& source,
      const TensorSliceWorkspace<VolumeElementTrait, ElementBlock>& workspace,
      [[maybe_unused]] const Isize quadrature_k, const Isize row_offset = 0) {
    constexpr bool kFromShared{requires { SourceMatrix::kElementBlock; }};
    if (!work_item.isValid()) {
      return;
    }
    constexpr int kOutputRows{(ComputeZDerivative && VolumeElementTrait::kDimension == 3) ? (2 * BatchRows)
                                                                                          : BatchRows};
    Device::SharedMatrix<Real, kOutputRows, kSliceNodeNumber, ElementBlock> slice_node =
        workspace.template slice<kOutputRows, kSliceNodeNumber>();
    constexpr Isize kTaskCount{BatchRows * kSliceNodeNumber};
    for (Isize task_index = work_item.local_thread_; task_index < kTaskCount; task_index += ThreadPerElement) {
      const TensorBatchTaskIndex task =
          FactorizedOperatorDeviceBase<VolumeElementTrait>::template decomposeBatchTask<BatchRows, kSliceNodeNumber,
                                                                                        !kFromShared>(task_index);
      const Isize source_row = row_offset + task.batch_row_;
      if constexpr (VolumeElementTrait::kDimension == 2) {
        const Isize gmsh_node =
            static_cast<Isize>(VolumeElementTrait::kTensorToGmshNodeIndex[static_cast<Usize>(task.local_index_)]);
        slice_node(task.batch_row_, task.local_index_) = source(source_row, gmsh_node);
      } else if constexpr (VolumeElementTrait::kDimension == 3) {
        Real value_sum = 0.0_r;
        [[maybe_unused]] Real derivative_sum = 0.0_r;
#pragma unroll
        for (Isize node_k = 0; node_k < VolumeElementTrait::kNodeNumber1d; node_k++) {
          const Isize tensor_node = task.local_index_ + node_k * kSliceNodeNumber;
          Real node_value = 0.0_r;
          if constexpr (kFromShared) {
            node_value = source(source_row, tensor_node);
          } else {
            const Isize gmsh_node =
                static_cast<Isize>(VolumeElementTrait::kTensorToGmshNodeIndex[static_cast<Usize>(tensor_node)]);
            node_value = source(source_row, gmsh_node);
          }
          value_sum += shared_basis_1d.basis(quadrature_k, node_k) * node_value;
          if constexpr (ComputeZDerivative) {
            derivative_sum += shared_basis_1d.gradientBasis(quadrature_k, node_k) * node_value;
          }
        }
        slice_node(task.batch_row_, task.local_index_) = value_sum;
        if constexpr (ComputeZDerivative) {
          slice_node(BatchRows + task.batch_row_, task.local_index_) = derivative_sum;
        }
      }
    }
  }

  // Forward 2D (i, j) interpolation from slice_input -> thread registers quadrature_values.
  // Internal barrier separates Stage J (slice_mixed write) and Stage I (slice_mixed read); no trailing barrier.
  template <int BatchRows, int InputRows, int TotalRows, int ElementBlock, int ThreadPerElement>
  [[gnu::always_inline]] static void interpolateSlice2d(
      const Device::ElementWorkItem<ElementBlock, ThreadPerElement>& work_item, const SharedBasis& shared_basis_1d,
      const Device::SharedMatrix<Real, InputRows, kSliceNodeNumber, ElementBlock>& slice_input,
      const Isize input_row_offset, Device::SharedMatrix<Real, BatchRows, kSliceMixedNumber, ElementBlock>& slice_mixed,
      const Isize output_row_offset, Device::StaticVector<Real, TotalRows>& quadrature_values) {
    if (work_item.isValid()) {
      constexpr Isize kTaskCount{BatchRows * kSliceMixedNumber};
      for (Isize task_index = work_item.local_thread_; task_index < kTaskCount; task_index += ThreadPerElement) {
        const TensorBatchTaskIndex task =
            FactorizedOperatorDeviceBase<VolumeElementTrait>::template decomposeBatchTask<BatchRows, kSliceMixedNumber>(
                task_index);
        const Isize node_i = task.local_index_ % VolumeElementTrait::kNodeNumber1d;
        const Isize quadrature_j = task.local_index_ / VolumeElementTrait::kNodeNumber1d;
        Real sum = 0.0_r;
#pragma unroll
        for (Isize node_j = 0; node_j < VolumeElementTrait::kNodeNumber1d; node_j++) {
          sum += shared_basis_1d.basis(quadrature_j, node_j) *
                 slice_input(input_row_offset + task.batch_row_, node_i + VolumeElementTrait::kNodeNumber1d * node_j);
        }
        slice_mixed(task.batch_row_, task.local_index_) = sum;
      }
    }
    work_item.barrier();
    if (work_item.isValid() && work_item.local_thread_ < kSliceQuadratureNumber) {
      const Isize quadrature_i = work_item.local_thread_ % VolumeElementTrait::kQuadratureNumber1d;
      const Isize quadrature_j = work_item.local_thread_ / VolumeElementTrait::kQuadratureNumber1d;
#pragma unroll
      for (Isize batch_row = 0; batch_row < BatchRows; batch_row++) {
        quadrature_values(output_row_offset + batch_row) = 0.0_r;
      }
#pragma unroll
      for (Isize node_i = 0; node_i < VolumeElementTrait::kNodeNumber1d; node_i++) {
        const Real basis_i = shared_basis_1d.basis(quadrature_i, node_i);
        const Isize mixed_column = node_i + VolumeElementTrait::kNodeNumber1d * quadrature_j;
#pragma unroll
        for (Isize batch_row = 0; batch_row < BatchRows; batch_row++) {
          quadrature_values(output_row_offset + batch_row) += basis_i * slice_mixed(batch_row, mixed_column);
        }
      }
    }
  }

  // Forward 2D (i, j) reference gradient from slice_input -> thread registers reference_gradient.
  // Single internal barrier; no trailing barrier.
  template <int BatchRows, int InputRows, int TotalRows, int ElementBlock, int ThreadPerElement>
  [[gnu::always_inline]] static void evaluateSliceReferenceGradient2d(
      const Device::ElementWorkItem<ElementBlock, ThreadPerElement>& work_item, const SharedBasis& shared_basis_1d,
      const Device::SharedMatrix<Real, InputRows, kSliceNodeNumber, ElementBlock>& slice_input,
      const Isize input_row_offset,
      Device::SharedMatrix<Real, (VolumeElementTrait::kDimension == 2) ? (2 * BatchRows) : (3 * BatchRows),
                           kSliceMixedNumber, ElementBlock>& slice_mixed,
      const Isize output_row_offset,
      Device::StaticMatrix<Real, TotalRows, VolumeElementTrait::kDimension>& reference_gradient) {
    if (work_item.isValid()) {
      constexpr Isize kTaskCount{BatchRows * kSliceMixedNumber};
      for (Isize task_index = work_item.local_thread_; task_index < kTaskCount; task_index += ThreadPerElement) {
        const TensorBatchTaskIndex task =
            FactorizedOperatorDeviceBase<VolumeElementTrait>::template decomposeBatchTask<BatchRows, kSliceMixedNumber>(
                task_index);
        const Isize node_i = task.local_index_ % VolumeElementTrait::kNodeNumber1d;
        const Isize quadrature_j = task.local_index_ / VolumeElementTrait::kNodeNumber1d;
        Real sum_basis_basis = 0.0_r;
        Real sum_basis_gradient = 0.0_r;
        [[maybe_unused]] Real sum_gradient_basis = 0.0_r;
#pragma unroll
        for (Isize node_j = 0; node_j < VolumeElementTrait::kNodeNumber1d; node_j++) {
          const Real basis_j = shared_basis_1d.basis(quadrature_j, node_j);
          const Real gradient_basis_j = shared_basis_1d.gradientBasis(quadrature_j, node_j);
          const Isize slice_node_index = node_i + VolumeElementTrait::kNodeNumber1d * node_j;
          const Real slice_value = slice_input(input_row_offset + task.batch_row_, slice_node_index);
          sum_basis_basis += basis_j * slice_value;
          sum_basis_gradient += gradient_basis_j * slice_value;
          if constexpr (VolumeElementTrait::kDimension == 3) {
            sum_gradient_basis +=
                basis_j * slice_input(input_row_offset + BatchRows + task.batch_row_, slice_node_index);
          }
        }
        slice_mixed(task.batch_row_, task.local_index_) = sum_basis_basis;
        slice_mixed(BatchRows + task.batch_row_, task.local_index_) = sum_basis_gradient;
        if constexpr (VolumeElementTrait::kDimension == 3) {
          slice_mixed(2 * BatchRows + task.batch_row_, task.local_index_) = sum_gradient_basis;
        }
      }
    }
    work_item.barrier();
    if (work_item.isValid() && work_item.local_thread_ < kSliceQuadratureNumber) {
      const Isize quadrature_i = work_item.local_thread_ % VolumeElementTrait::kQuadratureNumber1d;
      const Isize quadrature_j = work_item.local_thread_ / VolumeElementTrait::kQuadratureNumber1d;
#pragma unroll
      for (Isize batch_row = 0; batch_row < BatchRows; batch_row++) {
#pragma unroll
        for (Isize direction = 0; direction < VolumeElementTrait::kDimension; direction++) {
          reference_gradient(output_row_offset + batch_row, direction) = 0.0_r;
        }
      }
#pragma unroll
      for (Isize node_i = 0; node_i < VolumeElementTrait::kNodeNumber1d; node_i++) {
        const Isize mixed_column = node_i + VolumeElementTrait::kNodeNumber1d * quadrature_j;
        const Real gradient_basis_i = shared_basis_1d.gradientBasis(quadrature_i, node_i);
#pragma unroll
        for (Isize batch_row = 0; batch_row < BatchRows; batch_row++) {
          reference_gradient(output_row_offset + batch_row, 0) +=
              gradient_basis_i * slice_mixed(batch_row, mixed_column);
        }
        const Real basis_i = shared_basis_1d.basis(quadrature_i, node_i);
#pragma unroll
        for (Isize batch_row = 0; batch_row < BatchRows; batch_row++) {
          reference_gradient(output_row_offset + batch_row, 1) +=
              basis_i * slice_mixed(BatchRows + batch_row, mixed_column);
          if constexpr (VolumeElementTrait::kDimension == 3) {
            reference_gradient(output_row_offset + batch_row, 2) +=
                basis_i * slice_mixed(2 * BatchRows + batch_row, mixed_column);
          }
        }
      }
    }
  }

  template <int BatchRows, bool ComputeGradient, int TotalRows, int ElementBlock, int ThreadPerElement,
            typename SourceType, typename OutputContainer>
  [[gnu::always_inline]] static void evaluateSlice(
      const Device::ElementWorkItem<ElementBlock, ThreadPerElement>& work_item, const SharedBasis& shared_basis_1d,
      const SourceType& source, const TensorSliceWorkspace<VolumeElementTrait, ElementBlock>& workspace,
      [[maybe_unused]] const Isize quadrature_k, OutputContainer& output) {
    constexpr bool kFromShared{requires { SourceType::kElementBlock; }};
    static_assert(TotalRows % BatchRows == 0, "TotalRows must be divisible by BatchRows.");
    constexpr int kNodeRows{(ComputeGradient && VolumeElementTrait::kDimension == 3) ? (2 * BatchRows) : BatchRows};
    constexpr int kMixedRows = []() consteval -> int {
      if constexpr (!ComputeGradient) {
        return BatchRows;
      } else if constexpr (VolumeElementTrait::kDimension == 2) {
        return 2 * BatchRows;
      } else if constexpr (VolumeElementTrait::kDimension == 3) {
        return 3 * BatchRows;
      } else {
        static_assert(false, "Unsupported dimension.");
      }
    }();
    using NodeSlice = Device::SharedMatrix<Real, kNodeRows, kSliceNodeNumber, ElementBlock>;
    using MixedSlice = Device::SharedMatrix<Real, kMixedRows, kSliceMixedNumber, ElementBlock>;
    for (Isize row_offset = 0; row_offset < TotalRows; row_offset += BatchRows) {
      if constexpr (VolumeElementTrait::kDimension == 2 && kFromShared) {
        MixedSlice slice_mixed = workspace.template slice<kMixedRows, kSliceMixedNumber>(0);
        if constexpr (ComputeGradient) {
          evaluateSliceReferenceGradient2d<BatchRows>(work_item, shared_basis_1d, source, row_offset, slice_mixed,
                                                      row_offset, output);
        } else {
          interpolateSlice2d<BatchRows>(work_item, shared_basis_1d, source, row_offset, slice_mixed, row_offset,
                                        output);
        }
      } else {
        if constexpr (kFromShared) {
          extractSlice<BatchRows, ComputeGradient>(work_item, shared_basis_1d, source, workspace, quadrature_k,
                                                   row_offset);
        } else if (work_item.isValid()) {
          extractSlice<BatchRows, ComputeGradient>(work_item, shared_basis_1d, source.view(work_item.element_index_),
                                                   workspace, quadrature_k, row_offset);
        }
        work_item.barrier();
        const NodeSlice slice_node = workspace.template slice<kNodeRows, kSliceNodeNumber>(0);
        MixedSlice slice_mixed = workspace.template slice<kMixedRows, kSliceMixedNumber>(NodeSlice::kBufferSize);
        if constexpr (ComputeGradient) {
          evaluateSliceReferenceGradient2d<BatchRows>(work_item, shared_basis_1d, slice_node, 0, slice_mixed,
                                                      row_offset, output);
        } else {
          interpolateSlice2d<BatchRows>(work_item, shared_basis_1d, slice_node, 0, slice_mixed, row_offset, output);
        }
      }
      if constexpr (BatchRows < TotalRows) {
        if (row_offset + BatchRows < TotalRows) {
          work_item.barrier();
        }
      }
    }
  }

  // High-level forward slice evaluation across all TotalRows in BatchRows chunks (with inter-batch barriers, no
  // trailing barrier). 2D shared sources read directly without extraction; 3D and global sources extract first.
  template <int BatchRows, int TotalRows, int ElementBlock, int ThreadPerElement>
  [[gnu::always_inline]] static void evaluateSliceFromShared(
      const Device::ElementWorkItem<ElementBlock, ThreadPerElement>& work_item, const SharedBasis& shared_basis_1d,
      const Device::SharedMatrix<Real, TotalRows, VolumeElementTrait::kBasisFunctionNumber, ElementBlock>&
          shared_tensor,
      const TensorSliceWorkspace<VolumeElementTrait, ElementBlock>& workspace, const Isize quadrature_k,
      Device::StaticVector<Real, TotalRows>& quadrature_values) {
    evaluateSlice<BatchRows, false, TotalRows>(work_item, shared_basis_1d, shared_tensor, workspace, quadrature_k,
                                               quadrature_values);
  }

  template <int BatchRows, int TotalRows, int ElementBlock, int ThreadPerElement>
  [[gnu::always_inline]] static void evaluateSliceFromGlobal(
      const Device::ElementWorkItem<ElementBlock, ThreadPerElement>& work_item, const SharedBasis& shared_basis_1d,
      const Device::ArrayView<const Real, TotalRows, VolumeElementTrait::kBasisFunctionNumber> global_gmsh_array,
      const TensorSliceWorkspace<VolumeElementTrait, ElementBlock>& workspace, const Isize quadrature_k,
      Device::StaticVector<Real, TotalRows>& quadrature_values) {
    evaluateSlice<BatchRows, false, TotalRows>(work_item, shared_basis_1d, global_gmsh_array, workspace, quadrature_k,
                                               quadrature_values);
  }

  template <int BatchRows, int TotalRows, int ElementBlock, int ThreadPerElement>
  [[gnu::always_inline]] static void evaluateSliceReferenceGradientFromShared(
      const Device::ElementWorkItem<ElementBlock, ThreadPerElement>& work_item, const SharedBasis& shared_basis_1d,
      const Device::SharedMatrix<Real, TotalRows, VolumeElementTrait::kBasisFunctionNumber, ElementBlock>&
          shared_tensor,
      const TensorSliceWorkspace<VolumeElementTrait, ElementBlock>& workspace, const Isize quadrature_k,
      Device::StaticMatrix<Real, TotalRows, VolumeElementTrait::kDimension>& reference_gradient) {
    evaluateSlice<BatchRows, true, TotalRows>(work_item, shared_basis_1d, shared_tensor, workspace, quadrature_k,
                                              reference_gradient);
  }

  template <int BatchRows, int TotalRows, int ElementBlock, int ThreadPerElement>
  [[gnu::always_inline]] static void evaluateSliceReferenceGradientFromGlobal(
      const Device::ElementWorkItem<ElementBlock, ThreadPerElement>& work_item, const SharedBasis& shared_basis_1d,
      const Device::ArrayView<const Real, TotalRows, VolumeElementTrait::kBasisFunctionNumber> global_gmsh_array,
      const TensorSliceWorkspace<VolumeElementTrait, ElementBlock>& workspace, const Isize quadrature_k,
      Device::StaticMatrix<Real, TotalRows, VolumeElementTrait::kDimension>& reference_gradient) {
    evaluateSlice<BatchRows, true, TotalRows>(work_item, shared_basis_1d, global_gmsh_array, workspace, quadrature_k,
                                              reference_gradient);
  }

  // Backward value projection from pre-populated and synchronized BackwardValueQuadratureSlice into registers.
  // Only internal write-to-read barriers are placed; caller owns barrier before overwriting workspace.
  template <int BatchRows, int TotalRows, int NodesPerThread, int ElementBlock, int ThreadPerElement>
  [[gnu::always_inline]] static void projectSliceValueAndAccumulate(
      const Device::ElementWorkItem<ElementBlock, ThreadPerElement>& work_item, const SharedBasis& shared_basis_1d,
      const TensorSliceWorkspace<VolumeElementTrait, ElementBlock>& workspace,
      [[maybe_unused]] const Isize quadrature_k, const Isize row_offset,
      Device::StaticMatrix<Real, TotalRows, NodesPerThread>& residual_accumulator) {
    using QuadratureSlice =
        TensorSliceWorkspace<VolumeElementTrait, ElementBlock>::template BackwardValueQuadratureSlice<BatchRows>;
    const QuadratureSlice slice_quadrature = workspace.template backwardValueQuadratureSlice<BatchRows>();
    Device::SharedMatrix<Real, BatchRows, kSliceMixedNumber, ElementBlock> slice_mixed =
        workspace.template slice<BatchRows, kSliceMixedNumber>(QuadratureSlice::kBufferSize);
    if (work_item.isValid()) {
      constexpr Isize kStage1Tasks{BatchRows * kSliceMixedNumber};
      for (Isize task_index = work_item.local_thread_; task_index < kStage1Tasks; task_index += ThreadPerElement) {
        const TensorBatchTaskIndex task =
            FactorizedOperatorDeviceBase<VolumeElementTrait>::template decomposeBatchTask<BatchRows, kSliceMixedNumber>(
                task_index);
        const Isize node_i = task.local_index_ % VolumeElementTrait::kNodeNumber1d;
        const Isize quadrature_j = task.local_index_ / VolumeElementTrait::kNodeNumber1d;
        Real sum = 0.0_r;
#pragma unroll
        for (Isize quadrature_i = 0; quadrature_i < VolumeElementTrait::kQuadratureNumber1d; quadrature_i++) {
          sum +=
              shared_basis_1d.basis(quadrature_i, node_i) *
              slice_quadrature(task.batch_row_, quadrature_i + VolumeElementTrait::kQuadratureNumber1d * quadrature_j);
        }
        slice_mixed(task.batch_row_, task.local_index_) = sum;
      }
    }
    work_item.barrier();
    if constexpr (VolumeElementTrait::kDimension == 2) {
      if (work_item.isValid()) {
#pragma unroll
        for (Isize local_column = 0; local_column < NodesPerThread; local_column++) {
          const Isize tensor_node = work_item.local_thread_ + local_column * ThreadPerElement;
          if (tensor_node < kSliceNodeNumber) {
            const Isize node_i = tensor_node % VolumeElementTrait::kNodeNumber1d;
            const Isize node_j = tensor_node / VolumeElementTrait::kNodeNumber1d;
#pragma unroll
            for (Isize quadrature_j = 0; quadrature_j < VolumeElementTrait::kQuadratureNumber1d; quadrature_j++) {
              const Real basis_j = shared_basis_1d.basis(quadrature_j, node_j);
              const Isize mixed_column = node_i + VolumeElementTrait::kNodeNumber1d * quadrature_j;
#pragma unroll
              for (Isize batch_row = 0; batch_row < BatchRows; batch_row++) {
                residual_accumulator(row_offset + batch_row, local_column) +=
                    basis_j * slice_mixed(batch_row, mixed_column);
              }
            }
          }
        }
      }
    } else if constexpr (VolumeElementTrait::kDimension == 3) {
      Device::SharedMatrix<Real, BatchRows, kSliceNodeNumber, ElementBlock> slice_output =
          workspace.template reuse<BatchRows, kSliceNodeNumber>(slice_quadrature);
      if (work_item.isValid()) {
        constexpr Isize kStage2Tasks{BatchRows * kSliceNodeNumber};
        for (Isize task_index = work_item.local_thread_; task_index < kStage2Tasks; task_index += ThreadPerElement) {
          const TensorBatchTaskIndex task = FactorizedOperatorDeviceBase<
              VolumeElementTrait>::template decomposeBatchTask<BatchRows, kSliceNodeNumber>(task_index);
          const Isize node_i = task.local_index_ % VolumeElementTrait::kNodeNumber1d;
          const Isize node_j = task.local_index_ / VolumeElementTrait::kNodeNumber1d;
          Real sum = 0.0_r;
#pragma unroll
          for (Isize quadrature_j = 0; quadrature_j < VolumeElementTrait::kQuadratureNumber1d; quadrature_j++) {
            sum += shared_basis_1d.basis(quadrature_j, node_j) *
                   slice_mixed(task.batch_row_, node_i + VolumeElementTrait::kNodeNumber1d * quadrature_j);
          }
          slice_output(task.batch_row_, task.local_index_) = sum;
        }
      }
      work_item.barrier();
      if (work_item.isValid()) {
#pragma unroll
        for (Isize local_column = 0; local_column < NodesPerThread; local_column++) {
          const Isize tensor_node = work_item.local_thread_ + local_column * ThreadPerElement;
          if (tensor_node < VolumeElementTrait::kBasisFunctionNumber) {
            const Isize slice_node_index = tensor_node % kSliceNodeNumber;
            const Isize node_k = tensor_node / kSliceNodeNumber;
            const Real basis_k = shared_basis_1d.basis(quadrature_k, node_k);
#pragma unroll
            for (Isize batch_row = 0; batch_row < BatchRows; batch_row++) {
              residual_accumulator(row_offset + batch_row, local_column) +=
                  basis_k * slice_output(batch_row, slice_node_index);
            }
          }
        }
      }
    }
  }

  // Backward flux (+ optional source) projection from pre-populated and synchronized BackwardFluxQuadratureSlice into
  // registers. Only internal write-to-read barriers are placed; caller owns barrier before overwriting workspace.
  template <int BatchRows, bool HasSourceTerm, int TotalRows, int NodesPerThread, int ElementBlock,
            int ThreadPerElement>
  [[gnu::always_inline]] static void projectSliceFluxAndAccumulate(
      const Device::ElementWorkItem<ElementBlock, ThreadPerElement>& work_item, const SharedBasis& shared_basis_1d,
      const TensorSliceWorkspace<VolumeElementTrait, ElementBlock>& workspace,
      [[maybe_unused]] const Isize quadrature_k, const Isize row_offset,
      Device::StaticMatrix<Real, TotalRows, NodesPerThread>& residual_accumulator) {
    using QuadratureSlice =
        TensorSliceWorkspace<VolumeElementTrait, ElementBlock>::template BackwardFluxQuadratureSlice<BatchRows,
                                                                                                     HasSourceTerm>;
    const QuadratureSlice slice_quadrature = workspace.template backwardFluxQuadratureSlice<BatchRows, HasSourceTerm>();
    Device::SharedMatrix<Real, VolumeElementTrait::kDimension * BatchRows, kSliceMixedNumber, ElementBlock>
        slice_mixed = workspace.template slice<VolumeElementTrait::kDimension * BatchRows, kSliceMixedNumber>(
            QuadratureSlice::kBufferSize);
    if (work_item.isValid()) {
      constexpr Isize kStage1Tasks{BatchRows * kSliceMixedNumber};
      for (Isize task_index = work_item.local_thread_; task_index < kStage1Tasks; task_index += ThreadPerElement) {
        const TensorBatchTaskIndex task =
            FactorizedOperatorDeviceBase<VolumeElementTrait>::template decomposeBatchTask<BatchRows, kSliceMixedNumber>(
                task_index);
        const Isize node_i = task.local_index_ % VolumeElementTrait::kNodeNumber1d;
        const Isize quadrature_j = task.local_index_ / VolumeElementTrait::kNodeNumber1d;
        Real axis_x = 0.0_r;
        Real axis_y = 0.0_r;
        [[maybe_unused]] Real axis_z = 0.0_r;
#pragma unroll
        for (Isize quadrature_i = 0; quadrature_i < VolumeElementTrait::kQuadratureNumber1d; quadrature_i++) {
          const Real basis_i = shared_basis_1d.basis(quadrature_i, node_i);
          const Real gradient_basis_i = shared_basis_1d.gradientBasis(quadrature_i, node_i);
          const Isize quadrature_column = quadrature_i + VolumeElementTrait::kQuadratureNumber1d * quadrature_j;
          axis_x += gradient_basis_i * slice_quadrature(task.batch_row_, quadrature_column);
          if constexpr (HasSourceTerm) {
            axis_x += basis_i *
                      slice_quadrature(VolumeElementTrait::kDimension * BatchRows + task.batch_row_, quadrature_column);
          }
          axis_y += basis_i * slice_quadrature(BatchRows + task.batch_row_, quadrature_column);
          if constexpr (VolumeElementTrait::kDimension == 3) {
            axis_z += basis_i * slice_quadrature(2 * BatchRows + task.batch_row_, quadrature_column);
          }
        }
        slice_mixed(task.batch_row_, task.local_index_) = axis_x;
        slice_mixed(BatchRows + task.batch_row_, task.local_index_) = axis_y;
        if constexpr (VolumeElementTrait::kDimension == 3) {
          slice_mixed(2 * BatchRows + task.batch_row_, task.local_index_) = axis_z;
        }
      }
    }
    work_item.barrier();
    if constexpr (VolumeElementTrait::kDimension == 2) {
      if (work_item.isValid()) {
#pragma unroll
        for (Isize local_column = 0; local_column < NodesPerThread; local_column++) {
          const Isize tensor_node = work_item.local_thread_ + local_column * ThreadPerElement;
          if (tensor_node < kSliceNodeNumber) {
            const Isize node_i = tensor_node % VolumeElementTrait::kNodeNumber1d;
            const Isize node_j = tensor_node / VolumeElementTrait::kNodeNumber1d;
#pragma unroll
            for (Isize quadrature_j = 0; quadrature_j < VolumeElementTrait::kQuadratureNumber1d; quadrature_j++) {
              const Real basis_j = shared_basis_1d.basis(quadrature_j, node_j);
              const Real gradient_basis_j = shared_basis_1d.gradientBasis(quadrature_j, node_j);
              const Isize mixed_column = node_i + VolumeElementTrait::kNodeNumber1d * quadrature_j;
#pragma unroll
              for (Isize batch_row = 0; batch_row < BatchRows; batch_row++) {
                residual_accumulator(row_offset + batch_row, local_column) +=
                    basis_j * slice_mixed(batch_row, mixed_column) +
                    gradient_basis_j * slice_mixed(BatchRows + batch_row, mixed_column);
              }
            }
          }
        }
      }
    } else if constexpr (VolumeElementTrait::kDimension == 3) {
      Device::SharedMatrix<Real, 2 * BatchRows, kSliceNodeNumber, ElementBlock> slice_output =
          workspace.template reuse<2 * BatchRows, kSliceNodeNumber>(slice_quadrature);
      if (work_item.isValid()) {
        constexpr Isize kStage2Tasks{BatchRows * kSliceNodeNumber};
        for (Isize task_index = work_item.local_thread_; task_index < kStage2Tasks; task_index += ThreadPerElement) {
          const TensorBatchTaskIndex task = FactorizedOperatorDeviceBase<
              VolumeElementTrait>::template decomposeBatchTask<BatchRows, kSliceNodeNumber>(task_index);
          const Isize node_i = task.local_index_ % VolumeElementTrait::kNodeNumber1d;
          const Isize node_j = task.local_index_ / VolumeElementTrait::kNodeNumber1d;
          Real plane_xy = 0.0_r;
          Real plane_z = 0.0_r;
#pragma unroll
          for (Isize quadrature_j = 0; quadrature_j < VolumeElementTrait::kQuadratureNumber1d; quadrature_j++) {
            const Real basis_j = shared_basis_1d.basis(quadrature_j, node_j);
            const Real gradient_basis_j = shared_basis_1d.gradientBasis(quadrature_j, node_j);
            const Isize mixed_column = node_i + VolumeElementTrait::kNodeNumber1d * quadrature_j;
            plane_xy += basis_j * slice_mixed(task.batch_row_, mixed_column) +
                        gradient_basis_j * slice_mixed(BatchRows + task.batch_row_, mixed_column);
            plane_z += basis_j * slice_mixed(2 * BatchRows + task.batch_row_, mixed_column);
          }
          slice_output(task.batch_row_, task.local_index_) = plane_xy;
          slice_output(BatchRows + task.batch_row_, task.local_index_) = plane_z;
        }
      }
      work_item.barrier();
      if (work_item.isValid()) {
#pragma unroll
        for (Isize local_column = 0; local_column < NodesPerThread; local_column++) {
          const Isize tensor_node = work_item.local_thread_ + local_column * ThreadPerElement;
          if (tensor_node < VolumeElementTrait::kBasisFunctionNumber) {
            const Isize slice_node_index = tensor_node % kSliceNodeNumber;
            const Isize node_k = tensor_node / kSliceNodeNumber;
            const Real basis_k = shared_basis_1d.basis(quadrature_k, node_k);
            const Real gradient_basis_k = shared_basis_1d.gradientBasis(quadrature_k, node_k);
#pragma unroll
            for (Isize batch_row = 0; batch_row < BatchRows; batch_row++) {
              residual_accumulator(row_offset + batch_row, local_column) +=
                  basis_k * slice_output(batch_row, slice_node_index) +
                  gradient_basis_k * slice_output(BatchRows + batch_row, slice_node_index);
            }
          }
        }
      }
    }
  }
};

// Device 2D-Slice Streaming semi-tensor-product primitives for Prism (Tri x Line across k_q slices).
// Each triangular cross-section contracts directly without a mixed intermediate buffer, requiring only one internal
// barrier in forward evaluation and one internal barrier in backward projection.
template <typename VolumeElementTrait>
  requires IsSemiTensorProductElement<VolumeElementTrait>
struct TensorOperatorDevice<VolumeElementTrait> : FactorizedOperatorDeviceBase<VolumeElementTrait> {
  using FactorizedOperatorDeviceBase<VolumeElementTrait>::kSliceNodeNumber;
  using FactorizedOperatorDeviceBase<VolumeElementTrait>::kSliceQuadratureNumber;
  using FactorizedOperatorDeviceBase<VolumeElementTrait>::decomposeBatchTask;

  using SharedBasis =
      Device::SharedSemiTensorBasis<Real, VolumeElementTrait::kQuadratureNumber1d, VolumeElementTrait::kNodeNumber1d,
                                    VolumeElementTrait::kQuadratureNumberTri, VolumeElementTrait::kNodeNumberTri>;

  template <int BatchRows, bool ComputeZDerivative, typename SourceMatrix, int ElementBlock, int ThreadPerElement>
  [[gnu::always_inline]] static void extractSlice(
      const Device::ElementWorkItem<ElementBlock, ThreadPerElement>& work_item, const SharedBasis& shared_basis,
      const SourceMatrix& source, const TensorSliceWorkspace<VolumeElementTrait, ElementBlock>& workspace,
      const Isize quadrature_k, const Isize row_offset = 0) {
    constexpr bool kFromShared{requires { SourceMatrix::kElementBlock; }};
    if (!work_item.isValid()) {
      return;
    }
    constexpr int kOutputRows{ComputeZDerivative ? (2 * BatchRows) : BatchRows};
    Device::SharedMatrix<Real, kOutputRows, kSliceNodeNumber, ElementBlock> slice_node =
        workspace.template slice<kOutputRows, kSliceNodeNumber>();
    constexpr Isize kTaskCount{BatchRows * kSliceNodeNumber};
    for (Isize task_index = work_item.local_thread_; task_index < kTaskCount; task_index += ThreadPerElement) {
      const TensorBatchTaskIndex task =
          FactorizedOperatorDeviceBase<VolumeElementTrait>::template decomposeBatchTask<BatchRows, kSliceNodeNumber,
                                                                                        !kFromShared>(task_index);
      const Isize source_row = row_offset + task.batch_row_;
      Real value_sum = 0.0_r;
      [[maybe_unused]] Real derivative_sum = 0.0_r;
#pragma unroll
      for (Isize node_k = 0; node_k < VolumeElementTrait::kNodeNumber1d; node_k++) {
        const Isize semi_tensor_node = task.local_index_ + node_k * kSliceNodeNumber;
        Real node_value = 0.0_r;
        if constexpr (kFromShared) {
          node_value = source(source_row, semi_tensor_node);
        } else {
          const Isize gmsh_node =
              static_cast<Isize>(VolumeElementTrait::kTensorToGmshNodeIndex[static_cast<Usize>(semi_tensor_node)]);
          node_value = source(source_row, gmsh_node);
        }
        value_sum += shared_basis.basis1d(quadrature_k, node_k) * node_value;
        if constexpr (ComputeZDerivative) {
          derivative_sum += shared_basis.gradientBasis1d(quadrature_k, node_k) * node_value;
        }
      }
      slice_node(task.batch_row_, task.local_index_) = value_sum;
      if constexpr (ComputeZDerivative) {
        slice_node(BatchRows + task.batch_row_, task.local_index_) = derivative_sum;
      }
    }
  }

  template <int BatchRows, bool ComputeGradient, int TotalRows, int ElementBlock, int ThreadPerElement,
            typename SourceType, typename OutputContainer>
  [[gnu::always_inline]] static void evaluateSlice(
      const Device::ElementWorkItem<ElementBlock, ThreadPerElement>& work_item, const SharedBasis& shared_basis,
      const SourceType& source, const TensorSliceWorkspace<VolumeElementTrait, ElementBlock>& workspace,
      const Isize quadrature_k, OutputContainer& output) {
    constexpr bool kFromShared{requires { SourceType::kElementBlock; }};
    static_assert(TotalRows % BatchRows == 0, "TotalRows must be divisible by BatchRows.");
    constexpr int kNodeRows{ComputeGradient ? (2 * BatchRows) : BatchRows};
    using NodeSlice = Device::SharedMatrix<Real, kNodeRows, kSliceNodeNumber, ElementBlock>;
    for (Isize row_offset = 0; row_offset < TotalRows; row_offset += BatchRows) {
      if constexpr (kFromShared) {
        extractSlice<BatchRows, ComputeGradient>(work_item, shared_basis, source, workspace, quadrature_k, row_offset);
      } else if (work_item.isValid()) {
        extractSlice<BatchRows, ComputeGradient>(work_item, shared_basis, source.view(work_item.element_index_),
                                                 workspace, quadrature_k, row_offset);
      }
      work_item.barrier();
      if (work_item.isValid() && work_item.local_thread_ < kSliceQuadratureNumber) {
        const NodeSlice slice_node = workspace.template slice<kNodeRows, kSliceNodeNumber>(0);
        const Isize quadrature_tri = work_item.local_thread_;
        if constexpr (ComputeGradient) {
#pragma unroll
          for (Isize batch_row = 0; batch_row < BatchRows; batch_row++) {
#pragma unroll
            for (Isize direction = 0; direction < VolumeElementTrait::kDimension; direction++) {
              output(row_offset + batch_row, direction) = 0.0_r;
            }
          }
#pragma clang loop unroll_count(4)
          for (Isize node_tri = 0; node_tri < kSliceNodeNumber; node_tri++) {
            const Real gradient_u = shared_basis.gradientBasisTriU(quadrature_tri, node_tri);
            const Real gradient_v = shared_basis.gradientBasisTriV(quadrature_tri, node_tri);
            const Real basis_tri = shared_basis.basisTri(quadrature_tri, node_tri);
#pragma unroll
            for (Isize batch_row = 0; batch_row < BatchRows; batch_row++) {
              const Real slice_value = slice_node(batch_row, node_tri);
              const Real slice_z_derivative = slice_node(BatchRows + batch_row, node_tri);
              output(row_offset + batch_row, 0) += gradient_u * slice_value;
              output(row_offset + batch_row, 1) += gradient_v * slice_value;
              output(row_offset + batch_row, 2) += basis_tri * slice_z_derivative;
            }
          }
        } else {
#pragma unroll
          for (Isize batch_row = 0; batch_row < BatchRows; batch_row++) {
            output(row_offset + batch_row) = 0.0_r;
          }
#pragma clang loop unroll_count(4)
          for (Isize node_tri = 0; node_tri < kSliceNodeNumber; node_tri++) {
            const Real basis_tri = shared_basis.basisTri(quadrature_tri, node_tri);
#pragma unroll
            for (Isize batch_row = 0; batch_row < BatchRows; batch_row++) {
              output(row_offset + batch_row) += basis_tri * slice_node(batch_row, node_tri);
            }
          }
        }
      }
      if constexpr (BatchRows < TotalRows) {
        if (row_offset + BatchRows < TotalRows) {
          work_item.barrier();
        }
      }
    }
  }

  template <int BatchRows, int TotalRows, int ElementBlock, int ThreadPerElement>
  [[gnu::always_inline]] static void evaluateSliceFromShared(
      const Device::ElementWorkItem<ElementBlock, ThreadPerElement>& work_item, const SharedBasis& shared_basis,
      const Device::SharedMatrix<Real, TotalRows, VolumeElementTrait::kBasisFunctionNumber, ElementBlock>&
          shared_semi_tensor,
      const TensorSliceWorkspace<VolumeElementTrait, ElementBlock>& workspace, const Isize quadrature_k,
      Device::StaticVector<Real, TotalRows>& quadrature_values) {
    evaluateSlice<BatchRows, false, TotalRows>(work_item, shared_basis, shared_semi_tensor, workspace, quadrature_k,
                                               quadrature_values);
  }

  template <int BatchRows, int TotalRows, int ElementBlock, int ThreadPerElement>
  [[gnu::always_inline]] static void evaluateSliceFromGlobal(
      const Device::ElementWorkItem<ElementBlock, ThreadPerElement>& work_item, const SharedBasis& shared_basis,
      const Device::ArrayView<const Real, TotalRows, VolumeElementTrait::kBasisFunctionNumber> global_gmsh_array,
      const TensorSliceWorkspace<VolumeElementTrait, ElementBlock>& workspace, const Isize quadrature_k,
      Device::StaticVector<Real, TotalRows>& quadrature_values) {
    evaluateSlice<BatchRows, false, TotalRows>(work_item, shared_basis, global_gmsh_array, workspace, quadrature_k,
                                               quadrature_values);
  }

  template <int BatchRows, int TotalRows, int ElementBlock, int ThreadPerElement>
  [[gnu::always_inline]] static void evaluateSliceReferenceGradientFromShared(
      const Device::ElementWorkItem<ElementBlock, ThreadPerElement>& work_item, const SharedBasis& shared_basis,
      const Device::SharedMatrix<Real, TotalRows, VolumeElementTrait::kBasisFunctionNumber, ElementBlock>&
          shared_semi_tensor,
      const TensorSliceWorkspace<VolumeElementTrait, ElementBlock>& workspace, const Isize quadrature_k,
      Device::StaticMatrix<Real, TotalRows, VolumeElementTrait::kDimension>& reference_gradient) {
    evaluateSlice<BatchRows, true, TotalRows>(work_item, shared_basis, shared_semi_tensor, workspace, quadrature_k,
                                              reference_gradient);
  }

  template <int BatchRows, int TotalRows, int ElementBlock, int ThreadPerElement>
  [[gnu::always_inline]] static void evaluateSliceReferenceGradientFromGlobal(
      const Device::ElementWorkItem<ElementBlock, ThreadPerElement>& work_item, const SharedBasis& shared_basis,
      const Device::ArrayView<const Real, TotalRows, VolumeElementTrait::kBasisFunctionNumber> global_gmsh_array,
      const TensorSliceWorkspace<VolumeElementTrait, ElementBlock>& workspace, const Isize quadrature_k,
      Device::StaticMatrix<Real, TotalRows, VolumeElementTrait::kDimension>& reference_gradient) {
    evaluateSlice<BatchRows, true, TotalRows>(work_item, shared_basis, global_gmsh_array, workspace, quadrature_k,
                                              reference_gradient);
  }

  template <int BatchRows, int TotalRows, int NodesPerThread, int ElementBlock, int ThreadPerElement>
  [[gnu::always_inline]] static void projectSliceValueAndAccumulate(
      const Device::ElementWorkItem<ElementBlock, ThreadPerElement>& work_item, const SharedBasis& shared_basis,
      const TensorSliceWorkspace<VolumeElementTrait, ElementBlock>& workspace, const Isize quadrature_k,
      const Isize row_offset, Device::StaticMatrix<Real, TotalRows, NodesPerThread>& residual_accumulator) {
    using QuadratureSlice =
        TensorSliceWorkspace<VolumeElementTrait, ElementBlock>::template BackwardValueQuadratureSlice<BatchRows>;
    const QuadratureSlice slice_quadrature = workspace.template backwardValueQuadratureSlice<BatchRows>();
    Device::SharedMatrix<Real, BatchRows, kSliceNodeNumber, ElementBlock> slice_output =
        workspace.template slice<BatchRows, kSliceNodeNumber>(QuadratureSlice::kBufferSize);
    if (work_item.isValid()) {
      constexpr Isize kStageTasks{BatchRows * kSliceNodeNumber};
      for (Isize task_index = work_item.local_thread_; task_index < kStageTasks; task_index += ThreadPerElement) {
        const TensorBatchTaskIndex task =
            FactorizedOperatorDeviceBase<VolumeElementTrait>::template decomposeBatchTask<BatchRows, kSliceNodeNumber>(
                task_index);
        const Isize node_tri = task.local_index_;
        Real sum = 0.0_r;
#pragma clang loop unroll_count(4)
        for (Isize quadrature_tri = 0; quadrature_tri < kSliceQuadratureNumber; quadrature_tri++) {
          sum += shared_basis.basisTri(quadrature_tri, node_tri) * slice_quadrature(task.batch_row_, quadrature_tri);
        }
        slice_output(task.batch_row_, node_tri) = sum;
      }
    }
    work_item.barrier();
    if (work_item.isValid()) {
#pragma unroll
      for (Isize local_column = 0; local_column < NodesPerThread; local_column++) {
        const Isize semi_tensor_node = work_item.local_thread_ + local_column * ThreadPerElement;
        if (semi_tensor_node < VolumeElementTrait::kBasisFunctionNumber) {
          const Isize node_tri = semi_tensor_node % kSliceNodeNumber;
          const Isize node_k = semi_tensor_node / kSliceNodeNumber;
          const Real basis_k = shared_basis.basis1d(quadrature_k, node_k);
#pragma unroll
          for (Isize batch_row = 0; batch_row < BatchRows; batch_row++) {
            residual_accumulator(row_offset + batch_row, local_column) += basis_k * slice_output(batch_row, node_tri);
          }
        }
      }
    }
  }

  template <int BatchRows, bool HasSourceTerm, int TotalRows, int NodesPerThread, int ElementBlock,
            int ThreadPerElement>
  [[gnu::always_inline]] static void projectSliceFluxAndAccumulate(
      const Device::ElementWorkItem<ElementBlock, ThreadPerElement>& work_item, const SharedBasis& shared_basis,
      const TensorSliceWorkspace<VolumeElementTrait, ElementBlock>& workspace, const Isize quadrature_k,
      const Isize row_offset, Device::StaticMatrix<Real, TotalRows, NodesPerThread>& residual_accumulator) {
    using QuadratureSlice =
        TensorSliceWorkspace<VolumeElementTrait, ElementBlock>::template BackwardFluxQuadratureSlice<BatchRows,
                                                                                                     HasSourceTerm>;
    const QuadratureSlice slice_quadrature = workspace.template backwardFluxQuadratureSlice<BatchRows, HasSourceTerm>();
    Device::SharedMatrix<Real, 2 * BatchRows, kSliceNodeNumber, ElementBlock> slice_output =
        workspace.template slice<2 * BatchRows, kSliceNodeNumber>(QuadratureSlice::kBufferSize);
    if (work_item.isValid()) {
      constexpr Isize kStageTasks{BatchRows * kSliceNodeNumber};
      for (Isize task_index = work_item.local_thread_; task_index < kStageTasks; task_index += ThreadPerElement) {
        const TensorBatchTaskIndex task =
            FactorizedOperatorDeviceBase<VolumeElementTrait>::template decomposeBatchTask<BatchRows, kSliceNodeNumber>(
                task_index);
        const Isize node_tri = task.local_index_;
        Real plane_uv = 0.0_r;
        Real plane_w = 0.0_r;
#pragma clang loop unroll_count(4)
        for (Isize quadrature_tri = 0; quadrature_tri < kSliceQuadratureNumber; quadrature_tri++) {
          const Real basis_tri = shared_basis.basisTri(quadrature_tri, node_tri);
          const Real gradient_u = shared_basis.gradientBasisTriU(quadrature_tri, node_tri);
          const Real gradient_v = shared_basis.gradientBasisTriV(quadrature_tri, node_tri);
          plane_uv += gradient_u * slice_quadrature(task.batch_row_, quadrature_tri) +
                      gradient_v * slice_quadrature(BatchRows + task.batch_row_, quadrature_tri);
          if constexpr (HasSourceTerm) {
            plane_uv += basis_tri *
                        slice_quadrature(VolumeElementTrait::kDimension * BatchRows + task.batch_row_, quadrature_tri);
          }
          plane_w += basis_tri * slice_quadrature(2 * BatchRows + task.batch_row_, quadrature_tri);
        }
        slice_output(task.batch_row_, node_tri) = plane_uv;
        slice_output(BatchRows + task.batch_row_, node_tri) = plane_w;
      }
    }
    work_item.barrier();
    if (work_item.isValid()) {
#pragma unroll
      for (Isize local_column = 0; local_column < NodesPerThread; local_column++) {
        const Isize semi_tensor_node = work_item.local_thread_ + local_column * ThreadPerElement;
        if (semi_tensor_node < VolumeElementTrait::kBasisFunctionNumber) {
          const Isize node_tri = semi_tensor_node % kSliceNodeNumber;
          const Isize node_k = semi_tensor_node / kSliceNodeNumber;
          const Real basis_k = shared_basis.basis1d(quadrature_k, node_k);
          const Real gradient_basis_k = shared_basis.gradientBasis1d(quadrature_k, node_k);
#pragma unroll
          for (Isize batch_row = 0; batch_row < BatchRows; batch_row++) {
            residual_accumulator(row_offset + batch_row, local_column) +=
                basis_k * slice_output(batch_row, node_tri) +
                gradient_basis_k * slice_output(BatchRows + batch_row, node_tri);
          }
        }
      }
    }
  }
};

template <typename VolumeElementTrait, int ConservedVariableNumber, bool HasGradient, bool HasSourceTerm,
          bool IsAffine = false>
  requires IsFactorizedElement<VolumeElementTrait>
struct TensorVolumeQuadraturePlan {
  using Operator = TensorOperatorDevice<VolumeElementTrait>;
  using WorkGroup = Device::FactorizedVolumeWorkGroup<VolumeElementTrait>;
  using SharedBasis = Operator::SharedBasis;
  using SharedConservedVariable =
      Device::SharedMatrix<Real, ConservedVariableNumber, VolumeElementTrait::kBasisFunctionNumber,
                           WorkGroup::kElementBlock>;
  static constexpr int kNodesPerThread{WorkGroup::getColumnsPerThread(VolumeElementTrait::kBasisFunctionNumber)};
  static constexpr Usize kWeight1dOffset{SharedBasis::kBufferSize};
  static constexpr Usize kWeight1dSize{IsAffine ? static_cast<Usize>(VolumeElementTrait::kQuadratureNumber1d)
                                                : Usize{0}};
  static constexpr Usize kWeightTriOffset{kWeight1dOffset + kWeight1dSize};
  static constexpr Usize kWeightTriSize = []() consteval -> Usize {
    if constexpr (IsAffine && IsSemiTensorProductElement<VolumeElementTrait>) {
      return static_cast<Usize>(VolumeElementTrait::kQuadratureNumberTri);
    } else {
      return Usize{0};
    }
  }();
  static constexpr Usize kFixedHeaderSize{kWeightTriOffset + kWeightTriSize};
  static constexpr Usize kFixedHeaderBytes{kFixedHeaderSize * sizeof(Real)};

  static constexpr Usize kFullForwardConservedScratchSize{
      Operator::template forwardValueScratchSize<ConservedVariableNumber, WorkGroup::kElementBlock>()};
  static constexpr Usize kFullForwardRotationScratchSize{
      Operator::template forwardValueScratchSize<VolumeElementTrait::kDimension, WorkGroup::kElementBlock>()};
  static constexpr Usize kFullForwardGradientScratchSize{
      HasGradient ? Operator::template forwardValueScratchSize<ConservedVariableNumber * VolumeElementTrait::kDimension,
                                                               WorkGroup::kElementBlock>()
                  : 0};
  static constexpr Usize kFullBackwardFluxScratchSize{
      Operator::template backwardFluxScratchSize<ConservedVariableNumber, HasSourceTerm, WorkGroup::kElementBlock>()};
  static constexpr Usize kFullSliceBytes{std::max({kFullForwardConservedScratchSize, kFullForwardRotationScratchSize,
                                                   kFullForwardGradientScratchSize, kFullBackwardFluxScratchSize}) *
                                         sizeof(Real)};
  static constexpr bool kCanStageConservedVariable{
      Device::canStageTensorFieldInShared(kFixedHeaderBytes, SharedConservedVariable::kBufferBytes, kFullSliceBytes)};
  static constexpr Usize kConservedVariableOffset{kFixedHeaderSize};
  static constexpr Usize kScratchOffset{kFixedHeaderSize +
                                        (kCanStageConservedVariable ? SharedConservedVariable::kBufferSize : 0)};
  static constexpr Usize kAvailableSliceBytes{Device::kTensorSharedMemoryBudget - kScratchOffset * sizeof(Real)};
  static constexpr int kConservedForwardBatch{
      Device::getTensorSliceBatchSize<ConservedVariableNumber, Operator::kForwardValueScalarsPerRow,
                                      WorkGroup::kElementBlock>(kAvailableSliceBytes)};
  static constexpr int kRotationForwardBatch{
      Device::getTensorSliceBatchSize<VolumeElementTrait::kDimension, Operator::kForwardValueScalarsPerRow,
                                      WorkGroup::kElementBlock>(kAvailableSliceBytes)};
  static constexpr int kGradientForwardBatch{
      HasGradient ? Device::getTensorSliceBatchSize<ConservedVariableNumber * VolumeElementTrait::kDimension,
                                                    Operator::kForwardValueScalarsPerRow, WorkGroup::kElementBlock>(
                        kAvailableSliceBytes)
                  : 1};
  static constexpr int kFluxBackwardBatch{Device::getTensorSliceBatchSize<
      ConservedVariableNumber, Operator::template kBackwardFluxScalarsPerRow<HasSourceTerm>, WorkGroup::kElementBlock>(
      kAvailableSliceBytes)};
  static constexpr Usize kForwardConservedScratchSize{
      Operator::template forwardValueScratchSize<kConservedForwardBatch, WorkGroup::kElementBlock>()};
  static constexpr Usize kForwardRotationScratchSize{
      Operator::template forwardValueScratchSize<kRotationForwardBatch, WorkGroup::kElementBlock>()};
  static constexpr Usize kForwardGradientScratchSize{
      HasGradient ? Operator::template forwardValueScratchSize<kGradientForwardBatch, WorkGroup::kElementBlock>() : 0};
  static constexpr Usize kBackwardFluxScratchSize{
      Operator::template backwardFluxScratchSize<kFluxBackwardBatch, HasSourceTerm, WorkGroup::kElementBlock>()};
  static constexpr Usize kSharedBufferSize{kScratchOffset +
                                           std::max({kForwardConservedScratchSize, kForwardRotationScratchSize,
                                                     kForwardGradientScratchSize, kBackwardFluxScratchSize})};
  static_assert(kSharedBufferSize * sizeof(Real) <= Device::kTensorSharedMemoryBudget,
                makeStaticAssertMessage("Factorized volume quadrature shared memory (",
                                        kSharedBufferSize * sizeof(Real), " bytes) exceeds kTensorSharedMemoryBudget (",
                                        Device::kTensorSharedMemoryBudget, " bytes)."));
};

template <typename VolumeElementTrait, int ConservedVariableNumber>
  requires IsFactorizedElement<VolumeElementTrait>
struct TensorVolumeGradientPlan {
  using Operator = TensorOperatorDevice<VolumeElementTrait>;
  using WorkGroup = Device::FactorizedVolumeGradientWorkGroup<VolumeElementTrait>;
  using SharedBasis = Operator::SharedBasis;
  using SharedConservedVariable =
      Device::SharedMatrix<Real, ConservedVariableNumber, VolumeElementTrait::kBasisFunctionNumber,
                           WorkGroup::kElementBlock>;
  static constexpr int kNodesPerThread{WorkGroup::getColumnsPerThread(VolumeElementTrait::kBasisFunctionNumber)};

  static constexpr Usize kFullForwardScratchSize{
      Operator::template forwardGradientScratchSize<ConservedVariableNumber, WorkGroup::kElementBlock>()};
  static constexpr Usize kFullBackwardScratchSize{
      Operator::template backwardValueScratchSize<ConservedVariableNumber * VolumeElementTrait::kDimension,
                                                  WorkGroup::kElementBlock>()};
  static constexpr Usize kFullSliceBytes{std::max(kFullForwardScratchSize, kFullBackwardScratchSize) * sizeof(Real)};
  static constexpr bool kCanStageConservedVariable{Device::canStageTensorFieldInShared(
      SharedBasis::kBufferBytes, SharedConservedVariable::kBufferBytes, kFullSliceBytes)};
  static constexpr Usize kScratchOffset{SharedBasis::kBufferSize +
                                        (kCanStageConservedVariable ? SharedConservedVariable::kBufferSize : 0)};
  static constexpr Usize kAvailableSliceBytes{Device::kTensorSharedMemoryBudget - kScratchOffset * sizeof(Real)};
  static constexpr int kForwardBatch{
      Device::getTensorSliceBatchSize<ConservedVariableNumber, Operator::kForwardGradientScalarsPerRow,
                                      WorkGroup::kElementBlock>(kAvailableSliceBytes)};
  static constexpr int kBackwardBatch{
      Device::getTensorSliceBatchSize<ConservedVariableNumber * VolumeElementTrait::kDimension,
                                      Operator::kBackwardValueScalarsPerRow, WorkGroup::kElementBlock>(
          kAvailableSliceBytes)};
  static constexpr Usize kForwardScratchSize{
      Operator::template forwardGradientScratchSize<kForwardBatch, WorkGroup::kElementBlock>()};
  static constexpr Usize kBackwardScratchSize{
      Operator::template backwardValueScratchSize<kBackwardBatch, WorkGroup::kElementBlock>()};
  static constexpr Usize kSharedBufferSize{kScratchOffset + std::max(kForwardScratchSize, kBackwardScratchSize)};
  static_assert(kSharedBufferSize * sizeof(Real) <= Device::kTensorSharedMemoryBudget,
                makeStaticAssertMessage("Factorized volume gradient quadrature shared memory (",
                                        kSharedBufferSize * sizeof(Real), " bytes) exceeds kTensorSharedMemoryBudget (",
                                        Device::kTensorSharedMemoryBudget, " bytes)."));
};

#endif  // SUBROSA_DG_GPU

}  // namespace SubrosaDG

#endif  // SUBROSA_DG_TENSOR_OPERATOR_CPP_

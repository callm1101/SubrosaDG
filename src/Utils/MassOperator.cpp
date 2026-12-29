/**
 * @file MassOperator.cpp
 * @brief The header file of SubrosaDG mass operator.
 *
 * @author Yufei.Liu, Calm.Liu@outlook.com
 * @date 2026-12-28
 *
 * @version 0.1.0
 * @copyright Copyright (c) 2022 - 2027 by SubrosaDG developers. All rights reserved.
 * SubrosaDG is free software and is distributed under the MIT license.
 */

#ifndef SUBROSA_DG_MASS_OPERATOR_CPP_
#define SUBROSA_DG_MASS_OPERATOR_CPP_

#include <Eigen/Cholesky>
#include <Eigen/Core>
#include <array>
#include <cassert>
#include <cstdint>
#include <sycl/group_algorithm.hpp>
#include <sycl/sub_group.hpp>

#ifdef SUBROSA_DG_GPU
#include <sycl/sycl.hpp>

#include "Utils/MatrixDevice.cpp"
#include "Utils/WorkGroup.cpp"
#endif  // SUBROSA_DG_GPU

#include "Utils/BasicDataType.cpp"
#include "Utils/Concept.cpp"
#include "Utils/TensorOperator.cpp"

namespace SubrosaDG {

[[nodiscard]] constexpr Isize packedSymmetricSize(const Isize dimension) { return (dimension * (dimension + 1)) / 2; }

[[nodiscard]] constexpr Isize packedSymmetricIndex(const Isize row, const Isize col) {
  const Isize high = (row >= col) ? row : col;
  const Isize low = (row >= col) ? col : row;
  return (high * (high + 1)) / 2 + low;
}

// Packed lower-triangular Recursive Woodbury layout:
//   2D Quadrangle (single-layer): n blocks of P_j [tau(n)] + 1 block of D [tau(n)].
//   3D Hexahedron (two-layer): n^2 blocks of P_{kj} [tau(n)] + n blocks of D_k [tau(n)] + 1 block of S_3 [tau(n^2)].
template <typename VolumeElementTrait>
  requires UsesRecursiveWoodburyMassInverse<VolumeElementTrait>
struct RecursiveWoodburyLayout {
  static constexpr int kExtraQuadratureIndex{VolumeElementTrait::kQuadratureNumber1d / 2};
  static constexpr int kPlaneNodeNumber{(VolumeElementTrait::kDimension == 3)
                                            ? (VolumeElementTrait::kNodeNumber1d * VolumeElementTrait::kNodeNumber1d)
                                            : VolumeElementTrait::kNodeNumber1d};
  static constexpr int kTau1d{static_cast<int>(packedSymmetricSize(VolumeElementTrait::kNodeNumber1d))};
  static constexpr int kTauPlane{static_cast<int>(packedSymmetricSize(kPlaneNodeNumber))};
  static constexpr int kPBlockCount{(VolumeElementTrait::kDimension == 3)
                                        ? (VolumeElementTrait::kNodeNumber1d * VolumeElementTrait::kNodeNumber1d)
                                        : VolumeElementTrait::kNodeNumber1d};
  static constexpr int kDBlockCount{(VolumeElementTrait::kDimension == 3) ? VolumeElementTrait::kNodeNumber1d : 1};
  static constexpr int kPCount{kPBlockCount * kTau1d};
  static constexpr int kDCount{kDBlockCount * kTau1d};
  static constexpr int kS3Count{(VolumeElementTrait::kDimension == 3) ? kTauPlane : 0};
  static constexpr int kBaseScalars{kPCount + kDCount + kS3Count};

  static_assert(VolumeElementTrait::kQuadratureNumber1d == VolumeElementTrait::kNodeNumber1d + 1,
                "RecursiveWoodburyLayout requires exactly one extra 1D quadrature point (q1 == n1 + 1).");

  [[nodiscard]] static constexpr Isize offsetP(const Isize node_j)
    requires(VolumeElementTrait::kDimension == 2)
  {
    return node_j * kTau1d;
  }

  [[nodiscard]] static constexpr Isize offsetP(const Isize node_k, const Isize node_j)
    requires(VolumeElementTrait::kDimension == 3)
  {
    return (node_k * VolumeElementTrait::kNodeNumber1d + node_j) * kTau1d;
  }

  [[nodiscard]] static constexpr Isize offsetD()
    requires(VolumeElementTrait::kDimension == 2)
  {
    return kPCount;
  }

  [[nodiscard]] static constexpr Isize offsetD(const Isize node_k)
    requires(VolumeElementTrait::kDimension == 3)
  {
    return kPCount + node_k * kTau1d;
  }

  [[nodiscard]] static constexpr Isize offsetS3()
    requires(VolumeElementTrait::kDimension == 3)
  {
    return kPCount + kDCount;
  }
};

// Pure-algebra Host 1D reference and affine mass/gradient operators for Quadrangle and Hexahedron.
template <typename VolumeElementTrait>
  requires IsTensorProductElement<VolumeElementTrait>
struct MassOperatorBase {
  template <int Size>
  [[nodiscard]] static bool invertSymmetricPositiveDefinite(const Eigen::Matrix<double, Size, Size>& matrix,
                                                            Eigen::Matrix<double, Size, Size>& inverse) {
    const Eigen::Matrix<double, Size, Size> symmetric = 0.5 * (matrix + matrix.transpose());
    const Eigen::LLT<Eigen::Matrix<double, Size, Size>> llt(symmetric);
    if (llt.info() != Eigen::Success) [[unlikely]] {
      return false;
    }
    inverse.noalias() = llt.solve(Eigen::Matrix<double, Size, Size>::Identity());
    inverse = 0.5 * (inverse + inverse.transpose());
    return true;
  }

  template <int Size, int TotalScalars>
  static void packSymmetricBlock(const Eigen::Matrix<double, Size, Size>& block,
                                 Eigen::Vector<Real, TotalScalars>& packed, const Isize base_offset) {
    for (Isize row = 0; row < Size; row++) {
      for (Isize col = 0; col <= row; col++) {
        packed(base_offset + packedSymmetricIndex(row, col)) = static_cast<Real>(block(row, col));
      }
    }
  }

  template <int Size, typename Scalar, int TotalScalars>
  static void unpackSymmetricBlock(const Eigen::Vector<Scalar, TotalScalars>& packed, const Isize base_offset,
                                   Eigen::Matrix<Scalar, Size, Size>& block) {
    for (Isize row = 0; row < Size; row++) {
      for (Isize col = 0; col < Size; col++) {
        block(row, col) = packed(base_offset + packedSymmetricIndex(row, col));
      }
    }
  }

  static void computeReference1dOperators(
      const Eigen::Matrix<double, VolumeElementTrait::kQuadratureNumber1d, VolumeElementTrait::kNodeNumber1d>& basis_1d,
      const Eigen::Matrix<double, VolumeElementTrait::kQuadratureNumber1d, VolumeElementTrait::kNodeNumber1d>&
          gradient_basis_1d,
      const Eigen::Vector<double, VolumeElementTrait::kQuadratureNumber1d>& weights_1d,
      Eigen::Matrix<double, VolumeElementTrait::kNodeNumber1d, VolumeElementTrait::kNodeNumber1d>& mass_matrix_1d,
      Eigen::Matrix<double, VolumeElementTrait::kNodeNumber1d, VolumeElementTrait::kNodeNumber1d>&
          mass_matrix_inverse_1d,
      Eigen::Matrix<double, VolumeElementTrait::kNodeNumber1d, VolumeElementTrait::kNodeNumber1d>& stiffness_matrix_1d,
      Eigen::Vector<int, VolumeElementTrait::kNodeNumber1d>& keep_quadrature_index,
      Eigen::Vector<double, VolumeElementTrait::kNodeNumber1d>& extra_interpolation_weight,
      Eigen::Matrix<double, VolumeElementTrait::kNodeNumber1d, VolumeElementTrait::kNodeNumber1d>& transform_1d) {
    mass_matrix_1d = basis_1d.transpose() * weights_1d.asDiagonal() * basis_1d;
    mass_matrix_1d = 0.5 * (mass_matrix_1d + mass_matrix_1d.transpose());
    [[maybe_unused]] const bool mass_inverse_succeeded =
        invertSymmetricPositiveDefinite<VolumeElementTrait::kNodeNumber1d>(mass_matrix_1d, mass_matrix_inverse_1d);
    assert(mass_inverse_succeeded);
    stiffness_matrix_1d = basis_1d.transpose() * weights_1d.asDiagonal() * gradient_basis_1d;
    constexpr int kExtraQuadratureIndex{VolumeElementTrait::kQuadratureNumber1d / 2};
    Isize keep_slot = 0;
    for (int quadrature_index = 0; quadrature_index < VolumeElementTrait::kQuadratureNumber1d; quadrature_index++) {
      if (quadrature_index != kExtraQuadratureIndex) {
        keep_quadrature_index(keep_slot++) = quadrature_index;
      }
    }
    Eigen::Matrix<double, VolumeElementTrait::kNodeNumber1d, VolumeElementTrait::kNodeNumber1d> retained_basis;
    for (Isize retained_index = 0; retained_index < VolumeElementTrait::kNodeNumber1d; retained_index++) {
      retained_basis.row(retained_index) = basis_1d.row(keep_quadrature_index(retained_index));
    }
    const Eigen::Vector<double, VolumeElementTrait::kNodeNumber1d> extra_basis =
        basis_1d.row(kExtraQuadratureIndex).transpose();
    extra_interpolation_weight = retained_basis.transpose().fullPivLu().solve(extra_basis);
    const Eigen::Matrix<double, VolumeElementTrait::kNodeNumber1d, VolumeElementTrait::kNodeNumber1d> scaled_retained =
        extra_interpolation_weight.asDiagonal() * retained_basis;
    transform_1d = scaled_retained.fullPivLu().solve(
        Eigen::Matrix<double, VolumeElementTrait::kNodeNumber1d, VolumeElementTrait::kNodeNumber1d>::Identity());
  }

  static void buildReferenceMassMatrixInverseGmsh(
      const Eigen::Matrix<double, VolumeElementTrait::kNodeNumber1d, VolumeElementTrait::kNodeNumber1d>&
          mass_inverse_1d,
      Eigen::Matrix<Real, VolumeElementTrait::kBasisFunctionNumber, VolumeElementTrait::kBasisFunctionNumber>&
          gmsh_mass_matrix_inverse) {
    for (int tensor_row = 0; tensor_row < VolumeElementTrait::kBasisFunctionNumber; tensor_row++) {
      const int gmsh_row = VolumeElementTrait::kTensorToGmshNodeIndex[static_cast<Usize>(tensor_row)];
      const int row_i = tensor_row % VolumeElementTrait::kNodeNumber1d;
      const int row_j = (tensor_row / VolumeElementTrait::kNodeNumber1d) % VolumeElementTrait::kNodeNumber1d;
      [[maybe_unused]] const int row_k =
          tensor_row / (VolumeElementTrait::kNodeNumber1d * VolumeElementTrait::kNodeNumber1d);
      for (int tensor_col = 0; tensor_col < VolumeElementTrait::kBasisFunctionNumber; tensor_col++) {
        const int gmsh_col = VolumeElementTrait::kTensorToGmshNodeIndex[static_cast<Usize>(tensor_col)];
        double outer_weight = mass_inverse_1d(
            row_j, (tensor_col / VolumeElementTrait::kNodeNumber1d) % VolumeElementTrait::kNodeNumber1d);
        if constexpr (VolumeElementTrait::kDimension == 3) {
          outer_weight *= mass_inverse_1d(
              row_k, tensor_col / (VolumeElementTrait::kNodeNumber1d * VolumeElementTrait::kNodeNumber1d));
        }
        gmsh_mass_matrix_inverse(gmsh_row, gmsh_col) =
            static_cast<Real>(mass_inverse_1d(row_i, tensor_col % VolumeElementTrait::kNodeNumber1d) * outer_weight);
      }
    }
  }

  template <int Rows>
  static void applyAffineMassInverseFromGmsh(
      const Eigen::Matrix<Real, Rows, VolumeElementTrait::kBasisFunctionNumber>& gmsh_rhs,
      const Eigen::Matrix<Real, VolumeElementTrait::kNodeNumber1d, VolumeElementTrait::kNodeNumber1d>&
          mass_matrix_inverse_1d,
      const Real inverse_jacobian_determinant,
      Eigen::Matrix<Real, Rows, VolumeElementTrait::kBasisFunctionNumber>& gmsh_solution) {
    Eigen::Matrix<Real, Rows, VolumeElementTrait::kBasisFunctionNumber> stage_a;
    Eigen::Matrix<Real, Rows, VolumeElementTrait::kBasisFunctionNumber> stage_b;
    TensorOperator<VolumeElementTrait>::gatherGmshToTensor(gmsh_rhs, stage_a);
    if constexpr (VolumeElementTrait::kDimension == 2) {
      TensorOperator<VolumeElementTrait>::template contractAxis<0, VolumeElementTrait::kNodeNumber1d,
                                                                VolumeElementTrait::kNodeNumber1d, 1>(
          stage_a, mass_matrix_inverse_1d, stage_b);
      TensorOperator<VolumeElementTrait>::template contractAxis<1, VolumeElementTrait::kNodeNumber1d,
                                                                VolumeElementTrait::kNodeNumber1d, 1>(
          stage_b, mass_matrix_inverse_1d, stage_a);
      stage_a *= inverse_jacobian_determinant;
      TensorOperator<VolumeElementTrait>::scatterTensorToGmsh(stage_a, gmsh_solution);
    } else if constexpr (VolumeElementTrait::kDimension == 3) {
      TensorOperator<VolumeElementTrait>::template contractAxis<
          0, VolumeElementTrait::kNodeNumber1d, VolumeElementTrait::kNodeNumber1d, VolumeElementTrait::kNodeNumber1d>(
          stage_a, mass_matrix_inverse_1d, stage_b);
      TensorOperator<VolumeElementTrait>::template contractAxis<
          1, VolumeElementTrait::kNodeNumber1d, VolumeElementTrait::kNodeNumber1d, VolumeElementTrait::kNodeNumber1d>(
          stage_b, mass_matrix_inverse_1d, stage_a);
      TensorOperator<VolumeElementTrait>::template contractAxis<
          2, VolumeElementTrait::kNodeNumber1d, VolumeElementTrait::kNodeNumber1d, VolumeElementTrait::kNodeNumber1d>(
          stage_a, mass_matrix_inverse_1d, stage_b);
      stage_b *= inverse_jacobian_determinant;
      TensorOperator<VolumeElementTrait>::scatterTensorToGmsh(stage_b, gmsh_solution);
    }
  }

  // Exact strong-form volume gradient residual for affine elements:
  //   R_phys(c * d + dir) = sum_r cof(dir, r) * R_ref[r](c),
  // pulling the constant cofactor matrix outside 1D (M_1d, S_1d) contractions (zero quadrature loop).
  template <int Rows>
  static void applyAffineVolumeGradientFromGmsh(
      const Eigen::Matrix<Real, Rows, VolumeElementTrait::kBasisFunctionNumber>& gmsh_conserved_variable,
      const Eigen::Matrix<Real, VolumeElementTrait::kNodeNumber1d, VolumeElementTrait::kNodeNumber1d>& mass_matrix_1d,
      const Eigen::Matrix<Real, VolumeElementTrait::kNodeNumber1d, VolumeElementTrait::kNodeNumber1d>&
          stiffness_matrix_1d,
      const Eigen::Matrix<Real, VolumeElementTrait::kDimension, VolumeElementTrait::kDimension>&
          affine_jacobian_cofactor,
      Eigen::Matrix<Real, Rows * VolumeElementTrait::kDimension, VolumeElementTrait::kBasisFunctionNumber>&
          gmsh_volume_gradient_residual) {
    Eigen::Matrix<Real, Rows, VolumeElementTrait::kBasisFunctionNumber> tensor_variable;
    TensorOperator<VolumeElementTrait>::gatherGmshToTensor(gmsh_conserved_variable, tensor_variable);
    std::array<Eigen::Matrix<Real, Rows, VolumeElementTrait::kBasisFunctionNumber>, VolumeElementTrait::kDimension>
        reference_residual;
    if constexpr (VolumeElementTrait::kDimension == 2) {
      Eigen::Matrix<Real, Rows, VolumeElementTrait::kBasisFunctionNumber> stage_mass;
      Eigen::Matrix<Real, Rows, VolumeElementTrait::kBasisFunctionNumber> stage_stiffness;
      TensorOperator<VolumeElementTrait>::template contractAxis<1, VolumeElementTrait::kNodeNumber1d,
                                                                VolumeElementTrait::kNodeNumber1d, 1>(
          tensor_variable, mass_matrix_1d, stage_mass);
      TensorOperator<VolumeElementTrait>::template contractAxis<1, VolumeElementTrait::kNodeNumber1d,
                                                                VolumeElementTrait::kNodeNumber1d, 1>(
          tensor_variable, stiffness_matrix_1d, stage_stiffness);
      TensorOperator<VolumeElementTrait>::template contractAxis<0, VolumeElementTrait::kNodeNumber1d,
                                                                VolumeElementTrait::kNodeNumber1d, 1>(
          stage_mass, stiffness_matrix_1d, reference_residual[0]);
      TensorOperator<VolumeElementTrait>::template contractAxis<0, VolumeElementTrait::kNodeNumber1d,
                                                                VolumeElementTrait::kNodeNumber1d, 1>(
          stage_stiffness, mass_matrix_1d, reference_residual[1]);
    } else if constexpr (VolumeElementTrait::kDimension == 3) {
      Eigen::Matrix<Real, Rows, VolumeElementTrait::kBasisFunctionNumber> stage_k_mass;
      Eigen::Matrix<Real, Rows, VolumeElementTrait::kBasisFunctionNumber> stage_k_stiffness;
      Eigen::Matrix<Real, Rows, VolumeElementTrait::kBasisFunctionNumber> stage_jk_mass_mass;
      Eigen::Matrix<Real, Rows, VolumeElementTrait::kBasisFunctionNumber> stage_jk_stiffness_mass;
      Eigen::Matrix<Real, Rows, VolumeElementTrait::kBasisFunctionNumber> stage_jk_mass_stiffness;
      TensorOperator<VolumeElementTrait>::template contractAxis<
          2, VolumeElementTrait::kNodeNumber1d, VolumeElementTrait::kNodeNumber1d, VolumeElementTrait::kNodeNumber1d>(
          tensor_variable, mass_matrix_1d, stage_k_mass);
      TensorOperator<VolumeElementTrait>::template contractAxis<
          2, VolumeElementTrait::kNodeNumber1d, VolumeElementTrait::kNodeNumber1d, VolumeElementTrait::kNodeNumber1d>(
          tensor_variable, stiffness_matrix_1d, stage_k_stiffness);
      TensorOperator<VolumeElementTrait>::template contractAxis<
          1, VolumeElementTrait::kNodeNumber1d, VolumeElementTrait::kNodeNumber1d, VolumeElementTrait::kNodeNumber1d>(
          stage_k_mass, mass_matrix_1d, stage_jk_mass_mass);
      TensorOperator<VolumeElementTrait>::template contractAxis<
          1, VolumeElementTrait::kNodeNumber1d, VolumeElementTrait::kNodeNumber1d, VolumeElementTrait::kNodeNumber1d>(
          stage_k_mass, stiffness_matrix_1d, stage_jk_stiffness_mass);
      TensorOperator<VolumeElementTrait>::template contractAxis<
          1, VolumeElementTrait::kNodeNumber1d, VolumeElementTrait::kNodeNumber1d, VolumeElementTrait::kNodeNumber1d>(
          stage_k_stiffness, mass_matrix_1d, stage_jk_mass_stiffness);
      TensorOperator<VolumeElementTrait>::template contractAxis<
          0, VolumeElementTrait::kNodeNumber1d, VolumeElementTrait::kNodeNumber1d, VolumeElementTrait::kNodeNumber1d>(
          stage_jk_mass_mass, stiffness_matrix_1d, reference_residual[0]);
      TensorOperator<VolumeElementTrait>::template contractAxis<
          0, VolumeElementTrait::kNodeNumber1d, VolumeElementTrait::kNodeNumber1d, VolumeElementTrait::kNodeNumber1d>(
          stage_jk_stiffness_mass, mass_matrix_1d, reference_residual[1]);
      TensorOperator<VolumeElementTrait>::template contractAxis<
          0, VolumeElementTrait::kNodeNumber1d, VolumeElementTrait::kNodeNumber1d, VolumeElementTrait::kNodeNumber1d>(
          stage_jk_mass_stiffness, mass_matrix_1d, reference_residual[2]);
    }
    for (Isize tensor_node = 0; tensor_node < VolumeElementTrait::kBasisFunctionNumber; tensor_node++) {
      const Isize gmsh_node =
          static_cast<Isize>(VolumeElementTrait::kTensorToGmshNodeIndex[static_cast<Usize>(tensor_node)]);
      for (Isize component = 0; component < Rows; component++) {
        for (Isize direction = 0; direction < VolumeElementTrait::kDimension; direction++) {
          Real weighted_residual = 0.0_r;
          for (Isize reference_axis = 0; reference_axis < VolumeElementTrait::kDimension; reference_axis++) {
            weighted_residual += affine_jacobian_cofactor(direction, reference_axis) *
                                 reference_residual[static_cast<Usize>(reference_axis)](component, tensor_node);
          }
          gmsh_volume_gradient_residual(component * VolumeElementTrait::kDimension + direction, gmsh_node) =
              weighted_residual;
        }
      }
    }
  }
};

// Pure-algebra Host mass operator (P1-P2 inherit affine/1D operators; P3-P5 add Recursive Woodbury operators).
template <typename VolumeElementTrait>
  requires IsTensorProductElement<VolumeElementTrait>
struct MassOperator : MassOperatorBase<VolumeElementTrait> {};

template <typename VolumeElementTrait>
  requires UsesRecursiveWoodburyMassInverse<VolumeElementTrait>
struct MassOperator<VolumeElementTrait> : MassOperatorBase<VolumeElementTrait> {
  using Base = MassOperatorBase<VolumeElementTrait>;

  // Strict double-precision preprocessing for 2D single-layer and 3D two-layer Recursive Woodbury factors.
  // Returns false immediately if any intermediate Cholesky factorization fails.
  [[nodiscard]] static bool setupRecursiveWoodburyBase(
      const Eigen::Vector<double, VolumeElementTrait::kQuadratureNumber>& jacobian_determinant_multiply_weight,
      const Eigen::Matrix<double, VolumeElementTrait::kQuadratureNumber1d, VolumeElementTrait::kNodeNumber1d>& basis_1d,
      const Eigen::Vector<int, VolumeElementTrait::kNodeNumber1d>& keep_quadrature_index,
      const Eigen::Vector<double, VolumeElementTrait::kNodeNumber1d>& extra_interpolation_weight,
      Eigen::Vector<Real, RecursiveWoodburyLayout<VolumeElementTrait>::kBaseScalars>& packed_base) {
    using Layout = RecursiveWoodburyLayout<VolumeElementTrait>;
    using Matrix1d = Eigen::Matrix<double, VolumeElementTrait::kNodeNumber1d, VolumeElementTrait::kNodeNumber1d>;
    auto build_plane_factors = [&](const Isize plane_quadrature_offset,
                                   std::array<Matrix1d, VolumeElementTrait::kNodeNumber1d>& r_blocks,
                                   Matrix1d& schur_block) -> bool {
      auto invert_line = [&](const int row_raw, Matrix1d& line_inverse) -> bool {
        const Isize line_offset =
            plane_quadrature_offset + static_cast<Isize>(row_raw) * VolumeElementTrait::kQuadratureNumber1d;
        const Matrix1d line_mass =
            basis_1d.transpose() *
            jacobian_determinant_multiply_weight.template segment<VolumeElementTrait::kQuadratureNumber1d>(line_offset)
                .asDiagonal() *
            basis_1d;
        return Base::template invertSymmetricPositiveDefinite<VolumeElementTrait::kNodeNumber1d>(line_mass,
                                                                                                 line_inverse);
      };
      Matrix1d schur_matrix;
      if (!invert_line(Layout::kExtraQuadratureIndex, schur_matrix)) {
        return false;
      }
      for (Isize node_j = 0; node_j < VolumeElementTrait::kNodeNumber1d; node_j++) {
        Matrix1d line_inverse;
        if (!invert_line(keep_quadrature_index(node_j), line_inverse)) {
          return false;
        }
        const double scale_j = extra_interpolation_weight(node_j) * extra_interpolation_weight(node_j);
        r_blocks[static_cast<Usize>(node_j)] = scale_j * line_inverse;
        schur_matrix += r_blocks[static_cast<Usize>(node_j)];
      }
      return Base::template invertSymmetricPositiveDefinite<VolumeElementTrait::kNodeNumber1d>(schur_matrix,
                                                                                               schur_block);
    };
    if constexpr (VolumeElementTrait::kDimension == 2) {
      std::array<Matrix1d, VolumeElementTrait::kNodeNumber1d> p_blocks;
      Matrix1d d_block;
      if (!build_plane_factors(0, p_blocks, d_block)) {
        return false;
      }
      for (Isize node_j = 0; node_j < VolumeElementTrait::kNodeNumber1d; node_j++) {
        Base::template packSymmetricBlock<VolumeElementTrait::kNodeNumber1d>(p_blocks[static_cast<Usize>(node_j)],
                                                                             packed_base, Layout::offsetP(node_j));
      }
      Base::template packSymmetricBlock<VolumeElementTrait::kNodeNumber1d>(d_block, packed_base, Layout::offsetD());
      return true;
    } else if constexpr (VolumeElementTrait::kDimension == 3) {
      constexpr Isize kPlaneQuadratureNumber{VolumeElementTrait::kQuadratureNumber1d *
                                             VolumeElementTrait::kQuadratureNumber1d};
      Eigen::Matrix<double, Layout::kPlaneNodeNumber, Layout::kPlaneNodeNumber> s3_matrix =
          Eigen::Matrix<double, Layout::kPlaneNodeNumber, Layout::kPlaneNodeNumber>::Zero();
      // Plane-by-plane O(n^6) accumulation keeps working memory at O(n^4).
      for (Isize plane_slot = 0; plane_slot < VolumeElementTrait::kQuadratureNumber1d; plane_slot++) {
        const bool is_extra_plane = (plane_slot == VolumeElementTrait::kNodeNumber1d);
        const int plane_raw = is_extra_plane ? Layout::kExtraQuadratureIndex : keep_quadrature_index(plane_slot);
        const double alpha_k =
            is_extra_plane ? 1.0 : (extra_interpolation_weight(plane_slot) * extra_interpolation_weight(plane_slot));
        std::array<Matrix1d, VolumeElementTrait::kNodeNumber1d> r_blocks;
        Matrix1d s2;
        if (!build_plane_factors(static_cast<Isize>(plane_raw) * kPlaneQuadratureNumber, r_blocks, s2)) {
          return false;
        }
        std::array<Matrix1d, VolumeElementTrait::kNodeNumber1d> s2_times_r;
        for (Isize node_l = 0; node_l < VolumeElementTrait::kNodeNumber1d; node_l++) {
          s2_times_r[static_cast<Usize>(node_l)].noalias() = s2 * r_blocks[static_cast<Usize>(node_l)];
        }
        for (Isize node_j = 0; node_j < VolumeElementTrait::kNodeNumber1d; node_j++) {
          s3_matrix
              .template block<VolumeElementTrait::kNodeNumber1d, VolumeElementTrait::kNodeNumber1d>(
                  node_j * VolumeElementTrait::kNodeNumber1d, node_j * VolumeElementTrait::kNodeNumber1d)
              .noalias() += alpha_k * r_blocks[static_cast<Usize>(node_j)];
          for (Isize node_l = 0; node_l < VolumeElementTrait::kNodeNumber1d; node_l++) {
            s3_matrix
                .template block<VolumeElementTrait::kNodeNumber1d, VolumeElementTrait::kNodeNumber1d>(
                    node_j * VolumeElementTrait::kNodeNumber1d, node_l * VolumeElementTrait::kNodeNumber1d)
                .noalias() -= alpha_k * (r_blocks[static_cast<Usize>(node_j)] * s2_times_r[static_cast<Usize>(node_l)]);
          }
        }
        if (!is_extra_plane) {
          for (Isize node_j = 0; node_j < VolumeElementTrait::kNodeNumber1d; node_j++) {
            const Matrix1d p_block = alpha_k * r_blocks[static_cast<Usize>(node_j)];
            Base::template packSymmetricBlock<VolumeElementTrait::kNodeNumber1d>(p_block, packed_base,
                                                                                 Layout::offsetP(plane_slot, node_j));
          }
          const Matrix1d d_block = s2 / alpha_k;
          Base::template packSymmetricBlock<VolumeElementTrait::kNodeNumber1d>(d_block, packed_base,
                                                                               Layout::offsetD(plane_slot));
        }
      }
      Eigen::Matrix<double, Layout::kPlaneNodeNumber, Layout::kPlaneNodeNumber> s3;
      if (!Base::template invertSymmetricPositiveDefinite<Layout::kPlaneNodeNumber>(s3_matrix, s3)) {
        return false;
      }
      Base::template packSymmetricBlock<Layout::kPlaneNodeNumber>(s3, packed_base, Layout::offsetS3());
      return true;
    } else {
      static_assert(false, "Unsupported dimension.");
    }
  }

  // Apply packed Recursive Woodbury inverse on row-vector right-hand sides stored in tensor lexicographic node order.
  template <typename Scalar, int Rows>
  static void applyRecursiveWoodburyFromTensor(
      const Eigen::Vector<Scalar, RecursiveWoodburyLayout<VolumeElementTrait>::kBaseScalars>& packed_base,
      const Eigen::Matrix<Scalar, VolumeElementTrait::kNodeNumber1d, VolumeElementTrait::kNodeNumber1d>& transform_1d,
      const Eigen::Matrix<Scalar, Rows, VolumeElementTrait::kBasisFunctionNumber>& tensor_rhs,
      Eigen::Matrix<Scalar, Rows, VolumeElementTrait::kBasisFunctionNumber>& tensor_solution) {
    using Layout = RecursiveWoodburyLayout<VolumeElementTrait>;
    using Matrix1d = Eigen::Matrix<Scalar, VolumeElementTrait::kNodeNumber1d, VolumeElementTrait::kNodeNumber1d>;
    constexpr int kSliceNodes{VolumeElementTrait::kNodeNumber1d * VolumeElementTrait::kNodeNumber1d};
    auto apply_plane_solve = [](const Matrix1d* p_blocks, const Matrix1d& d_block,
                                const Eigen::Matrix<Scalar, Rows, kSliceNodes>& plane_in,
                                Eigen::Matrix<Scalar, Rows, kSliceNodes>& plane_out) -> void {
      Eigen::Matrix<Scalar, Rows, VolumeElementTrait::kNodeNumber1d> reduced_sum =
          Eigen::Matrix<Scalar, Rows, VolumeElementTrait::kNodeNumber1d>::Zero();
      for (Isize node_j = 0; node_j < VolumeElementTrait::kNodeNumber1d; node_j++) {
        reduced_sum.noalias() += plane_in.template middleCols<VolumeElementTrait::kNodeNumber1d>(
                                     node_j * VolumeElementTrait::kNodeNumber1d) *
                                 p_blocks[static_cast<Usize>(node_j)];
      }
      const Eigen::Matrix<Scalar, Rows, VolumeElementTrait::kNodeNumber1d> correction = reduced_sum * d_block;
      for (Isize node_j = 0; node_j < VolumeElementTrait::kNodeNumber1d; node_j++) {
        plane_out.template middleCols<VolumeElementTrait::kNodeNumber1d>(node_j * VolumeElementTrait::kNodeNumber1d)
            .noalias() = (plane_in.template middleCols<VolumeElementTrait::kNodeNumber1d>(
                              node_j * VolumeElementTrait::kNodeNumber1d) -
                          correction) *
                         p_blocks[static_cast<Usize>(node_j)];
      }
    };
    if constexpr (VolumeElementTrait::kDimension == 2) {
      std::array<Matrix1d, VolumeElementTrait::kNodeNumber1d> p_blocks;
      for (Isize node_j = 0; node_j < VolumeElementTrait::kNodeNumber1d; node_j++) {
        Base::template unpackSymmetricBlock<VolumeElementTrait::kNodeNumber1d>(packed_base, Layout::offsetP(node_j),
                                                                               p_blocks[static_cast<Usize>(node_j)]);
      }
      Matrix1d d_block;
      Base::template unpackSymmetricBlock<VolumeElementTrait::kNodeNumber1d>(packed_base, Layout::offsetD(), d_block);
      Eigen::Matrix<Scalar, Rows, VolumeElementTrait::kBasisFunctionNumber> transformed_rhs;
      Eigen::Matrix<Scalar, Rows, VolumeElementTrait::kBasisFunctionNumber> transformed_solution;
      TensorOperator<VolumeElementTrait>::template contractAxis<1, VolumeElementTrait::kNodeNumber1d,
                                                                VolumeElementTrait::kNodeNumber1d, 1>(
          tensor_rhs, transform_1d.transpose(), transformed_rhs);
      apply_plane_solve(p_blocks.data(), d_block, transformed_rhs, transformed_solution);
      TensorOperator<VolumeElementTrait>::template contractAxis<1, VolumeElementTrait::kNodeNumber1d,
                                                                VolumeElementTrait::kNodeNumber1d, 1>(
          transformed_solution, transform_1d, tensor_solution);
    } else if constexpr (VolumeElementTrait::kDimension == 3) {
      std::array<Matrix1d, kSliceNodes> p_blocks;
      std::array<Matrix1d, VolumeElementTrait::kNodeNumber1d> d_blocks;
      for (Isize node_k = 0; node_k < VolumeElementTrait::kNodeNumber1d; node_k++) {
        for (Isize node_j = 0; node_j < VolumeElementTrait::kNodeNumber1d; node_j++) {
          Base::template unpackSymmetricBlock<VolumeElementTrait::kNodeNumber1d>(
              packed_base, Layout::offsetP(node_k, node_j),
              p_blocks[static_cast<Usize>(node_k * VolumeElementTrait::kNodeNumber1d + node_j)]);
        }
        Base::template unpackSymmetricBlock<VolumeElementTrait::kNodeNumber1d>(packed_base, Layout::offsetD(node_k),
                                                                               d_blocks[static_cast<Usize>(node_k)]);
      }
      Eigen::Matrix<Scalar, kSliceNodes, kSliceNodes> s3_block;
      Base::template unpackSymmetricBlock<kSliceNodes>(packed_base, Layout::offsetS3(), s3_block);
      Eigen::Matrix<Scalar, Rows, VolumeElementTrait::kBasisFunctionNumber> stage_temporary;
      Eigen::Matrix<Scalar, Rows, VolumeElementTrait::kBasisFunctionNumber> transformed_rhs;
      TensorOperator<VolumeElementTrait>::template contractAxis<
          2, VolumeElementTrait::kNodeNumber1d, VolumeElementTrait::kNodeNumber1d, VolumeElementTrait::kNodeNumber1d>(
          tensor_rhs, transform_1d.transpose(), stage_temporary);
      TensorOperator<VolumeElementTrait>::template contractAxis<
          1, VolumeElementTrait::kNodeNumber1d, VolumeElementTrait::kNodeNumber1d, VolumeElementTrait::kNodeNumber1d>(
          stage_temporary, transform_1d.transpose(), transformed_rhs);
      Eigen::Matrix<Scalar, Rows, kSliceNodes> outer_sum = Eigen::Matrix<Scalar, Rows, kSliceNodes>::Zero();
      Eigen::Matrix<Scalar, Rows, kSliceNodes> plane_output;
      for (Isize node_k = 0; node_k < VolumeElementTrait::kNodeNumber1d; node_k++) {
        apply_plane_solve(&p_blocks[static_cast<Usize>(node_k * VolumeElementTrait::kNodeNumber1d)],
                          d_blocks[static_cast<Usize>(node_k)],
                          transformed_rhs.template middleCols<kSliceNodes>(node_k * kSliceNodes), plane_output);
        outer_sum += plane_output;
      }
      const Eigen::Matrix<Scalar, Rows, kSliceNodes> outer_correction = outer_sum * s3_block;
      Eigen::Matrix<Scalar, Rows, VolumeElementTrait::kBasisFunctionNumber> transformed_solution;
      for (Isize node_k = 0; node_k < VolumeElementTrait::kNodeNumber1d; node_k++) {
        apply_plane_solve(&p_blocks[static_cast<Usize>(node_k * VolumeElementTrait::kNodeNumber1d)],
                          d_blocks[static_cast<Usize>(node_k)],
                          transformed_rhs.template middleCols<kSliceNodes>(node_k * kSliceNodes) - outer_correction,
                          plane_output);
        transformed_solution.template middleCols<kSliceNodes>(node_k * kSliceNodes) = plane_output;
      }
      TensorOperator<VolumeElementTrait>::template contractAxis<
          1, VolumeElementTrait::kNodeNumber1d, VolumeElementTrait::kNodeNumber1d, VolumeElementTrait::kNodeNumber1d>(
          transformed_solution, transform_1d, stage_temporary);
      TensorOperator<VolumeElementTrait>::template contractAxis<
          2, VolumeElementTrait::kNodeNumber1d, VolumeElementTrait::kNodeNumber1d, VolumeElementTrait::kNodeNumber1d>(
          stage_temporary, transform_1d, tensor_solution);
    }
  }

  template <int Rows>
  static void applyRecursiveWoodburyFromGmsh(
      const Eigen::Vector<Real, RecursiveWoodburyLayout<VolumeElementTrait>::kBaseScalars>& packed_base,
      const Eigen::Matrix<Real, VolumeElementTrait::kNodeNumber1d, VolumeElementTrait::kNodeNumber1d>& transform_1d,
      const Eigen::Matrix<Real, Rows, VolumeElementTrait::kBasisFunctionNumber>& gmsh_rhs,
      Eigen::Matrix<Real, Rows, VolumeElementTrait::kBasisFunctionNumber>& gmsh_solution) {
    Eigen::Matrix<Real, Rows, VolumeElementTrait::kBasisFunctionNumber> tensor_rhs;
    Eigen::Matrix<Real, Rows, VolumeElementTrait::kBasisFunctionNumber> tensor_solution;
    TensorOperator<VolumeElementTrait>::gatherGmshToTensor(gmsh_rhs, tensor_rhs);
    applyRecursiveWoodburyFromTensor<Real, Rows>(packed_base, transform_1d, tensor_rhs, tensor_solution);
    TensorOperator<VolumeElementTrait>::scatterTensorToGmsh(tensor_solution, gmsh_solution);
  }
};

#ifdef SUBROSA_DG_GPU

// Compile-time single-buffer shared-memory plan for Affine 1D mass update.
template <typename VolumeElementTrait, int ConservedVariableNumber>
  requires IsTensorProductElement<VolumeElementTrait>
struct AffineMassUpdatePlan {
  using WorkGroup = Device::VolumeWorkGroup<VolumeElementTrait::kBasisFunctionNumber, ConservedVariableNumber>;
  using SharedMassInverse1d = Device::SharedSquareMatrix<Real, VolumeElementTrait::kNodeNumber1d>;
  static constexpr Usize kAvailableBatchBytes{Device::kTensorSharedMemoryBudget - SharedMassInverse1d::kBufferBytes};
  static constexpr int kBatchSize{
      Device::getTensorSliceBatchSize<ConservedVariableNumber, 2 * VolumeElementTrait::kBasisFunctionNumber,
                                      WorkGroup::kElementBlock>(kAvailableBatchBytes)};
  using SharedBatch =
      Device::SharedMatrix<Real, kBatchSize, VolumeElementTrait::kBasisFunctionNumber, WorkGroup::kElementBlock>;
  using SharedFace =
      Device::SharedFaceStaging<Real, WorkGroup::kElementBlock,
                                ConservedVariableNumber * VolumeElementTrait::kMaxAdjacencyQuadratureNumber>;
  static constexpr bool kStageFace{
      (kBatchSize == ConservedVariableNumber) &&
      (SharedMassInverse1d::kBufferBytes + 2 * SharedBatch::kBufferBytes + SharedFace::kBufferBytes <=
       Device::kTensorSharedMemoryBudget)};
  static constexpr Usize kMassInverseOffset{0};
  static constexpr Usize kBufferAOffset{SharedMassInverse1d::kBufferSize};
  static constexpr Usize kBufferBOffset{kBufferAOffset + SharedBatch::kBufferSize};
  static constexpr Usize kFaceOffset{kBufferBOffset + SharedBatch::kBufferSize};
  static constexpr Usize kSharedBufferSize{kFaceOffset + (kStageFace ? SharedFace::kBufferSize : Usize{0})};
  static constexpr Usize kSharedBufferBytes{kSharedBufferSize * sizeof(Real)};

  static_assert(kSharedBufferBytes <= Device::kTensorSharedMemoryBudget,
                makeStaticAssertMessage("AffineMassUpdatePlan shared memory (", kSharedBufferBytes,
                                        " bytes) exceeds kTensorSharedMemoryBudget (",
                                        Device::kTensorSharedMemoryBudget, " bytes)."));
};

// Compile-time single-buffer shared-memory plan for Affine Direct (M_1d, S_1d) volume gradient.
template <typename VolumeElementTrait, int ConservedVariableNumber>
  requires IsTensorProductElement<VolumeElementTrait>
struct AffineVolumeGradientPlan {
  using WorkGroup = Device::VolumeWorkGroup<VolumeElementTrait::kBasisFunctionNumber, ConservedVariableNumber>;
  using SharedOperator1d = Device::SharedSquareMatrix<Real, VolumeElementTrait::kNodeNumber1d>;
  using SharedComponent =
      Device::SharedMatrix<Real, 1, VolumeElementTrait::kBasisFunctionNumber, WorkGroup::kElementBlock>;
  static constexpr Usize kMass1dOffset{0};
  static constexpr Usize kStiffness1dOffset{SharedOperator1d::kBufferSize};
  static constexpr Usize kBufferAOffset{kStiffness1dOffset + SharedOperator1d::kBufferSize};
  static constexpr Usize kBufferBOffset{kBufferAOffset + SharedComponent::kBufferSize};
  static constexpr Usize kBufferCOffset{kBufferBOffset + SharedComponent::kBufferSize};
  static constexpr Usize kBufferDOffset{kBufferCOffset + SharedComponent::kBufferSize};
  static constexpr Usize kSharedBufferSize{
      kBufferDOffset + ((VolumeElementTrait::kDimension == 3) ? SharedComponent::kBufferSize : Usize{0})};
  static constexpr Usize kSharedBufferBytes{kSharedBufferSize * sizeof(Real)};

  static_assert(kSharedBufferBytes <= Device::kTensorSharedMemoryBudget,
                makeStaticAssertMessage("AffineVolumeGradientPlan shared memory (", kSharedBufferBytes,
                                        " bytes) exceeds kTensorSharedMemoryBudget (",
                                        Device::kTensorSharedMemoryBudget, " bytes)."));
};

// Per-order register/SMEM caching policy for Recursive Woodbury device solvers (calibrated on A100):
//   2D P3/P4: P_j cached in thread registers, D in SMEM; 2D P5: P_j & D in SMEM (< 4.7 KiB).
//   3D P3: P_{kj} & D_k in registers, SMEM holds only S_3 (4.25 KiB).
//   3D P4: P_{kj} in registers, SMEM holds D_k + S_3 (12.8 KiB).
//   3D P5: P_{kj}, D_k, S_3 in SMEM (49.5 KiB) when budget permits, else streamed from L1/L2 global AoSoA.
template <typename VolumeElementTrait>
  requires UsesRecursiveWoodburyMassInverse<VolumeElementTrait>
struct RecursiveWoodburyCacheConfig {
  using Layout = RecursiveWoodburyLayout<VolumeElementTrait>;
  static constexpr bool kCachePInRegister{VolumeElementTrait::kPolynomialOrder <= 4};
  static constexpr bool kCacheDInRegister{(VolumeElementTrait::kDimension == 3) &&
                                          (VolumeElementTrait::kPolynomialOrder <= 3)};
  static constexpr Isize kPRegisterSize{kCachePInRegister ? Layout::kTau1d : 1};
  static constexpr Isize kDRegisterSize{kCacheDInRegister ? Layout::kTau1d : 1};
  static constexpr Isize kSharedStartScalar = []() consteval -> Isize {
    if constexpr (VolumeElementTrait::kDimension == 2) {
      return kCachePInRegister ? Layout::offsetD() : 0;
    } else if constexpr (VolumeElementTrait::kDimension == 3) {
      if constexpr (kCacheDInRegister) {
        return Layout::offsetS3();
      } else if constexpr (kCachePInRegister) {
        return Layout::offsetD(0);
      } else {
        return 0;
      }
    } else {
      static_assert(false, "Unsupported dimension.");
    }
  }();
  static constexpr Isize kSharedScalars{Layout::kBaseScalars - kSharedStartScalar};
};

template <typename VolumeElementTrait>
  requires UsesRecursiveWoodburyMassInverse<VolumeElementTrait>
struct RecursiveWoodburyThreadFactors {
  using Cache = RecursiveWoodburyCacheConfig<VolumeElementTrait>;
  Device::StaticVector<Real, Cache::kPRegisterSize> p_block_;
  Device::StaticVector<Real, Cache::kDRegisterSize> d_block_;
};

struct RecursiveWoodburyUpdateStrategy {
  int batch_size_;
  bool stage_recursive_woodbury_in_shared_;
  bool stage_full_residual_;
};

// Compile-time single-buffer SMEM plan for Recursive Woodbury updateBasis across 32 KiB Develop, 64 KiB, 99 KiB, and
// 163 KiB GPUs. Matches A100 optimal configuration: 3D P3 -> BatchC=1 with staged residual; 3D P4/P5 -> BatchC=5;
// 2D -> 0-barrier single-warp solve with staged residual.
template <typename VolumeElementTrait, int ConservedVariableNumber>
  requires UsesRecursiveWoodburyMassInverse<VolumeElementTrait>
struct RecursiveWoodburyUpdatePlan {
  using Layout = RecursiveWoodburyLayout<VolumeElementTrait>;
  using WorkGroup = Device::RecursiveWoodburyWorkGroup<VolumeElementTrait>;
  using Cache = RecursiveWoodburyCacheConfig<VolumeElementTrait>;
  using SharedTransform1d = Device::SharedSquareMatrix<Real, VolumeElementTrait::kNodeNumber1d>;

  [[nodiscard]] static consteval Usize requiredScalars(const int batch_size,
                                                       const bool stage_recursive_woodbury_in_shared,
                                                       const bool stage_full_residual) {
    const Usize factor_scalars = stage_recursive_woodbury_in_shared
                                     ? static_cast<Usize>(WorkGroup::kElementBlock * Cache::kSharedScalars)
                                     : Usize{0};
    const Usize transform_scalars = SharedTransform1d::kBufferSize;
    if constexpr (VolumeElementTrait::kDimension == 2) {
      const Usize residual_scalars = static_cast<Usize>(
          ConservedVariableNumber * VolumeElementTrait::kBasisFunctionNumber * WorkGroup::kElementBlock);
      return transform_scalars + factor_scalars + residual_scalars;
    } else if constexpr (VolumeElementTrait::kDimension == 3) {
      const Usize solve_scalars = static_cast<Usize>(
          (2 * batch_size * VolumeElementTrait::kBasisFunctionNumber + 2 * batch_size * Layout::kPlaneNodeNumber) *
          WorkGroup::kElementBlock);
      const Usize residual_scalars =
          (stage_full_residual && batch_size < ConservedVariableNumber)
              ? static_cast<Usize>(ConservedVariableNumber * VolumeElementTrait::kBasisFunctionNumber *
                                   WorkGroup::kElementBlock)
              : Usize{0};
      return transform_scalars + factor_scalars + solve_scalars + residual_scalars;
    } else {
      static_assert(false, "Unsupported dimension.");
    }
  }

  [[nodiscard]] static consteval RecursiveWoodburyUpdateStrategy selectStrategy() {
    if constexpr (VolumeElementTrait::kDimension == 2) {
      return {.batch_size_ = 1, .stage_recursive_woodbury_in_shared_ = true, .stage_full_residual_ = true};
    } else if constexpr (VolumeElementTrait::kDimension == 3) {
      if constexpr (VolumeElementTrait::kPolynomialOrder >= 4) {
        if (requiredScalars(ConservedVariableNumber, true, false) * sizeof(Real) <= Device::kTensorSharedMemoryBudget) {
          return {.batch_size_ = ConservedVariableNumber,
                  .stage_recursive_woodbury_in_shared_ = true,
                  .stage_full_residual_ = false};
        }
      }
      if (requiredScalars(1, true, true) * sizeof(Real) <= Device::kTensorSharedMemoryBudget) {
        return {.batch_size_ = 1, .stage_recursive_woodbury_in_shared_ = true, .stage_full_residual_ = true};
      }
      if (requiredScalars(1, true, false) * sizeof(Real) <= Device::kTensorSharedMemoryBudget) {
        return {.batch_size_ = 1, .stage_recursive_woodbury_in_shared_ = true, .stage_full_residual_ = false};
      }
      if (requiredScalars(1, false, true) * sizeof(Real) <= Device::kTensorSharedMemoryBudget) {
        return {.batch_size_ = 1, .stage_recursive_woodbury_in_shared_ = false, .stage_full_residual_ = true};
      }
      return {.batch_size_ = 1, .stage_recursive_woodbury_in_shared_ = false, .stage_full_residual_ = false};
    } else {
      static_assert(false, "Unsupported dimension.");
    }
  }

  static constexpr RecursiveWoodburyUpdateStrategy kStrategy{selectStrategy()};
  static constexpr int kBatchSize{kStrategy.batch_size_};
  static constexpr bool kStageRecursiveWoodburyInShared{kStrategy.stage_recursive_woodbury_in_shared_};
  static constexpr bool kStageFullResidual{kStrategy.stage_full_residual_};
  static constexpr bool kHasFullResidualBuffer{(VolumeElementTrait::kDimension == 2) ||
                                               (kStageFullResidual && (kBatchSize < ConservedVariableNumber))};
  static constexpr Usize kTransform1dOffset{0};
  static constexpr Usize kFactorOffset{SharedTransform1d::kBufferSize};
  static constexpr Usize kFactorBufferSize{kStageRecursiveWoodburyInShared
                                               ? static_cast<Usize>(WorkGroup::kElementBlock * Cache::kSharedScalars)
                                               : Usize{0}};
  static constexpr Usize kBatchVectorSize{
      static_cast<Usize>(kBatchSize * VolumeElementTrait::kBasisFunctionNumber * WorkGroup::kElementBlock)};
  static constexpr Usize kBatchPlaneSize{
      static_cast<Usize>(kBatchSize * Layout::kPlaneNodeNumber * WorkGroup::kElementBlock)};
  static constexpr Usize kVectorOffset{kFactorOffset + kFactorBufferSize};
  static constexpr Usize kTransformedOffset{kVectorOffset + kBatchVectorSize};
  static constexpr Usize kOuterSumOffset{kTransformedOffset + kBatchVectorSize};
  static constexpr Usize kLambdaOffset{kOuterSumOffset + kBatchPlaneSize};
  static constexpr Usize kFullResidualOffset{(VolumeElementTrait::kDimension == 2) ? (kFactorOffset + kFactorBufferSize)
                                                                                   : (kLambdaOffset + kBatchPlaneSize)};
  static constexpr Usize kSharedBufferSize{
      requiredScalars(kBatchSize, kStageRecursiveWoodburyInShared, kStageFullResidual)};
  static constexpr Usize kSharedBufferBytes{kSharedBufferSize * sizeof(Real)};

  static_assert(ConservedVariableNumber % kBatchSize == 0,
                "RecursiveWoodburyUpdatePlan kBatchSize must divide ConservedVariableNumber.");
  static_assert(kSharedBufferBytes <= Device::kTensorSharedMemoryBudget,
                makeStaticAssertMessage("RecursiveWoodburyUpdatePlan shared memory (", kSharedBufferBytes,
                                        " bytes) exceeds kTensorSharedMemoryBudget (",
                                        Device::kTensorSharedMemoryBudget, " bytes)."));
};

// Zero-overhead view factory partitioning one shared_buffer across Recursive Woodbury stages.
template <typename VolumeElementTrait, int ConservedVariableNumber>
  requires UsesRecursiveWoodburyMassInverse<VolumeElementTrait>
struct RecursiveWoodburyWorkspace {
  using Plan = RecursiveWoodburyUpdatePlan<VolumeElementTrait, ConservedVariableNumber>;
  using Layout = Plan::Layout;
  using WorkGroup = Plan::WorkGroup;
  using Cache = Plan::Cache;
  using SharedTransform1d = Plan::SharedTransform1d;
  using SharedFactor = Device::SharedMatrix<Real, 1, Plan::kStageRecursiveWoodburyInShared ? Cache::kSharedScalars : 1,
                                            WorkGroup::kElementBlock>;
  using SharedFullResidual =
      Device::SharedMatrix<Real, Plan::kHasFullResidualBuffer ? ConservedVariableNumber : 1,
                           Plan::kHasFullResidualBuffer ? VolumeElementTrait::kBasisFunctionNumber : 1,
                           WorkGroup::kElementBlock>;
  using SharedBatchVector =
      Device::SharedMatrix<Real, Plan::kBatchSize, VolumeElementTrait::kBasisFunctionNumber, WorkGroup::kElementBlock>;
  using SharedBatchPlane =
      Device::SharedMatrix<Real, Plan::kBatchSize, Layout::kPlaneNodeNumber, WorkGroup::kElementBlock>;

  const sycl::local_accessor<Real, 1>& buffer_;
  const Isize local_element_;

  [[nodiscard]] [[gnu::always_inline]] SharedTransform1d transform1d() const {
    return SharedTransform1d{this->buffer_, Plan::kTransform1dOffset};
  }

  [[nodiscard]] [[gnu::always_inline]] SharedFactor factor(const Isize element) const
    requires Plan::kStageRecursiveWoodburyInShared
  {
    return SharedFactor{this->buffer_, element, Plan::kFactorOffset};
  }

  [[nodiscard]] [[gnu::always_inline]] SharedFactor factor() const
    requires Plan::kStageRecursiveWoodburyInShared
  {
    return this->factor(this->local_element_);
  }

  [[nodiscard]] [[gnu::always_inline]] SharedFullResidual fullResidual(const Isize element) const
    requires Plan::kHasFullResidualBuffer
  {
    return SharedFullResidual{this->buffer_, element, Plan::kFullResidualOffset};
  }

  [[nodiscard]] [[gnu::always_inline]] SharedFullResidual fullResidual() const
    requires Plan::kHasFullResidualBuffer
  {
    return this->fullResidual(this->local_element_);
  }

  [[nodiscard]] [[gnu::always_inline]] SharedBatchVector vector(const Isize element) const
    requires(VolumeElementTrait::kDimension == 3)
  {
    return SharedBatchVector{this->buffer_, element, Plan::kVectorOffset};
  }

  [[nodiscard]] [[gnu::always_inline]] SharedBatchVector vector() const
    requires(VolumeElementTrait::kDimension == 3)
  {
    return this->vector(this->local_element_);
  }

  [[nodiscard]] [[gnu::always_inline]] SharedBatchVector transformed() const
    requires(VolumeElementTrait::kDimension == 3)
  {
    return SharedBatchVector{this->buffer_, this->local_element_, Plan::kTransformedOffset};
  }

  [[nodiscard]] [[gnu::always_inline]] SharedBatchPlane outerSum() const
    requires(VolumeElementTrait::kDimension == 3)
  {
    return SharedBatchPlane{this->buffer_, this->local_element_, Plan::kOuterSumOffset};
  }

  [[nodiscard]] [[gnu::always_inline]] SharedBatchPlane lambda() const
    requires(VolumeElementTrait::kDimension == 3)
  {
    return SharedBatchPlane{this->buffer_, this->local_element_, Plan::kLambdaOffset};
  }
};

// Device pure-algebra Affine mass-inverse and direct volume-gradient primitives.
// All device helpers carry [[gnu::always_inline]] to prevent icpx from outlining local_accessor arguments to stack.
template <typename VolumeElementTrait>
  requires IsTensorProductElement<VolumeElementTrait>
struct MassOperatorDeviceBase {
  template <int Axis>
  [[nodiscard]] static consteval Isize getNodeAxisStride() {
    if constexpr (Axis == 0) {
      return 1;
    } else if constexpr (Axis == 1) {
      return VolumeElementTrait::kNodeNumber1d;
    } else if constexpr (Axis == 2) {
      return VolumeElementTrait::kNodeNumber1d * VolumeElementTrait::kNodeNumber1d;
    } else {
      static_assert(false, "Unsupported contraction axis.");
    }
  }

  template <int Axis, bool ScaleOutput, int BatchRows, int ElementBlock, int ThreadPerElement>
  [[gnu::always_inline]] static void contractNodeAxisInShared(
      const Device::ElementWorkItem<ElementBlock, ThreadPerElement>& work_item,
      const Device::SharedSquareMatrix<Real, VolumeElementTrait::kNodeNumber1d>& shared_operator_1d,
      const Device::SharedMatrix<Real, BatchRows, VolumeElementTrait::kBasisFunctionNumber, ElementBlock>& source,
      Device::SharedMatrix<Real, BatchRows, VolumeElementTrait::kBasisFunctionNumber, ElementBlock>& destination,
      const Real output_scale = 1.0_r) {
    constexpr Isize kStride{getNodeAxisStride<Axis>()};
    if (work_item.isValid()) {
      for (Isize tensor_node = work_item.local_thread_; tensor_node < VolumeElementTrait::kBasisFunctionNumber;
           tensor_node += ThreadPerElement) {
        const Isize axis_index = [&]() -> Isize {
          if constexpr (Axis == VolumeElementTrait::kDimension - 1) {
            return tensor_node / kStride;
          } else {
            return (tensor_node / kStride) % VolumeElementTrait::kNodeNumber1d;
          }
        }();
        const Isize line_base = tensor_node - axis_index * kStride;
        Device::StaticVector<Real, BatchRows> accumulator;
        accumulator.setZero();
#pragma unroll
        for (Isize input_index = 0; input_index < VolumeElementTrait::kNodeNumber1d; input_index++) {
          const Real weight = shared_operator_1d(axis_index, input_index);
#pragma unroll
          for (Isize component = 0; component < BatchRows; component++) {
            accumulator(component) += weight * source(component, line_base + input_index * kStride);
          }
        }
#pragma unroll
        for (Isize component = 0; component < BatchRows; component++) {
          if constexpr (ScaleOutput) {
            destination(component, tensor_node) = output_scale * accumulator(component);
          } else {
            destination(component, tensor_node) = accumulator(component);
          }
        }
      }
    }
    work_item.barrier();
  }

  template <int Axis, int ElementBlock, int ThreadPerElement>
  [[gnu::always_inline]] static void contractNodeAxisMassStiffnessPairInShared(
      const Device::ElementWorkItem<ElementBlock, ThreadPerElement>& work_item,
      const Device::SharedSquareMatrix<Real, VolumeElementTrait::kNodeNumber1d>& shared_mass_1d,
      const Device::SharedSquareMatrix<Real, VolumeElementTrait::kNodeNumber1d>& shared_stiffness_1d,
      const Device::SharedMatrix<Real, 1, VolumeElementTrait::kBasisFunctionNumber, ElementBlock>& source,
      Device::SharedMatrix<Real, 1, VolumeElementTrait::kBasisFunctionNumber, ElementBlock>& destination_mass,
      Device::SharedMatrix<Real, 1, VolumeElementTrait::kBasisFunctionNumber, ElementBlock>& destination_stiffness) {
    constexpr Isize kStride{getNodeAxisStride<Axis>()};
    if (work_item.isValid()) {
      for (Isize tensor_node = work_item.local_thread_; tensor_node < VolumeElementTrait::kBasisFunctionNumber;
           tensor_node += ThreadPerElement) {
        const Isize axis_index = [&]() -> Isize {
          if constexpr (Axis == VolumeElementTrait::kDimension - 1) {
            return tensor_node / kStride;
          } else {
            return (tensor_node / kStride) % VolumeElementTrait::kNodeNumber1d;
          }
        }();
        const Isize line_base = tensor_node - axis_index * kStride;
        Real sum_mass = 0.0_r;
        Real sum_stiffness = 0.0_r;
#pragma unroll
        for (Isize input_index = 0; input_index < VolumeElementTrait::kNodeNumber1d; input_index++) {
          const Real value = source(0, line_base + input_index * kStride);
          sum_mass += shared_mass_1d(axis_index, input_index) * value;
          sum_stiffness += shared_stiffness_1d(axis_index, input_index) * value;
        }
        destination_mass(0, tensor_node) = sum_mass;
        destination_stiffness(0, tensor_node) = sum_stiffness;
      }
    }
    work_item.barrier();
  }

  // Apply 2D/3D affine inverse mass |J_E|^{-1} (M_1d^{-1} \otimes ...) in shared memory (tensor lex order).
  // Returns the SharedMatrix view holding the scaled solution (buffer_a in 2D, buffer_b in 3D).
  template <int BatchRows, int ElementBlock, int ThreadPerElement>
  [[gnu::always_inline]] static Device::SharedMatrix<Real, BatchRows, VolumeElementTrait::kBasisFunctionNumber,
                                                     ElementBlock>
  applyAffineMassInverseInShared(
      const Device::ElementWorkItem<ElementBlock, ThreadPerElement>& work_item, const Real inverse_jacobian_determinant,
      const Device::SharedSquareMatrix<Real, VolumeElementTrait::kNodeNumber1d>& shared_mass_inverse_1d,
      Device::SharedMatrix<Real, BatchRows, VolumeElementTrait::kBasisFunctionNumber, ElementBlock>& buffer_a,
      Device::SharedMatrix<Real, BatchRows, VolumeElementTrait::kBasisFunctionNumber, ElementBlock>& buffer_b) {
    contractNodeAxisInShared<0, false>(work_item, shared_mass_inverse_1d, buffer_a, buffer_b);
    if constexpr (VolumeElementTrait::kDimension == 2) {
      contractNodeAxisInShared<1, true>(work_item, shared_mass_inverse_1d, buffer_b, buffer_a,
                                        inverse_jacobian_determinant);
      return buffer_a;
    } else if constexpr (VolumeElementTrait::kDimension == 3) {
      contractNodeAxisInShared<1, false>(work_item, shared_mass_inverse_1d, buffer_b, buffer_a);
      contractNodeAxisInShared<2, true>(work_item, shared_mass_inverse_1d, buffer_a, buffer_b,
                                        inverse_jacobian_determinant);
      return buffer_b;
    } else {
      static_assert(false, "Unsupported dimension.");
    }
  }

  // Apply 2D/3D direct affine volume gradient residual via 1D (M_1d, S_1d) contractions (zero quadrature loop).
  template <int ConservedVariableNumber, int ElementBlock, int ThreadPerElement>
  [[gnu::always_inline]] static void applyAffineVolumeGradientInShared(
      const Device::ElementWorkItem<ElementBlock, ThreadPerElement>& work_item,
      const sycl::local_accessor<Real, 1>& shared_buffer,
      const Device::SharedSquareMatrix<Real, VolumeElementTrait::kNodeNumber1d>& shared_mass_1d,
      const Device::SharedSquareMatrix<Real, VolumeElementTrait::kNodeNumber1d>& shared_stiffness_1d,
      const Device::StaticMatrix<Real, VolumeElementTrait::kDimension, VolumeElementTrait::kDimension>& affine_cofactor,
      const Device::ArrayView<const Real, ConservedVariableNumber, VolumeElementTrait::kBasisFunctionNumber>
          variable_basis_function_coefficient_array,
      const Device::ArrayView<Real, ConservedVariableNumber * VolumeElementTrait::kDimension,
                              VolumeElementTrait::kBasisFunctionNumber>
          variable_volume_gradient_residual_array) {
    using Plan = AffineVolumeGradientPlan<VolumeElementTrait, ConservedVariableNumber>;
    using SharedComponent = Device::SharedMatrix<Real, 1, VolumeElementTrait::kBasisFunctionNumber, ElementBlock>;
    SharedComponent shared_a{shared_buffer, work_item.local_element_, Plan::kBufferAOffset};
    SharedComponent shared_b{shared_buffer, work_item.local_element_, Plan::kBufferBOffset};
    SharedComponent shared_c{shared_buffer, work_item.local_element_, Plan::kBufferCOffset};
    [[maybe_unused]] SharedComponent shared_d{
        shared_buffer, work_item.local_element_,
        (VolumeElementTrait::kDimension == 3) ? Plan::kBufferDOffset : Plan::kBufferCOffset};
    for (Isize component = 0; component < ConservedVariableNumber; component++) {
      if (work_item.isValid()) {
        const Device::MatrixView<const Real, ConservedVariableNumber, VolumeElementTrait::kBasisFunctionNumber>
            conserved_variable = variable_basis_function_coefficient_array.view(work_item.element_index_);
        for (Isize tensor_node = work_item.local_thread_; tensor_node < VolumeElementTrait::kBasisFunctionNumber;
             tensor_node += ThreadPerElement) {
          shared_a(0, tensor_node) = conserved_variable(
              component, VolumeElementTrait::kTensorToGmshNodeIndex[static_cast<Usize>(tensor_node)]);
        }
      }
      work_item.barrier();
      if constexpr (VolumeElementTrait::kDimension == 2) {
        contractNodeAxisMassStiffnessPairInShared<1>(work_item, shared_mass_1d, shared_stiffness_1d, shared_a, shared_b,
                                                     shared_c);
      } else if constexpr (VolumeElementTrait::kDimension == 3) {
        contractNodeAxisMassStiffnessPairInShared<2>(work_item, shared_mass_1d, shared_stiffness_1d, shared_a, shared_b,
                                                     shared_c);
        contractNodeAxisMassStiffnessPairInShared<1>(work_item, shared_mass_1d, shared_stiffness_1d, shared_b, shared_a,
                                                     shared_d);
        contractNodeAxisInShared<1, false>(work_item, shared_mass_1d, shared_c, shared_b);
      }
      if (work_item.isValid()) {
        const Device::MatrixView<Real, ConservedVariableNumber * VolumeElementTrait::kDimension,
                                 VolumeElementTrait::kBasisFunctionNumber>
            volume_gradient_residual = variable_volume_gradient_residual_array.view(work_item.element_index_);
        for (Isize tensor_node = work_item.local_thread_; tensor_node < VolumeElementTrait::kBasisFunctionNumber;
             tensor_node += ThreadPerElement) {
          const Isize node_i = tensor_node % VolumeElementTrait::kNodeNumber1d;
          const Isize line_base = tensor_node - node_i;
          Device::StaticVector<Real, VolumeElementTrait::kDimension> reference_residual;
          reference_residual.setZero();
#pragma unroll
          for (Isize input_i = 0; input_i < VolumeElementTrait::kNodeNumber1d; input_i++) {
            const Real weight_mass = shared_mass_1d(node_i, input_i);
            const Real weight_stiffness = shared_stiffness_1d(node_i, input_i);
            const Isize source_node = line_base + input_i;
            if constexpr (VolumeElementTrait::kDimension == 2) {
              reference_residual(0) += weight_stiffness * shared_b(0, source_node);
              reference_residual(1) += weight_mass * shared_c(0, source_node);
            } else if constexpr (VolumeElementTrait::kDimension == 3) {
              reference_residual(0) += weight_stiffness * shared_a(0, source_node);
              reference_residual(1) += weight_mass * shared_d(0, source_node);
              reference_residual(2) += weight_mass * shared_b(0, source_node);
            }
          }
          const Isize gmsh_node = VolumeElementTrait::kTensorToGmshNodeIndex[static_cast<Usize>(tensor_node)];
#pragma unroll
          for (Isize direction = 0; direction < VolumeElementTrait::kDimension; direction++) {
            Real physical_residual = 0.0_r;
#pragma unroll
            for (Isize reference_axis = 0; reference_axis < VolumeElementTrait::kDimension; reference_axis++) {
              physical_residual += affine_cofactor(direction, reference_axis) * reference_residual(reference_axis);
            }
            volume_gradient_residual(component * VolumeElementTrait::kDimension + direction, gmsh_node) =
                physical_residual;
          }
        }
      }
      if (component + 1 < ConservedVariableNumber) {
        work_item.barrier();
      }
    }
  }
};

// Device pure-algebra mass operator (P1-P2 inherit affine primitives; P3-P5 add Recursive Woodbury solvers).
template <typename VolumeElementTrait>
  requires IsTensorProductElement<VolumeElementTrait>
struct MassOperatorDevice : MassOperatorDeviceBase<VolumeElementTrait> {};

template <typename VolumeElementTrait>
  requires UsesRecursiveWoodburyMassInverse<VolumeElementTrait>
struct MassOperatorDevice<VolumeElementTrait> : MassOperatorDeviceBase<VolumeElementTrait> {
  template <int Dimension1d, typename ReadEntry>
  [[gnu::always_inline]] static void applyPackedSymmetric(ReadEntry&& read_entry,
                                                          const Device::StaticVector<Real, Dimension1d>& input,
                                                          Device::StaticVector<Real, Dimension1d>& output) {
    output.setZero();
#pragma unroll
    for (Isize row = 0; row < Dimension1d; row++) {
      const Isize row_triangle = (row * (row + 1)) / 2;
      output(row) += read_entry(row_triangle + row) * input(row);
#pragma unroll
      for (Isize col = 0; col < row; col++) {
        const Real value = read_entry(row_triangle + col);
        output(row) += value * input(col);
        output(col) += value * input(row);
      }
    }
  }

  template <bool Transpose>
  [[gnu::always_inline]] static void shuffleTransformJ(
      const Device::RecursiveWoodburyWorkItem<VolumeElementTrait>& work_item,
      const Device::SharedSquareMatrix<Real, VolumeElementTrait::kNodeNumber1d>& shared_transform_1d,
      const Device::StaticVector<Real, VolumeElementTrait::kNodeNumber1d>& input,
      Device::StaticVector<Real, VolumeElementTrait::kNodeNumber1d>& output) {
    const sycl::sub_group sub_group = work_item.subGroup();
    output.setZero();
#pragma unroll
    for (Isize source_j = 0; source_j < VolumeElementTrait::kNodeNumber1d; source_j++) {
      const std::uint32_t source_lane =
          work_item.active_plane_
              ? static_cast<std::uint32_t>(work_item.plane_base_lane_ + source_j * Device::kAoSoABlockSize +
                                           work_item.local_element_)
              : 0U;
      Real transform_weight = 0.0_r;
      if (work_item.active_plane_) {
        transform_weight = Transpose ? shared_transform_1d(source_j, work_item.node_j_)
                                     : shared_transform_1d(work_item.node_j_, source_j);
      }
#pragma unroll
      for (Isize node_i = 0; node_i < VolumeElementTrait::kNodeNumber1d; node_i++) {
        const Real value = sycl::select_from_group(sub_group, input(node_i), source_lane);
        if (work_item.isValid()) {
          output(node_i) += transform_weight * value;
        }
      }
    }
  }

  [[gnu::always_inline]] static void reducePlaneSum(
      const Device::RecursiveWoodburyWorkItem<VolumeElementTrait>& work_item,
      Device::StaticVector<Real, VolumeElementTrait::kNodeNumber1d>& vector) {
    const sycl::sub_group sub_group = work_item.subGroup();
    if constexpr (VolumeElementTrait::kNodeNumber1d == 4) {
#pragma unroll
      for (Isize node_i = 0; node_i < VolumeElementTrait::kNodeNumber1d; node_i++) {
        Real value = vector(node_i);
        value += sycl::permute_group_by_xor(sub_group, value, 4U);
        value += sycl::permute_group_by_xor(sub_group, value, 8U);
        vector(node_i) = value;
      }
    } else {
      Device::StaticVector<Real, VolumeElementTrait::kNodeNumber1d> accumulator;
      accumulator.setZero();
#pragma unroll
      for (Isize source_j = 0; source_j < VolumeElementTrait::kNodeNumber1d; source_j++) {
        const std::uint32_t source_lane =
            work_item.active_plane_
                ? static_cast<std::uint32_t>(work_item.plane_base_lane_ + source_j * Device::kAoSoABlockSize +
                                             work_item.local_element_)
                : 0U;
#pragma unroll
        for (Isize node_i = 0; node_i < VolumeElementTrait::kNodeNumber1d; node_i++) {
          const Real value = sycl::select_from_group(sub_group, vector(node_i), source_lane);
          if (work_item.isValid()) {
            accumulator(node_i) += value;
          }
        }
      }
      vector = accumulator;
    }
  }

  template <typename ApplyP, typename ApplyD>
  [[gnu::always_inline]] static void solvePlane(
      const Device::RecursiveWoodburyWorkItem<VolumeElementTrait>& work_item, ApplyP&& apply_p, ApplyD&& apply_d,
      const Device::StaticVector<Real, VolumeElementTrait::kNodeNumber1d>& plane_rhs,
      Device::StaticVector<Real, VolumeElementTrait::kNodeNumber1d>& plane_solution) {
    Device::StaticVector<Real, VolumeElementTrait::kNodeNumber1d> work_vector;
    work_vector.setZero();
    if (work_item.isValid()) {
      apply_p(plane_rhs, work_vector);
    }
    reducePlaneSum(work_item, work_vector);
    plane_solution.setZero();
    if (work_item.isValid()) {
      Device::StaticVector<Real, VolumeElementTrait::kNodeNumber1d> difference;
      apply_d(work_vector, difference);
#pragma unroll
      for (Isize node_i = 0; node_i < VolumeElementTrait::kNodeNumber1d; node_i++) {
        difference(node_i) = plane_rhs(node_i) - difference(node_i);
      }
      apply_p(difference, plane_solution);
    }
  }

  template <bool Transpose, int BatchSize, int ElementBlock>
  [[gnu::always_inline]] static void contractTransformK(
      const Device::RecursiveWoodburyWorkItem<VolumeElementTrait>& work_item,
      const Device::SharedSquareMatrix<Real, VolumeElementTrait::kNodeNumber1d>& shared_transform_1d,
      const Device::SharedMatrix<Real, BatchSize, VolumeElementTrait::kBasisFunctionNumber, ElementBlock>&
          shared_vector,
      const Isize batch, Device::StaticVector<Real, VolumeElementTrait::kNodeNumber1d>& output)
    requires(VolumeElementTrait::kDimension == 3)
  {
    output.setZero();
    if (work_item.isValid()) {
#pragma unroll
      for (Isize input_k = 0; input_k < VolumeElementTrait::kNodeNumber1d; input_k++) {
        const Real weight_k = Transpose ? shared_transform_1d(input_k, work_item.node_k_)
                                        : shared_transform_1d(work_item.node_k_, input_k);
        const Isize base_tensor_node =
            VolumeElementTrait::kNodeNumber1d * (work_item.node_j_ + VolumeElementTrait::kNodeNumber1d * input_k);
#pragma unroll
        for (Isize node_i = 0; node_i < VolumeElementTrait::kNodeNumber1d; node_i++) {
          output(node_i) += weight_k * shared_vector(batch, base_tensor_node + node_i);
        }
      }
    }
  }

  template <int ConservedVariableNumber>
  [[gnu::always_inline]] static void loadRecursiveWoodburySharedTail(
      const Device::RecursiveWoodburyWorkItem<VolumeElementTrait>& work_item, const ElementBucketRange bucket,
      const Device::ArrayView<const Real, RecursiveWoodburyLayout<VolumeElementTrait>::kBaseScalars>
          recursive_woodbury_factor_array,
      const RecursiveWoodburyWorkspace<VolumeElementTrait, ConservedVariableNumber>& workspace) {
    using Plan = RecursiveWoodburyUpdatePlan<VolumeElementTrait, ConservedVariableNumber>;
    if constexpr (Plan::kStageRecursiveWoodburyInShared) {
      using Cache = RecursiveWoodburyCacheConfig<VolumeElementTrait>;
      using WorkGroup = Device::RecursiveWoodburyWorkGroup<VolumeElementTrait>;
      constexpr Isize kTotalScalars{WorkGroup::kElementBlock * Cache::kSharedScalars};
      for (Isize index = work_item.local_id_; index < kTotalScalars; index += WorkGroup::kWorkGroupSize) {
        const Isize local_element = index % WorkGroup::kElementBlock;
        const Isize scalar_offset = index / WorkGroup::kElementBlock;
        const Isize local_bucket_element = work_item.group_element_base_ + local_element;
        workspace.factor(local_element)(0, scalar_offset) =
            (local_bucket_element < bucket.count_)
                ? recursive_woodbury_factor_array.view(bucket.bucket_offset_ +
                                                       local_bucket_element)(Cache::kSharedStartScalar + scalar_offset)
                : 0.0_r;
      }
    }
  }

  [[gnu::always_inline]] static void loadRecursiveWoodburyThreadFactors(
      const Device::RecursiveWoodburyWorkItem<VolumeElementTrait>& work_item, const ElementBucketRange bucket,
      const Device::ArrayView<const Real, RecursiveWoodburyLayout<VolumeElementTrait>::kBaseScalars>
          recursive_woodbury_factor_array,
      RecursiveWoodburyThreadFactors<VolumeElementTrait>& thread_factors) {
    using Layout = RecursiveWoodburyLayout<VolumeElementTrait>;
    using Cache = RecursiveWoodburyCacheConfig<VolumeElementTrait>;
    if (!work_item.isValid()) {
      return;
    }
    const Device::VectorView<const Real, Layout::kBaseScalars> recursive_woodbury_view =
        recursive_woodbury_factor_array.view(work_item.bucketIndex(bucket));
    if constexpr (Cache::kCachePInRegister) {
      const Isize p_offset = [&]() -> Isize {
        if constexpr (VolumeElementTrait::kDimension == 2) {
          return Layout::offsetP(work_item.node_j_);
        } else if constexpr (VolumeElementTrait::kDimension == 3) {
          return Layout::offsetP(work_item.node_k_, work_item.node_j_);
        } else {
          static_assert(false, "Unsupported dimension.");
        }
      }();
#pragma unroll
      for (Isize scalar_index = 0; scalar_index < Layout::kTau1d; scalar_index++) {
        thread_factors.p_block_(scalar_index) = recursive_woodbury_view(p_offset + scalar_index);
      }
    }
    if constexpr (Cache::kCacheDInRegister) {
      const Isize d_offset = Layout::offsetD(work_item.node_k_);
#pragma unroll
      for (Isize scalar_index = 0; scalar_index < Layout::kTau1d; scalar_index++) {
        thread_factors.d_block_(scalar_index) = recursive_woodbury_view(d_offset + scalar_index);
      }
    }
  }

  template <bool InRegister, bool InShared, int SharedStartScalar, int ConservedVariableNumber>
  [[gnu::always_inline]] static void applyPackedBlock(
      const Device::RecursiveWoodburyWorkItem<VolumeElementTrait>& work_item, const ElementBucketRange bucket,
      const Device::StaticVector<Real, InRegister ? RecursiveWoodburyLayout<VolumeElementTrait>::kTau1d : 1>&
          register_block,
      const RecursiveWoodburyWorkspace<VolumeElementTrait, ConservedVariableNumber>& workspace,
      const Device::ArrayView<const Real, RecursiveWoodburyLayout<VolumeElementTrait>::kBaseScalars>
          recursive_woodbury_factor_array,
      const Isize raw_offset, const Device::StaticVector<Real, VolumeElementTrait::kNodeNumber1d>& input,
      Device::StaticVector<Real, VolumeElementTrait::kNodeNumber1d>& output) {
    if constexpr (InRegister) {
      applyPackedSymmetric<VolumeElementTrait::kNodeNumber1d>(
          [&] [[gnu::always_inline]] (const Isize entry_index) -> Real { return register_block(entry_index); }, input,
          output);
    } else if constexpr (InShared) {
      const Isize shared_offset = raw_offset - SharedStartScalar;
      applyPackedSymmetric<VolumeElementTrait::kNodeNumber1d>(
          [&] [[gnu::always_inline]] (const Isize entry_index) -> Real {
            return workspace.factor()(0, shared_offset + entry_index);
          },
          input, output);
    } else {
      const Device::VectorView<const Real, RecursiveWoodburyLayout<VolumeElementTrait>::kBaseScalars> factor_view =
          recursive_woodbury_factor_array.view(work_item.bucketIndex(bucket));
      applyPackedSymmetric<VolumeElementTrait::kNodeNumber1d>(
          [&] [[gnu::always_inline]] (const Isize entry_index) -> Real {
            return factor_view(raw_offset + entry_index);
          },
          input, output);
    }
  }

  // Zero-barrier single-warp 2D Recursive Woodbury solve (Quadrangle P3-P5).
  // Input: rhs_vector holds thread's line (i=0..n-1) at (local_element, node_j).
  template <int ConservedVariableNumber>
  [[gnu::always_inline]] static void solveRecursiveWoodbury2dSingle(
      const Device::RecursiveWoodburyWorkItem<VolumeElementTrait>& work_item,
      const RecursiveWoodburyThreadFactors<VolumeElementTrait>& thread_factors,
      const RecursiveWoodburyWorkspace<VolumeElementTrait, ConservedVariableNumber>& workspace,
      const Device::StaticVector<Real, VolumeElementTrait::kNodeNumber1d>& rhs_vector,
      Device::StaticVector<Real, VolumeElementTrait::kNodeNumber1d>& solution_vector)
    requires(VolumeElementTrait::kDimension == 2)
  {
    using Layout = RecursiveWoodburyLayout<VolumeElementTrait>;
    using Cache = RecursiveWoodburyCacheConfig<VolumeElementTrait>;
    using Plan = RecursiveWoodburyUpdatePlan<VolumeElementTrait, ConservedVariableNumber>;
    using SharedTransform1d = Plan::SharedTransform1d;
    const SharedTransform1d shared_transform_1d = workspace.transform1d();
    const Device::ArrayView<const Real, Layout::kBaseScalars> unused_global{};
    const ElementBucketRange unused_bucket{};
    auto apply_p = [&] [[gnu::always_inline]] (
                       const Device::StaticVector<Real, VolumeElementTrait::kNodeNumber1d>& input,
                       Device::StaticVector<Real, VolumeElementTrait::kNodeNumber1d>& output) -> void {
      applyPackedBlock<Cache::kCachePInRegister, true, Cache::kSharedStartScalar>(
          work_item, unused_bucket, thread_factors.p_block_, workspace, unused_global,
          Layout::offsetP(work_item.node_j_), input, output);
    };
    auto apply_d = [&] [[gnu::always_inline]] (
                       const Device::StaticVector<Real, VolumeElementTrait::kNodeNumber1d>& input,
                       Device::StaticVector<Real, VolumeElementTrait::kNodeNumber1d>& output) -> void {
      applyPackedBlock<false, true, Cache::kSharedStartScalar>(work_item, unused_bucket, thread_factors.d_block_,
                                                               workspace, unused_global, Layout::offsetD(), input,
                                                               output);
    };
    Device::StaticVector<Real, VolumeElementTrait::kNodeNumber1d> transformed_rhs;
    shuffleTransformJ<true>(work_item, shared_transform_1d, rhs_vector, transformed_rhs);
    Device::StaticVector<Real, VolumeElementTrait::kNodeNumber1d> transformed_solution;
    solvePlane(work_item, apply_p, apply_d, transformed_rhs, transformed_solution);
    shuffleTransformJ<false>(work_item, shared_transform_1d, transformed_solution, solution_vector);
  }

  // Zero-spill batched two-layer 3D Recursive Woodbury solve (Hexahedron P3-P5).
  // Caller populates workspace.vector() and synchronizes before calling; Phase 5 streams each solved line directly to
  // write_solution(batch_index, solution_vector).
  template <int ConservedVariableNumber, typename WriteSolutionCallback>
  [[gnu::always_inline]] static void solveRecursiveWoodbury3dBatch(
      const Device::RecursiveWoodburyWorkItem<VolumeElementTrait>& work_item, const ElementBucketRange bucket,
      const Device::ArrayView<const Real, RecursiveWoodburyLayout<VolumeElementTrait>::kBaseScalars>
          recursive_woodbury_factor_array,
      const RecursiveWoodburyThreadFactors<VolumeElementTrait>& thread_factors,
      const RecursiveWoodburyWorkspace<VolumeElementTrait, ConservedVariableNumber>& workspace,
      WriteSolutionCallback&& write_solution)
    requires(VolumeElementTrait::kDimension == 3)
  {
    using Layout = RecursiveWoodburyLayout<VolumeElementTrait>;
    using Cache = RecursiveWoodburyCacheConfig<VolumeElementTrait>;
    using Plan = RecursiveWoodburyUpdatePlan<VolumeElementTrait, ConservedVariableNumber>;
    using SharedTransform1d = Plan::SharedTransform1d;
    using SharedBatchVector =
        RecursiveWoodburyWorkspace<VolumeElementTrait, ConservedVariableNumber>::SharedBatchVector;
    using SharedBatchPlane = RecursiveWoodburyWorkspace<VolumeElementTrait, ConservedVariableNumber>::SharedBatchPlane;
    const SharedTransform1d shared_transform_1d = workspace.transform1d();
    SharedBatchVector shared_vector = workspace.vector();
    SharedBatchVector shared_transformed = workspace.transformed();
    SharedBatchPlane shared_outer_sum = workspace.outerSum();
    SharedBatchPlane shared_lambda = workspace.lambda();
    const Isize base_tensor_node =
        VolumeElementTrait::kNodeNumber1d * (work_item.node_j_ + VolumeElementTrait::kNodeNumber1d * work_item.node_k_);
    const Isize p_offset_raw = Layout::offsetP(work_item.node_k_, work_item.node_j_);
    const Isize d_offset_raw = Layout::offsetD(work_item.node_k_);
    const Isize s3_offset_raw = Layout::offsetS3();
    const Isize s3_shared_offset = s3_offset_raw - Cache::kSharedStartScalar;
    auto apply_p = [&] [[gnu::always_inline]] (
                       const Device::StaticVector<Real, VolumeElementTrait::kNodeNumber1d>& input,
                       Device::StaticVector<Real, VolumeElementTrait::kNodeNumber1d>& output) -> void {
      applyPackedBlock<Cache::kCachePInRegister, Plan::kStageRecursiveWoodburyInShared, Cache::kSharedStartScalar>(
          work_item, bucket, thread_factors.p_block_, workspace, recursive_woodbury_factor_array, p_offset_raw, input,
          output);
    };
    auto apply_d = [&] [[gnu::always_inline]] (
                       const Device::StaticVector<Real, VolumeElementTrait::kNodeNumber1d>& input,
                       Device::StaticVector<Real, VolumeElementTrait::kNodeNumber1d>& output) -> void {
      applyPackedBlock<Cache::kCacheDInRegister, Plan::kStageRecursiveWoodburyInShared, Cache::kSharedStartScalar>(
          work_item, bucket, thread_factors.d_block_, workspace, recursive_woodbury_factor_array, d_offset_raw, input,
          output);
    };
    // Phase 1: a = (T^T \otimes T^T \otimes I_n) r -> shared_transformed.
#pragma clang loop unroll(disable)
    for (Isize batch = 0; batch < Plan::kBatchSize; batch++) {
      Device::StaticVector<Real, VolumeElementTrait::kNodeNumber1d> stage_k;
      contractTransformK<true>(work_item, shared_transform_1d, shared_vector, batch, stage_k);
      Device::StaticVector<Real, VolumeElementTrait::kNodeNumber1d> transformed;
      shuffleTransformJ<true>(work_item, shared_transform_1d, stage_k, transformed);
      if (work_item.isValid()) {
#pragma unroll
        for (Isize node_i = 0; node_i < VolumeElementTrait::kNodeNumber1d; node_i++) {
          shared_transformed(batch, base_tensor_node + node_i) = transformed(node_i);
        }
      }
    }
    // Barrier 1: Phase 1 complete -> Plane Pass 1 into shared_vector.
    work_item.barrier();
#pragma clang loop unroll(disable)
    for (Isize batch = 0; batch < Plan::kBatchSize; batch++) {
      Device::StaticVector<Real, VolumeElementTrait::kNodeNumber1d> transformed;
      if (work_item.isValid()) {
#pragma unroll
        for (Isize node_i = 0; node_i < VolumeElementTrait::kNodeNumber1d; node_i++) {
          transformed(node_i) = shared_transformed(batch, base_tensor_node + node_i);
        }
      }
      Device::StaticVector<Real, VolumeElementTrait::kNodeNumber1d> plane_solution;
      solvePlane(work_item, apply_p, apply_d, transformed, plane_solution);
      if (work_item.isValid()) {
#pragma unroll
        for (Isize node_i = 0; node_i < VolumeElementTrait::kNodeNumber1d; node_i++) {
          shared_vector(batch, base_tensor_node + node_i) = plane_solution(node_i);
        }
      }
    }
    // Barrier 2: reduce Plane Pass 1 across k into shared_outer_sum.
    work_item.barrier();
    if (work_item.isValid()) {
      const Isize row = work_item.flatRow();
#pragma clang loop unroll(disable)
      for (Isize batch = 0; batch < Plan::kBatchSize; batch++) {
        Real sum_k = 0.0_r;
#pragma unroll
        for (Isize plane_k = 0; plane_k < VolumeElementTrait::kNodeNumber1d; plane_k++) {
          sum_k += shared_vector(batch, row + plane_k * Layout::kPlaneNodeNumber);
        }
        shared_outer_sum(batch, row) = sum_k;
      }
    }
    // Barrier 3: lambda = S_3 * g_outer across all Plan::kBatchSize components (S_3 read once).
    work_item.barrier();
    if (work_item.isValid()) {
      const Isize row = work_item.flatRow();
      Device::StaticVector<Real, Plan::kBatchSize> lambda_value;
      lambda_value.setZero();
      const Isize row_triangle = (row * (row + 1)) / 2;
      auto s3_entry = [&] [[gnu::always_inline]] (const Isize packed_offset) -> Real {
        if constexpr (Plan::kStageRecursiveWoodburyInShared) {
          return workspace.factor()(0, s3_shared_offset + packed_offset);
        } else {
          return recursive_woodbury_factor_array.view(work_item.bucketIndex(bucket))(s3_offset_raw + packed_offset);
        }
      };
#pragma clang loop unroll_count(4)
      for (Isize col = 0; col <= row; col++) {
        const Real s3_value = s3_entry(row_triangle + col);
#pragma unroll
        for (Isize batch = 0; batch < Plan::kBatchSize; batch++) {
          lambda_value(batch) += s3_value * shared_outer_sum(batch, col);
        }
      }
#pragma clang loop unroll_count(4)
      for (Isize col = row + 1; col < Layout::kPlaneNodeNumber; col++) {
        const Real s3_value = s3_entry((col * (col + 1)) / 2 + row);
#pragma unroll
        for (Isize batch = 0; batch < Plan::kBatchSize; batch++) {
          lambda_value(batch) += s3_value * shared_outer_sum(batch, col);
        }
      }
#pragma unroll
      for (Isize batch = 0; batch < Plan::kBatchSize; batch++) {
        shared_lambda(batch, row) = lambda_value(batch);
      }
    }
    // Barrier 4: Plane Pass 2 on (a - lambda) + T along j -> shared_vector.
    work_item.barrier();
#pragma clang loop unroll(disable)
    for (Isize batch = 0; batch < Plan::kBatchSize; batch++) {
      Device::StaticVector<Real, VolumeElementTrait::kNodeNumber1d> shifted_rhs;
      if (work_item.isValid()) {
#pragma unroll
        for (Isize node_i = 0; node_i < VolumeElementTrait::kNodeNumber1d; node_i++) {
          shifted_rhs(node_i) = shared_transformed(batch, base_tensor_node + node_i) -
                                shared_lambda(batch, node_i + VolumeElementTrait::kNodeNumber1d * work_item.node_j_);
        }
      }
      Device::StaticVector<Real, VolumeElementTrait::kNodeNumber1d> plane_solution;
      solvePlane(work_item, apply_p, apply_d, shifted_rhs, plane_solution);
      Device::StaticVector<Real, VolumeElementTrait::kNodeNumber1d> stage_j;
      shuffleTransformJ<false>(work_item, shared_transform_1d, plane_solution, stage_j);
      if (work_item.isValid()) {
#pragma unroll
        for (Isize node_i = 0; node_i < VolumeElementTrait::kNodeNumber1d; node_i++) {
          shared_vector(batch, base_tensor_node + node_i) = stage_j(node_i);
        }
      }
    }
    // Barrier 5: T along k -> stream directly to write_solution(batch, solution_vector).
    work_item.barrier();
    if (work_item.isValid()) {
#pragma clang loop unroll(disable)
      for (Isize batch = 0; batch < Plan::kBatchSize; batch++) {
        Device::StaticVector<Real, VolumeElementTrait::kNodeNumber1d> solution_vector;
        contractTransformK<false>(work_item, shared_transform_1d, shared_vector, batch, solution_vector);
        write_solution(batch, solution_vector);
      }
    }
  }
};

#endif  // SUBROSA_DG_GPU

}  // namespace SubrosaDG

#endif  // SUBROSA_DG_MASS_OPERATOR_CPP_

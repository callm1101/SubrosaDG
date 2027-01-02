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
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <type_traits>

#ifdef SUBROSA_DG_GPU
#include <sycl/group_algorithm.hpp>
#include <sycl/sub_group.hpp>
#include <sycl/sycl.hpp>

#include "Utils/MatrixDevice.cpp"
#include "Utils/WorkGroup.cpp"
#endif  // SUBROSA_DG_GPU

#include "Utils/BasicDataType.cpp"
#include "Utils/Concept.cpp"
#include "Utils/Enum.cpp"
#include "Utils/TensorOperator.cpp"

namespace SubrosaDG {

[[nodiscard]] constexpr Isize packedSymmetricSize(const Isize dimension) { return (dimension * (dimension + 1)) / 2; }

[[nodiscard]] constexpr Isize packedSymmetricIndex(const Isize row, const Isize col) {
  const Isize high = (row >= col) ? row : col;
  const Isize low = (row >= col) ? col : row;
  return (high * (high + 1)) / 2 + low;
}

template <int Size>
inline void symmetrizeMatrix(Eigen::Matrix<double, Size, Size>& matrix) {
  for (Isize first_index = 0; first_index < Size; first_index++) {
    for (Isize second_index = first_index + 1; second_index < Size; second_index++) {
      const double symmetric_value = 0.5 * (matrix(first_index, second_index) + matrix(second_index, first_index));
      matrix(first_index, second_index) = symmetric_value;
      matrix(second_index, first_index) = symmetric_value;
    }
  }
}

template <int Size>
[[nodiscard]] inline bool invertSymmetricPositiveDefinite(const Eigen::Matrix<double, Size, Size>& matrix,
                                                          Eigen::Matrix<double, Size, Size>& inverse) {
  Eigen::Matrix<double, Size, Size> symmetric = matrix;
  symmetrizeMatrix<Size>(symmetric);
  const Eigen::LLT<Eigen::Matrix<double, Size, Size>> llt(symmetric);
  if (llt.info() != Eigen::Success) [[unlikely]] {
    return false;
  }
  inverse.noalias() = llt.solve(Eigen::Matrix<double, Size, Size>::Identity());
  symmetrizeMatrix<Size>(inverse);
  return true;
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
  static constexpr int kFaceNodeNumber{kPlaneNodeNumber};
  static constexpr int kFaceOperatorBlockScalars{kTauPlane};
  static constexpr int kFaceOperatorScalars{VolumeElementTrait::kAdjacencyNumber * kTauPlane};

  static_assert(VolumeElementTrait::kQuadratureNumber1d == VolumeElementTrait::kNodeNumber1d + 1,
                "RecursiveWoodburyLayout requires exactly one extra 1D quadrature point (q1 == n1 + 1).");
  static_assert(kFaceNodeNumber == VolumeElementTrait::kMaxAdjacencyNodeNumber,
                "RecursiveWoodburyLayout requires tensor-product face node count to match kPlaneNodeNumber.");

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

  [[nodiscard]] static constexpr Isize offsetFaceOperator(const Isize face_index) {
    return face_index * kFaceOperatorBlockScalars;
  }
};

// Shared 1D reference mass, inverse mass, and stiffness preprocessing for tensor and semi-tensor elements.
template <typename VolumeElementTrait>
  requires IsFactorizedElement<VolumeElementTrait>
struct MassOperator1dBase {
  static void computeReference1dMassAndStiffness(
      const Eigen::Matrix<double, VolumeElementTrait::kQuadratureNumber1d, VolumeElementTrait::kNodeNumber1d>& basis_1d,
      const Eigen::Matrix<double, VolumeElementTrait::kQuadratureNumber1d, VolumeElementTrait::kNodeNumber1d>&
          gradient_basis_1d,
      const Eigen::Vector<double, VolumeElementTrait::kQuadratureNumber1d>& weights_1d,
      Eigen::Matrix<double, VolumeElementTrait::kNodeNumber1d, VolumeElementTrait::kNodeNumber1d>& mass_matrix_1d,
      Eigen::Matrix<double, VolumeElementTrait::kNodeNumber1d, VolumeElementTrait::kNodeNumber1d>&
          mass_matrix_inverse_1d,
      Eigen::Matrix<double, VolumeElementTrait::kNodeNumber1d, VolumeElementTrait::kNodeNumber1d>&
          stiffness_matrix_1d) {
    mass_matrix_1d = basis_1d.transpose() * weights_1d.asDiagonal() * basis_1d;
    symmetrizeMatrix<VolumeElementTrait::kNodeNumber1d>(mass_matrix_1d);
    [[maybe_unused]] const bool mass_inverse_succeeded =
        invertSymmetricPositiveDefinite<VolumeElementTrait::kNodeNumber1d>(mass_matrix_1d, mass_matrix_inverse_1d);
    assert(mass_inverse_succeeded);
    stiffness_matrix_1d = basis_1d.transpose() * weights_1d.asDiagonal() * gradient_basis_1d;
  }
};

// Pure-algebra Host 1D reference and affine mass/gradient operators for Quadrangle and Hexahedron.
template <typename VolumeElementTrait>
  requires IsTensorProductElement<VolumeElementTrait>
struct MassOperatorBase : MassOperator1dBase<VolumeElementTrait> {
  template <int Size, typename OutputScalar, int TotalScalars>
  static void packSymmetricBlock(const Eigen::Matrix<double, Size, Size>& block,
                                 Eigen::Vector<OutputScalar, TotalScalars>& packed, const Isize base_offset) {
    for (Isize row = 0; row < Size; row++) {
      for (Isize col = 0; col <= row; col++) {
        packed(base_offset + packedSymmetricIndex(row, col)) = static_cast<OutputScalar>(block(row, col));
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

  static void computeReference1dRecursiveWoodburyTransform(
      const Eigen::Matrix<double, VolumeElementTrait::kQuadratureNumber1d, VolumeElementTrait::kNodeNumber1d>& basis_1d,
      Eigen::Vector<int, VolumeElementTrait::kNodeNumber1d>& keep_quadrature_index,
      Eigen::Vector<double, VolumeElementTrait::kNodeNumber1d>& extra_interpolation_weight,
      Eigen::Matrix<double, VolumeElementTrait::kNodeNumber1d, VolumeElementTrait::kNodeNumber1d>& transform_1d) {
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

  template <int Rows>
  static void applyAffineMassInverseFromGmsh(
      const Eigen::Matrix<Real, Rows, VolumeElementTrait::kBasisFunctionNumber>& gmsh_rhs,
      const Eigen::Matrix<Real, VolumeElementTrait::kNodeNumber1d, VolumeElementTrait::kNodeNumber1d>&
          mass_matrix_inverse_1d,
      const Real inverse_jacobian_determinant,
      Eigen::Matrix<Real, Rows, VolumeElementTrait::kBasisFunctionNumber>& gmsh_solution) {
    Eigen::Matrix<Real, Rows, VolumeElementTrait::kBasisFunctionNumber> stage_a;
    Eigen::Matrix<Real, Rows, VolumeElementTrait::kBasisFunctionNumber> stage_b;
    TensorOperator<VolumeElementTrait>::gatherGmshToFactorized(gmsh_rhs, stage_a);
    if constexpr (VolumeElementTrait::kDimension == 2) {
      TensorOperator<VolumeElementTrait>::template contractAxis<0, VolumeElementTrait::kNodeNumber1d,
                                                                VolumeElementTrait::kNodeNumber1d, 1>(
          stage_a, mass_matrix_inverse_1d, stage_b);
      TensorOperator<VolumeElementTrait>::template contractAxis<1, VolumeElementTrait::kNodeNumber1d,
                                                                VolumeElementTrait::kNodeNumber1d, 1>(
          stage_b, mass_matrix_inverse_1d, stage_a);
      stage_a *= inverse_jacobian_determinant;
      TensorOperator<VolumeElementTrait>::scatterFactorizedToGmsh(stage_a, gmsh_solution);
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
      TensorOperator<VolumeElementTrait>::scatterFactorizedToGmsh(stage_b, gmsh_solution);
    }
  }

  // Exact affine face lifting operator H_f = E_f^T M_E^{-1} E_f = |J_E|^{-1} (M_1d^{-1})_{0,0} (M_1d^{-1} [x
  // M_1d^{-1}]) in Gmsh face node order (O(n^2) in 2D, O(n^3) in 3D).
  template <int Rows>
  static void applyAffineFaceOperator(
      const Isize face_index,
      const Eigen::Matrix<Real, Rows, VolumeElementTrait::kMaxAdjacencyNodeNumber>& face_projection,
      const Eigen::Matrix<Real, VolumeElementTrait::kNodeNumber1d, VolumeElementTrait::kNodeNumber1d>&
          mass_matrix_inverse_1d,
      const Real inverse_jacobian_determinant,
      Eigen::Matrix<Real, Rows, VolumeElementTrait::kMaxAdjacencyNodeNumber>& face_lift) {
    const Isize face_offset = face_index * VolumeElementTrait::kMaxAdjacencyNodeNumber;
    const Real scale = inverse_jacobian_determinant * mass_matrix_inverse_1d(0, 0);
    Eigen::Matrix<Real, Rows, VolumeElementTrait::kMaxAdjacencyNodeNumber> tensor_projection;
    for (Isize face_tensor = 0; face_tensor < VolumeElementTrait::kMaxAdjacencyNodeNumber; face_tensor++) {
      const Isize adjacency_node = static_cast<Isize>(
          VolumeElementTrait::kFaceTensorToAdjacencyNodeIndex[static_cast<Usize>(face_offset + face_tensor)]);
      tensor_projection.col(face_tensor) = face_projection.col(adjacency_node);
    }
    Eigen::Matrix<Real, Rows, VolumeElementTrait::kMaxAdjacencyNodeNumber> tensor_lift;
    if constexpr (VolumeElementTrait::kDimension == 2) {
      tensor_lift.noalias() = (scale * tensor_projection) * mass_matrix_inverse_1d;
    } else if constexpr (VolumeElementTrait::kDimension == 3) {
      Eigen::Matrix<Real, Rows, VolumeElementTrait::kMaxAdjacencyNodeNumber> stage_u;
      TensorOperator<VolumeElementTrait>::template contractAxis<0, VolumeElementTrait::kNodeNumber1d,
                                                                VolumeElementTrait::kNodeNumber1d, 1>(
          tensor_projection, mass_matrix_inverse_1d, stage_u);
      TensorOperator<VolumeElementTrait>::template contractAxis<1, VolumeElementTrait::kNodeNumber1d,
                                                                VolumeElementTrait::kNodeNumber1d, 1>(
          stage_u, mass_matrix_inverse_1d, tensor_lift);
      tensor_lift *= scale;
    }
    for (Isize face_tensor = 0; face_tensor < VolumeElementTrait::kMaxAdjacencyNodeNumber; face_tensor++) {
      const Isize adjacency_node = static_cast<Isize>(
          VolumeElementTrait::kFaceTensorToAdjacencyNodeIndex[static_cast<Usize>(face_offset + face_tensor)]);
      face_lift.col(adjacency_node) = tensor_lift.col(face_tensor);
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
    TensorOperator<VolumeElementTrait>::gatherGmshToFactorized(gmsh_conserved_variable, tensor_variable);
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

// Pure-algebra Host mass and reference-stiffness operators (specialized for tensor-product, Recursive Woodbury,
// and simplex volume elements).
template <typename VolumeElementTrait>
struct MassOperator;

template <typename VolumeElementTrait>
  requires IsTensorProductElement<VolumeElementTrait>
struct MassOperator<VolumeElementTrait> : MassOperatorBase<VolumeElementTrait> {};

template <typename VolumeElementTrait>
  requires IsSemiTensorProductElement<VolumeElementTrait>
struct MassOperator<VolumeElementTrait> : MassOperator1dBase<VolumeElementTrait> {
  static void computeReferenceTriOperators(
      const Eigen::Matrix<double, VolumeElementTrait::kQuadratureNumberTri, VolumeElementTrait::kNodeNumberTri>&
          basis_tri,
      const Eigen::Matrix<double, VolumeElementTrait::kQuadratureNumberTri, VolumeElementTrait::kNodeNumberTri>&
          gradient_basis_tri_u,
      const Eigen::Matrix<double, VolumeElementTrait::kQuadratureNumberTri, VolumeElementTrait::kNodeNumberTri>&
          gradient_basis_tri_v,
      const Eigen::Vector<double, VolumeElementTrait::kQuadratureNumberTri>& weights_tri,
      Eigen::Matrix<double, VolumeElementTrait::kNodeNumberTri, VolumeElementTrait::kNodeNumberTri>& mass_matrix_tri,
      Eigen::Matrix<double, VolumeElementTrait::kNodeNumberTri, VolumeElementTrait::kNodeNumberTri>&
          mass_matrix_inverse_tri,
      Eigen::Matrix<double, VolumeElementTrait::kNodeNumberTri, VolumeElementTrait::kNodeNumberTri>&
          stiffness_matrix_tri_u,
      Eigen::Matrix<double, VolumeElementTrait::kNodeNumberTri, VolumeElementTrait::kNodeNumberTri>&
          stiffness_matrix_tri_v) {
    mass_matrix_tri = basis_tri.transpose() * weights_tri.asDiagonal() * basis_tri;
    symmetrizeMatrix<VolumeElementTrait::kNodeNumberTri>(mass_matrix_tri);
    [[maybe_unused]] const bool mass_tri_succeeded =
        invertSymmetricPositiveDefinite<VolumeElementTrait::kNodeNumberTri>(mass_matrix_tri, mass_matrix_inverse_tri);
    assert(mass_tri_succeeded);
    stiffness_matrix_tri_u = basis_tri.transpose() * weights_tri.asDiagonal() * gradient_basis_tri_u;
    stiffness_matrix_tri_v = basis_tri.transpose() * weights_tri.asDiagonal() * gradient_basis_tri_v;
  }

  template <int Rows>
  static void applyAffineMassInverseFromGmsh(
      const Eigen::Matrix<Real, Rows, VolumeElementTrait::kBasisFunctionNumber>& gmsh_rhs,
      const Eigen::Matrix<Real, VolumeElementTrait::kNodeNumber1d, VolumeElementTrait::kNodeNumber1d>&
          mass_matrix_inverse_1d,
      const Eigen::Matrix<Real, VolumeElementTrait::kNodeNumberTri, VolumeElementTrait::kNodeNumberTri>&
          mass_matrix_inverse_tri,
      const Real inverse_jacobian_determinant,
      Eigen::Matrix<Real, Rows, VolumeElementTrait::kBasisFunctionNumber>& gmsh_solution) {
    Eigen::Matrix<Real, Rows, VolumeElementTrait::kBasisFunctionNumber> stage_a;
    Eigen::Matrix<Real, Rows, VolumeElementTrait::kBasisFunctionNumber> stage_b;
    TensorOperator<VolumeElementTrait>::gatherGmshToFactorized(gmsh_rhs, stage_a);
    TensorOperator<VolumeElementTrait>::template contractAxis<0, VolumeElementTrait::kNodeNumberTri,
                                                              VolumeElementTrait::kNodeNumber1d>(
        stage_a, mass_matrix_inverse_tri, stage_b);
    TensorOperator<VolumeElementTrait>::template contractAxis<1, VolumeElementTrait::kNodeNumberTri,
                                                              VolumeElementTrait::kNodeNumber1d>(
        stage_b, mass_matrix_inverse_1d, stage_a);
    stage_a *= inverse_jacobian_determinant;
    TensorOperator<VolumeElementTrait>::scatterFactorizedToGmsh(stage_a, gmsh_solution);
  }

  // Exact affine face lifting operator H_f = E_f^T M_E^{-1} E_f for Prism triangular caps (face < 2) and lateral
  // quadrilateral faces (face >= 2) in Gmsh face node order.
  template <Usize FaceIndex, int Rows>
  static void applyAffineFaceOperator(
      const Eigen::Matrix<Real, Rows, VolumeElementTrait::kPerAdjacencyNodeNumber[FaceIndex]>& face_projection,
      const Eigen::Matrix<Real, VolumeElementTrait::kNodeNumber1d, VolumeElementTrait::kNodeNumber1d>&
          mass_matrix_inverse_1d,
      const Eigen::Matrix<Real, VolumeElementTrait::kNodeNumberTri, VolumeElementTrait::kNodeNumberTri>&
          mass_matrix_inverse_tri,
      const Real inverse_jacobian_determinant,
      Eigen::Matrix<Real, Rows, VolumeElementTrait::kPerAdjacencyNodeNumber[FaceIndex]>& face_lift) {
    constexpr int kFaceNodeNumber{VolumeElementTrait::kPerAdjacencyNodeNumber[FaceIndex]};
    constexpr int kFaceOffset{VolumeElementTrait::kAdjacencyNodeSequence[FaceIndex]};
    Eigen::Matrix<Real, Rows, kFaceNodeNumber> tensor_projection;
    for (Isize face_tensor = 0; face_tensor < kFaceNodeNumber; face_tensor++) {
      const Isize adjacency_node = static_cast<Isize>(
          VolumeElementTrait::kFaceTensorToAdjacencyNodeIndex[static_cast<Usize>(kFaceOffset + face_tensor)]);
      tensor_projection.col(face_tensor) = face_projection.col(adjacency_node);
    }
    Eigen::Matrix<Real, Rows, kFaceNodeNumber> tensor_lift;
    if constexpr (FaceIndex < 2) {
      constexpr Isize kLineNode{(FaceIndex == 0) ? 0 : (VolumeElementTrait::kNodeNumber1d - 1)};
      const Real scale = inverse_jacobian_determinant * mass_matrix_inverse_1d(kLineNode, kLineNode);
      tensor_lift.noalias() = (scale * tensor_projection) * mass_matrix_inverse_tri;
    } else {
      constexpr int kQuadFace{static_cast<int>(FaceIndex) - 2};
      Eigen::Matrix<Real, VolumeElementTrait::kNodeNumber1d, VolumeElementTrait::kNodeNumber1d> edge_mass_inverse;
      for (Isize edge_row = 0; edge_row < VolumeElementTrait::kNodeNumber1d; edge_row++) {
        const Isize tri_row =
            static_cast<Isize>(VolumeElementTrait::kQuadFaceEdgeToTriangleNodeIndex[static_cast<Usize>(
                kQuadFace * VolumeElementTrait::kNodeNumber1d + edge_row)]);
        for (Isize edge_col = 0; edge_col < VolumeElementTrait::kNodeNumber1d; edge_col++) {
          const Isize tri_col =
              static_cast<Isize>(VolumeElementTrait::kQuadFaceEdgeToTriangleNodeIndex[static_cast<Usize>(
                  kQuadFace * VolumeElementTrait::kNodeNumber1d + edge_col)]);
          edge_mass_inverse(edge_row, edge_col) = mass_matrix_inverse_tri(tri_row, tri_col);
        }
      }
      Eigen::Matrix<Real, Rows, kFaceNodeNumber> stage_edge;
      TensorOperator<VolumeElementTrait>::template contractAxis<0, VolumeElementTrait::kNodeNumber1d,
                                                                VolumeElementTrait::kNodeNumber1d>(
          tensor_projection, edge_mass_inverse, stage_edge);
      TensorOperator<VolumeElementTrait>::template contractAxis<1, VolumeElementTrait::kNodeNumber1d,
                                                                VolumeElementTrait::kNodeNumber1d>(
          stage_edge, mass_matrix_inverse_1d, tensor_lift);
      tensor_lift *= inverse_jacobian_determinant;
    }
    for (Isize face_tensor = 0; face_tensor < kFaceNodeNumber; face_tensor++) {
      const Isize adjacency_node = static_cast<Isize>(
          VolumeElementTrait::kFaceTensorToAdjacencyNodeIndex[static_cast<Usize>(kFaceOffset + face_tensor)]);
      face_lift.col(adjacency_node) = tensor_lift.col(face_tensor);
    }
  }

  // Exact strong-form volume gradient residual for affine prisms pulling constant C_E outside semi-tensor
  // (M_1d, S_1d, M_tri, S_tri_u, S_tri_v) contractions (zero quadrature loop).
  template <int Rows>
  static void applyAffineVolumeGradientFromGmsh(
      const Eigen::Matrix<Real, Rows, VolumeElementTrait::kBasisFunctionNumber>& gmsh_conserved_variable,
      const Eigen::Matrix<Real, VolumeElementTrait::kNodeNumber1d, VolumeElementTrait::kNodeNumber1d>& mass_matrix_1d,
      const Eigen::Matrix<Real, VolumeElementTrait::kNodeNumber1d, VolumeElementTrait::kNodeNumber1d>&
          stiffness_matrix_1d,
      const Eigen::Matrix<Real, VolumeElementTrait::kNodeNumberTri, VolumeElementTrait::kNodeNumberTri>&
          mass_matrix_tri,
      const Eigen::Matrix<Real, VolumeElementTrait::kNodeNumberTri, VolumeElementTrait::kNodeNumberTri>&
          stiffness_matrix_tri_u,
      const Eigen::Matrix<Real, VolumeElementTrait::kNodeNumberTri, VolumeElementTrait::kNodeNumberTri>&
          stiffness_matrix_tri_v,
      const Eigen::Matrix<Real, VolumeElementTrait::kDimension, VolumeElementTrait::kDimension>&
          affine_jacobian_cofactor,
      Eigen::Matrix<Real, Rows * VolumeElementTrait::kDimension, VolumeElementTrait::kBasisFunctionNumber>&
          gmsh_volume_gradient_residual) {
    Eigen::Matrix<Real, Rows, VolumeElementTrait::kBasisFunctionNumber> semi_tensor_variable;
    TensorOperator<VolumeElementTrait>::gatherGmshToFactorized(gmsh_conserved_variable, semi_tensor_variable);
    Eigen::Matrix<Real, Rows, VolumeElementTrait::kBasisFunctionNumber> stage_mass_1d;
    Eigen::Matrix<Real, Rows, VolumeElementTrait::kBasisFunctionNumber> stage_stiffness_1d;
    TensorOperator<VolumeElementTrait>::template contractAxis<1, VolumeElementTrait::kNodeNumberTri,
                                                              VolumeElementTrait::kNodeNumber1d>(
        semi_tensor_variable, mass_matrix_1d, stage_mass_1d);
    TensorOperator<VolumeElementTrait>::template contractAxis<1, VolumeElementTrait::kNodeNumberTri,
                                                              VolumeElementTrait::kNodeNumber1d>(
        semi_tensor_variable, stiffness_matrix_1d, stage_stiffness_1d);
    std::array<Eigen::Matrix<Real, Rows, VolumeElementTrait::kBasisFunctionNumber>, VolumeElementTrait::kDimension>
        reference_residual;
    TensorOperator<VolumeElementTrait>::template contractAxis<0, VolumeElementTrait::kNodeNumberTri,
                                                              VolumeElementTrait::kNodeNumber1d>(
        stage_mass_1d, stiffness_matrix_tri_u, reference_residual[0]);
    TensorOperator<VolumeElementTrait>::template contractAxis<0, VolumeElementTrait::kNodeNumberTri,
                                                              VolumeElementTrait::kNodeNumber1d>(
        stage_mass_1d, stiffness_matrix_tri_v, reference_residual[1]);
    TensorOperator<VolumeElementTrait>::template contractAxis<0, VolumeElementTrait::kNodeNumberTri,
                                                              VolumeElementTrait::kNodeNumber1d>(
        stage_stiffness_1d, mass_matrix_tri, reference_residual[2]);
    for (Isize semi_tensor_node = 0; semi_tensor_node < VolumeElementTrait::kBasisFunctionNumber; semi_tensor_node++) {
      const Isize gmsh_node =
          static_cast<Isize>(VolumeElementTrait::kTensorToGmshNodeIndex[static_cast<Usize>(semi_tensor_node)]);
      for (Isize component = 0; component < Rows; component++) {
        for (Isize direction = 0; direction < VolumeElementTrait::kDimension; direction++) {
          Real weighted_residual = 0.0_r;
          for (Isize reference_axis = 0; reference_axis < VolumeElementTrait::kDimension; reference_axis++) {
            weighted_residual += affine_jacobian_cofactor(direction, reference_axis) *
                                 reference_residual[static_cast<Usize>(reference_axis)](component, semi_tensor_node);
          }
          gmsh_volume_gradient_residual(component * VolumeElementTrait::kDimension + direction, gmsh_node) =
              weighted_residual;
        }
      }
    }
  }
};

template <typename VolumeElementTrait>
  requires IsSimplexElement<VolumeElementTrait>
struct MassOperator<VolumeElementTrait> {
  static void computeReferenceSimplexOperators(
      const Eigen::Matrix<double, VolumeElementTrait::kQuadratureNumber, VolumeElementTrait::kBasisFunctionNumber>&
          nodal_basis_function_double,
      const Eigen::Matrix<double, VolumeElementTrait::kDimension * VolumeElementTrait::kQuadratureNumber,
                          VolumeElementTrait::kBasisFunctionNumber>& nodal_gradient_basis_function_double,
      const Eigen::Vector<double, VolumeElementTrait::kQuadratureNumber>& quadrature_weight_double,
      Eigen::Matrix<double, VolumeElementTrait::kBasisFunctionNumber, VolumeElementTrait::kBasisFunctionNumber>&
          reference_mass_matrix_inverse,
      Eigen::Matrix<double, VolumeElementTrait::kBasisFunctionNumber,
                    VolumeElementTrait::kDimension * VolumeElementTrait::kBasisFunctionNumber>&
          reference_stiffness_matrix) {
    const Eigen::Matrix<double, VolumeElementTrait::kBasisFunctionNumber, VolumeElementTrait::kBasisFunctionNumber>
        mass_matrix = nodal_basis_function_double.transpose() * quadrature_weight_double.asDiagonal() *
                      nodal_basis_function_double;
    [[maybe_unused]] const bool mass_inverse_succeeded =
        invertSymmetricPositiveDefinite<VolumeElementTrait::kBasisFunctionNumber>(mass_matrix,
                                                                                  reference_mass_matrix_inverse);
    assert(mass_inverse_succeeded);
    for (Isize reference_axis = 0; reference_axis < VolumeElementTrait::kDimension; reference_axis++) {
      reference_stiffness_matrix
          .template middleCols<VolumeElementTrait::kBasisFunctionNumber>(reference_axis *
                                                                         VolumeElementTrait::kBasisFunctionNumber)
          .noalias() = nodal_basis_function_double.transpose() * quadrature_weight_double.asDiagonal() *
                       nodal_gradient_basis_function_double.template middleRows<VolumeElementTrait::kQuadratureNumber>(
                           reference_axis * VolumeElementTrait::kQuadratureNumber);
    }
  }

  template <int Rows>
  static void applyAffineMassInverse(
      const Eigen::Matrix<Real, Rows, VolumeElementTrait::kBasisFunctionNumber>& rhs,
      const Eigen::Matrix<Real, VolumeElementTrait::kBasisFunctionNumber, VolumeElementTrait::kBasisFunctionNumber>&
          reference_mass_matrix_inverse,
      const Real inverse_jacobian_determinant,
      Eigen::Matrix<Real, Rows, VolumeElementTrait::kBasisFunctionNumber>& solution) {
    solution.noalias() = (rhs * reference_mass_matrix_inverse) * inverse_jacobian_determinant;
  }

  template <int Rows>
  static void applyAffineFaceOperator(
      const Isize face_index,
      const Eigen::Matrix<Real, Rows, VolumeElementTrait::kMaxAdjacencyNodeNumber>& face_projection,
      const Eigen::Matrix<Real, VolumeElementTrait::kBasisFunctionNumber, VolumeElementTrait::kBasisFunctionNumber>&
          reference_mass_matrix_inverse,
      const Real inverse_jacobian_determinant,
      Eigen::Matrix<Real, Rows, VolumeElementTrait::kMaxAdjacencyNodeNumber>& face_lift) {
    static_assert(VolumeElementTrait::kAllAdjacencyNodeNumber ==
                      VolumeElementTrait::kAdjacencyNumber * VolumeElementTrait::kMaxAdjacencyNodeNumber,
                  "Simplex applyAffineFaceOperator requires uniform face node counts across all faces.");
    const Eigen::Map<const Eigen::Vector<Isize, VolumeElementTrait::kMaxAdjacencyNodeNumber>> node_index(
        VolumeElementTrait::kPerAdjacencyNodeIndex.data() +
        VolumeElementTrait::kAdjacencyNodeSequence[static_cast<Usize>(face_index)]);
    face_lift.noalias() =
        (face_projection * reference_mass_matrix_inverse(node_index, node_index)) * inverse_jacobian_determinant;
  }

  // Exact strong-form volume gradient residual for affine simplices pulling constant C_E outside reference stiffness
  // contractions (zero quadrature loop).
  template <int Rows>
  static void applyAffineVolumeGradient(
      const Eigen::Matrix<Real, Rows, VolumeElementTrait::kBasisFunctionNumber>& conserved_variable,
      const Eigen::Matrix<Real, VolumeElementTrait::kBasisFunctionNumber,
                          VolumeElementTrait::kDimension * VolumeElementTrait::kBasisFunctionNumber>&
          reference_stiffness_matrix,
      const Eigen::Matrix<Real, VolumeElementTrait::kDimension, VolumeElementTrait::kDimension>&
          affine_jacobian_cofactor,
      Eigen::Matrix<Real, Rows * VolumeElementTrait::kDimension, VolumeElementTrait::kBasisFunctionNumber>&
          volume_gradient_residual) {
    std::array<Eigen::Matrix<Real, Rows, VolumeElementTrait::kBasisFunctionNumber>, VolumeElementTrait::kDimension>
        reference_residual;
    for (Isize reference_axis = 0; reference_axis < VolumeElementTrait::kDimension; reference_axis++) {
      reference_residual[static_cast<Usize>(reference_axis)].noalias() =
          conserved_variable * reference_stiffness_matrix
                                   .template middleCols<VolumeElementTrait::kBasisFunctionNumber>(
                                       reference_axis * VolumeElementTrait::kBasisFunctionNumber)
                                   .transpose();
    }
    for (Isize component = 0; component < Rows; component++) {
      for (Isize direction = 0; direction < VolumeElementTrait::kDimension; direction++) {
        volume_gradient_residual.row(component * VolumeElementTrait::kDimension + direction).setZero();
        for (Isize reference_axis = 0; reference_axis < VolumeElementTrait::kDimension; reference_axis++) {
          volume_gradient_residual.row(component * VolumeElementTrait::kDimension + direction).noalias() +=
              affine_jacobian_cofactor(direction, reference_axis) *
              reference_residual[static_cast<Usize>(reference_axis)].row(component);
        }
      }
    }
  }
};

template <typename VolumeElementTrait>
  requires UsesRecursiveWoodburyMassInverse<VolumeElementTrait>
struct MassOperator<VolumeElementTrait> : MassOperatorBase<VolumeElementTrait> {
  using Base = MassOperatorBase<VolumeElementTrait>;

  // Strict double-precision preprocessing for 2D single-layer and 3D two-layer Recursive Woodbury factors.
  // Returns false immediately if any intermediate Cholesky factorization fails.
  template <typename OutputScalar = Real>
  [[nodiscard]] static bool setupRecursiveWoodburyBase(
      const Eigen::Vector<double, VolumeElementTrait::kQuadratureNumber>& jacobian_determinant_multiply_weight,
      const Eigen::Matrix<double, VolumeElementTrait::kQuadratureNumber1d, VolumeElementTrait::kNodeNumber1d>& basis_1d,
      const Eigen::Vector<int, VolumeElementTrait::kNodeNumber1d>& keep_quadrature_index,
      const Eigen::Vector<double, VolumeElementTrait::kNodeNumber1d>& extra_interpolation_weight,
      Eigen::Vector<OutputScalar, RecursiveWoodburyLayout<VolumeElementTrait>::kBaseScalars>& packed_base) {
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
        return invertSymmetricPositiveDefinite<VolumeElementTrait::kNodeNumber1d>(line_mass, line_inverse);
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
      return invertSymmetricPositiveDefinite<VolumeElementTrait::kNodeNumber1d>(schur_matrix, schur_block);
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
      if (!invertSymmetricPositiveDefinite<Layout::kPlaneNodeNumber>(s3_matrix, s3)) {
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
    TensorOperator<VolumeElementTrait>::gatherGmshToFactorized(gmsh_rhs, tensor_rhs);
    applyRecursiveWoodburyFromTensor<Real, Rows>(packed_base, transform_1d, tensor_rhs, tensor_solution);
    TensorOperator<VolumeElementTrait>::scatterFactorizedToGmsh(tensor_solution, gmsh_solution);
  }

  // Strict double-precision construction of packed BR2 face lifting operators H_f = E_f^T M_Q^{-1} E_f in Gmsh face
  // node order for all element faces (4 lines in 2D, 6 quadrangles in 3D).
  static void setupRecursiveWoodburyFaceOperators(
      const Eigen::Vector<double, RecursiveWoodburyLayout<VolumeElementTrait>::kBaseScalars>& packed_base_double,
      const Eigen::Matrix<double, VolumeElementTrait::kNodeNumber1d, VolumeElementTrait::kNodeNumber1d>&
          transform_1d_double,
      Eigen::Vector<Real, RecursiveWoodburyLayout<VolumeElementTrait>::kFaceOperatorScalars>& packed_face_operators) {
    using Layout = RecursiveWoodburyLayout<VolumeElementTrait>;
    Eigen::Matrix<double, Layout::kFaceNodeNumber, VolumeElementTrait::kBasisFunctionNumber> face_rhs;
    Eigen::Matrix<double, Layout::kFaceNodeNumber, VolumeElementTrait::kBasisFunctionNumber> face_solution;
    Eigen::Matrix<double, Layout::kFaceNodeNumber, Layout::kFaceNodeNumber> face_operator;
    for (Isize face = 0; face < VolumeElementTrait::kAdjacencyNumber; face++) {
      const Isize node_start = VolumeElementTrait::kAdjacencyNodeSequence[static_cast<Usize>(face)];
      face_rhs.setZero();
      for (Isize face_node = 0; face_node < Layout::kFaceNodeNumber; face_node++) {
        const Isize tensor_node =
            VolumeElementTrait::kFaceNodeToTensorNodeIndex[static_cast<Usize>(node_start + face_node)];
        face_rhs(face_node, tensor_node) = 1.0;
      }
      applyRecursiveWoodburyFromTensor<double, Layout::kFaceNodeNumber>(packed_base_double, transform_1d_double,
                                                                        face_rhs, face_solution);
      for (Isize row = 0; row < Layout::kFaceNodeNumber; row++) {
        for (Isize col = 0; col < Layout::kFaceNodeNumber; col++) {
          const Isize col_tensor = VolumeElementTrait::kFaceNodeToTensorNodeIndex[static_cast<Usize>(node_start + col)];
          face_operator(row, col) = face_solution(row, col_tensor);
        }
      }
      symmetrizeMatrix<Layout::kFaceNodeNumber>(face_operator);
      Base::template packSymmetricBlock<Layout::kFaceNodeNumber>(face_operator, packed_face_operators,
                                                                 Layout::offsetFaceOperator(face));
    }
  }

  template <int Rows>
  static void applyPackedFaceOperator(
      const Eigen::Vector<Real, RecursiveWoodburyLayout<VolumeElementTrait>::kFaceOperatorScalars>&
          packed_face_operators,
      const Isize face_index,
      const Eigen::Matrix<Real, Rows, RecursiveWoodburyLayout<VolumeElementTrait>::kFaceNodeNumber>& face_projection,
      Eigen::Matrix<Real, Rows, RecursiveWoodburyLayout<VolumeElementTrait>::kFaceNodeNumber>& face_lift) {
    using Layout = RecursiveWoodburyLayout<VolumeElementTrait>;
    Eigen::Matrix<Real, Layout::kFaceNodeNumber, Layout::kFaceNodeNumber> face_operator;
    Base::template unpackSymmetricBlock<Layout::kFaceNodeNumber>(packed_face_operators,
                                                                 Layout::offsetFaceOperator(face_index), face_operator);
    face_lift.noalias() = face_projection * face_operator;
  }
};

#ifdef SUBROSA_DG_GPU

template <Isize Rows, Isize ElementBlock, Isize MaxTile>
[[nodiscard]] consteval Isize selectDenseQuadratureTile() {
  for (Isize tile = MaxTile; tile >= 1; tile /= 2) {
    const Usize bytes = static_cast<Usize>(Rows * tile * ElementBlock) * sizeof(Real);
    if (bytes <= Device::kTensorSharedMemoryBudget) {
      return tile;
    }
  }
  return 1;
}

template <int TotalRows, int Dimension, ViscousFluxEnum ViscousFluxType, typename RequiredScalarsFn>
[[nodiscard]] consteval int selectAffineGradientBatchSize(RequiredScalarsFn required_scalars) {
  if (required_scalars(TotalRows, true) * sizeof(Real) <= Device::kTensorSharedMemoryBudget) {
    return TotalRows;
  }
  if constexpr (ViscousFluxType == ViscousFluxEnum::BR2) {
    constexpr Usize kHalfBudget{Device::kTensorSharedMemoryBudget / 2};
    for (int batch = TotalRows - 1; batch >= Dimension; batch--) {
      if (TotalRows % batch == 0 && required_scalars(batch, true) * sizeof(Real) <= kHalfBudget) {
        return batch;
      }
    }
  }
  for (int batch = TotalRows - 1; batch >= 1; batch--) {
    if (TotalRows % batch == 0 && required_scalars(batch, true) * sizeof(Real) <= Device::kTensorSharedMemoryBudget) {
      return batch;
    }
  }
  for (int batch = TotalRows; batch >= 1; batch--) {
    if (TotalRows % batch == 0 && required_scalars(batch, false) * sizeof(Real) <= Device::kTensorSharedMemoryBudget) {
      return batch;
    }
  }
  return 1;
}

template <Isize TotalComponents, Isize FaceNodeNumber, Isize ThreadPerElement>
[[nodiscard]] consteval Isize selectSingleSlotComponentGroup() {
  for (Isize group = 1; group <= TotalComponents; group++) {
    const Isize group_count = (TotalComponents + group - 1) / group;
    if (group_count * FaceNodeNumber <= ThreadPerElement) {
      return group;
    }
  }
  return TotalComponents;
}

template <typename VolumeElementTrait, int ConservedVariableNumber>
  requires IsFactorizedElement<VolumeElementTrait>
struct AffineFactorizedMassUpdatePlan {
  using WorkGroup = Device::VolumeWorkGroup<VolumeElementTrait::kBasisFunctionNumber, ConservedVariableNumber>;
  using SharedMassInverse1d =
      Device::SharedDenseMatrix<Real, VolumeElementTrait::kNodeNumber1d, VolumeElementTrait::kNodeNumber1d>;
  static constexpr Usize kTableSize = []() consteval -> Usize {
    if constexpr (IsSemiTensorProductElement<VolumeElementTrait>) {
      return SharedMassInverse1d::kBufferSize +
             Device::SharedDenseMatrix<Real, VolumeElementTrait::kNodeNumberTri,
                                       VolumeElementTrait::kNodeNumberTri>::kBufferSize;
    } else {
      return SharedMassInverse1d::kBufferSize;
    }
  }();
  static constexpr Usize kAvailableBatchBytes{Device::kTensorSharedMemoryBudget - kTableSize * sizeof(Real)};
  static constexpr int kBatchSize{
      Device::getTensorSliceBatchSize<ConservedVariableNumber, 2 * VolumeElementTrait::kBasisFunctionNumber,
                                      WorkGroup::kElementBlock>(kAvailableBatchBytes)};
  using SharedBatch =
      Device::SharedMatrix<Real, kBatchSize, VolumeElementTrait::kBasisFunctionNumber, WorkGroup::kElementBlock>;
  using SharedFace =
      Device::SharedFaceStaging<Real, WorkGroup::kElementBlock,
                                ConservedVariableNumber * VolumeElementTrait::kMaxAdjacencyQuadratureNumber>;
  static constexpr Usize kBufferAOffset{kTableSize};
  static constexpr Usize kBufferBOffset{kBufferAOffset + SharedBatch::kBufferSize};
  // buffer_b is idle throughout face projection and starts only during applyAffineMassInverseInShared.
  static constexpr Usize kFaceOffset{kBufferBOffset};
  static constexpr bool kStageFace{
      (kBatchSize == ConservedVariableNumber) &&
      ((kBufferBOffset + std::max(SharedBatch::kBufferSize, SharedFace::kBufferSize)) * sizeof(Real) <=
       Device::kTensorSharedMemoryBudget)};
  static constexpr Usize kBufferBSlotSize{
      std::max(SharedBatch::kBufferSize, kStageFace ? SharedFace::kBufferSize : Usize{0})};
  static constexpr Usize kSharedBufferSize{kBufferBOffset + kBufferBSlotSize};
  static constexpr Usize kSharedBufferBytes{kSharedBufferSize * sizeof(Real)};

  static_assert(kSharedBufferBytes <= Device::kTensorSharedMemoryBudget,
                makeStaticAssertMessage("AffineFactorizedMassUpdatePlan shared memory (", kSharedBufferBytes,
                                        " bytes) exceeds kTensorSharedMemoryBudget (",
                                        Device::kTensorSharedMemoryBudget, " bytes)."));
};

template <typename VolumeElementTrait, int ConservedVariableNumber>
  requires IsTensorProductElement<VolumeElementTrait>
struct AffineTensorVolumeGradientPlan {
  using WorkGroup = Device::VolumeWorkGroup<VolumeElementTrait::kBasisFunctionNumber, ConservedVariableNumber>;
  using SharedOperator1d =
      Device::SharedDenseMatrix<Real, VolumeElementTrait::kNodeNumber1d, VolumeElementTrait::kNodeNumber1d>;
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
                makeStaticAssertMessage("AffineTensorVolumeGradientPlan shared memory (", kSharedBufferBytes,
                                        " bytes) exceeds kTensorSharedMemoryBudget (",
                                        Device::kTensorSharedMemoryBudget, " bytes)."));
};

template <typename VolumeElementTrait, int ConservedVariableNumber>
  requires IsSemiTensorProductElement<VolumeElementTrait>
struct AffineSemiTensorVolumeGradientPlan {
  using WorkGroup = Device::VolumeWorkGroup<VolumeElementTrait::kBasisFunctionNumber, ConservedVariableNumber>;
  using SharedOperator1d =
      Device::SharedDenseMatrix<Real, VolumeElementTrait::kNodeNumber1d, VolumeElementTrait::kNodeNumber1d>;
  using SharedOperatorTri =
      Device::SharedDenseMatrix<Real, VolumeElementTrait::kNodeNumberTri, VolumeElementTrait::kNodeNumberTri>;
  using SharedComponent =
      Device::SharedMatrix<Real, 1, VolumeElementTrait::kBasisFunctionNumber, WorkGroup::kElementBlock>;
  static constexpr Usize kMass1dOffset{0};
  static constexpr Usize kStiffness1dOffset{SharedOperator1d::kBufferSize};
  static constexpr Usize kMassTriOffset{kStiffness1dOffset + SharedOperator1d::kBufferSize};
  static constexpr Usize kStiffnessTriUOffset{kMassTriOffset + SharedOperatorTri::kBufferSize};
  static constexpr Usize kStiffnessTriVOffset{kStiffnessTriUOffset + SharedOperatorTri::kBufferSize};
  static constexpr Usize kBufferAOffset{kStiffnessTriVOffset + SharedOperatorTri::kBufferSize};
  static constexpr Usize kBufferBOffset{kBufferAOffset + SharedComponent::kBufferSize};
  static constexpr Usize kBufferCOffset{kBufferBOffset + SharedComponent::kBufferSize};
  static constexpr Usize kSharedBufferSize{kBufferCOffset + SharedComponent::kBufferSize};
  static constexpr Usize kSharedBufferBytes{kSharedBufferSize * sizeof(Real)};

  static_assert(kSharedBufferBytes <= Device::kTensorSharedMemoryBudget,
                makeStaticAssertMessage("AffineSemiTensorVolumeGradientPlan shared memory (", kSharedBufferBytes,
                                        " bytes) exceeds kTensorSharedMemoryBudget (",
                                        Device::kTensorSharedMemoryBudget, " bytes)."));
};

// Compile-time single-buffer shared-memory plan for Affine factorized BR1/BR2 gradient reconstruction.
template <typename VolumeElementTrait, int ConservedVariableNumber, ViscousFluxEnum ViscousFluxType>
struct AffineFactorizedGradientPlan;

// BR1 aliases face staging over idle buffer_b; BR2 aliases per-face projection, face staging, contraction scratch, and
// coalesced face-gradient writeback inside buffer_b across disjoint phases.
template <typename VolumeElementTrait, int ConservedVariableNumber, ViscousFluxEnum ViscousFluxType>
  requires(IsTensorProductElement<VolumeElementTrait> &&
           (ViscousFluxType == ViscousFluxEnum::BR1 || ViscousFluxType == ViscousFluxEnum::BR2))
struct AffineFactorizedGradientPlan<VolumeElementTrait, ConservedVariableNumber, ViscousFluxType> {
  using WorkGroup = Device::GradientWorkGroup<VolumeElementTrait::kBasisFunctionNumber>;
  using SharedMassInverse1d =
      Device::SharedDenseMatrix<Real, VolumeElementTrait::kNodeNumber1d, VolumeElementTrait::kNodeNumber1d>;
  using SharedFace = Device::SharedFaceStaging<Real, WorkGroup::kElementBlock,
                                               (ConservedVariableNumber + VolumeElementTrait::kDimension) *
                                                   VolumeElementTrait::kMaxAdjacencyQuadratureNumber>;

  [[nodiscard]] static constexpr Usize requiredScalars(const int batch_size, const bool stage_face) {
    const Usize batch_scalars =
        static_cast<Usize>(batch_size * VolumeElementTrait::kBasisFunctionNumber * WorkGroup::kElementBlock);
    const Usize face_scalars =
        (stage_face && VolumeElementTrait::kMaxAdjacencyQuadratureNumber > 1) ? SharedFace::kBufferSize : Usize{0};
    if constexpr (ViscousFluxType == ViscousFluxEnum::BR2) {
      const Usize face_projection_scalars =
          static_cast<Usize>(batch_size * VolumeElementTrait::kMaxAdjacencyNodeNumber * WorkGroup::kElementBlock);
      const Usize buffer_b_scalars = std::max(batch_scalars, face_projection_scalars + face_scalars);
      return SharedMassInverse1d::kBufferSize + 2 * batch_scalars + buffer_b_scalars;
    } else {
      const Usize buffer_b_scalars = std::max(batch_scalars, face_scalars);
      return SharedMassInverse1d::kBufferSize + batch_scalars + buffer_b_scalars;
    }
  }

  // Preserve single-pass TotalRows whenever it fits the full budget so rank-1 face factoring and single-pass face loads
  // stay active; only when multi-pass is unavoidable does three-buffer BR2 prefer a batch within half the budget
  // (allowing >= 2 blocks/SM) without collapsing below kDimension components per pass.
  static constexpr int kBatchSize{
      selectAffineGradientBatchSize<ConservedVariableNumber * VolumeElementTrait::kDimension,
                                    VolumeElementTrait::kDimension, ViscousFluxType>(requiredScalars)};
  static constexpr bool kStageFace{
      (VolumeElementTrait::kMaxAdjacencyQuadratureNumber > 1) &&
      (requiredScalars(kBatchSize, true) * sizeof(Real) <= Device::kTensorSharedMemoryBudget)};
  using SharedBatch =
      Device::SharedMatrix<Real, kBatchSize, VolumeElementTrait::kBasisFunctionNumber, WorkGroup::kElementBlock>;
  using SharedFaceProjection =
      Device::SharedMatrix<Real, kBatchSize, VolumeElementTrait::kMaxAdjacencyNodeNumber, WorkGroup::kElementBlock>;
  static constexpr Isize kBatchFaceScalars{kBatchSize * VolumeElementTrait::kMaxAdjacencyNodeNumber};
  static constexpr Usize kMassInverseOffset{0};
  static constexpr Usize kBufferAOffset{SharedMassInverse1d::kBufferSize};
  static constexpr Usize kBufferBOffset{kBufferAOffset + SharedBatch::kBufferSize};
  static constexpr Usize kFaceProjectionOffset{kBufferBOffset};
  static constexpr Usize kFaceTempOffset{kBufferBOffset + SharedFaceProjection::kBufferSize};
  // In 2D, stage coalesced face-gradient writeback in unused kFaceTempOffset; in 3D, Pass 2 reuses dead
  // kFaceProjectionOffset.
  static constexpr Usize kFaceWritebackOffset{(VolumeElementTrait::kDimension == 2) ? kFaceTempOffset
                                                                                    : kFaceProjectionOffset};
  static constexpr Usize kFaceOffset{(ViscousFluxType == ViscousFluxEnum::BR2) ? kFaceTempOffset : kBufferBOffset};
  static constexpr Usize kBufferBSlotSize{
      (ViscousFluxType == ViscousFluxEnum::BR2)
          ? std::max(SharedBatch::kBufferSize,
                     SharedFaceProjection::kBufferSize + (kStageFace ? SharedFace::kBufferSize : Usize{0}))
          : std::max(SharedBatch::kBufferSize, kStageFace ? SharedFace::kBufferSize : Usize{0})};
  static constexpr Usize kBaseOffset{kBufferBOffset + kBufferBSlotSize};
  static constexpr Usize kSharedBufferSize{
      (ViscousFluxType == ViscousFluxEnum::BR2) ? (kBaseOffset + SharedBatch::kBufferSize) : kBaseOffset};
  static constexpr Usize kSharedBufferBytes{kSharedBufferSize * sizeof(Real)};

  static_assert(ViscousFluxType != ViscousFluxEnum::BR2 ||
                    2 * SharedFaceProjection::kBufferSize <= SharedBatch::kBufferSize,
                "AffineFactorizedGradientPlan requires buffer_b to fit both face projection and contraction scratch.");
  static_assert(kSharedBufferSize == requiredScalars(kBatchSize, kStageFace),
                "AffineFactorizedGradientPlan offset layout must match requiredScalars.");
  static_assert(kSharedBufferBytes <= Device::kTensorSharedMemoryBudget,
                makeStaticAssertMessage("AffineFactorizedGradientPlan shared memory (", kSharedBufferBytes,
                                        " bytes) exceeds kTensorSharedMemoryBudget (",
                                        Device::kTensorSharedMemoryBudget, " bytes)."));
};

// BR2 sizes buffer_b with max(batch, 2 * face_projection, face_projection + face_staging) so even P1 (where 2 * 4 > 6)
// safely aliases face projection, quad-face contraction scratch, face staging, and coalesced writeback without overlap.
template <typename VolumeElementTrait, int ConservedVariableNumber, ViscousFluxEnum ViscousFluxType>
  requires(IsSemiTensorProductElement<VolumeElementTrait> &&
           (ViscousFluxType == ViscousFluxEnum::BR1 || ViscousFluxType == ViscousFluxEnum::BR2))
struct AffineFactorizedGradientPlan<VolumeElementTrait, ConservedVariableNumber, ViscousFluxType> {
  using WorkGroup = Device::GradientWorkGroup<VolumeElementTrait::kBasisFunctionNumber>;
  using SharedMassInverse1d =
      Device::SharedDenseMatrix<Real, VolumeElementTrait::kNodeNumber1d, VolumeElementTrait::kNodeNumber1d>;
  using SharedMassInverseTri =
      Device::SharedDenseMatrix<Real, VolumeElementTrait::kNodeNumberTri, VolumeElementTrait::kNodeNumberTri>;
  using SharedFace = Device::SharedFaceStaging<Real, WorkGroup::kElementBlock,
                                               (ConservedVariableNumber + VolumeElementTrait::kDimension) *
                                                   VolumeElementTrait::kMaxAdjacencyQuadratureNumber>;
  static constexpr Usize kTableSize{SharedMassInverse1d::kBufferSize + SharedMassInverseTri::kBufferSize};

  [[nodiscard]] static constexpr Usize requiredScalars(const int batch_size, const bool stage_face) {
    const Usize batch_scalars =
        static_cast<Usize>(batch_size * VolumeElementTrait::kBasisFunctionNumber * WorkGroup::kElementBlock);
    const Usize face_scalars = stage_face ? SharedFace::kBufferSize : Usize{0};
    if constexpr (ViscousFluxType == ViscousFluxEnum::BR2) {
      const Usize face_projection_scalars =
          static_cast<Usize>(batch_size * VolumeElementTrait::kMaxAdjacencyNodeNumber * WorkGroup::kElementBlock);
      const Usize buffer_b_scalars =
          std::max({batch_scalars, 2 * face_projection_scalars, face_projection_scalars + face_scalars});
      return kTableSize + 2 * batch_scalars + buffer_b_scalars;
    } else {
      const Usize buffer_b_scalars = std::max(batch_scalars, face_scalars);
      return kTableSize + batch_scalars + buffer_b_scalars;
    }
  }

  static constexpr int kBatchSize{
      selectAffineGradientBatchSize<ConservedVariableNumber * VolumeElementTrait::kDimension,
                                    VolumeElementTrait::kDimension, ViscousFluxType>(requiredScalars)};
  static constexpr bool kStageFace{requiredScalars(kBatchSize, true) * sizeof(Real) <=
                                   Device::kTensorSharedMemoryBudget};
  using SharedBatch =
      Device::SharedMatrix<Real, kBatchSize, VolumeElementTrait::kBasisFunctionNumber, WorkGroup::kElementBlock>;
  using SharedFaceProjection =
      Device::SharedMatrix<Real, kBatchSize, VolumeElementTrait::kMaxAdjacencyNodeNumber, WorkGroup::kElementBlock>;
  static constexpr Isize kQuadFaceNodeNumber{VolumeElementTrait::kNodeNumber1d * VolumeElementTrait::kNodeNumber1d};
  static constexpr Isize kBatchTriFaceScalars{kBatchSize * VolumeElementTrait::kNodeNumberTri};
  static constexpr Isize kBatchQuadFaceScalars{kBatchSize * kQuadFaceNodeNumber};
  static constexpr Usize kMassInverse1dOffset{0};
  static constexpr Usize kMassInverseTriOffset{SharedMassInverse1d::kBufferSize};
  static constexpr Usize kBufferAOffset{kTableSize};
  static constexpr Usize kBufferBOffset{kBufferAOffset + SharedBatch::kBufferSize};
  static constexpr Usize kFaceProjectionOffset{kBufferBOffset};
  static constexpr Usize kFaceTempOffset{kBufferBOffset + SharedFaceProjection::kBufferSize};
  // Tri faces run 1 pass reading kFaceProjectionOffset and staging writeback in kFaceTempOffset; Quad faces run 2
  // passes and stage writeback in dead kFaceProjectionOffset.
  static constexpr Usize kTriFaceWritebackOffset{kFaceTempOffset};
  static constexpr Usize kQuadFaceWritebackOffset{kFaceProjectionOffset};
  static constexpr Usize kFaceOffset{(ViscousFluxType == ViscousFluxEnum::BR2) ? kFaceTempOffset : kBufferBOffset};
  static constexpr Usize kBufferBSlotSize{
      (ViscousFluxType == ViscousFluxEnum::BR2)
          ? std::max({SharedBatch::kBufferSize, 2 * SharedFaceProjection::kBufferSize,
                      SharedFaceProjection::kBufferSize + (kStageFace ? SharedFace::kBufferSize : Usize{0})})
          : std::max(SharedBatch::kBufferSize, kStageFace ? SharedFace::kBufferSize : Usize{0})};
  static constexpr Usize kBaseOffset{kBufferBOffset + kBufferBSlotSize};
  static constexpr Usize kSharedBufferSize{
      (ViscousFluxType == ViscousFluxEnum::BR2) ? (kBaseOffset + SharedBatch::kBufferSize) : kBaseOffset};
  static constexpr Usize kSharedBufferBytes{kSharedBufferSize * sizeof(Real)};

  static_assert(kSharedBufferSize == requiredScalars(kBatchSize, kStageFace),
                "AffineFactorizedGradientPlan offset layout must match requiredScalars.");
  static_assert(kSharedBufferBytes <= Device::kTensorSharedMemoryBudget,
                makeStaticAssertMessage("AffineFactorizedGradientPlan shared memory (", kSharedBufferBytes,
                                        " bytes) exceeds kTensorSharedMemoryBudget (",
                                        Device::kTensorSharedMemoryBudget, " bytes)."));
};

// Compile-time single-buffer shared-memory plan for register-accumulated BR1 face projection.
template <typename VolumeElementTrait, int ConservedVariableNumber>
  requires UsesRecursiveWoodburyMassInverse<VolumeElementTrait>
struct BR1FaceProjectionPlan {
  using WorkGroup = Device::GradientWorkGroup<VolumeElementTrait::kBasisFunctionNumber>;
  static constexpr Isize kNodesPerThread{WorkGroup::getColumnsPerThread(VolumeElementTrait::kBasisFunctionNumber)};
  using SharedFaceProjection =
      Device::SharedMatrix<Real, ConservedVariableNumber * VolumeElementTrait::kDimension,
                           VolumeElementTrait::kMaxAdjacencyNodeNumber, WorkGroup::kElementBlock>;
  using SharedFace = Device::SharedFaceStaging<Real, WorkGroup::kElementBlock,
                                               (ConservedVariableNumber + VolumeElementTrait::kDimension) *
                                                   VolumeElementTrait::kMaxAdjacencyQuadratureNumber>;
  static constexpr Usize kFaceProjectionOffset{0};
  static constexpr Usize kFaceOffset{SharedFaceProjection::kBufferSize};
  static constexpr bool kStageFace{
      (VolumeElementTrait::kMaxAdjacencyQuadratureNumber > 1) &&
      (kFaceOffset * sizeof(Real) + SharedFace::kBufferBytes <= Device::kTensorSharedMemoryBudget)};
  static constexpr Usize kSharedBufferSize{kFaceOffset + (kStageFace ? SharedFace::kBufferSize : Usize{0})};
  static constexpr Usize kSharedBufferBytes{kSharedBufferSize * sizeof(Real)};

  static_assert(kSharedBufferBytes <= Device::kTensorSharedMemoryBudget,
                makeStaticAssertMessage("BR1FaceProjectionPlan shared memory (", kSharedBufferBytes,
                                        " bytes) exceeds kTensorSharedMemoryBudget (",
                                        Device::kTensorSharedMemoryBudget, " bytes)."));
};

// Compile-time single-buffer shared-memory plan for decoupled BR2 face lifting and coalesced G_face writeback.
// Uses kElementBlock = 2 for 3D P5 (256 threads/block) to stay below hardware per-block register limits and keep
// face staging enabled across 32 KiB to 163 KiB shared-memory budgets.
template <typename VolumeElementTrait, int ConservedVariableNumber>
  requires UsesRecursiveWoodburyMassInverse<VolumeElementTrait>
struct RecursiveWoodburyBR2LiftPlan {
  using Layout = RecursiveWoodburyLayout<VolumeElementTrait>;
  static constexpr int kElementBlock{
      (VolumeElementTrait::kDimension == 3 && VolumeElementTrait::kPolynomialOrder >= 5) ? 2 : Device::kAoSoABlockSize};
  static constexpr int kThreadPerElement{
      Device::getGradientThreadPerElement<VolumeElementTrait::kBasisFunctionNumber>()};
  using WorkGroup = Device::ElementWorkGroup<kElementBlock, kThreadPerElement>;
  static constexpr Isize kNodesPerThread{WorkGroup::getColumnsPerThread(VolumeElementTrait::kBasisFunctionNumber)};
  static constexpr Isize kComponentGroup{
      selectSingleSlotComponentGroup<ConservedVariableNumber * VolumeElementTrait::kDimension, Layout::kFaceNodeNumber,
                                     kThreadPerElement>()};
  static constexpr Isize kComponentGroupCount{
      (ConservedVariableNumber * VolumeElementTrait::kDimension + kComponentGroup - 1) / kComponentGroup};
  static constexpr Isize kLiftTaskCount{kComponentGroupCount * Layout::kFaceNodeNumber};
  static constexpr Isize kFaceScalars{ConservedVariableNumber * VolumeElementTrait::kDimension *
                                      Layout::kFaceNodeNumber};
  using SharedFaceProjection = Device::SharedMatrix<Real, ConservedVariableNumber * VolumeElementTrait::kDimension,
                                                    Layout::kFaceNodeNumber, kElementBlock>;
  using SharedFaceOperator = Device::SharedMatrix<Real, 1, Layout::kFaceOperatorBlockScalars, kElementBlock>;
  using SharedFace = Device::SharedFaceStaging<Real, kElementBlock,
                                               (ConservedVariableNumber + VolumeElementTrait::kDimension) *
                                                   VolumeElementTrait::kMaxAdjacencyQuadratureNumber>;
  static constexpr Usize kFaceProjectionOffset{0};
  static constexpr Usize kFaceOperatorOffset{SharedFaceProjection::kBufferSize};
  static constexpr Usize kFaceOffset{kFaceOperatorOffset + SharedFaceOperator::kBufferSize};
  static constexpr bool kStageFace{
      (VolumeElementTrait::kMaxAdjacencyQuadratureNumber > 1) &&
      (kFaceOffset * sizeof(Real) + SharedFace::kBufferBytes <= Device::kTensorSharedMemoryBudget)};
  static constexpr Usize kSharedBufferSize{kFaceOffset + (kStageFace ? SharedFace::kBufferSize : Usize{0})};
  static constexpr Usize kSharedBufferBytes{kSharedBufferSize * sizeof(Real)};

  static_assert(
      kLiftTaskCount <= kThreadPerElement,
      "RecursiveWoodburyBR2LiftPlan requires single-slot lift mapping (kLiftTaskCount <= kThreadPerElement).");
  static_assert(kSharedBufferBytes <= Device::kTensorSharedMemoryBudget,
                makeStaticAssertMessage("RecursiveWoodburyBR2LiftPlan shared memory (", kSharedBufferBytes,
                                        " bytes) exceeds kTensorSharedMemoryBudget (",
                                        Device::kTensorSharedMemoryBudget, " bytes)."));
};

template <typename VolumeElementTrait, int ConservedVariableNumber>
  requires(!UsesRecursiveWoodburyMassInverse<VolumeElementTrait>)
struct DenseBR1GradientPlan {
  using WorkGroup = Device::GradientWorkGroup<VolumeElementTrait::kBasisFunctionNumber>;
  static constexpr int kBatchSize{
      Device::getGradientBatchSize<ConservedVariableNumber, VolumeElementTrait::kDimension,
                                   VolumeElementTrait::kBasisFunctionNumber, WorkGroup::kElementBlock>()};
  using SharedResidual =
      Device::SharedMatrix<Real, kBatchSize, VolumeElementTrait::kBasisFunctionNumber, WorkGroup::kElementBlock>;
  using SharedFace = Device::SharedFaceStaging<Real, WorkGroup::kElementBlock,
                                               (ConservedVariableNumber + VolumeElementTrait::kDimension) *
                                                   VolumeElementTrait::kMaxAdjacencyQuadratureNumber>;
  static constexpr Usize kResidualOffset{0};
  static constexpr Usize kFaceOffset{SharedResidual::kBufferSize};
  static constexpr bool kStageFace{Device::canStageFaceInShared<kFaceOffset * sizeof(Real), SharedFace::kBufferBytes,
                                                                VolumeElementTrait::kMaxAdjacencyQuadratureNumber>()};
  static constexpr Usize kSharedBufferSize{kFaceOffset + (kStageFace ? SharedFace::kBufferSize : Usize{0})};
  static constexpr Usize kSharedBufferBytes{kSharedBufferSize * sizeof(Real)};

  static_assert(kSharedBufferBytes <= kDeviceMaxSharedMemoryBytes,
                makeStaticAssertMessage("DenseBR1GradientPlan shared memory (", kSharedBufferBytes,
                                        " bytes) exceeds kDeviceMaxSharedMemoryBytes (", kDeviceMaxSharedMemoryBytes,
                                        " bytes)."));
};

template <typename VolumeElementTrait, int ConservedVariableNumber>
  requires(!UsesRecursiveWoodburyMassInverse<VolumeElementTrait>)
struct DenseBR2GradientPlan {
  using WorkGroup = Device::GradientWorkGroup<VolumeElementTrait::kBasisFunctionNumber>;
  static constexpr int kSharedCols{2 * VolumeElementTrait::kBasisFunctionNumber +
                                   VolumeElementTrait::kMaxAdjacencyNodeNumber};
  static constexpr int kBatchSize{Device::getGradientBatchSize<ConservedVariableNumber, VolumeElementTrait::kDimension,
                                                               kSharedCols, WorkGroup::kElementBlock>()};
  using SharedVolume =
      Device::SharedMatrix<Real, kBatchSize, VolumeElementTrait::kBasisFunctionNumber, WorkGroup::kElementBlock>;
  using SharedFaceProjection =
      Device::SharedMatrix<Real, kBatchSize, VolumeElementTrait::kMaxAdjacencyNodeNumber, WorkGroup::kElementBlock>;
  using SharedFace = Device::SharedFaceStaging<Real, WorkGroup::kElementBlock,
                                               (ConservedVariableNumber + VolumeElementTrait::kDimension) *
                                                   VolumeElementTrait::kMaxAdjacencyQuadratureNumber>;
  static constexpr Usize kBaseOffset{0};
  static constexpr Usize kTotalOffset{SharedVolume::kBufferSize};
  static constexpr Usize kFaceProjectionOffset{kTotalOffset + SharedVolume::kBufferSize};
  static constexpr Usize kFaceOffset{kFaceProjectionOffset + SharedFaceProjection::kBufferSize};
  static constexpr bool kStageFace{Device::canStageFaceInShared<kFaceOffset * sizeof(Real), SharedFace::kBufferBytes,
                                                                VolumeElementTrait::kMaxAdjacencyQuadratureNumber>()};
  static constexpr Usize kSharedBufferSize{kFaceOffset + (kStageFace ? SharedFace::kBufferSize : Usize{0})};
  static constexpr Usize kSharedBufferBytes{kSharedBufferSize * sizeof(Real)};

  static_assert(kSharedBufferBytes <= kDeviceMaxSharedMemoryBytes,
                makeStaticAssertMessage("DenseBR2GradientPlan shared memory (", kSharedBufferBytes,
                                        " bytes) exceeds kDeviceMaxSharedMemoryBytes (", kDeviceMaxSharedMemoryBytes,
                                        " bytes)."));
};

// Compile-time single-buffer SMEM plan for non-tensor-product volume quadrature (Line/Triangle/Tetrahedron/Pyramid).
// Stages conserved variables, gradients, and rotating mesh velocity in shared memory whenever budget permits so
// multi-tile quadrature loops eliminate repeated global L1/L2 traffic.
template <typename VolumeElementTrait, int ConservedVariableNumber, bool HasGradient, bool HasSourceTerm,
          bool IsAffine = false>
  requires(!IsFactorizedElement<VolumeElementTrait> && (!IsAffine || IsSimplexElement<VolumeElementTrait>))
struct DenseVolumeQuadraturePlan {
  using WorkGroup = Device::VolumeWorkGroup<VolumeElementTrait::kBasisFunctionNumber>;
  static constexpr Isize kColumnsPerThread{WorkGroup::getColumnsPerThread(VolumeElementTrait::kBasisFunctionNumber)};
  static constexpr Isize kSharedFluxRows{ConservedVariableNumber * VolumeElementTrait::kDimension};
  static constexpr Isize kSharedTotalRows{HasSourceTerm ? (kSharedFluxRows + ConservedVariableNumber)
                                                        : kSharedFluxRows};
  static constexpr Isize kQuadratureTile{
      selectDenseQuadratureTile<kSharedTotalRows, WorkGroup::kElementBlock, WorkGroup::kThreadPerElement>()};
  using SharedFlux = Device::SharedMatrix<Real, kSharedTotalRows, kQuadratureTile, WorkGroup::kElementBlock>;
  using SharedWeight = Device::SharedDenseMatrix<Real, IsAffine ? VolumeElementTrait::kQuadratureNumber : 1, 1>;
  using SharedConservedVariable =
      Device::SharedMatrix<Real, ConservedVariableNumber, VolumeElementTrait::kBasisFunctionNumber,
                           WorkGroup::kElementBlock>;
  using SharedGradientVariable =
      Device::SharedMatrix<Real, HasGradient ? (ConservedVariableNumber * VolumeElementTrait::kDimension) : 1,
                           VolumeElementTrait::kBasisFunctionNumber, WorkGroup::kElementBlock>;
  using SharedRotationVelocity = Device::SharedMatrix<Real, VolumeElementTrait::kDimension,
                                                      VolumeElementTrait::kAllNodeNumber, WorkGroup::kElementBlock>;
  static constexpr Usize kFluxOffset{0};
  static constexpr Usize kWeightOffset{SharedFlux::kBufferSize};
  static constexpr bool kStageWeight{
      IsAffine && ((kWeightOffset + SharedWeight::kBufferSize) * sizeof(Real) <= Device::kTensorSharedMemoryBudget)};
  static constexpr Usize kWeightSize{kStageWeight ? SharedWeight::kBufferSize : Usize{0}};
  static constexpr Usize kConservedOffset{kWeightOffset + kWeightSize};
  static constexpr bool kStageConservedVariable{
      (kConservedOffset + SharedConservedVariable::kBufferSize) * sizeof(Real) <= Device::kTensorSharedMemoryBudget};
  static constexpr Usize kConservedSize{kStageConservedVariable ? SharedConservedVariable::kBufferSize : Usize{0}};
  static constexpr Usize kGradientOffset{kConservedOffset + kConservedSize};
  static constexpr bool kStageGradientVariable{
      HasGradient &&
      ((kGradientOffset + SharedGradientVariable::kBufferSize) * sizeof(Real) <= Device::kTensorSharedMemoryBudget)};
  static constexpr Usize kGradientSize{kStageGradientVariable ? SharedGradientVariable::kBufferSize : Usize{0}};
  static constexpr Usize kRotationOffset{kGradientOffset + kGradientSize};
  static constexpr bool kStageRotationVelocity{(kRotationOffset + SharedRotationVelocity::kBufferSize) * sizeof(Real) <=
                                               Device::kTensorSharedMemoryBudget};
  static constexpr Usize kRotationSize{kStageRotationVelocity ? SharedRotationVelocity::kBufferSize : Usize{0}};
  static constexpr Usize kSharedBufferSize{kRotationOffset + kRotationSize};
  static constexpr Usize kSharedBufferBytes{kSharedBufferSize * sizeof(Real)};

  static_assert(kSharedBufferBytes <= Device::kTensorSharedMemoryBudget,
                makeStaticAssertMessage("DenseVolumeQuadraturePlan shared memory (", kSharedBufferBytes,
                                        " bytes) exceeds kTensorSharedMemoryBudget (",
                                        Device::kTensorSharedMemoryBudget, " bytes)."));
};

// Compile-time single-buffer SMEM plan for non-affine dense volume gradient quadrature.
template <typename VolumeElementTrait, int ConservedVariableNumber>
  requires(!IsFactorizedElement<VolumeElementTrait>)
struct DenseVolumeGradientPlan {
  using WorkGroup = Device::VolumeWorkGroup<VolumeElementTrait::kBasisFunctionNumber>;
  static constexpr Isize kColumnsPerThread{WorkGroup::getColumnsPerThread(VolumeElementTrait::kBasisFunctionNumber)};
  static constexpr Isize kQuadratureTile{
      selectDenseQuadratureTile<ConservedVariableNumber * VolumeElementTrait::kDimension, WorkGroup::kElementBlock,
                                WorkGroup::kThreadPerElement>()};
  using SharedWeightedGradient = Device::SharedMatrix<Real, ConservedVariableNumber * VolumeElementTrait::kDimension,
                                                      kQuadratureTile, WorkGroup::kElementBlock>;
  using SharedConservedVariable =
      Device::SharedMatrix<Real, ConservedVariableNumber, VolumeElementTrait::kBasisFunctionNumber,
                           WorkGroup::kElementBlock>;
  static constexpr Usize kWeightedGradientOffset{0};
  static constexpr Usize kConservedOffset{SharedWeightedGradient::kBufferSize};
  static constexpr bool kStageConservedVariable{
      (kConservedOffset + SharedConservedVariable::kBufferSize) * sizeof(Real) <= Device::kTensorSharedMemoryBudget};
  static constexpr Usize kSharedBufferSize{kConservedOffset +
                                           (kStageConservedVariable ? SharedConservedVariable::kBufferSize : Usize{0})};
  static constexpr Usize kSharedBufferBytes{kSharedBufferSize * sizeof(Real)};

  static_assert(kSharedBufferBytes <= Device::kTensorSharedMemoryBudget,
                makeStaticAssertMessage("DenseVolumeGradientPlan shared memory (", kSharedBufferBytes,
                                        " bytes) exceeds kTensorSharedMemoryBudget (",
                                        Device::kTensorSharedMemoryBudget, " bytes)."));
};

// Compile-time single-buffer SMEM plan for affine simplex direct reference-stiffness volume gradient residual.
template <typename VolumeElementTrait, int ConservedVariableNumber>
  requires IsSimplexElement<VolumeElementTrait>
struct AffineSimplexVolumeGradientPlan {
  using WorkGroup = Device::VolumeWorkGroup<VolumeElementTrait::kBasisFunctionNumber>;
  using SharedConservedVariable =
      Device::SharedMatrix<Real, ConservedVariableNumber, VolumeElementTrait::kBasisFunctionNumber,
                           WorkGroup::kElementBlock>;
  static constexpr Usize kConservedOffset{0};
  static constexpr Usize kSharedBufferSize{SharedConservedVariable::kBufferSize};
  static constexpr Usize kSharedBufferBytes{kSharedBufferSize * sizeof(Real)};

  static_assert(kSharedBufferBytes <= Device::kTensorSharedMemoryBudget,
                makeStaticAssertMessage("AffineSimplexVolumeGradientPlan shared memory (", kSharedBufferBytes,
                                        " bytes) exceeds kTensorSharedMemoryBudget (",
                                        Device::kTensorSharedMemoryBudget, " bytes)."));
};

// Compile-time single-buffer SMEM plan for dense-mass and affine-simplex basis updates.
template <typename VolumeElementTrait, int ConservedVariableNumber>
  requires(!UsesRecursiveWoodburyMassInverse<VolumeElementTrait>)
struct DenseMassUpdatePlan {
  using WorkGroup = Device::VolumeWorkGroup<VolumeElementTrait::kBasisFunctionNumber, ConservedVariableNumber>;
  using SharedResidual = Device::SharedMatrix<Real, ConservedVariableNumber, VolumeElementTrait::kBasisFunctionNumber,
                                              WorkGroup::kElementBlock>;
  using SharedFace =
      Device::SharedFaceStaging<Real, WorkGroup::kElementBlock,
                                ConservedVariableNumber * VolumeElementTrait::kMaxAdjacencyQuadratureNumber>;
  static constexpr Usize kResidualOffset{0};
  static constexpr Usize kFaceOffset{SharedResidual::kBufferSize};
  static constexpr bool kStageFace{
      (VolumeElementTrait::kMaxAdjacencyQuadratureNumber > 1) &&
      ((kFaceOffset + SharedFace::kBufferSize) * sizeof(Real) <= Device::kTensorSharedMemoryBudget)};
  static constexpr Usize kSharedBufferSize{kFaceOffset + (kStageFace ? SharedFace::kBufferSize : Usize{0})};
  static constexpr Usize kSharedBufferBytes{kSharedBufferSize * sizeof(Real)};

  static_assert(kSharedBufferBytes <= Device::kTensorSharedMemoryBudget,
                makeStaticAssertMessage("DenseMassUpdatePlan shared memory (", kSharedBufferBytes,
                                        " bytes) exceeds kTensorSharedMemoryBudget (",
                                        Device::kTensorSharedMemoryBudget, " bytes)."));
};

// Compile-time single-buffer SMEM plan for affine simplex BR1/BR2 gradient reconstruction using shared M_ref^{-1} and
// decoupled BR2 face lifting with coalesced G_face writeback.
template <typename VolumeElementTrait, int ConservedVariableNumber, ViscousFluxEnum ViscousFluxType>
  requires(IsSimplexElement<VolumeElementTrait> &&
           (ViscousFluxType == ViscousFluxEnum::BR1 || ViscousFluxType == ViscousFluxEnum::BR2))
struct AffineSimplexGradientPlan {
  using WorkGroup = Device::GradientWorkGroup<VolumeElementTrait::kBasisFunctionNumber>;
  using SharedFace = Device::SharedFaceStaging<Real, WorkGroup::kElementBlock,
                                               (ConservedVariableNumber + VolumeElementTrait::kDimension) *
                                                   VolumeElementTrait::kMaxAdjacencyQuadratureNumber>;

  static_assert(VolumeElementTrait::kAllAdjacencyNodeNumber ==
                    VolumeElementTrait::kAdjacencyNumber * VolumeElementTrait::kMaxAdjacencyNodeNumber,
                "AffineSimplexGradientPlan requires uniform face node counts across all simplex faces.");

  [[nodiscard]] static constexpr Usize requiredScalars(const int batch_size, const bool stage_face) {
    const Usize batch_scalars =
        static_cast<Usize>(batch_size * VolumeElementTrait::kBasisFunctionNumber * WorkGroup::kElementBlock);
    const Usize face_scalars =
        (stage_face && VolumeElementTrait::kMaxAdjacencyQuadratureNumber > 1) ? SharedFace::kBufferSize : Usize{0};
    if constexpr (ViscousFluxType == ViscousFluxEnum::BR2) {
      const Usize face_projection_scalars =
          static_cast<Usize>(batch_size * VolumeElementTrait::kMaxAdjacencyNodeNumber * WorkGroup::kElementBlock);
      return 2 * batch_scalars + face_projection_scalars + face_scalars;
    } else {
      return batch_scalars + face_scalars;
    }
  }

  static constexpr int kBatchSize{
      selectAffineGradientBatchSize<ConservedVariableNumber * VolumeElementTrait::kDimension,
                                    VolumeElementTrait::kDimension, ViscousFluxType>(requiredScalars)};
  static constexpr bool kStageFace{
      (VolumeElementTrait::kMaxAdjacencyQuadratureNumber > 1) &&
      (requiredScalars(kBatchSize, true) * sizeof(Real) <= Device::kTensorSharedMemoryBudget)};
  using SharedBatch =
      Device::SharedMatrix<Real, kBatchSize, VolumeElementTrait::kBasisFunctionNumber, WorkGroup::kElementBlock>;
  using SharedResidual = SharedBatch;
  using SharedFaceProjection =
      Device::SharedMatrix<Real, kBatchSize, VolumeElementTrait::kMaxAdjacencyNodeNumber, WorkGroup::kElementBlock>;
  static constexpr Isize kComponentGroup{
      selectSingleSlotComponentGroup<kBatchSize, VolumeElementTrait::kMaxAdjacencyNodeNumber,
                                     WorkGroup::kThreadPerElement>()};
  static constexpr Isize kComponentGroupCount{(kBatchSize + kComponentGroup - 1) / kComponentGroup};
  static constexpr Isize kLiftTaskCount{kComponentGroupCount * VolumeElementTrait::kMaxAdjacencyNodeNumber};
  static constexpr Isize kBatchFaceScalars{kBatchSize * VolumeElementTrait::kMaxAdjacencyNodeNumber};
  static constexpr Usize kResidualOffset{0};
  static constexpr Usize kBaseOffset{SharedBatch::kBufferSize};
  static constexpr Usize kFaceProjectionOffset{
      (ViscousFluxType == ViscousFluxEnum::BR2) ? (kBaseOffset + SharedBatch::kBufferSize) : kBaseOffset};
  static constexpr Usize kFaceOffset{(ViscousFluxType == ViscousFluxEnum::BR2)
                                         ? (kFaceProjectionOffset + SharedFaceProjection::kBufferSize)
                                         : SharedBatch::kBufferSize};
  static constexpr Usize kSharedBufferSize{kFaceOffset + (kStageFace ? SharedFace::kBufferSize : Usize{0})};
  static constexpr Usize kSharedBufferBytes{kSharedBufferSize * sizeof(Real)};

  static_assert(ViscousFluxType != ViscousFluxEnum::BR2 || kLiftTaskCount <= WorkGroup::kThreadPerElement,
                "AffineSimplexGradientPlan requires single-slot lift mapping (kLiftTaskCount <= kThreadPerElement).");
  static_assert(kSharedBufferSize == requiredScalars(kBatchSize, kStageFace),
                "AffineSimplexGradientPlan offset layout must match requiredScalars.");
  static_assert(kSharedBufferBytes <= Device::kTensorSharedMemoryBudget,
                makeStaticAssertMessage("AffineSimplexGradientPlan shared memory (", kSharedBufferBytes,
                                        " bytes) exceeds kTensorSharedMemoryBudget (",
                                        Device::kTensorSharedMemoryBudget, " bytes)."));
};

// Per-order register/SMEM caching policy for Recursive Woodbury device solvers:
//   2D P3/P4: P_j cached in thread registers, D in SMEM; 2D P5: P_j & D in SMEM (< 4.7 KiB).
//   3D P3: P_{kj} & D_k in registers, SMEM holds only S_3 (4.25 KiB).
//   3D P4: P_{kj} in registers; SMEM holds D_k + S_3 (12.5 KiB) when StageDInShared is true, or only S_3 (10.16 KiB)
//          when streaming D_k from L1-cached global AoSoA to stay below 3-block/SM shared-memory thresholds.
//   3D P5: P_{kj}, D_k, S_3 in SMEM (48.375 KiB) when budget permits, else streamed from L1/L2 global AoSoA.
template <typename VolumeElementTrait, bool StageDInShared = true>
  requires UsesRecursiveWoodburyMassInverse<VolumeElementTrait>
struct RecursiveWoodburyCacheConfig {
  using Layout = RecursiveWoodburyLayout<VolumeElementTrait>;
  static constexpr bool kCachePInRegister{VolumeElementTrait::kPolynomialOrder <= 4};
  static constexpr bool kCacheDInRegister{(VolumeElementTrait::kDimension == 3) &&
                                          (VolumeElementTrait::kPolynomialOrder <= 3)};
  static constexpr bool kStagePInShared{!kCachePInRegister};
  static constexpr bool kStageDInShared{!kCacheDInRegister && (StageDInShared || VolumeElementTrait::kDimension == 2 ||
                                                               VolumeElementTrait::kPolynomialOrder >= 5)};
  static constexpr Isize kPRegisterSize{kCachePInRegister ? Layout::kTau1d : 1};
  static constexpr Isize kDRegisterSize{kCacheDInRegister ? Layout::kTau1d : 1};
  static constexpr Isize kSharedStartScalar = []() consteval -> Isize {
    if constexpr (VolumeElementTrait::kDimension == 2) {
      return kCachePInRegister ? Layout::offsetD() : 0;
    } else if constexpr (VolumeElementTrait::kDimension == 3) {
      if constexpr (kCacheDInRegister || !kStageDInShared) {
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

struct RecursiveWoodburySolveStrategy {
  int batch_size_;
  bool stage_recursive_woodbury_in_shared_;
  bool stage_full_residual_{false};
};

// Compile-time single-buffer SMEM plan for Recursive Woodbury basis updates across 32 KiB Develop, 64 KiB, 99 KiB,
// and 163 KiB GPUs. Matches A100 optimal configuration: 3D P3 -> kBatchSize=1 with staged residual; 3D P4/P5 ->
// full ConservedVariableNumber batch; 2D -> 0-barrier single-warp solve with staged residual.
template <typename VolumeElementTrait, int ConservedVariableNumber>
  requires UsesRecursiveWoodburyMassInverse<VolumeElementTrait>
struct RecursiveWoodburyUpdatePlan {
  using Layout = RecursiveWoodburyLayout<VolumeElementTrait>;
  using WorkGroup = Device::RecursiveWoodburyWorkGroup<VolumeElementTrait>;
  // Stream 3D P4 D_k from L1-cached global AoSoA so P4 dynamic SMEM fits 3 blocks/SM on 163 KiB GPUs.
  using Cache = RecursiveWoodburyCacheConfig<VolumeElementTrait, false>;
  using SharedTransform1d =
      Device::SharedDenseMatrix<Real, VolumeElementTrait::kNodeNumber1d, VolumeElementTrait::kNodeNumber1d>;
  using SharedFace =
      Device::SharedFaceStaging<Real, WorkGroup::kElementBlock,
                                ConservedVariableNumber * VolumeElementTrait::kMaxAdjacencyQuadratureNumber>;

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
          (2 * batch_size * VolumeElementTrait::kBasisFunctionNumber + batch_size * Layout::kPlaneNodeNumber) *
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

  [[nodiscard]] static consteval RecursiveWoodburySolveStrategy selectStrategy() {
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

  static constexpr RecursiveWoodburySolveStrategy kStrategy{selectStrategy()};
  static constexpr int kBatchSize{kStrategy.batch_size_};
  static constexpr bool kStageRecursiveWoodburyInShared{kStrategy.stage_recursive_woodbury_in_shared_};
  static constexpr bool kStageFullResidual{kStrategy.stage_full_residual_};
  static constexpr bool kHasFullResidualBuffer{(VolumeElementTrait::kDimension == 2) ||
                                               (kStageFullResidual && (kBatchSize < ConservedVariableNumber))};
  static constexpr int kFullResidualRows{ConservedVariableNumber};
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
  static constexpr Usize kPlaneScratchOffset{kTransformedOffset + kBatchVectorSize};
  static constexpr Usize kFullResidualOffset{(VolumeElementTrait::kDimension == 2)
                                                 ? (kFactorOffset + kFactorBufferSize)
                                                 : (kPlaneScratchOffset + kBatchPlaneSize)};
  static constexpr Usize kSharedBufferSize{
      requiredScalars(kBatchSize, kStageRecursiveWoodburyInShared, kStageFullResidual)};
  // In 3D, alias SharedFace over idle solve scratch prior to solveRecursiveWoodbury3dBatch for zero extra SMEM;
  // 2D has no 3D solve scratch (only 5-7 edge quadrature points) and reads face quadrature directly without spilling.
  static constexpr Usize kFaceOffset = []() consteval -> Usize {
    if constexpr (VolumeElementTrait::kDimension == 2) {
      return 0;
    } else if constexpr (kHasFullResidualBuffer) {
      return kVectorOffset;
    } else {
      return kTransformedOffset;
    }
  }();
  static constexpr bool kStageFace = []() consteval -> bool {
    if constexpr (VolumeElementTrait::kDimension == 2) {
      return false;
    } else if constexpr (kHasFullResidualBuffer) {
      return (kFullResidualOffset - kVectorOffset) >= SharedFace::kBufferSize;
    } else {
      return (kSharedBufferSize - kTransformedOffset) >= SharedFace::kBufferSize;
    }
  }();
  static constexpr Usize kSharedBufferBytes{kSharedBufferSize * sizeof(Real)};

  static_assert(ConservedVariableNumber % kBatchSize == 0,
                "RecursiveWoodburyUpdatePlan kBatchSize must divide ConservedVariableNumber.");
  static_assert(!kStageFace || (kFaceOffset + SharedFace::kBufferSize <= kSharedBufferSize),
                "RecursiveWoodburyUpdatePlan face staging buffer must fit inside shared_buffer.");
  static_assert(!kStageFace || VolumeElementTrait::kDimension == 2 ||
                    (kHasFullResidualBuffer ? (kFaceOffset + SharedFace::kBufferSize <= kFullResidualOffset)
                                            : (kFaceOffset >= kTransformedOffset)),
                "RecursiveWoodburyUpdatePlan face staging must not overlap the active residual slice.");
  static_assert(kSharedBufferBytes <= Device::kTensorSharedMemoryBudget,
                makeStaticAssertMessage("RecursiveWoodburyUpdatePlan shared memory (", kSharedBufferBytes,
                                        " bytes) exceeds kTensorSharedMemoryBudget (",
                                        Device::kTensorSharedMemoryBudget, " bytes)."));
};

// Compile-time single-buffer SMEM plan for batched Recursive Woodbury gradient solves
// (BR1 volume solve, BR2 base and total gradient solves).
// Selects BatchC = 3 at 3D P3 (<= 128 register tier) and BatchC = 5 at 3D P4/P5 when SMEM budget permits,
// gracefully stepping down on 32-99 KiB budgets; 2D uses 0-barrier single-warp solves.
template <typename VolumeElementTrait, int GradientComponentNumber>
  requires UsesRecursiveWoodburyMassInverse<VolumeElementTrait>
struct RecursiveWoodburyGradientSolvePlan {
  using Layout = RecursiveWoodburyLayout<VolumeElementTrait>;
  using WorkGroup = Device::RecursiveWoodburyWorkGroup<VolumeElementTrait>;
  using Cache = RecursiveWoodburyCacheConfig<VolumeElementTrait>;
  using SharedTransform1d =
      Device::SharedDenseMatrix<Real, VolumeElementTrait::kNodeNumber1d, VolumeElementTrait::kNodeNumber1d>;

  [[nodiscard]] static consteval Usize requiredScalars(const int batch_size,
                                                       const bool stage_recursive_woodbury_in_shared) {
    const Usize factor_scalars = stage_recursive_woodbury_in_shared
                                     ? static_cast<Usize>(WorkGroup::kElementBlock * Cache::kSharedScalars)
                                     : Usize{0};
    const Usize transform_scalars = SharedTransform1d::kBufferSize;
    if constexpr (VolumeElementTrait::kDimension == 2) {
      return transform_scalars + factor_scalars;
    } else if constexpr (VolumeElementTrait::kDimension == 3) {
      const Usize solve_scalars = static_cast<Usize>(
          (2 * batch_size * VolumeElementTrait::kBasisFunctionNumber + batch_size * Layout::kPlaneNodeNumber) *
          WorkGroup::kElementBlock);
      return transform_scalars + factor_scalars + solve_scalars;
    } else {
      static_assert(false, "Unsupported dimension.");
    }
  }

  [[nodiscard]] static consteval RecursiveWoodburySolveStrategy selectStrategy() {
    if constexpr (VolumeElementTrait::kDimension == 2) {
      return {.batch_size_ = 1, .stage_recursive_woodbury_in_shared_ = true};
    } else if constexpr (VolumeElementTrait::kDimension == 3) {
      constexpr int kMaxPreferredBatch{(VolumeElementTrait::kPolynomialOrder == 3) ? 3 : 5};
      for (int batch = kMaxPreferredBatch; batch >= 1; batch--) {
        if (GradientComponentNumber % batch == 0 &&
            requiredScalars(batch, true) * sizeof(Real) <= Device::kTensorSharedMemoryBudget) {
          return {.batch_size_ = batch, .stage_recursive_woodbury_in_shared_ = true};
        }
      }
      for (int batch = kMaxPreferredBatch; batch >= 1; batch--) {
        if (GradientComponentNumber % batch == 0 &&
            requiredScalars(batch, false) * sizeof(Real) <= Device::kTensorSharedMemoryBudget) {
          return {.batch_size_ = batch, .stage_recursive_woodbury_in_shared_ = false};
        }
      }
      return {.batch_size_ = 1, .stage_recursive_woodbury_in_shared_ = false};
    } else {
      static_assert(false, "Unsupported dimension.");
    }
  }

  static constexpr RecursiveWoodburySolveStrategy kStrategy{selectStrategy()};
  static constexpr int kBatchSize{kStrategy.batch_size_};
  static constexpr bool kStageRecursiveWoodburyInShared{kStrategy.stage_recursive_woodbury_in_shared_};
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
  static constexpr Usize kPlaneScratchOffset{kTransformedOffset + kBatchVectorSize};
  static constexpr Usize kSharedBufferSize{requiredScalars(kBatchSize, kStageRecursiveWoodburyInShared)};
  static constexpr Usize kSharedBufferBytes{kSharedBufferSize * sizeof(Real)};

  static_assert(GradientComponentNumber % kBatchSize == 0,
                "RecursiveWoodburyGradientSolvePlan kBatchSize must divide GradientComponentNumber.");
  static_assert(kSharedBufferBytes <= Device::kTensorSharedMemoryBudget,
                makeStaticAssertMessage("RecursiveWoodburyGradientSolvePlan shared memory (", kSharedBufferBytes,
                                        " bytes) exceeds kTensorSharedMemoryBudget (",
                                        Device::kTensorSharedMemoryBudget, " bytes)."));
};

// Shared-memory scratch layout for 1D tensor-product quadrature evaluation and per-element reduction in residual
// kernels (shared across Affine, P1-P2 Dense-Mass, and P3-P5 Recursive Woodbury residual kernels).
template <typename VolumeElementTrait, typename WorkGroup>
  requires IsTensorProductElement<VolumeElementTrait>
struct TensorResidualScratchLayout {
  static constexpr int kReductionSlots{static_cast<int>(WorkGroup::kWorkGroupSize / WorkGroup::kElementBlock)};
  static constexpr int kSliceNodeNumber{VolumeElementTrait::kNodeNumber1d * VolumeElementTrait::kNodeNumber1d};
  static constexpr int kSliceQuadratureNumber{VolumeElementTrait::kQuadratureNumber1d *
                                              VolumeElementTrait::kQuadratureNumber1d};
  static constexpr int kStage1Columns{
      (VolumeElementTrait::kDimension == 3)
          ? (kSliceNodeNumber * VolumeElementTrait::kQuadratureNumber1d)
          : (VolumeElementTrait::kNodeNumber1d * VolumeElementTrait::kQuadratureNumber1d)};
  static constexpr int kStage2Columns{
      (VolumeElementTrait::kDimension == 3) ? (VolumeElementTrait::kNodeNumber1d * kSliceQuadratureNumber) : 1};
  static constexpr int kActiveSlots = []() consteval -> int {
    if constexpr (VolumeElementTrait::kDimension == 3) {
      return std::min(kReductionSlots, kSliceQuadratureNumber);
    } else if constexpr (VolumeElementTrait::kDimension == 2) {
      return std::min(kReductionSlots, VolumeElementTrait::kQuadratureNumber1d);
    } else {
      static_assert(false, "Unsupported dimension.");
    }
  }();
  static constexpr int kVolumeSlots{std::min(kReductionSlots, VolumeElementTrait::kQuadratureNumber)};
  using SharedStage1 = Device::SharedMatrix<Real, 1, kStage1Columns, WorkGroup::kElementBlock>;
  using SharedStage2 = Device::SharedMatrix<Real, 1, kStage2Columns, WorkGroup::kElementBlock>;
  using SharedActiveReduction = Device::SharedMatrix<Real, 1, kActiveSlots, WorkGroup::kElementBlock>;
  static constexpr Usize kStage1Size{SharedStage1::kBufferSize};
  static constexpr Usize kStage2Size{(VolumeElementTrait::kDimension == 3) ? SharedStage2::kBufferSize : Usize{0}};
  static constexpr bool kReuseStage1ForActiveReduction{(VolumeElementTrait::kDimension == 3) &&
                                                       (kActiveSlots <= kStage1Columns)};
  static constexpr Usize kEvaluationScratchSize = []() consteval -> Usize {
    if constexpr (VolumeElementTrait::kDimension == 3) {
      return kStage1Size + kStage2Size;
    } else if constexpr (VolumeElementTrait::kDimension == 2) {
      return kStage1Size + SharedActiveReduction::kBufferSize;
    } else {
      static_assert(false, "Unsupported dimension.");
    }
  }();
  static constexpr Usize kScratchSize{std::max(
      kEvaluationScratchSize, Device::SharedMatrix<Real, 1, kVolumeSlots, WorkGroup::kElementBlock>::kBufferSize)};
  static constexpr Usize kStage1RelativeOffset{0};
  static constexpr Usize kStage2RelativeOffset{kStage1Size};
  static constexpr Usize kActiveReductionRelativeOffset{kReuseStage1ForActiveReduction ? Usize{0} : kStage1Size};

  static_assert(VolumeElementTrait::kDimension != 3 || kReuseStage1ForActiveReduction,
                "3D TensorResidualScratchLayout expects active reduction to fit inside Stage 1.");
};

// Shared-memory scratch layout for semi-tensor quadrature evaluation and per-element reduction in Prism residual
// kernels (shared across Affine and Non-Affine dense-mass Prism residual kernels).
template <typename VolumeElementTrait, typename WorkGroup>
  requires IsSemiTensorProductElement<VolumeElementTrait>
struct SemiTensorResidualScratchLayout {
  static constexpr int kReductionSlots{static_cast<int>(WorkGroup::kWorkGroupSize / WorkGroup::kElementBlock)};
  static constexpr int kStage1Columns{VolumeElementTrait::kNodeNumberTri * VolumeElementTrait::kQuadratureNumber1d};
  static constexpr int kActiveSlots{std::min(kReductionSlots, VolumeElementTrait::kQuadratureNumber)};
  using SharedStage1 = Device::SharedMatrix<Real, 1, kStage1Columns, WorkGroup::kElementBlock>;
  using SharedActiveReduction = Device::SharedMatrix<Real, 1, kActiveSlots, WorkGroup::kElementBlock>;
  static constexpr Usize kStage1RelativeOffset{0};
  static constexpr Usize kActiveReductionRelativeOffset{SharedStage1::kBufferSize};
  static constexpr Usize kEvaluationScratchSize{SharedStage1::kBufferSize + SharedActiveReduction::kBufferSize};
};

template <typename VolumeElementTrait, int ConservedVariableNumber>
struct AffineFactorizedResidualPlan;

template <typename VolumeElementTrait, int ConservedVariableNumber>
  requires IsTensorProductElement<VolumeElementTrait>
struct AffineFactorizedResidualPlan<VolumeElementTrait, ConservedVariableNumber> {
  using WorkGroup = Device::VolumeWorkGroup<VolumeElementTrait::kBasisFunctionNumber, ConservedVariableNumber>;
  using Scratch = TensorResidualScratchLayout<VolumeElementTrait, WorkGroup>;
  using SharedMassInverse1d =
      Device::SharedDenseMatrix<Real, VolumeElementTrait::kNodeNumber1d, VolumeElementTrait::kNodeNumber1d>;
  using SharedBasis1d =
      Device::SharedDenseMatrix<Real, VolumeElementTrait::kQuadratureNumber1d, VolumeElementTrait::kNodeNumber1d>;
  using SharedWeight1d = Device::SharedDenseMatrix<Real, VolumeElementTrait::kQuadratureNumber1d, 1>;
  using SharedVector =
      Device::SharedMatrix<Real, 1, VolumeElementTrait::kBasisFunctionNumber, WorkGroup::kElementBlock>;
  using SharedGroupSum = Device::SharedMatrix<Real, ConservedVariableNumber, 1, WorkGroup::kElementBlock>;
  static constexpr Usize kMassInverseOffset{0};
  static constexpr Usize kBasis1dOffset{SharedMassInverse1d::kBufferSize};
  static constexpr Usize kWeight1dOffset{kBasis1dOffset + SharedBasis1d::kBufferSize};
  static constexpr Usize kGroupSumOffset{kWeight1dOffset + SharedWeight1d::kBufferSize};
  static constexpr Usize kSolutionOffset{kGroupSumOffset + SharedGroupSum::kBufferSize};
  static constexpr Usize kScratchOffset{kSolutionOffset + SharedVector::kBufferSize};
  static constexpr Usize kScratchBufferSize{std::max(SharedVector::kBufferSize, Scratch::kEvaluationScratchSize)};
  static constexpr Usize kSharedBufferSize{kScratchOffset + kScratchBufferSize};
  static constexpr Usize kSharedBufferBytes{kSharedBufferSize * sizeof(Real)};

  static_assert(kSharedBufferBytes <= Device::kTensorSharedMemoryBudget,
                makeStaticAssertMessage("AffineFactorizedResidualPlan shared memory (", kSharedBufferBytes,
                                        " bytes) exceeds kTensorSharedMemoryBudget (",
                                        Device::kTensorSharedMemoryBudget, " bytes)."));
};

template <typename VolumeElementTrait, int ConservedVariableNumber>
  requires IsSemiTensorProductElement<VolumeElementTrait>
struct AffineFactorizedResidualPlan<VolumeElementTrait, ConservedVariableNumber> {
  using WorkGroup = Device::VolumeWorkGroup<VolumeElementTrait::kBasisFunctionNumber, ConservedVariableNumber>;
  using Scratch = SemiTensorResidualScratchLayout<VolumeElementTrait, WorkGroup>;
  using SharedMassInverse1d =
      Device::SharedDenseMatrix<Real, VolumeElementTrait::kNodeNumber1d, VolumeElementTrait::kNodeNumber1d>;
  using SharedMassInverseTri =
      Device::SharedDenseMatrix<Real, VolumeElementTrait::kNodeNumberTri, VolumeElementTrait::kNodeNumberTri>;
  using SharedBasis1d =
      Device::SharedDenseMatrix<Real, VolumeElementTrait::kQuadratureNumber1d, VolumeElementTrait::kNodeNumber1d>;
  using SharedWeight1d = Device::SharedDenseMatrix<Real, VolumeElementTrait::kQuadratureNumber1d, 1>;
  using SharedBasisTri =
      Device::SharedDenseMatrix<Real, VolumeElementTrait::kQuadratureNumberTri, VolumeElementTrait::kNodeNumberTri>;
  using SharedWeightTri = Device::SharedDenseMatrix<Real, VolumeElementTrait::kQuadratureNumberTri, 1>;
  using SharedVector =
      Device::SharedMatrix<Real, 1, VolumeElementTrait::kBasisFunctionNumber, WorkGroup::kElementBlock>;
  using SharedGroupSum = Device::SharedMatrix<Real, ConservedVariableNumber, 1, WorkGroup::kElementBlock>;
  static constexpr Usize kMassInverse1dOffset{0};
  static constexpr Usize kMassInverseTriOffset{SharedMassInverse1d::kBufferSize};
  static constexpr Usize kBasis1dOffset{kMassInverseTriOffset + SharedMassInverseTri::kBufferSize};
  static constexpr Usize kWeight1dOffset{kBasis1dOffset + SharedBasis1d::kBufferSize};
  static constexpr Usize kBasisTriOffset{kWeight1dOffset + SharedWeight1d::kBufferSize};
  static constexpr Usize kWeightTriOffset{kBasisTriOffset + SharedBasisTri::kBufferSize};
  static constexpr Usize kGroupSumOffset{kWeightTriOffset + SharedWeightTri::kBufferSize};
  static constexpr Usize kSolutionOffset{kGroupSumOffset + SharedGroupSum::kBufferSize};
  static constexpr Usize kScratchOffset{kSolutionOffset + SharedVector::kBufferSize};
  static constexpr Usize kScratchBufferSize{std::max(SharedVector::kBufferSize, Scratch::kEvaluationScratchSize)};
  static constexpr Usize kSharedBufferSize{kScratchOffset + kScratchBufferSize};
  static constexpr Usize kSharedBufferBytes{kSharedBufferSize * sizeof(Real)};

  static_assert(kSharedBufferBytes <= Device::kTensorSharedMemoryBudget,
                makeStaticAssertMessage("AffineFactorizedResidualPlan shared memory (", kSharedBufferBytes,
                                        " bytes) exceeds kTensorSharedMemoryBudget (",
                                        Device::kTensorSharedMemoryBudget, " bytes)."));
};

// Compile-time single-buffer SMEM plan for non-factorized mean-absolute-residual evaluation.
template <typename VolumeElementTrait, int ConservedVariableNumber, bool IsAffine = false>
  requires(!IsFactorizedElement<VolumeElementTrait> && (!IsAffine || IsSimplexElement<VolumeElementTrait>))
struct DenseResidualPlan {
  using WorkGroup = Device::VolumeWorkGroup<VolumeElementTrait::kBasisFunctionNumber, ConservedVariableNumber>;
  static constexpr Isize kColumnsPerThread{WorkGroup::getColumnsPerThread(VolumeElementTrait::kBasisFunctionNumber)};
  static constexpr int kReductionRows{IsAffine ? ConservedVariableNumber : (ConservedVariableNumber + 1)};
  using SharedDerivative = Device::SharedMatrix<Real, ConservedVariableNumber, VolumeElementTrait::kBasisFunctionNumber,
                                                WorkGroup::kElementBlock>;
  using SharedReduction =
      Device::SharedMatrix<Real, kReductionRows, WorkGroup::kThreadPerElement, WorkGroup::kElementBlock>;
  static constexpr Usize kSharedBufferSize{std::max(SharedDerivative::kBufferSize, SharedReduction::kBufferSize)};
  static constexpr Usize kSharedBufferBytes{kSharedBufferSize * sizeof(Real)};

  static_assert(WorkGroup::kElementBlock == Device::kAoSoABlockSize,
                "DenseResidualPlan assumes WorkGroup::kElementBlock == kAoSoABlockSize.");
  static_assert(kSharedBufferBytes <= Device::kTensorSharedMemoryBudget,
                makeStaticAssertMessage("DenseResidualPlan shared memory (", kSharedBufferBytes,
                                        " bytes) exceeds kTensorSharedMemoryBudget (",
                                        Device::kTensorSharedMemoryBudget, " bytes)."));
};

// Compile-time single-buffer SMEM plan for non-affine factorized dense-mass mean-absolute-residual evaluation
// (dense local mass inverse + factorized quadrature evaluation without device nodal_basis_function_).
template <typename VolumeElementTrait, int ConservedVariableNumber>
struct DenseMassFactorizedResidualPlan;

template <typename VolumeElementTrait, int ConservedVariableNumber>
  requires(IsTensorProductElement<VolumeElementTrait> && !UsesRecursiveWoodburyMassInverse<VolumeElementTrait>)
struct DenseMassFactorizedResidualPlan<VolumeElementTrait, ConservedVariableNumber> {
  using WorkGroup = Device::VolumeWorkGroup<VolumeElementTrait::kBasisFunctionNumber, ConservedVariableNumber>;
  using Scratch = TensorResidualScratchLayout<VolumeElementTrait, WorkGroup>;
  using SharedBasis1d =
      Device::SharedDenseMatrix<Real, VolumeElementTrait::kQuadratureNumber1d, VolumeElementTrait::kNodeNumber1d>;
  using SharedVector =
      Device::SharedMatrix<Real, 1, VolumeElementTrait::kBasisFunctionNumber, WorkGroup::kElementBlock>;
  using SharedInverseVolume = Device::SharedMatrix<Real, 1, 1, WorkGroup::kElementBlock>;
  using SharedGroupSum = Device::SharedMatrix<Real, ConservedVariableNumber, 1, WorkGroup::kElementBlock>;
  static constexpr Usize kBasis1dOffset{0};
  static constexpr Usize kInverseVolumeOffset{SharedBasis1d::kBufferSize};
  static constexpr Usize kGroupSumOffset{kInverseVolumeOffset + SharedInverseVolume::kBufferSize};
  static constexpr Usize kDerivativeOffset{kGroupSumOffset + SharedGroupSum::kBufferSize};
  static constexpr Usize kScratchOffset{kDerivativeOffset + SharedVector::kBufferSize};
  static constexpr Usize kScratchBufferSize{std::max(SharedVector::kBufferSize, Scratch::kScratchSize)};
  static constexpr Usize kSharedBufferSize{kScratchOffset + kScratchBufferSize};
  static constexpr Usize kSharedBufferBytes{kSharedBufferSize * sizeof(Real)};

  static_assert(kSharedBufferBytes <= Device::kTensorSharedMemoryBudget,
                makeStaticAssertMessage("DenseMassFactorizedResidualPlan shared memory (", kSharedBufferBytes,
                                        " bytes) exceeds kTensorSharedMemoryBudget (",
                                        Device::kTensorSharedMemoryBudget, " bytes)."));
};

template <typename VolumeElementTrait, int ConservedVariableNumber>
  requires IsSemiTensorProductElement<VolumeElementTrait>
struct DenseMassFactorizedResidualPlan<VolumeElementTrait, ConservedVariableNumber> {
  using WorkGroup = Device::VolumeWorkGroup<VolumeElementTrait::kBasisFunctionNumber, ConservedVariableNumber>;
  using Scratch = SemiTensorResidualScratchLayout<VolumeElementTrait, WorkGroup>;
  using SharedBasis1d =
      Device::SharedDenseMatrix<Real, VolumeElementTrait::kQuadratureNumber1d, VolumeElementTrait::kNodeNumber1d>;
  using SharedBasisTri =
      Device::SharedDenseMatrix<Real, VolumeElementTrait::kQuadratureNumberTri, VolumeElementTrait::kNodeNumberTri>;
  using SharedVector =
      Device::SharedMatrix<Real, 1, VolumeElementTrait::kBasisFunctionNumber, WorkGroup::kElementBlock>;
  using SharedInverseVolume = Device::SharedMatrix<Real, 1, 1, WorkGroup::kElementBlock>;
  using SharedGroupSum = Device::SharedMatrix<Real, ConservedVariableNumber, 1, WorkGroup::kElementBlock>;
  static constexpr Usize kBasis1dOffset{0};
  static constexpr Usize kBasisTriOffset{SharedBasis1d::kBufferSize};
  static constexpr Usize kInverseVolumeOffset{kBasisTriOffset + SharedBasisTri::kBufferSize};
  static constexpr Usize kGroupSumOffset{kInverseVolumeOffset + SharedInverseVolume::kBufferSize};
  static constexpr Usize kDerivativeOffset{kGroupSumOffset + SharedGroupSum::kBufferSize};
  static constexpr Usize kScratchOffset{kDerivativeOffset + SharedVector::kBufferSize};
  static constexpr Usize kScratchBufferSize{std::max(SharedVector::kBufferSize, Scratch::kEvaluationScratchSize)};
  static constexpr Usize kSharedBufferSize{kScratchOffset + kScratchBufferSize};
  static constexpr Usize kSharedBufferBytes{kSharedBufferSize * sizeof(Real)};

  static_assert(kSharedBufferBytes <= Device::kTensorSharedMemoryBudget,
                makeStaticAssertMessage("DenseMassFactorizedResidualPlan shared memory (", kSharedBufferBytes,
                                        " bytes) exceeds kTensorSharedMemoryBudget (",
                                        Device::kTensorSharedMemoryBudget, " bytes)."));
};

// Compile-time single-buffer SMEM plan for P3-P5 non-affine Recursive Woodbury mean-absolute-residual evaluation.
// Satisfies RecursiveWoodburyWorkspace so it reuses solveRecursiveWoodbury2dSingle and solveRecursiveWoodbury3dBatch.
template <typename VolumeElementTrait, int ConservedVariableNumber>
  requires UsesRecursiveWoodburyMassInverse<VolumeElementTrait>
struct RecursiveWoodburyResidualPlan {
  using Layout = RecursiveWoodburyLayout<VolumeElementTrait>;
  using WorkGroup = Device::RecursiveWoodburyWorkGroup<VolumeElementTrait>;
  using Cache = RecursiveWoodburyCacheConfig<VolumeElementTrait>;
  using Scratch = TensorResidualScratchLayout<VolumeElementTrait, WorkGroup>;
  using SharedTransform1d =
      Device::SharedDenseMatrix<Real, VolumeElementTrait::kNodeNumber1d, VolumeElementTrait::kNodeNumber1d>;
  using SharedBasis1d =
      Device::SharedDenseMatrix<Real, VolumeElementTrait::kQuadratureNumber1d, VolumeElementTrait::kNodeNumber1d>;
  using SharedVector =
      Device::SharedMatrix<Real, 1, VolumeElementTrait::kBasisFunctionNumber, WorkGroup::kElementBlock>;
  using SharedInverseVolume = Device::SharedMatrix<Real, 1, 1, WorkGroup::kElementBlock>;
  using SharedGroupSum = Device::SharedMatrix<Real, ConservedVariableNumber, 1, WorkGroup::kElementBlock>;

  static constexpr int kBatchSize{1};
  static constexpr Usize kBatchVectorSize{
      static_cast<Usize>(VolumeElementTrait::kBasisFunctionNumber * WorkGroup::kElementBlock)};
  static constexpr Usize kBatchPlaneSize{static_cast<Usize>(Layout::kPlaneNodeNumber * WorkGroup::kElementBlock)};
  static constexpr Usize kRecursiveWoodburySolveScratchSize{
      (VolumeElementTrait::kDimension == 3) ? (kBatchVectorSize + kBatchPlaneSize) : Usize{0}};
  static constexpr Usize kScratchBufferSize{std::max(kRecursiveWoodburySolveScratchSize, Scratch::kScratchSize)};
  static constexpr Usize kHeaderSize{SharedTransform1d::kBufferSize + SharedBasis1d::kBufferSize +
                                     SharedInverseVolume::kBufferSize + SharedGroupSum::kBufferSize};

  [[nodiscard]] static consteval Usize requiredScalars(const bool stage_recursive_woodbury_in_shared) {
    const Usize factor_scalars = stage_recursive_woodbury_in_shared
                                     ? static_cast<Usize>(WorkGroup::kElementBlock * Cache::kSharedScalars)
                                     : Usize{0};
    return kHeaderSize + factor_scalars + kBatchVectorSize + kScratchBufferSize;
  }

  static constexpr bool kStageRecursiveWoodburyInShared{requiredScalars(true) * sizeof(Real) <=
                                                        Device::kTensorSharedMemoryBudget};
  static constexpr Usize kTransform1dOffset{0};
  static constexpr Usize kBasis1dOffset{SharedTransform1d::kBufferSize};
  static constexpr Usize kInverseVolumeOffset{kBasis1dOffset + SharedBasis1d::kBufferSize};
  static constexpr Usize kGroupSumOffset{kInverseVolumeOffset + SharedInverseVolume::kBufferSize};
  static constexpr Usize kFactorOffset{kGroupSumOffset + SharedGroupSum::kBufferSize};
  static constexpr Usize kFactorBufferSize{kStageRecursiveWoodburyInShared
                                               ? static_cast<Usize>(WorkGroup::kElementBlock * Cache::kSharedScalars)
                                               : Usize{0}};
  static constexpr Usize kVectorOffset{kFactorOffset + kFactorBufferSize};
  static constexpr Usize kScratchOffset{kVectorOffset + kBatchVectorSize};
  static constexpr Usize kTransformedOffset{kScratchOffset};
  static constexpr Usize kPlaneScratchOffset{kTransformedOffset + kBatchVectorSize};
  static constexpr Usize kSharedBufferSize{requiredScalars(kStageRecursiveWoodburyInShared)};
  static constexpr Usize kSharedBufferBytes{kSharedBufferSize * sizeof(Real)};

  static_assert(kSharedBufferBytes <= Device::kTensorSharedMemoryBudget,
                makeStaticAssertMessage("RecursiveWoodburyResidualPlan shared memory (", kSharedBufferBytes,
                                        " bytes) exceeds kTensorSharedMemoryBudget (",
                                        Device::kTensorSharedMemoryBudget, " bytes)."));
};

// Zero-overhead view factory partitioning one shared_buffer across Recursive Woodbury stages.
template <typename VolumeElementTrait, typename PlanType>
  requires UsesRecursiveWoodburyMassInverse<VolumeElementTrait>
struct RecursiveWoodburyWorkspace {
  using Plan = PlanType;
  using Layout = Plan::Layout;
  using WorkGroup = Plan::WorkGroup;
  using Cache = Plan::Cache;
  using SharedTransform1d = Plan::SharedTransform1d;
  static constexpr bool kHasFullResidualBuffer = []() consteval -> bool {
    if constexpr (requires { Plan::kFullResidualOffset; }) {
      return Plan::kHasFullResidualBuffer;
    } else {
      return false;
    }
  }();
  static constexpr int kFullResidualRows = []() consteval -> int {
    if constexpr (requires { Plan::kFullResidualOffset; }) {
      return Plan::kFullResidualRows;
    } else {
      return 1;
    }
  }();
  using SharedFactor = Device::SharedMatrix<Real, 1, Plan::kStageRecursiveWoodburyInShared ? Cache::kSharedScalars : 1,
                                            WorkGroup::kElementBlock>;
  using SharedFullResidual = Device::SharedMatrix<Real, kHasFullResidualBuffer ? kFullResidualRows : 1,
                                                  kHasFullResidualBuffer ? VolumeElementTrait::kBasisFunctionNumber : 1,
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
    requires kHasFullResidualBuffer
  {
    return SharedFullResidual{this->buffer_, element, Plan::kFullResidualOffset};
  }

  [[nodiscard]] [[gnu::always_inline]] SharedFullResidual fullResidual() const
    requires kHasFullResidualBuffer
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
    return SharedBatchPlane{this->buffer_, this->local_element_, Plan::kPlaneScratchOffset};
  }

  [[nodiscard]] [[gnu::always_inline]] SharedBatchPlane lambda() const
    requires(VolumeElementTrait::kDimension == 3)
  {
    return SharedBatchPlane{this->buffer_, this->local_element_, Plan::kPlaneScratchOffset};
  }
};

// Flat device-copyable reference mass-inverse view bundles loaded at offset 0 of shared_buffer.
template <typename VolumeElementTrait>
struct AffineMassInverseDeviceView;

template <typename VolumeElementTrait>
  requires IsTensorProductElement<VolumeElementTrait>
struct AffineMassInverseDeviceView<VolumeElementTrait> {
  Device::DenseMatrixView<const Real, VolumeElementTrait::kNodeNumber1d, VolumeElementTrait::kNodeNumber1d>
      mass_matrix_inverse_1d_;

  template <typename WorkItemType>
  [[gnu::always_inline]] void loadToShared(const WorkItemType& work_item,
                                           const sycl::local_accessor<Real, 1>& shared_buffer) const {
    const Device::SharedDenseMatrix<Real, VolumeElementTrait::kNodeNumber1d, VolumeElementTrait::kNodeNumber1d>
        shared_mass_inverse_1d{shared_buffer, 0};
    shared_mass_inverse_1d.load(work_item, this->mass_matrix_inverse_1d_);
  }
};

template <typename VolumeElementTrait>
  requires IsSemiTensorProductElement<VolumeElementTrait>
struct AffineMassInverseDeviceView<VolumeElementTrait> {
  Device::DenseMatrixView<const Real, VolumeElementTrait::kNodeNumber1d, VolumeElementTrait::kNodeNumber1d>
      mass_matrix_inverse_1d_;
  Device::DenseMatrixView<const Real, VolumeElementTrait::kNodeNumberTri, VolumeElementTrait::kNodeNumberTri>
      mass_matrix_inverse_tri_;

  template <typename WorkItemType>
  [[gnu::always_inline]] void loadToShared(const WorkItemType& work_item,
                                           const sycl::local_accessor<Real, 1>& shared_buffer) const {
    using SharedMassInverse1d =
        Device::SharedDenseMatrix<Real, VolumeElementTrait::kNodeNumber1d, VolumeElementTrait::kNodeNumber1d>;
    const SharedMassInverse1d shared_mass_inverse_1d{shared_buffer, 0};
    const Device::SharedDenseMatrix<Real, VolumeElementTrait::kNodeNumberTri, VolumeElementTrait::kNodeNumberTri>
        shared_mass_inverse_tri{shared_buffer, SharedMassInverse1d::kBufferSize};
    shared_mass_inverse_1d.load(work_item, this->mass_matrix_inverse_1d_);
    shared_mass_inverse_tri.load(work_item, this->mass_matrix_inverse_tri_);
  }
};

// Flat device-copyable basis view bundles for factorized residual kernels.
template <typename VolumeElementTrait>
struct FactorizedResidualBasisDeviceView;

template <typename VolumeElementTrait>
  requires IsTensorProductElement<VolumeElementTrait>
struct FactorizedResidualBasisDeviceView<VolumeElementTrait> {
  Device::DenseMatrixView<const Real, VolumeElementTrait::kQuadratureNumber1d, VolumeElementTrait::kNodeNumber1d>
      basis_1d_;

  template <typename Plan, typename WorkItemType>
  [[gnu::always_inline]] void loadToShared(const WorkItemType& work_item,
                                           const sycl::local_accessor<Real, 1>& shared_buffer) const {
    const Device::SharedDenseMatrix<Real, VolumeElementTrait::kQuadratureNumber1d, VolumeElementTrait::kNodeNumber1d>
        shared_basis_1d{shared_buffer, Plan::kBasis1dOffset};
    shared_basis_1d.load(work_item, this->basis_1d_);
  }
};

template <typename VolumeElementTrait>
  requires IsSemiTensorProductElement<VolumeElementTrait>
struct FactorizedResidualBasisDeviceView<VolumeElementTrait> {
  Device::DenseMatrixView<const Real, VolumeElementTrait::kQuadratureNumber1d, VolumeElementTrait::kNodeNumber1d>
      basis_1d_;
  Device::DenseMatrixView<const Real, VolumeElementTrait::kQuadratureNumberTri, VolumeElementTrait::kNodeNumberTri>
      basis_tri_;

  template <typename Plan, typename WorkItemType>
  [[gnu::always_inline]] void loadToShared(const WorkItemType& work_item,
                                           const sycl::local_accessor<Real, 1>& shared_buffer) const {
    const Device::SharedDenseMatrix<Real, VolumeElementTrait::kQuadratureNumber1d, VolumeElementTrait::kNodeNumber1d>
        shared_basis_1d{shared_buffer, Plan::kBasis1dOffset};
    const Device::SharedDenseMatrix<Real, VolumeElementTrait::kQuadratureNumberTri, VolumeElementTrait::kNodeNumberTri>
        shared_basis_tri{shared_buffer, Plan::kBasisTriOffset};
    shared_basis_1d.load(work_item, this->basis_1d_);
    shared_basis_tri.load(work_item, this->basis_tri_);
  }
};

// Shared device residual reduction primitives for factorized (tensor and semi-tensor) elements.
template <typename VolumeElementTrait>
  requires IsFactorizedElement<VolumeElementTrait>
struct MassOperatorResidualDeviceBase {
  // Parallel per-element inverse volume reduction for non-affine factorized residual kernels.
  // Executes internal barriers; on return, shared_inverse_volume is populated and scratch_offset is safe to reuse.
  template <typename Scratch, typename WorkItemType>
  [[gnu::always_inline]] static void computeElementInverseVolumes(
      const WorkItemType& work_item, const ElementBucketRange bucket,
      const Device::ArrayView<const Real, VolumeElementTrait::kQuadratureNumber> weights_array,
      const sycl::local_accessor<Real, 1>& shared_buffer, const Usize scratch_offset,
      const Usize inverse_volume_offset) {
    constexpr Isize kVolumeSlots{std::min(static_cast<Isize>(Scratch::kReductionSlots),
                                          static_cast<Isize>(VolumeElementTrait::kQuadratureNumber))};
    using SharedVolumeReduction = Device::SharedMatrix<Real, 1, kVolumeSlots, WorkItemType::kElementBlock>;
    const Isize local_id = work_item.localId();
    const Isize local_element = local_id % WorkItemType::kElementBlock;
    const Isize slot = local_id / WorkItemType::kElementBlock;
    const Isize group_element_base = work_item.groupElementBase();
    const Isize element_in_bucket = group_element_base + local_element;
    if (slot < kVolumeSlots) {
      Real local_volume = 0.0_r;
      if (element_in_bucket < bucket.count_) {
        const Device::VectorView<const Real, VolumeElementTrait::kQuadratureNumber> weights =
            weights_array.view(bucket.bucket_offset_ + element_in_bucket);
        for (Isize quadrature_index = slot; quadrature_index < VolumeElementTrait::kQuadratureNumber;
             quadrature_index += kVolumeSlots) {
          local_volume += weights(quadrature_index);
        }
      }
      SharedVolumeReduction volume_reduction{shared_buffer, local_element, scratch_offset};
      volume_reduction(0, slot) = local_volume;
    }
    work_item.barrier();
    if (local_id < WorkItemType::kElementBlock) {
      Real element_volume = 0.0_r;
      if (group_element_base + local_id < bucket.count_) {
        const SharedVolumeReduction volume_reduction{shared_buffer, local_id, scratch_offset};
        for (Isize slot_index = 0; slot_index < kVolumeSlots; slot_index++) {
          element_volume += volume_reduction(0, slot_index);
        }
      }
      Device::SharedMatrix<Real, 1, 1, WorkItemType::kElementBlock> inverse_volume{shared_buffer, local_id,
                                                                                   inverse_volume_offset};
      inverse_volume(0, 0) = (group_element_base + local_id < bucket.count_) ? (1.0_r / element_volume) : 0.0_r;
    }
    work_item.barrier();
  }

  template <int ConservedVariableNumber, typename WorkItemType>
  [[gnu::always_inline]] static void storeResidualGroupPartialSum(
      const WorkItemType& work_item, const sycl::local_accessor<Real, 1>& shared_buffer, const Usize group_sum_offset,
      const Device::ArrayView<Real, ConservedVariableNumber> partial_buffer_array, const Isize partial_offset) {
    const Isize local_id = work_item.localId();
    if (local_id < ConservedVariableNumber) {
      Real sum = 0.0_r;
#pragma unroll
      for (Isize local_element = 0; local_element < WorkItemType::kElementBlock; local_element++) {
        const Device::SharedMatrix<Real, ConservedVariableNumber, 1, WorkItemType::kElementBlock> element_sum{
            shared_buffer, local_element, group_sum_offset};
        sum += element_sum(local_id, 0);
      }
      partial_buffer_array.view(partial_offset + work_item.groupId())(local_id) = sum;
    }
  }
};

// Device pure-algebra Affine mass-inverse, direct volume-gradient, and tensor-product residual primitives.
// All device helpers carry [[gnu::always_inline]] to prevent icpx from outlining local_accessor arguments to stack.
template <typename VolumeElementTrait>
  requires IsTensorProductElement<VolumeElementTrait>
struct MassOperatorDeviceBase : MassOperatorResidualDeviceBase<VolumeElementTrait> {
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
      const Device::SharedDenseMatrix<Real, VolumeElementTrait::kNodeNumber1d, VolumeElementTrait::kNodeNumber1d>&
          shared_operator_1d,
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
      const Device::SharedDenseMatrix<Real, VolumeElementTrait::kNodeNumber1d, VolumeElementTrait::kNodeNumber1d>&
          shared_mass_1d,
      const Device::SharedDenseMatrix<Real, VolumeElementTrait::kNodeNumber1d, VolumeElementTrait::kNodeNumber1d>&
          shared_stiffness_1d,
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
      const Device::SharedDenseMatrix<Real, VolumeElementTrait::kNodeNumber1d, VolumeElementTrait::kNodeNumber1d>&
          shared_mass_inverse_1d,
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

  // Unified shared-buffer entry point assuming shared_mass_inverse_1d resides at offset 0.
  template <int BatchRows, int ElementBlock, int ThreadPerElement>
  [[gnu::always_inline]] static Device::SharedMatrix<Real, BatchRows, VolumeElementTrait::kBasisFunctionNumber,
                                                     ElementBlock>
  applyAffineMassInverseInShared(
      const Device::ElementWorkItem<ElementBlock, ThreadPerElement>& work_item, const Real inverse_jacobian_determinant,
      const sycl::local_accessor<Real, 1>& shared_buffer,
      Device::SharedMatrix<Real, BatchRows, VolumeElementTrait::kBasisFunctionNumber, ElementBlock>& buffer_a,
      Device::SharedMatrix<Real, BatchRows, VolumeElementTrait::kBasisFunctionNumber, ElementBlock>& buffer_b) {
    const Device::SharedDenseMatrix<Real, VolumeElementTrait::kNodeNumber1d, VolumeElementTrait::kNodeNumber1d>
        shared_mass_inverse_1d{shared_buffer, 0};
    return applyAffineMassInverseInShared<BatchRows>(work_item, inverse_jacobian_determinant, shared_mass_inverse_1d,
                                                     buffer_a, buffer_b);
  }

  // Out-of-place variant writing |J_E|^{-1} (M_1d^{-1} \otimes ...) into output without overwriting source.
  template <int BatchRows, int ElementBlock, int ThreadPerElement>
  [[gnu::always_inline]] static void applyAffineMassInverseInShared(
      const Device::ElementWorkItem<ElementBlock, ThreadPerElement>& work_item, const Real inverse_jacobian_determinant,
      const Device::SharedDenseMatrix<Real, VolumeElementTrait::kNodeNumber1d, VolumeElementTrait::kNodeNumber1d>&
          shared_mass_inverse_1d,
      const Device::SharedMatrix<Real, BatchRows, VolumeElementTrait::kBasisFunctionNumber, ElementBlock>& source,
      Device::SharedMatrix<Real, BatchRows, VolumeElementTrait::kBasisFunctionNumber, ElementBlock>& workspace,
      Device::SharedMatrix<Real, BatchRows, VolumeElementTrait::kBasisFunctionNumber, ElementBlock>& output) {
    if constexpr (VolumeElementTrait::kDimension == 2) {
      contractNodeAxisInShared<0, false>(work_item, shared_mass_inverse_1d, source, workspace);
      contractNodeAxisInShared<1, true>(work_item, shared_mass_inverse_1d, workspace, output,
                                        inverse_jacobian_determinant);
    } else if constexpr (VolumeElementTrait::kDimension == 3) {
      contractNodeAxisInShared<0, false>(work_item, shared_mass_inverse_1d, source, output);
      contractNodeAxisInShared<1, false>(work_item, shared_mass_inverse_1d, output, workspace);
      contractNodeAxisInShared<2, true>(work_item, shared_mass_inverse_1d, workspace, output,
                                        inverse_jacobian_determinant);
    } else {
      static_assert(false, "Unsupported dimension.");
    }
  }

  // Apply 2D/3D reference affine face operator (M_1d^{-1} [\otimes M_1d^{-1}]) on shared_face_projection (in Gmsh
  // face node order), invoking on_face_node(adjacency_node, tensor_node) on the first pass and
  // on_face_lift(adjacency_node, tensor_node, lift_sums) with the unscaled 1D-contracted face lift.
  // Executes all internal barriers including a trailing barrier so shared_face_projection is safe to reuse.
  template <int BatchRows, int ElementBlock, int ThreadPerElement, typename OnFaceNode, typename OnFaceLift>
  [[gnu::always_inline]] static void applyAffineFaceOperatorInShared(
      const Device::ElementWorkItem<ElementBlock, ThreadPerElement>& work_item, const Isize face_index,
      const Device::SharedDenseMatrix<Real, VolumeElementTrait::kNodeNumber1d, VolumeElementTrait::kNodeNumber1d>&
          shared_mass_inverse_1d,
      const Device::SharedMatrix<Real, BatchRows, VolumeElementTrait::kMaxAdjacencyNodeNumber, ElementBlock>&
          shared_face_projection,
      [[maybe_unused]] const Usize face_temp_offset, OnFaceNode&& on_face_node, OnFaceLift&& on_face_lift) {
    const Isize face_offset = face_index * VolumeElementTrait::kMaxAdjacencyNodeNumber;
    if constexpr (VolumeElementTrait::kDimension == 2) {
      if (work_item.isValid()) {
        for (Isize local_u = work_item.local_thread_; local_u < VolumeElementTrait::kNodeNumber1d;
             local_u += ThreadPerElement) {
          const Isize adjacency_node =
              VolumeElementTrait::kFaceTensorToAdjacencyNodeIndex[static_cast<Usize>(face_offset + local_u)];
          const Isize tensor_node =
              VolumeElementTrait::kFaceNodeToTensorNodeIndex[static_cast<Usize>(face_offset + adjacency_node)];
          on_face_node(adjacency_node, tensor_node);
          Device::StaticVector<Real, BatchRows> lift_sums;
          lift_sums.setZero();
#pragma unroll
          for (Isize input_u = 0; input_u < VolumeElementTrait::kNodeNumber1d; input_u++) {
            const Isize input_adjacency_node =
                VolumeElementTrait::kFaceTensorToAdjacencyNodeIndex[static_cast<Usize>(face_offset + input_u)];
            const Real weight = shared_mass_inverse_1d(local_u, input_u);
#pragma unroll
            for (Isize local_component = 0; local_component < BatchRows; local_component++) {
              lift_sums(local_component) += weight * shared_face_projection(local_component, input_adjacency_node);
            }
          }
          on_face_lift(adjacency_node, tensor_node, lift_sums);
        }
      }
      work_item.barrier();
    } else if constexpr (VolumeElementTrait::kDimension == 3) {
      Device::SharedMatrix<Real, BatchRows, VolumeElementTrait::kMaxAdjacencyNodeNumber, ElementBlock> shared_face_temp{
          shared_face_projection.buffer_, work_item.local_element_, face_temp_offset};
      if (work_item.isValid()) {
        for (Isize face_tensor = work_item.local_thread_; face_tensor < VolumeElementTrait::kMaxAdjacencyNodeNumber;
             face_tensor += ThreadPerElement) {
          const Isize adjacency_node =
              VolumeElementTrait::kFaceTensorToAdjacencyNodeIndex[static_cast<Usize>(face_offset + face_tensor)];
          const Isize tensor_node =
              VolumeElementTrait::kFaceNodeToTensorNodeIndex[static_cast<Usize>(face_offset + adjacency_node)];
          on_face_node(adjacency_node, tensor_node);
          const Isize local_u = face_tensor % VolumeElementTrait::kNodeNumber1d;
          const Isize local_v = face_tensor / VolumeElementTrait::kNodeNumber1d;
          Device::StaticVector<Real, BatchRows> stage_u;
          stage_u.setZero();
#pragma unroll
          for (Isize input_u = 0; input_u < VolumeElementTrait::kNodeNumber1d; input_u++) {
            const Isize input_adjacency_node = VolumeElementTrait::kFaceTensorToAdjacencyNodeIndex[static_cast<Usize>(
                face_offset + input_u + local_v * VolumeElementTrait::kNodeNumber1d)];
            const Real weight = shared_mass_inverse_1d(local_u, input_u);
#pragma unroll
            for (Isize local_component = 0; local_component < BatchRows; local_component++) {
              stage_u(local_component) += weight * shared_face_projection(local_component, input_adjacency_node);
            }
          }
#pragma unroll
          for (Isize local_component = 0; local_component < BatchRows; local_component++) {
            shared_face_temp(local_component, face_tensor) = stage_u(local_component);
          }
        }
      }
      work_item.barrier();
      if (work_item.isValid()) {
        for (Isize face_tensor = work_item.local_thread_; face_tensor < VolumeElementTrait::kMaxAdjacencyNodeNumber;
             face_tensor += ThreadPerElement) {
          const Isize local_u = face_tensor % VolumeElementTrait::kNodeNumber1d;
          const Isize local_v = face_tensor / VolumeElementTrait::kNodeNumber1d;
          const Isize adjacency_node =
              VolumeElementTrait::kFaceTensorToAdjacencyNodeIndex[static_cast<Usize>(face_offset + face_tensor)];
          const Isize tensor_node =
              VolumeElementTrait::kFaceNodeToTensorNodeIndex[static_cast<Usize>(face_offset + adjacency_node)];
          Device::StaticVector<Real, BatchRows> lift_sums;
          lift_sums.setZero();
#pragma unroll
          for (Isize input_v = 0; input_v < VolumeElementTrait::kNodeNumber1d; input_v++) {
            const Real weight = shared_mass_inverse_1d(local_v, input_v);
#pragma unroll
            for (Isize local_component = 0; local_component < BatchRows; local_component++) {
              lift_sums(local_component) +=
                  weight * shared_face_temp(local_component, local_u + input_v * VolumeElementTrait::kNodeNumber1d);
            }
          }
          on_face_lift(adjacency_node, tensor_node, lift_sums);
        }
      }
      work_item.barrier();
    } else {
      static_assert(false, "Unsupported dimension.");
    }
  }

  // Apply 2D/3D direct affine volume gradient residual via 1D (M_1d, S_1d) contractions (zero quadrature loop).
  template <int ConservedVariableNumber, int ElementBlock, int ThreadPerElement>
  [[gnu::always_inline]] static void applyAffineVolumeGradientInShared(
      const Device::ElementWorkItem<ElementBlock, ThreadPerElement>& work_item,
      const sycl::local_accessor<Real, 1>& shared_buffer,
      const Device::SharedDenseMatrix<Real, VolumeElementTrait::kNodeNumber1d, VolumeElementTrait::kNodeNumber1d>&
          shared_mass_1d,
      const Device::SharedDenseMatrix<Real, VolumeElementTrait::kNodeNumber1d, VolumeElementTrait::kNodeNumber1d>&
          shared_stiffness_1d,
      const Device::StaticMatrix<Real, VolumeElementTrait::kDimension, VolumeElementTrait::kDimension>& affine_cofactor,
      const Device::ArrayView<const Real, ConservedVariableNumber, VolumeElementTrait::kBasisFunctionNumber>
          variable_basis_function_coefficient_array,
      const Device::ArrayView<Real, ConservedVariableNumber * VolumeElementTrait::kDimension,
                              VolumeElementTrait::kBasisFunctionNumber>
          variable_volume_gradient_residual_array) {
    using Plan = AffineTensorVolumeGradientPlan<VolumeElementTrait, ConservedVariableNumber>;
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

  // Evaluate 1D tensor-product quadrature values of a single component's solved time derivative in shared_derivative,
  // integrate weighted |value| per element, and write normalized element residual into shared_group_sum(component, 0).
  template <typename Scratch, int ConservedVariableNumber, typename WorkItemType, typename OuterWeightCallback,
            typename QuadratureWeightCallback, typename InverseVolumeCallback>
  [[gnu::always_inline]] static void accumulateTensorQuadratureAbsoluteIntegral(
      const WorkItemType& work_item, const ElementBucketRange bucket,
      const sycl::local_accessor<Real, 1>& shared_buffer, const Usize derivative_offset, const Usize scratch_offset,
      const Device::SharedDenseMatrix<Real, VolumeElementTrait::kQuadratureNumber1d, VolumeElementTrait::kNodeNumber1d>&
          shared_basis_1d,
      const Isize component, const Usize group_sum_offset, OuterWeightCallback&& get_outer_weight,
      QuadratureWeightCallback&& get_quadrature_weight, InverseVolumeCallback&& get_inverse_volume) {
    const Isize local_id = work_item.localId();
    const Isize local_element = local_id % WorkItemType::kElementBlock;
    const Isize slot = local_id / WorkItemType::kElementBlock;
    const Isize group_element_base = work_item.groupElementBase();
    const Isize element_in_bucket = group_element_base + local_element;
    using SharedDerivative =
        Device::SharedMatrix<Real, 1, VolumeElementTrait::kBasisFunctionNumber, WorkItemType::kElementBlock>;
    constexpr Isize kStage1InnerStride{(VolumeElementTrait::kDimension == 3) ? Scratch::kSliceNodeNumber
                                                                             : VolumeElementTrait::kNodeNumber1d};
    constexpr Isize kStage1Tasks{Scratch::kStage1Columns * WorkItemType::kElementBlock};
// Disable outer unrolling so short constant trip counts do not inflate peak registers over live Recursive Woodbury
// factors.
#pragma clang loop unroll(disable)
    for (Isize task = local_id; task < kStage1Tasks; task += WorkItemType::kWorkGroupSize) {
      const Isize task_element = task % WorkItemType::kElementBlock;
      if (group_element_base + task_element < bucket.count_) {
        const Isize stage_1_column = task / WorkItemType::kElementBlock;
        const Isize inner_node = stage_1_column % kStage1InnerStride;
        const Isize outer_quadrature = stage_1_column / kStage1InnerStride;
        const SharedDerivative derivative{shared_buffer, task_element, derivative_offset};
        Real sum = 0.0_r;
#pragma unroll
        for (Isize outer_node = 0; outer_node < VolumeElementTrait::kNodeNumber1d; outer_node++) {
          sum += shared_basis_1d(outer_quadrature, outer_node) *
                 derivative(0, inner_node + outer_node * kStage1InnerStride);
        }
        typename Scratch::SharedStage1 stage_1{shared_buffer, task_element,
                                               scratch_offset + Scratch::kStage1RelativeOffset};
        stage_1(0, stage_1_column) = sum;
      }
    }
    work_item.barrier();
    if constexpr (VolumeElementTrait::kDimension == 3) {
      constexpr Isize kStage2Tasks{Scratch::kStage2Columns * WorkItemType::kElementBlock};
#pragma clang loop unroll(disable)
      for (Isize task = local_id; task < kStage2Tasks; task += WorkItemType::kWorkGroupSize) {
        const Isize task_element = task % WorkItemType::kElementBlock;
        if (group_element_base + task_element < bucket.count_) {
          const Isize stage_2_column = task / WorkItemType::kElementBlock;
          const Isize node_i = stage_2_column % VolumeElementTrait::kNodeNumber1d;
          const Isize quadrature_j =
              (stage_2_column / VolumeElementTrait::kNodeNumber1d) % VolumeElementTrait::kQuadratureNumber1d;
          const Isize quadrature_k =
              stage_2_column / (VolumeElementTrait::kNodeNumber1d * VolumeElementTrait::kQuadratureNumber1d);
          const typename Scratch::SharedStage1 stage_1{shared_buffer, task_element,
                                                       scratch_offset + Scratch::kStage1RelativeOffset};
          Real sum = 0.0_r;
#pragma unroll
          for (Isize node_j = 0; node_j < VolumeElementTrait::kNodeNumber1d; node_j++) {
            sum += shared_basis_1d(quadrature_j, node_j) *
                   stage_1(0, node_i + VolumeElementTrait::kNodeNumber1d *
                                           (node_j + VolumeElementTrait::kNodeNumber1d * quadrature_k));
          }
          typename Scratch::SharedStage2 stage_2{shared_buffer, task_element,
                                                 scratch_offset + Scratch::kStage2RelativeOffset};
          stage_2(0, stage_2_column) = sum;
        }
      }
      work_item.barrier();
    }
    using SharedFinalStage = std::conditional_t<VolumeElementTrait::kDimension == 3, typename Scratch::SharedStage2,
                                                typename Scratch::SharedStage1>;
    constexpr Usize kFinalStageRelativeOffset{(VolumeElementTrait::kDimension == 3) ? Scratch::kStage2RelativeOffset
                                                                                    : Scratch::kStage1RelativeOffset};
    constexpr Isize kOuterQuadratureNumber{(VolumeElementTrait::kDimension == 3)
                                               ? Scratch::kSliceQuadratureNumber
                                               : VolumeElementTrait::kQuadratureNumber1d};
    if (slot < Scratch::kActiveSlots) {
      Real local_integral = 0.0_r;
      if (element_in_bucket < bucket.count_) {
        const SharedFinalStage final_stage{shared_buffer, local_element, scratch_offset + kFinalStageRelativeOffset};
        for (Isize outer_quadrature = slot; outer_quadrature < kOuterQuadratureNumber;
             outer_quadrature += Scratch::kActiveSlots) {
          const Real outer_weight = get_outer_weight(outer_quadrature);
#pragma clang loop unroll(disable)
          for (Isize quadrature_i = 0; quadrature_i < VolumeElementTrait::kQuadratureNumber1d; quadrature_i++) {
            Real value = 0.0_r;
#pragma unroll
            for (Isize node_i = 0; node_i < VolumeElementTrait::kNodeNumber1d; node_i++) {
              value += shared_basis_1d(quadrature_i, node_i) *
                       final_stage(0, node_i + VolumeElementTrait::kNodeNumber1d * outer_quadrature);
            }
            const Real weight = get_quadrature_weight(element_in_bucket, outer_quadrature, quadrature_i, outer_weight);
            local_integral += weight * sycl::fabs(value);
          }
        }
      }
      typename Scratch::SharedActiveReduction active_reduction{
          shared_buffer, local_element, scratch_offset + Scratch::kActiveReductionRelativeOffset};
      active_reduction(0, slot) = local_integral;
    }
    work_item.barrier();
    if (local_id < WorkItemType::kElementBlock) {
      Real normalized_residual = 0.0_r;
      if (group_element_base + local_id < bucket.count_) {
        const typename Scratch::SharedActiveReduction active_reduction{
            shared_buffer, local_id, scratch_offset + Scratch::kActiveReductionRelativeOffset};
        Real element_integral = 0.0_r;
        for (Isize slot_index = 0; slot_index < Scratch::kActiveSlots; slot_index++) {
          element_integral += active_reduction(0, slot_index);
        }
        normalized_residual = element_integral * get_inverse_volume(local_id);
      }
      Device::SharedMatrix<Real, ConservedVariableNumber, 1, WorkItemType::kElementBlock> group_sum{
          shared_buffer, local_id, group_sum_offset};
      group_sum(component, 0) = normalized_residual;
    }
    work_item.barrier();
  }

  template <typename Plan, int ConservedVariableNumber, typename WorkItemType>
  [[gnu::always_inline]] static void accumulateAffineQuadratureAbsoluteIntegral(
      const WorkItemType& work_item, const ElementBucketRange bucket,
      const sycl::local_accessor<Real, 1>& shared_buffer, const Usize derivative_offset,
      const Real affine_inverse_volume, const Isize component) {
    const Device::SharedDenseMatrix<Real, VolumeElementTrait::kQuadratureNumber1d, VolumeElementTrait::kNodeNumber1d>
        shared_basis_1d{shared_buffer, Plan::kBasis1dOffset};
    const Device::SharedDenseMatrix<Real, VolumeElementTrait::kQuadratureNumber1d, 1> shared_weight_1d{
        shared_buffer, Plan::kWeight1dOffset};
    accumulateTensorQuadratureAbsoluteIntegral<typename Plan::Scratch, ConservedVariableNumber>(
        work_item, bucket, shared_buffer, derivative_offset, Plan::kScratchOffset, shared_basis_1d, component,
        Plan::kGroupSumOffset,
        [&] [[gnu::always_inline]] (const Isize outer_quadrature) -> Real {
          if constexpr (VolumeElementTrait::kDimension == 2) {
            return shared_weight_1d(outer_quadrature);
          } else if constexpr (VolumeElementTrait::kDimension == 3) {
            return shared_weight_1d(outer_quadrature % VolumeElementTrait::kQuadratureNumber1d) *
                   shared_weight_1d(outer_quadrature / VolumeElementTrait::kQuadratureNumber1d);
          } else {
            static_assert(false, "Unsupported dimension.");
          }
        },
        [&] [[gnu::always_inline]] (const Isize /*element_in_bucket*/, const Isize /*outer_quadrature*/,
                                    const Isize quadrature_i, const Real outer_weight) -> Real {
          return shared_weight_1d(quadrature_i) * outer_weight;
        },
        [&] [[gnu::always_inline]] (const Isize /*local_element*/) -> Real { return affine_inverse_volume; });
  }

  template <typename Plan, int ConservedVariableNumber, typename WorkItemType>
  [[gnu::always_inline]] static void accumulateNonAffineQuadratureAbsoluteIntegral(
      const WorkItemType& work_item, const ElementBucketRange bucket,
      const sycl::local_accessor<Real, 1>& shared_buffer, const Usize derivative_offset,
      const Device::ArrayView<const Real, VolumeElementTrait::kQuadratureNumber> weights_array, const Isize component) {
    const Device::SharedDenseMatrix<Real, VolumeElementTrait::kQuadratureNumber1d, VolumeElementTrait::kNodeNumber1d>
        shared_basis_1d{shared_buffer, Plan::kBasis1dOffset};
    accumulateTensorQuadratureAbsoluteIntegral<typename Plan::Scratch, ConservedVariableNumber>(
        work_item, bucket, shared_buffer, derivative_offset, Plan::kScratchOffset, shared_basis_1d, component,
        Plan::kGroupSumOffset, [&] [[gnu::always_inline]] (const Isize /*outer_quadrature*/) -> Real { return 0.0_r; },
        [&] [[gnu::always_inline]] (const Isize element_in_bucket, const Isize outer_quadrature,
                                    const Isize quadrature_i, const Real /*outer_weight*/) -> Real {
          return weights_array.view(bucket.bucket_offset_ + element_in_bucket)(
              quadrature_i + VolumeElementTrait::kQuadratureNumber1d * outer_quadrature);
        },
        [&] [[gnu::always_inline]] (const Isize local_element) -> Real {
          const Device::SharedMatrix<Real, 1, 1, WorkItemType::kElementBlock> shared_inverse_volume{
              shared_buffer, local_element, Plan::kInverseVolumeOffset};
          return shared_inverse_volume(0, 0);
        });
  }
};

// Device pure-algebra mass and reference-stiffness operators (specialized for tensor-product, Recursive Woodbury,
// and simplex volume elements).
template <typename VolumeElementTrait>
struct MassOperatorDevice;

template <typename VolumeElementTrait>
  requires IsTensorProductElement<VolumeElementTrait>
struct MassOperatorDevice<VolumeElementTrait> : MassOperatorDeviceBase<VolumeElementTrait> {};

template <typename VolumeElementTrait>
  requires IsSemiTensorProductElement<VolumeElementTrait>
struct MassOperatorDevice<VolumeElementTrait> : MassOperatorResidualDeviceBase<VolumeElementTrait> {
  // Contract triangular cross-section mode (axis 0) in shared memory across all axial layers.
  template <int BatchRows, int ElementBlock, int ThreadPerElement>
  [[gnu::always_inline]] static void contractTriModeInShared(
      const Device::ElementWorkItem<ElementBlock, ThreadPerElement>& work_item,
      const Device::SharedDenseMatrix<Real, VolumeElementTrait::kNodeNumberTri, VolumeElementTrait::kNodeNumberTri>&
          shared_operator_tri,
      const Device::SharedMatrix<Real, BatchRows, VolumeElementTrait::kBasisFunctionNumber, ElementBlock>& source,
      Device::SharedMatrix<Real, BatchRows, VolumeElementTrait::kBasisFunctionNumber, ElementBlock>& destination) {
    if (work_item.isValid()) {
      for (Isize semi_tensor_node = work_item.local_thread_;
           semi_tensor_node < VolumeElementTrait::kBasisFunctionNumber; semi_tensor_node += ThreadPerElement) {
        const Isize node_tri = semi_tensor_node % VolumeElementTrait::kNodeNumberTri;
        const Isize layer_base = semi_tensor_node - node_tri;
        Device::StaticVector<Real, BatchRows> accumulator;
        accumulator.setZero();
#pragma clang loop unroll_count(4)
        for (Isize input_tri = 0; input_tri < VolumeElementTrait::kNodeNumberTri; input_tri++) {
          const Real weight = shared_operator_tri(node_tri, input_tri);
#pragma unroll
          for (Isize component = 0; component < BatchRows; component++) {
            accumulator(component) += weight * source(component, layer_base + input_tri);
          }
        }
#pragma unroll
        for (Isize component = 0; component < BatchRows; component++) {
          destination(component, semi_tensor_node) = accumulator(component);
        }
      }
    }
    work_item.barrier();
  }

  // Contract 1D axial mode (axis 1) in shared memory with optional output scaling.
  template <bool ScaleOutput, int BatchRows, int ElementBlock, int ThreadPerElement>
  [[gnu::always_inline]] static void contractLineModeInShared(
      const Device::ElementWorkItem<ElementBlock, ThreadPerElement>& work_item,
      const Device::SharedDenseMatrix<Real, VolumeElementTrait::kNodeNumber1d, VolumeElementTrait::kNodeNumber1d>&
          shared_operator_1d,
      const Device::SharedMatrix<Real, BatchRows, VolumeElementTrait::kBasisFunctionNumber, ElementBlock>& source,
      Device::SharedMatrix<Real, BatchRows, VolumeElementTrait::kBasisFunctionNumber, ElementBlock>& destination,
      const Real output_scale = 1.0_r) {
    if (work_item.isValid()) {
      for (Isize semi_tensor_node = work_item.local_thread_;
           semi_tensor_node < VolumeElementTrait::kBasisFunctionNumber; semi_tensor_node += ThreadPerElement) {
        const Isize node_tri = semi_tensor_node % VolumeElementTrait::kNodeNumberTri;
        const Isize node_k = semi_tensor_node / VolumeElementTrait::kNodeNumberTri;
        Device::StaticVector<Real, BatchRows> accumulator;
        accumulator.setZero();
#pragma unroll
        for (Isize input_k = 0; input_k < VolumeElementTrait::kNodeNumber1d; input_k++) {
          const Real weight = shared_operator_1d(node_k, input_k);
#pragma unroll
          for (Isize component = 0; component < BatchRows; component++) {
            accumulator(component) +=
                weight * source(component, node_tri + input_k * VolumeElementTrait::kNodeNumberTri);
          }
        }
#pragma unroll
        for (Isize component = 0; component < BatchRows; component++) {
          if constexpr (ScaleOutput) {
            destination(component, semi_tensor_node) = output_scale * accumulator(component);
          } else {
            destination(component, semi_tensor_node) = accumulator(component);
          }
        }
      }
    }
    work_item.barrier();
  }

  // Apply Prism affine inverse mass |J_E|^{-1} (M_1d^{-1} \otimes M_tri^{-1}) in shared memory.
  // Output lands in buffer_a (2 contractions: Tri -> buffer_b, Line -> buffer_a).
  template <int BatchRows, int ElementBlock, int ThreadPerElement>
  [[gnu::always_inline]] static Device::SharedMatrix<Real, BatchRows, VolumeElementTrait::kBasisFunctionNumber,
                                                     ElementBlock>
  applyAffineMassInverseInShared(
      const Device::ElementWorkItem<ElementBlock, ThreadPerElement>& work_item, const Real inverse_jacobian_determinant,
      const Device::SharedDenseMatrix<Real, VolumeElementTrait::kNodeNumber1d, VolumeElementTrait::kNodeNumber1d>&
          shared_mass_inverse_1d,
      const Device::SharedDenseMatrix<Real, VolumeElementTrait::kNodeNumberTri, VolumeElementTrait::kNodeNumberTri>&
          shared_mass_inverse_tri,
      Device::SharedMatrix<Real, BatchRows, VolumeElementTrait::kBasisFunctionNumber, ElementBlock>& buffer_a,
      Device::SharedMatrix<Real, BatchRows, VolumeElementTrait::kBasisFunctionNumber, ElementBlock>& buffer_b) {
    contractTriModeInShared(work_item, shared_mass_inverse_tri, buffer_a, buffer_b);
    contractLineModeInShared<true>(work_item, shared_mass_inverse_1d, buffer_b, buffer_a, inverse_jacobian_determinant);
    return buffer_a;
  }

  // Unified shared-buffer entry point assuming 1D and triangular mass-inverse tables start at offset 0.
  template <int BatchRows, int ElementBlock, int ThreadPerElement>
  [[gnu::always_inline]] static Device::SharedMatrix<Real, BatchRows, VolumeElementTrait::kBasisFunctionNumber,
                                                     ElementBlock>
  applyAffineMassInverseInShared(
      const Device::ElementWorkItem<ElementBlock, ThreadPerElement>& work_item, const Real inverse_jacobian_determinant,
      const sycl::local_accessor<Real, 1>& shared_buffer,
      Device::SharedMatrix<Real, BatchRows, VolumeElementTrait::kBasisFunctionNumber, ElementBlock>& buffer_a,
      Device::SharedMatrix<Real, BatchRows, VolumeElementTrait::kBasisFunctionNumber, ElementBlock>& buffer_b) {
    using SharedMassInverse1d =
        Device::SharedDenseMatrix<Real, VolumeElementTrait::kNodeNumber1d, VolumeElementTrait::kNodeNumber1d>;
    const SharedMassInverse1d shared_mass_inverse_1d{shared_buffer, 0};
    const Device::SharedDenseMatrix<Real, VolumeElementTrait::kNodeNumberTri, VolumeElementTrait::kNodeNumberTri>
        shared_mass_inverse_tri{shared_buffer, SharedMassInverse1d::kBufferSize};
    return applyAffineMassInverseInShared<BatchRows>(work_item, inverse_jacobian_determinant, shared_mass_inverse_1d,
                                                     shared_mass_inverse_tri, buffer_a, buffer_b);
  }

  // Out-of-place variant writing |J_E|^{-1} (M_1d^{-1} \otimes M_tri^{-1}) into destination without overwriting source.
  template <int BatchRows, int ElementBlock, int ThreadPerElement>
  [[gnu::always_inline]] static void applyAffineMassInverseInShared(
      const Device::ElementWorkItem<ElementBlock, ThreadPerElement>& work_item, const Real inverse_jacobian_determinant,
      const Device::SharedDenseMatrix<Real, VolumeElementTrait::kNodeNumber1d, VolumeElementTrait::kNodeNumber1d>&
          shared_mass_inverse_1d,
      const Device::SharedDenseMatrix<Real, VolumeElementTrait::kNodeNumberTri, VolumeElementTrait::kNodeNumberTri>&
          shared_mass_inverse_tri,
      const Device::SharedMatrix<Real, BatchRows, VolumeElementTrait::kBasisFunctionNumber, ElementBlock>& source,
      Device::SharedMatrix<Real, BatchRows, VolumeElementTrait::kBasisFunctionNumber, ElementBlock>& scratch,
      Device::SharedMatrix<Real, BatchRows, VolumeElementTrait::kBasisFunctionNumber, ElementBlock>& destination) {
    contractTriModeInShared(work_item, shared_mass_inverse_tri, source, scratch);
    contractLineModeInShared<true>(work_item, shared_mass_inverse_1d, scratch, destination,
                                   inverse_jacobian_determinant);
  }

  // Apply Prism triangular-cap reference affine face operator M_tri^{-1} on shared_face_projection (face_index in
  // {0, 1}), invoking on_face_node and on_face_lift with the unscaled M_tri^{-1} lift.
  template <int BatchRows, int ElementBlock, int ThreadPerElement, typename OnFaceNode, typename OnFaceLift>
  [[gnu::always_inline]] static void applyAffineTriFaceOperatorInShared(
      const Device::ElementWorkItem<ElementBlock, ThreadPerElement>& work_item, const Isize face_index,
      const Device::SharedDenseMatrix<Real, VolumeElementTrait::kNodeNumberTri, VolumeElementTrait::kNodeNumberTri>&
          shared_mass_inverse_tri,
      const Device::SharedMatrix<Real, BatchRows, VolumeElementTrait::kMaxAdjacencyNodeNumber, ElementBlock>&
          shared_face_projection,
      OnFaceNode&& on_face_node, OnFaceLift&& on_face_lift) {
    const Isize face_offset = VolumeElementTrait::kAdjacencyNodeSequence[static_cast<Usize>(face_index)];
    if (work_item.isValid()) {
      for (Isize node_tri = work_item.local_thread_; node_tri < VolumeElementTrait::kNodeNumberTri;
           node_tri += ThreadPerElement) {
        const Isize adjacency_node =
            VolumeElementTrait::kFaceTensorToAdjacencyNodeIndex[static_cast<Usize>(face_offset + node_tri)];
        const Isize semi_tensor_node =
            VolumeElementTrait::kFaceNodeToTensorNodeIndex[static_cast<Usize>(face_offset + adjacency_node)];
        on_face_node(adjacency_node, semi_tensor_node);
        Device::StaticVector<Real, BatchRows> lift_sums;
        lift_sums.setZero();
#pragma clang loop unroll_count(4)
        for (Isize input_tri = 0; input_tri < VolumeElementTrait::kNodeNumberTri; input_tri++) {
          const Isize input_adjacency_node =
              VolumeElementTrait::kFaceTensorToAdjacencyNodeIndex[static_cast<Usize>(face_offset + input_tri)];
          const Real weight = shared_mass_inverse_tri(node_tri, input_tri);
#pragma unroll
          for (Isize local_component = 0; local_component < BatchRows; local_component++) {
            lift_sums(local_component) += weight * shared_face_projection(local_component, input_adjacency_node);
          }
        }
        on_face_lift(adjacency_node, semi_tensor_node, lift_sums);
      }
    }
    work_item.barrier();
  }

  // Apply Prism lateral-quadrilateral reference affine face operator (M_1d^{-1} \otimes M_tri,edge^{-1}) on
  // shared_face_projection (face_index in {2, 3, 4}), invoking on_face_node on pass 1 and on_face_lift on pass 2.
  template <int BatchRows, int ElementBlock, int ThreadPerElement, typename OnFaceNode, typename OnFaceLift>
  [[gnu::always_inline]] static void applyAffineQuadFaceOperatorInShared(
      const Device::ElementWorkItem<ElementBlock, ThreadPerElement>& work_item, const Isize face_index,
      const Device::SharedDenseMatrix<Real, VolumeElementTrait::kNodeNumber1d, VolumeElementTrait::kNodeNumber1d>&
          shared_mass_inverse_1d,
      const Device::SharedDenseMatrix<Real, VolumeElementTrait::kNodeNumberTri, VolumeElementTrait::kNodeNumberTri>&
          shared_mass_inverse_tri,
      const Device::SharedMatrix<Real, BatchRows, VolumeElementTrait::kMaxAdjacencyNodeNumber, ElementBlock>&
          shared_face_projection,
      const Usize face_temp_offset, OnFaceNode&& on_face_node, OnFaceLift&& on_face_lift) {
    constexpr Isize kQuadFaceNodeNumber{VolumeElementTrait::kNodeNumber1d * VolumeElementTrait::kNodeNumber1d};
    const Isize face_offset = VolumeElementTrait::kAdjacencyNodeSequence[static_cast<Usize>(face_index)];
    const Isize quad_face_edge_offset = (face_index - 2) * VolumeElementTrait::kNodeNumber1d;
    Device::SharedMatrix<Real, BatchRows, VolumeElementTrait::kMaxAdjacencyNodeNumber, ElementBlock> shared_face_temp{
        shared_face_projection.buffer_, work_item.local_element_, face_temp_offset};
    if (work_item.isValid()) {
      for (Isize face_tensor = work_item.local_thread_; face_tensor < kQuadFaceNodeNumber;
           face_tensor += ThreadPerElement) {
        const Isize adjacency_node =
            VolumeElementTrait::kFaceTensorToAdjacencyNodeIndex[static_cast<Usize>(face_offset + face_tensor)];
        const Isize semi_tensor_node =
            VolumeElementTrait::kFaceNodeToTensorNodeIndex[static_cast<Usize>(face_offset + adjacency_node)];
        on_face_node(adjacency_node, semi_tensor_node);
        const Isize edge_node = face_tensor % VolumeElementTrait::kNodeNumber1d;
        const Isize line_node = face_tensor / VolumeElementTrait::kNodeNumber1d;
        const Isize tri_row =
            VolumeElementTrait::kQuadFaceEdgeToTriangleNodeIndex[static_cast<Usize>(quad_face_edge_offset + edge_node)];
        Device::StaticVector<Real, BatchRows> stage_edge;
        stage_edge.setZero();
#pragma unroll
        for (Isize input_edge = 0; input_edge < VolumeElementTrait::kNodeNumber1d; input_edge++) {
          const Isize input_adjacency_node = VolumeElementTrait::kFaceTensorToAdjacencyNodeIndex[static_cast<Usize>(
              face_offset + input_edge + line_node * VolumeElementTrait::kNodeNumber1d)];
          const Isize tri_col = VolumeElementTrait::kQuadFaceEdgeToTriangleNodeIndex[static_cast<Usize>(
              quad_face_edge_offset + input_edge)];
          const Real weight = shared_mass_inverse_tri(tri_row, tri_col);
#pragma unroll
          for (Isize local_component = 0; local_component < BatchRows; local_component++) {
            stage_edge(local_component) += weight * shared_face_projection(local_component, input_adjacency_node);
          }
        }
#pragma unroll
        for (Isize local_component = 0; local_component < BatchRows; local_component++) {
          shared_face_temp(local_component, face_tensor) = stage_edge(local_component);
        }
      }
    }
    work_item.barrier();
    if (work_item.isValid()) {
      for (Isize face_tensor = work_item.local_thread_; face_tensor < kQuadFaceNodeNumber;
           face_tensor += ThreadPerElement) {
        const Isize edge_node = face_tensor % VolumeElementTrait::kNodeNumber1d;
        const Isize line_node = face_tensor / VolumeElementTrait::kNodeNumber1d;
        const Isize adjacency_node =
            VolumeElementTrait::kFaceTensorToAdjacencyNodeIndex[static_cast<Usize>(face_offset + face_tensor)];
        const Isize semi_tensor_node =
            VolumeElementTrait::kFaceNodeToTensorNodeIndex[static_cast<Usize>(face_offset + adjacency_node)];
        Device::StaticVector<Real, BatchRows> lift_sums;
        lift_sums.setZero();
#pragma unroll
        for (Isize input_line = 0; input_line < VolumeElementTrait::kNodeNumber1d; input_line++) {
          const Real weight = shared_mass_inverse_1d(line_node, input_line);
#pragma unroll
          for (Isize local_component = 0; local_component < BatchRows; local_component++) {
            lift_sums(local_component) +=
                weight * shared_face_temp(local_component, edge_node + input_line * VolumeElementTrait::kNodeNumber1d);
          }
        }
        on_face_lift(adjacency_node, semi_tensor_node, lift_sums);
      }
    }
    work_item.barrier();
  }

  // Apply direct affine Prism volume gradient residual via 1D (M_1d, S_1d) followed by fused triangular
  // (S_tri_u, S_tri_v, M_tri) contractions in registers (zero quadrature loop).
  template <int ConservedVariableNumber, int ElementBlock, int ThreadPerElement>
  [[gnu::always_inline]] static void applyAffineVolumeGradientInShared(
      const Device::ElementWorkItem<ElementBlock, ThreadPerElement>& work_item,
      const sycl::local_accessor<Real, 1>& shared_buffer,
      const Device::SharedDenseMatrix<Real, VolumeElementTrait::kNodeNumber1d, VolumeElementTrait::kNodeNumber1d>&
          shared_mass_1d,
      const Device::SharedDenseMatrix<Real, VolumeElementTrait::kNodeNumber1d, VolumeElementTrait::kNodeNumber1d>&
          shared_stiffness_1d,
      const Device::SharedDenseMatrix<Real, VolumeElementTrait::kNodeNumberTri, VolumeElementTrait::kNodeNumberTri>&
          shared_mass_tri,
      const Device::SharedDenseMatrix<Real, VolumeElementTrait::kNodeNumberTri, VolumeElementTrait::kNodeNumberTri>&
          shared_stiffness_tri_u,
      const Device::SharedDenseMatrix<Real, VolumeElementTrait::kNodeNumberTri, VolumeElementTrait::kNodeNumberTri>&
          shared_stiffness_tri_v,
      const Device::StaticMatrix<Real, VolumeElementTrait::kDimension, VolumeElementTrait::kDimension>& affine_cofactor,
      const Device::ArrayView<const Real, ConservedVariableNumber, VolumeElementTrait::kBasisFunctionNumber>
          variable_basis_function_coefficient_array,
      const Device::ArrayView<Real, ConservedVariableNumber * VolumeElementTrait::kDimension,
                              VolumeElementTrait::kBasisFunctionNumber>
          variable_volume_gradient_residual_array) {
    using Plan = AffineSemiTensorVolumeGradientPlan<VolumeElementTrait, ConservedVariableNumber>;
    using SharedComponent = Device::SharedMatrix<Real, 1, VolumeElementTrait::kBasisFunctionNumber, ElementBlock>;
    SharedComponent shared_a{shared_buffer, work_item.local_element_, Plan::kBufferAOffset};
    SharedComponent shared_mass_stage{shared_buffer, work_item.local_element_, Plan::kBufferBOffset};
    SharedComponent shared_stiffness_stage{shared_buffer, work_item.local_element_, Plan::kBufferCOffset};
    for (Isize component = 0; component < ConservedVariableNumber; component++) {
      if (work_item.isValid()) {
        const Device::MatrixView<const Real, ConservedVariableNumber, VolumeElementTrait::kBasisFunctionNumber>
            conserved_variable = variable_basis_function_coefficient_array.view(work_item.element_index_);
        for (Isize semi_tensor_node = work_item.local_thread_;
             semi_tensor_node < VolumeElementTrait::kBasisFunctionNumber; semi_tensor_node += ThreadPerElement) {
          shared_a(0, semi_tensor_node) = conserved_variable(
              component, VolumeElementTrait::kTensorToGmshNodeIndex[static_cast<Usize>(semi_tensor_node)]);
        }
      }
      work_item.barrier();
      // Pass 1: contract along 1D axial mode into (M_1d * U) and (S_1d * U).
      if (work_item.isValid()) {
        for (Isize semi_tensor_node = work_item.local_thread_;
             semi_tensor_node < VolumeElementTrait::kBasisFunctionNumber; semi_tensor_node += ThreadPerElement) {
          const Isize node_tri = semi_tensor_node % VolumeElementTrait::kNodeNumberTri;
          const Isize node_k = semi_tensor_node / VolumeElementTrait::kNodeNumberTri;
          Real sum_mass = 0.0_r;
          Real sum_stiffness = 0.0_r;
#pragma unroll
          for (Isize input_k = 0; input_k < VolumeElementTrait::kNodeNumber1d; input_k++) {
            const Real value = shared_a(0, node_tri + input_k * VolumeElementTrait::kNodeNumberTri);
            sum_mass += shared_mass_1d(node_k, input_k) * value;
            sum_stiffness += shared_stiffness_1d(node_k, input_k) * value;
          }
          shared_mass_stage(0, semi_tensor_node) = sum_mass;
          shared_stiffness_stage(0, semi_tensor_node) = sum_stiffness;
        }
      }
      work_item.barrier();
      // Pass 2: fuse triangular contractions directly into registers and apply constant cofactor C_E.
      if (work_item.isValid()) {
        const Device::MatrixView<Real, ConservedVariableNumber * VolumeElementTrait::kDimension,
                                 VolumeElementTrait::kBasisFunctionNumber>
            volume_gradient_residual = variable_volume_gradient_residual_array.view(work_item.element_index_);
        for (Isize semi_tensor_node = work_item.local_thread_;
             semi_tensor_node < VolumeElementTrait::kBasisFunctionNumber; semi_tensor_node += ThreadPerElement) {
          const Isize node_tri = semi_tensor_node % VolumeElementTrait::kNodeNumberTri;
          const Isize layer_base = semi_tensor_node - node_tri;
          Device::StaticVector<Real, VolumeElementTrait::kDimension> reference_residual;
          reference_residual.setZero();
#pragma clang loop unroll_count(4)
          for (Isize input_tri = 0; input_tri < VolumeElementTrait::kNodeNumberTri; input_tri++) {
            const Isize source_node = layer_base + input_tri;
            const Real mass_stage_value = shared_mass_stage(0, source_node);
            const Real stiffness_stage_value = shared_stiffness_stage(0, source_node);
            reference_residual(0) += shared_stiffness_tri_u(node_tri, input_tri) * mass_stage_value;
            reference_residual(1) += shared_stiffness_tri_v(node_tri, input_tri) * mass_stage_value;
            reference_residual(2) += shared_mass_tri(node_tri, input_tri) * stiffness_stage_value;
          }
          const Isize gmsh_node = VolumeElementTrait::kTensorToGmshNodeIndex[static_cast<Usize>(semi_tensor_node)];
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

  template <typename Scratch, int ConservedVariableNumber, typename WorkItemType, typename QuadratureWeightCallback,
            typename InverseVolumeCallback>
  [[gnu::always_inline]] static void accumulateSemiTensorQuadratureAbsoluteIntegral(
      const WorkItemType& work_item, const ElementBucketRange bucket,
      const sycl::local_accessor<Real, 1>& shared_buffer, const Usize derivative_offset, const Usize scratch_offset,
      const Device::SharedDenseMatrix<Real, VolumeElementTrait::kQuadratureNumber1d, VolumeElementTrait::kNodeNumber1d>&
          shared_basis_1d,
      const Device::SharedDenseMatrix<Real, VolumeElementTrait::kQuadratureNumberTri,
                                      VolumeElementTrait::kNodeNumberTri>& shared_basis_tri,
      const Isize component, const Usize group_sum_offset, QuadratureWeightCallback&& get_quadrature_weight,
      InverseVolumeCallback&& get_inverse_volume) {
    const Isize local_id = work_item.localId();
    const Isize local_element = local_id % WorkItemType::kElementBlock;
    const Isize slot = local_id / WorkItemType::kElementBlock;
    const Isize group_element_base = work_item.groupElementBase();
    const Isize element_in_bucket = group_element_base + local_element;
    using SharedDerivative =
        Device::SharedMatrix<Real, 1, VolumeElementTrait::kBasisFunctionNumber, WorkItemType::kElementBlock>;
    constexpr Isize kStage1Tasks{Scratch::kStage1Columns * WorkItemType::kElementBlock};
#pragma clang loop unroll(disable)
    for (Isize task = local_id; task < kStage1Tasks; task += WorkItemType::kWorkGroupSize) {
      const Isize task_element = task % WorkItemType::kElementBlock;
      if (group_element_base + task_element < bucket.count_) {
        const Isize stage_1_column = task / WorkItemType::kElementBlock;
        const Isize node_tri = stage_1_column % VolumeElementTrait::kNodeNumberTri;
        const Isize quadrature_line = stage_1_column / VolumeElementTrait::kNodeNumberTri;
        const SharedDerivative derivative{shared_buffer, task_element, derivative_offset};
        Real sum = 0.0_r;
#pragma unroll
        for (Isize node_k = 0; node_k < VolumeElementTrait::kNodeNumber1d; node_k++) {
          sum += shared_basis_1d(quadrature_line, node_k) *
                 derivative(0, node_tri + node_k * VolumeElementTrait::kNodeNumberTri);
        }
        typename Scratch::SharedStage1 stage_1{shared_buffer, task_element,
                                               scratch_offset + Scratch::kStage1RelativeOffset};
        stage_1(0, stage_1_column) = sum;
      }
    }
    work_item.barrier();
    if (slot < Scratch::kActiveSlots) {
      Real local_integral = 0.0_r;
      if (element_in_bucket < bucket.count_) {
        const typename Scratch::SharedStage1 stage_1{shared_buffer, local_element,
                                                     scratch_offset + Scratch::kStage1RelativeOffset};
        for (Isize quadrature_index = slot; quadrature_index < VolumeElementTrait::kQuadratureNumber;
             quadrature_index += Scratch::kActiveSlots) {
          const Isize quadrature_tri = quadrature_index % VolumeElementTrait::kQuadratureNumberTri;
          const Isize quadrature_line = quadrature_index / VolumeElementTrait::kQuadratureNumberTri;
          const Isize stage_1_base = quadrature_line * VolumeElementTrait::kNodeNumberTri;
          Real value = 0.0_r;
#pragma clang loop unroll_count(4)
          for (Isize node_tri = 0; node_tri < VolumeElementTrait::kNodeNumberTri; node_tri++) {
            value += shared_basis_tri(quadrature_tri, node_tri) * stage_1(0, stage_1_base + node_tri);
          }
          const Real weight =
              get_quadrature_weight(element_in_bucket, quadrature_index, quadrature_tri, quadrature_line);
          local_integral += weight * sycl::fabs(value);
        }
      }
      typename Scratch::SharedActiveReduction active_reduction{
          shared_buffer, local_element, scratch_offset + Scratch::kActiveReductionRelativeOffset};
      active_reduction(0, slot) = local_integral;
    }
    work_item.barrier();
    if (local_id < WorkItemType::kElementBlock) {
      Real normalized_residual = 0.0_r;
      if (group_element_base + local_id < bucket.count_) {
        const typename Scratch::SharedActiveReduction active_reduction{
            shared_buffer, local_id, scratch_offset + Scratch::kActiveReductionRelativeOffset};
        Real element_integral = 0.0_r;
        for (Isize slot_index = 0; slot_index < Scratch::kActiveSlots; slot_index++) {
          element_integral += active_reduction(0, slot_index);
        }
        normalized_residual = element_integral * get_inverse_volume(local_id);
      }
      Device::SharedMatrix<Real, ConservedVariableNumber, 1, WorkItemType::kElementBlock> group_sum{
          shared_buffer, local_id, group_sum_offset};
      group_sum(component, 0) = normalized_residual;
    }
    work_item.barrier();
  }

  template <typename Plan, int ConservedVariableNumber, typename WorkItemType>
  [[gnu::always_inline]] static void accumulateAffineQuadratureAbsoluteIntegral(
      const WorkItemType& work_item, const ElementBucketRange bucket,
      const sycl::local_accessor<Real, 1>& shared_buffer, const Usize derivative_offset,
      const Real affine_inverse_volume, const Isize component) {
    const Device::SharedDenseMatrix<Real, VolumeElementTrait::kQuadratureNumber1d, VolumeElementTrait::kNodeNumber1d>
        shared_basis_1d{shared_buffer, Plan::kBasis1dOffset};
    const Device::SharedDenseMatrix<Real, VolumeElementTrait::kQuadratureNumber1d, 1> shared_weight_1d{
        shared_buffer, Plan::kWeight1dOffset};
    const Device::SharedDenseMatrix<Real, VolumeElementTrait::kQuadratureNumberTri, VolumeElementTrait::kNodeNumberTri>
        shared_basis_tri{shared_buffer, Plan::kBasisTriOffset};
    const Device::SharedDenseMatrix<Real, VolumeElementTrait::kQuadratureNumberTri, 1> shared_weight_tri{
        shared_buffer, Plan::kWeightTriOffset};
    accumulateSemiTensorQuadratureAbsoluteIntegral<typename Plan::Scratch, ConservedVariableNumber>(
        work_item, bucket, shared_buffer, derivative_offset, Plan::kScratchOffset, shared_basis_1d, shared_basis_tri,
        component, Plan::kGroupSumOffset,
        [&] [[gnu::always_inline]] (const Isize /*element_in_bucket*/, const Isize /*quadrature_index*/,
                                    const Isize quadrature_tri, const Isize quadrature_line) -> Real {
          return shared_weight_tri(quadrature_tri) * shared_weight_1d(quadrature_line);
        },
        [&] [[gnu::always_inline]] (const Isize /*local_element*/) -> Real { return affine_inverse_volume; });
  }

  template <typename Plan, int ConservedVariableNumber, typename WorkItemType>
  [[gnu::always_inline]] static void accumulateNonAffineQuadratureAbsoluteIntegral(
      const WorkItemType& work_item, const ElementBucketRange bucket,
      const sycl::local_accessor<Real, 1>& shared_buffer, const Usize derivative_offset,
      const Device::ArrayView<const Real, VolumeElementTrait::kQuadratureNumber> weights_array, const Isize component) {
    const Device::SharedDenseMatrix<Real, VolumeElementTrait::kQuadratureNumber1d, VolumeElementTrait::kNodeNumber1d>
        shared_basis_1d{shared_buffer, Plan::kBasis1dOffset};
    const Device::SharedDenseMatrix<Real, VolumeElementTrait::kQuadratureNumberTri, VolumeElementTrait::kNodeNumberTri>
        shared_basis_tri{shared_buffer, Plan::kBasisTriOffset};
    accumulateSemiTensorQuadratureAbsoluteIntegral<typename Plan::Scratch, ConservedVariableNumber>(
        work_item, bucket, shared_buffer, derivative_offset, Plan::kScratchOffset, shared_basis_1d, shared_basis_tri,
        component, Plan::kGroupSumOffset,
        [&] [[gnu::always_inline]] (const Isize element_in_bucket, const Isize quadrature_index,
                                    const Isize /*quadrature_tri*/, const Isize /*quadrature_line*/) -> Real {
          return weights_array.view(bucket.bucket_offset_ + element_in_bucket)(quadrature_index);
        },
        [&] [[gnu::always_inline]] (const Isize local_element) -> Real {
          const Device::SharedMatrix<Real, 1, 1, WorkItemType::kElementBlock> shared_inverse_volume{
              shared_buffer, local_element, Plan::kInverseVolumeOffset};
          return shared_inverse_volume(0, 0);
        });
  }
};

template <typename VolumeElementTrait>
  requires IsSimplexElement<VolumeElementTrait>
struct MassOperatorDevice<VolumeElementTrait> {
  // Multiply shared_matrix by column basis_index of symmetric dense matrix reference_mass_matrix_inverse.
  // Indexing (basis_index, inner_index) exploits symmetry so warp lanes with adjacent basis_index read stride-1 from
  // column-major dense storage.
  template <int BatchRows, int ElementBlock>
  [[gnu::always_inline]] static void multiplySharedBySymmetricDenseColumn(
      const Device::SharedMatrix<Real, BatchRows, VolumeElementTrait::kBasisFunctionNumber, ElementBlock>&
          shared_matrix,
      const Device::DenseMatrixView<const Real, VolumeElementTrait::kBasisFunctionNumber,
                                    VolumeElementTrait::kBasisFunctionNumber>
          symmetric_dense_matrix,
      const Isize basis_index, Device::StaticVector<Real, BatchRows>& result) {
    result.setZero();
#pragma clang loop unroll_count(4)
    for (Isize inner_index = 0; inner_index < VolumeElementTrait::kBasisFunctionNumber; inner_index++) {
      const Real matrix_value = symmetric_dense_matrix(basis_index, inner_index);
#pragma unroll
      for (Isize row = 0; row < BatchRows; row++) {
        result(row) += shared_matrix(row, inner_index) * matrix_value;
      }
    }
  }

  // Apply direct affine simplex volume gradient residual using reference stiffness matrices K(i, r * N_p + j) and
  // constant cofactor C_E (zero quadrature loop, stride-1 coalesced reads along basis_index).
  template <int ConservedVariableNumber, int ElementBlock, int ThreadPerElement>
  [[gnu::always_inline]] static void applyAffineVolumeGradientInShared(
      const Device::ElementWorkItem<ElementBlock, ThreadPerElement>& work_item, const ElementBucketRange bucket,
      const sycl::local_accessor<Real, 1>& shared_buffer,
      const Device::DenseMatrixView<const Real, VolumeElementTrait::kBasisFunctionNumber,
                                    VolumeElementTrait::kDimension * VolumeElementTrait::kBasisFunctionNumber>
          reference_stiffness_matrix,
      const Device::ArrayView<const Real, VolumeElementTrait::kDimension, VolumeElementTrait::kDimension>
          affine_jacobian_cofactor_array,
      const Device::ArrayView<const Real, ConservedVariableNumber, VolumeElementTrait::kBasisFunctionNumber>
          variable_basis_function_coefficient_array,
      const Device::ArrayView<Real, ConservedVariableNumber * VolumeElementTrait::kDimension,
                              VolumeElementTrait::kBasisFunctionNumber>
          variable_volume_gradient_residual_array) {
    using Plan = AffineSimplexVolumeGradientPlan<VolumeElementTrait, ConservedVariableNumber>;
    typename Plan::SharedConservedVariable shared_conserved_variable{shared_buffer, work_item.local_element_,
                                                                     Plan::kConservedOffset};
    if (work_item.isValid()) {
      Device::loadMatrixToShared(work_item, variable_basis_function_coefficient_array.view(work_item.element_index_),
                                 shared_conserved_variable);
    }
    work_item.barrier();
    if (work_item.isValid()) {
      const Device::MatrixView<const Real, VolumeElementTrait::kDimension, VolumeElementTrait::kDimension>
          affine_cofactor_view = affine_jacobian_cofactor_array.view(work_item.bucketIndex(bucket));
      Device::StaticMatrix<Real, VolumeElementTrait::kDimension, VolumeElementTrait::kDimension> affine_cofactor;
#pragma unroll
      for (Isize reference_axis = 0; reference_axis < VolumeElementTrait::kDimension; reference_axis++) {
#pragma unroll
        for (Isize direction = 0; direction < VolumeElementTrait::kDimension; direction++) {
          affine_cofactor(direction, reference_axis) = affine_cofactor_view(direction, reference_axis);
        }
      }
      const Device::MatrixView<Real, ConservedVariableNumber * VolumeElementTrait::kDimension,
                               VolumeElementTrait::kBasisFunctionNumber>
          volume_gradient_residual = variable_volume_gradient_residual_array.view(work_item.element_index_);
      for (Isize basis_index = work_item.local_thread_; basis_index < VolumeElementTrait::kBasisFunctionNumber;
           basis_index += ThreadPerElement) {
        Device::StaticMatrix<Real, ConservedVariableNumber, VolumeElementTrait::kDimension> reference_residual;
        reference_residual.setZero();
#pragma unroll
        for (Isize reference_axis = 0; reference_axis < VolumeElementTrait::kDimension; reference_axis++) {
          const Isize axis_column_offset = reference_axis * VolumeElementTrait::kBasisFunctionNumber;
#pragma clang loop unroll_count(4)
          for (Isize input_node = 0; input_node < VolumeElementTrait::kBasisFunctionNumber; input_node++) {
            const Real stiffness_value = reference_stiffness_matrix(basis_index, axis_column_offset + input_node);
#pragma unroll
            for (Isize component = 0; component < ConservedVariableNumber; component++) {
              reference_residual(component, reference_axis) +=
                  shared_conserved_variable(component, input_node) * stiffness_value;
            }
          }
        }
#pragma unroll
        for (Isize component = 0; component < ConservedVariableNumber; component++) {
#pragma unroll
          for (Isize direction = 0; direction < VolumeElementTrait::kDimension; direction++) {
            Real physical_residual = 0.0_r;
#pragma unroll
            for (Isize reference_axis = 0; reference_axis < VolumeElementTrait::kDimension; reference_axis++) {
              physical_residual +=
                  affine_cofactor(direction, reference_axis) * reference_residual(component, reference_axis);
            }
            volume_gradient_residual(component * VolumeElementTrait::kDimension + direction, basis_index) =
                physical_residual;
          }
        }
      }
    }
  }
};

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
      const Device::SharedDenseMatrix<Real, VolumeElementTrait::kNodeNumber1d, VolumeElementTrait::kNodeNumber1d>&
          shared_transform_1d,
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
      const Device::SharedDenseMatrix<Real, VolumeElementTrait::kNodeNumber1d, VolumeElementTrait::kNodeNumber1d>&
          shared_transform_1d,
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

  template <typename Plan>
  [[gnu::always_inline]] static void loadRecursiveWoodburySharedTail(
      const Device::RecursiveWoodburyWorkItem<VolumeElementTrait>& work_item, const ElementBucketRange bucket,
      const Device::ArrayView<const Real, RecursiveWoodburyLayout<VolumeElementTrait>::kBaseScalars>
          recursive_woodbury_factor_array,
      const RecursiveWoodburyWorkspace<VolumeElementTrait, Plan>& workspace) {
    if constexpr (Plan::kStageRecursiveWoodburyInShared) {
      using Cache = Plan::Cache;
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

  template <bool InRegister, bool InShared, int SharedStartScalar, typename Plan>
  [[gnu::always_inline]] static void applyPackedBlock(
      const Device::RecursiveWoodburyWorkItem<VolumeElementTrait>& work_item, const ElementBucketRange bucket,
      const Device::StaticVector<Real, InRegister ? RecursiveWoodburyLayout<VolumeElementTrait>::kTau1d : 1>&
          register_block,
      const RecursiveWoodburyWorkspace<VolumeElementTrait, Plan>& workspace,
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
  template <typename Plan>
  [[gnu::always_inline]] static void solveRecursiveWoodbury2dSingle(
      const Device::RecursiveWoodburyWorkItem<VolumeElementTrait>& work_item,
      const RecursiveWoodburyThreadFactors<VolumeElementTrait>& thread_factors,
      const RecursiveWoodburyWorkspace<VolumeElementTrait, Plan>& workspace,
      const Device::StaticVector<Real, VolumeElementTrait::kNodeNumber1d>& rhs_vector,
      Device::StaticVector<Real, VolumeElementTrait::kNodeNumber1d>& solution_vector)
    requires(VolumeElementTrait::kDimension == 2)
  {
    using Layout = RecursiveWoodburyLayout<VolumeElementTrait>;
    using Cache = Plan::Cache;
    using SharedTransform1d = Plan::SharedTransform1d;
    const SharedTransform1d shared_transform_1d = workspace.transform1d();
    const Device::ArrayView<const Real, Layout::kBaseScalars> unused_global{};
    const ElementBucketRange unused_bucket{};
    auto apply_p = [&] [[gnu::always_inline]] (
                       const Device::StaticVector<Real, VolumeElementTrait::kNodeNumber1d>& input,
                       Device::StaticVector<Real, VolumeElementTrait::kNodeNumber1d>& output) -> void {
      applyPackedBlock<Cache::kCachePInRegister, Cache::kStagePInShared, Cache::kSharedStartScalar>(
          work_item, unused_bucket, thread_factors.p_block_, workspace, unused_global,
          Layout::offsetP(work_item.node_j_), input, output);
    };
    auto apply_d = [&] [[gnu::always_inline]] (
                       const Device::StaticVector<Real, VolumeElementTrait::kNodeNumber1d>& input,
                       Device::StaticVector<Real, VolumeElementTrait::kNodeNumber1d>& output) -> void {
      applyPackedBlock<false, Cache::kStageDInShared, Cache::kSharedStartScalar>(
          work_item, unused_bucket, thread_factors.d_block_, workspace, unused_global, Layout::offsetD(), input,
          output);
    };
    Device::StaticVector<Real, VolumeElementTrait::kNodeNumber1d> transformed_rhs;
    shuffleTransformJ<true>(work_item, shared_transform_1d, rhs_vector, transformed_rhs);
    Device::StaticVector<Real, VolumeElementTrait::kNodeNumber1d> transformed_solution;
    solvePlane(work_item, apply_p, apply_d, transformed_rhs, transformed_solution);
    shuffleTransformJ<false>(work_item, shared_transform_1d, transformed_solution, solution_vector);
  }

  // Zero-spill batched two-layer 3D Recursive Woodbury solve (Hexahedron P3-P5).
  // Caller populates workspace.vector() and synchronizes before calling; the final stage streams each solved line
  // directly to write_solution(batch_index, solution_vector).
  template <typename Plan, typename WriteSolutionCallback>
  [[gnu::always_inline]] static void solveRecursiveWoodbury3dBatch(
      const Device::RecursiveWoodburyWorkItem<VolumeElementTrait>& work_item, const ElementBucketRange bucket,
      const Device::ArrayView<const Real, RecursiveWoodburyLayout<VolumeElementTrait>::kBaseScalars>
          recursive_woodbury_factor_array,
      const RecursiveWoodburyThreadFactors<VolumeElementTrait>& thread_factors,
      const RecursiveWoodburyWorkspace<VolumeElementTrait, Plan>& workspace, WriteSolutionCallback&& write_solution)
    requires(VolumeElementTrait::kDimension == 3)
  {
    using Layout = RecursiveWoodburyLayout<VolumeElementTrait>;
    using Cache = Plan::Cache;
    using SharedTransform1d = Plan::SharedTransform1d;
    using SharedBatchVector = RecursiveWoodburyWorkspace<VolumeElementTrait, Plan>::SharedBatchVector;
    using SharedBatchPlane = RecursiveWoodburyWorkspace<VolumeElementTrait, Plan>::SharedBatchPlane;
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
      applyPackedBlock<Cache::kCachePInRegister, Plan::kStageRecursiveWoodburyInShared && Cache::kStagePInShared,
                       Cache::kSharedStartScalar>(work_item, bucket, thread_factors.p_block_, workspace,
                                                  recursive_woodbury_factor_array, p_offset_raw, input, output);
    };
    auto apply_d = [&] [[gnu::always_inline]] (
                       const Device::StaticVector<Real, VolumeElementTrait::kNodeNumber1d>& input,
                       Device::StaticVector<Real, VolumeElementTrait::kNodeNumber1d>& output) -> void {
      applyPackedBlock<Cache::kCacheDInRegister, Plan::kStageRecursiveWoodburyInShared && Cache::kStageDInShared,
                       Cache::kSharedStartScalar>(work_item, bucket, thread_factors.d_block_, workspace,
                                                  recursive_woodbury_factor_array, d_offset_raw, input, output);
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
    Device::StaticVector<Real, Plan::kBatchSize> lambda_value;
    lambda_value.setZero();
    if (work_item.isValid()) {
      const Isize row = work_item.flatRow();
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
    }
    // Synchronize before overwriting shared_outer_sum in-place with shared_lambda.
    work_item.barrier();
    if (work_item.isValid()) {
      const Isize row = work_item.flatRow();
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

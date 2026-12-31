/**
 * @file BasisFunction.cpp
 * @brief The header file of SubrosaDG BasisFunction.
 *
 * @author Yufei.Liu, Calm.Liu@outlook.com
 * @date 2023-11-07
 *
 * @version 0.1.0
 * @copyright Copyright (c) 2022 - 2027 by SubrosaDG developers. All rights reserved.
 * SubrosaDG is free software and is distributed under the MIT license.
 */

#ifndef SUBROSA_DG_BASIS_FUNCTION_CPP_
#define SUBROSA_DG_BASIS_FUNCTION_CPP_

#include <gmsh.h>

#include <Eigen/Core>
#include <array>
#include <cmath>
#include <format>
#include <string>
#include <utility>
#include <vector>

#include "Mesh/Polynomial.cpp"
#include "Mesh/Quadrature.cpp"
#include "Solver/SimulationControl.cpp"
#include "Utils/BasicDataType.cpp"
#include "Utils/Concept.cpp"
#include "Utils/Enum.cpp"
#include "Utils/MassOperator.cpp"
#ifdef SUBROSA_DG_GPU
#include "Utils/Transformation.cpp"
#endif  // SUBROSA_DG_GPU

namespace SubrosaDG {

template <ElementEnum ElementType, int PolynomialOrder>
std::vector<double> getLagrangePoints() {
  constexpr int kElementGmshTypeNumber{getElementGmshTypeNumber<ElementType, PolynomialOrder>()};
  std::string element_name;
  int dim;
  int order;
  int num_nodes;
  std::vector<double> local_node_coord;
  int num_primary_nodes;
  gmsh::model::mesh::getElementProperties(kElementGmshTypeNumber, element_name, dim, order, num_nodes, local_node_coord,
                                          num_primary_nodes);
  return local_node_coord;
}

template <ElementEnum ElementType, int PolynomialOrder>
std::vector<double> getLagrangeBasisFunction(const std::vector<double>& local_coordinate, const bool is_gradient) {
  constexpr int kElementGmshTypeNumber{getElementGmshTypeNumber<ElementType, PolynomialOrder>()};
  int num_components;
  std::vector<double> basis_functions;
  int num_orientations;
  gmsh::model::mesh::getBasisFunctions(kElementGmshTypeNumber, local_coordinate,
                                       std::format("{}Lagrange{}", is_gradient ? "Grad" : "", PolynomialOrder),
                                       num_components, basis_functions, num_orientations);
  return basis_functions;
}

template <typename ElementTrait>
struct ElementBasisFunction {
  Eigen::Matrix<Real, ElementTrait::kDimension, ElementTrait::kAllNodeNumber> lagrange_node_coordinate_;

  ElementBasisFunction() {
#ifndef __SYCL_DEVICE_ONLY__
    const std::vector<double> points{getLagrangePoints<ElementTrait::kElementType, ElementTrait::kPolynomialOrder>()};
    for (Isize i = 0; i < ElementTrait::kAllNodeNumber; i++) {
      for (Isize j = 0; j < ElementTrait::kDimension; j++) {
        this->lagrange_node_coordinate_(j, i) =
            static_cast<Real>(points[static_cast<Usize>(i * ElementTrait::kDimension + j)]);
      }
    }
#endif  // __SYCL_DEVICE_ONLY__
  }
};

template <typename VolumeElementTrait>
struct VolumeElementBasisFunctionData {
  void initializeBasisFunctionData() {}
};

template <typename VolumeElementTrait>
  requires IsTensorProductElement<VolumeElementTrait>
struct VolumeElementBasisFunctionData<VolumeElementTrait> {
  Eigen::Matrix<Real, VolumeElementTrait::kQuadratureNumber1d, VolumeElementTrait::kNodeNumber1d> basis_1d_;
  Eigen::Matrix<Real, VolumeElementTrait::kQuadratureNumber1d, VolumeElementTrait::kNodeNumber1d> gradient_basis_1d_;
  Eigen::Vector<Real, VolumeElementTrait::kQuadratureNumber1d> quadrature_weight_1d_;
  Eigen::Matrix<Real, VolumeElementTrait::kNodeNumber1d, VolumeElementTrait::kNodeNumber1d> mass_matrix_1d_;
  Eigen::Matrix<Real, VolumeElementTrait::kNodeNumber1d, VolumeElementTrait::kNodeNumber1d> mass_matrix_inverse_1d_;
  Eigen::Matrix<Real, VolumeElementTrait::kNodeNumber1d, VolumeElementTrait::kNodeNumber1d> stiffness_matrix_1d_;
  Eigen::Matrix<Real, VolumeElementTrait::kNodeNumber1d, VolumeElementTrait::kNodeNumber1d>
      recursive_woodbury_transform_1d_;
  // Retained in double precision so FP32 builds still run affine geometry/GCL and Recursive Woodbury preprocessing in
  // FP64.
  Eigen::Matrix<double, VolumeElementTrait::kQuadratureNumber1d, VolumeElementTrait::kNodeNumber1d> basis_1d_double_;
  Eigen::Matrix<double, VolumeElementTrait::kQuadratureNumber1d, VolumeElementTrait::kNodeNumber1d>
      gradient_basis_1d_double_;
  Eigen::Vector<double, VolumeElementTrait::kQuadratureNumber1d> quadrature_weight_1d_double_;
  Eigen::Matrix<double, VolumeElementTrait::kNodeNumber1d, VolumeElementTrait::kNodeNumber1d>
      recursive_woodbury_transform_1d_double_;
  Eigen::Vector<int, VolumeElementTrait::kNodeNumber1d> recursive_woodbury_keep_quadrature_index_;
  Eigen::Vector<double, VolumeElementTrait::kNodeNumber1d> recursive_woodbury_extra_interpolation_weight_;

  void initializeBasisFunctionData() {
#ifndef __SYCL_DEVICE_ONLY__
    const auto [nodes_1d, weights_1d] = getGaussQuadrature1d<VolumeElementTrait::kQuadratureOrder>();
    for (Isize quadrature_index = 0; quadrature_index < VolumeElementTrait::kQuadratureNumber1d; quadrature_index++) {
      std::array<double, VolumeElementTrait::kNodeNumber1d> basis_values{};
      std::array<double, VolumeElementTrait::kNodeNumber1d> gradient_basis_values{};
      Lagrange<VolumeElementTrait::kPolynomialOrder, double>::valueAndDerivative(
          nodes_1d[static_cast<Usize>(quadrature_index)], basis_values, gradient_basis_values);
      this->quadrature_weight_1d_double_(quadrature_index) = weights_1d[static_cast<Usize>(quadrature_index)];
      this->quadrature_weight_1d_(quadrature_index) =
          static_cast<Real>(weights_1d[static_cast<Usize>(quadrature_index)]);
      for (Isize node_index = 0; node_index < VolumeElementTrait::kNodeNumber1d; node_index++) {
        this->basis_1d_double_(quadrature_index, node_index) = basis_values[static_cast<Usize>(node_index)];
        this->gradient_basis_1d_double_(quadrature_index, node_index) =
            gradient_basis_values[static_cast<Usize>(node_index)];
        this->basis_1d_(quadrature_index, node_index) = static_cast<Real>(basis_values[static_cast<Usize>(node_index)]);
        this->gradient_basis_1d_(quadrature_index, node_index) =
            static_cast<Real>(gradient_basis_values[static_cast<Usize>(node_index)]);
      }
    }
    Eigen::Matrix<double, VolumeElementTrait::kNodeNumber1d, VolumeElementTrait::kNodeNumber1d> mass_matrix_1d_double;
    Eigen::Matrix<double, VolumeElementTrait::kNodeNumber1d, VolumeElementTrait::kNodeNumber1d>
        mass_matrix_inverse_1d_double;
    Eigen::Matrix<double, VolumeElementTrait::kNodeNumber1d, VolumeElementTrait::kNodeNumber1d>
        stiffness_matrix_1d_double;
    MassOperator<VolumeElementTrait>::computeReference1dOperators(
        this->basis_1d_double_, this->gradient_basis_1d_double_, this->quadrature_weight_1d_double_,
        mass_matrix_1d_double, mass_matrix_inverse_1d_double, stiffness_matrix_1d_double,
        this->recursive_woodbury_keep_quadrature_index_, this->recursive_woodbury_extra_interpolation_weight_,
        this->recursive_woodbury_transform_1d_double_);
    this->mass_matrix_1d_ = mass_matrix_1d_double.template cast<Real>();
    this->mass_matrix_inverse_1d_ = mass_matrix_inverse_1d_double.template cast<Real>();
    this->stiffness_matrix_1d_ = stiffness_matrix_1d_double.template cast<Real>();
    this->recursive_woodbury_transform_1d_ = this->recursive_woodbury_transform_1d_double_.template cast<Real>();
#endif  // __SYCL_DEVICE_ONLY__
  }
};

template <typename VolumeElementTrait>
  requires IsSimplexElement<VolumeElementTrait>
struct VolumeElementBasisFunctionData<VolumeElementTrait> {
  Real reference_quadrature_weight_sum_inverse_{1.0_r / VolumeElementTrait::kReferenceVolume};
  Eigen::Matrix<Real, VolumeElementTrait::kBasisFunctionNumber, VolumeElementTrait::kBasisFunctionNumber>
      reference_mass_matrix_inverse_;
  // Stored as N_p x (d * N_p) with col = reference_axis * N_p + j and row = i:
  //   K(i, r * N_p + j) = sum_q w_q * phi_i(q) * dphi_j/dxi_r(q),
  // so host computes R_ref[r] = U * K_r^T and device threads indexed by i read stride-1 coalesced columns.
  Eigen::Matrix<Real, VolumeElementTrait::kBasisFunctionNumber,
                VolumeElementTrait::kDimension * VolumeElementTrait::kBasisFunctionNumber>
      reference_stiffness_matrix_;
  // Retained in double precision so FP32 builds still run affine geometry/GCL preprocessing in FP64.
  Eigen::Matrix<double, VolumeElementTrait::kDimension * VolumeElementTrait::kQuadratureNumber,
                VolumeElementTrait::kBasisFunctionNumber>
      nodal_gradient_basis_function_double_;
  Eigen::Vector<double, VolumeElementTrait::kQuadratureNumber> quadrature_weight_double_;

  void initializeBasisFunctionData() {}

  void initializeSimplexReferenceOperators(
      const Eigen::Matrix<double, VolumeElementTrait::kQuadratureNumber, VolumeElementTrait::kBasisFunctionNumber>&
          nodal_basis_function_double) {
    Eigen::Matrix<double, VolumeElementTrait::kBasisFunctionNumber, VolumeElementTrait::kBasisFunctionNumber>
        reference_mass_matrix_inverse_double;
    Eigen::Matrix<double, VolumeElementTrait::kBasisFunctionNumber,
                  VolumeElementTrait::kDimension * VolumeElementTrait::kBasisFunctionNumber>
        reference_stiffness_matrix_double;
    MassOperator<VolumeElementTrait>::computeReferenceSimplexOperators(
        nodal_basis_function_double, this->nodal_gradient_basis_function_double_, this->quadrature_weight_double_,
        reference_mass_matrix_inverse_double, reference_stiffness_matrix_double);
    this->reference_quadrature_weight_sum_inverse_ = static_cast<Real>(1.0 / this->quadrature_weight_double_.sum());
    this->reference_mass_matrix_inverse_ = reference_mass_matrix_inverse_double.template cast<Real>();
    this->reference_stiffness_matrix_ = reference_stiffness_matrix_double.template cast<Real>();
  }
};

template <typename VolumeElementTrait>
struct VolumeElementBasisFunction : ElementBasisFunction<VolumeElementTrait>,
                                    VolumeElementBasisFunctionData<VolumeElementTrait> {
  Eigen::Matrix<Real, VolumeElementTrait::kQuadratureNumber, VolumeElementTrait::kBasisFunctionNumber>
      nodal_basis_function_;
  // Stored as (kDimension * kQuadratureNumber) x kBasisFunctionNumber with row = direction * kQuadratureNumber + q,
  // keeping quadrature_index contiguous (stride-1) per (direction, basis_index) in column-major storage.
  Eigen::Matrix<Real, VolumeElementTrait::kDimension * VolumeElementTrait::kQuadratureNumber,
                VolumeElementTrait::kBasisFunctionNumber>
      nodal_gradient_basis_function_;
  // Each face stores a column-major (quadrature points x face nodes) trace block.
  Eigen::Vector<Real, VolumeElementTrait::kAllAdjacencyBasisValueNumber> nodal_adjacency_basis_function_;
  Eigen::Matrix<Real, VolumeElementTrait::kBasisFunctionNumber, VolumeElementTrait::kBasisFunctionNumber>
      nodal_least_squares_inverse_;

  template <typename AdjacencyElementTrait>
  std::vector<double> getVolumeElementPerAdjacencyBasisFunction(
      const Eigen::Matrix<Real, VolumeElementTrait::kDimension, AdjacencyElementTrait::kBasicNodeNumber>&
          adjacency_basic_node_coordinate) {
    const auto& [local_coordinate, _] =
        getGaussQuadrature<AdjacencyElementTrait::kElementType, AdjacencyElementTrait::kQuadratureOrder>();
    std::vector<double> basis_functions{
        getLagrangeBasisFunction<AdjacencyElementTrait::kElementType, 1>(local_coordinate, false)};
    constexpr int kAdjacencyElementP1BasisFunctionNumber =
        getElementBasisFunctionNumber<AdjacencyElementTrait::kElementType, 1>();
    Eigen::Matrix<Real, AdjacencyElementTrait::kQuadratureNumber, kAdjacencyElementP1BasisFunctionNumber>
        adjacency_basis_function_value;
    for (Isize i = 0; i < AdjacencyElementTrait::kQuadratureNumber; i++) {
      for (Isize j = 0; j < kAdjacencyElementP1BasisFunctionNumber; j++) {
        adjacency_basis_function_value(i, j) =
            static_cast<Real>(basis_functions[static_cast<Usize>(i * kAdjacencyElementP1BasisFunctionNumber + j)]);
      }
    }
    Eigen::Matrix<Real, 3, AdjacencyElementTrait::kQuadratureNumber> volume_local_coordinate{
        Eigen::Matrix<Real, 3, AdjacencyElementTrait::kQuadratureNumber>::Zero()};
    volume_local_coordinate(Eigen::seqN(Eigen::fix<0>, Eigen::fix<VolumeElementTrait::kDimension>),
                            Eigen::placeholders::all) =
        adjacency_basic_node_coordinate * adjacency_basis_function_value.transpose();
    const Eigen::Matrix<double, 3, AdjacencyElementTrait::kQuadratureNumber> adjacency_local_coord_double =
        volume_local_coordinate.template cast<double>();
    return getLagrangeBasisFunction<VolumeElementTrait::kElementType, VolumeElementTrait::kPolynomialOrder>(
        {adjacency_local_coord_double.data(),
         adjacency_local_coord_double.data() + adjacency_local_coord_double.size()},
        false);
  }

  VolumeElementBasisFunction() {
#ifndef __SYCL_DEVICE_ONLY__
    this->initializeBasisFunctionData();
    const std::pair<std::vector<double>, std::vector<double>> quadrature =
        getElementGaussQuadrature<VolumeElementTrait>();
    const std::vector<double>& local_coordinate = quadrature.first;
    const std::vector<double> nodal_basis_functions{
        getLagrangeBasisFunction<VolumeElementTrait::kElementType, VolumeElementTrait::kPolynomialOrder>(
            local_coordinate, false)};
    const std::vector<double> nodal_gradient_basis_functions{
        getLagrangeBasisFunction<VolumeElementTrait::kElementType, VolumeElementTrait::kPolynomialOrder>(
            local_coordinate, true)};
    if constexpr (IsSimplexElement<VolumeElementTrait>) {
      Eigen::Matrix<double, VolumeElementTrait::kQuadratureNumber, VolumeElementTrait::kBasisFunctionNumber>
          nodal_basis_function_double;
      for (Isize i = 0; i < VolumeElementTrait::kQuadratureNumber; i++) {
        this->quadrature_weight_double_(i) = quadrature.second[static_cast<Usize>(i)];
        for (Isize j = 0; j < VolumeElementTrait::kBasisFunctionNumber; j++) {
          nodal_basis_function_double(i, j) =
              nodal_basis_functions[static_cast<Usize>(i * VolumeElementTrait::kBasisFunctionNumber + j)];
          for (Isize k = 0; k < VolumeElementTrait::kDimension; k++) {
            this->nodal_gradient_basis_function_double_(k * VolumeElementTrait::kQuadratureNumber + i, j) =
                nodal_gradient_basis_functions[static_cast<Usize>(
                    (i * VolumeElementTrait::kBasisFunctionNumber + j) * 3 + k)];
          }
        }
      }
      this->nodal_basis_function_ = nodal_basis_function_double.template cast<Real>();
      this->nodal_gradient_basis_function_ = this->nodal_gradient_basis_function_double_.template cast<Real>();
      this->initializeSimplexReferenceOperators(nodal_basis_function_double);
    } else {
      for (Isize i = 0; i < VolumeElementTrait::kQuadratureNumber; i++) {
        for (Isize j = 0; j < VolumeElementTrait::kBasisFunctionNumber; j++) {
          this->nodal_basis_function_(i, j) = static_cast<Real>(
              nodal_basis_functions[static_cast<Usize>(i * VolumeElementTrait::kBasisFunctionNumber + j)]);
          for (Isize k = 0; k < VolumeElementTrait::kDimension; k++) {
            this->nodal_gradient_basis_function_(k * VolumeElementTrait::kQuadratureNumber + i, j) =
                static_cast<Real>(nodal_gradient_basis_functions[static_cast<Usize>(
                    (i * VolumeElementTrait::kBasisFunctionNumber + j) * 3 + k)]);
          }
        }
      }
    }
    this->nodal_least_squares_inverse_ =
        (this->nodal_basis_function_.transpose() * this->nodal_basis_function_).inverse();
    static_for<VolumeElementTrait::kAdjacencyNumber>([this]<Usize I>() {
      using FaceTrait =
          AdjacencyElementTrait<VolumeElementTrait::kPerAdjacencyType[I], VolumeElementTrait::kPolynomialOrder>;
      Eigen::Matrix<Real, VolumeElementTrait::kDimension, FaceTrait::kBasicNodeNumber> adjacency_basic_node_coordinate;
      for (Isize j = 0; j < FaceTrait::kBasicNodeNumber; j++) {
        adjacency_basic_node_coordinate.col(j) =
            this->lagrange_node_coordinate_.col(VolumeElementTrait::kPerAdjacencyNodeIndex[static_cast<Usize>(
                VolumeElementTrait::kAdjacencyNodeSequence[I] + j)]);
      }
      const std::vector<double> nodal_adjacency_basis_function{
          this->getVolumeElementPerAdjacencyBasisFunction<FaceTrait>(adjacency_basic_node_coordinate)};
      for (Isize a = 0; a < FaceTrait::kBasisFunctionNumber; a++) {
        const Isize n = VolumeElementTrait::kPerAdjacencyNodeIndex[static_cast<Usize>(
            VolumeElementTrait::kAdjacencyNodeSequence[I] + a)];
        for (Isize j = 0; j < FaceTrait::kQuadratureNumber; j++) {
          this->nodal_adjacency_basis_function_(VolumeElementTrait::kAdjacencyBasisValueSequence[I] +
                                                a * FaceTrait::kQuadratureNumber + j) =
              static_cast<Real>(
                  nodal_adjacency_basis_function[static_cast<Usize>(j * VolumeElementTrait::kBasisFunctionNumber + n)]);
        }
      }
    });
#endif  // __SYCL_DEVICE_ONLY__
  }
};

#ifdef SUBROSA_DG_GPU
// Non-tensor-product volume elements retain dense nodal and gradient basis tables for volume quadrature and residual
// evaluation kernels.
template <typename VolumeElementTrait>
struct DenseVolumeElementBasisFunctionDataDevice {
  Device::Matrix<Real, VolumeElementTrait::kQuadratureNumber, VolumeElementTrait::kBasisFunctionNumber>
      nodal_basis_function_;
  Device::Matrix<Real, VolumeElementTrait::kBasisFunctionNumber, VolumeElementTrait::kQuadratureNumber>
      nodal_basis_function_transpose_;
  Device::Matrix<Real, VolumeElementTrait::kDimension * VolumeElementTrait::kQuadratureNumber,
                 VolumeElementTrait::kBasisFunctionNumber>
      nodal_gradient_basis_function_;
  Device::Matrix<Real, VolumeElementTrait::kBasisFunctionNumber,
                 VolumeElementTrait::kDimension * VolumeElementTrait::kQuadratureNumber>
      nodal_gradient_basis_function_transpose_;

  void transferDenseBasisFunctionDataToDevice(
      const VolumeElementBasisFunction<VolumeElementTrait>& volume_element_basis_function) {
    Utils::transferToDevice(volume_element_basis_function.nodal_basis_function_, this->nodal_basis_function_);
    Utils::transferToDeviceTranspose(volume_element_basis_function.nodal_basis_function_,
                                     this->nodal_basis_function_transpose_);
    Utils::transferToDevice(volume_element_basis_function.nodal_gradient_basis_function_,
                            this->nodal_gradient_basis_function_);
    Utils::transferToDeviceTranspose(volume_element_basis_function.nodal_gradient_basis_function_,
                                     this->nodal_gradient_basis_function_transpose_);
  }
};

template <typename VolumeElementTrait>
struct VolumeElementBasisFunctionDataDevice : DenseVolumeElementBasisFunctionDataDevice<VolumeElementTrait> {
  void transferBasisFunctionDataToDevice(
      const VolumeElementBasisFunction<VolumeElementTrait>& volume_element_basis_function) {
    this->transferDenseBasisFunctionDataToDevice(volume_element_basis_function);
  }
};

// Simplex volume elements (Triangle/Tetrahedron) keep dense volume basis tables for volume quadrature and non-affine
// elements while adding compact reference quadrature weights, inverse mass, and gradient stiffness tables for affine
// elements.
template <typename VolumeElementTrait>
  requires IsSimplexElement<VolumeElementTrait>
struct VolumeElementBasisFunctionDataDevice<VolumeElementTrait>
    : DenseVolumeElementBasisFunctionDataDevice<VolumeElementTrait> {
  Real reference_quadrature_weight_sum_inverse_{1.0_r / VolumeElementTrait::kReferenceVolume};
  Device::Vector<Real, VolumeElementTrait::kQuadratureNumber> reference_quadrature_weight_;
  Device::Matrix<Real, VolumeElementTrait::kBasisFunctionNumber, VolumeElementTrait::kBasisFunctionNumber>
      reference_mass_matrix_inverse_;
  Device::Matrix<Real, VolumeElementTrait::kBasisFunctionNumber,
                 VolumeElementTrait::kDimension * VolumeElementTrait::kBasisFunctionNumber>
      reference_stiffness_matrix_;

  void transferBasisFunctionDataToDevice(
      const VolumeElementBasisFunction<VolumeElementTrait>& volume_element_basis_function) {
    this->transferDenseBasisFunctionDataToDevice(volume_element_basis_function);
    this->reference_quadrature_weight_sum_inverse_ =
        volume_element_basis_function.reference_quadrature_weight_sum_inverse_;
    const Eigen::Vector<Real, VolumeElementTrait::kQuadratureNumber> reference_quadrature_weight =
        volume_element_basis_function.quadrature_weight_double_.template cast<Real>();
    Utils::transferToDevice(reference_quadrature_weight, this->reference_quadrature_weight_);
    Utils::transferToDevice(volume_element_basis_function.reference_mass_matrix_inverse_,
                            this->reference_mass_matrix_inverse_);
    Utils::transferToDevice(volume_element_basis_function.reference_stiffness_matrix_,
                            this->reference_stiffness_matrix_);
  }
};

// Tensor-product volume elements (Quadrangle/Hexahedron) use compact 1D Lagrange and reference mass/stiffness/transform
// tables in sum-factorization, Affine/Recursive-Woodbury, and residual kernels, omitting all four dense volume tables.
template <typename VolumeElementTrait>
  requires IsTensorProductElement<VolumeElementTrait>
struct VolumeElementBasisFunctionDataDevice<VolumeElementTrait> {
  Device::Matrix<Real, VolumeElementTrait::kQuadratureNumber1d, VolumeElementTrait::kNodeNumber1d> basis_1d_;
  Device::Matrix<Real, VolumeElementTrait::kQuadratureNumber1d, VolumeElementTrait::kNodeNumber1d> gradient_basis_1d_;
  Device::Vector<Real, VolumeElementTrait::kQuadratureNumber1d> quadrature_weight_1d_;
  Device::Matrix<Real, VolumeElementTrait::kNodeNumber1d, VolumeElementTrait::kNodeNumber1d> mass_matrix_1d_;
  Device::Matrix<Real, VolumeElementTrait::kNodeNumber1d, VolumeElementTrait::kNodeNumber1d> mass_matrix_inverse_1d_;
  Device::Matrix<Real, VolumeElementTrait::kNodeNumber1d, VolumeElementTrait::kNodeNumber1d> stiffness_matrix_1d_;
  Device::Matrix<Real, VolumeElementTrait::kNodeNumber1d, VolumeElementTrait::kNodeNumber1d>
      recursive_woodbury_transform_1d_;

  void transferBasisFunctionDataToDevice(
      const VolumeElementBasisFunction<VolumeElementTrait>& volume_element_basis_function) {
    Utils::transferToDevice(volume_element_basis_function.basis_1d_, this->basis_1d_);
    Utils::transferToDevice(volume_element_basis_function.gradient_basis_1d_, this->gradient_basis_1d_);
    Utils::transferToDevice(volume_element_basis_function.quadrature_weight_1d_, this->quadrature_weight_1d_);
    Utils::transferToDevice(volume_element_basis_function.mass_matrix_1d_, this->mass_matrix_1d_);
    Utils::transferToDevice(volume_element_basis_function.mass_matrix_inverse_1d_, this->mass_matrix_inverse_1d_);
    Utils::transferToDevice(volume_element_basis_function.stiffness_matrix_1d_, this->stiffness_matrix_1d_);
    Utils::transferToDevice(volume_element_basis_function.recursive_woodbury_transform_1d_,
                            this->recursive_woodbury_transform_1d_);
  }
};

template <typename VolumeElementTrait>
struct VolumeElementBasisFunctionDevice : VolumeElementBasisFunctionDataDevice<VolumeElementTrait> {
  Device::Vector<Real, VolumeElementTrait::kAllAdjacencyBasisValueNumber> nodal_adjacency_basis_function_;

  void transferVolumeElementBasisFunctionToDevice(
      const VolumeElementBasisFunction<VolumeElementTrait>& volume_element_basis_function) {
    this->transferBasisFunctionDataToDevice(volume_element_basis_function);
    Utils::transferToDevice(volume_element_basis_function.nodal_adjacency_basis_function_,
                            this->nodal_adjacency_basis_function_);
  }
};
#endif  // SUBROSA_DG_GPU

template <typename AdjacencyElementTrait>
struct AdjacencyElementBasisFunction : ElementBasisFunction<AdjacencyElementTrait> {
  Eigen::Matrix<Real, AdjacencyElementTrait::kQuadratureNumber, AdjacencyElementTrait::kBasisFunctionNumber>
      nodal_basis_function_;
  Eigen::Matrix<Real, AdjacencyElementTrait::kDimension * AdjacencyElementTrait::kQuadratureNumber,
                AdjacencyElementTrait::kBasisFunctionNumber>
      nodal_gradient_basis_function_;
  Eigen::Matrix<Isize, AdjacencyElementTrait::kDimension, AdjacencyElementTrait::kBasisFunctionNumber>
      lagrange_tensor_index_;

  AdjacencyElementBasisFunction() {
#ifndef __SYCL_DEVICE_ONLY__
    if constexpr (AdjacencyElementTrait::kElementType == ElementEnum::Line ||
                  AdjacencyElementTrait::kElementType == ElementEnum::Quadrangle) {
      for (Isize i = 0; i < AdjacencyElementTrait::kBasisFunctionNumber; i++) {
        for (Isize j = 0; j < AdjacencyElementTrait::kDimension; j++) {
          const Real scaled = (this->lagrange_node_coordinate_(j, i) + 1.0_r) * 0.5_r *
                              static_cast<Real>(AdjacencyElementTrait::kPolynomialOrder);
          this->lagrange_tensor_index_(j, i) = static_cast<Isize>(std::llround(scaled));
        }
      }
    }
    const auto& [local_coordinate, _] =
        getGaussQuadrature<AdjacencyElementTrait::kElementType, AdjacencyElementTrait::kQuadratureOrder>();
    std::vector<double> nodal_basis_functions{
        getLagrangeBasisFunction<AdjacencyElementTrait::kElementType, AdjacencyElementTrait::kPolynomialOrder>(
            local_coordinate, false)};
    for (Isize i = 0; i < AdjacencyElementTrait::kQuadratureNumber; i++) {
      for (Isize j = 0; j < AdjacencyElementTrait::kBasisFunctionNumber; j++) {
        this->nodal_basis_function_(i, j) = static_cast<Real>(
            nodal_basis_functions[static_cast<Usize>(i * AdjacencyElementTrait::kBasisFunctionNumber + j)]);
      }
    }
    std::vector<double> gradient_basis_functions{
        getLagrangeBasisFunction<AdjacencyElementTrait::kElementType, AdjacencyElementTrait::kPolynomialOrder>(
            local_coordinate, true)};
    for (Isize i = 0; i < AdjacencyElementTrait::kQuadratureNumber; i++) {
      for (Isize j = 0; j < AdjacencyElementTrait::kBasisFunctionNumber; j++) {
        for (Isize k = 0; k < AdjacencyElementTrait::kDimension; k++) {
          this->nodal_gradient_basis_function_(k * AdjacencyElementTrait::kQuadratureNumber + i, j) =
              static_cast<Real>(gradient_basis_functions[static_cast<Usize>(
                  (i * AdjacencyElementTrait::kBasisFunctionNumber + j) * 3 + k)]);
        }
      }
    }
#endif  // __SYCL_DEVICE_ONLY__
  }
};

#ifdef SUBROSA_DG_GPU
template <typename AdjacencyElementTrait>
struct AdjacencyElementBasisFunctionDevice {
  Device::Matrix<Isize, AdjacencyElementTrait::kDimension, AdjacencyElementTrait::kBasisFunctionNumber>
      lagrange_tensor_index_;

  void transferAdjacencyElementBasisFunctionToDevice(
      [[maybe_unused]] const AdjacencyElementBasisFunction<AdjacencyElementTrait>& adjacency_element_basis_function) {
    if constexpr (AdjacencyElementTrait::kElementType == ElementEnum::Line ||
                  AdjacencyElementTrait::kElementType == ElementEnum::Quadrangle) {
      Utils::transferToDevice(adjacency_element_basis_function.lagrange_tensor_index_, this->lagrange_tensor_index_);
    }
  }
};
#endif  // SUBROSA_DG_GPU

}  // namespace SubrosaDG

#endif  // SUBROSA_DG_BASIS_FUNCTION_CPP_

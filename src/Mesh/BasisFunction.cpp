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
#include <cassert>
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
  if constexpr (ElementType == ElementEnum::Line || ElementType == ElementEnum::Quadrangle ||
                ElementType == ElementEnum::Hexahedron) {
    constexpr int kDimension{getElementDimension<ElementType>()};
    constexpr int kNodeNumber1d{Lagrange<PolynomialOrder, double>::kNodeNumber};
    constexpr int kNodeNumber{getElementNodeNumber<ElementType, PolynomialOrder>()};
    constexpr std::array<int, kNodeNumber> kTensorToGmsh{
        getElementTensorToGmshNodeIndex<ElementType, PolynomialOrder>()};
    std::vector<double> local_node_coord(static_cast<Usize>(kNodeNumber * kDimension), 0.0);
    if constexpr (ElementType == ElementEnum::Line) {
      for (int i = 0; i < kNodeNumber1d; i++) {
        const Usize gmsh_node = static_cast<Usize>(kTensorToGmsh[static_cast<Usize>(i)]);
        local_node_coord[gmsh_node] = Lagrange<PolynomialOrder, double>::kNodes[static_cast<Usize>(i)];
      }
    } else if constexpr (ElementType == ElementEnum::Quadrangle) {
      for (int j = 0; j < kNodeNumber1d; j++) {
        for (int i = 0; i < kNodeNumber1d; i++) {
          const Usize tensor_node = static_cast<Usize>(i + kNodeNumber1d * j);
          const Usize gmsh_node = static_cast<Usize>(kTensorToGmsh[tensor_node]);
          local_node_coord[gmsh_node * 2] = Lagrange<PolynomialOrder, double>::kNodes[static_cast<Usize>(i)];
          local_node_coord[gmsh_node * 2 + 1] = Lagrange<PolynomialOrder, double>::kNodes[static_cast<Usize>(j)];
        }
      }
    } else if constexpr (ElementType == ElementEnum::Hexahedron) {
      for (int k = 0; k < kNodeNumber1d; k++) {
        for (int j = 0; j < kNodeNumber1d; j++) {
          for (int i = 0; i < kNodeNumber1d; i++) {
            const Usize tensor_node = static_cast<Usize>(i + kNodeNumber1d * (j + kNodeNumber1d * k));
            const Usize gmsh_node = static_cast<Usize>(kTensorToGmsh[tensor_node]);
            local_node_coord[gmsh_node * 3] = Lagrange<PolynomialOrder, double>::kNodes[static_cast<Usize>(i)];
            local_node_coord[gmsh_node * 3 + 1] = Lagrange<PolynomialOrder, double>::kNodes[static_cast<Usize>(j)];
            local_node_coord[gmsh_node * 3 + 2] = Lagrange<PolynomialOrder, double>::kNodes[static_cast<Usize>(k)];
          }
        }
      }
    } else {
      static_assert(false, "Unsupported tensor-product ElementEnum.");
    }
    return local_node_coord;
  } else if constexpr (ElementType == ElementEnum::Prism) {
    constexpr int kNodeNumberTri{getElementNodeNumber<ElementEnum::Triangle, PolynomialOrder>()};
    constexpr int kNodeNumber{getElementNodeNumber<ElementEnum::Prism, PolynomialOrder>()};
    constexpr std::array<int, kNodeNumber> kTensorToGmsh{
        getElementTensorToGmshNodeIndex<ElementEnum::Prism, PolynomialOrder>()};
    const std::vector<double> tri_points{getLagrangePoints<ElementEnum::Triangle, PolynomialOrder>()};
    std::vector<double> local_node_coord(static_cast<Usize>(kNodeNumber * 3), 0.0);
    for (int k = 0; k < Lagrange<PolynomialOrder, double>::kNodeNumber; k++) {
      const double zeta = Lagrange<PolynomialOrder, double>::kNodes[static_cast<Usize>(k)];
      for (int tri_node = 0; tri_node < kNodeNumberTri; tri_node++) {
        const Usize tensor_node = static_cast<Usize>(tri_node + kNodeNumberTri * k);
        const Usize gmsh_node = static_cast<Usize>(kTensorToGmsh[tensor_node]);
        local_node_coord[gmsh_node * 3U] = tri_points[static_cast<Usize>(tri_node * 2)];
        local_node_coord[gmsh_node * 3U + 1U] = tri_points[static_cast<Usize>(tri_node * 2 + 1)];
        local_node_coord[gmsh_node * 3U + 2U] = zeta;
      }
    }
    return local_node_coord;
  } else {
    constexpr int kElementGmshTypeNumber{getElementGmshTypeNumber<ElementType, PolynomialOrder>()};
    std::string element_name;
    int dim;
    int order;
    int num_nodes;
    std::vector<double> local_node_coord;
    int num_primary_nodes;
    gmsh::model::mesh::getElementProperties(kElementGmshTypeNumber, element_name, dim, order, num_nodes,
                                            local_node_coord, num_primary_nodes);
    return local_node_coord;
  }
}

template <ElementEnum ElementType, int PolynomialOrder>
std::vector<double> getLagrangeBasisFunction(const std::vector<double>& local_coordinate, const bool is_gradient) {
  if constexpr (ElementType == ElementEnum::Line || ElementType == ElementEnum::Quadrangle ||
                ElementType == ElementEnum::Hexahedron) {
    constexpr int kNodeNumber1d{Lagrange<PolynomialOrder, double>::kNodeNumber};
    constexpr int kBasisFunctionNumber{getElementBasisFunctionNumber<ElementType, PolynomialOrder>()};
    constexpr std::array<int, kBasisFunctionNumber> kTensorToGmsh{
        getElementTensorToGmshNodeIndex<ElementType, PolynomialOrder>()};
    const Usize point_number = static_cast<Usize>(local_coordinate.size() / 3);
    const Usize component_number = is_gradient ? 3U : 1U;
    std::vector<double> basis_functions(point_number * static_cast<Usize>(kBasisFunctionNumber) * component_number,
                                        0.0);
    std::array<double, kNodeNumber1d> basis_xi{};
    std::array<double, kNodeNumber1d> derivative_xi{};
    if constexpr (ElementType == ElementEnum::Line) {
      for (Usize point_index = 0; point_index < point_number; point_index++) {
        const double xi = local_coordinate[point_index * 3];
        if (is_gradient) {
          Lagrange<PolynomialOrder, double>::valueAndDerivative(xi, basis_xi, derivative_xi);
          for (int i = 0; i < kNodeNumber1d; i++) {
            const Usize gmsh_node = static_cast<Usize>(kTensorToGmsh[static_cast<Usize>(i)]);
            basis_functions[(point_index * static_cast<Usize>(kBasisFunctionNumber) + gmsh_node) * 3] =
                derivative_xi[static_cast<Usize>(i)];
          }
        } else {
          Lagrange<PolynomialOrder, double>::value(xi, basis_xi);
          for (int i = 0; i < kNodeNumber1d; i++) {
            const Usize gmsh_node = static_cast<Usize>(kTensorToGmsh[static_cast<Usize>(i)]);
            basis_functions[point_index * static_cast<Usize>(kBasisFunctionNumber) + gmsh_node] =
                basis_xi[static_cast<Usize>(i)];
          }
        }
      }
    } else if constexpr (ElementType == ElementEnum::Quadrangle) {
      std::array<double, kNodeNumber1d> basis_eta{};
      std::array<double, kNodeNumber1d> derivative_eta{};
      for (Usize point_index = 0; point_index < point_number; point_index++) {
        const double xi = local_coordinate[point_index * 3];
        const double eta = local_coordinate[point_index * 3 + 1];
        if (is_gradient) {
          Lagrange<PolynomialOrder, double>::valueAndDerivative(xi, basis_xi, derivative_xi);
          Lagrange<PolynomialOrder, double>::valueAndDerivative(eta, basis_eta, derivative_eta);
          for (int j = 0; j < kNodeNumber1d; j++) {
            for (int i = 0; i < kNodeNumber1d; i++) {
              const Usize tensor_node = static_cast<Usize>(i + kNodeNumber1d * j);
              const Usize gmsh_node = static_cast<Usize>(kTensorToGmsh[tensor_node]);
              const Usize output_offset = (point_index * static_cast<Usize>(kBasisFunctionNumber) + gmsh_node) * 3;
              basis_functions[output_offset] = derivative_xi[static_cast<Usize>(i)] * basis_eta[static_cast<Usize>(j)];
              basis_functions[output_offset + 1] =
                  basis_xi[static_cast<Usize>(i)] * derivative_eta[static_cast<Usize>(j)];
            }
          }
        } else {
          Lagrange<PolynomialOrder, double>::value(xi, basis_xi);
          Lagrange<PolynomialOrder, double>::value(eta, basis_eta);
          for (int j = 0; j < kNodeNumber1d; j++) {
            for (int i = 0; i < kNodeNumber1d; i++) {
              const Usize tensor_node = static_cast<Usize>(i + kNodeNumber1d * j);
              const Usize gmsh_node = static_cast<Usize>(kTensorToGmsh[tensor_node]);
              basis_functions[point_index * static_cast<Usize>(kBasisFunctionNumber) + gmsh_node] =
                  basis_xi[static_cast<Usize>(i)] * basis_eta[static_cast<Usize>(j)];
            }
          }
        }
      }
    } else if constexpr (ElementType == ElementEnum::Hexahedron) {
      std::array<double, kNodeNumber1d> basis_eta{};
      std::array<double, kNodeNumber1d> derivative_eta{};
      std::array<double, kNodeNumber1d> basis_zeta{};
      std::array<double, kNodeNumber1d> derivative_zeta{};
      for (Usize point_index = 0; point_index < point_number; point_index++) {
        const double xi = local_coordinate[point_index * 3];
        const double eta = local_coordinate[point_index * 3 + 1];
        const double zeta = local_coordinate[point_index * 3 + 2];
        if (is_gradient) {
          Lagrange<PolynomialOrder, double>::valueAndDerivative(xi, basis_xi, derivative_xi);
          Lagrange<PolynomialOrder, double>::valueAndDerivative(eta, basis_eta, derivative_eta);
          Lagrange<PolynomialOrder, double>::valueAndDerivative(zeta, basis_zeta, derivative_zeta);
          for (int k = 0; k < kNodeNumber1d; k++) {
            for (int j = 0; j < kNodeNumber1d; j++) {
              const double eta_zeta = basis_eta[static_cast<Usize>(j)] * basis_zeta[static_cast<Usize>(k)];
              const double derivative_eta_zeta =
                  derivative_eta[static_cast<Usize>(j)] * basis_zeta[static_cast<Usize>(k)];
              const double eta_derivative_zeta =
                  basis_eta[static_cast<Usize>(j)] * derivative_zeta[static_cast<Usize>(k)];
              for (int i = 0; i < kNodeNumber1d; i++) {
                const Usize tensor_node = static_cast<Usize>(i + kNodeNumber1d * (j + kNodeNumber1d * k));
                const Usize gmsh_node = static_cast<Usize>(kTensorToGmsh[tensor_node]);
                const Usize output_offset = (point_index * static_cast<Usize>(kBasisFunctionNumber) + gmsh_node) * 3;
                basis_functions[output_offset] = derivative_xi[static_cast<Usize>(i)] * eta_zeta;
                basis_functions[output_offset + 1] = basis_xi[static_cast<Usize>(i)] * derivative_eta_zeta;
                basis_functions[output_offset + 2] = basis_xi[static_cast<Usize>(i)] * eta_derivative_zeta;
              }
            }
          }
        } else {
          Lagrange<PolynomialOrder, double>::value(xi, basis_xi);
          Lagrange<PolynomialOrder, double>::value(eta, basis_eta);
          Lagrange<PolynomialOrder, double>::value(zeta, basis_zeta);
          for (int k = 0; k < kNodeNumber1d; k++) {
            for (int j = 0; j < kNodeNumber1d; j++) {
              const double eta_zeta = basis_eta[static_cast<Usize>(j)] * basis_zeta[static_cast<Usize>(k)];
              for (int i = 0; i < kNodeNumber1d; i++) {
                const Usize tensor_node = static_cast<Usize>(i + kNodeNumber1d * (j + kNodeNumber1d * k));
                const Usize gmsh_node = static_cast<Usize>(kTensorToGmsh[tensor_node]);
                basis_functions[point_index * static_cast<Usize>(kBasisFunctionNumber) + gmsh_node] =
                    basis_xi[static_cast<Usize>(i)] * eta_zeta;
              }
            }
          }
        }
      }
    } else {
      static_assert(false, "Unsupported tensor-product ElementEnum.");
    }
    return basis_functions;
  } else if constexpr (ElementType == ElementEnum::Prism) {
    constexpr int kNodeNumberTri{getElementNodeNumber<ElementEnum::Triangle, PolynomialOrder>()};
    constexpr int kBasisFunctionNumber{getElementBasisFunctionNumber<ElementEnum::Prism, PolynomialOrder>()};
    constexpr std::array<int, kBasisFunctionNumber> kTensorToGmsh{
        getElementTensorToGmshNodeIndex<ElementEnum::Prism, PolynomialOrder>()};
    const Usize point_number = static_cast<Usize>(local_coordinate.size() / 3);
    const Usize component_number = is_gradient ? 3U : 1U;
    std::vector<double> tri_coordinate(point_number * 3U, 0.0);
    for (Usize point_index = 0; point_index < point_number; point_index++) {
      tri_coordinate[point_index * 3U] = local_coordinate[point_index * 3U];
      tri_coordinate[point_index * 3U + 1U] = local_coordinate[point_index * 3U + 1U];
    }
    const std::vector<double> tri_basis{
        getLagrangeBasisFunction<ElementEnum::Triangle, PolynomialOrder>(tri_coordinate, false)};
    std::vector<double> tri_gradient;
    if (is_gradient) {
      tri_gradient = getLagrangeBasisFunction<ElementEnum::Triangle, PolynomialOrder>(tri_coordinate, true);
    }
    std::vector<double> basis_functions(point_number * static_cast<Usize>(kBasisFunctionNumber) * component_number,
                                        0.0);
    std::array<double, Lagrange<PolynomialOrder, double>::kNodeNumber> basis_zeta{};
    std::array<double, Lagrange<PolynomialOrder, double>::kNodeNumber> derivative_zeta{};
    for (Usize point_index = 0; point_index < point_number; point_index++) {
      const double zeta = local_coordinate[point_index * 3U + 2U];
      if (is_gradient) {
        Lagrange<PolynomialOrder, double>::valueAndDerivative(zeta, basis_zeta, derivative_zeta);
        for (int k = 0; k < Lagrange<PolynomialOrder, double>::kNodeNumber; k++) {
          const double basis_zeta_value = basis_zeta[static_cast<Usize>(k)];
          const double derivative_zeta_value = derivative_zeta[static_cast<Usize>(k)];
          for (int tri_node = 0; tri_node < kNodeNumberTri; tri_node++) {
            const Usize tensor_node = static_cast<Usize>(tri_node + kNodeNumberTri * k);
            const Usize gmsh_node = static_cast<Usize>(kTensorToGmsh[tensor_node]);
            const Usize output_offset = (point_index * static_cast<Usize>(kBasisFunctionNumber) + gmsh_node) * 3U;
            const Usize tri_offset = point_index * static_cast<Usize>(kNodeNumberTri) + static_cast<Usize>(tri_node);
            basis_functions[output_offset] = tri_gradient[tri_offset * 3U] * basis_zeta_value;
            basis_functions[output_offset + 1U] = tri_gradient[tri_offset * 3U + 1U] * basis_zeta_value;
            basis_functions[output_offset + 2U] = tri_basis[tri_offset] * derivative_zeta_value;
          }
        }
      } else {
        Lagrange<PolynomialOrder, double>::value(zeta, basis_zeta);
        for (int k = 0; k < Lagrange<PolynomialOrder, double>::kNodeNumber; k++) {
          const double basis_zeta_value = basis_zeta[static_cast<Usize>(k)];
          for (int tri_node = 0; tri_node < kNodeNumberTri; tri_node++) {
            const Usize tensor_node = static_cast<Usize>(tri_node + kNodeNumberTri * k);
            const Usize gmsh_node = static_cast<Usize>(kTensorToGmsh[tensor_node]);
            const Usize tri_offset = point_index * static_cast<Usize>(kNodeNumberTri) + static_cast<Usize>(tri_node);
            basis_functions[point_index * static_cast<Usize>(kBasisFunctionNumber) + gmsh_node] =
                tri_basis[tri_offset] * basis_zeta_value;
          }
        }
      }
    }
    return basis_functions;
  } else {
    constexpr int kElementGmshTypeNumber{getElementGmshTypeNumber<ElementType, PolynomialOrder>()};
    int num_components;
    std::vector<double> basis_functions;
    int num_orientations;
    gmsh::model::mesh::getBasisFunctions(kElementGmshTypeNumber, local_coordinate,
                                         std::format("{}Lagrange{}", is_gradient ? "Grad" : "", PolynomialOrder),
                                         num_components, basis_functions, num_orientations);
    return basis_functions;
  }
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
  requires IsFactorizedElement<VolumeElementTrait>
struct VolumeElement1dBasisFunctionData {
  Eigen::Matrix<Real, VolumeElementTrait::kQuadratureNumber1d, VolumeElementTrait::kNodeNumber1d> basis_1d_;
  Eigen::Matrix<Real, VolumeElementTrait::kQuadratureNumber1d, VolumeElementTrait::kNodeNumber1d> gradient_basis_1d_;
  Eigen::Vector<Real, VolumeElementTrait::kQuadratureNumber1d> quadrature_weight_1d_;
  Eigen::Matrix<Real, VolumeElementTrait::kNodeNumber1d, VolumeElementTrait::kNodeNumber1d> mass_matrix_1d_;
  Eigen::Matrix<Real, VolumeElementTrait::kNodeNumber1d, VolumeElementTrait::kNodeNumber1d> mass_matrix_inverse_1d_;
  Eigen::Matrix<Real, VolumeElementTrait::kNodeNumber1d, VolumeElementTrait::kNodeNumber1d> stiffness_matrix_1d_;
  // Retained in double precision so FP32 builds still run affine geometry/GCL and Recursive Woodbury preprocessing in
  // FP64.
  Eigen::Matrix<double, VolumeElementTrait::kQuadratureNumber1d, VolumeElementTrait::kNodeNumber1d> basis_1d_double_;
  Eigen::Matrix<double, VolumeElementTrait::kQuadratureNumber1d, VolumeElementTrait::kNodeNumber1d>
      gradient_basis_1d_double_;
  Eigen::Vector<double, VolumeElementTrait::kQuadratureNumber1d> quadrature_weight_1d_double_;

  void initialize1dBasisFunctionData() {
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
    MassOperator<VolumeElementTrait>::computeReference1dMassAndStiffness(
        this->basis_1d_double_, this->gradient_basis_1d_double_, this->quadrature_weight_1d_double_,
        mass_matrix_1d_double, mass_matrix_inverse_1d_double, stiffness_matrix_1d_double);
    this->mass_matrix_1d_ = mass_matrix_1d_double.template cast<Real>();
    this->mass_matrix_inverse_1d_ = mass_matrix_inverse_1d_double.template cast<Real>();
    this->stiffness_matrix_1d_ = stiffness_matrix_1d_double.template cast<Real>();
#endif  // __SYCL_DEVICE_ONLY__
  }
};

template <typename VolumeElementTrait>
  requires IsTensorProductElement<VolumeElementTrait>
struct VolumeElementBasisFunctionData<VolumeElementTrait> : VolumeElement1dBasisFunctionData<VolumeElementTrait> {
  Eigen::Matrix<Real, VolumeElementTrait::kNodeNumber1d, VolumeElementTrait::kNodeNumber1d>
      recursive_woodbury_transform_1d_;
  Eigen::Matrix<double, VolumeElementTrait::kNodeNumber1d, VolumeElementTrait::kNodeNumber1d>
      recursive_woodbury_transform_1d_double_;
  Eigen::Vector<int, VolumeElementTrait::kNodeNumber1d> recursive_woodbury_keep_quadrature_index_;
  Eigen::Vector<double, VolumeElementTrait::kNodeNumber1d> recursive_woodbury_extra_interpolation_weight_;

  void initializeBasisFunctionData() {
#ifndef __SYCL_DEVICE_ONLY__
    this->initialize1dBasisFunctionData();
    MassOperator<VolumeElementTrait>::computeReference1dRecursiveWoodburyTransform(
        this->basis_1d_double_, this->recursive_woodbury_keep_quadrature_index_,
        this->recursive_woodbury_extra_interpolation_weight_, this->recursive_woodbury_transform_1d_double_);
    this->recursive_woodbury_transform_1d_ = this->recursive_woodbury_transform_1d_double_.template cast<Real>();
#endif  // __SYCL_DEVICE_ONLY__
  }
};

template <typename VolumeElementTrait>
  requires IsSemiTensorProductElement<VolumeElementTrait>
struct VolumeElementBasisFunctionData<VolumeElementTrait> : VolumeElement1dBasisFunctionData<VolumeElementTrait> {
  Eigen::Matrix<Real, VolumeElementTrait::kQuadratureNumberTri, VolumeElementTrait::kNodeNumberTri> basis_tri_;
  Eigen::Matrix<Real, VolumeElementTrait::kQuadratureNumberTri, VolumeElementTrait::kNodeNumberTri>
      gradient_basis_tri_u_;
  Eigen::Matrix<Real, VolumeElementTrait::kQuadratureNumberTri, VolumeElementTrait::kNodeNumberTri>
      gradient_basis_tri_v_;
  Eigen::Vector<Real, VolumeElementTrait::kQuadratureNumberTri> quadrature_weight_tri_;
  Eigen::Matrix<Real, VolumeElementTrait::kNodeNumberTri, VolumeElementTrait::kNodeNumberTri> mass_matrix_tri_;
  Eigen::Matrix<Real, VolumeElementTrait::kNodeNumberTri, VolumeElementTrait::kNodeNumberTri> mass_matrix_inverse_tri_;
  Eigen::Matrix<Real, VolumeElementTrait::kNodeNumberTri, VolumeElementTrait::kNodeNumberTri> stiffness_matrix_tri_u_;
  Eigen::Matrix<Real, VolumeElementTrait::kNodeNumberTri, VolumeElementTrait::kNodeNumberTri> stiffness_matrix_tri_v_;
  Eigen::Matrix<double, VolumeElementTrait::kQuadratureNumberTri, VolumeElementTrait::kNodeNumberTri> basis_tri_double_;
  Eigen::Matrix<double, VolumeElementTrait::kQuadratureNumberTri, VolumeElementTrait::kNodeNumberTri>
      gradient_basis_tri_u_double_;
  Eigen::Matrix<double, VolumeElementTrait::kQuadratureNumberTri, VolumeElementTrait::kNodeNumberTri>
      gradient_basis_tri_v_double_;
  Eigen::Vector<double, VolumeElementTrait::kQuadratureNumberTri> quadrature_weight_tri_double_;

  void initializeBasisFunctionData() {
#ifndef __SYCL_DEVICE_ONLY__
    this->initialize1dBasisFunctionData();
    const auto [tri_coordinate, tri_weights] =
        getGaussQuadrature<ElementEnum::Triangle, VolumeElementTrait::kQuadratureOrder>();
    const std::vector<double> tri_basis_values{
        getLagrangeBasisFunction<ElementEnum::Triangle, VolumeElementTrait::kPolynomialOrder>(tri_coordinate, false)};
    const std::vector<double> tri_gradient_values{
        getLagrangeBasisFunction<ElementEnum::Triangle, VolumeElementTrait::kPolynomialOrder>(tri_coordinate, true)};
    for (Isize quadrature_index = 0; quadrature_index < VolumeElementTrait::kQuadratureNumberTri; quadrature_index++) {
      this->quadrature_weight_tri_double_(quadrature_index) = tri_weights[static_cast<Usize>(quadrature_index)];
      this->quadrature_weight_tri_(quadrature_index) =
          static_cast<Real>(tri_weights[static_cast<Usize>(quadrature_index)]);
      for (Isize node_index = 0; node_index < VolumeElementTrait::kNodeNumberTri; node_index++) {
        const Usize flat_index = static_cast<Usize>(quadrature_index * VolumeElementTrait::kNodeNumberTri + node_index);
        this->basis_tri_double_(quadrature_index, node_index) = tri_basis_values[flat_index];
        this->gradient_basis_tri_u_double_(quadrature_index, node_index) = tri_gradient_values[flat_index * 3U];
        this->gradient_basis_tri_v_double_(quadrature_index, node_index) = tri_gradient_values[flat_index * 3U + 1U];
        this->basis_tri_(quadrature_index, node_index) = static_cast<Real>(tri_basis_values[flat_index]);
        this->gradient_basis_tri_u_(quadrature_index, node_index) =
            static_cast<Real>(tri_gradient_values[flat_index * 3U]);
        this->gradient_basis_tri_v_(quadrature_index, node_index) =
            static_cast<Real>(tri_gradient_values[flat_index * 3U + 1U]);
      }
    }
    Eigen::Matrix<double, VolumeElementTrait::kNodeNumberTri, VolumeElementTrait::kNodeNumberTri>
        mass_matrix_tri_double;
    Eigen::Matrix<double, VolumeElementTrait::kNodeNumberTri, VolumeElementTrait::kNodeNumberTri>
        mass_matrix_inverse_tri_double;
    Eigen::Matrix<double, VolumeElementTrait::kNodeNumberTri, VolumeElementTrait::kNodeNumberTri>
        stiffness_matrix_tri_u_double;
    Eigen::Matrix<double, VolumeElementTrait::kNodeNumberTri, VolumeElementTrait::kNodeNumberTri>
        stiffness_matrix_tri_v_double;
    MassOperator<VolumeElementTrait>::computeReferenceTriOperators(
        this->basis_tri_double_, this->gradient_basis_tri_u_double_, this->gradient_basis_tri_v_double_,
        this->quadrature_weight_tri_double_, mass_matrix_tri_double, mass_matrix_inverse_tri_double,
        stiffness_matrix_tri_u_double, stiffness_matrix_tri_v_double);
    this->mass_matrix_tri_ = mass_matrix_tri_double.template cast<Real>();
    this->mass_matrix_inverse_tri_ = mass_matrix_inverse_tri_double.template cast<Real>();
    this->stiffness_matrix_tri_u_ = stiffness_matrix_tri_u_double.template cast<Real>();
    this->stiffness_matrix_tri_v_ = stiffness_matrix_tri_v_double.template cast<Real>();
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
      const Eigen::Matrix<double, VolumeElementTrait::kDimension, AdjacencyElementTrait::kBasicNodeNumber>&
          adjacency_basic_node_coordinate) {
    const std::pair<std::vector<double>, std::vector<double>> face_quadrature =
        getGaussQuadrature<AdjacencyElementTrait::kElementType, AdjacencyElementTrait::kQuadratureOrder>();
    const std::vector<double> basis_functions{
        getLagrangeBasisFunction<AdjacencyElementTrait::kElementType, 1>(face_quadrature.first, false)};
    constexpr int kAdjacencyElementP1BasisFunctionNumber =
        getElementBasisFunctionNumber<AdjacencyElementTrait::kElementType, 1>();
    Eigen::Matrix<double, AdjacencyElementTrait::kQuadratureNumber, kAdjacencyElementP1BasisFunctionNumber>
        adjacency_basis_function_value;
    for (Isize i = 0; i < AdjacencyElementTrait::kQuadratureNumber; i++) {
      for (Isize j = 0; j < kAdjacencyElementP1BasisFunctionNumber; j++) {
        adjacency_basis_function_value(i, j) =
            basis_functions[static_cast<Usize>(i * kAdjacencyElementP1BasisFunctionNumber + j)];
      }
    }
    Eigen::Matrix<double, 3, AdjacencyElementTrait::kQuadratureNumber> volume_local_coordinate{
        Eigen::Matrix<double, 3, AdjacencyElementTrait::kQuadratureNumber>::Zero()};
    volume_local_coordinate(Eigen::seqN(Eigen::fix<0>, Eigen::fix<VolumeElementTrait::kDimension>),
                            Eigen::placeholders::all) =
        adjacency_basic_node_coordinate * adjacency_basis_function_value.transpose();
    return getLagrangeBasisFunction<VolumeElementTrait::kElementType, VolumeElementTrait::kPolynomialOrder>(
        {volume_local_coordinate.data(), volume_local_coordinate.data() + volume_local_coordinate.size()}, false);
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
    Eigen::Matrix<double, VolumeElementTrait::kQuadratureNumber, VolumeElementTrait::kBasisFunctionNumber>
        nodal_basis_function_double;
    for (Isize i = 0; i < VolumeElementTrait::kQuadratureNumber; i++) {
      for (Isize j = 0; j < VolumeElementTrait::kBasisFunctionNumber; j++) {
        nodal_basis_function_double(i, j) =
            nodal_basis_functions[static_cast<Usize>(i * VolumeElementTrait::kBasisFunctionNumber + j)];
      }
    }
    this->nodal_basis_function_ = nodal_basis_function_double.template cast<Real>();
    if constexpr (IsSimplexElement<VolumeElementTrait>) {
      for (Isize i = 0; i < VolumeElementTrait::kQuadratureNumber; i++) {
        this->quadrature_weight_double_(i) = quadrature.second[static_cast<Usize>(i)];
        for (Isize j = 0; j < VolumeElementTrait::kBasisFunctionNumber; j++) {
          for (Isize k = 0; k < VolumeElementTrait::kDimension; k++) {
            this->nodal_gradient_basis_function_double_(k * VolumeElementTrait::kQuadratureNumber + i, j) =
                nodal_gradient_basis_functions[static_cast<Usize>(
                    (i * VolumeElementTrait::kBasisFunctionNumber + j) * 3 + k)];
          }
        }
      }
      this->nodal_gradient_basis_function_ = this->nodal_gradient_basis_function_double_.template cast<Real>();
      this->initializeSimplexReferenceOperators(nodal_basis_function_double);
    } else {
      for (Isize i = 0; i < VolumeElementTrait::kQuadratureNumber; i++) {
        for (Isize j = 0; j < VolumeElementTrait::kBasisFunctionNumber; j++) {
          for (Isize k = 0; k < VolumeElementTrait::kDimension; k++) {
            this->nodal_gradient_basis_function_(k * VolumeElementTrait::kQuadratureNumber + i, j) =
                static_cast<Real>(nodal_gradient_basis_functions[static_cast<Usize>(
                    (i * VolumeElementTrait::kBasisFunctionNumber + j) * 3 + k)]);
          }
        }
      }
    }
    this->nodal_least_squares_inverse_ =
        (nodal_basis_function_double.transpose() * nodal_basis_function_double).inverse().template cast<Real>();
    static_for<VolumeElementTrait::kAdjacencyNumber>([this]<Usize I>() {
      using FaceTrait =
          AdjacencyElementTrait<VolumeElementTrait::kPerAdjacencyType[I], VolumeElementTrait::kPolynomialOrder>;
      if constexpr (FaceTrait::kElementType == ElementEnum::Point) {
        this->nodal_adjacency_basis_function_(VolumeElementTrait::kAdjacencyBasisValueSequence[I]) = 1.0_r;
      } else if constexpr (FaceTrait::kElementType == ElementEnum::Line ||
                           FaceTrait::kElementType == ElementEnum::Quadrangle) {
        // The restriction of the volume Lagrange basis onto a Line or Quadrangle face equals the face's own Lagrange
        // basis in Gmsh's canonical face node order (matching kPerAdjacencyNodeIndex).
        const std::pair<std::vector<double>, std::vector<double>> face_quadrature =
            getGaussQuadrature<FaceTrait::kElementType, FaceTrait::kQuadratureOrder>();
        const std::vector<double> face_basis_functions{
            getLagrangeBasisFunction<FaceTrait::kElementType, VolumeElementTrait::kPolynomialOrder>(
                face_quadrature.first, false)};
        for (Isize a = 0; a < FaceTrait::kBasisFunctionNumber; a++) {
          for (Isize j = 0; j < FaceTrait::kQuadratureNumber; j++) {
            this->nodal_adjacency_basis_function_(VolumeElementTrait::kAdjacencyBasisValueSequence[I] +
                                                  a * FaceTrait::kQuadratureNumber + j) =
                static_cast<Real>(face_basis_functions[static_cast<Usize>(j * FaceTrait::kBasisFunctionNumber + a)]);
          }
        }
      } else {
        Eigen::Matrix<double, VolumeElementTrait::kDimension, FaceTrait::kBasicNodeNumber>
            adjacency_basic_node_coordinate;
        for (Isize j = 0; j < FaceTrait::kBasicNodeNumber; j++) {
          adjacency_basic_node_coordinate.col(j) =
              this->lagrange_node_coordinate_
                  .col(VolumeElementTrait::kPerAdjacencyNodeIndex[static_cast<Usize>(
                      VolumeElementTrait::kAdjacencyNodeSequence[I] + j)])
                  .template cast<double>();
        }
        const std::vector<double> nodal_adjacency_basis_function{
            this->getVolumeElementPerAdjacencyBasisFunction<FaceTrait>(adjacency_basic_node_coordinate)};
        for (Isize a = 0; a < FaceTrait::kBasisFunctionNumber; a++) {
          const Isize n = VolumeElementTrait::kPerAdjacencyNodeIndex[static_cast<Usize>(
              VolumeElementTrait::kAdjacencyNodeSequence[I] + a)];
          for (Isize j = 0; j < FaceTrait::kQuadratureNumber; j++) {
            this->nodal_adjacency_basis_function_(VolumeElementTrait::kAdjacencyBasisValueSequence[I] +
                                                  a * FaceTrait::kQuadratureNumber + j) =
                static_cast<Real>(nodal_adjacency_basis_function[static_cast<Usize>(
                    j * VolumeElementTrait::kBasisFunctionNumber + n)]);
          }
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

// Shared 1D Lagrange and reference mass/stiffness tables on the device for factorized (tensor and semi-tensor)
// volume elements, omitting all four dense volume tables on the device.
template <typename VolumeElementTrait>
  requires IsFactorizedElement<VolumeElementTrait>
struct VolumeElement1dBasisFunctionDataDevice {
  Device::Matrix<Real, VolumeElementTrait::kQuadratureNumber1d, VolumeElementTrait::kNodeNumber1d> basis_1d_;
  Device::Matrix<Real, VolumeElementTrait::kQuadratureNumber1d, VolumeElementTrait::kNodeNumber1d> gradient_basis_1d_;
  Device::Vector<Real, VolumeElementTrait::kQuadratureNumber1d> quadrature_weight_1d_;
  Device::Matrix<Real, VolumeElementTrait::kNodeNumber1d, VolumeElementTrait::kNodeNumber1d> mass_matrix_1d_;
  Device::Matrix<Real, VolumeElementTrait::kNodeNumber1d, VolumeElementTrait::kNodeNumber1d> mass_matrix_inverse_1d_;
  Device::Matrix<Real, VolumeElementTrait::kNodeNumber1d, VolumeElementTrait::kNodeNumber1d> stiffness_matrix_1d_;

  void transfer1dBasisFunctionDataToDevice(
      const VolumeElementBasisFunction<VolumeElementTrait>& volume_element_basis_function) {
    Utils::transferToDevice(volume_element_basis_function.basis_1d_, this->basis_1d_);
    Utils::transferToDevice(volume_element_basis_function.gradient_basis_1d_, this->gradient_basis_1d_);
    Utils::transferToDevice(volume_element_basis_function.quadrature_weight_1d_, this->quadrature_weight_1d_);
    Utils::transferToDevice(volume_element_basis_function.mass_matrix_1d_, this->mass_matrix_1d_);
    Utils::transferToDevice(volume_element_basis_function.mass_matrix_inverse_1d_, this->mass_matrix_inverse_1d_);
    Utils::transferToDevice(volume_element_basis_function.stiffness_matrix_1d_, this->stiffness_matrix_1d_);
  }
};

// Tensor-product volume elements (Quadrangle/Hexahedron) extend the 1D device tables with the Recursive Woodbury
// transform matrix.
template <typename VolumeElementTrait>
  requires IsTensorProductElement<VolumeElementTrait>
struct VolumeElementBasisFunctionDataDevice<VolumeElementTrait>
    : VolumeElement1dBasisFunctionDataDevice<VolumeElementTrait> {
  Device::Matrix<Real, VolumeElementTrait::kNodeNumber1d, VolumeElementTrait::kNodeNumber1d>
      recursive_woodbury_transform_1d_;

  void transferBasisFunctionDataToDevice(
      const VolumeElementBasisFunction<VolumeElementTrait>& volume_element_basis_function) {
    this->transfer1dBasisFunctionDataToDevice(volume_element_basis_function);
    Utils::transferToDevice(volume_element_basis_function.recursive_woodbury_transform_1d_,
                            this->recursive_woodbury_transform_1d_);
  }
};

// Semi-tensor-product volume elements (Prism) extend the 1D device tables with compact triangular Lagrange, mass, and
// stiffness tables.
template <typename VolumeElementTrait>
  requires IsSemiTensorProductElement<VolumeElementTrait>
struct VolumeElementBasisFunctionDataDevice<VolumeElementTrait>
    : VolumeElement1dBasisFunctionDataDevice<VolumeElementTrait> {
  Device::Matrix<Real, VolumeElementTrait::kQuadratureNumberTri, VolumeElementTrait::kNodeNumberTri> basis_tri_;
  Device::Matrix<Real, VolumeElementTrait::kQuadratureNumberTri, VolumeElementTrait::kNodeNumberTri>
      gradient_basis_tri_u_;
  Device::Matrix<Real, VolumeElementTrait::kQuadratureNumberTri, VolumeElementTrait::kNodeNumberTri>
      gradient_basis_tri_v_;
  Device::Vector<Real, VolumeElementTrait::kQuadratureNumberTri> quadrature_weight_tri_;
  Device::Matrix<Real, VolumeElementTrait::kNodeNumberTri, VolumeElementTrait::kNodeNumberTri> mass_matrix_tri_;
  Device::Matrix<Real, VolumeElementTrait::kNodeNumberTri, VolumeElementTrait::kNodeNumberTri> mass_matrix_inverse_tri_;
  Device::Matrix<Real, VolumeElementTrait::kNodeNumberTri, VolumeElementTrait::kNodeNumberTri> stiffness_matrix_tri_u_;
  Device::Matrix<Real, VolumeElementTrait::kNodeNumberTri, VolumeElementTrait::kNodeNumberTri> stiffness_matrix_tri_v_;

  void transferBasisFunctionDataToDevice(
      const VolumeElementBasisFunction<VolumeElementTrait>& volume_element_basis_function) {
    this->transfer1dBasisFunctionDataToDevice(volume_element_basis_function);
    Utils::transferToDevice(volume_element_basis_function.basis_tri_, this->basis_tri_);
    Utils::transferToDevice(volume_element_basis_function.gradient_basis_tri_u_, this->gradient_basis_tri_u_);
    Utils::transferToDevice(volume_element_basis_function.gradient_basis_tri_v_, this->gradient_basis_tri_v_);
    Utils::transferToDevice(volume_element_basis_function.quadrature_weight_tri_, this->quadrature_weight_tri_);
    Utils::transferToDevice(volume_element_basis_function.mass_matrix_tri_, this->mass_matrix_tri_);
    Utils::transferToDevice(volume_element_basis_function.mass_matrix_inverse_tri_, this->mass_matrix_inverse_tri_);
    Utils::transferToDevice(volume_element_basis_function.stiffness_matrix_tri_u_, this->stiffness_matrix_tri_u_);
    Utils::transferToDevice(volume_element_basis_function.stiffness_matrix_tri_v_, this->stiffness_matrix_tri_v_);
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
  // Retained in double precision so FP32 builds still compute face Jacobians and normals in FP64.
  Eigen::Matrix<double, AdjacencyElementTrait::kDimension * AdjacencyElementTrait::kQuadratureNumber,
                AdjacencyElementTrait::kBasisFunctionNumber>
      nodal_gradient_basis_function_double_;
  Eigen::Vector<double, AdjacencyElementTrait::kQuadratureNumber> quadrature_weight_double_;
  Eigen::Matrix<Isize, AdjacencyElementTrait::kDimension, AdjacencyElementTrait::kBasisFunctionNumber>
      lagrange_tensor_index_;

  AdjacencyElementBasisFunction() {
#ifndef __SYCL_DEVICE_ONLY__
    if constexpr (AdjacencyElementTrait::kElementType == ElementEnum::Line ||
                  AdjacencyElementTrait::kElementType == ElementEnum::Quadrangle) {
      constexpr int kNodeNumber1d{Lagrange<AdjacencyElementTrait::kPolynomialOrder, double>::kNodeNumber};
      constexpr std::array<int, AdjacencyElementTrait::kBasisFunctionNumber> kGmshToTensor{
          getElementGmshToTensorNodeIndex<AdjacencyElementTrait::kElementType,
                                          AdjacencyElementTrait::kPolynomialOrder>()};
      for (Isize i = 0; i < AdjacencyElementTrait::kBasisFunctionNumber; i++) {
        const int tensor_node = kGmshToTensor[static_cast<Usize>(i)];
        if constexpr (AdjacencyElementTrait::kElementType == ElementEnum::Line) {
          this->lagrange_tensor_index_(0, i) = static_cast<Isize>(tensor_node);
        } else if constexpr (AdjacencyElementTrait::kElementType == ElementEnum::Quadrangle) {
          this->lagrange_tensor_index_(0, i) = static_cast<Isize>(tensor_node % kNodeNumber1d);
          this->lagrange_tensor_index_(1, i) = static_cast<Isize>(tensor_node / kNodeNumber1d);
        }
      }
    }
    const std::pair<std::vector<double>, std::vector<double>> quadrature =
        getGaussQuadrature<AdjacencyElementTrait::kElementType, AdjacencyElementTrait::kQuadratureOrder>();
    const std::vector<double>& local_coordinate = quadrature.first;
    const std::vector<double>& weights = quadrature.second;
    const std::vector<double> nodal_basis_functions{
        getLagrangeBasisFunction<AdjacencyElementTrait::kElementType, AdjacencyElementTrait::kPolynomialOrder>(
            local_coordinate, false)};
    for (Isize i = 0; i < AdjacencyElementTrait::kQuadratureNumber; i++) {
      this->quadrature_weight_double_(i) = weights[static_cast<Usize>(i)];
      for (Isize j = 0; j < AdjacencyElementTrait::kBasisFunctionNumber; j++) {
        this->nodal_basis_function_(i, j) = static_cast<Real>(
            nodal_basis_functions[static_cast<Usize>(i * AdjacencyElementTrait::kBasisFunctionNumber + j)]);
      }
    }
    if constexpr (AdjacencyElementTrait::kDimension > 0) {
      const std::vector<double> gradient_basis_functions{
          getLagrangeBasisFunction<AdjacencyElementTrait::kElementType, AdjacencyElementTrait::kPolynomialOrder>(
              local_coordinate, true)};
      for (Isize i = 0; i < AdjacencyElementTrait::kQuadratureNumber; i++) {
        for (Isize j = 0; j < AdjacencyElementTrait::kBasisFunctionNumber; j++) {
          for (Isize k = 0; k < AdjacencyElementTrait::kDimension; k++) {
            this->nodal_gradient_basis_function_double_(k * AdjacencyElementTrait::kQuadratureNumber + i, j) =
                gradient_basis_functions[static_cast<Usize>((i * AdjacencyElementTrait::kBasisFunctionNumber + j) * 3 +
                                                            k)];
          }
        }
      }
      this->nodal_gradient_basis_function_ = this->nodal_gradient_basis_function_double_.template cast<Real>();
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

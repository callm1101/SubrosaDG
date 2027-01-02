/**
 * @file Quadrature.cpp
 * @brief The header file of Quadrature.
 *
 * @author Yufei.Liu, Calm.Liu@outlook.com
 * @date 2023-11-06
 *
 * @version 0.1.0
 * @copyright Copyright (c) 2022 - 2027 by SubrosaDG developers. All rights reserved.
 * SubrosaDG is free software and is distributed under the MIT license.
 */

#ifndef SUBROSA_DG_QUADRATURE_CPP_
#define SUBROSA_DG_QUADRATURE_CPP_

#include <gmsh.h>

#include <Eigen/Core>
#include <algorithm>
#include <array>
#include <cassert>
#include <format>
#include <string>
#include <utility>
#include <vector>

#include "Solver/SimulationControl.cpp"
#include "Utils/BasicDataType.cpp"
#include "Utils/Concept.cpp"
#include "Utils/Enum.cpp"

namespace SubrosaDG {

template <ElementEnum ElementType, int QuadratureOrder>
static std::pair<std::vector<double>, std::vector<double>> getGaussQuadrature() {
  constexpr int kElementGmshTypeNumber{getElementGmshTypeNumber<ElementType, 1>()};
  std::vector<double> local_coord;
  std::vector<double> weights;
  gmsh::model::mesh::getIntegrationPoints(kElementGmshTypeNumber, std::format("Gauss{}", QuadratureOrder), local_coord,
                                          weights);
  return std::make_pair(local_coord, weights);
}

template <int QuadratureOrder>
static std::pair<std::array<double, kLineQuadratureNumber[static_cast<Usize>(QuadratureOrder)]>,
                 std::array<double, kLineQuadratureNumber[static_cast<Usize>(QuadratureOrder)]>>
getGaussQuadrature1d() {
  constexpr int kQuadratureNumber1d{kLineQuadratureNumber[static_cast<Usize>(QuadratureOrder)]};
  const auto [local_coordinate, weights] = getGaussQuadrature<ElementEnum::Line, QuadratureOrder>();
  assert(weights.size() == static_cast<Usize>(kQuadratureNumber1d) &&
         local_coordinate.size() == static_cast<Usize>(3 * kQuadratureNumber1d));
  std::array<std::pair<double, double>, kQuadratureNumber1d> sorted_points{};
  for (Isize i = 0; i < kQuadratureNumber1d; i++) {
    sorted_points[static_cast<Usize>(i)] = {local_coordinate[static_cast<Usize>(3 * i)],
                                            weights[static_cast<Usize>(i)]};
  }
  std::ranges::sort(sorted_points,
                    [](const std::pair<double, double>& left, const std::pair<double, double>& right) -> bool {
                      return left.first < right.first;
                    });
  std::array<double, kQuadratureNumber1d> nodes_1d{};
  std::array<double, kQuadratureNumber1d> weights_1d{};
  for (Isize i = 0; i < kQuadratureNumber1d; i++) {
    nodes_1d[static_cast<Usize>(i)] = sorted_points[static_cast<Usize>(i)].first;
    weights_1d[static_cast<Usize>(i)] = sorted_points[static_cast<Usize>(i)].second;
  }
  return std::make_pair(nodes_1d, weights_1d);
}

// Single source of truth for element quadrature points. Tensor-product volume elements (Quadrangle/Hexahedron) use
// ascending column-major 1D Gauss-Legendre products; semi-tensor-product volume elements (Prism) use Tri(2p+2) x
// Line(2p+2) with Gmsh triangle inner and ascending 1D outer. AdjacencyElementTrait always keeps Gmsh's native
// ordering so kRightQuadratureSequence remains exact.
template <typename ElementTrait>
static std::pair<std::vector<double>, std::vector<double>> getElementGaussQuadrature() {
  if constexpr (IsVolumeElementTrait<ElementTrait> && IsTensorProductElement<ElementTrait>) {
    const auto [nodes_1d, weights_1d] = getGaussQuadrature1d<ElementTrait::kQuadratureOrder>();
    std::vector<double> local_coordinate(static_cast<Usize>(3 * ElementTrait::kQuadratureNumber), 0.0);
    std::vector<double> weights(static_cast<Usize>(ElementTrait::kQuadratureNumber), 0.0);
    if constexpr (ElementTrait::kElementType == ElementEnum::Quadrangle) {
      for (Isize quadrature_j = 0; quadrature_j < ElementTrait::kQuadratureNumber1d; quadrature_j++) {
        for (Isize quadrature_i = 0; quadrature_i < ElementTrait::kQuadratureNumber1d; quadrature_i++) {
          const Usize quadrature_index =
              static_cast<Usize>(quadrature_i + ElementTrait::kQuadratureNumber1d * quadrature_j);
          local_coordinate[3 * quadrature_index] = nodes_1d[static_cast<Usize>(quadrature_i)];
          local_coordinate[3 * quadrature_index + 1] = nodes_1d[static_cast<Usize>(quadrature_j)];
          weights[quadrature_index] =
              weights_1d[static_cast<Usize>(quadrature_i)] * weights_1d[static_cast<Usize>(quadrature_j)];
        }
      }
    } else if constexpr (ElementTrait::kElementType == ElementEnum::Hexahedron) {
      for (Isize quadrature_k = 0; quadrature_k < ElementTrait::kQuadratureNumber1d; quadrature_k++) {
        for (Isize quadrature_j = 0; quadrature_j < ElementTrait::kQuadratureNumber1d; quadrature_j++) {
          for (Isize quadrature_i = 0; quadrature_i < ElementTrait::kQuadratureNumber1d; quadrature_i++) {
            const Usize quadrature_index = static_cast<Usize>(
                quadrature_i +
                ElementTrait::kQuadratureNumber1d * (quadrature_j + ElementTrait::kQuadratureNumber1d * quadrature_k));
            local_coordinate[3 * quadrature_index] = nodes_1d[static_cast<Usize>(quadrature_i)];
            local_coordinate[3 * quadrature_index + 1] = nodes_1d[static_cast<Usize>(quadrature_j)];
            local_coordinate[3 * quadrature_index + 2] = nodes_1d[static_cast<Usize>(quadrature_k)];
            weights[quadrature_index] = weights_1d[static_cast<Usize>(quadrature_i)] *
                                        weights_1d[static_cast<Usize>(quadrature_j)] *
                                        weights_1d[static_cast<Usize>(quadrature_k)];
          }
        }
      }
    } else {
      static_assert(false, "Unsupported tensor-product volume ElementEnum.");
    }
    return std::make_pair(std::move(local_coordinate), std::move(weights));
  } else if constexpr (IsVolumeElementTrait<ElementTrait> && IsSemiTensorProductElement<ElementTrait>) {
    const auto [tri_coordinate, tri_weights] =
        getGaussQuadrature<ElementEnum::Triangle, ElementTrait::kQuadratureOrder>();
    const auto [nodes_1d, weights_1d] = getGaussQuadrature1d<ElementTrait::kQuadratureOrder>();
    assert(tri_weights.size() == static_cast<Usize>(ElementTrait::kQuadratureNumberTri) &&
           tri_coordinate.size() == static_cast<Usize>(3 * ElementTrait::kQuadratureNumberTri));
    std::vector<double> local_coordinate(static_cast<Usize>(3 * ElementTrait::kQuadratureNumber), 0.0);
    std::vector<double> weights(static_cast<Usize>(ElementTrait::kQuadratureNumber), 0.0);
    for (Isize quadrature_line = 0; quadrature_line < ElementTrait::kQuadratureNumber1d; quadrature_line++) {
      for (Isize quadrature_tri = 0; quadrature_tri < ElementTrait::kQuadratureNumberTri; quadrature_tri++) {
        const Usize quadrature_index =
            static_cast<Usize>(quadrature_tri + ElementTrait::kQuadratureNumberTri * quadrature_line);
        local_coordinate[3 * quadrature_index] = tri_coordinate[static_cast<Usize>(3 * quadrature_tri)];
        local_coordinate[3 * quadrature_index + 1] = tri_coordinate[static_cast<Usize>(3 * quadrature_tri + 1)];
        local_coordinate[3 * quadrature_index + 2] = nodes_1d[static_cast<Usize>(quadrature_line)];
        weights[quadrature_index] =
            tri_weights[static_cast<Usize>(quadrature_tri)] * weights_1d[static_cast<Usize>(quadrature_line)];
      }
    }
    return std::make_pair(std::move(local_coordinate), std::move(weights));
  } else {
    return getGaussQuadrature<ElementTrait::kElementType, ElementTrait::kQuadratureOrder>();
  }
}

template <typename ElementTrait>
struct ElementQuadrature {
  Eigen::Matrix<Real, ElementTrait::kDimension, ElementTrait::kQuadratureNumber> quadrature_local_coordinate_;
  Eigen::Vector<Real, ElementTrait::kQuadratureNumber> quadrature_weight_;

  ElementQuadrature() {
    const auto& [local_coordinate, weights] = getElementGaussQuadrature<ElementTrait>();
    for (Isize i = 0; i < ElementTrait::kQuadratureNumber; i++) {
      for (Isize j = 0; j < ElementTrait::kDimension; j++) {
        this->quadrature_local_coordinate_(j, i) = static_cast<Real>(local_coordinate[static_cast<Usize>(i * 3 + j)]);
      }
      this->quadrature_weight_(i) = static_cast<Real>(weights[static_cast<Usize>(i)]);
    }
  }
};

}  // namespace SubrosaDG

#endif  // SUBROSA_DG_QUADRATURE_CPP_

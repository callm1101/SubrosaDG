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
#include <format>
#include <string>
#include <utility>
#include <vector>

#include "Solver/SimulationControl.cpp"
#include "Utils/BasicDataType.cpp"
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

template <typename ElementTrait>
struct ElementQuadrature {
  Eigen::Matrix<Real, ElementTrait::kDimension, ElementTrait::kQuadratureNumber> quadrature_local_coordinate_;
  Eigen::Vector<Real, ElementTrait::kQuadratureNumber> quadrature_weight_;

  ElementQuadrature() {
    const auto& [local_coordinate, weights] =
        getGaussQuadrature<ElementTrait::kElementType, ElementTrait::kQuadratureOrder>();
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

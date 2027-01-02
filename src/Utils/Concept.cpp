/**
 * @file Concept.cpp
 * @brief The header file of SubrosaDG concept.
 *
 * @author Yufei.Liu, Calm.Liu@outlook.com
 * @date 2023-11-07
 *
 * @version 0.1.0
 * @copyright Copyright (c) 2022 - 2027 by SubrosaDG developers. All rights reserved.
 * SubrosaDG is free software and is distributed under the MIT license.
 */

#ifndef SUBROSA_DG_CONCEPT_CPP_
#define SUBROSA_DG_CONCEPT_CPP_

#include <concepts>
#include <cstdint>
#include <utility>

#include "Utils/Enum.cpp"

namespace SubrosaDG {

template <typename T>
concept ArithmeticScalar = std::integral<T> || std::floating_point<T>;

template <typename ElementTrait>
concept Is0dElement = ElementTrait::kElementType == ElementEnum::Point;

template <typename ElementTrait>
concept Is1dElement = ElementTrait::kElementType == ElementEnum::Line;

template <typename ElementTrait>
concept Is2dElement =
    ElementTrait::kElementType == ElementEnum::Triangle || ElementTrait::kElementType == ElementEnum::Quadrangle;

template <typename ElementTrait>
concept Is3dElement =
    ElementTrait::kElementType == ElementEnum::Tetrahedron || ElementTrait::kElementType == ElementEnum::Pyramid ||
    ElementTrait::kElementType == ElementEnum::Prism || ElementTrait::kElementType == ElementEnum::Hexahedron;

template <typename ElementTrait>
concept IsTensorProductElement =
    ElementTrait::kElementType == ElementEnum::Quadrangle || ElementTrait::kElementType == ElementEnum::Hexahedron;

template <typename ElementTrait>
concept IsSemiTensorProductElement = ElementTrait::kElementType == ElementEnum::Prism;

template <typename ElementTrait>
concept IsFactorizedElement = IsTensorProductElement<ElementTrait> || IsSemiTensorProductElement<ElementTrait>;

template <typename ElementTrait>
concept IsSimplexElement =
    ElementTrait::kElementType == ElementEnum::Triangle || ElementTrait::kElementType == ElementEnum::Tetrahedron;

template <typename ElementTrait>
concept SupportsAffineGeometry = IsFactorizedElement<ElementTrait> || IsSimplexElement<ElementTrait>;

template <typename ElementTrait>
concept UsesRecursiveWoodburyMassInverse =
    IsTensorProductElement<ElementTrait> && (ElementTrait::kPolynomialOrder >= 3);

template <MeshModelEnum MeshModelType>
concept HasLine = hasMeshElement(MeshModelType, MeshModelEnum::Line);

template <MeshModelEnum MeshModelType>
concept HasTriangle = hasMeshElement(MeshModelType, MeshModelEnum::Triangle);

template <MeshModelEnum MeshModelType>
concept HasQuadrangle = hasMeshElement(MeshModelType, MeshModelEnum::Quadrangle);

template <MeshModelEnum MeshModelType>
concept HasAdjacencyLine = HasTriangle<MeshModelType> || HasQuadrangle<MeshModelType>;

template <MeshModelEnum MeshModelType>
concept HasTetrahedron = hasMeshElement(MeshModelType, MeshModelEnum::Tetrahedron);

template <MeshModelEnum MeshModelType>
concept HasPyramid = hasMeshElement(MeshModelType, MeshModelEnum::Pyramid);

template <MeshModelEnum MeshModelType>
concept HasPrism = hasMeshElement(MeshModelType, MeshModelEnum::Prism);

template <MeshModelEnum MeshModelType>
concept HasHexahedron = hasMeshElement(MeshModelType, MeshModelEnum::Hexahedron);

template <MeshModelEnum MeshModelType>
concept HasAdjacencyTriangle = HasTetrahedron<MeshModelType> || HasPyramid<MeshModelType> || HasPrism<MeshModelType>;

template <MeshModelEnum MeshModelType>
concept HasAdjacencyQuadrangle = HasPyramid<MeshModelType> || HasPrism<MeshModelType> || HasHexahedron<MeshModelType>;

template <int Dimension, MeshModelEnum MeshModelType>
[[nodiscard]] consteval bool isValidMeshModelForDimension() {
  const std::uint8_t mask = std::to_underlying(MeshModelType);
  constexpr std::uint8_t kAllowedMask = []() consteval -> std::uint8_t {
    if constexpr (Dimension == 1) {
      return std::to_underlying(MeshModelEnum::Line);
    } else if constexpr (Dimension == 2) {
      return std::to_underlying(MeshModelEnum::TriangleQuadrangle);
    } else if constexpr (Dimension == 3) {
      return std::to_underlying(MeshModelEnum::TetrahedronPyramidPrismHexahedron);
    } else {
      return 0U;
    }
  }();
  return (mask != 0U) && ((mask & static_cast<std::uint8_t>(~kAllowedMask)) == 0U);
}

template <EquationModelEnum EquationModelType>
concept IsEuler = EquationModelType == EquationModelEnum::CompressibleEuler ||
                  EquationModelType == EquationModelEnum::IncompressibleEuler;

template <EquationModelEnum EquationModelType>
concept IsNS =
    EquationModelType == EquationModelEnum::CompressibleNS || EquationModelType == EquationModelEnum::IncompressibleNS;

template <EquationModelEnum EquationModelType>
concept IsCompressible =
    EquationModelType == EquationModelEnum::CompressibleEuler || EquationModelType == EquationModelEnum::CompressibleNS;

template <EquationModelEnum EquationModelType>
concept IsIncompressible = EquationModelType == EquationModelEnum::IncompressibleEuler ||
                           EquationModelType == EquationModelEnum::IncompressibleNS;

template <EquationModelEnum EquationModelType, EquationOfStateEnum EquationOfStateType,
          ConvectiveFluxEnum ConvectiveFluxType>
concept IsSupportedConvectiveFlux =
    (EquationOfStateType == EquationOfStateEnum::IdealGas && IsCompressible<EquationModelType> &&
     (ConvectiveFluxType == ConvectiveFluxEnum::LaxFriedrichs || ConvectiveFluxType == ConvectiveFluxEnum::HLLC ||
      ConvectiveFluxType == ConvectiveFluxEnum::Roe || ConvectiveFluxType == ConvectiveFluxEnum::TRRS)) ||
    (EquationOfStateType == EquationOfStateEnum::WeakCompressibleFluid && IsIncompressible<EquationModelType> &&
     (ConvectiveFluxType == ConvectiveFluxEnum::LaxFriedrichs || ConvectiveFluxType == ConvectiveFluxEnum::TRRS));

bool isWall(const BoundaryConditionEnum boundary_condition_type) {
  using enum BoundaryConditionEnum;
  return boundary_condition_type == IsoThermalNonSlipWall || boundary_condition_type == AdiabaticSlipWall ||
         boundary_condition_type == AdiabaticNonSlipWall;
}

}  // namespace SubrosaDG

#endif  // SUBROSA_DG_CONCEPT_CPP_

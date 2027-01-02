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
    ElementTrait::kElementType == ElementEnum::Hexahedron;

template <typename ElementTrait>
concept IsTensorProductElement =
    ElementTrait::kElementType == ElementEnum::Quadrangle || ElementTrait::kElementType == ElementEnum::Hexahedron;

template <typename ElementTrait>
concept IsSimplexElement =
    ElementTrait::kElementType == ElementEnum::Triangle || ElementTrait::kElementType == ElementEnum::Tetrahedron;

template <typename ElementTrait>
concept SupportsAffineGeometry = IsTensorProductElement<ElementTrait> || IsSimplexElement<ElementTrait>;

template <typename ElementTrait>
concept UsesRecursiveWoodburyMassInverse =
    IsTensorProductElement<ElementTrait> && (ElementTrait::kPolynomialOrder >= 3);

template <MeshModelEnum MeshModelType>
concept HasTriangle = MeshModelType == MeshModelEnum::Triangle || MeshModelType == MeshModelEnum::TriangleQuadrangle;

template <MeshModelEnum MeshModelType>
concept HasQuadrangle =
    MeshModelType == MeshModelEnum::Quadrangle || MeshModelType == MeshModelEnum::TriangleQuadrangle;

template <MeshModelEnum MeshModelType>
concept HasAdjacencyLine = MeshModelType == MeshModelEnum::Triangle || MeshModelType == MeshModelEnum::Quadrangle ||
                           MeshModelType == MeshModelEnum::TriangleQuadrangle;

template <MeshModelEnum MeshModelType>
concept HasTetrahedron =
    MeshModelType == MeshModelEnum::Tetrahedron || MeshModelType == MeshModelEnum::TetrahedronPyramidHexahedron;

template <MeshModelEnum MeshModelType>
concept HasPyramid = MeshModelType == MeshModelEnum::TetrahedronPyramidHexahedron;

template <MeshModelEnum MeshModelType>
concept HasHexahedron =
    MeshModelType == MeshModelEnum::Hexahedron || MeshModelType == MeshModelEnum::TetrahedronPyramidHexahedron;

template <MeshModelEnum MeshModelType>
concept HasAdjacencyTriangle =
    MeshModelType == MeshModelEnum::Tetrahedron || MeshModelType == MeshModelEnum::TetrahedronPyramidHexahedron;

template <MeshModelEnum MeshModelType>
concept HasAdjacencyQuadrangle =
    MeshModelType == MeshModelEnum::Hexahedron || MeshModelType == MeshModelEnum::TetrahedronPyramidHexahedron;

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

/**
 * @file Enum.cpp
 * @brief The header file of SubrosaDG enum.
 *
 * @author Yufei.Liu, Calm.Liu@outlook.com
 * @date 2023-11-07
 *
 * @version 0.1.0
 * @copyright Copyright (c) 2022 - 2027 by SubrosaDG developers. All rights reserved.
 * SubrosaDG is free software and is distributed under the MIT license.
 */

#ifndef SUBROSA_DG_ENUM_CPP_
#define SUBROSA_DG_ENUM_CPP_

#include <cstdint>
#include <utility>

namespace SubrosaDG {

enum class LayoutEnum : std::uint8_t {
  BlockedSoA,
  Dense,
};

enum class FaceExtentEnum : std::uint8_t {
  Quadrature,
  Node,
};

enum class CommandLineEnum : std::uint8_t {
  Tui,
  Agent,
  Close,
};

enum class DimensionEnum : std::uint8_t {
  D1 = 1,
  D2,
  D3,
};

enum class ElementEnum : std::uint8_t {
  Point,
  Line,
  Triangle,
  Quadrangle,
  Tetrahedron,
  Pyramid,
  Prism,
  Hexahedron,
};

enum class MeshModelEnum : std::uint8_t {
  Line = 1U << 0U,
  Triangle = 1U << 1U,
  Quadrangle = 1U << 2U,
  Tetrahedron = 1U << 3U,
  Pyramid = 1U << 4U,
  Prism = 1U << 5U,
  Hexahedron = 1U << 6U,

  TriangleQuadrangle = (1U << 1U) | (1U << 2U),
  TetrahedronPrism = (1U << 3U) | (1U << 5U),
  PrismHexahedron = (1U << 5U) | (1U << 6U),
  TetrahedronPyramidHexahedron = (1U << 3U) | (1U << 4U) | (1U << 6U),
  TetrahedronPyramidPrismHexahedron = (1U << 3U) | (1U << 4U) | (1U << 5U) | (1U << 6U),
};

[[nodiscard]] consteval MeshModelEnum operator|(const MeshModelEnum left, const MeshModelEnum right) {
  return static_cast<MeshModelEnum>(static_cast<std::uint8_t>(std::to_underlying(left) | std::to_underlying(right)));
}

[[nodiscard]] consteval bool hasMeshElement(const MeshModelEnum mesh_model, const MeshModelEnum element) {
  return (std::to_underlying(mesh_model) & std::to_underlying(element)) != 0U;
}

enum class PolynomialOrderEnum : std::uint8_t {
  P1 = 1,
  P2,
  P3,
  P4,
  P5,
};

enum class EquationModelEnum : std::uint8_t {
  CompressibleEuler,
  CompressibleNS,
  IncompressibleEuler,
  IncompressibleNS,

  Euler,
  NS,
};

enum class SourceTermEnum : std::uint8_t {
  None,
  Boussinesq,
};

enum class InitialConditionEnum : std::uint8_t {
  Function,
  LastStep,
  LowOrder,
};

enum class InteriorConditionEnum : std::uint8_t {
  Static,
  Rotate,
};

enum class BoundaryConditionEnum : std::uint8_t {
  RiemannFarfield,
  VelocityInflow,
  PressureOutflow,
  AdiabaticSlipWall,
  IsoThermalNonSlipWall,
  AdiabaticNonSlipWall,
  Periodic,

  InterfaceStatic,
  InterfaceRotate,
};

enum class InterfaceSurfaceEnum : std::uint8_t {
  Endcap,
  Cylinder,
};

enum class BoundaryTimeEnum : std::uint8_t {
  Steady,
  TimeVarying,
};

enum class ConvectiveFluxEnum : std::uint8_t {
  LaxFriedrichs,
  HLLC,
  Roe,
  TRRS,
};

enum class ViscousFluxEnum : std::uint8_t {
  None,
  BR1,
  BR2,
};

enum class ThermodynamicModelEnum : std::uint8_t {
  Constant,
};

enum class EquationOfStateEnum : std::uint8_t {
  IdealGas,
  WeakCompressibleFluid,
};

enum class TransportModelEnum : std::uint8_t {
  None,
  Constant,
  Sutherland,
};

enum class TimeIntegrationEnum : std::uint8_t {
  ForwardEuler,
  HeunRK2,
  SSPRK3,
};

enum class ConservedVariableEnum : std::uint8_t {
  // Compressible Euler/Navier-Stokes
  Density,
  Momentum,
  MomentumX,
  MomentumY,
  MomentumZ,
  DensityTotalEnergy,

  // Incompressible Euler/Navier-Stokes
  // Density,
  // Momentum,
  // MomentumX,
  // MomentumY,
  // MomentumZ,
  DensityInternalEnergy,
};

enum class ComputationalVariableEnum : std::uint8_t {
  // Compressible Euler/Navier-Stokes
  Density,
  Velocity,
  VelocityX,
  VelocityY,
  VelocityZ,
  InternalEnergy,
  Pressure,

  // Incompressible Euler/Navier-Stokes
  // Density,
  // Velocity,
  // VelocityX,
  // VelocityY,
  // VelocityZ,
  // InternalEnergy,
  // Pressure,
};

enum class PrimitiveVariableEnum : std::uint8_t {
  // Compressible Euler/Navier-Stokes
  Density,
  Velocity,
  VelocityX,
  VelocityY,
  VelocityZ,
  Temperature,

  // Incompressible Euler/Navier-Stokes
  // Density,
  // Velocity,
  // VelocityX,
  // VelocityY,
  // VelocityZ,
  // Temperature,
};

enum class VariableGradientEnum : std::uint8_t {
  X,
  Y,
  Z,
};

enum class ViewVariableEnum : std::uint8_t {
  Density,
  Velocity,
  Temperature,
  Pressure,
  SoundSpeed,
  MachNumber,
  Entropy,
  Vorticity,
  HeatFlux,
  VelocityX,
  VelocityY,
  VelocityZ,
  MachNumberX,
  MachNumberY,
  MachNumberZ,
  VorticityX,
  VorticityY,
  VorticityZ,
  HeatFluxX,
  HeatFluxY,
  HeatFluxZ,
  QCriterion,
  Lambda2,
};

}  // namespace SubrosaDG

#endif  // SUBROSA_DG_ENUM_CPP_

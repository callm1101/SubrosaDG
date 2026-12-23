/**
 * @file rayleighbenard_2d_incns.cpp
 * @brief The 2D Rayleigh-Benard thermal convection example with weakly compressible Navier-Stokes equations.
 *
 * @author Yufei.Liu, Calm.Liu@outlook.com | Chenyu.Bao, bcynuaa@163.com
 * @date 2026-12-22
 *
 * @version 0.1.0
 * @copyright Copyright (c) 2022 - 2026 by SubrosaDG developers. All rights reserved.
 * SubrosaDG is free software and is distributed under the MIT license.
 */

namespace SubrosaDG {

// Free-fall scaling with H = 1, Delta T = 1, g * beta * Delta T = 1, U_f = 1:
// nu = mu / rho_0 = sqrt(Pr / Ra), alpha = k / (rho_0 * c_v) = 1 / sqrt(Ra * Pr) = nu / Pr.
struct PhysicalModelData {
  // EquationOfState
  static constexpr double kReferenceSoundSpeed = 10.0;
  static constexpr double kReferenceDensity = 1.0;

  // ThermodynamicModel
  static constexpr double kSpecificHeatConstantPressure = 1.0;
  static constexpr double kSpecificHeatConstantVolume = 1.0;

  // TransportModel
  static constexpr double kRayleighNumber = 1.0e8;
  static constexpr double kPrandtlNumber = 0.71;
  static constexpr double kDynamicViscosity = 8.426149773176359e-5;  // std::sqrt(kPrandtlNumber / kRayleighNumber)
  static constexpr double kThermalConductivity = kSpecificHeatConstantPressure * kDynamicViscosity / kPrandtlNumber;
};

}  // namespace SubrosaDG

#include "SubrosaDG.cpp"

inline const std::string kExampleName{"rayleighbenard_2d_incns"};

inline const std::filesystem::path kExampleDirectory{SubrosaDG::kProjectSourceDirectory / "build/out" / kExampleName};

inline constexpr double kDomainLength = 2.0;
inline constexpr double kDomainHeight = 1.0;
inline constexpr SubrosaDG::Real kHotWallTemperature = 1.0_r;
inline constexpr SubrosaDG::Real kColdWallTemperature = 0.0_r;
inline constexpr SubrosaDG::Real kReferenceTemperature = 0.5_r * (kHotWallTemperature + kColdWallTemperature);

using SimulationControl = SubrosaDG::SimulationControl<
    SubrosaDG::SolveControl<SubrosaDG::DimensionEnum::D2, SubrosaDG::PolynomialOrderEnum::P5,
                            SubrosaDG::BoundaryTimeEnum::Steady, SubrosaDG::SourceTermEnum::Boussinesq>,
    SubrosaDG::NumericalControl<SubrosaDG::MeshModelEnum::Quadrangle, SubrosaDG::InitialConditionEnum::Function,
                                SubrosaDG::TimeIntegrationEnum::SSPRK3>,
    SubrosaDG::IncompressibleNSVariable<
        SubrosaDG::ThermodynamicModelEnum::Constant, SubrosaDG::EquationOfStateEnum::WeakCompressibleFluid,
        SubrosaDG::TransportModelEnum::Constant, SubrosaDG::ConvectiveFluxEnum::TRRS, SubrosaDG::ViscousFluxEnum::BR2>>;

template <typename SimulationControl>
inline void SubrosaDG::InitialCondition<SimulationControl>::computePrimitiveFromCoordinate(
    const Eigen::Vector<SubrosaDG::Real, SimulationControl::kDimension>& coordinate,
    Eigen::Vector<SubrosaDG::Real, SimulationControl::kPrimitiveVariableNumber>& initial_primitive_variable) {
  const SubrosaDG::Real x = coordinate.x();
  const SubrosaDG::Real y = coordinate.y();
  const SubrosaDG::Real domain_length = static_cast<SubrosaDG::Real>(kDomainLength);
  const SubrosaDG::Real domain_height = static_cast<SubrosaDG::Real>(kDomainHeight);
  const SubrosaDG::Real reference_density =
      static_cast<SubrosaDG::Real>(SubrosaDG::PhysicalModelData::kReferenceDensity);
  const SubrosaDG::Real sound_speed = static_cast<SubrosaDG::Real>(SubrosaDG::PhysicalModelData::kReferenceSoundSpeed);
  // Linear conduction profile plus a smooth, wall-compatible, laterally periodic multi-mode perturbation.
  const SubrosaDG::Real normalized_y = y / domain_height;
  const SubrosaDG::Real base_temperature =
      kHotWallTemperature - (kHotWallTemperature - kColdWallTemperature) * normalized_y;
  const SubrosaDG::Real perturbation = 0.05_r * std::sin(SubrosaDG::kPi * normalized_y) *
                                       (std::cos(2.0_r * SubrosaDG::kPi * x / domain_length) +
                                        0.5_r * std::sin(4.0_r * SubrosaDG::kPi * x / domain_length + 0.7_r) +
                                        0.35_r * std::cos(6.0_r * SubrosaDG::kPi * x / domain_length - 0.4_r));
  // Hydrostatic density profile balancing dp/dy = rho_0 * beta * g * (base_temperature - T_ref) with zero mean shift.
  const SubrosaDG::Real hydrostatic_density =
      reference_density + (kHotWallTemperature - kColdWallTemperature) * domain_height *
                              (0.5_r * normalized_y - 0.5_r * normalized_y * normalized_y - 1.0_r / 12.0_r) /
                              (sound_speed * sound_speed);
  initial_primitive_variable = {hydrostatic_density, 0.0_r, 0.0_r, base_temperature + perturbation};
}

template <typename SimulationControl>
inline void SubrosaDG::BoundaryCondition<SimulationControl>::computePrimitiveFromCoordinate(
    [[maybe_unused]] const Eigen::Vector<SubrosaDG::Real, SimulationControl::kDimension>& coordinate,
    Eigen::Vector<SubrosaDG::Real, SimulationControl::kPrimitiveVariableNumber>& boundary_primitive_variable,
    const SubrosaDG::Isize gmsh_physical_index) {
  const SubrosaDG::Real reference_density =
      static_cast<SubrosaDG::Real>(SubrosaDG::PhysicalModelData::kReferenceDensity);
  if (gmsh_physical_index == 2) {
    boundary_primitive_variable = {reference_density, 0.0_r, 0.0_r, kHotWallTemperature};
  } else if (gmsh_physical_index == 3) {
    boundary_primitive_variable = {reference_density, 0.0_r, 0.0_r, kColdWallTemperature};
  } else {
    boundary_primitive_variable = {reference_density, 0.0_r, 0.0_r, kReferenceTemperature};
  }
}

int main(int argc, char* argv[]) {
  static_cast<void>(argc);
  static_cast<void>(argv);
  SubrosaDG::System<SimulationControl> system;
  system.setMesh(kExampleDirectory / std::format("{}.msh", kExampleName), generateMesh);
  system.setSourceTerm(1.0_r, kReferenceTemperature);
  system.template addBoundaryCondition<SubrosaDG::BoundaryConditionEnum::Periodic>(1);
  system.template addBoundaryCondition<SubrosaDG::BoundaryConditionEnum::IsoThermalNonSlipWall>(2);
  system.template addBoundaryCondition<SubrosaDG::BoundaryConditionEnum::IsoThermalNonSlipWall>(3);
  system.setTimeIntegration(0.8_r);
  system.setViewConfig(kExampleDirectory, kExampleName);
  system.addViewVariable({SubrosaDG::ViewVariableEnum::Density, SubrosaDG::ViewVariableEnum::Velocity,
                          SubrosaDG::ViewVariableEnum::Pressure, SubrosaDG::ViewVariableEnum::Temperature,
                          SubrosaDG::ViewVariableEnum::Vorticity, SubrosaDG::ViewVariableEnum::HeatFlux});
  system.synchronize();
  system.solve();
  system.view();
  return EXIT_SUCCESS;
}

void generateGeometry() {
  constexpr int kHorizontalCells = 80;
  constexpr int kVerticalCells = 40;
  constexpr double kVerticalWallBump = 0.35;
  gmsh::model::add("rayleighbenard_2d");
  gmsh::model::geo::addPoint(0.0, 0.0, 0.0);
  gmsh::model::geo::addPoint(kDomainLength, 0.0, 0.0);
  gmsh::model::geo::addPoint(kDomainLength, kDomainHeight, 0.0);
  gmsh::model::geo::addPoint(0.0, kDomainHeight, 0.0);
  gmsh::model::geo::addLine(1, 2);
  gmsh::model::geo::addLine(2, 3);
  gmsh::model::geo::addLine(4, 3);
  gmsh::model::geo::addLine(1, 4);
  gmsh::model::geo::addCurveLoop({1, 2, -3, -4});
  gmsh::model::geo::addPlaneSurface({1});
  gmsh::model::geo::mesh::setTransfiniteCurve(1, kHorizontalCells + 1);
  gmsh::model::geo::mesh::setTransfiniteCurve(2, kVerticalCells + 1, "Bump", kVerticalWallBump);
  gmsh::model::geo::mesh::setTransfiniteCurve(3, kHorizontalCells + 1);
  gmsh::model::geo::mesh::setTransfiniteCurve(4, kVerticalCells + 1, "Bump", kVerticalWallBump);
  gmsh::model::geo::mesh::setTransfiniteSurface(1);
  gmsh::model::geo::mesh::setRecombine(2, 1);
  gmsh::model::geo::synchronize();
  Eigen::Matrix<double, 4, 4, Eigen::RowMajor> transform_x =
      (Eigen::Transform<double, 3, Eigen::Affine>::Identity() * Eigen::Translation<double, 3>(kDomainLength, 0.0, 0.0))
          .matrix();
  gmsh::model::mesh::setPeriodic(1, {2}, {4}, {transform_x.data(), transform_x.data() + transform_x.size()});
  gmsh::model::addPhysicalGroup(1, {2, 4}, 1, "bc-1");
  gmsh::model::addPhysicalGroup(1, {1}, 2, "bc-2");
  gmsh::model::addPhysicalGroup(1, {3}, 3, "bc-3");
  gmsh::model::addPhysicalGroup(2, {1}, 4, "vc-1");
}

void generateMesh(const std::filesystem::path& mesh_file_path) {
  generateGeometry();
  gmsh::model::mesh::generate(SimulationControl::kDimension);
  gmsh::model::mesh::setOrder(SimulationControl::kPolynomialOrder);
  gmsh::model::mesh::optimize("HighOrder");
  gmsh::write(mesh_file_path);
}

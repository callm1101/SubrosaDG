/**
 * @file delta_3d_cns.cpp
 * @brief The main file of SubrosaDG delta_3d_ns.
 *
 * @author Yufei.Liu, Calm.Liu@outlook.com | Chenyu.Bao, bcynuaa@163.com
 * @date 2024-06-13
 *
 * @version 0.1.0
 * @copyright Copyright (c) 2022 - 2026 by SubrosaDG developers. All rights reserved.
 * SubrosaDG is free software and is distributed under the MIT license.
 */

namespace SubrosaDG {

struct PhysicalModelData {
  // EquationOfState
  static constexpr double kSpecificHeatRatio = 1.4;

  // ThermodynamicModel
  static constexpr double kSpecificHeatConstantPressure = 2.5;
  static constexpr double kSpecificHeatConstantVolume = kSpecificHeatConstantPressure / kSpecificHeatRatio;

  // TransportModel
  static constexpr double kReynoldsNumber = 4000.0;
  static constexpr double kDynamicViscosity = 1.4 * 0.3 * 1.0 / kReynoldsNumber;
  static constexpr double kPrandtlNumber = 0.71;
  static constexpr double kThermalConductivity = kSpecificHeatConstantPressure * kDynamicViscosity / kPrandtlNumber;
};

}  // namespace SubrosaDG

#include "SubrosaDG.cpp"

inline const std::string kExampleName{"delta_3d_cns"};

inline const std::filesystem::path kExampleDirectory{SubrosaDG::kProjectSourceDirectory / "build/out" / kExampleName};

using SimulationControl = SubrosaDG::SimulationControl<
    SubrosaDG::SolveControl<SubrosaDG::DimensionEnum::D3, SubrosaDG::PolynomialOrderEnum::P3,
                            SubrosaDG::BoundaryTimeEnum::Steady, SubrosaDG::SourceTermEnum::None>,
    SubrosaDG::NumericalControl<SubrosaDG::MeshModelEnum::Hexahedron, SubrosaDG::InitialConditionEnum::Function,
                                SubrosaDG::TimeIntegrationEnum::SSPRK3>,
    SubrosaDG::CompressibleNSVariable<SubrosaDG::ThermodynamicModelEnum::Constant,
                                      SubrosaDG::EquationOfStateEnum::IdealGas, SubrosaDG::TransportModelEnum::Constant,
                                      SubrosaDG::ConvectiveFluxEnum::LaxFriedrichs, SubrosaDG::ViscousFluxEnum::BR2>>;

template <typename SimulationControl>
inline void SubrosaDG::InitialCondition<SimulationControl>::computePrimitiveFromCoordinate(
    [[maybe_unused]] const Eigen::Vector<SubrosaDG::Real, SimulationControl::kDimension>& coordinate,
    Eigen::Vector<SubrosaDG::Real, SimulationControl::kPrimitiveVariableNumber>& initial_primitive_variable) {
  // NOTE: Phd Thesis: Yuchen.Yang, Research on Adaptive Mesh Method for Compressible Flow Simulation, 2023.
  initial_primitive_variable = {1.4_r, 0.0_r, 0.3_r * std::cos(12.5_deg), 0.3_r * std::sin(12.5_deg), 1.0_r};
}

template <typename SimulationControl>
inline void SubrosaDG::BoundaryCondition<SimulationControl>::computePrimitiveFromCoordinate(
    [[maybe_unused]] const Eigen::Vector<SubrosaDG::Real, SimulationControl::kDimension>& coordinate,
    Eigen::Vector<SubrosaDG::Real, SimulationControl::kPrimitiveVariableNumber>& boundary_primitive_variable,
    const SubrosaDG::Isize gmsh_physical_index) {
  if (gmsh_physical_index == 1) {
    boundary_primitive_variable = {1.4_r, 0.0_r, 0.3_r * std::cos(12.5_deg), 0.3_r * std::sin(12.5_deg), 1.0_r};
  } else if (gmsh_physical_index == 2) {
    boundary_primitive_variable = {1.4_r, 0.0_r, 0.0_r, 0.0_r, 1.0_r};
  }
}

int main(int argc, char* argv[]) {
  static_cast<void>(argc);
  static_cast<void>(argv);
  SubrosaDG::System<SimulationControl> system;
  system.setMesh(kExampleDirectory / std::format("{}.msh", kExampleName), generateMesh);
  system.template addBoundaryCondition<SubrosaDG::BoundaryConditionEnum::RiemannFarfield>(1);
  system.template addBoundaryCondition<SubrosaDG::BoundaryConditionEnum::IsoThermalNonSlipWall>(2);
  system.setTimeIntegration(1.0_r);
  system.setViewConfig(kExampleDirectory, kExampleName);
  system.addViewVariable({SubrosaDG::ViewVariableEnum::Density, SubrosaDG::ViewVariableEnum::Velocity,
                          SubrosaDG::ViewVariableEnum::Pressure, SubrosaDG::ViewVariableEnum::Temperature,
                          SubrosaDG::ViewVariableEnum::MachNumber, SubrosaDG::ViewVariableEnum::Vorticity,
                          SubrosaDG::ViewVariableEnum::QCriterion, SubrosaDG::ViewVariableEnum::Lambda2});
  system.synchronize();
  system.solve();
  system.view();
  return EXIT_SUCCESS;
}

void generateGeometry() {
  // S_ref = tan(15 deg) = 0.2679491924
  constexpr double kWingThickness = 0.024416137;
  constexpr double kFarfieldHalfWidth = 5.0;
  constexpr double kFarfieldInlet = -5.0;
  constexpr double kFarfieldOutlet = 10.0;
  constexpr double kFarfieldHalfHeight = 5.0;
  constexpr int kOutboardCells = 14;
  constexpr int kUpstreamCells = 10;
  constexpr int kHalfSpanCells = 14;
  constexpr int kRearChordCells = 12;
  constexpr int kWakeCells = 30;
  constexpr int kNormalCells = 24;
  constexpr int kThicknessCells = 4;
  constexpr double kOutboardProgression = 1.43;
  constexpr double kUpstreamProgression = 1.55;
  // The apex patch shares the spanwise grading. Uniform spacing avoids clustering at the beveled nose.
  constexpr double kHalfSpanProgression = 1.0;
  constexpr double kRearChordProgression = 1.15;
  constexpr double kWakeProgression = 1.195;
  constexpr double kNormalProgression = 1.265;
  const double half_span = std::tan(15.0 * std::numbers::pi_v<double> / 180.0);
  const double bevel_offset = std::numbers::sqrt3_v<double> * kWingThickness;
  const Eigen::Vector<double, 4> point_coordinate_z{-kFarfieldHalfHeight, -kWingThickness, 0.0, kFarfieldHalfHeight};

  // Logical (ix, iy, layer) grid of 5 x 5 x 4 stations. On the inlet/apex rows (iy < 2),
  // ix = 1 and ix = 3 alias the centerline ix = 2 so the nose forms a single apex block.
  Eigen::Tensor<int, 3> point_tag(5, 5, 4);
  Eigen::Tensor<int, 3> line_x_tag(4, 5, 4);
  Eigen::Tensor<int, 3> line_y_tag(5, 4, 4);
  Eigen::Tensor<int, 3> line_z_tag(5, 5, 3);
  Eigen::Tensor<int, 3> surface_xy_tag(4, 4, 4);
  Eigen::Tensor<int, 3> surface_xz_tag(4, 5, 3);
  Eigen::Tensor<int, 3> surface_yz_tag(5, 4, 3);
  std::array<std::vector<int>, 3> physical_group_tag;
  gmsh::model::add("delta_3d");

  for (int layer = 0; layer < 4; layer++) {
    // On the lower skin the leading edge is inset by sqrt(3) * thickness at fixed y.
    const double offset = layer < 2 ? bevel_offset : 0.0;
    const double apex_y = offset / half_span;
    const double mid_x = 0.5 * half_span - offset;
    const double tip_x = half_span - offset;
    Eigen::Matrix<double, 5, 5, Eigen::RowMajor> point_coordinate_x;
    // clang-format off
    point_coordinate_x << -kFarfieldHalfWidth,    0.0, 0.0,   0.0, kFarfieldHalfWidth,
                          -kFarfieldHalfWidth,    0.0, 0.0,   0.0, kFarfieldHalfWidth,
                          -kFarfieldHalfWidth, -mid_x, 0.0, mid_x, kFarfieldHalfWidth,
                          -kFarfieldHalfWidth, -tip_x, 0.0, tip_x, kFarfieldHalfWidth,
                          -kFarfieldHalfWidth, -tip_x, 0.0, tip_x, kFarfieldHalfWidth;
    // clang-format on
    const Eigen::Vector<double, 5> point_coordinate_y{kFarfieldInlet, apex_y, 0.5, 1.0, kFarfieldOutlet};
    for (int iy = 0; iy < 5; iy++) {
      for (int ix = 0; ix < 5; ix++) {
        if (iy < 2 && (ix == 1 || ix == 3)) {
          continue;
        }
        const double y = (ix == 2 && iy == 2) ? 0.6 : point_coordinate_y(iy);
        point_tag(ix, iy, layer) = gmsh::model::geo::addPoint(point_coordinate_x(iy, ix), y, point_coordinate_z(layer));
      }
      if (iy < 2) {
        point_tag(1, iy, layer) = point_tag(2, iy, layer);
        point_tag(3, iy, layer) = point_tag(2, iy, layer);
      }
    }
    for (int iy = 0; iy < 5; iy++) {
      for (int ix = 0; ix < 4; ix++) {
        if (iy < 2 && (ix == 1 || ix == 2)) {
          continue;
        }
        // Orient each graded curve from its fine end so Gmsh preserves exact spanwise symmetry.
        if (ix == 0) {
          const int line_tag = gmsh::model::geo::addLine(point_tag(ix + 1, iy, layer), point_tag(ix, iy, layer));
          gmsh::model::geo::mesh::setTransfiniteCurve(line_tag, kOutboardCells + 1, "Progression",
                                                      kOutboardProgression);
          line_x_tag(ix, iy, layer) = -line_tag;
        } else if (ix == 1) {
          const int line_tag = gmsh::model::geo::addLine(point_tag(ix, iy, layer), point_tag(ix + 1, iy, layer));
          gmsh::model::geo::mesh::setTransfiniteCurve(line_tag, kHalfSpanCells + 1, "Progression",
                                                      kHalfSpanProgression);
          line_x_tag(ix, iy, layer) = line_tag;
        } else if (ix == 2) {
          const int line_tag = gmsh::model::geo::addLine(point_tag(ix + 1, iy, layer), point_tag(ix, iy, layer));
          gmsh::model::geo::mesh::setTransfiniteCurve(line_tag, kHalfSpanCells + 1, "Progression",
                                                      kHalfSpanProgression);
          line_x_tag(ix, iy, layer) = -line_tag;
        } else {
          const int line_tag = gmsh::model::geo::addLine(point_tag(ix, iy, layer), point_tag(ix + 1, iy, layer));
          gmsh::model::geo::mesh::setTransfiniteCurve(line_tag, kOutboardCells + 1, "Progression",
                                                      kOutboardProgression);
          line_x_tag(ix, iy, layer) = line_tag;
        }
      }
    }
    for (int iy = 0; iy < 4; iy++) {
      for (int ix = 0; ix < 5; ix++) {
        if ((iy == 0 && (ix == 1 || ix == 3)) || (iy == 1 && ix == 2)) {
          continue;
        }
        if (iy == 0) {
          const int line_tag = gmsh::model::geo::addLine(point_tag(ix, iy + 1, layer), point_tag(ix, iy, layer));
          gmsh::model::geo::mesh::setTransfiniteCurve(line_tag, kUpstreamCells + 1, "Progression",
                                                      kUpstreamProgression);
          line_y_tag(ix, iy, layer) = -line_tag;
        } else if (iy == 1) {
          const int line_tag = gmsh::model::geo::addLine(point_tag(ix, iy, layer), point_tag(ix, iy + 1, layer));
          gmsh::model::geo::mesh::setTransfiniteCurve(line_tag, kHalfSpanCells + 1, "Progression",
                                                      kHalfSpanProgression);
          line_y_tag(ix, iy, layer) = line_tag;
        } else if (iy == 2) {
          const int line_tag = gmsh::model::geo::addLine(point_tag(ix, iy + 1, layer), point_tag(ix, iy, layer));
          gmsh::model::geo::mesh::setTransfiniteCurve(line_tag, kRearChordCells + 1, "Progression",
                                                      kRearChordProgression);
          line_y_tag(ix, iy, layer) = -line_tag;
        } else {
          const int line_tag = gmsh::model::geo::addLine(point_tag(ix, iy, layer), point_tag(ix, iy + 1, layer));
          gmsh::model::geo::mesh::setTransfiniteCurve(line_tag, kWakeCells + 1, "Progression", kWakeProgression);
          line_y_tag(ix, iy, layer) = line_tag;
        }
      }
      if (iy == 0) {
        line_y_tag(1, iy, layer) = line_y_tag(2, iy, layer);
        line_y_tag(3, iy, layer) = line_y_tag(2, iy, layer);
      }
    }
    for (int iy = 0; iy < 4; iy++) {
      for (int ix = 0; ix < 4; ix++) {
        if ((iy == 0 && (ix == 1 || ix == 2)) || (iy == 1 && ix == 2)) {
          continue;
        }
        // The apex patch replaces a collapsed row at the nose.
        const int curve_loop_tag =
            (iy == 1 && ix == 1)
                ? gmsh::model::geo::addCurveLoop({line_y_tag(3, 1, layer), -line_x_tag(2, 2, layer),
                                                  -line_x_tag(1, 2, layer), -line_y_tag(1, 1, layer)})
                : gmsh::model::geo::addCurveLoop({line_x_tag(ix, iy, layer), line_y_tag(ix + 1, iy, layer),
                                                  -line_x_tag(ix, iy + 1, layer), -line_y_tag(ix, iy, layer)});
        surface_xy_tag(ix, iy, layer) = gmsh::model::geo::addSurfaceFilling({curve_loop_tag});
        gmsh::model::geo::mesh::setTransfiniteSurface(surface_xy_tag(ix, iy, layer));
        gmsh::model::geo::mesh::setRecombine(2, surface_xy_tag(ix, iy, layer));
        if (layer == 0 || layer == 3) {
          physical_group_tag[0].emplace_back(surface_xy_tag(ix, iy, layer));
        } else if ((iy == 1 && ix == 1) || (iy == 2 && (ix == 1 || ix == 2))) {
          physical_group_tag[1].emplace_back(surface_xy_tag(ix, iy, layer));
        }
      }
    }
  }

  for (int layer = 0; layer < 3; layer++) {
    for (int iy = 0; iy < 5; iy++) {
      for (int ix = 0; ix < 5; ix++) {
        if ((iy < 2 && (ix == 1 || ix == 3)) || (layer == 1 && ix == 2 && iy == 2)) {
          continue;
        }
        if (layer == 0) {
          const int line_tag = gmsh::model::geo::addLine(point_tag(ix, iy, layer + 1), point_tag(ix, iy, layer));
          gmsh::model::geo::mesh::setTransfiniteCurve(line_tag, kNormalCells + 1, "Progression", kNormalProgression);
          line_z_tag(ix, iy, layer) = -line_tag;
        } else if (layer == 1) {
          const int line_tag = gmsh::model::geo::addLine(point_tag(ix, iy, layer), point_tag(ix, iy, layer + 1));
          gmsh::model::geo::mesh::setTransfiniteCurve(line_tag, kThicknessCells + 1);
          line_z_tag(ix, iy, layer) = line_tag;
        } else {
          const int line_tag = gmsh::model::geo::addLine(point_tag(ix, iy, layer), point_tag(ix, iy, layer + 1));
          gmsh::model::geo::mesh::setTransfiniteCurve(line_tag, kNormalCells + 1, "Progression", kNormalProgression);
          line_z_tag(ix, iy, layer) = line_tag;
        }
      }
      if (iy < 2) {
        line_z_tag(1, iy, layer) = line_z_tag(2, iy, layer);
        line_z_tag(3, iy, layer) = line_z_tag(2, iy, layer);
      }
    }
    for (int iy = 0; iy < 5; iy++) {
      for (int ix = 0; ix < 4; ix++) {
        if ((iy < 2 && (ix == 1 || ix == 2)) || (layer == 1 && iy == 2 && (ix == 1 || ix == 2))) {
          continue;
        }
        const int curve_loop_tag =
            gmsh::model::geo::addCurveLoop({line_x_tag(ix, iy, layer), line_z_tag(ix + 1, iy, layer),
                                            -line_x_tag(ix, iy, layer + 1), -line_z_tag(ix, iy, layer)});
        surface_xz_tag(ix, iy, layer) = gmsh::model::geo::addSurfaceFilling({curve_loop_tag});
        gmsh::model::geo::mesh::setTransfiniteSurface(surface_xz_tag(ix, iy, layer));
        gmsh::model::geo::mesh::setRecombine(2, surface_xz_tag(ix, iy, layer));
        if (iy == 0 || iy == 4) {
          physical_group_tag[0].emplace_back(surface_xz_tag(ix, iy, layer));
        } else if (layer == 1 && iy == 3 && (ix == 1 || ix == 2)) {
          physical_group_tag[1].emplace_back(surface_xz_tag(ix, iy, layer));
        }
      }
    }
    for (int iy = 0; iy < 4; iy++) {
      for (int ix = 0; ix < 5; ix++) {
        if ((iy == 0 && (ix == 1 || ix == 3)) || (iy == 1 && ix == 2) || (layer == 1 && iy == 2 && ix == 2)) {
          continue;
        }
        const int curve_loop_tag =
            gmsh::model::geo::addCurveLoop({line_y_tag(ix, iy, layer), line_z_tag(ix, iy + 1, layer),
                                            -line_y_tag(ix, iy, layer + 1), -line_z_tag(ix, iy, layer)});
        surface_yz_tag(ix, iy, layer) = gmsh::model::geo::addSurfaceFilling({curve_loop_tag});
        gmsh::model::geo::mesh::setTransfiniteSurface(surface_yz_tag(ix, iy, layer));
        gmsh::model::geo::mesh::setRecombine(2, surface_yz_tag(ix, iy, layer));
        if (ix == 0 || ix == 4) {
          physical_group_tag[0].emplace_back(surface_yz_tag(ix, iy, layer));
        } else if (layer == 1 && (iy == 1 || iy == 2) && (ix == 1 || ix == 3)) {
          physical_group_tag[1].emplace_back(surface_yz_tag(ix, iy, layer));
        }
      }
      if (iy == 0) {
        surface_yz_tag(1, iy, layer) = surface_yz_tag(2, iy, layer);
        surface_yz_tag(3, iy, layer) = surface_yz_tag(2, iy, layer);
      }
    }
    for (int iy = 0; iy < 4; iy++) {
      for (int ix = 0; ix < 4; ix++) {
        if ((iy == 0 && (ix == 1 || ix == 2)) || (iy == 1 && ix == 2)) {
          continue;
        }
        if (layer == 1 && ((iy == 1 && ix == 1) || (iy == 2 && (ix == 1 || ix == 2)))) {
          continue;
        }
        const int surface_loop_tag =
            (iy == 1 && ix == 1)
                ? gmsh::model::geo::addSurfaceLoop({surface_xy_tag(1, 1, layer), surface_xy_tag(1, 1, layer + 1),
                                                    surface_yz_tag(1, 1, layer), surface_yz_tag(3, 1, layer),
                                                    surface_xz_tag(1, 2, layer), surface_xz_tag(2, 2, layer)})
                : gmsh::model::geo::addSurfaceLoop({surface_xy_tag(ix, iy, layer), surface_xy_tag(ix, iy, layer + 1),
                                                    surface_xz_tag(ix, iy, layer), surface_xz_tag(ix, iy + 1, layer),
                                                    surface_yz_tag(ix, iy, layer), surface_yz_tag(ix + 1, iy, layer)});
        const int volume_tag = gmsh::model::geo::addVolume({surface_loop_tag});
        gmsh::model::geo::mesh::setTransfiniteVolume(volume_tag);
        physical_group_tag[2].emplace_back(volume_tag);
      }
    }
  }
  gmsh::model::geo::synchronize();
  gmsh::model::addPhysicalGroup(2, physical_group_tag[0], 1, "bc-1");
  gmsh::model::addPhysicalGroup(2, physical_group_tag[1], 2, "bc-2");
  gmsh::model::addPhysicalGroup(3, physical_group_tag[2], 3, "vc-1");
}

void generateMesh(const std::filesystem::path& mesh_file_path) {
  generateGeometry();
  gmsh::model::mesh::generate(SimulationControl::kDimension);
  gmsh::model::mesh::setOrder(SimulationControl::kPolynomialOrder);
  gmsh::model::mesh::optimize("HighOrder");
  gmsh::write(mesh_file_path);
}

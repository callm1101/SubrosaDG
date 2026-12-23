/**
 * @file cylinder_3d_incns.cpp
 * @brief The 3D cylinder flow example with incompressible Navier-Stokes equations.
 *
 * @author Yufei.Liu, Calm.Liu@outlook.com
 * @date 2024-11-29
 *
 * @version 0.1.0
 * @copyright Copyright (c) 2022 - 2027 by SubrosaDG developers. All rights reserved.
 * SubrosaDG is free software and is distributed under the MIT license.
 */

namespace SubrosaDG {

struct PhysicalModelData {
  // EquationOfState
  static constexpr double kReferenceSoundSpeed = 20.0;
  static constexpr double kReferenceDensity = 1.0;

  // ThermodynamicModel
  static constexpr double kSpecificHeatConstantPressure = 1.0;
  static constexpr double kSpecificHeatConstantVolume = 1.0;

  // TransportModel
  static constexpr double kReynoldsNumber = 100.0;
  static constexpr double kDynamicViscosity = 1.0 * 1.0 * 0.1 / kReynoldsNumber;
  static constexpr double kPrandtlNumber = 0.71;
  static constexpr double kThermalConductivity = kSpecificHeatConstantPressure * kDynamicViscosity / kPrandtlNumber;
};

}  // namespace SubrosaDG

#include "SubrosaDG.cpp"

inline const std::string kExampleName{"cylinder_3d_incns"};

inline const std::filesystem::path kExampleDirectory{SubrosaDG::kProjectSourceDirectory / "build/out" / kExampleName};

using SimulationControl = SubrosaDG::SimulationControl<
    SubrosaDG::SolveControl<SubrosaDG::DimensionEnum::D3, SubrosaDG::PolynomialOrderEnum::P1,
                            SubrosaDG::BoundaryTimeEnum::Steady, SubrosaDG::SourceTermEnum::None>,
    SubrosaDG::NumericalControl<SubrosaDG::MeshModelEnum::Hexahedron, SubrosaDG::InitialConditionEnum::Function,
                                SubrosaDG::TimeIntegrationEnum::SSPRK3>,
    SubrosaDG::IncompressibleNSVariable<SubrosaDG::ThermodynamicModelEnum::Constant,
                                        SubrosaDG::EquationOfStateEnum::WeakCompressibleFluid,
                                        SubrosaDG::TransportModelEnum::Constant,
                                        SubrosaDG::ConvectiveFluxEnum::LaxFriedrichs, SubrosaDG::ViscousFluxEnum::BR2>>;

template <typename SimulationControl>
inline void SubrosaDG::InitialCondition<SimulationControl>::computePrimitiveFromCoordinate(
    const Eigen::Vector<SubrosaDG::Real, SimulationControl::kDimension>& coordinate,
    Eigen::Vector<SubrosaDG::Real, SimulationControl::kPrimitiveVariableNumber>& initial_primitive_variable) {
  initial_primitive_variable = {1.0_r, 0.0,
                                16.0_r * 2.25_r * coordinate.x() * (0.41_r - coordinate.x()) * coordinate.z() *
                                    (0.41_r - coordinate.z()) / (0.41_r * 0.41_r * 0.41_r * 0.41_r),
                                0.0_r, 1.0_r};
}

template <typename SimulationControl>
inline void SubrosaDG::BoundaryCondition<SimulationControl>::computePrimitiveFromCoordinate(
    const Eigen::Vector<SubrosaDG::Real, SimulationControl::kDimension>& coordinate,
    Eigen::Vector<SubrosaDG::Real, SimulationControl::kPrimitiveVariableNumber>& boundary_primitive_variable,
    const SubrosaDG::Isize gmsh_physical_index) {
  if (gmsh_physical_index == 1) {
    boundary_primitive_variable = {1.0_r, 0.0,
                                   16.0_r * 2.25_r * coordinate.x() * (0.41_r - coordinate.x()) * coordinate.z() *
                                       (0.41_r - coordinate.z()) / (0.41_r * 0.41_r * 0.41_r * 0.41_r),
                                   0.0_r, 1.0_r};
  } else if (gmsh_physical_index == 2) {
    boundary_primitive_variable = {1.0_r, 0.0,
                                   16.0_r * 2.25_r * coordinate.x() * (0.41_r - coordinate.x()) * coordinate.z() *
                                       (0.41_r - coordinate.z()) / (0.41_r * 0.41_r * 0.41_r * 0.41_r),
                                   0.0_r, 1.0_r};
  } else if (gmsh_physical_index == 3) {
    boundary_primitive_variable = {1.0_r, 0.0_r, 0.0_r, 0.0_r, 1.0_r};
  } else if (gmsh_physical_index == 4) {
    boundary_primitive_variable = {1.0_r, 0.0_r, 0.0_r, 0.0_r, 1.0_r};
  }
}

int main(int argc, char* argv[]) {
  static_cast<void>(argc);
  static_cast<void>(argv);
  SubrosaDG::System<SimulationControl> system;
  system.setMesh(kExampleDirectory / std::format("{}.msh", kExampleName), generateMesh);
  system.template addBoundaryCondition<SubrosaDG::BoundaryConditionEnum::VelocityInflow>(1);
  system.template addBoundaryCondition<SubrosaDG::BoundaryConditionEnum::PressureOutflow>(2);
  system.template addBoundaryCondition<SubrosaDG::BoundaryConditionEnum::AdiabaticNonSlipWall>(3);
  system.template addBoundaryCondition<SubrosaDG::BoundaryConditionEnum::AdiabaticNonSlipWall>(4);
  system.setTimeIntegration(1.0_r);
  system.setViewConfig(kExampleDirectory, kExampleName);
  system.addViewVariable({SubrosaDG::ViewVariableEnum::Density, SubrosaDG::ViewVariableEnum::Velocity,
                          SubrosaDG::ViewVariableEnum::Pressure, SubrosaDG::ViewVariableEnum::Temperature,
                          SubrosaDG::ViewVariableEnum::MachNumber, SubrosaDG::ViewVariableEnum::Vorticity});
  system.synchronize();
  system.solve();
  system.view();
  return EXIT_SUCCESS;
}

// using SimulationControl = SubrosaDG::SimulationControl<
//     SubrosaDG::SolveControl<SubrosaDG::DimensionEnum::D3, SubrosaDG::PolynomialOrderEnum::P1,
//                             SubrosaDG::BoundaryTimeEnum::TimeVarying, SubrosaDG::SourceTermEnum::None>,
//     SubrosaDG::NumericalControl<SubrosaDG::MeshModelEnum::Hexahedron,
//                                  SubrosaDG::InitialConditionEnum::Function,
//                                 SubrosaDG::TimeIntegrationEnum::SSPRK3>,
//     SubrosaDG::IncompressibleNSVariable<SubrosaDG::ThermodynamicModelEnum::Constant,
//                                         SubrosaDG::EquationOfStateEnum::WeakCompressibleFluid,
//                                         SubrosaDG::TransportModelEnum::Constant,
//                                         SubrosaDG::ConvectiveFluxEnum::LaxFriedrichs,
//                                         SubrosaDG::ViscousFluxEnum::BR2>>;

// template <typename SimulationControl>
// inline void SubrosaDG::InitialCondition<SimulationControl>::computePrimitiveFromCoordinate(
//     const Eigen::Vector<SubrosaDG::Real, SimulationControl::kDimension>& coordinate,
//     Eigen::Vector<SubrosaDG::Real, SimulationControl::kPrimitiveVariableNumber>& initial_primitive_variable) {
//   initial_primitive_variable = {1.0_r, 0.0,
//                                 16.0_r * 2.25_r * coordinate.x() * (0.41_r - coordinate.x()) * coordinate.z() *
//                                     (0.41_r - coordinate.z()) / (0.41_r * 0.41_r * 0.41_r * 0.41_r),
//                                 0.0_r, 1.0_r};
// }

// template <typename SimulationControl>
// inline void SubrosaDG::BoundaryCondition<SimulationControl>::computePrimitiveFromCoordinate(
//     const Eigen::Vector<SubrosaDG::Real, SimulationControl::kDimension>& coordinate,
//     Eigen::Vector<SubrosaDG::Real, SimulationControl::kPrimitiveVariableNumber>& boundary_primitive_variable,
//     const SubrosaDG::Real time, const SubrosaDG::Isize gmsh_physical_index) {
//   if (gmsh_physical_index == 1) {
//     boundary_primitive_variable = {1.0_r, 0.0,
//                                    16.0_r * 2.25_r * std::sin(SubrosaDG::kPi * time / 8.0_r) * coordinate.x() *
//                                        (0.41_r - coordinate.x()) * coordinate.z() * (0.41_r - coordinate.z()) /
//                                        (0.41_r * 0.41_r * 0.41_r * 0.41_r),
//                                    0.0_r, 1.0_r};
//   } else if (gmsh_physical_index == 2) {
//     boundary_primitive_variable = {1.0_r, 0.0,
//                                    16.0_r * 2.25_r * std::sin(SubrosaDG::kPi * time / 8.0_r) * coordinate.x() *
//                                        (0.41_r - coordinate.x()) * coordinate.z() * (0.41_r - coordinate.z()) /
//                                        (0.41_r * 0.41_r * 0.41_r * 0.41_r),
//                                    0.0_r, 1.0_r};
//   } else if (gmsh_physical_index == 3) {
//     boundary_primitive_variable = {1.0_r, 0.0_r, 0.0_r, 0.0_r, 1.0_r};
//   } else if (gmsh_physical_index == 4) {
//     boundary_primitive_variable = {1.0_r, 0.0_r, 0.0_r, 0.0_r, 1.0_r};
//   }
// }

// template <typename SimulationControl>
// inline void SubrosaDG::BoundaryConditionDevice<SimulationControl>::computePrimitiveFromCoordinate(
//     const SubrosaDG::Device::View<const Device::Vector<SubrosaDG::Real, SimulationControl::kDimension>> coordinate,
//     SubrosaDG::Device::StaticVector<SubrosaDG::Real, SimulationControl::kPrimitiveVariableNumber>&
//         boundary_primitive_variable,
//     const SubrosaDG::Real time, const SubrosaDG::Isize gmsh_physical_index) {
//   if (gmsh_physical_index == 1) {
//     boundary_primitive_variable(0) = 1.0_r;
//     boundary_primitive_variable(1) = 0.0_r;
//     boundary_primitive_variable(2) = 16.0_r * 2.25_r * sycl::sin(SubrosaDG::kPi * time / 8.0_r) * coordinate(0) *
//                                      (0.41_r - coordinate(0)) * coordinate(2) * (0.41_r - coordinate(2)) /
//                                      (0.41_r * 0.41_r * 0.41_r * 0.41_r);
//     boundary_primitive_variable(3) = 0.0_r;
//     boundary_primitive_variable(4) = 1.0_r;
//   } else if (gmsh_physical_index == 2) {
//     boundary_primitive_variable(0) = 1.0_r;
//     boundary_primitive_variable(1) = 0.0_r;
//     boundary_primitive_variable(2) = 16.0_r * 2.25_r * sycl::sin(SubrosaDG::kPi * time / 8.0_r) * coordinate(0) *
//                                      (0.41_r - coordinate(0)) * coordinate(2) * (0.41_r - coordinate(2)) /
//                                      (0.41_r * 0.41_r * 0.41_r * 0.41_r);
//     boundary_primitive_variable(3) = 0.0_r;
//     boundary_primitive_variable(4) = 1.0_r;
//   } else if (gmsh_physical_index == 3) {
//     boundary_primitive_variable(0) = 1.0_r;
//     boundary_primitive_variable(1) = 0.0_r;
//     boundary_primitive_variable(2) = 0.0_r;
//     boundary_primitive_variable(3) = 0.0_r;
//     boundary_primitive_variable(4) = 1.0_r;
//   } else if (gmsh_physical_index == 4) {
//     boundary_primitive_variable(0) = 1.0_r;
//     boundary_primitive_variable(1) = 0.0_r;
//     boundary_primitive_variable(2) = 0.0_r;
//     boundary_primitive_variable(3) = 0.0_r;
//     boundary_primitive_variable(4) = 1.0_r;
//   }
// }

// int main(int argc, char* argv[]) {
//   static_cast<void>(argc);
//   static_cast<void>(argv);
//   SubrosaDG::System<SimulationControl> system;
//   system.setMesh(kExampleDirectory / std::format("{}.msh", kExampleName), generateMesh);
//   system.template addBoundaryCondition<SubrosaDG::BoundaryConditionEnum::VelocityInflow>(1);
//   system.template addBoundaryCondition<SubrosaDG::BoundaryConditionEnum::PressureOutflow>(2);
//   system.template addBoundaryCondition<SubrosaDG::BoundaryConditionEnum::AdiabaticNonSlipWall>(3);
//   system.template addBoundaryCondition<SubrosaDG::BoundaryConditionEnum::AdiabaticNonSlipWall>(4);
//   system.setTimeIntegration(1.0_r);
//   system.setViewConfig(kExampleDirectory, kExampleName);
//   system.addViewVariable({SubrosaDG::ViewVariableEnum::Density, SubrosaDG::ViewVariableEnum::Velocity,
//                           SubrosaDG::ViewVariableEnum::Pressure, SubrosaDG::ViewVariableEnum::Temperature,
//                           SubrosaDG::ViewVariableEnum::MachNumber, SubrosaDG::ViewVariableEnum::Vorticity});
//   system.synchronize();
//   system.solve();
//   system.view();
//   return EXIT_SUCCESS;
// }

void generateGeometry() {
  const double x = 0.05 / std::numbers::sqrt2_v<double>;
  Eigen::Vector<double, 2> point_coordinate_x;
  Eigen::Vector<double, 4> farfield_point_coordinate_y;
  Eigen::Vector<double, 4> farfield_point_coordinate_z;
  Eigen::Vector<double, 2> cylinder_point_coordinate_y;
  Eigen::Vector<double, 2> cylinder_point_coordinate_z;
  // clang-format off
  point_coordinate_x << 0.0, 0.41;
  farfield_point_coordinate_y << 0.0, 0.5 - 2 * x, 0.5 + 2 * x, 2.5;
  farfield_point_coordinate_z << 0.0, 0.2 - 2 * x, 0.2 + 2 * x, 0.41;
  cylinder_point_coordinate_y << 0.5 - x, 0.5 + x;
  cylinder_point_coordinate_z << 0.2 - x, 0.2 + x;
  // clang-format on
  Eigen::Vector<int, 2> center_point_tag;
  Eigen::Tensor<int, 3> farfield_point_tag(2, 4, 4);
  Eigen::Tensor<int, 3> cylinder_point_tag(2, 2, 2);
  Eigen::Tensor<int, 3> farfield_line_tag_x(1, 4, 4);
  Eigen::Tensor<int, 3> farfield_line_tag_y(3, 2, 4);
  Eigen::Tensor<int, 3> farfield_line_tag_z(3, 2, 4);
  Eigen::Tensor<int, 4> cylinder_line_tag(1, 2, 2, 3);
  Eigen::Tensor<int, 3> connection_line_tag(2, 2, 2);
  Eigen::Tensor<int, 3> farfield_curve_loop_tag_x(1, 3, 4);
  Eigen::Tensor<int, 3> farfield_curve_loop_tag_y(3, 3, 2);
  Eigen::Tensor<int, 3> farfield_curve_loop_tag_z(3, 2, 4);
  Eigen::Tensor<int, 4> cylinder_curve_loop_tag(1, 1, 2, 3);
  Eigen::Tensor<int, 3> connection_curve_loop_tag(2, 2, 3);
  Eigen::Tensor<int, 3> farfield_surface_filling_tag_x(1, 3, 4);
  Eigen::Tensor<int, 3> farfield_surface_filling_tag_y(3, 3, 2);
  Eigen::Tensor<int, 3> farfield_surface_filling_tag_z(3, 1, 4);
  Eigen::Tensor<int, 4> cylinder_surface_filling_tag(1, 1, 2, 3);
  Eigen::Tensor<int, 3> connection_surface_filling_tag(2, 2, 3);
  Eigen::Tensor<int, 3> farfield_surface_loop_tag(1, 3, 3);
  Eigen::Tensor<int, 2> cylinder_surface_loop_tag(2, 3);
  Eigen::Tensor<int, 3> farfield_volume_tag(1, 3, 3);
  Eigen::Tensor<int, 2> cylinder_volume_tag(2, 3);
  std::array<std::vector<int>, 4> physical_group_tag;
  gmsh::model::add("cylinder_3d");
  center_point_tag[0] = gmsh::model::geo::addPoint(point_coordinate_x[0], 0.5, 0.2);
  center_point_tag[1] = gmsh::model::geo::addPoint(point_coordinate_x[1], 0.5, 0.2);
  for (int i = 0; i < 4; i++) {
    for (int j = 0; j < 4; j++) {
      for (int k = 0; k < 2; k++) {
        farfield_point_tag(k, j, i) = gmsh::model::geo::addPoint(point_coordinate_x(k), farfield_point_coordinate_y(j),
                                                                 farfield_point_coordinate_z(i));
      }
    }
  }
  for (int i = 0; i < 2; i++) {
    for (int j = 0; j < 2; j++) {
      for (int k = 0; k < 2; k++) {
        cylinder_point_tag(k, j, i) = gmsh::model::geo::addPoint(point_coordinate_x(k), cylinder_point_coordinate_y(j),
                                                                 cylinder_point_coordinate_z(i));
      }
    }
  }
  for (int i = 0; i < 4; i++) {
    for (int j = 0; j < 4; j++) {
      for (int k = 0; k < 1; k++) {
        farfield_line_tag_x(k, j, i) =
            gmsh::model::geo::addLine(farfield_point_tag(k, j, i), farfield_point_tag(k + 1, j, i));
      }
    }
  }
  for (int i = 0; i < 4; i++) {
    for (int j = 0; j < 2; j++) {
      for (int k = 0; k < 3; k++) {
        if ((i == 1 || i == 2) && (k == 1)) {
          farfield_line_tag_y(k, j, i) = gmsh::model::geo::addCircleArc(
              farfield_point_tag(j, k, i), center_point_tag[j], farfield_point_tag(j, k + 1, i));
        } else {
          farfield_line_tag_y(k, j, i) =
              gmsh::model::geo::addLine(farfield_point_tag(j, k, i), farfield_point_tag(j, k + 1, i));
        }
      }
    }
  }
  for (int i = 0; i < 4; i++) {
    for (int j = 0; j < 2; j++) {
      for (int k = 0; k < 3; k++) {
        if ((i == 1 || i == 2) && (k == 1)) {
          farfield_line_tag_z(k, j, i) = gmsh::model::geo::addCircleArc(
              farfield_point_tag(j, i, k), center_point_tag[j], farfield_point_tag(j, i, k + 1));
        } else {
          farfield_line_tag_z(k, j, i) =
              gmsh::model::geo::addLine(farfield_point_tag(j, i, k), farfield_point_tag(j, i, k + 1));
        }
      }
    }
  }
  for (int i = 0; i < 2; i++) {
    for (int j = 0; j < 2; j++) {
      for (int k = 0; k < 1; k++) {
        cylinder_line_tag(k, j, i, 0) =
            gmsh::model::geo::addLine(cylinder_point_tag(k, j, i), cylinder_point_tag(k + 1, j, i));
        cylinder_line_tag(k, j, i, 1) = gmsh::model::geo::addCircleArc(cylinder_point_tag(j, k, i), center_point_tag[j],
                                                                       cylinder_point_tag(j, k + 1, i));
        cylinder_line_tag(k, j, i, 2) = gmsh::model::geo::addCircleArc(cylinder_point_tag(j, i, k), center_point_tag[j],
                                                                       cylinder_point_tag(j, i, k + 1));
      }
    }
  }
  for (int i = 0; i < 2; i++) {
    for (int j = 0; j < 2; j++) {
      for (int k = 0; k < 2; k++) {
        connection_line_tag(k, j, i) =
            gmsh::model::geo::addLine(cylinder_point_tag(k, j, i), farfield_point_tag(k, j + 1, i + 1));
      }
    }
  }
  for (int i = 0; i < 4; i++) {
    for (int j = 0; j < 3; j++) {
      for (int k = 0; k < 1; k++) {
        farfield_curve_loop_tag_x(k, j, i) =
            gmsh::model::geo::addCurveLoop({farfield_line_tag_x(k, j, i), farfield_line_tag_y(j, k + 1, i),
                                            -farfield_line_tag_x(k, j + 1, i), -farfield_line_tag_y(j, k, i)});
      }
    }
  }
  for (int i = 0; i < 2; i++) {
    for (int j = 0; j < 3; j++) {
      for (int k = 0; k < 3; k++) {
        if (j == 1 && k == 1) {
          continue;
        }
        farfield_curve_loop_tag_y(k, j, i) =
            gmsh::model::geo::addCurveLoop({farfield_line_tag_y(k, i, j), farfield_line_tag_z(j, i, k + 1),
                                            -farfield_line_tag_y(k, i, j + 1), -farfield_line_tag_z(j, i, k)});
      }
    }
  }
  for (int i = 0; i < 4; i++) {
    for (int j = 0; j < 1; j++) {
      for (int k = 0; k < 3; k++) {
        farfield_curve_loop_tag_z(k, j, i) =
            gmsh::model::geo::addCurveLoop({farfield_line_tag_z(k, j, i), farfield_line_tag_x(j, i, k + 1),
                                            -farfield_line_tag_z(k, j + 1, i), -farfield_line_tag_x(j, i, k)});
      }
    }
  }
  for (int i = 0; i < 2; i++) {
    for (int j = 0; j < 1; j++) {
      for (int k = 0; k < 1; k++) {
        cylinder_curve_loop_tag(k, j, i, 0) =
            gmsh::model::geo::addCurveLoop({cylinder_line_tag(k, j, i, 0), cylinder_line_tag(j, k + 1, i, 1),
                                            -cylinder_line_tag(k, j + 1, i, 0), -cylinder_line_tag(j, k, i, 1)});
        cylinder_curve_loop_tag(k, j, i, 2) =
            gmsh::model::geo::addCurveLoop({cylinder_line_tag(k, j, i, 2), cylinder_line_tag(j, i, k + 1, 0),
                                            -cylinder_line_tag(k, j + 1, i, 2), -cylinder_line_tag(j, i, k, 0)});
      }
    }
  }
  for (int i = 0; i < 2; i++) {
    for (int j = 0; j < 2; j++) {
      connection_curve_loop_tag(j, i, 0) =
          gmsh::model::geo::addCurveLoop({connection_line_tag(0, j, i), farfield_line_tag_x(0, j + 1, i + 1),
                                          -connection_line_tag(1, j, i), -cylinder_line_tag(0, j, i, 0)});
      connection_curve_loop_tag(j, i, 1) =
          gmsh::model::geo::addCurveLoop({connection_line_tag(j, 0, i), farfield_line_tag_y(1, j, i + 1),
                                          -connection_line_tag(j, 1, i), -cylinder_line_tag(0, j, i, 1)});
      connection_curve_loop_tag(j, i, 2) =
          gmsh::model::geo::addCurveLoop({connection_line_tag(j, i, 0), farfield_line_tag_z(1, j, i + 1),
                                          -connection_line_tag(j, i, 1), -cylinder_line_tag(0, j, i, 2)});
    }
  }
  for (int i = 0; i < 4; i++) {
    for (int j = 0; j < 3; j++) {
      for (int k = 0; k < 1; k++) {
        farfield_surface_filling_tag_x(k, j, i) =
            gmsh::model::geo::addSurfaceFilling({farfield_curve_loop_tag_x(k, j, i)});
      }
    }
  }
  for (int i = 0; i < 2; i++) {
    for (int j = 0; j < 3; j++) {
      for (int k = 0; k < 3; k++) {
        if (j == 1 && k == 1) {
          continue;
        }
        farfield_surface_filling_tag_y(k, j, i) =
            gmsh::model::geo::addSurfaceFilling({farfield_curve_loop_tag_y(k, j, i)});
      }
    }
  }
  for (int i = 0; i < 4; i++) {
    for (int j = 0; j < 1; j++) {
      for (int k = 0; k < 3; k++) {
        farfield_surface_filling_tag_z(k, j, i) =
            gmsh::model::geo::addSurfaceFilling({farfield_curve_loop_tag_z(k, j, i)});
      }
    }
  }
  for (int i = 0; i < 3; i++) {
    for (int j = 0; j < 2; j++) {
      for (int k = 0; k < 1; k++) {
        for (int l = 0; l < 1; l++) {
          if (i == 1) {
            continue;
          }
          cylinder_surface_filling_tag(l, k, j, i) =
              gmsh::model::geo::addSurfaceFilling({cylinder_curve_loop_tag(l, k, j, i)});
        }
      }
    }
  }
  for (int i = 0; i < 3; i++) {
    for (int j = 0; j < 2; j++) {
      for (int k = 0; k < 2; k++) {
        connection_surface_filling_tag(k, j, i) =
            gmsh::model::geo::addSurfaceFilling({connection_curve_loop_tag(k, j, i)});
      }
    }
  }
  for (int i = 0; i < 3; i++) {
    for (int j = 0; j < 3; j++) {
      for (int k = 0; k < 1; k++) {
        if (i == 1 && j == 1) {
          continue;
        }
        farfield_surface_loop_tag(k, j, i) = gmsh::model::geo::addSurfaceLoop(
            {farfield_surface_filling_tag_x(k, j, i), farfield_surface_filling_tag_x(k, j, i + 1),
             farfield_surface_filling_tag_y(j, i, k), farfield_surface_filling_tag_y(j, i, k + 1),
             farfield_surface_filling_tag_z(i, k, j), farfield_surface_filling_tag_z(i, k, j + 1)});
      }
    }
  }
  for (int i = 0; i < 2; i++) {
    cylinder_surface_loop_tag(i, 0) = gmsh::model::geo::addSurfaceLoop(
        {connection_surface_filling_tag(0, i, 0), connection_surface_filling_tag(1, i, 0),
         connection_surface_filling_tag(0, i, 1), connection_surface_filling_tag(1, i, 1),
         cylinder_surface_filling_tag(0, 0, i, 0), farfield_surface_filling_tag_x(0, 1, i + 1)});
    cylinder_surface_loop_tag(i, 2) = gmsh::model::geo::addSurfaceLoop(
        {connection_surface_filling_tag(0, i, 2), connection_surface_filling_tag(1, i, 2),
         connection_surface_filling_tag(i, 0, 0), connection_surface_filling_tag(i, 1, 0),
         cylinder_surface_filling_tag(0, 0, i, 2), farfield_surface_filling_tag_z(1, 0, i + 1)});
  }
  for (int i = 0; i < 3; i++) {
    for (int j = 0; j < 3; j++) {
      for (int k = 0; k < 1; k++) {
        if (i == 1 && j == 1) {
          continue;
        }
        farfield_volume_tag(k, j, i) = gmsh::model::geo::addVolume({farfield_surface_loop_tag(k, j, i)});
      }
    }
  }
  for (int i = 0; i < 3; i++) {
    for (int j = 0; j < 2; j++) {
      if (i == 1) {
        continue;
      }
      cylinder_volume_tag(j, i) = gmsh::model::geo::addVolume({cylinder_surface_loop_tag(j, i)});
    }
  }
  for (int i = 0; i < 4; i++) {
    for (int j = 0; j < 4; j++) {
      for (int k = 0; k < 1; k++) {
        gmsh::model::geo::mesh::setTransfiniteCurve(farfield_line_tag_x(k, j, i), 16, "Bump", 0.15);
      }
    }
  }
  for (int i = 0; i < 4; i++) {
    for (int j = 0; j < 2; j++) {
      for (int k = 0; k < 3; k++) {
        if (k == 0) {
          gmsh::model::geo::mesh::setTransfiniteCurve(farfield_line_tag_y(k, j, i), 14, "Progression", -1.1);
        } else if (k == 1) {
          gmsh::model::geo::mesh::setTransfiniteCurve(farfield_line_tag_y(k, j, i), 12);
        } else {
          gmsh::model::geo::mesh::setTransfiniteCurve(farfield_line_tag_y(k, j, i), 36, "Progression", 1.06);
        }
      }
    }
  }
  for (int i = 0; i < 4; i++) {
    for (int j = 0; j < 2; j++) {
      for (int k = 0; k < 3; k++) {
        if (k == 0) {
          gmsh::model::geo::mesh::setTransfiniteCurve(farfield_line_tag_z(k, j, i), 13, "Progression", 1.1);
        } else if (k == 1) {
          gmsh::model::geo::mesh::setTransfiniteCurve(farfield_line_tag_z(k, j, i), 12);
        } else {
          gmsh::model::geo::mesh::setTransfiniteCurve(farfield_line_tag_z(k, j, i), 13, "Progression", -1.1);
        }
      }
    }
  }
  for (int i = 0; i < 2; i++) {
    for (int j = 0; j < 2; j++) {
      for (int k = 0; k < 1; k++) {
        gmsh::model::geo::mesh::setTransfiniteCurve(cylinder_line_tag(k, j, i, 0), 16, "Bump", 0.15);
        gmsh::model::geo::mesh::setTransfiniteCurve(cylinder_line_tag(k, j, i, 1), 12);
        gmsh::model::geo::mesh::setTransfiniteCurve(cylinder_line_tag(k, j, i, 2), 12);
      }
    }
  }
  for (int i = 0; i < 2; i++) {
    for (int j = 0; j < 2; j++) {
      for (int k = 0; k < 2; k++) {
        gmsh::model::geo::mesh::setTransfiniteCurve(connection_line_tag(k, j, i), 10, "Progression", 1.2);
      }
    }
  }
  for (int i = 0; i < 4; i++) {
    for (int j = 0; j < 3; j++) {
      for (int k = 0; k < 1; k++) {
        gmsh::model::geo::mesh::setTransfiniteSurface(farfield_surface_filling_tag_x(k, j, i));
        gmsh::model::geo::mesh::setRecombine(2, farfield_surface_filling_tag_x(k, j, i));
      }
    }
  }
  for (int i = 0; i < 2; i++) {
    for (int j = 0; j < 3; j++) {
      for (int k = 0; k < 3; k++) {
        if (j == 1 && k == 1) {
          continue;
        }
        gmsh::model::geo::mesh::setTransfiniteSurface(farfield_surface_filling_tag_y(k, j, i));
        gmsh::model::geo::mesh::setRecombine(2, farfield_surface_filling_tag_y(k, j, i));
      }
    }
  }
  for (int i = 0; i < 4; i++) {
    for (int j = 0; j < 1; j++) {
      for (int k = 0; k < 3; k++) {
        gmsh::model::geo::mesh::setTransfiniteSurface(farfield_surface_filling_tag_z(k, j, i));
        gmsh::model::geo::mesh::setRecombine(2, farfield_surface_filling_tag_z(k, j, i));
      }
    }
  }
  for (int i = 0; i < 3; i++) {
    for (int j = 0; j < 2; j++) {
      for (int k = 0; k < 1; k++) {
        for (int l = 0; l < 1; l++) {
          if (i == 1) {
            continue;
          }
          gmsh::model::geo::mesh::setTransfiniteSurface(cylinder_surface_filling_tag(l, k, j, i));
          gmsh::model::geo::mesh::setRecombine(2, cylinder_surface_filling_tag(l, k, j, i));
        }
      }
    }
  }
  for (int i = 0; i < 3; i++) {
    for (int j = 0; j < 2; j++) {
      for (int k = 0; k < 2; k++) {
        gmsh::model::geo::mesh::setTransfiniteSurface(connection_surface_filling_tag(k, j, i));
        gmsh::model::geo::mesh::setRecombine(2, connection_surface_filling_tag(k, j, i));
      }
    }
  }
  for (int i = 0; i < 3; i++) {
    for (int j = 0; j < 3; j++) {
      for (int k = 0; k < 1; k++) {
        if (i == 1 && j == 1) {
          continue;
        }
        gmsh::model::geo::mesh::setTransfiniteVolume(farfield_volume_tag(k, j, i));
        gmsh::model::geo::mesh::setRecombine(3, farfield_volume_tag(k, j, i));
      }
    }
  }
  for (int i = 0; i < 3; i++) {
    for (int j = 0; j < 2; j++) {
      if (i == 1) {
        continue;
      }
      gmsh::model::geo::mesh::setTransfiniteVolume(cylinder_volume_tag(j, i));
      gmsh::model::geo::mesh::setRecombine(3, cylinder_volume_tag(j, i));
    }
  }
  gmsh::model::geo::synchronize();
  for (int i = 0; i < 4; i++) {
    for (int j = 0; j < 3; j++) {
      for (int k = 0; k < 1; k++) {
        if (i == 0 || i == 3) {
          physical_group_tag[2].emplace_back(farfield_surface_filling_tag_x(k, j, i));
        }
      }
    }
  }
  for (int i = 0; i < 2; i++) {
    for (int j = 0; j < 3; j++) {
      for (int k = 0; k < 3; k++) {
        if (j == 1 && k == 1) {
          continue;
        }
        physical_group_tag[2].emplace_back(farfield_surface_filling_tag_y(k, j, i));
      }
    }
  }
  for (int i = 0; i < 4; i++) {
    for (int j = 0; j < 1; j++) {
      for (int k = 0; k < 3; k++) {
        if (i == 0) {
          physical_group_tag[0].emplace_back(farfield_surface_filling_tag_z(k, j, i));
        }
        if (i == 3) {
          physical_group_tag[1].emplace_back(farfield_surface_filling_tag_z(k, j, i));
        }
      }
    }
  }
  for (int i = 0; i < 3; i++) {
    for (int j = 0; j < 2; j++) {
      for (int k = 0; k < 1; k++) {
        for (int l = 0; l < 1; l++) {
          if (i == 1) {
            continue;
          }
          physical_group_tag[3].emplace_back(cylinder_surface_filling_tag(l, k, j, i));
        }
      }
    }
  }
  for (int i = 0; i < 3; i++) {
    for (int j = 0; j < 2; j++) {
      for (int k = 0; k < 2; k++) {
        if (i == 0) {
          continue;
        }
        physical_group_tag[2].emplace_back(connection_surface_filling_tag(k, j, i));
      }
    }
  }
  for (int i = 0; i < 3; i++) {
    for (int j = 0; j < 3; j++) {
      for (int k = 0; k < 1; k++) {
        if (i == 1 && j == 1) {
          continue;
        }
        physical_group_tag[4].emplace_back(farfield_volume_tag(k, j, i));
      }
    }
  }
  for (int i = 0; i < 3; i++) {
    for (int j = 0; j < 2; j++) {
      if (i == 1) {
        continue;
      }
      physical_group_tag[4].emplace_back(cylinder_volume_tag(j, i));
    }
  }
  gmsh::model::addPhysicalGroup(2, physical_group_tag[0], 1, "bc-1");
  gmsh::model::addPhysicalGroup(2, physical_group_tag[1], 2, "bc-2");
  gmsh::model::addPhysicalGroup(2, physical_group_tag[2], 3, "bc-3");
  gmsh::model::addPhysicalGroup(3, physical_group_tag[3], 4, "bc-4");
  gmsh::model::addPhysicalGroup(3, physical_group_tag[4], 5, "vc-1");
}

void generateMesh(const std::filesystem::path& mesh_file_path) {
  generateGeometry();
  gmsh::model::mesh::generate(SimulationControl::kDimension);
  gmsh::model::mesh::setOrder(SimulationControl::kPolynomialOrder);
  gmsh::model::mesh::optimize("HighOrder");
  gmsh::write(mesh_file_path);
}

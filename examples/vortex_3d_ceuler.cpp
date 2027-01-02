/**
 * @file vortex_3d_ceuler.cpp
 * @brief The source file for SubrosaDG example vortex_3d_ceuler.
 *
 * @author Yufei.Liu, Calm.Liu@outlook.com
 * @date 2026-10-04
 *
 * @version 0.1.0
 * @copyright Copyright (c) 2022 - 2027 by SubrosaDG developers. All rights reserved.
 * SubrosaDG is free software and is distributed under the MIT license.
 */

namespace SubrosaDG {

struct PhysicalModelData {
  // EquationOfState
  static constexpr double kSpecificHeatRatio = 1.4;

  // ThermodynamicModel
  static constexpr double kSpecificHeatConstantPressure = 2.5;
  static constexpr double kSpecificHeatConstantVolume = kSpecificHeatConstantPressure / kSpecificHeatRatio;
};

}  // namespace SubrosaDG

#include "SubrosaDG.cpp"

inline const std::string kExampleName{"vortex_3d_ceuler"};

inline const std::filesystem::path kExampleDirectory{SubrosaDG::kProjectSourceDirectory / "build/out" / kExampleName};

using SimulationControl = SubrosaDG::SimulationControl<
    SubrosaDG::SolveControl<SubrosaDG::DimensionEnum::D3, SubrosaDG::PolynomialOrderEnum::P1,
                            SubrosaDG::BoundaryTimeEnum::TimeVarying, SubrosaDG::SourceTermEnum::None>,
    SubrosaDG::NumericalControl<SubrosaDG::MeshModelEnum::Hexahedron, SubrosaDG::InitialConditionEnum::Function,
                                SubrosaDG::TimeIntegrationEnum::SSPRK3>,
    SubrosaDG::CompressibleEulerVariable<SubrosaDG::ThermodynamicModelEnum::Constant,
                                         SubrosaDG::EquationOfStateEnum::IdealGas,
                                         SubrosaDG::ConvectiveFluxEnum::HLLC>>;

inline constexpr SubrosaDG::Real kSpecificHeatRatio = SubrosaDG::PhysicalModelData::kSpecificHeatRatio;
inline constexpr SubrosaDG::Real kMachNumber = 0.3_r;
inline constexpr SubrosaDG::Real kVortexRadius = 0.15_r;
inline constexpr SubrosaDG::Real kVortexStrength = 1.0_r;
inline constexpr SubrosaDG::Real kVortexMaximumVelocity = 0.3_r;
inline constexpr SubrosaDG::Real kVortexReferenceDensity = 1.4_r;
inline constexpr SubrosaDG::Real kVortexReferenceTemperature = 1.0_r;

template <typename SimulationControl>
inline void SubrosaDG::InitialCondition<SimulationControl>::computePrimitiveFromCoordinate(
    const Eigen::Vector<SubrosaDG::Real, SimulationControl::kDimension>& coordinate,
    Eigen::Vector<SubrosaDG::Real, SimulationControl::kPrimitiveVariableNumber>& initial_primitive_variable) {
  const SubrosaDG::Real radius_squared = coordinate.x() * coordinate.x() + coordinate.y() * coordinate.y();
  initial_primitive_variable = {
      kVortexReferenceDensity *
          std::pow(1.0_r - (kSpecificHeatRatio - 1.0_r) * std::pow((kVortexStrength * kMachNumber), 2.0_r) / 2.0_r *
                               std::exp(1.0_r - radius_squared / (kVortexRadius * kVortexRadius)),
                   1.0_r / (kSpecificHeatRatio - 1.0_r)),
      kVortexMaximumVelocity * (1.0_r - kVortexStrength * coordinate.y() / kVortexRadius *
                                            std::exp(0.5_r - 0.5_r * radius_squared / (kVortexRadius * kVortexRadius))),
      kVortexMaximumVelocity * (kVortexStrength * coordinate.x() / kVortexRadius *
                                std::exp(0.5_r - 0.5_r * radius_squared / (kVortexRadius * kVortexRadius))),
      0.0_r,
      kVortexReferenceTemperature *
          (1.0_r - (kSpecificHeatRatio - 1.0_r) * std::pow((kVortexStrength * kMachNumber), 2.0_r) / 2.0_r *
                       std::exp(1.0_r - radius_squared / (kVortexRadius * kVortexRadius)))};
}

template <typename SimulationControl>
inline void SubrosaDG::BoundaryCondition<SimulationControl>::computePrimitiveFromCoordinate(
    const Eigen::Vector<SubrosaDG::Real, SimulationControl::kDimension>& coordinate,
    Eigen::Vector<SubrosaDG::Real, SimulationControl::kPrimitiveVariableNumber>& boundary_primitive_variable,
    const SubrosaDG::Real time, const SubrosaDG::Isize gmsh_physical_index) {
  const SubrosaDG::Real relative_x = coordinate.x() - kVortexMaximumVelocity * time;
  const SubrosaDG::Real relative_y = coordinate.y();
  const SubrosaDG::Real radius_squared = relative_x * relative_x + relative_y * relative_y;
  if (gmsh_physical_index == 1) {
    const SubrosaDG::Real strength_mach_squared = (kVortexStrength * kMachNumber) * (kVortexStrength * kMachNumber);
    const SubrosaDG::Real temperature_ratio =
        1.0_r - (kSpecificHeatRatio - 1.0_r) * strength_mach_squared / 2.0_r *
                    std::exp(1.0_r - radius_squared / (kVortexRadius * kVortexRadius));
    const SubrosaDG::Real velocity_decay = std::exp(0.5_r - 0.5_r * radius_squared / (kVortexRadius * kVortexRadius));
    boundary_primitive_variable = {
        kVortexReferenceDensity * std::pow(temperature_ratio, 1.0_r / (kSpecificHeatRatio - 1.0_r)),
        kVortexMaximumVelocity * (1.0_r - kVortexStrength * relative_y / kVortexRadius * velocity_decay),
        kVortexMaximumVelocity * (kVortexStrength * relative_x / kVortexRadius * velocity_decay), 0.0_r,
        kVortexReferenceTemperature * temperature_ratio};
  }
}

#ifdef SUBROSA_DG_GPU
template <typename SimulationControl>
inline void SubrosaDG::BoundaryConditionDevice<SimulationControl>::computePrimitiveFromCoordinate(
    const SubrosaDG::Device::StaticVector<SubrosaDG::Real, SimulationControl::kDimension>& coordinate,
    SubrosaDG::Device::StaticVector<SubrosaDG::Real, SimulationControl::kPrimitiveVariableNumber>&
        boundary_primitive_variable,
    const SubrosaDG::Real time, const SubrosaDG::Isize gmsh_physical_index) {
  const SubrosaDG::Real relative_x = coordinate(0) - kVortexMaximumVelocity * time;
  const SubrosaDG::Real relative_y = coordinate(1);
  const SubrosaDG::Real radius_squared = relative_x * relative_x + relative_y * relative_y;
  if (gmsh_physical_index == 1) {
    const SubrosaDG::Real strength_mach_squared = (kVortexStrength * kMachNumber) * (kVortexStrength * kMachNumber);
    const SubrosaDG::Real temperature_ratio =
        1.0_r - (kSpecificHeatRatio - 1.0_r) * strength_mach_squared / 2.0_r *
                    sycl::exp(1.0_r - radius_squared / (kVortexRadius * kVortexRadius));
    const SubrosaDG::Real velocity_decay = sycl::exp(0.5_r - 0.5_r * radius_squared / (kVortexRadius * kVortexRadius));
    boundary_primitive_variable(0) =
        kVortexReferenceDensity * sycl::pow(temperature_ratio, 1.0_r / (kSpecificHeatRatio - 1.0_r));
    boundary_primitive_variable(1) =
        kVortexMaximumVelocity * (1.0_r - kVortexStrength * relative_y / kVortexRadius * velocity_decay);
    boundary_primitive_variable(2) =
        kVortexMaximumVelocity * (kVortexStrength * relative_x / kVortexRadius * velocity_decay);
    boundary_primitive_variable(3) = 0.0_r;
    boundary_primitive_variable(4) = kVortexReferenceTemperature * temperature_ratio;
  }
}
#endif  // SUBROSA_DG_GPU

int main(int argc, char* argv[]) {
  static_cast<void>(argc);
  static_cast<void>(argv);
  SubrosaDG::System<SimulationControl> system{SubrosaDG::CommandLineEnum::Close};
  system.setMesh(kExampleDirectory / std::format("{}.msh", kExampleName), generateMesh);
  // omega = 0, 1, 5, 10, 15, 20
  system.setRotation(Eigen::Vector<SubrosaDG::Real, SimulationControl::kDimension>{0.0_r, 0.0_r, 0.0_r},
                     Eigen::Vector<SubrosaDG::Real, 3>{0.0_r, 0.0_r, 1.0_r});
  system.template addBoundaryCondition<SubrosaDG::BoundaryConditionEnum::RiemannFarfield>(1);
  system.template addBoundaryCondition<SubrosaDG::BoundaryConditionEnum::AdiabaticSlipWall>(2);
  system.template addVolumeCondition<SubrosaDG::InteriorConditionEnum::Static>(3);
  system.template addVolumeCondition<SubrosaDG::InteriorConditionEnum::Rotate>(4);
  system.setTimeIntegration(0.5_r, {0, 2000}, 1e-3_r);
  system.setViewConfig(kExampleDirectory, kExampleName, 2000);
  system.addViewVariable({SubrosaDG::ViewVariableEnum::Density, SubrosaDG::ViewVariableEnum::Velocity,
                          SubrosaDG::ViewVariableEnum::Pressure});
  system.synchronize();
  system.solve();
  system.view();
  return EXIT_SUCCESS;
}

// The short rotating cylinder is embedded in a static Cartesian far-field box.
inline constexpr double kFarfieldHalfWidth = 1.5;
inline constexpr double kFarfieldHalfLength = 1.5;
inline constexpr double kInterfaceRadius = 0.6;
inline constexpr double kInterfaceHalfLength = 0.3;
inline constexpr double kTransitionHalfLength = 0.45;
inline constexpr double kCoreHalfWidth = 0.15;
inline constexpr double kStaticRingHalfWidth = 0.5;
inline constexpr int kCircumferentialCellsPerQuadrant = 8;
inline constexpr int kInnerRadialCells = 4;
inline constexpr int kOuterRadialCells = 8;
inline constexpr int kStaticAxialCells = 8;
inline constexpr int kTransitionAxialCells = 1;
inline constexpr int kFarfieldAxialCells = kStaticAxialCells - kTransitionAxialCells;
inline constexpr int kRotatingAxialCells = 4;

void generateGeometry() {
  constexpr int kLayerNumber = 6;
  constexpr int kSlabNumber = kLayerNumber - 1;
  constexpr int kRotatingSlabIndex = 2;
  Eigen::Matrix<int, 4, 2, Eigen::RowMajor> point_direction;
  // clang-format off
  point_direction << -1, -1,
                      1, -1,
                      1,  1,
                     -1,  1;
  // clang-format on
  const double interface_ring_half_width = kInterfaceRadius / std::numbers::sqrt2_v<double>;
  const Eigen::Vector<double, kLayerNumber> axial_coordinate{-kFarfieldHalfLength,  -kTransitionHalfLength,
                                                             -kInterfaceHalfLength, kInterfaceHalfLength,
                                                             kTransitionHalfLength, kFarfieldHalfLength};
  const Eigen::Vector<int, kSlabNumber> axial_cells{kFarfieldAxialCells, kTransitionAxialCells, kRotatingAxialCells,
                                                    kTransitionAxialCells, kFarfieldAxialCells};
  const Eigen::Vector<int, 2> radial_cells{kInnerRadialCells, kOuterRadialCells};
  Eigen::Array<int, kLayerNumber, 1> axis_point_tag;
  Eigen::Tensor<int, 3> point_tag(4, 3, kLayerNumber);
  Eigen::Tensor<int, 3> circumferential_line_tag(4, 3, kLayerNumber);
  Eigen::Tensor<int, 3> radial_line_tag(4, 2, kLayerNumber);
  Eigen::Tensor<int, 3> axial_line_tag(4, 3, kSlabNumber);
  Eigen::Array<int, 9, kLayerNumber> plane_surface_tag;
  Eigen::Tensor<int, 3> circumferential_surface_tag(4, 3, kSlabNumber);
  Eigen::Tensor<int, 3> radial_surface_tag(4, 2, kSlabNumber);
  std::array<std::vector<int>, 4> physical_group_tag;
  gmsh::model::add("vortex_3d");
  for (int layer = 0; layer < kLayerNumber; layer++) {
    const bool is_interface_endcap = (layer == kRotatingSlabIndex || layer == kRotatingSlabIndex + 1);
    const Eigen::Vector<double, 3> ring_coordinate{
        kCoreHalfWidth, is_interface_endcap ? interface_ring_half_width : kStaticRingHalfWidth, kFarfieldHalfWidth};
    axis_point_tag(layer) = gmsh::model::geo::addPoint(0.0, 0.0, axial_coordinate(layer));
    for (int ring = 0; ring < 3; ring++) {
      for (int i = 0; i < 4; i++) {
        point_tag(i, ring, layer) =
            gmsh::model::geo::addPoint(point_direction(i, 0) * ring_coordinate(ring),
                                       point_direction(i, 1) * ring_coordinate(ring), axial_coordinate(layer));
      }
    }
  }
  // Keep circular arcs exclusively on the two sliding cylinder endcaps.
  for (int layer = 0; layer < kLayerNumber; layer++) {
    const bool is_interface_endcap = (layer == kRotatingSlabIndex || layer == kRotatingSlabIndex + 1);
    for (int i = 0; i < 4; i++) {
      const int next = (i + 1) % 4;
      for (int ring = 0; ring < 3; ring++) {
        if (ring == 1 && is_interface_endcap) {
          circumferential_line_tag(i, ring, layer) = gmsh::model::geo::addCircleArc(
              point_tag(i, ring, layer), axis_point_tag(layer), point_tag(next, ring, layer));
        } else {
          circumferential_line_tag(i, ring, layer) =
              gmsh::model::geo::addLine(point_tag(i, ring, layer), point_tag(next, ring, layer));
        }
        gmsh::model::geo::mesh::setTransfiniteCurve(circumferential_line_tag(i, ring, layer),
                                                    kCircumferentialCellsPerQuadrant + 1);
      }
      for (int ring = 0; ring < 2; ring++) {
        radial_line_tag(i, ring, layer) =
            gmsh::model::geo::addLine(point_tag(i, ring, layer), point_tag(i, ring + 1, layer));
        gmsh::model::geo::mesh::setTransfiniteCurve(radial_line_tag(i, ring, layer), radial_cells(ring) + 1);
      }
    }
    // A central square avoids degenerate hexahedra on the rotation axis.
    const int center_curve_loop_tag =
        gmsh::model::geo::addCurveLoop({circumferential_line_tag(0, 0, layer), circumferential_line_tag(1, 0, layer),
                                        circumferential_line_tag(2, 0, layer), circumferential_line_tag(3, 0, layer)});
    plane_surface_tag(0, layer) = gmsh::model::geo::addPlaneSurface({center_curve_loop_tag});
    for (int ring = 0; ring < 2; ring++) {
      for (int i = 0; i < 4; i++) {
        const int next = (i + 1) % 4;
        const int curve_loop_tag = gmsh::model::geo::addCurveLoop(
            {circumferential_line_tag(i, ring + 1, layer), -radial_line_tag(next, ring, layer),
             -circumferential_line_tag(i, ring, layer), radial_line_tag(i, ring, layer)});
        plane_surface_tag(1 + 4 * ring + i, layer) = gmsh::model::geo::addPlaneSurface({curve_loop_tag});
      }
    }
  }
  // Shared initial faces let the mesh reader identify both cylindrical and endcap sliding interfaces.
  for (int layer = 0; layer < kSlabNumber; layer++) {
    for (int ring = 0; ring < 3; ring++) {
      for (int i = 0; i < 4; i++) {
        axial_line_tag(i, ring, layer) =
            gmsh::model::geo::addLine(point_tag(i, ring, layer), point_tag(i, ring, layer + 1));
        gmsh::model::geo::mesh::setTransfiniteCurve(axial_line_tag(i, ring, layer), axial_cells(layer) + 1);
      }
    }
    const bool has_curved_ring = (layer >= kRotatingSlabIndex - 1 && layer <= kRotatingSlabIndex + 1);
    for (int ring = 0; ring < 3; ring++) {
      for (int i = 0; i < 4; i++) {
        const int next = (i + 1) % 4;
        const int curve_loop_tag = gmsh::model::geo::addCurveLoop(
            {circumferential_line_tag(i, ring, layer), axial_line_tag(next, ring, layer),
             -circumferential_line_tag(i, ring, layer + 1), -axial_line_tag(i, ring, layer)});
        if (ring == 1 && has_curved_ring) {
          circumferential_surface_tag(i, ring, layer) = gmsh::model::geo::addSurfaceFilling({curve_loop_tag});
        } else {
          circumferential_surface_tag(i, ring, layer) = gmsh::model::geo::addPlaneSurface({curve_loop_tag});
        }
      }
    }
    for (int ring = 0; ring < 2; ring++) {
      for (int i = 0; i < 4; i++) {
        const int curve_loop_tag =
            gmsh::model::geo::addCurveLoop({radial_line_tag(i, ring, layer), axial_line_tag(i, ring + 1, layer),
                                            -radial_line_tag(i, ring, layer + 1), -axial_line_tag(i, ring, layer)});
        radial_surface_tag(i, ring, layer) = gmsh::model::geo::addPlaneSurface({curve_loop_tag});
      }
    }
    const int center_surface_loop_tag = gmsh::model::geo::addSurfaceLoop(
        {plane_surface_tag(0, layer), plane_surface_tag(0, layer + 1), circumferential_surface_tag(0, 0, layer),
         circumferential_surface_tag(1, 0, layer), circumferential_surface_tag(2, 0, layer),
         circumferential_surface_tag(3, 0, layer)});
    physical_group_tag[layer == kRotatingSlabIndex ? 3 : 2].emplace_back(
        gmsh::model::geo::addVolume({center_surface_loop_tag}));
    for (int ring = 0; ring < 2; ring++) {
      for (int i = 0; i < 4; i++) {
        const int next = (i + 1) % 4;
        const int surface_loop_tag = gmsh::model::geo::addSurfaceLoop(
            {plane_surface_tag(1 + 4 * ring + i, layer), plane_surface_tag(1 + 4 * ring + i, layer + 1),
             circumferential_surface_tag(i, ring, layer), circumferential_surface_tag(i, ring + 1, layer),
             radial_surface_tag(i, ring, layer), radial_surface_tag(next, ring, layer)});
        physical_group_tag[layer == kRotatingSlabIndex && ring == 0 ? 3 : 2].emplace_back(
            gmsh::model::geo::addVolume({surface_loop_tag}));
      }
    }
  }
  gmsh::vectorpair surface_tag;
  gmsh::model::geo::synchronize();
  gmsh::model::getEntities(surface_tag, 2);
  for (const auto& [dimension, tag] : surface_tag) {
    static_cast<void>(dimension);
    gmsh::model::mesh::setTransfiniteSurface(tag);
    gmsh::model::mesh::setRecombine(2, tag);
  }
  for (int layer = 0; layer < kSlabNumber; layer++) {
    for (int i = 0; i < 4; i++) {
      physical_group_tag[0].emplace_back(circumferential_surface_tag(i, 2, layer));
    }
  }
  for (int i = 0; i < 9; i++) {
    physical_group_tag[1].emplace_back(plane_surface_tag(i, 0));
    physical_group_tag[1].emplace_back(plane_surface_tag(i, kLayerNumber - 1));
  }
  for (int group = 2; group < 4; group++) {
    for (const int tag : physical_group_tag[static_cast<std::size_t>(group)]) {
      gmsh::model::mesh::setTransfiniteVolume(tag);
    }
  }
  gmsh::model::addPhysicalGroup(2, physical_group_tag[0], 1, "bc-1");
  gmsh::model::addPhysicalGroup(2, physical_group_tag[1], 2, "bc-2");
  gmsh::model::addPhysicalGroup(3, physical_group_tag[2], 3, "vc-1");
  gmsh::model::addPhysicalGroup(3, physical_group_tag[3], 4, "rc-1");
}

void generateMesh(const std::filesystem::path& mesh_file_path) {
  generateGeometry();
  gmsh::model::mesh::generate(SimulationControl::kDimension);
  gmsh::model::mesh::setOrder(SimulationControl::kPolynomialOrder);
  if constexpr (SimulationControl::kPolynomialOrder > 1) {
    gmsh::model::mesh::optimize("HighOrder");
  }
  gmsh::write(mesh_file_path);
}

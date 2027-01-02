/**
 * @file ReadControl.cpp
 * @brief The header file of ReadControl.
 *
 * @author Yufei.Liu, Calm.Liu@outlook.com
 * @date 2023-11-06
 *
 * @version 0.1.0
 * @copyright Copyright (c) 2022 - 2027 by SubrosaDG developers. All rights reserved.
 * SubrosaDG is free software and is distributed under the MIT license.
 */

#ifndef SUBROSA_DG_READ_CONTROL_CPP_
#define SUBROSA_DG_READ_CONTROL_CPP_

#include <gmsh.h>

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <inplace_vector>
#include <span>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "Mesh/BasisFunction.cpp"
#include "Mesh/Polynomial.cpp"
#include "Mesh/Quadrature.cpp"
#include "Solver/SimulationControl.cpp"
#include "Utils/BasicDataType.cpp"
#include "Utils/Concept.cpp"
#include "Utils/Enum.cpp"
#include "Utils/MassOperator.cpp"
#include "Utils/Transformation.cpp"
#include "Utils/WorkGroup.cpp"

namespace SubrosaDG {

struct PhysicalInformation {
  Isize dimension_;
  std::string name_;
  InteriorConditionEnum interior_condition_type_;
  BoundaryConditionEnum boundary_condition_type_;

  std::vector<Isize> line_boundary_index_;
  std::vector<Isize> triangle_boundary_index_;
  std::vector<Isize> quadrangle_boundary_index_;

  template <ElementEnum ElementType, typename Self>
  [[nodiscard]] constexpr decltype(auto) getBoundaryIndex(this Self&& self) {
    using enum ElementEnum;
    if constexpr (ElementType == Line) {
      return std::forward_like<Self>(self.line_boundary_index_);
    } else if constexpr (ElementType == Triangle) {
      return std::forward_like<Self>(self.triangle_boundary_index_);
    } else if constexpr (ElementType == Quadrangle) {
      return std::forward_like<Self>(self.quadrangle_boundary_index_);
    } else {
      static_assert(false, "Unsupported boundary ElementEnum.");
    }
  }
};

struct PerElementPhysicalInformation {
  Isize gmsh_physical_index_;
  Isize element_index_;
};

struct MeshPhysical {
  Isize number_{0};
  std::vector<PhysicalInformation> information_;
  std::unordered_map<Isize, PerElementPhysicalInformation> gmsh_tag_to_element_physical_information_;

  void getInformation() {
    std::vector<std::pair<int, int>> dim_tags;
    gmsh::model::getPhysicalGroups(dim_tags);
    this->number_ = static_cast<Isize>(dim_tags.size());
    this->information_.resize(dim_tags.size());
    for (Isize i = 0; i < this->number_; i++) {
      const auto [physical_dimension, physical_tag] = dim_tags[static_cast<Usize>(i)];
      std::string name;
      gmsh::model::getPhysicalName(physical_dimension, physical_tag, name);
      this->information_[static_cast<Usize>(i)].dimension_ = physical_dimension;
      this->information_[static_cast<Usize>(i)].name_ = name;
      std::vector<int> entity_tags;
      gmsh::model::getEntitiesForPhysicalGroup(physical_dimension, physical_tag, entity_tags);
      for (const int entity_tag : entity_tags) {
        std::vector<int> element_types;
        std::vector<std::vector<std::size_t>> element_tags;
        std::vector<std::vector<std::size_t>> node_tags;
        gmsh::model::mesh::getElements(element_types, element_tags, node_tags, physical_dimension, entity_tag);
        for (Usize j = 0; j < element_types.size(); j++) {
          for (const std::size_t element_tag : element_tags[j]) {
            this->gmsh_tag_to_element_physical_information_[static_cast<Isize>(element_tag)].gmsh_physical_index_ =
                physical_tag;
          }
        }
      }
    }
  }
};

struct AdjacencyParentRecord {
  Isize gmsh_tag_{0};
  Isize adjacency_sequence_{0};
  Isize gmsh_type_{0};
  InteriorConditionEnum interior_condition_type_{InteriorConditionEnum::Static};
};

template <typename AdjacencyElementTrait>
struct PerAdjacencyElementInformation {
  bool is_recorded_{false};
  Isize right_rotation_{0};
  Isize gmsh_tag_{0};
  std::array<Isize, AdjacencyElementTrait::kAllNodeNumber> node_tag_;
  // Second parent's face node ordering, used when splitting static/rotate sliding interfaces.
  std::array<Isize, AdjacencyElementTrait::kAllNodeNumber> right_node_tag_;
  std::inplace_vector<AdjacencyParentRecord, 2> parents_;
};

template <typename AdjacencyElementTrait>
struct AdjacencyElementMeshSupplemental {
  std::vector<Isize> interior_static_tag_;
  std::vector<Isize> interior_rotate_tag_;
  std::vector<Isize> boundary_static_tag_;
  std::vector<Isize> boundary_rotate_tag_;
  std::vector<Isize> interface_tag_;

  std::unordered_map<Isize, PerAdjacencyElementInformation<AdjacencyElementTrait>> information_map_;

  template <Is1dElement VolumeElementTrait>
  inline void getAdjacencyElementPerVolumeInformationMap(const MeshPhysical& physical)
    requires Is0dElement<AdjacencyElementTrait>;

  template <Is2dElement VolumeElementTrait>
  inline void getAdjacencyElementPerVolumeInformationMap(const MeshPhysical& physical)
    requires Is1dElement<AdjacencyElementTrait>;

  template <Is3dElement VolumeElementTrait>
  inline void getAdjacencyElementPerVolumeInformationMap(const MeshPhysical& physical)
    requires Is2dElement<AdjacencyElementTrait>;

  inline void fixAdjacencyElementInformationMap(const MeshPhysical& physical)
    requires Is0dElement<AdjacencyElementTrait>;

  inline void fixAdjacencyElementInformationMap(const MeshPhysical& physical)
    requires Is1dElement<AdjacencyElementTrait>;

  inline void fixAdjacencyElementInformationMap(const MeshPhysical& physical)
    requires Is2dElement<AdjacencyElementTrait>;

  template <MeshModelEnum MeshModelType>
  inline void getAdjacencyElementMeshSupplemental(const MeshPhysical& physical);

  inline void sortAdjacencyElementTag(const MeshPhysical& physical);
};

template <typename AdjacencyElementTrait>
struct AdjacencyElementMesh;

struct InterfaceRotationFrame {
  Eigen::Vector<Real, 3> center_{Eigen::Vector<Real, 3>::Zero()};
  Eigen::Vector<Real, 3> axis_{0.0_r, 0.0_r, 1.0_r};
  Eigen::Vector<Real, 3> transverse_x_{1.0_r, 0.0_r, 0.0_r};
  Eigen::Vector<Real, 3> transverse_y_{0.0_r, 1.0_r, 0.0_r};

  void set(const Eigen::Vector<Real, 3>& rotation_center, const Eigen::Vector<Real, 3>& rotation_axis) {
    this->center_ = rotation_center;
    this->axis_ = rotation_axis;
    this->transverse_x_ = rotation_axis.unitOrthogonal();
    this->transverse_y_ = rotation_axis.cross(this->transverse_x_);
  }
};

#ifdef SUBROSA_DG_GPU
struct InterfaceRotationFrameDevice {
  Device::StaticVector<Real, 3> center_;
  Device::StaticVector<Real, 3> axis_;
  Device::StaticVector<Real, 3> transverse_x_;
  Device::StaticVector<Real, 3> transverse_y_;

  void transferInterfaceRotationFrameToDevice(const InterfaceRotationFrame& interface_rotation_frame) {
    for (Isize m = 0; m < 3; m++) {
      this->center_(m) = interface_rotation_frame.center_(m);
      this->axis_(m) = interface_rotation_frame.axis_(m);
      this->transverse_x_(m) = interface_rotation_frame.transverse_x_(m);
      this->transverse_y_(m) = interface_rotation_frame.transverse_y_(m);
    }
  }
};
#endif  // SUBROSA_DG_GPU

struct InterfaceElementRange {
  InterfaceSurfaceEnum surface_type_;
  Real surface_coordinate_;
  Real element_bound_lower_;
  Real element_bound_upper_;
  Real quadrature_bound_lower_;
  Real quadrature_bound_upper_;
  Real theta_center_;
  Real cos_half_angle_;
};

template <typename AdjacencyElementTrait>
struct AdjacencyElementInterfaceCandidateCache {
  std::vector<InterfaceElementRange> element_range_;
  std::vector<std::vector<Isize>> surface_static_interface_index_;

  template <int PointNumber>
  [[nodiscard]] inline static Real computeMinimumRadius(
      const Eigen::Matrix<Real, 2, PointNumber>& projected_control_coordinate);

  template <int PointNumber>
  inline static void computeAngularEnvelope(const Eigen::Matrix<Real, 2, PointNumber>& projected_control_coordinate,
                                            /*const*/ Real minimum_radius, Real& theta_center, Real& cos_half_angle);

  [[nodiscard]] inline static Eigen::Matrix<Real, AdjacencyElementTrait::kAllNodeNumber,
                                            AdjacencyElementTrait::kAllNodeNumber>
  computeBernsteinInverse(const Eigen::Matrix<Real, AdjacencyElementTrait::kDimension,
                                              AdjacencyElementTrait::kAllNodeNumber>& lagrange_node_coordinate);

  inline void computeElementRange(const AdjacencyElementMesh<AdjacencyElementTrait>& mesh,
                                  const InterfaceRotationFrame& rotation_frame);

  inline void groupInterfaceSurface(const AdjacencyElementMesh<AdjacencyElementTrait>& mesh);

  inline void buildCandidateCache(AdjacencyElementMesh<AdjacencyElementTrait>& mesh);

  inline void compute(AdjacencyElementMesh<AdjacencyElementTrait>& mesh,
                      const Eigen::Vector<Real, AdjacencyElementTrait::kDimension + 1>& rotation_center,
                      const Eigen::Vector<Real, 3>& rotation_axis);
};

template <typename ElementTrait>
struct ElementMesh {
  Isize number_{0};
  Eigen::Array<Eigen::Vector<Real, ElementTrait::kQuadratureNumber>, Eigen::Dynamic, 1>
      jacobian_determinant_multiply_weight_;
};

#ifdef SUBROSA_DG_GPU
template <typename ElementTrait>
struct ElementMeshDevice {
  Isize number_{0};
  Device::Array<Real, ElementTrait::kQuadratureNumber> jacobian_determinant_multiply_weight_;

  void transferElementMeshToDevice(const ElementMesh<ElementTrait>& element_mesh) {
    this->number_ = element_mesh.number_;
    if (this->number_ == 0) {
      return;
    }
    Utils::transferToDevice(element_mesh.jacobian_determinant_multiply_weight_,
                            this->jacobian_determinant_multiply_weight_);
  }
};
#endif  // SUBROSA_DG_GPU

template <int Dimension>
struct AffineGeometryMetrics {
  Eigen::Matrix<double, Dimension, Dimension> mean_cofactor_{Eigen::Matrix<double, Dimension, Dimension>::Zero()};
  double mean_determinant_{0.0};
  double min_determinant_{0.0};
  double jacobian_variation_{1.0};
  double discrete_gcl_error_{1.0};
};

template <typename VolumeElementTrait>
struct VolumeElementAffineGeometryData {};

template <typename VolumeElementTrait>
  requires SupportsAffineGeometry<VolumeElementTrait>
struct VolumeElementAffineGeometryData<VolumeElementTrait> {
  // Constant cofactor C_E = |J_E| J_E^{-T} (d x d), determinant |J_E|, and inverse |J_E|^{-1}, sized by
  // affine_number_.
  Eigen::Array<Eigen::Matrix<Real, VolumeElementTrait::kDimension, VolumeElementTrait::kDimension>, Eigen::Dynamic, 1>
      affine_jacobian_cofactor_;
  Eigen::Array<Real, Eigen::Dynamic, 1> affine_jacobian_determinant_;
  Eigen::Array<Real, Eigen::Dynamic, 1> affine_inverse_jacobian_determinant_;
  // Initial constant cofactor for rotating affine elements, sized by rotate_affine_number_.
  Eigen::Array<Eigen::Matrix<Real, VolumeElementTrait::kDimension, VolumeElementTrait::kDimension>, Eigen::Dynamic, 1>
      affine_jacobian_cofactor_initial_;
};

#ifdef SUBROSA_DG_GPU
template <typename VolumeElementTrait>
struct VolumeElementAffineGeometryDataDevice {
  void transferAffineGeometryDataToDevice(
      [[maybe_unused]] const VolumeElementAffineGeometryData<VolumeElementTrait>& affine_geometry_data) {}
};

template <typename VolumeElementTrait>
  requires SupportsAffineGeometry<VolumeElementTrait>
struct VolumeElementAffineGeometryDataDevice<VolumeElementTrait> {
  Device::Array<Real, VolumeElementTrait::kDimension, VolumeElementTrait::kDimension> affine_jacobian_cofactor_;
  Device::Array<Real> affine_jacobian_determinant_;
  Device::Array<Real> affine_inverse_jacobian_determinant_;
  Device::Array<Real, VolumeElementTrait::kDimension, VolumeElementTrait::kDimension> affine_jacobian_cofactor_initial_;

  void transferAffineGeometryDataToDevice(
      const VolumeElementAffineGeometryData<VolumeElementTrait>& affine_geometry_data) {
    Utils::transferToDevice(affine_geometry_data.affine_jacobian_cofactor_, this->affine_jacobian_cofactor_);
    Utils::transferToDevice(affine_geometry_data.affine_jacobian_determinant_, this->affine_jacobian_determinant_);
    Utils::transferToDevice(affine_geometry_data.affine_inverse_jacobian_determinant_,
                            this->affine_inverse_jacobian_determinant_);
    Utils::transferToDevice(affine_geometry_data.affine_jacobian_cofactor_initial_,
                            this->affine_jacobian_cofactor_initial_);
  }
};
#endif  // SUBROSA_DG_GPU

// 4-segment symmetric layout: [Static-Affine | Static-NonAffine | Rotate-NonAffine | Rotate-Affine].
struct VolumeElementBucketLayout {
  Isize static_affine_number_{0};
  Isize static_non_affine_number_{0};
  Isize rotate_non_affine_number_{0};
  Isize rotate_affine_number_{0};
  Isize non_affine_number_{0};
  Isize affine_number_{0};

  [[nodiscard]] constexpr VolumeElementBucketLayout bucketLayout() const { return *this; }

  [[nodiscard]] constexpr bool isAffineElement(const Isize element_index) const {
    return (element_index < this->static_affine_number_) ||
           (element_index >= this->static_affine_number_ + this->non_affine_number_);
  }

  [[nodiscard]] constexpr Isize getAffineIndex(const Isize element_index) const {
    return (element_index < this->static_affine_number_) ? element_index : (element_index - this->non_affine_number_);
  }

  [[nodiscard]] constexpr Isize getNonAffineIndex(const Isize element_index) const {
    return element_index - this->static_affine_number_;
  }

  [[nodiscard]] constexpr ElementBucketRange nonAffineBucket() const {
    return ElementBucketRange{
        .global_offset_ = this->static_affine_number_,
        .bucket_offset_ = 0,
        .count_ = this->non_affine_number_,
    };
  }

  template <typename Callback>
  void forEachAffineBucket(Callback&& callback) const {
    if (this->affine_number_ == 0) {
      return;
    }
    if (this->non_affine_number_ == 0) {
      callback(ElementBucketRange{
          .global_offset_ = 0,
          .bucket_offset_ = 0,
          .count_ = this->affine_number_,
      });
      return;
    }
    if (this->static_affine_number_ > 0) {
      callback(ElementBucketRange{
          .global_offset_ = 0,
          .bucket_offset_ = 0,
          .count_ = this->static_affine_number_,
      });
    }
    if (this->rotate_affine_number_ > 0) {
      callback(ElementBucketRange{
          .global_offset_ = this->static_affine_number_ + this->non_affine_number_,
          .bucket_offset_ = this->static_affine_number_,
          .count_ = this->rotate_affine_number_,
      });
    }
  }
};

template <typename VolumeElementTrait>
struct VolumeElementMassData {
  // Dense per-element mass matrix inverse for non-Recursive-Woodbury element types, sized by non_affine_number_.
  Eigen::Array<Eigen::Matrix<Real, VolumeElementTrait::kBasisFunctionNumber, VolumeElementTrait::kBasisFunctionNumber>,
               Eigen::Dynamic, 1>
      local_mass_matrix_inverse_;
};

template <typename VolumeElementTrait>
  requires UsesRecursiveWoodburyMassInverse<VolumeElementTrait>
struct VolumeElementMassData<VolumeElementTrait> {
  // Packed lower-triangular Recursive Woodbury factors for non-affine elements, sized by non_affine_number_.
  Eigen::Array<Eigen::Vector<Real, RecursiveWoodburyLayout<VolumeElementTrait>::kBaseScalars>, Eigen::Dynamic, 1>
      recursive_woodbury_factor_;
  // Packed lower-triangular face lifting operators H_f = E_f^T M_Q^{-1} E_f for non-affine elements;
  // populated only for NS BR2 meshes (empty for Euler and BR1).
  Eigen::Array<Eigen::Vector<Real, RecursiveWoodburyLayout<VolumeElementTrait>::kFaceOperatorScalars>, Eigen::Dynamic,
               1>
      recursive_woodbury_face_operator_;
};

#ifdef SUBROSA_DG_GPU
template <typename VolumeElementTrait>
struct VolumeElementMassDataDevice {
  Device::Array<Real, VolumeElementTrait::kBasisFunctionNumber, VolumeElementTrait::kBasisFunctionNumber>
      local_mass_matrix_inverse_;

  void transferMassDataToDevice(const VolumeElementMassData<VolumeElementTrait>& mass_data) {
    Utils::transferToDevice(mass_data.local_mass_matrix_inverse_, this->local_mass_matrix_inverse_);
  }
};

template <typename VolumeElementTrait>
  requires UsesRecursiveWoodburyMassInverse<VolumeElementTrait>
struct VolumeElementMassDataDevice<VolumeElementTrait> {
  Device::Array<Real, RecursiveWoodburyLayout<VolumeElementTrait>::kBaseScalars> recursive_woodbury_factor_;
  Device::Array<Real, RecursiveWoodburyLayout<VolumeElementTrait>::kFaceOperatorScalars>
      recursive_woodbury_face_operator_;

  void transferMassDataToDevice(const VolumeElementMassData<VolumeElementTrait>& mass_data) {
    Utils::transferToDevice(mass_data.recursive_woodbury_factor_, this->recursive_woodbury_factor_);
    Utils::transferToDevice(mass_data.recursive_woodbury_face_operator_, this->recursive_woodbury_face_operator_);
  }
};
#endif  // SUBROSA_DG_GPU

template <typename VolumeElementTrait>
struct VolumeElementMesh : ElementMesh<VolumeElementTrait>,
                           ElementQuadrature<VolumeElementTrait>,
                           VolumeElementBasisFunction<VolumeElementTrait>,
                           VolumeElementBucketLayout,
                           VolumeElementAffineGeometryData<VolumeElementTrait>,
                           VolumeElementMassData<VolumeElementTrait> {
  Isize static_number_{0};
  Isize rotate_number_{0};

  Eigen::Array<Eigen::Matrix<Real, VolumeElementTrait::kDimension, VolumeElementTrait::kAllNodeNumber>, Eigen::Dynamic,
               1>
      node_coordinate_;
  Eigen::Array<Eigen::Matrix<Real, VolumeElementTrait::kDimension, VolumeElementTrait::kQuadratureNumber>,
               Eigen::Dynamic, 1>
      quadrature_node_coordinate_;
  // Sized by non_affine_number_ when SupportsAffineGeometry, otherwise number_.
  Eigen::Array<Eigen::Matrix<Real, VolumeElementTrait::kDimension,
                             VolumeElementTrait::kDimension * VolumeElementTrait::kQuadratureNumber>,
               Eigen::Dynamic, 1>
      jacobian_transpose_inverse_multiply_determinant_and_weight_;
  // Outward unit normals at all face quadrature points; populated only for NS meshes (empty for Euler).
  Eigen::Array<Eigen::Matrix<Real, VolumeElementTrait::kDimension, VolumeElementTrait::kAllAdjacencyQuadratureNumber>,
               Eigen::Dynamic, 1>
      adjacency_normal_vector_;
  // Per-face integer BR2 stabilization multiplier m_{E,f} (eta_{E,f} = kBR2StabilizationMultiplier * m_{E,f});
  // populated only for hybrid NS BR2 element types whose face count is below the mesh maximum.
  Eigen::Array<Eigen::Vector<std::uint8_t, VolumeElementTrait::kAdjacencyNumber>, Eigen::Dynamic, 1>
      br2_face_multiplier_;

  // node_coordinate_initial_ and adjacency_normal_vector_initial_ are sized by rotate_number_
  // (indexed by element_index - static_number_); jacobian_transpose_inverse_..._initial_ is sized by
  // rotate_non_affine_number_ (indexed by element_index - static_number_ for rotating non-affine elements).
  Eigen::Array<Eigen::Matrix<Real, VolumeElementTrait::kDimension, VolumeElementTrait::kAllNodeNumber>, Eigen::Dynamic,
               1>
      node_coordinate_initial_;
  Eigen::Array<Eigen::Matrix<Real, VolumeElementTrait::kDimension,
                             VolumeElementTrait::kDimension * VolumeElementTrait::kQuadratureNumber>,
               Eigen::Dynamic, 1>
      jacobian_transpose_inverse_multiply_determinant_and_weight_initial_;
  Eigen::Array<Eigen::Matrix<Real, VolumeElementTrait::kDimension, VolumeElementTrait::kAllAdjacencyQuadratureNumber>,
               Eigen::Dynamic, 1>
      adjacency_normal_vector_initial_;

  static inline void reorderVolumeElementIndicesByHilbert(
      std::vector<std::size_t>& source_indices, std::span<const std::size_t> element_tags,
      std::span<const std::size_t> node_tags,
      const Eigen::Matrix<Real, VolumeElementTrait::kDimension, Eigen::Dynamic>& node_coordinate);

  [[nodiscard]] inline AffineGeometryMetrics<VolumeElementTrait::kDimension> evaluateAffineGeometryMetrics(
      const Eigen::Matrix<Real, VolumeElementTrait::kDimension, VolumeElementTrait::kBasisFunctionNumber>&
          gmsh_node_coordinate,
      bool compute_gcl_error = false, double variation_tolerance = 0.0) const
    requires SupportsAffineGeometry<VolumeElementTrait>;

  [[nodiscard]] inline std::vector<std::uint8_t> classifyAffineVolumeElements(
      std::span<const std::size_t> node_tags,
      const Eigen::Matrix<Real, VolumeElementTrait::kDimension, Eigen::Dynamic>& node_coordinate) const
    requires SupportsAffineGeometry<VolumeElementTrait>;

  static inline void demoteSmallAffineBuckets(std::vector<std::size_t>& static_affine_index,
                                              std::vector<std::size_t>& static_non_affine_index,
                                              std::vector<std::size_t>& rotate_non_affine_index,
                                              std::vector<std::size_t>& rotate_affine_index);

  static inline void alignBucketsToAoSoA(
      std::vector<std::size_t>& static_affine_index, std::vector<std::size_t>& static_non_affine_index,
      std::vector<std::size_t>& rotate_non_affine_index, std::vector<std::size_t>& rotate_affine_index,
      std::span<const std::size_t> element_tags, std::span<const std::size_t> node_tags,
      const Eigen::Matrix<Real, VolumeElementTrait::kDimension, Eigen::Dynamic>& node_coordinate);

  inline void getVolumeElementMesh(
      const Eigen::Matrix<Real, VolumeElementTrait::kDimension, Eigen::Dynamic>& node_coordinate,
      MeshPhysical& physical, /*const*/ bool build_recursive_woodbury_face_operator = false);

  inline void computeVolumeElementQuadratureNodeCoordinate();

  inline void computeVolumeElementJacobian();

  template <bool HasAdjacencyNormal>
  inline void rotateVolumeElementGeometry(
      const Eigen::Matrix<Real, VolumeElementTrait::kDimension, VolumeElementTrait::kDimension>& rotation_matrix);

  inline void computeVolumeElementLocalMassMatrixInverse(
      /*const*/ bool build_recursive_woodbury_face_operator = false);
};

#ifdef SUBROSA_DG_GPU
template <typename VolumeElementTrait>
struct VolumeElementMeshDevice : ElementMeshDevice<VolumeElementTrait>,
                                 VolumeElementBasisFunctionDevice<VolumeElementTrait>,
                                 VolumeElementBucketLayout,
                                 VolumeElementAffineGeometryDataDevice<VolumeElementTrait>,
                                 VolumeElementMassDataDevice<VolumeElementTrait> {
  Isize static_number_{0};
  Isize rotate_number_{0};

  Device::Array<Real, VolumeElementTrait::kDimension,
                VolumeElementTrait::kDimension * VolumeElementTrait::kQuadratureNumber>
      jacobian_transpose_inverse_multiply_determinant_and_weight_;
  Device::FaceContiguousArray<Real, VolumeElementTrait, VolumeElementTrait::kDimension> adjacency_normal_vector_;
  Device::Array<std::uint8_t, VolumeElementTrait::kAdjacencyNumber> br2_face_multiplier_;

  // Sized by rotate_number_ (node_coordinate_initial_, adjacency_normal_vector_initial_) or rotate_non_affine_number_
  // (jacobian_transpose_inverse_..._initial_).
  Device::Array<Real, VolumeElementTrait::kDimension, VolumeElementTrait::kAllNodeNumber> node_coordinate_initial_;
  Device::Array<Real, VolumeElementTrait::kDimension,
                VolumeElementTrait::kDimension * VolumeElementTrait::kQuadratureNumber>
      jacobian_transpose_inverse_multiply_determinant_and_weight_initial_;
  Device::FaceContiguousArray<Real, VolumeElementTrait, VolumeElementTrait::kDimension>
      adjacency_normal_vector_initial_;

  [[nodiscard]] [[gnu::always_inline]] static inline Device::StaticMatrix<Real, VolumeElementTrait::kDimension,
                                                                          VolumeElementTrait::kDimension>
  loadRotationMatrix(
      /*const*/ Device::DenseMatrixView<const Real, VolumeElementTrait::kDimension, VolumeElementTrait::kDimension>
          rotation_matrix_view);

  template <typename SourceMatrixView, typename DestinationMatrixView>
  [[gnu::always_inline]] static inline void rotateMatrixColumns(
      const Device::StaticMatrix<Real, VolumeElementTrait::kDimension, VolumeElementTrait::kDimension>& rotation,
      /*const*/ SourceMatrixView source, /*const*/ DestinationMatrixView destination, /*const*/ Isize column_begin,
      /*const*/ Isize column_end, /*const*/ Isize column_stride);

  template <int ThreadPerElement>
  [[gnu::always_inline]] static inline void rotateAdjacencyNormals(
      const Device::StaticMatrix<Real, VolumeElementTrait::kDimension, VolumeElementTrait::kDimension>& rotation,
      /*const*/
      Device::FaceContiguousArrayView<const Real, VolumeElementTrait, VolumeElementTrait::kDimension>
          adjacency_normal_initial_array,
      /*const*/
      Device::FaceContiguousArrayView<Real, VolumeElementTrait, VolumeElementTrait::kDimension>
          adjacency_normal_current_array,
      /*const*/ Isize rotate_index, /*const*/ Isize element_index, /*const*/ Isize local_thread);

  template <bool HasAdjacencyNormal>
  inline void rotateVolumeElementGeometry(
      const Device::Matrix<Real, VolumeElementTrait::kDimension, VolumeElementTrait::kDimension>& rotation_matrix);

  void transferVolumeElementMeshToDevice(const VolumeElementMesh<VolumeElementTrait>& volume_element_mesh) {
    this->static_number_ = volume_element_mesh.static_number_;
    this->rotate_number_ = volume_element_mesh.rotate_number_;
    static_cast<VolumeElementBucketLayout&>(*this) = volume_element_mesh.bucketLayout();
    this->ElementMeshDevice<VolumeElementTrait>::transferElementMeshToDevice(
        static_cast<const ElementMesh<VolumeElementTrait>&>(volume_element_mesh));
    this->VolumeElementBasisFunctionDevice<VolumeElementTrait>::transferVolumeElementBasisFunctionToDevice(
        static_cast<const VolumeElementBasisFunction<VolumeElementTrait>&>(volume_element_mesh));
    this->VolumeElementAffineGeometryDataDevice<VolumeElementTrait>::transferAffineGeometryDataToDevice(
        static_cast<const VolumeElementAffineGeometryData<VolumeElementTrait>&>(volume_element_mesh));
    this->VolumeElementMassDataDevice<VolumeElementTrait>::transferMassDataToDevice(
        static_cast<const VolumeElementMassData<VolumeElementTrait>&>(volume_element_mesh));
    Utils::transferToDevice(volume_element_mesh.jacobian_transpose_inverse_multiply_determinant_and_weight_,
                            this->jacobian_transpose_inverse_multiply_determinant_and_weight_);
    Utils::transferToDevice(volume_element_mesh.adjacency_normal_vector_, this->adjacency_normal_vector_);
    Utils::transferToDevice(volume_element_mesh.br2_face_multiplier_, this->br2_face_multiplier_);
    Utils::transferToDevice(volume_element_mesh.node_coordinate_initial_, this->node_coordinate_initial_);
    Utils::transferToDevice(volume_element_mesh.jacobian_transpose_inverse_multiply_determinant_and_weight_initial_,
                            this->jacobian_transpose_inverse_multiply_determinant_and_weight_initial_);
    Utils::transferToDevice(volume_element_mesh.adjacency_normal_vector_initial_,
                            this->adjacency_normal_vector_initial_);
  }
};
#endif  // SUBROSA_DG_GPU

struct AdjacencyParent {
  Isize index_{0};
  Isize adjacency_sequence_{0};
  Isize gmsh_type_{0};
};

template <typename AdjacencyElementTrait>
struct AdjacencyElementMesh : ElementMesh<AdjacencyElementTrait>,
                              ElementQuadrature<AdjacencyElementTrait>,
                              AdjacencyElementBasisFunction<AdjacencyElementTrait> {
  Isize interior_number_{0};
  Isize boundary_number_{0};
  Isize interface_number_{0};

  Isize interior_static_number_{0};
  Isize boundary_static_number_{0};

  Isize rotate_number_{0};
  Isize interior_rotate_number_{0};
  Isize boundary_rotate_number_{0};

  Eigen::Array<Isize, Eigen::Dynamic, 1> gmsh_physical_index_;
  Eigen::Array<Eigen::Vector<Isize, AdjacencyElementTrait::kAllNodeNumber>, Eigen::Dynamic, 1> node_tag_;
  Eigen::Array<Eigen::Matrix<Real, AdjacencyElementTrait::kDimension + 1, AdjacencyElementTrait::kAllNodeNumber>,
               Eigen::Dynamic, 1>
      node_coordinate_;
  Eigen::Array<Eigen::Matrix<Real, AdjacencyElementTrait::kDimension + 1, AdjacencyElementTrait::kQuadratureNumber>,
               Eigen::Dynamic, 1>
      quadrature_node_coordinate_;
  Eigen::Array<Isize, Eigen::Dynamic, 1> adjacency_right_rotation_;
  Eigen::Array<BoundaryConditionEnum, Eigen::Dynamic, 1> boundary_condition_type_;
  Eigen::Array<AdjacencyParent, Eigen::Dynamic, 1> left_parent_;
  Eigen::Array<AdjacencyParent, Eigen::Dynamic, 1> right_parent_;
  Eigen::Array<Eigen::Matrix<Real, AdjacencyElementTrait::kDimension + 1, AdjacencyElementTrait::kQuadratureNumber>,
               Eigen::Dynamic, 1>
      normal_vector_;

  Eigen::Array<Eigen::Matrix<Real, AdjacencyElementTrait::kDimension + 1, AdjacencyElementTrait::kAllNodeNumber>,
               Eigen::Dynamic, 1>
      node_coordinate_initial_;
  // Sized by rotate_number_ (indexed by rotate_index via getRotateElementIndex).
  Eigen::Array<Eigen::Matrix<Real, AdjacencyElementTrait::kDimension + 1, AdjacencyElementTrait::kQuadratureNumber>,
               Eigen::Dynamic, 1>
      quadrature_node_coordinate_initial_;
  Eigen::Array<Eigen::Matrix<Real, AdjacencyElementTrait::kDimension + 1, AdjacencyElementTrait::kQuadratureNumber>,
               Eigen::Dynamic, 1>
      normal_vector_initial_;

  Eigen::Array<Eigen::Vector<Isize, AdjacencyElementTrait::kQuadratureNumber>, Eigen::Dynamic, 1>
      interface_opposite_element_index_;
  Eigen::Array<
      Eigen::Matrix<Real, AdjacencyElementTrait::kBasisFunctionNumber, AdjacencyElementTrait::kQuadratureNumber>,
      Eigen::Dynamic, 1>
      interface_basis_function_;

  // for 1d interface elements
  Eigen::Array<Eigen::Vector<Real, AdjacencyElementTrait::kDimension + 1>, Eigen::Dynamic, 1> center_node_coordinate_;
  // for 2d interface elements
  Eigen::Array<Eigen::Vector<Real, AdjacencyElementTrait::kDimension + 1>, Eigen::Dynamic, 1> vertical_vector_;
  Eigen::Array<Eigen::Matrix<Real, AdjacencyElementTrait::kDimension + 1, AdjacencyElementTrait::kAdjacencyNumber>,
               Eigen::Dynamic, 1>
      edge_normal_vector_;
  Eigen::Array<Real, Eigen::Dynamic, 1> interface_cos_theta_center_;
  Eigen::Array<Real, Eigen::Dynamic, 1> interface_sin_theta_center_;
  Eigen::Array<Real, Eigen::Dynamic, 1> interface_cos_half_angle_;
  Eigen::Array<InterfaceSurfaceEnum, Eigen::Dynamic, 1> interface_surface_type_;
  InterfaceRotationFrame interface_rotation_frame_;

  Eigen::Array<Isize, Eigen::Dynamic, 1> interface_candidate_group_;
  Eigen::Array<Isize, Eigen::Dynamic, 1> interface_candidate_offset_;
  Eigen::Array<Isize, Eigen::Dynamic, 1> interface_candidate_index_;

  inline void getAdjacencyElementInteriorMesh(
      const Eigen::Matrix<Real, AdjacencyElementTrait::kDimension + 1, Eigen::Dynamic>& node_coordinate,
      const AdjacencyElementMeshSupplemental<AdjacencyElementTrait>& adjacency_element_mesh_supplemental,
      MeshPhysical& physical);

  inline void getAdjacencyElementBoundaryMesh(
      const Eigen::Matrix<Real, AdjacencyElementTrait::kDimension + 1, Eigen::Dynamic>& node_coordinate,
      const AdjacencyElementMeshSupplemental<AdjacencyElementTrait>& adjacency_element_mesh_supplemental,
      MeshPhysical& physical);

  inline void getAdjacencyElementInterfaceMesh(
      const Eigen::Matrix<Real, AdjacencyElementTrait::kDimension + 1, Eigen::Dynamic>& node_coordinate,
      const AdjacencyElementMeshSupplemental<AdjacencyElementTrait>& adjacency_element_mesh_supplemental,
      MeshPhysical& physical);

  template <MeshModelEnum MeshModelType>
  inline void getAdjacencyElementMesh(
      const Eigen::Matrix<Real, AdjacencyElementTrait::kDimension + 1, Eigen::Dynamic>& node_coordinate,
      MeshPhysical& physical);

  [[nodiscard]] Isize getRotateElementIndex(const Isize rotate_index) const {
    if (rotate_index < this->interior_rotate_number_) {
      return rotate_index + this->interior_static_number_;
    }
    if (rotate_index < this->interior_rotate_number_ + this->boundary_rotate_number_) {
      return rotate_index + this->interior_static_number_ + this->boundary_static_number_;
    }
    return rotate_index + this->interior_static_number_ + this->boundary_static_number_ + this->interface_number_;
  }

  inline void computeAdjacencyElementQuadratureNodeCoordinate();

  inline void computeAdjacencyElementJacobianDeterminant();

  inline void computeAdjacencyElementNormalVector();

  inline void rotateAdjacencyElementGeometry(
      const Eigen::Vector<Real, AdjacencyElementTrait::kDimension + 1>& rotation_center,
      const Eigen::Matrix<Real, AdjacencyElementTrait::kDimension + 1, AdjacencyElementTrait::kDimension + 1>&
          rotation_matrix);

  inline void computeAdjacencyElementInterfaceSelectionGeometry();

  inline void computeAdjacencyElementInterfaceCandidateCache(
      const Eigen::Vector<Real, AdjacencyElementTrait::kDimension + 1>& rotation_center,
      const Eigen::Vector<Real, 3>& rotation_axis);

  [[nodiscard]] inline bool isOutsideAngularSpan(/*const*/ Real selection_cos_theta, /*const*/ Real selection_sin_theta,
                                                 /*const*/ Isize candidate_local_index) const;

  inline bool computeAdjacencyElementLocalCoordinateFromGlobalCoordinate(
      const Eigen::Vector<Real, AdjacencyElementTrait::kDimension + 1>& global_coordinate,
      Eigen::Vector<Real, AdjacencyElementTrait::kDimension>& local_coordinate, /*const*/ Isize element_index) const;

  inline void evaluateAdjacencyElementBasisFunctionFromLocalCoordinate(
      const Eigen::Vector<Real, AdjacencyElementTrait::kDimension>& local_coordinate,
      Eigen::Vector<Real, AdjacencyElementTrait::kBasisFunctionNumber>& basis_function_value) const;

  inline void resolveAdjacencyOppositeElement(
      const Eigen::Vector<Real, AdjacencyElementTrait::kDimension + 1>& rotation_center,
      const Eigen::Matrix<Real, AdjacencyElementTrait::kDimension + 1, AdjacencyElementTrait::kDimension + 1>&
          rotation_matrix,
      const Eigen::Vector<Real, AdjacencyElementTrait::kDimension + 1>& global_coordinate,
      /*const*/ Isize interface_local_index, Isize& opposite_element_index,
      Eigen::Vector<Real, AdjacencyElementTrait::kBasisFunctionNumber>& basis_function_value) const;
};

#ifdef SUBROSA_DG_GPU
struct AdjacencyRotateIndexViewDevice {
  Isize interior_static_number_{0};
  Isize interior_rotate_number_{0};
  Isize boundary_static_number_{0};
  Isize boundary_rotate_number_{0};
  Isize interface_number_{0};

  [[nodiscard]] constexpr Isize getRotateElementIndex(const Isize rotate_index) const {
    if (rotate_index < this->interior_rotate_number_) {
      return rotate_index + this->interior_static_number_;
    }
    if (rotate_index < this->interior_rotate_number_ + this->boundary_rotate_number_) {
      return rotate_index + this->interior_static_number_ + this->boundary_static_number_;
    }
    return rotate_index + this->interior_static_number_ + this->boundary_static_number_ + this->interface_number_;
  }
};

template <typename AdjacencyElementTrait>
struct AdjacencyInterfaceLookupViewDevice {
  Isize interior_number_{0};
  Isize boundary_number_{0};
  Isize interface_number_{0};

  Device::DenseMatrixView<const Isize, AdjacencyElementTrait::kDimension, AdjacencyElementTrait::kBasisFunctionNumber>
      lagrange_tensor_index_;
  Device::ArrayView<const Real, AdjacencyElementTrait::kDimension + 1, AdjacencyElementTrait::kAllNodeNumber>
      node_coordinate_;
  Device::ArrayView<const Real, AdjacencyElementTrait::kDimension + 1, AdjacencyElementTrait::kAllNodeNumber>
      node_coordinate_initial_;
  // for 1d interface elements
  Device::ArrayView<const Real, AdjacencyElementTrait::kDimension + 1> center_node_coordinate_;
  // for 2d interface elements
  Device::ArrayView<const Real, AdjacencyElementTrait::kDimension + 1> vertical_vector_;
  Device::ArrayView<const Real, AdjacencyElementTrait::kDimension + 1, AdjacencyElementTrait::kAdjacencyNumber>
      edge_normal_vector_;
  Device::ArrayView<const Real> interface_cos_theta_center_;
  Device::ArrayView<const Real> interface_sin_theta_center_;
  Device::ArrayView<const Real> interface_cos_half_angle_;
  Device::ArrayView<const InterfaceSurfaceEnum> interface_surface_type_;
  InterfaceRotationFrameDevice interface_rotation_frame_;

  Device::ArrayView<const Isize> interface_candidate_group_;
  Device::ArrayView<const Isize> interface_candidate_offset_;
  Device::ArrayView<const Isize> interface_candidate_index_;

  [[nodiscard]] inline bool isOutsideAngularSpan(/*const*/ Real selection_cos_theta, /*const*/ Real selection_sin_theta,
                                                 /*const*/ Isize candidate_local_index) const;

  inline bool computeAdjacencyElementLocalCoordinateFromGlobalCoordinate(
      const Device::StaticVector<Real, AdjacencyElementTrait::kDimension + 1>& global_coordinate,
      Device::StaticVector<Real, AdjacencyElementTrait::kDimension>& local_coordinate,
      /*const*/ Isize element_index) const;

  [[nodiscard]] inline Real evaluateTensorBasisValue(
      const std::array<Real, Lagrange<AdjacencyElementTrait::kPolynomialOrder>::kNodeNumber>& basis_xi,
      [[maybe_unused]] const std::array<Real, Lagrange<AdjacencyElementTrait::kPolynomialOrder>::kNodeNumber>&
          basis_eta,
      /*const*/ Isize node_index) const;

  inline void resolveAdjacencyOppositeElement(
      /*const*/ Device::DenseVectorView<const Real, AdjacencyElementTrait::kDimension + 1> rotation_center,
      /*const*/
      Device::DenseMatrixView<const Real, AdjacencyElementTrait::kDimension + 1, AdjacencyElementTrait::kDimension + 1>
          rotation_matrix,
      const Device::StaticVector<Real, AdjacencyElementTrait::kDimension + 1>& global_coordinate,
      /*const*/ Isize interface_local_index, Isize& opposite_element_index,
      Device::StaticVector<Real, AdjacencyElementTrait::kDimension>& local_coordinate) const;
};

template <typename AdjacencyElementTrait>
struct AdjacencyElementMeshDevice : ElementMeshDevice<AdjacencyElementTrait>,
                                    AdjacencyElementBasisFunctionDevice<AdjacencyElementTrait> {
  Isize interior_number_{0};
  Isize boundary_number_{0};
  Isize interface_number_{0};

  Isize interior_static_number_{0};
  Isize boundary_static_number_{0};

  Isize rotate_number_{0};
  Isize interior_rotate_number_{0};
  Isize boundary_rotate_number_{0};

  Device::Array<Isize> gmsh_physical_index_;
  Device::Array<Real, AdjacencyElementTrait::kDimension + 1, AdjacencyElementTrait::kAllNodeNumber> node_coordinate_;
  Device::Array<Real, AdjacencyElementTrait::kDimension + 1, AdjacencyElementTrait::kQuadratureNumber>
      quadrature_node_coordinate_;
  Device::Array<Isize> adjacency_right_rotation_;
  Device::Array<BoundaryConditionEnum> boundary_condition_type_;
  Device::Array<AdjacencyParent> left_parent_;
  Device::Array<AdjacencyParent> right_parent_;
  Device::Array<Real, AdjacencyElementTrait::kDimension + 1, AdjacencyElementTrait::kQuadratureNumber> normal_vector_;

  Device::Array<Real, AdjacencyElementTrait::kDimension + 1, AdjacencyElementTrait::kAllNodeNumber>
      node_coordinate_initial_;
  // Sized by rotate_number_ (indexed by rotate_index via getRotateElementIndex).
  Device::Array<Real, AdjacencyElementTrait::kDimension + 1, AdjacencyElementTrait::kQuadratureNumber>
      quadrature_node_coordinate_initial_;
  Device::Array<Real, AdjacencyElementTrait::kDimension + 1, AdjacencyElementTrait::kQuadratureNumber>
      normal_vector_initial_;

  Device::Array<Isize, AdjacencyElementTrait::kQuadratureNumber> interface_opposite_element_index_;
  Device::Array<Real, AdjacencyElementTrait::kBasisFunctionNumber, AdjacencyElementTrait::kQuadratureNumber>
      interface_basis_function_;

  // for 1d interface elements
  Device::Array<Real, AdjacencyElementTrait::kDimension + 1> center_node_coordinate_;
  // for 2d interface elements
  Device::Array<Real, AdjacencyElementTrait::kDimension + 1> vertical_vector_;
  Device::Array<Real, AdjacencyElementTrait::kDimension + 1, AdjacencyElementTrait::kAdjacencyNumber>
      edge_normal_vector_;
  Device::Array<Real> interface_cos_theta_center_;
  Device::Array<Real> interface_sin_theta_center_;
  Device::Array<Real> interface_cos_half_angle_;
  Device::Array<InterfaceSurfaceEnum> interface_surface_type_;
  InterfaceRotationFrameDevice interface_rotation_frame_;

  Device::Array<Isize> interface_candidate_group_;
  Device::Array<Isize> interface_candidate_offset_;
  Device::Array<Isize> interface_candidate_index_;

  [[nodiscard]] AdjacencyRotateIndexViewDevice rotateIndexView() const {
    return AdjacencyRotateIndexViewDevice{
        .interior_static_number_ = this->interior_static_number_,
        .interior_rotate_number_ = this->interior_rotate_number_,
        .boundary_static_number_ = this->boundary_static_number_,
        .boundary_rotate_number_ = this->boundary_rotate_number_,
        .interface_number_ = this->interface_number_,
    };
  }

  [[nodiscard]] AdjacencyInterfaceLookupViewDevice<AdjacencyElementTrait> interfaceLookupView() const {
    return AdjacencyInterfaceLookupViewDevice<AdjacencyElementTrait>{
        .interior_number_ = this->interior_number_,
        .boundary_number_ = this->boundary_number_,
        .interface_number_ = this->interface_number_,
        .lagrange_tensor_index_ = this->lagrange_tensor_index_.view(),
        .node_coordinate_ = this->node_coordinate_.view(),
        .node_coordinate_initial_ = this->node_coordinate_initial_.view(),
        .center_node_coordinate_ = this->center_node_coordinate_.view(),
        .vertical_vector_ = this->vertical_vector_.view(),
        .edge_normal_vector_ = this->edge_normal_vector_.view(),
        .interface_cos_theta_center_ = this->interface_cos_theta_center_.view(),
        .interface_sin_theta_center_ = this->interface_sin_theta_center_.view(),
        .interface_cos_half_angle_ = this->interface_cos_half_angle_.view(),
        .interface_surface_type_ = this->interface_surface_type_.view(),
        .interface_rotation_frame_ = this->interface_rotation_frame_,
        .interface_candidate_group_ = this->interface_candidate_group_.view(),
        .interface_candidate_offset_ = this->interface_candidate_offset_.view(),
        .interface_candidate_index_ = this->interface_candidate_index_.view(),
    };
  }

  inline void rotateAdjacencyElementGeometry(
      const Device::Vector<Real, AdjacencyElementTrait::kDimension + 1>& rotation_center,
      const Device::Matrix<Real, AdjacencyElementTrait::kDimension + 1, AdjacencyElementTrait::kDimension + 1>&
          rotation_matrix);

  void transferAdjacencyElementMeshToDevice(const AdjacencyElementMesh<AdjacencyElementTrait>& adjacency_element_mesh) {
    this->interior_number_ = adjacency_element_mesh.interior_number_;
    this->boundary_number_ = adjacency_element_mesh.boundary_number_;
    this->interface_number_ = adjacency_element_mesh.interface_number_;
    this->interior_static_number_ = adjacency_element_mesh.interior_static_number_;
    this->boundary_static_number_ = adjacency_element_mesh.boundary_static_number_;
    this->rotate_number_ = adjacency_element_mesh.rotate_number_;
    this->interior_rotate_number_ = adjacency_element_mesh.interior_rotate_number_;
    this->boundary_rotate_number_ = adjacency_element_mesh.boundary_rotate_number_;
    this->ElementMeshDevice<AdjacencyElementTrait>::transferElementMeshToDevice(
        static_cast<const ElementMesh<AdjacencyElementTrait>&>(adjacency_element_mesh));
    this->AdjacencyElementBasisFunctionDevice<AdjacencyElementTrait>::transferAdjacencyElementBasisFunctionToDevice(
        static_cast<const AdjacencyElementBasisFunction<AdjacencyElementTrait>&>(adjacency_element_mesh));
    if (this->number_ == 0) {
      return;
    }
    Utils::transferToDevice(adjacency_element_mesh.gmsh_physical_index_, this->gmsh_physical_index_);
    Utils::transferToDevice(adjacency_element_mesh.node_coordinate_, this->node_coordinate_);
    Utils::transferToDevice(adjacency_element_mesh.quadrature_node_coordinate_, this->quadrature_node_coordinate_);
    Utils::transferToDevice(adjacency_element_mesh.adjacency_right_rotation_, this->adjacency_right_rotation_);
    Utils::transferToDevice(adjacency_element_mesh.boundary_condition_type_, this->boundary_condition_type_);
    Utils::transferToDevice(adjacency_element_mesh.left_parent_, this->left_parent_);
    Utils::transferToDevice(adjacency_element_mesh.right_parent_, this->right_parent_);
    Utils::transferToDevice(adjacency_element_mesh.normal_vector_, this->normal_vector_);
    Utils::transferToDevice(adjacency_element_mesh.node_coordinate_initial_, this->node_coordinate_initial_);
    Utils::transferToDevice(adjacency_element_mesh.quadrature_node_coordinate_initial_,
                            this->quadrature_node_coordinate_initial_);
    Utils::transferToDevice(adjacency_element_mesh.normal_vector_initial_, this->normal_vector_initial_);
    this->interface_opposite_element_index_.resize(2 * this->interface_number_);
    this->interface_basis_function_.resize(2 * this->interface_number_);
    Utils::transferToDevice(adjacency_element_mesh.center_node_coordinate_, this->center_node_coordinate_);
    Utils::transferToDevice(adjacency_element_mesh.vertical_vector_, this->vertical_vector_);
    Utils::transferToDevice(adjacency_element_mesh.edge_normal_vector_, this->edge_normal_vector_);
    Utils::transferToDevice(adjacency_element_mesh.interface_cos_theta_center_, this->interface_cos_theta_center_);
    Utils::transferToDevice(adjacency_element_mesh.interface_sin_theta_center_, this->interface_sin_theta_center_);
    Utils::transferToDevice(adjacency_element_mesh.interface_cos_half_angle_, this->interface_cos_half_angle_);
    Utils::transferToDevice(adjacency_element_mesh.interface_surface_type_, this->interface_surface_type_);
    this->interface_rotation_frame_.transferInterfaceRotationFrameToDevice(
        adjacency_element_mesh.interface_rotation_frame_);
    Utils::transferToDevice(adjacency_element_mesh.interface_candidate_group_, this->interface_candidate_group_);
    Utils::transferToDevice(adjacency_element_mesh.interface_candidate_offset_, this->interface_candidate_offset_);
    Utils::transferToDevice(adjacency_element_mesh.interface_candidate_index_, this->interface_candidate_index_);
  }
};
#endif  // SUBROSA_DG_GPU

template <typename SimulationControl>
struct MeshDataBase {
  Isize node_number_{0};
  Isize volume_element_number_{0};
  Isize dof_number_{0};

  Eigen::Matrix<Real, SimulationControl::kDimension, Eigen::Dynamic> node_coordinate_;

  MeshPhysical physical_;
};

#ifdef SUBROSA_DG_GPU
template <typename SimulationControl>
struct MeshDataDeviceBase {
  Isize volume_element_number_{0};
};
#endif  // SUBROSA_DG_GPU

template <typename SimulationControl, int Dimension = SimulationControl::kDimension>
struct MeshData;

template <typename SimulationControl>
struct MeshData<SimulationControl, 1> : MeshDataBase<SimulationControl> {
  VolumeElementMesh<VolumeLineTrait<SimulationControl::kPolynomialOrder>> line_;
  AdjacencyElementMesh<AdjacencyPointTrait<SimulationControl::kPolynomialOrder>> point_;
};

template <typename SimulationControl>
struct MeshData<SimulationControl, 2> : MeshDataBase<SimulationControl> {
  VolumeElementMesh<VolumeTriangleTrait<SimulationControl::kPolynomialOrder>> triangle_;
  VolumeElementMesh<VolumeQuadrangleTrait<SimulationControl::kPolynomialOrder>> quadrangle_;
  AdjacencyElementMesh<AdjacencyLineTrait<SimulationControl::kPolynomialOrder>> line_;
};

template <typename SimulationControl>
struct MeshData<SimulationControl, 3> : MeshDataBase<SimulationControl> {
  VolumeElementMesh<VolumeTetrahedronTrait<SimulationControl::kPolynomialOrder>> tetrahedron_;
  VolumeElementMesh<VolumePyramidTrait<SimulationControl::kPolynomialOrder>> pyramid_;
  VolumeElementMesh<VolumePrismTrait<SimulationControl::kPolynomialOrder>> prism_;
  VolumeElementMesh<VolumeHexahedronTrait<SimulationControl::kPolynomialOrder>> hexahedron_;
  AdjacencyElementMesh<AdjacencyTriangleTrait<SimulationControl::kPolynomialOrder>> triangle_;
  AdjacencyElementMesh<AdjacencyQuadrangleTrait<SimulationControl::kPolynomialOrder>> quadrangle_;
};

#ifdef SUBROSA_DG_GPU
template <typename SimulationControl, int Dimension = SimulationControl::kDimension>
struct MeshDataDevice;

template <typename SimulationControl>
struct MeshDataDevice<SimulationControl, 1> : MeshDataDeviceBase<SimulationControl> {
  VolumeElementMeshDevice<VolumeLineTrait<SimulationControl::kPolynomialOrder>> line_;
  AdjacencyElementMeshDevice<AdjacencyPointTrait<SimulationControl::kPolynomialOrder>> point_;
};

template <typename SimulationControl>
struct MeshDataDevice<SimulationControl, 2> : MeshDataDeviceBase<SimulationControl> {
  VolumeElementMeshDevice<VolumeTriangleTrait<SimulationControl::kPolynomialOrder>> triangle_;
  VolumeElementMeshDevice<VolumeQuadrangleTrait<SimulationControl::kPolynomialOrder>> quadrangle_;
  AdjacencyElementMeshDevice<AdjacencyLineTrait<SimulationControl::kPolynomialOrder>> line_;
};

template <typename SimulationControl>
struct MeshDataDevice<SimulationControl, 3> : MeshDataDeviceBase<SimulationControl> {
  VolumeElementMeshDevice<VolumeTetrahedronTrait<SimulationControl::kPolynomialOrder>> tetrahedron_;
  VolumeElementMeshDevice<VolumePyramidTrait<SimulationControl::kPolynomialOrder>> pyramid_;
  VolumeElementMeshDevice<VolumePrismTrait<SimulationControl::kPolynomialOrder>> prism_;
  VolumeElementMeshDevice<VolumeHexahedronTrait<SimulationControl::kPolynomialOrder>> hexahedron_;
  AdjacencyElementMeshDevice<AdjacencyTriangleTrait<SimulationControl::kPolynomialOrder>> triangle_;
  AdjacencyElementMeshDevice<AdjacencyQuadrangleTrait<SimulationControl::kPolynomialOrder>> quadrangle_;
};
#endif  // SUBROSA_DG_GPU

template <typename SimulationControl>
struct Mesh : MeshData<SimulationControl> {
  template <typename VolumeElementTrait>
  static VolumeElementMesh<VolumeElementTrait> Mesh::* getVolumeElement() {
    using enum ElementEnum;
    if constexpr (SimulationControl::kDimension == 1 && VolumeElementTrait::kElementType == Line) {
      return &Mesh::line_;
    } else if constexpr (SimulationControl::kDimension == 2 && VolumeElementTrait::kElementType == Triangle) {
      return &Mesh::triangle_;
    } else if constexpr (SimulationControl::kDimension == 2 && VolumeElementTrait::kElementType == Quadrangle) {
      return &Mesh::quadrangle_;
    } else if constexpr (SimulationControl::kDimension == 3 && VolumeElementTrait::kElementType == Tetrahedron) {
      return &Mesh::tetrahedron_;
    } else if constexpr (SimulationControl::kDimension == 3 && VolumeElementTrait::kElementType == Pyramid) {
      return &Mesh::pyramid_;
    } else if constexpr (SimulationControl::kDimension == 3 && VolumeElementTrait::kElementType == Prism) {
      return &Mesh::prism_;
    } else if constexpr (SimulationControl::kDimension == 3 && VolumeElementTrait::kElementType == Hexahedron) {
      return &Mesh::hexahedron_;
    } else {
      static_assert(false, "Unsupported VolumeElementTrait.");
    }
  }

  template <typename AdjacencyElementTrait>
  static AdjacencyElementMesh<AdjacencyElementTrait> Mesh::* getAdjacencyElement() {
    using enum ElementEnum;
    if constexpr (SimulationControl::kDimension == 1 && AdjacencyElementTrait::kElementType == Point) {
      return &Mesh::point_;
    } else if constexpr (SimulationControl::kDimension == 2 && AdjacencyElementTrait::kElementType == Line) {
      return &Mesh::line_;
    } else if constexpr (SimulationControl::kDimension == 3 && AdjacencyElementTrait::kElementType == Triangle) {
      return &Mesh::triangle_;
    } else if constexpr (SimulationControl::kDimension == 3 && AdjacencyElementTrait::kElementType == Quadrangle) {
      return &Mesh::quadrangle_;
    } else {
      static_assert(false, "Unsupported AdjacencyElementTrait.");
    }
  }

  void getNode() {
    std::vector<std::size_t> node_tags;
    std::vector<double> coord;
    std::vector<double> parametric_coord;
    gmsh::model::mesh::getNodes(node_tags, coord, parametric_coord);
    this->node_number_ = static_cast<Isize>(node_tags.size());
    this->node_coordinate_.resize(Eigen::NoChange, this->node_number_);
    for (const std::size_t node_tag : node_tags) {
      for (Isize dim = 0; dim < SimulationControl::kDimension; dim++) {
        this->node_coordinate_(dim, static_cast<Isize>(node_tag) - 1) =
            static_cast<Real>(coord[3 * (node_tag - 1) + static_cast<Usize>(dim)]);
      }
    }
  }

  inline void computeVolumeElementAdjacencyNormalVector();

  inline void computeVolumeElementBR2FaceMultiplier();

  void initializeMesh(const std::filesystem::path& mesh_file_path) {
    gmsh::clear();
    gmsh::open(mesh_file_path);
    this->getNode();
    this->physical_.getInformation();
  }

  void readMeshElement([[maybe_unused]] const Eigen::Vector<Real, SimulationControl::kDimension>& rotation_center,
                       [[maybe_unused]] const Eigen::Vector<Real, 3>& rotation_axis) {
    this->volume_element_number_ = 0;
    this->dof_number_ = 0;
    constexpr bool kBuildRecursiveWoodburyFaceOperator =
        IsNS<SimulationControl::kEquationModel> && (SimulationControl::kViscousFlux == ViscousFluxEnum::BR2);
    forEachVolumeElementType<SimulationControl>([&]<typename VolumeElementTrait>() -> void {
      VolumeElementMesh<VolumeElementTrait>& volume_element_mesh = this->*getVolumeElement<VolumeElementTrait>();
      volume_element_mesh.getVolumeElementMesh(this->node_coordinate_, this->physical_,
                                               kBuildRecursiveWoodburyFaceOperator);
      this->volume_element_number_ += volume_element_mesh.number_;
      this->dof_number_ += volume_element_mesh.number_ * VolumeElementTrait::kBasisFunctionNumber;
    });
    if constexpr (SimulationControl::kDimension == 2) {
      gmsh::model::mesh::createEdges();
    } else if constexpr (SimulationControl::kDimension == 3) {
      gmsh::model::mesh::createFaces();
    }
    forEachAdjacencyElementType<SimulationControl>([&]<typename AdjacencyElementTrait>() -> void {
      using enum ElementEnum;
      AdjacencyElementMesh<AdjacencyElementTrait>& adjacency_element_mesh =
          this->*getAdjacencyElement<AdjacencyElementTrait>();
      adjacency_element_mesh.template getAdjacencyElementMesh<SimulationControl::kMeshModel>(this->node_coordinate_,
                                                                                             this->physical_);
      if constexpr (AdjacencyElementTrait::kElementType == Line || AdjacencyElementTrait::kElementType == Quadrangle) {
        adjacency_element_mesh.computeAdjacencyElementInterfaceCandidateCache(rotation_center, rotation_axis);
      }
    });
    gmsh::clear();
    if constexpr (IsNS<SimulationControl::kEquationModel>) {
      this->computeVolumeElementAdjacencyNormalVector();
      if constexpr (SimulationControl::kViscousFlux == ViscousFluxEnum::BR2) {
        this->computeVolumeElementBR2FaceMultiplier();
      }
    }
  }
};

#ifdef SUBROSA_DG_GPU
template <typename SimulationControl>
struct MeshDevice : MeshDataDevice<SimulationControl> {
  template <typename VolumeElementTrait>
  static VolumeElementMeshDevice<VolumeElementTrait> MeshDevice::* getVolumeElement() {
    using enum ElementEnum;
    if constexpr (SimulationControl::kDimension == 1 && VolumeElementTrait::kElementType == Line) {
      return &MeshDevice::line_;
    } else if constexpr (SimulationControl::kDimension == 2 && VolumeElementTrait::kElementType == Triangle) {
      return &MeshDevice::triangle_;
    } else if constexpr (SimulationControl::kDimension == 2 && VolumeElementTrait::kElementType == Quadrangle) {
      return &MeshDevice::quadrangle_;
    } else if constexpr (SimulationControl::kDimension == 3 && VolumeElementTrait::kElementType == Tetrahedron) {
      return &MeshDevice::tetrahedron_;
    } else if constexpr (SimulationControl::kDimension == 3 && VolumeElementTrait::kElementType == Pyramid) {
      return &MeshDevice::pyramid_;
    } else if constexpr (SimulationControl::kDimension == 3 && VolumeElementTrait::kElementType == Prism) {
      return &MeshDevice::prism_;
    } else if constexpr (SimulationControl::kDimension == 3 && VolumeElementTrait::kElementType == Hexahedron) {
      return &MeshDevice::hexahedron_;
    } else {
      static_assert(false, "Unsupported VolumeElementTrait.");
    }
  }

  template <typename AdjacencyElementTrait>
  static AdjacencyElementMeshDevice<AdjacencyElementTrait> MeshDevice::* getAdjacencyElement() {
    using enum ElementEnum;
    if constexpr (SimulationControl::kDimension == 1 && AdjacencyElementTrait::kElementType == Point) {
      return &MeshDevice::point_;
    } else if constexpr (SimulationControl::kDimension == 2 && AdjacencyElementTrait::kElementType == Line) {
      return &MeshDevice::line_;
    } else if constexpr (SimulationControl::kDimension == 3 && AdjacencyElementTrait::kElementType == Triangle) {
      return &MeshDevice::triangle_;
    } else if constexpr (SimulationControl::kDimension == 3 && AdjacencyElementTrait::kElementType == Quadrangle) {
      return &MeshDevice::quadrangle_;
    } else {
      static_assert(false, "Unsupported AdjacencyElementTrait.");
    }
  }

  void transferMeshToDevice(const Mesh<SimulationControl>& mesh) {
    this->volume_element_number_ = mesh.volume_element_number_;
    forEachVolumeElementType<SimulationControl>([&]<typename VolumeElementTrait>() -> void {
      VolumeElementMeshDevice<VolumeElementTrait>& volume_element_mesh_device =
          this->*getVolumeElement<VolumeElementTrait>();
      const VolumeElementMesh<VolumeElementTrait>& volume_element_mesh =
          mesh.*Mesh<SimulationControl>::template getVolumeElement<VolumeElementTrait>();
      volume_element_mesh_device.transferVolumeElementMeshToDevice(volume_element_mesh);
    });
    forEachAdjacencyElementType<SimulationControl>([&]<typename AdjacencyElementTrait>() -> void {
      AdjacencyElementMeshDevice<AdjacencyElementTrait>& adjacency_element_mesh_device =
          this->*getAdjacencyElement<AdjacencyElementTrait>();
      const AdjacencyElementMesh<AdjacencyElementTrait>& adjacency_element_mesh =
          mesh.*Mesh<SimulationControl>::template getAdjacencyElement<AdjacencyElementTrait>();
      adjacency_element_mesh_device.transferAdjacencyElementMeshToDevice(adjacency_element_mesh);
    });
  }
};
#endif  // SUBROSA_DG_GPU

}  // namespace SubrosaDG

#endif  // SUBROSA_DG_READ_CONTROL_CPP_

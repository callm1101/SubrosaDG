/**
 * @file InterfaceGeometry.cpp
 * @brief The header file of SubrosaDG rotating interface geometry.
 *
 * @author Yufei.Liu, Calm.Liu@outlook.com
 * @date 2026-12-09
 *
 * @version 0.1.0
 * @copyright Copyright (c) 2022 - 2027 by SubrosaDG developers. All rights reserved.
 * SubrosaDG is free software and is distributed under the MIT license.
 */

#ifndef SUBROSA_DG_INTERFACE_GEOMETRY_CPP_
#define SUBROSA_DG_INTERFACE_GEOMETRY_CPP_

#include <oneapi/tbb.h>

#include <Eigen/Core>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <format>
#include <inplace_vector>
#include <map>
#include <ranges>
#include <stdexcept>
#include <string>
#ifdef SUBROSA_DG_GPU
#include <sycl/sycl.hpp>
#endif  // SUBROSA_DG_GPU
#include <unordered_map>
#include <utility>
#include <vector>

#include "Mesh/Polynomial.cpp"
#include "Mesh/ReadControl.cpp"
#include "Utils/BasicDataType.cpp"
#include "Utils/Concept.cpp"
#include "Utils/Constant.cpp"
#include "Utils/Enum.cpp"
#include "Utils/MatrixDevice.cpp"

namespace SubrosaDG {

template <typename AdjacencyElementTrait>
template <int PointNumber>
[[nodiscard]] inline Real AdjacencyElementInterfaceCandidateCache<AdjacencyElementTrait>::computeMinimumRadius(
    const Eigen::Matrix<Real, 2, PointNumber>& projected_control_coordinate) {
  std::array<Eigen::Vector<Real, 2>, PointNumber> sorted_point;
  for (Isize i = 0; i < PointNumber; i++) {
    sorted_point[static_cast<Usize>(i)] = projected_control_coordinate.col(i);
  }
  const auto lexicographical_less = [](const Eigen::Vector<Real, 2>& lhs, const Eigen::Vector<Real, 2>& rhs) -> bool {
    return lhs(0) < rhs(0) || (lhs(0) == rhs(0) && lhs(1) < rhs(1));
  };
  const auto cross_2d = [](const Eigen::Vector<Real, 2>& lhs, const Eigen::Vector<Real, 2>& rhs) -> Real {
    return lhs(0) * rhs(1) - lhs(1) * rhs(0);
  };
  std::ranges::sort(sorted_point, lexicographical_less);
  const Isize point_number =
      static_cast<Isize>(std::distance(sorted_point.begin(), std::ranges::unique(sorted_point).begin()));
  if (point_number == 1) {
    return sorted_point[0].norm();
  }

  // Build the lower and upper chains of the 2D convex hull in counter-clockwise order.
  std::inplace_vector<Eigen::Vector<Real, 2>, static_cast<std::size_t>(2 * PointNumber)> hull;
  const auto append_hull_point = [&](const Eigen::Vector<Real, 2>& point, const std::size_t minimum_size) -> void {
    while (hull.size() > minimum_size) {
      const Eigen::Vector<Real, 2> previous_edge = hull[hull.size() - 1UZ] - hull[hull.size() - 2UZ];
      const Eigen::Vector<Real, 2> current_edge = point - hull.back();
      if (cross_2d(previous_edge, current_edge) > 0.0_r) {
        break;
      }
      hull.pop_back();
    }
    hull.push_back(point);
  };
  for (Isize i = 0; i < point_number; i++) {
    append_hull_point(sorted_point[static_cast<Usize>(i)], 1UZ);
  }
  const std::size_t lower_size = hull.size();
  for (Isize i = point_number - 2; i >= 0; i--) {
    append_hull_point(sorted_point[static_cast<Usize>(i)], lower_size);
  }
  hull.pop_back();

  bool contains_origin = hull.size() >= 3UZ;
  Real minimum_distance_squared = kRealMax;
  for (std::size_t i = 0UZ; i < hull.size(); i++) {
    const Eigen::Vector<Real, 2>& vertex = hull[i];
    const Eigen::Vector<Real, 2> edge = hull[(i + 1UZ) % hull.size()] - vertex;
    contains_origin = contains_origin && cross_2d(edge, -vertex) >= 0.0_r;
    const Real projection_parameter = std::clamp(-vertex.dot(edge) / edge.squaredNorm(), 0.0_r, 1.0_r);
    minimum_distance_squared = std::min(minimum_distance_squared, (vertex + projection_parameter * edge).squaredNorm());
  }
  return contains_origin ? 0.0_r : std::sqrt(minimum_distance_squared);
}

template <typename AdjacencyElementTrait>
template <int PointNumber>
inline void AdjacencyElementInterfaceCandidateCache<AdjacencyElementTrait>::computeAngularEnvelope(
    const Eigen::Matrix<Real, 2, PointNumber>& projected_control_coordinate, const Real minimum_radius,
    Real& theta_center, Real& cos_half_angle) {
  if (minimum_radius <= kRealTolerance) {
    theta_center = 0.0_r;
    cos_half_angle = -1.0_r;
    return;
  }
  std::array<Real, PointNumber> control_theta;
  for (Isize k = 0; k < PointNumber; k++) {
    control_theta[static_cast<Usize>(k)] =
        std::atan2(projected_control_coordinate(1, k), projected_control_coordinate(0, k));
  }
  std::ranges::sort(control_theta);
  Real max_gap = (control_theta[0] + 2.0_r * kPi) - control_theta[PointNumber - 1];
  Real start_theta = control_theta[0];
  for (const auto [current_theta, next_theta] : std::views::pairwise(control_theta)) {
    const Real gap = next_theta - current_theta;
    if (gap > max_gap) {
      max_gap = gap;
      start_theta = next_theta;
    }
  }
  const Real half_angle = kPi - 0.5_r * max_gap;
  theta_center = start_theta + half_angle;
  if (theta_center > kPi) {
    theta_center -= 2.0_r * kPi;
  }
  cos_half_angle = std::cos(std::min(half_angle + kInterfaceAngularTolerance, kPi));
}

template <typename AdjacencyElementTrait>
[[nodiscard]] inline Eigen::Matrix<Real, AdjacencyElementTrait::kAllNodeNumber, AdjacencyElementTrait::kAllNodeNumber>
AdjacencyElementInterfaceCandidateCache<AdjacencyElementTrait>::computeBernsteinInverse(
    const Eigen::Matrix<Real, AdjacencyElementTrait::kDimension, AdjacencyElementTrait::kAllNodeNumber>&
        lagrange_node_coordinate) {
  // A tensor Bernstein control net bounds the entire high-order face, not just its nodes.
  Eigen::Matrix<Real, AdjacencyElementTrait::kAllNodeNumber, AdjacencyElementTrait::kAllNodeNumber> bernstein_matrix;
  for (Isize i = 0; i < AdjacencyElementTrait::kAllNodeNumber; i++) {
    const Real local_u = (lagrange_node_coordinate(0, i) + 1.0_r) / 2.0_r;
    const Real local_v = (lagrange_node_coordinate(1, i) + 1.0_r) / 2.0_r;
    for (Isize j = 0; j <= AdjacencyElementTrait::kPolynomialOrder; j++) {
      for (Isize k = 0; k <= AdjacencyElementTrait::kPolynomialOrder; k++) {
        bernstein_matrix(i, j * (AdjacencyElementTrait::kPolynomialOrder + 1) + k) =
            Bernstein<AdjacencyElementTrait::kPolynomialOrder>::value(j, local_u) *
            Bernstein<AdjacencyElementTrait::kPolynomialOrder>::value(k, local_v);
      }
    }
  }
  return bernstein_matrix.inverse();
}

template <typename AdjacencyElementTrait>
inline void AdjacencyElementInterfaceCandidateCache<AdjacencyElementTrait>::computeElementRange(
    const AdjacencyElementMesh<AdjacencyElementTrait>& mesh, const InterfaceRotationFrame& rotation_frame) {
  Eigen::Matrix<Real, 2, 3> transverse_basis;
  transverse_basis.row(0) = rotation_frame.transverse_x_.transpose();
  transverse_basis.row(1) = rotation_frame.transverse_y_.transpose();
  const Eigen::Matrix<Real, AdjacencyElementTrait::kAllNodeNumber, AdjacencyElementTrait::kAllNodeNumber>
      bernstein_inverse = computeBernsteinInverse(mesh.lagrange_node_coordinate_);
  const Isize interface_begin_index = mesh.interior_number_ + mesh.boundary_number_;
  this->element_range_.resize(static_cast<Usize>(2 * mesh.interface_number_));
  tbb::parallel_for(
      tbb::blocked_range<Isize>(0, 2 * mesh.interface_number_), [&](const tbb::blocked_range<Isize>& range) -> void {
        for (Isize i = range.begin(); i != range.end(); i++) {
          const Eigen::Matrix<Real, AdjacencyElementTrait::kDimension + 1, AdjacencyElementTrait::kAllNodeNumber>
              relative_node_coordinate =
                  mesh.node_coordinate_initial_(interface_begin_index + i).colwise() - rotation_frame.center_;
          const Eigen::Matrix<Real, 1, AdjacencyElementTrait::kAllNodeNumber> node_height =
              rotation_frame.axis_.transpose() * relative_node_coordinate;
          const bool is_endcap = node_height.maxCoeff() - node_height.minCoeff() <= kRealTolerance;
          const Eigen::Matrix<Real, AdjacencyElementTrait::kDimension + 1, AdjacencyElementTrait::kAllNodeNumber>
              control_node_coordinate = relative_node_coordinate * bernstein_inverse.transpose();
          // The control-net convex hull bounds both the radial minimum and polar angular span of the high-order face.
          const Eigen::Matrix<Real, 2, AdjacencyElementTrait::kAllNodeNumber> transverse_control_coordinate =
              transverse_basis * control_node_coordinate;
          const Real minimum_radius =
              computeMinimumRadius<AdjacencyElementTrait::kAllNodeNumber>(transverse_control_coordinate);
          InterfaceElementRange& current_range = this->element_range_[static_cast<Usize>(i)];
          current_range.surface_type_ = is_endcap ? InterfaceSurfaceEnum::Endcap : InterfaceSurfaceEnum::Cylinder;
          computeAngularEnvelope<AdjacencyElementTrait::kAllNodeNumber>(transverse_control_coordinate, minimum_radius,
                                                                        current_range.theta_center_,
                                                                        current_range.cos_half_angle_);
          // Only quadrature points query the opposite side. Their axial coordinate and radius are rotation invariant.
          const Eigen::Matrix<Real, AdjacencyElementTrait::kDimension + 1, AdjacencyElementTrait::kQuadratureNumber>
              relative_quadrature_coordinate = relative_node_coordinate * mesh.nodal_basis_function_.transpose();
          const Eigen::Matrix<Real, 1, AdjacencyElementTrait::kQuadratureNumber> quadrature_height =
              rotation_frame.axis_.transpose() * relative_quadrature_coordinate;
          if (is_endcap) {
            current_range.surface_coordinate_ = node_height.mean();
            current_range.element_bound_lower_ = minimum_radius;
            current_range.element_bound_upper_ = transverse_control_coordinate.colwise().norm().maxCoeff();
            const Eigen::Matrix<Real, 1, AdjacencyElementTrait::kQuadratureNumber> quadrature_radius =
                (relative_quadrature_coordinate - rotation_frame.axis_ * quadrature_height).colwise().norm();
            current_range.quadrature_bound_lower_ = quadrature_radius.minCoeff();
            current_range.quadrature_bound_upper_ = quadrature_radius.maxCoeff();
          } else {
            const Eigen::Matrix<Real, 1, AdjacencyElementTrait::kAllNodeNumber> node_radius =
                (relative_node_coordinate - rotation_frame.axis_ * node_height).colwise().norm();
            current_range.surface_coordinate_ = node_radius.mean();
            const Eigen::Matrix<Real, 1, AdjacencyElementTrait::kAllNodeNumber> control_height =
                rotation_frame.axis_.transpose() * control_node_coordinate;
            current_range.element_bound_lower_ = control_height.minCoeff();
            current_range.element_bound_upper_ = control_height.maxCoeff();
            current_range.quadrature_bound_lower_ = quadrature_height.minCoeff();
            current_range.quadrature_bound_upper_ = quadrature_height.maxCoeff();
          }
        }
      });
}

template <typename AdjacencyElementTrait>
inline void AdjacencyElementInterfaceCandidateCache<AdjacencyElementTrait>::groupInterfaceSurface(
    const AdjacencyElementMesh<AdjacencyElementTrait>& mesh) {
  // The mesh reader creates static i and rotate i from the same original interface face.
  Eigen::Array<Isize, Eigen::Dynamic, 1> surface_parent(mesh.interface_number_);
  for (Isize i = 0; i < mesh.interface_number_; i++) {
    surface_parent(i) = i;
  }
  const auto find_surface_root = [&](Isize interface_index) -> Isize {
    while (surface_parent(interface_index) != interface_index) {
      surface_parent(interface_index) = surface_parent(surface_parent(interface_index));
      interface_index = surface_parent(interface_index);
    }
    return interface_index;
  };
  const Isize interface_begin_index = mesh.interior_number_ + mesh.boundary_number_;
  std::unordered_map<unordered_array<Isize, 2>, std::vector<Isize>> edge_interface_map;
  for (Isize i = 0; i < mesh.interface_number_; i++) {
    const Eigen::Vector<Isize, AdjacencyElementTrait::kAllNodeNumber>& node_tag =
        mesh.node_tag_(interface_begin_index + i);
    const InterfaceElementRange& current_range = this->element_range_[static_cast<Usize>(i)];
    for (Isize edge = 0; edge < AdjacencyElementTrait::kAdjacencyNumber; edge++) {
      unordered_array<Isize, 2> edge_node_tag;
      edge_node_tag[0] = node_tag(edge);
      edge_node_tag[1] = node_tag((edge + 1) % AdjacencyElementTrait::kAdjacencyNumber);
      std::vector<Isize>& neighbor_interface_index = edge_interface_map[edge_node_tag];
      for (const Isize neighbor_index : neighbor_interface_index) {
        const InterfaceElementRange& neighbor_range = this->element_range_[static_cast<Usize>(neighbor_index)];
        if (current_range.surface_type_ == neighbor_range.surface_type_ &&
            std::abs(current_range.surface_coordinate_ - neighbor_range.surface_coordinate_) <= kRealTolerance) {
          surface_parent(find_surface_root(i)) = find_surface_root(neighbor_index);
        }
      }
      neighbor_interface_index.emplace_back(i);
    }
  }
  Eigen::Array<Isize, Eigen::Dynamic, 1> surface_index =
      Eigen::Array<Isize, Eigen::Dynamic, 1>::Constant(mesh.interface_number_, -1);
  this->surface_static_interface_index_.clear();
  for (Isize i = 0; i < mesh.interface_number_; i++) {
    const Isize root_index = find_surface_root(i);
    if (surface_index(root_index) < 0) {
      surface_index(root_index) = static_cast<Isize>(this->surface_static_interface_index_.size());
      this->surface_static_interface_index_.emplace_back();
    }
    this->surface_static_interface_index_[static_cast<Usize>(surface_index(root_index))].emplace_back(i);
  }
}

template <typename AdjacencyElementTrait>
inline void AdjacencyElementInterfaceCandidateCache<AdjacencyElementTrait>::buildCandidateCache(
    AdjacencyElementMesh<AdjacencyElementTrait>& mesh) {
  const Isize interface_begin_index = mesh.interior_number_ + mesh.boundary_number_;
  const auto element_bound_lower = [&](const Isize interface_local_index) -> Real {
    return this->element_range_[static_cast<Usize>(interface_local_index)].element_bound_lower_;
  };
  std::vector<Isize> candidate_offset{0};
  std::vector<Isize> candidate_index;
  for (const std::vector<Isize>& static_interface_index : this->surface_static_interface_index_) {
    std::array<std::vector<Isize>, 2> side_interface_index;
    side_interface_index[0] = static_interface_index;
    side_interface_index[1].reserve(static_interface_index.size());
    for (const Isize static_index : static_interface_index) {
      side_interface_index[1].emplace_back(static_index + mesh.interface_number_);
    }
    std::array<std::vector<Real>, 2> side_upper_prefix;
    for (Usize side = 0; side < side_interface_index.size(); side++) {
      std::vector<Isize>& current_side_index = side_interface_index[side];
      std::ranges::sort(current_side_index, {}, element_bound_lower);
      side_upper_prefix[side].reserve(current_side_index.size());
      Real running_upper = -kRealMax;
      for (const Isize interface_local_index : current_side_index) {
        running_upper = std::max(running_upper,
                                 this->element_range_[static_cast<Usize>(interface_local_index)].element_bound_upper_);
        side_upper_prefix[side].emplace_back(running_upper);
      }
    }
    std::map<std::vector<Isize>, Isize> cache_group_map;
    for (Usize side = 0; side < 2; side++) {
      const Usize target_side = 1 - side;
      const std::vector<Isize>& target_side_index = side_interface_index[target_side];
      const std::vector<Real>& target_side_upper_prefix = side_upper_prefix[target_side];
      for (const Isize interface_local_index : side_interface_index[side]) {
        const InterfaceElementRange& query_range = this->element_range_[static_cast<Usize>(interface_local_index)];
        const Real query_lower = query_range.quadrature_bound_lower_ - kRealTolerance;
        const Real query_upper = query_range.quadrature_bound_upper_ + kRealTolerance;
        // Search actual interval overlaps; sharing a coarse bin does not imply geometric overlap.
        const Isize begin = static_cast<Isize>(std::distance(
            target_side_upper_prefix.begin(), std::ranges::lower_bound(target_side_upper_prefix, query_lower)));
        const Isize end = static_cast<Isize>(
            std::distance(target_side_index.begin(),
                          std::ranges::upper_bound(target_side_index, query_upper, {}, element_bound_lower)));
        std::vector<Isize> matched_element_index;
        for (Isize j = begin; j < end; j++) {
          const Isize candidate_local_index = target_side_index[static_cast<Usize>(j)];
          if (this->element_range_[static_cast<Usize>(candidate_local_index)].element_bound_upper_ >= query_lower) {
            matched_element_index.emplace_back(interface_begin_index + candidate_local_index);
          }
        }
        // The paired original face always covers this face's quadrature points at initialization.
        if (matched_element_index.empty()) [[unlikely]] {
          throw std::runtime_error(std::format("Cannot find interface candidate element for interface local index {}.",
                                               interface_local_index));
        }
        std::ranges::sort(matched_element_index);
        const Isize cache_id = static_cast<Isize>(candidate_offset.size()) - 1;
        const auto [group_iterator, is_inserted] =
            cache_group_map.try_emplace(std::move(matched_element_index), cache_id);
        mesh.interface_candidate_group_(interface_local_index) = group_iterator->second;
        if (is_inserted) {
          candidate_index.insert(candidate_index.end(), group_iterator->first.begin(), group_iterator->first.end());
          candidate_offset.emplace_back(static_cast<Isize>(candidate_index.size()));
        }
      }
    }
  }
  mesh.interface_candidate_offset_.resize(static_cast<Isize>(candidate_offset.size()));
  mesh.interface_candidate_index_.resize(static_cast<Isize>(candidate_index.size()));
  std::ranges::copy(candidate_offset, mesh.interface_candidate_offset_.data());
  std::ranges::copy(candidate_index, mesh.interface_candidate_index_.data());
  for (Isize i = 0; i < 2 * mesh.interface_number_; i++) {
    const InterfaceElementRange& current_range = this->element_range_[static_cast<Usize>(i)];
    mesh.interface_cos_theta_center_(i) = std::cos(current_range.theta_center_);
    mesh.interface_sin_theta_center_(i) = std::sin(current_range.theta_center_);
    mesh.interface_cos_half_angle_(i) = current_range.cos_half_angle_;
    mesh.interface_surface_type_(i) = current_range.surface_type_;
  }
}

template <typename AdjacencyElementTrait>
inline void AdjacencyElementInterfaceCandidateCache<AdjacencyElementTrait>::compute(
    AdjacencyElementMesh<AdjacencyElementTrait>& mesh,
    const Eigen::Vector<Real, AdjacencyElementTrait::kDimension + 1>& rotation_center,
    const Eigen::Vector<Real, 3>& rotation_axis) {
  mesh.interface_rotation_frame_.set(rotation_center, rotation_axis);
  this->computeElementRange(mesh, mesh.interface_rotation_frame_);
  this->groupInterfaceSurface(mesh);
  this->buildCandidateCache(mesh);
}

template <typename AdjacencyElementTrait>
inline void AdjacencyElementMesh<AdjacencyElementTrait>::computeAdjacencyElementInterfaceCandidateCache(
    [[maybe_unused]] const Eigen::Vector<Real, AdjacencyElementTrait::kDimension + 1>& rotation_center,
    [[maybe_unused]] const Eigen::Vector<Real, 3>& rotation_axis) {
  using enum ElementEnum;
  this->interface_candidate_group_.resize(2 * this->interface_number_);
  if constexpr (AdjacencyElementTrait::kElementType == Line) {
    const Isize interface_begin_index = this->interior_number_ + this->boundary_number_;
    this->interface_candidate_offset_.resize(3);
    this->interface_candidate_offset_ << 0, this->interface_number_, 2 * this->interface_number_;
    this->interface_candidate_index_.resize(2 * this->interface_number_);
    for (Isize i = 0; i < this->interface_number_; i++) {
      this->interface_candidate_group_(i) = 0;
      this->interface_candidate_group_(i + this->interface_number_) = 1;
      this->interface_candidate_index_(i) = interface_begin_index + this->interface_number_ + i;
      this->interface_candidate_index_(i + this->interface_number_) = interface_begin_index + i;
    }
  } else if constexpr (AdjacencyElementTrait::kElementType == Quadrangle) {
    this->interface_cos_theta_center_.resize(2 * this->interface_number_);
    this->interface_sin_theta_center_.resize(2 * this->interface_number_);
    this->interface_cos_half_angle_.resize(2 * this->interface_number_);
    this->interface_surface_type_.resize(2 * this->interface_number_);
    if (this->interface_number_ == 0) {
      this->interface_candidate_offset_.resize(1);
      this->interface_candidate_offset_(0) = 0;
      this->interface_candidate_index_.resize(0);
      return;
    }
    AdjacencyElementInterfaceCandidateCache<AdjacencyElementTrait> interface_candidate_cache;
    interface_candidate_cache.compute(*this, rotation_center, rotation_axis);
  }
}

template <typename AdjacencyElementTrait>
inline void AdjacencyElementMesh<AdjacencyElementTrait>::computeAdjacencyElementInterfaceSelectionGeometry() {
  using enum ElementEnum;
  tbb::parallel_for(
      tbb::blocked_range<Isize>(0, 2 * this->interface_number_), [&](const tbb::blocked_range<Isize>& range) -> void {
        for (Isize i = range.begin(); i != range.end(); i++) {
          const Eigen::Matrix<Real, AdjacencyElementTrait::kDimension + 1, AdjacencyElementTrait::kBasicNodeNumber>&
              basic_node_coordinate = this->node_coordinate_(this->interior_number_ + this->boundary_number_ + i)(
                  Eigen::placeholders::all, Eigen::seqN(0, AdjacencyElementTrait::kBasicNodeNumber));
          if constexpr (AdjacencyElementTrait::kElementType == Line) {
            this->center_node_coordinate_(i) = basic_node_coordinate.rowwise().mean();
          } else if constexpr (AdjacencyElementTrait::kElementType == Quadrangle) {
            Eigen::Vector<Real, AdjacencyElementTrait::kDimension + 1> vertical_vector =
                (basic_node_coordinate.col(1) - basic_node_coordinate.col(0))
                    .cross(basic_node_coordinate.col(3) - basic_node_coordinate.col(0));
            vertical_vector.normalize();
            this->vertical_vector_(i) = vertical_vector;
            for (Isize j = 0; j < AdjacencyElementTrait::kAdjacencyNumber; j++) {
              Eigen::Vector<Real, AdjacencyElementTrait::kDimension + 1> edge_direction =
                  basic_node_coordinate.col((j + 1) % AdjacencyElementTrait::kAdjacencyNumber) -
                  basic_node_coordinate.col(j);
              edge_direction.normalize();
              this->edge_normal_vector_(i).col(j) = vertical_vector.cross(edge_direction);
            }
          }
        }
      });
}

template <typename AdjacencyElementTrait>
struct InterfaceInverseMap {
  // Invert the linear reference line [-1, 1] -> R^2 using Gmsh's two endpoint nodes:
  // 0: -1, 1: 1.
  static void solveLinearInverse(const Eigen::Vector<Real, 2>& start_coordinate,
                                 const Eigen::Vector<Real, 2>& end_coordinate,
                                 const Eigen::Vector<Real, 2>& global_coordinate,
                                 Eigen::Vector<Real, 1>& local_coordinate) {
    const Eigen::Vector<Real, 2> center = 0.5_r * (start_coordinate + end_coordinate);
    const Eigen::Vector<Real, 2> half_chord = 0.5_r * (end_coordinate - start_coordinate);
    const Real half_chord_squared_norm = half_chord.squaredNorm();
    if (!(half_chord_squared_norm > kRealMin)) {
      local_coordinate.setZero();
      return;
    }
    local_coordinate(0) =
        std::clamp((global_coordinate - center).dot(half_chord) / half_chord_squared_norm, -2.0_r, 2.0_r);
  }

  // Invert the bilinear reference quad [-1, 1]^2 -> R^2 using Gmsh's four corner nodes:
  // 0: (-1, -1), 1: (1, -1), 2: (1, 1), 3: (-1, 1).
  static void solveBilinearInverse(const Eigen::Vector<Real, 4>& corner_u, const Eigen::Vector<Real, 4>& corner_v,
                                   const Real target_u, const Real target_v, Eigen::Vector<Real, 2>& local_coordinate) {
    const Real center_u = 0.25_r * (corner_u(0) + corner_u(1) + corner_u(2) + corner_u(3));
    const Real center_v = 0.25_r * (corner_v(0) + corner_v(1) + corner_v(2) + corner_v(3));
    const Real linear_xi_u = 0.25_r * (-corner_u(0) + corner_u(1) + corner_u(2) - corner_u(3));
    const Real linear_xi_v = 0.25_r * (-corner_v(0) + corner_v(1) + corner_v(2) - corner_v(3));
    const Real linear_eta_u = 0.25_r * (-corner_u(0) - corner_u(1) + corner_u(2) + corner_u(3));
    const Real linear_eta_v = 0.25_r * (-corner_v(0) - corner_v(1) + corner_v(2) + corner_v(3));
    const Real bilinear_u = 0.25_r * (corner_u(0) - corner_u(1) + corner_u(2) - corner_u(3));
    const Real bilinear_v = 0.25_r * (corner_v(0) - corner_v(1) + corner_v(2) - corner_v(3));
    const Real offset_u = target_u - center_u;
    const Real offset_v = target_v - center_v;
    const Real quad_orientation = linear_xi_u * linear_eta_v - linear_xi_v * linear_eta_u;
    const Real quadratic_a = bilinear_u * linear_eta_v - bilinear_v * linear_eta_u;
    const Real quadratic_b = quad_orientation - (bilinear_u * offset_v - bilinear_v * offset_u);
    const Real quadratic_c = offset_u * linear_xi_v - offset_v * linear_xi_u;
    const Real discriminant = quadratic_b * quadratic_b - 4.0_r * quadratic_a * quadratic_c;
    if (!(discriminant >= 0.0_r)) {
      local_coordinate.setZero();
      return;
    }
    const Real sqrt_discriminant = std::sqrt(discriminant);
    const Real signed_discriminant = quad_orientation >= 0.0_r ? sqrt_discriminant : -sqrt_discriminant;
    Real eta = 0.0_r;
    if (quadratic_b * signed_discriminant >= 0.0_r) {
      const Real denominator = quadratic_b + signed_discriminant;
      if (!(std::abs(denominator) > kRealMin)) {
        local_coordinate.setZero();
        return;
      }
      eta = -2.0_r * quadratic_c / denominator;
    } else if (std::abs(quadratic_a) > kRealMin) {
      eta = (-quadratic_b + signed_discriminant) / (2.0_r * quadratic_a);
    } else {
      local_coordinate.setZero();
      return;
    }
    const Real xi_direction_u = linear_xi_u + bilinear_u * eta;
    const Real xi_direction_v = linear_xi_v + bilinear_v * eta;
    const Real xi_direction_squared_norm = xi_direction_u * xi_direction_u + xi_direction_v * xi_direction_v;
    if (!(xi_direction_squared_norm > kRealMin)) {
      local_coordinate.setZero();
      return;
    }
    const Real xi =
        (xi_direction_u * (offset_u - linear_eta_u * eta) + xi_direction_v * (offset_v - linear_eta_v * eta)) /
        xi_direction_squared_norm;
    local_coordinate(0) = std::clamp(xi, -2.0_r, 2.0_r);
    local_coordinate(1) = std::clamp(eta, -2.0_r, 2.0_r);
  }

  static bool computeLocalCoordinate(
      const Eigen::Matrix<Real, 2, AdjacencyElementTrait::kAllNodeNumber>& node_coordinate,
      const Eigen::Vector<Real, 2>& global_coordinate,
      const Eigen::Matrix<Isize, 1, AdjacencyElementTrait::kBasisFunctionNumber>& lagrange_tensor_index,
      Eigen::Vector<Real, 1>& adjacency_local_coordinate)
    requires(AdjacencyElementTrait::kElementType == ElementEnum::Line)
  {
    solveLinearInverse(node_coordinate.col(0), node_coordinate.col(1), global_coordinate, adjacency_local_coordinate);
    const auto is_inside_reference_element = [&] -> bool {
      return std::abs(adjacency_local_coordinate(0)) <= 1.0_r + kRealTolerance;
    };
    std::array<Real, Lagrange<AdjacencyElementTrait::kPolynomialOrder>::kNodeNumber> basis_xi;
    std::array<Real, Lagrange<AdjacencyElementTrait::kPolynomialOrder>::kNodeNumber> derivative_xi;
    Real previous_delta = kRealMax;
    for (Isize iteration = 0; iteration < kInterfaceMaxNewtonIteration; iteration++) {
      Lagrange<AdjacencyElementTrait::kPolynomialOrder>::valueAndDerivative(adjacency_local_coordinate(0), basis_xi,
                                                                            derivative_xi);
      Eigen::Vector<Real, 2> difference_vector = -global_coordinate;
      Eigen::Vector<Real, 2> tangent_vector = Eigen::Vector<Real, 2>::Zero();
      for (Isize n = 0; n < AdjacencyElementTrait::kAllNodeNumber; n++) {
        const Usize xi_index = static_cast<Usize>(lagrange_tensor_index(0, n));
        difference_vector += node_coordinate.col(n) * basis_xi[xi_index];
        tangent_vector += node_coordinate.col(n) * derivative_xi[xi_index];
      }
      const Real hessian = tangent_vector.squaredNorm();
      if (!(hessian > kRealMin)) {
        return false;
      }
      const Real delta_local_coordinate = tangent_vector.dot(difference_vector) / hessian;
      const Real abs_delta = std::abs(delta_local_coordinate);
      if (abs_delta < kRealTolerance || (abs_delta >= previous_delta && abs_delta < kInterfaceStagnationTolerance)) {
        return is_inside_reference_element();
      }
      previous_delta = abs_delta;
      adjacency_local_coordinate(0) -= delta_local_coordinate;
    }
    return is_inside_reference_element();
  }

  static bool computeLocalCoordinate(
      const Eigen::Matrix<Real, 3, AdjacencyElementTrait::kAllNodeNumber>& node_coordinate,
      const Eigen::Vector<Real, 3>& global_coordinate, const InterfaceRotationFrame& rotation_frame,
      const InterfaceSurfaceEnum surface_type,
      const Eigen::Matrix<Isize, 2, AdjacencyElementTrait::kBasisFunctionNumber>& lagrange_tensor_index,
      Eigen::Vector<Real, 2>& adjacency_local_coordinate)
    requires(AdjacencyElementTrait::kElementType == ElementEnum::Quadrangle)
  {
    const Eigen::Matrix<Real, 3, 4> corner_offset =
        node_coordinate(Eigen::placeholders::all, Eigen::seqN(0, Eigen::fix<4>)).colwise() - rotation_frame.center_;
    const Eigen::Vector<Real, 3> query_offset = global_coordinate - rotation_frame.center_;
    Eigen::Vector<Real, 4> corner_u;
    Eigen::Vector<Real, 4> corner_v;
    Real target_u = 0.0_r;
    Real target_v = 0.0_r;
    Eigen::Vector<Real, 3> local_radial;
    Eigen::Vector<Real, 3> local_tangent;
    if (surface_type == InterfaceSurfaceEnum::Endcap) {
      corner_u = corner_offset.transpose() * rotation_frame.transverse_x_;
      corner_v = corner_offset.transpose() * rotation_frame.transverse_y_;
      target_u = rotation_frame.transverse_x_.dot(query_offset);
      target_v = rotation_frame.transverse_y_.dot(query_offset);
    } else {
      const Eigen::Vector<Real, 4> corner_transverse_x = corner_offset.transpose() * rotation_frame.transverse_x_;
      const Eigen::Vector<Real, 4> corner_transverse_y = corner_offset.transpose() * rotation_frame.transverse_y_;
      const Real mean_transverse_x = corner_transverse_x.sum();
      const Real mean_transverse_y = corner_transverse_y.sum();
      const Real mean_radius = std::sqrt(mean_transverse_x * mean_transverse_x + mean_transverse_y * mean_transverse_y);
      if (!(mean_radius > kRealTolerance)) {
        return false;
      }
      // Align the local angular zero with the current face center to avoid any +/-pi branch cut after rotation.
      const Real cos_reference = mean_transverse_x / mean_radius;
      const Real sin_reference = mean_transverse_y / mean_radius;
      local_radial = cos_reference * rotation_frame.transverse_x_ + sin_reference * rotation_frame.transverse_y_;
      local_tangent = -sin_reference * rotation_frame.transverse_x_ + cos_reference * rotation_frame.transverse_y_;
      for (Isize k = 0; k < 4; k++) {
        const Real local_x = cos_reference * corner_transverse_x(k) + sin_reference * corner_transverse_y(k);
        const Real local_y = -sin_reference * corner_transverse_x(k) + cos_reference * corner_transverse_y(k);
        corner_u(k) = std::atan2(local_y, local_x);
      }
      corner_v = corner_offset.transpose() * rotation_frame.axis_;
      target_u = std::atan2(local_tangent.dot(query_offset), local_radial.dot(query_offset));
      target_v = rotation_frame.axis_.dot(query_offset);
    }
    solveBilinearInverse(corner_u, corner_v, target_u, target_v, adjacency_local_coordinate);
    const auto is_inside_reference_element = [&] -> bool {
      return (adjacency_local_coordinate.array().abs() <= 1.0_r + kRealTolerance).all();
    };
    std::array<Real, Lagrange<AdjacencyElementTrait::kPolynomialOrder>::kNodeNumber> basis_xi;
    std::array<Real, Lagrange<AdjacencyElementTrait::kPolynomialOrder>::kNodeNumber> derivative_xi;
    std::array<Real, Lagrange<AdjacencyElementTrait::kPolynomialOrder>::kNodeNumber> basis_eta;
    std::array<Real, Lagrange<AdjacencyElementTrait::kPolynomialOrder>::kNodeNumber> derivative_eta;
    Eigen::Vector<Real, 3> evaluated_offset;
    Eigen::Matrix<Real, 3, 2> surface_tangent;
    Eigen::Vector<Real, 2> parametric_residual;
    Eigen::Matrix<Real, 2, 2> parametric_jacobian;
    Real previous_delta_squared = kRealMax;
    for (Isize iteration = 0; iteration < kInterfaceMaxNewtonIteration; iteration++) {
      Lagrange<AdjacencyElementTrait::kPolynomialOrder>::valueAndDerivative(adjacency_local_coordinate(0), basis_xi,
                                                                            derivative_xi);
      Lagrange<AdjacencyElementTrait::kPolynomialOrder>::valueAndDerivative(adjacency_local_coordinate(1), basis_eta,
                                                                            derivative_eta);
      evaluated_offset = -rotation_frame.center_;
      surface_tangent.setZero();
      for (Isize n = 0; n < AdjacencyElementTrait::kAllNodeNumber; n++) {
        const Usize xi_index = static_cast<Usize>(lagrange_tensor_index(0, n));
        const Usize eta_index = static_cast<Usize>(lagrange_tensor_index(1, n));
        const Real basis_value = basis_xi[xi_index] * basis_eta[eta_index];
        const Real basis_derivative_xi = derivative_xi[xi_index] * basis_eta[eta_index];
        const Real basis_derivative_eta = basis_xi[xi_index] * derivative_eta[eta_index];
        evaluated_offset += node_coordinate.col(n) * basis_value;
        surface_tangent.col(0) += node_coordinate.col(n) * basis_derivative_xi;
        surface_tangent.col(1) += node_coordinate.col(n) * basis_derivative_eta;
      }
      if (surface_type == InterfaceSurfaceEnum::Endcap) {
        parametric_residual(0) = rotation_frame.transverse_x_.dot(evaluated_offset) - target_u;
        parametric_residual(1) = rotation_frame.transverse_y_.dot(evaluated_offset) - target_v;
        parametric_jacobian.row(0).noalias() = rotation_frame.transverse_x_.transpose() * surface_tangent;
        parametric_jacobian.row(1).noalias() = rotation_frame.transverse_y_.transpose() * surface_tangent;
      } else {
        const Real local_u = local_radial.dot(evaluated_offset);
        const Real local_v = local_tangent.dot(evaluated_offset);
        const Real radius_squared = local_u * local_u + local_v * local_v;
        if (!(radius_squared > kRealMin)) {
          return false;
        }
        const Eigen::Vector<Real, 2> radial_derivative = surface_tangent.transpose() * local_radial;
        const Eigen::Vector<Real, 2> tangent_derivative = surface_tangent.transpose() * local_tangent;
        parametric_residual(0) = std::atan2(local_v, local_u) - target_u;
        parametric_residual(1) = rotation_frame.axis_.dot(evaluated_offset) - target_v;
        parametric_jacobian.row(0) =
            (local_u * tangent_derivative - local_v * radial_derivative).transpose() / radius_squared;
        parametric_jacobian.row(1).noalias() = rotation_frame.axis_.transpose() * surface_tangent;
      }
      const Real determinant =
          parametric_jacobian(0, 0) * parametric_jacobian(1, 1) - parametric_jacobian(0, 1) * parametric_jacobian(1, 0);
      if (!(std::abs(determinant) > kRealMin)) {
        return false;
      }
      const Eigen::Vector<Real, 2> delta_local_coordinate{
          (parametric_jacobian(1, 1) * parametric_residual(0) - parametric_jacobian(0, 1) * parametric_residual(1)) /
              determinant,
          (-parametric_jacobian(1, 0) * parametric_residual(0) + parametric_jacobian(0, 0) * parametric_residual(1)) /
              determinant};
      const Real delta_squared = delta_local_coordinate.squaredNorm();
      if (delta_squared < kRealTolerance * kRealTolerance ||
          (delta_squared >= previous_delta_squared &&
           delta_squared < kInterfaceStagnationTolerance * kInterfaceStagnationTolerance)) {
        return is_inside_reference_element();
      }
      previous_delta_squared = delta_squared;
      adjacency_local_coordinate -= delta_local_coordinate;
    }
    return is_inside_reference_element();
  }
};

#ifdef SUBROSA_DG_GPU
template <typename AdjacencyElementTrait>
struct InterfaceInverseMapDevice {
  [[nodiscard]] static Real dotProduct(const Device::StaticVector<Real, 3>& lhs,
                                       const Device::StaticVector<Real, 3>& rhs) {
    return lhs(0) * rhs(0) + lhs(1) * rhs(1) + lhs(2) * rhs(2);
  }

  // Invert the linear reference line [-1, 1] -> R^2 using Gmsh's two endpoint nodes:
  // 0: -1, 1: 1.
  static void solveLinearInverse(const Device::StaticVector<Real, 2>& start_coordinate,
                                 const Device::StaticVector<Real, 2>& end_coordinate,
                                 const Device::StaticVector<Real, 2>& global_coordinate,
                                 Device::StaticVector<Real, 1>& local_coordinate) {
    const Real center_x = 0.5_r * (start_coordinate(0) + end_coordinate(0));
    const Real center_y = 0.5_r * (start_coordinate(1) + end_coordinate(1));
    const Real half_chord_x = 0.5_r * (end_coordinate(0) - start_coordinate(0));
    const Real half_chord_y = 0.5_r * (end_coordinate(1) - start_coordinate(1));
    const Real half_chord_squared_norm = half_chord_x * half_chord_x + half_chord_y * half_chord_y;
    if (!(half_chord_squared_norm > kRealMin)) {
      local_coordinate.setZero();
      return;
    }
    const Real xi =
        ((global_coordinate(0) - center_x) * half_chord_x + (global_coordinate(1) - center_y) * half_chord_y) /
        half_chord_squared_norm;
    local_coordinate(0) = sycl::clamp(xi, -2.0_r, 2.0_r);
  }

  // Invert the bilinear reference quad [-1, 1]^2 -> R^2 using Gmsh's four corner nodes:
  // 0: (-1, -1), 1: (1, -1), 2: (1, 1), 3: (-1, 1).
  static void solveBilinearInverse(const Device::StaticVector<Real, 4>& corner_u,
                                   const Device::StaticVector<Real, 4>& corner_v, const Real target_u,
                                   const Real target_v, Device::StaticVector<Real, 2>& local_coordinate) {
    const Real center_u = 0.25_r * (corner_u(0) + corner_u(1) + corner_u(2) + corner_u(3));
    const Real center_v = 0.25_r * (corner_v(0) + corner_v(1) + corner_v(2) + corner_v(3));
    const Real linear_xi_u = 0.25_r * (-corner_u(0) + corner_u(1) + corner_u(2) - corner_u(3));
    const Real linear_xi_v = 0.25_r * (-corner_v(0) + corner_v(1) + corner_v(2) - corner_v(3));
    const Real linear_eta_u = 0.25_r * (-corner_u(0) - corner_u(1) + corner_u(2) + corner_u(3));
    const Real linear_eta_v = 0.25_r * (-corner_v(0) - corner_v(1) + corner_v(2) + corner_v(3));
    const Real bilinear_u = 0.25_r * (corner_u(0) - corner_u(1) + corner_u(2) - corner_u(3));
    const Real bilinear_v = 0.25_r * (corner_v(0) - corner_v(1) + corner_v(2) - corner_v(3));
    const Real offset_u = target_u - center_u;
    const Real offset_v = target_v - center_v;
    const Real quad_orientation = linear_xi_u * linear_eta_v - linear_xi_v * linear_eta_u;
    const Real quadratic_a = bilinear_u * linear_eta_v - bilinear_v * linear_eta_u;
    const Real quadratic_b = quad_orientation - (bilinear_u * offset_v - bilinear_v * offset_u);
    const Real quadratic_c = offset_u * linear_xi_v - offset_v * linear_xi_u;
    const Real discriminant = quadratic_b * quadratic_b - 4.0_r * quadratic_a * quadratic_c;
    if (!(discriminant >= 0.0_r)) {
      local_coordinate.setZero();
      return;
    }
    const Real sqrt_discriminant = sycl::sqrt(discriminant);
    const Real signed_discriminant = quad_orientation >= 0.0_r ? sqrt_discriminant : -sqrt_discriminant;
    Real eta = 0.0_r;
    if (quadratic_b * signed_discriminant >= 0.0_r) {
      const Real denominator = quadratic_b + signed_discriminant;
      if (!(sycl::fabs(denominator) > kRealMin)) {
        local_coordinate.setZero();
        return;
      }
      eta = -2.0_r * quadratic_c / denominator;
    } else if (sycl::fabs(quadratic_a) > kRealMin) {
      eta = (-quadratic_b + signed_discriminant) / (2.0_r * quadratic_a);
    } else {
      local_coordinate.setZero();
      return;
    }
    const Real xi_direction_u = linear_xi_u + bilinear_u * eta;
    const Real xi_direction_v = linear_xi_v + bilinear_v * eta;
    const Real xi_direction_squared_norm = xi_direction_u * xi_direction_u + xi_direction_v * xi_direction_v;
    if (!(xi_direction_squared_norm > kRealMin)) {
      local_coordinate.setZero();
      return;
    }
    const Real xi =
        (xi_direction_u * (offset_u - linear_eta_u * eta) + xi_direction_v * (offset_v - linear_eta_v * eta)) /
        xi_direction_squared_norm;
    local_coordinate(0) = sycl::clamp(xi, -2.0_r, 2.0_r);
    local_coordinate(1) = sycl::clamp(eta, -2.0_r, 2.0_r);
  }

  static bool computeLocalCoordinate(
      const Device::MatrixView<const Real, 2, AdjacencyElementTrait::kAllNodeNumber> node_coordinate,
      const Device::StaticVector<Real, 2>& global_coordinate,
      const Device::DenseMatrixView<const Isize, 1, AdjacencyElementTrait::kBasisFunctionNumber> lagrange_tensor_index,
      Device::StaticVector<Real, 1>& adjacency_local_coordinate)
    requires(AdjacencyElementTrait::kElementType == ElementEnum::Line)
  {
    Device::StaticVector<Real, 2> start_coordinate;
    Device::StaticVector<Real, 2> end_coordinate;
    start_coordinate(0) = node_coordinate(0, 0);
    start_coordinate(1) = node_coordinate(1, 0);
    end_coordinate(0) = node_coordinate(0, 1);
    end_coordinate(1) = node_coordinate(1, 1);
    solveLinearInverse(start_coordinate, end_coordinate, global_coordinate, adjacency_local_coordinate);
    const auto is_inside_reference_element = [&] -> bool {
      return sycl::fabs(adjacency_local_coordinate(0)) <= 1.0_r + kRealTolerance;
    };
    std::array<Real, Lagrange<AdjacencyElementTrait::kPolynomialOrder>::kNodeNumber> basis_xi;
    std::array<Real, Lagrange<AdjacencyElementTrait::kPolynomialOrder>::kNodeNumber> derivative_xi;
    Real previous_delta = kRealMax;
    for (Isize iteration = 0; iteration < kInterfaceMaxNewtonIteration; iteration++) {
      Lagrange<AdjacencyElementTrait::kPolynomialOrder>::valueAndDerivative(adjacency_local_coordinate(0), basis_xi,
                                                                            derivative_xi);
      Real difference_x = -global_coordinate(0);
      Real difference_y = -global_coordinate(1);
      Real tangent_x = 0.0_r;
      Real tangent_y = 0.0_r;
#pragma clang loop unroll(disable)
      for (Isize n = 0; n < AdjacencyElementTrait::kAllNodeNumber; n++) {
        const Isize xi_index = lagrange_tensor_index(0, n);
        const Real coordinate_x = node_coordinate(0, n);
        const Real coordinate_y = node_coordinate(1, n);
        const Real basis_value = Lagrange<AdjacencyElementTrait::kPolynomialOrder>::selectValue(basis_xi, xi_index);
        const Real basis_gradient =
            Lagrange<AdjacencyElementTrait::kPolynomialOrder>::selectValue(derivative_xi, xi_index);
        difference_x += coordinate_x * basis_value;
        difference_y += coordinate_y * basis_value;
        tangent_x += coordinate_x * basis_gradient;
        tangent_y += coordinate_y * basis_gradient;
      }
      const Real hessian = tangent_x * tangent_x + tangent_y * tangent_y;
      if (!(hessian > kRealMin)) {
        return false;
      }
      const Real delta_local_coordinate = (tangent_x * difference_x + tangent_y * difference_y) / hessian;
      const Real abs_delta = sycl::fabs(delta_local_coordinate);
      if (abs_delta < kRealTolerance || (abs_delta >= previous_delta && abs_delta < kInterfaceStagnationTolerance)) {
        return is_inside_reference_element();
      }
      previous_delta = abs_delta;
      adjacency_local_coordinate(0) -= delta_local_coordinate;
    }
    return is_inside_reference_element();
  }

  static bool computeLocalCoordinate(
      const Device::MatrixView<const Real, 3, AdjacencyElementTrait::kAllNodeNumber> node_coordinate,
      const Device::StaticVector<Real, 3>& global_coordinate, const InterfaceRotationFrameDevice& rotation_frame,
      const InterfaceSurfaceEnum surface_type,
      const Device::DenseMatrixView<const Isize, 2, AdjacencyElementTrait::kBasisFunctionNumber> lagrange_tensor_index,
      Device::StaticVector<Real, 2>& adjacency_local_coordinate)
    requires(AdjacencyElementTrait::kElementType == ElementEnum::Quadrangle)
  {
    Device::StaticVector<Real, 3> query_offset;
    for (Isize m = 0; m < 3; m++) {
      query_offset(m) = global_coordinate(m) - rotation_frame.center_(m);
    }
    Real target_u = 0.0_r;
    Real target_v = 0.0_r;
    Device::StaticVector<Real, 3> local_radial;
    Device::StaticVector<Real, 3> local_tangent;
    // Scope bilinear-guess temporaries so their live ranges do not overlap with the Newton loop registers.
    {
      Device::StaticVector<Real, 4> corner_u;
      Device::StaticVector<Real, 4> corner_v;
      if (surface_type == InterfaceSurfaceEnum::Endcap) {
        for (Isize k = 0; k < 4; k++) {
          Device::StaticVector<Real, 3> corner_offset;
          for (Isize m = 0; m < 3; m++) {
            corner_offset(m) = node_coordinate(m, k) - rotation_frame.center_(m);
          }
          corner_u(k) = dotProduct(rotation_frame.transverse_x_, corner_offset);
          corner_v(k) = dotProduct(rotation_frame.transverse_y_, corner_offset);
        }
        target_u = dotProduct(rotation_frame.transverse_x_, query_offset);
        target_v = dotProduct(rotation_frame.transverse_y_, query_offset);
      } else {
        Device::StaticVector<Real, 4> corner_transverse_x;
        Device::StaticVector<Real, 4> corner_transverse_y;
        Real mean_transverse_x = 0.0_r;
        Real mean_transverse_y = 0.0_r;
        for (Isize k = 0; k < 4; k++) {
          Device::StaticVector<Real, 3> corner_offset;
          for (Isize m = 0; m < 3; m++) {
            corner_offset(m) = node_coordinate(m, k) - rotation_frame.center_(m);
          }
          corner_transverse_x(k) = dotProduct(rotation_frame.transverse_x_, corner_offset);
          corner_transverse_y(k) = dotProduct(rotation_frame.transverse_y_, corner_offset);
          corner_v(k) = dotProduct(rotation_frame.axis_, corner_offset);
          mean_transverse_x += corner_transverse_x(k);
          mean_transverse_y += corner_transverse_y(k);
        }
        const Real mean_radius =
            sycl::sqrt(mean_transverse_x * mean_transverse_x + mean_transverse_y * mean_transverse_y);
        if (!(mean_radius > kRealTolerance)) {
          return false;
        }
        // Align the local angular zero with the current face center to avoid any +/-pi branch cut after rotation.
        const Real cos_reference = mean_transverse_x / mean_radius;
        const Real sin_reference = mean_transverse_y / mean_radius;
        for (Isize m = 0; m < 3; m++) {
          local_radial(m) =
              cos_reference * rotation_frame.transverse_x_(m) + sin_reference * rotation_frame.transverse_y_(m);
          local_tangent(m) =
              -sin_reference * rotation_frame.transverse_x_(m) + cos_reference * rotation_frame.transverse_y_(m);
        }
        for (Isize k = 0; k < 4; k++) {
          const Real local_x = cos_reference * corner_transverse_x(k) + sin_reference * corner_transverse_y(k);
          const Real local_y = -sin_reference * corner_transverse_x(k) + cos_reference * corner_transverse_y(k);
          corner_u(k) = sycl::atan2(local_y, local_x);
        }
        target_u = sycl::atan2(dotProduct(local_tangent, query_offset), dotProduct(local_radial, query_offset));
        target_v = dotProduct(rotation_frame.axis_, query_offset);
      }
      solveBilinearInverse(corner_u, corner_v, target_u, target_v, adjacency_local_coordinate);
    }
    const auto is_inside_reference_element = [&] -> bool {
      return sycl::fabs(adjacency_local_coordinate(0)) <= 1.0_r + kRealTolerance &&
             sycl::fabs(adjacency_local_coordinate(1)) <= 1.0_r + kRealTolerance;
    };
    Real previous_delta_squared = kRealMax;
    for (Isize iteration = 0; iteration < kInterfaceMaxNewtonIteration; iteration++) {
      std::array<Real, Lagrange<AdjacencyElementTrait::kPolynomialOrder>::kNodeNumber> basis_xi;
      std::array<Real, Lagrange<AdjacencyElementTrait::kPolynomialOrder>::kNodeNumber> derivative_xi;
      std::array<Real, Lagrange<AdjacencyElementTrait::kPolynomialOrder>::kNodeNumber> basis_eta;
      std::array<Real, Lagrange<AdjacencyElementTrait::kPolynomialOrder>::kNodeNumber> derivative_eta;
      Lagrange<AdjacencyElementTrait::kPolynomialOrder>::valueAndDerivative(adjacency_local_coordinate(0), basis_xi,
                                                                            derivative_xi);
      Lagrange<AdjacencyElementTrait::kPolynomialOrder>::valueAndDerivative(adjacency_local_coordinate(1), basis_eta,
                                                                            derivative_eta);
      Device::StaticVector<Real, 3> evaluated_offset;
      Device::StaticVector<Real, 3> tangent_xi;
      Device::StaticVector<Real, 3> tangent_eta;
      for (Isize m = 0; m < 3; m++) {
        evaluated_offset(m) = -rotation_frame.center_(m);
        tangent_xi(m) = 0.0_r;
        tangent_eta(m) = 0.0_r;
      }
#pragma clang loop unroll(disable)
      for (Isize n = 0; n < AdjacencyElementTrait::kAllNodeNumber; n++) {
        const Isize xi_index = lagrange_tensor_index(0, n);
        const Isize eta_index = lagrange_tensor_index(1, n);
        const Real basis_xi_value = Lagrange<AdjacencyElementTrait::kPolynomialOrder>::selectValue(basis_xi, xi_index);
        const Real basis_eta_value =
            Lagrange<AdjacencyElementTrait::kPolynomialOrder>::selectValue(basis_eta, eta_index);
        const Real derivative_xi_value =
            Lagrange<AdjacencyElementTrait::kPolynomialOrder>::selectValue(derivative_xi, xi_index);
        const Real derivative_eta_value =
            Lagrange<AdjacencyElementTrait::kPolynomialOrder>::selectValue(derivative_eta, eta_index);
        const Real basis_value = basis_xi_value * basis_eta_value;
        const Real basis_derivative_xi = derivative_xi_value * basis_eta_value;
        const Real basis_derivative_eta = basis_xi_value * derivative_eta_value;
        for (Isize m = 0; m < 3; m++) {
          const Real coordinate = node_coordinate(m, n);
          evaluated_offset(m) += coordinate * basis_value;
          tangent_xi(m) += coordinate * basis_derivative_xi;
          tangent_eta(m) += coordinate * basis_derivative_eta;
        }
      }
      // Keep the 2x2 Newton residual and Jacobian as flat scalars to avoid local-memory spills on device.
      Real residual_0 = 0.0_r;
      Real residual_1 = 0.0_r;
      Real jacobian_00 = 0.0_r;
      Real jacobian_01 = 0.0_r;
      Real jacobian_10 = 0.0_r;
      Real jacobian_11 = 0.0_r;
      if (surface_type == InterfaceSurfaceEnum::Endcap) {
        residual_0 = dotProduct(rotation_frame.transverse_x_, evaluated_offset) - target_u;
        residual_1 = dotProduct(rotation_frame.transverse_y_, evaluated_offset) - target_v;
        jacobian_00 = dotProduct(rotation_frame.transverse_x_, tangent_xi);
        jacobian_01 = dotProduct(rotation_frame.transverse_x_, tangent_eta);
        jacobian_10 = dotProduct(rotation_frame.transverse_y_, tangent_xi);
        jacobian_11 = dotProduct(rotation_frame.transverse_y_, tangent_eta);
      } else {
        const Real local_u = dotProduct(local_radial, evaluated_offset);
        const Real local_v = dotProduct(local_tangent, evaluated_offset);
        const Real radius_squared = local_u * local_u + local_v * local_v;
        if (!(radius_squared > kRealMin)) {
          return false;
        }
        const Real radial_derivative_xi = dotProduct(local_radial, tangent_xi);
        const Real tangent_derivative_xi = dotProduct(local_tangent, tangent_xi);
        const Real radial_derivative_eta = dotProduct(local_radial, tangent_eta);
        const Real tangent_derivative_eta = dotProduct(local_tangent, tangent_eta);
        residual_0 = sycl::atan2(local_v, local_u) - target_u;
        residual_1 = dotProduct(rotation_frame.axis_, evaluated_offset) - target_v;
        jacobian_00 = (local_u * tangent_derivative_xi - local_v * radial_derivative_xi) / radius_squared;
        jacobian_01 = (local_u * tangent_derivative_eta - local_v * radial_derivative_eta) / radius_squared;
        jacobian_10 = dotProduct(rotation_frame.axis_, tangent_xi);
        jacobian_11 = dotProduct(rotation_frame.axis_, tangent_eta);
      }
      const Real determinant = jacobian_00 * jacobian_11 - jacobian_01 * jacobian_10;
      if (!(sycl::fabs(determinant) > kRealMin)) {
        return false;
      }
      const Real delta_xi = (jacobian_11 * residual_0 - jacobian_01 * residual_1) / determinant;
      const Real delta_eta = (-jacobian_10 * residual_0 + jacobian_00 * residual_1) / determinant;
      const Real delta_squared = delta_xi * delta_xi + delta_eta * delta_eta;
      if (delta_squared < kRealTolerance * kRealTolerance ||
          (delta_squared >= previous_delta_squared &&
           delta_squared < kInterfaceStagnationTolerance * kInterfaceStagnationTolerance)) {
        return is_inside_reference_element();
      }
      previous_delta_squared = delta_squared;
      adjacency_local_coordinate(0) -= delta_xi;
      adjacency_local_coordinate(1) -= delta_eta;
    }
    return is_inside_reference_element();
  }
};
#endif  // SUBROSA_DG_GPU

template <typename AdjacencyElementTrait>
[[nodiscard]] inline bool AdjacencyElementMesh<AdjacencyElementTrait>::isOutsideAngularSpan(
    const Real selection_cos_theta, const Real selection_sin_theta, const Isize candidate_local_index) const {
  return selection_cos_theta * this->interface_cos_theta_center_(candidate_local_index) +
             selection_sin_theta * this->interface_sin_theta_center_(candidate_local_index) <
         this->interface_cos_half_angle_(candidate_local_index);
}

#ifdef SUBROSA_DG_GPU
template <typename AdjacencyElementTrait>
[[nodiscard]] inline bool AdjacencyInterfaceLookupViewDevice<AdjacencyElementTrait>::isOutsideAngularSpan(
    const Real selection_cos_theta, const Real selection_sin_theta, const Isize candidate_local_index) const {
  return selection_cos_theta * this->interface_cos_theta_center_(candidate_local_index) +
             selection_sin_theta * this->interface_sin_theta_center_(candidate_local_index) <
         this->interface_cos_half_angle_(candidate_local_index);
}
#endif  // SUBROSA_DG_GPU

template <typename AdjacencyElementTrait>
inline bool AdjacencyElementMesh<AdjacencyElementTrait>::computeAdjacencyElementLocalCoordinateFromGlobalCoordinate(
    const Eigen::Vector<Real, AdjacencyElementTrait::kDimension + 1>& global_coordinate,
    Eigen::Vector<Real, AdjacencyElementTrait::kDimension>& local_coordinate, const Isize element_index) const {
  using enum ElementEnum;
  const Eigen::Matrix<Real, AdjacencyElementTrait::kDimension + 1, AdjacencyElementTrait::kAllNodeNumber>&
      node_coordinate = this->node_coordinate_(element_index);
  if constexpr (AdjacencyElementTrait::kElementType == Line) {
    return InterfaceInverseMap<AdjacencyElementTrait>::computeLocalCoordinate(
        node_coordinate, global_coordinate, this->lagrange_tensor_index_, local_coordinate);
  } else if constexpr (AdjacencyElementTrait::kElementType == Quadrangle) {
    const Isize interface_local_index = element_index - this->interior_number_ - this->boundary_number_;
    return InterfaceInverseMap<AdjacencyElementTrait>::computeLocalCoordinate(
        node_coordinate, global_coordinate, this->interface_rotation_frame_,
        this->interface_surface_type_(interface_local_index), this->lagrange_tensor_index_, local_coordinate);
  }
}

template <typename AdjacencyElementTrait>
inline void AdjacencyElementMesh<AdjacencyElementTrait>::evaluateAdjacencyElementBasisFunctionFromLocalCoordinate(
    const Eigen::Vector<Real, AdjacencyElementTrait::kDimension>& local_coordinate,
    Eigen::Vector<Real, AdjacencyElementTrait::kBasisFunctionNumber>& basis_function_value) const {
  using enum ElementEnum;
  if constexpr (AdjacencyElementTrait::kElementType == Line) {
    std::array<Real, Lagrange<AdjacencyElementTrait::kPolynomialOrder>::kNodeNumber> basis_xi;
    Lagrange<AdjacencyElementTrait::kPolynomialOrder>::value(local_coordinate(0), basis_xi);
    for (Isize a = 0; a < AdjacencyElementTrait::kBasisFunctionNumber; a++) {
      basis_function_value(a) = basis_xi[static_cast<Usize>(this->lagrange_tensor_index_(0, a))];
    }
  } else if constexpr (AdjacencyElementTrait::kElementType == Quadrangle) {
    std::array<Real, Lagrange<AdjacencyElementTrait::kPolynomialOrder>::kNodeNumber> basis_xi;
    std::array<Real, Lagrange<AdjacencyElementTrait::kPolynomialOrder>::kNodeNumber> basis_eta;
    Lagrange<AdjacencyElementTrait::kPolynomialOrder>::value(local_coordinate(0), basis_xi);
    Lagrange<AdjacencyElementTrait::kPolynomialOrder>::value(local_coordinate(1), basis_eta);
    for (Isize a = 0; a < AdjacencyElementTrait::kBasisFunctionNumber; a++) {
      basis_function_value(a) = basis_xi[static_cast<Usize>(this->lagrange_tensor_index_(0, a))] *
                                basis_eta[static_cast<Usize>(this->lagrange_tensor_index_(1, a))];
    }
  }
}

template <typename AdjacencyElementTrait>
inline void AdjacencyElementMesh<AdjacencyElementTrait>::resolveAdjacencyOppositeElement(
    const Eigen::Vector<Real, AdjacencyElementTrait::kDimension + 1>& rotation_center,
    const Eigen::Matrix<Real, AdjacencyElementTrait::kDimension + 1, AdjacencyElementTrait::kDimension + 1>&
        rotation_matrix,
    const Eigen::Vector<Real, AdjacencyElementTrait::kDimension + 1>& global_coordinate,
    const Isize interface_local_index, Isize& opposite_element_index,
    Eigen::Vector<Real, AdjacencyElementTrait::kBasisFunctionNumber>& basis_function_value) const {
  using enum ElementEnum;
  Isize result_element_index = -1;
  const Isize interface_begin_index = this->interior_number_ + this->boundary_number_;
  const Isize cache_id = this->interface_candidate_group_(interface_local_index);
  const Isize begin = this->interface_candidate_offset_(cache_id);
  const Isize end = this->interface_candidate_offset_(cache_id + 1);
  // Here, for searches from the static side to the rotate side, we perform the calculations using inversely rotated
  // coordinates, avoiding the need to update the physical quantities used for lookups on the rotate side; for searches
  // from the rotate side to the static side, no changes are required.
  Eigen::Vector<Real, AdjacencyElementTrait::kDimension + 1> selection_coordinate;
  if (interface_local_index < this->interface_number_) {
    selection_coordinate = rotation_center + rotation_matrix.transpose() * (global_coordinate - rotation_center);
  } else {
    selection_coordinate = global_coordinate;
  }
  Real selection_cos_theta = 0.0_r;
  Real selection_sin_theta = 0.0_r;
  bool has_selection_angle = false;
  if constexpr (AdjacencyElementTrait::kElementType == Quadrangle) {
    const Eigen::Vector<Real, 3> selection_offset = selection_coordinate - this->interface_rotation_frame_.center_;
    const Real selection_x = this->interface_rotation_frame_.transverse_x_.dot(selection_offset);
    const Real selection_y = this->interface_rotation_frame_.transverse_y_.dot(selection_offset);
    const Real radius_squared = selection_x * selection_x + selection_y * selection_y;
    if (radius_squared > kRealMin) {
      const Real inverse_radius = 1.0_r / std::sqrt(radius_squared);
      selection_cos_theta = selection_x * inverse_radius;
      selection_sin_theta = selection_y * inverse_radius;
      has_selection_angle = true;
    }
  }
  if constexpr (AdjacencyElementTrait::kElementType == Line) {
    Real minimum_distance_squared = kRealMax;
    for (Isize i = begin; i < end; i++) {
      const Isize interface_element_index = this->interface_candidate_index_(i);
      const Isize candidate_local_index = interface_element_index - interface_begin_index;
      const Real distance_squared =
          (this->center_node_coordinate_(candidate_local_index) - selection_coordinate).squaredNorm();
      if (distance_squared < minimum_distance_squared) {
        minimum_distance_squared = distance_squared;
        result_element_index = interface_element_index;
      }
    }
  } else if constexpr (AdjacencyElementTrait::kElementType == Quadrangle) {
    Real minimum_abs_height = kRealMax;
    Real best_min_edge_distance = -kRealMax;
    for (Isize i = begin; i < end; i++) {
      const Isize interface_element_index = this->interface_candidate_index_(i);
      const Isize candidate_local_index = interface_element_index - interface_begin_index;
      if (has_selection_angle &&
          this->isOutsideAngularSpan(selection_cos_theta, selection_sin_theta, candidate_local_index)) {
        continue;
      }
      const Eigen::Matrix<Real, AdjacencyElementTrait::kDimension + 1, AdjacencyElementTrait::kBasicNodeNumber>&
          basic_node_coordinate = this->node_coordinate_initial_(interface_element_index)(
              Eigen::placeholders::all, Eigen::seqN(0, AdjacencyElementTrait::kBasicNodeNumber));
      const Eigen::Vector<Real, AdjacencyElementTrait::kDimension + 1>& vertical_vector =
          this->vertical_vector_(candidate_local_index);
      const Eigen::Matrix<Real, AdjacencyElementTrait::kDimension + 1, AdjacencyElementTrait::kAdjacencyNumber>&
          edge_normal_vector = this->edge_normal_vector_(candidate_local_index);
      const Real height = vertical_vector.transpose() * (selection_coordinate - basic_node_coordinate.col(0));
      const Eigen::Vector<Real, AdjacencyElementTrait::kDimension + 1> projected_coordinate =
          selection_coordinate - height * vertical_vector;
      bool is_inside_edges = true;
      Real min_edge_distance = kRealMax;
      for (Isize j = 0; j < AdjacencyElementTrait::kAdjacencyNumber; j++) {
        const Real signed_distance =
            edge_normal_vector.col(j).transpose() * (projected_coordinate - basic_node_coordinate.col(j));
        if (signed_distance < -kRealTolerance) {
          is_inside_edges = false;
          break;
        }
        min_edge_distance = std::min(min_edge_distance, signed_distance);
      }
      if (!is_inside_edges) {
        continue;
      }
      // Prefer the closer plane, breaking coplanar and shared-edge near-ties by larger inward edge margin.
      const Real abs_height = std::abs(height);
      const Real height_difference = abs_height - minimum_abs_height;
      if (height_difference < -kRealTolerance ||
          (height_difference <= kRealTolerance && min_edge_distance > best_min_edge_distance)) {
        minimum_abs_height = std::min(minimum_abs_height, abs_height);
        best_min_edge_distance = min_edge_distance;
        result_element_index = interface_element_index;
      }
    }
  }
  const Isize fast_element_index = result_element_index;
  result_element_index = -1;
  Eigen::Vector<Real, AdjacencyElementTrait::kDimension> local_coordinate;
  local_coordinate.setZero();
  const Isize solve_begin = (fast_element_index >= 0) ? (begin - 1) : begin;
  Real minimum_projection_distance_squared = kRealMax;
  for (Isize k = solve_begin; k < end; k++) {
    const bool is_fast_attempt = (k < begin);
    const Isize candidate = is_fast_attempt ? fast_element_index : this->interface_candidate_index_(k);
    if (!is_fast_attempt) {
      if (candidate == fast_element_index) {
        continue;
      }
      if constexpr (AdjacencyElementTrait::kElementType == Quadrangle) {
        const Isize candidate_local_index = candidate - interface_begin_index;
        if (has_selection_angle &&
            this->isOutsideAngularSpan(selection_cos_theta, selection_sin_theta, candidate_local_index)) {
          continue;
        }
      }
    }
    Eigen::Vector<Real, AdjacencyElementTrait::kDimension> candidate_local_coordinate;
    candidate_local_coordinate.setZero();
    // The inverse map reads current nodes, so use the original current query, not selection_coordinate.
    const bool inside = this->computeAdjacencyElementLocalCoordinateFromGlobalCoordinate(
        global_coordinate, candidate_local_coordinate, candidate);
    if (is_fast_attempt) {
      if (inside) {
        result_element_index = candidate;
        local_coordinate = candidate_local_coordinate;
        break;
      }
      // Retain the fast candidate's local coordinate as a last-resort backup if no fallback candidate is inside.
      local_coordinate = candidate_local_coordinate;
      continue;
    }
    if (!inside) {
      continue;
    }
    Eigen::Vector<Real, AdjacencyElementTrait::kBasisFunctionNumber> candidate_basis_value;
    this->evaluateAdjacencyElementBasisFunctionFromLocalCoordinate(candidate_local_coordinate, candidate_basis_value);
    const Eigen::Vector<Real, AdjacencyElementTrait::kDimension + 1> projected_coordinate =
        this->node_coordinate_(candidate) * candidate_basis_value;
    const Real distance_squared = (projected_coordinate - global_coordinate).squaredNorm();
    if (distance_squared < minimum_projection_distance_squared) {
      minimum_projection_distance_squared = distance_squared;
      result_element_index = candidate;
      local_coordinate = candidate_local_coordinate;
    }
  }
  if (result_element_index < 0) {
    result_element_index = fast_element_index;
  }
  opposite_element_index = result_element_index;
  this->evaluateAdjacencyElementBasisFunctionFromLocalCoordinate(local_coordinate, basis_function_value);
}

#ifdef SUBROSA_DG_GPU
template <typename AdjacencyElementTrait>
inline bool
AdjacencyInterfaceLookupViewDevice<AdjacencyElementTrait>::computeAdjacencyElementLocalCoordinateFromGlobalCoordinate(
    const Device::StaticVector<Real, AdjacencyElementTrait::kDimension + 1>& global_coordinate,
    Device::StaticVector<Real, AdjacencyElementTrait::kDimension>& local_coordinate, const Isize element_index) const {
  using enum ElementEnum;
  const Device::MatrixView<const Real, AdjacencyElementTrait::kDimension + 1, AdjacencyElementTrait::kAllNodeNumber>
      node_coordinate = this->node_coordinate_.view(element_index);
  if constexpr (AdjacencyElementTrait::kElementType == Line) {
    return InterfaceInverseMapDevice<AdjacencyElementTrait>::computeLocalCoordinate(
        node_coordinate, global_coordinate, this->lagrange_tensor_index_, local_coordinate);
  } else if constexpr (AdjacencyElementTrait::kElementType == Quadrangle) {
    const Isize interface_local_index = element_index - this->interior_number_ - this->boundary_number_;
    return InterfaceInverseMapDevice<AdjacencyElementTrait>::computeLocalCoordinate(
        node_coordinate, global_coordinate, this->interface_rotation_frame_,
        this->interface_surface_type_(interface_local_index), this->lagrange_tensor_index_, local_coordinate);
  }
}

template <typename AdjacencyElementTrait>
[[nodiscard]] inline Real AdjacencyInterfaceLookupViewDevice<AdjacencyElementTrait>::evaluateTensorBasisValue(
    const std::array<Real, Lagrange<AdjacencyElementTrait::kPolynomialOrder>::kNodeNumber>& basis_xi,
    [[maybe_unused]] const std::array<Real, Lagrange<AdjacencyElementTrait::kPolynomialOrder>::kNodeNumber>& basis_eta,
    const Isize node_index) const {
  Real basis_value = Lagrange<AdjacencyElementTrait::kPolynomialOrder>::selectValue(
      basis_xi, this->lagrange_tensor_index_(0, node_index));
  if constexpr (AdjacencyElementTrait::kElementType == ElementEnum::Quadrangle) {
    basis_value *= Lagrange<AdjacencyElementTrait::kPolynomialOrder>::selectValue(
        basis_eta, this->lagrange_tensor_index_(1, node_index));
  }
  return basis_value;
}

template <typename AdjacencyElementTrait>
inline void AdjacencyInterfaceLookupViewDevice<AdjacencyElementTrait>::resolveAdjacencyOppositeElement(
    const Device::DenseVectorView<const Real, AdjacencyElementTrait::kDimension + 1> rotation_center,
    const Device::DenseMatrixView<const Real, AdjacencyElementTrait::kDimension + 1,
                                  AdjacencyElementTrait::kDimension + 1>
        rotation_matrix,
    const Device::StaticVector<Real, AdjacencyElementTrait::kDimension + 1>& global_coordinate,
    const Isize interface_local_index, Isize& opposite_element_index,
    Device::StaticVector<Real, AdjacencyElementTrait::kDimension>& local_coordinate) const {
  using enum ElementEnum;
  Isize result_element_index = -1;
  const Isize interface_begin_index = this->interior_number_ + this->boundary_number_;
  const Isize cache_id = this->interface_candidate_group_(interface_local_index);
  const Isize begin = this->interface_candidate_offset_(cache_id);
  const Isize end = this->interface_candidate_offset_(cache_id + 1);
  // Here, for searches from the static side to the rotate side, we perform the calculations using inversely rotated
  // coordinates, avoiding the need to update the physical quantities used for lookups on the rotate side; for searches
  // from the rotate side to the static side, no changes are required.
  Device::StaticVector<Real, AdjacencyElementTrait::kDimension + 1> selection_coordinate;
  if (interface_local_index < this->interface_number_) {
    for (Isize m = 0; m < AdjacencyElementTrait::kDimension + 1; m++) {
      selection_coordinate(m) = rotation_center(m);
      for (Isize n = 0; n < AdjacencyElementTrait::kDimension + 1; n++) {
        selection_coordinate(m) += rotation_matrix(n, m) * (global_coordinate(n) - rotation_center(n));
      }
    }
  } else {
    for (Isize m = 0; m < AdjacencyElementTrait::kDimension + 1; m++) {
      selection_coordinate(m) = global_coordinate(m);
    }
  }
  Real selection_cos_theta = 0.0_r;
  Real selection_sin_theta = 0.0_r;
  bool has_selection_angle = false;
  if constexpr (AdjacencyElementTrait::kElementType == Quadrangle) {
    Real selection_x = 0.0_r;
    Real selection_y = 0.0_r;
    for (Isize m = 0; m < 3; m++) {
      const Real offset = selection_coordinate(m) - this->interface_rotation_frame_.center_(m);
      selection_x += this->interface_rotation_frame_.transverse_x_(m) * offset;
      selection_y += this->interface_rotation_frame_.transverse_y_(m) * offset;
    }
    const Real radius_squared = selection_x * selection_x + selection_y * selection_y;
    if (radius_squared > kRealMin) {
      const Real inverse_radius = sycl::rsqrt(radius_squared);
      selection_cos_theta = selection_x * inverse_radius;
      selection_sin_theta = selection_y * inverse_radius;
      has_selection_angle = true;
    }
  }
  if constexpr (AdjacencyElementTrait::kElementType == Line) {
    Real minimum_distance_squared = kRealMax;
    for (Isize i = begin; i < end; i++) {
      const Isize interface_element_index = this->interface_candidate_index_(i);
      const Isize candidate_local_index = interface_element_index - interface_begin_index;
      Real distance_squared = 0.0_r;
      const Device::VectorView<const Real, AdjacencyElementTrait::kDimension + 1> center_node_coordinate =
          this->center_node_coordinate_.view(candidate_local_index);
      for (Isize m = 0; m < AdjacencyElementTrait::kDimension + 1; m++) {
        distance_squared += (center_node_coordinate(m) - selection_coordinate(m)) *
                            (center_node_coordinate(m) - selection_coordinate(m));
      }
      if (distance_squared < minimum_distance_squared) {
        minimum_distance_squared = distance_squared;
        result_element_index = interface_element_index;
      }
    }
  } else if constexpr (AdjacencyElementTrait::kElementType == Quadrangle) {
    Real minimum_abs_height = kRealMax;
    Real best_min_edge_distance = -kRealMax;
    for (Isize i = begin; i < end; i++) {
      const Isize interface_element_index = this->interface_candidate_index_(i);
      const Isize candidate_local_index = interface_element_index - interface_begin_index;
      if (has_selection_angle &&
          this->isOutsideAngularSpan(selection_cos_theta, selection_sin_theta, candidate_local_index)) {
        continue;
      }
      Device::StaticVector<Real, AdjacencyElementTrait::kDimension + 1> projected_coordinate;
      const Device::MatrixView<const Real, AdjacencyElementTrait::kDimension + 1,
                               AdjacencyElementTrait::kBasicNodeNumber>
          basic_node_coordinate = this->node_coordinate_initial_.slice(
              interface_element_index, Device::Slice<AdjacencyElementTrait::kDimension + 1>::all(),
              Device::Slice<AdjacencyElementTrait::kBasicNodeNumber>::seqN(0));
      const Device::VectorView<const Real, AdjacencyElementTrait::kDimension + 1> vertical_vector =
          this->vertical_vector_.view(candidate_local_index);
      const Device::MatrixView<const Real, AdjacencyElementTrait::kDimension + 1,
                               AdjacencyElementTrait::kAdjacencyNumber>
          edge_normal_vector = this->edge_normal_vector_.view(candidate_local_index);
      Real height = 0.0_r;
      for (Isize m = 0; m < AdjacencyElementTrait::kDimension + 1; m++) {
        height += vertical_vector(m) * (selection_coordinate(m) - basic_node_coordinate(m, 0));
      }
      for (Isize m = 0; m < AdjacencyElementTrait::kDimension + 1; m++) {
        projected_coordinate(m) = selection_coordinate(m) - height * vertical_vector(m);
      }
      bool is_inside_edges = true;
      Real min_edge_distance = kRealMax;
      for (Isize j = 0; j < AdjacencyElementTrait::kAdjacencyNumber; j++) {
        Real signed_distance = 0.0_r;
        for (Isize m = 0; m < AdjacencyElementTrait::kDimension + 1; m++) {
          signed_distance += edge_normal_vector(m, j) * (projected_coordinate(m) - basic_node_coordinate(m, j));
        }
        if (signed_distance < -kRealTolerance) {
          is_inside_edges = false;
          break;
        }
        min_edge_distance = sycl::min(min_edge_distance, signed_distance);
      }
      if (!is_inside_edges) {
        continue;
      }
      // Prefer the closer plane, breaking coplanar and shared-edge near-ties by larger inward edge margin.
      const Real abs_height = sycl::fabs(height);
      const Real height_difference = abs_height - minimum_abs_height;
      if (height_difference < -kRealTolerance ||
          (height_difference <= kRealTolerance && min_edge_distance > best_min_edge_distance)) {
        minimum_abs_height = sycl::min(minimum_abs_height, abs_height);
        best_min_edge_distance = min_edge_distance;
        result_element_index = interface_element_index;
      }
    }
  }
  // Keep a single Newton call site for both the fast geometric match and the curved-face fallback to avoid
  // duplicating the inverse-map frame in device code.
  const Isize fast_element_index = result_element_index;
  result_element_index = -1;
  local_coordinate.setZero();
  const Isize solve_begin = (fast_element_index >= 0) ? (begin - 1) : begin;
  Real minimum_projection_distance_squared = kRealMax;
  for (Isize k = solve_begin; k < end; k++) {
    const bool is_fast_attempt = (k < begin);
    const Isize candidate = is_fast_attempt ? fast_element_index : this->interface_candidate_index_(k);
    if (!is_fast_attempt) {
      if (candidate == fast_element_index) {
        continue;
      }
      if constexpr (AdjacencyElementTrait::kElementType == Quadrangle) {
        const Isize candidate_local_index = candidate - interface_begin_index;
        if (has_selection_angle &&
            this->isOutsideAngularSpan(selection_cos_theta, selection_sin_theta, candidate_local_index)) {
          continue;
        }
      }
    }
    Device::StaticVector<Real, AdjacencyElementTrait::kDimension> candidate_local_coordinate;
    candidate_local_coordinate.setZero();
    // Match the current query to current nodes, as in the host fallback.
    const bool inside = this->computeAdjacencyElementLocalCoordinateFromGlobalCoordinate(
        global_coordinate, candidate_local_coordinate, candidate);
    if (is_fast_attempt) {
      if (inside) {
        result_element_index = candidate;
        local_coordinate = candidate_local_coordinate;
        break;
      }
      // Retain the fast candidate's local coordinate as a last-resort backup if no fallback candidate is inside.
      local_coordinate = candidate_local_coordinate;
      continue;
    }
    if (!inside) {
      continue;
    }
    std::array<Real, Lagrange<AdjacencyElementTrait::kPolynomialOrder>::kNodeNumber> basis_xi;
    Lagrange<AdjacencyElementTrait::kPolynomialOrder>::value(candidate_local_coordinate(0), basis_xi);
    [[maybe_unused]] std::array<Real, Lagrange<AdjacencyElementTrait::kPolynomialOrder>::kNodeNumber> basis_eta;
    if constexpr (AdjacencyElementTrait::kElementType == Quadrangle) {
      Lagrange<AdjacencyElementTrait::kPolynomialOrder>::value(candidate_local_coordinate(1), basis_eta);
    }
    const Device::MatrixView<const Real, AdjacencyElementTrait::kDimension + 1, AdjacencyElementTrait::kAllNodeNumber>
        node_coordinate = this->node_coordinate_.view(candidate);
    Real distance_squared = 0.0_r;
    for (Isize m = 0; m < AdjacencyElementTrait::kDimension + 1; m++) {
      Real projected_coordinate = 0.0_r;
#pragma clang loop unroll(disable)
      for (Isize n = 0; n < AdjacencyElementTrait::kAllNodeNumber; n++) {
        projected_coordinate += node_coordinate(m, n) * this->evaluateTensorBasisValue(basis_xi, basis_eta, n);
      }
      const Real difference = projected_coordinate - global_coordinate(m);
      distance_squared += difference * difference;
    }
    if (distance_squared < minimum_projection_distance_squared) {
      minimum_projection_distance_squared = distance_squared;
      result_element_index = candidate;
      local_coordinate = candidate_local_coordinate;
    }
  }
  if (result_element_index < 0) {
    result_element_index = fast_element_index;
  }
  opposite_element_index = result_element_index;
}
#endif  // SUBROSA_DG_GPU

}  // namespace SubrosaDG

#endif  // SUBROSA_DG_INTERFACE_GEOMETRY_CPP_

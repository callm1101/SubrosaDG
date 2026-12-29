/**
 * @file Element.cpp
 * @brief The header file of Element.
 *
 * @author Yufei.Liu, Calm.Liu@outlook.com
 * @date 2023-11-07
 *
 * @version 0.1.0
 * @copyright Copyright (c) 2022 - 2027 by SubrosaDG developers. All rights reserved.
 * SubrosaDG is free software and is distributed under the MIT license.
 */

#ifndef SUBROSA_DG_ELEMENT_CPP_
#define SUBROSA_DG_ELEMENT_CPP_

#include <gmsh.h>
#include <oneapi/tbb.h>

#include <Eigen/Core>
#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <flat_map>
#include <format>
#include <magic_enum/magic_enum.hpp>
#include <ranges>
#include <span>
#include <stdexcept>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include "Mesh/ReadControl.cpp"
#include "Solver/SimulationControl.cpp"
#include "Utils/BasicDataType.cpp"
#include "Utils/Concept.cpp"
#include "Utils/Constant.cpp"
#include "Utils/Enum.cpp"
#include "Utils/MassOperator.cpp"
#include "Utils/MatrixDevice.cpp"

namespace SubrosaDG {

template <typename AdjacencyElementTrait, typename VolumeElementTrait>
inline std::pair<Isize, Isize> getAdjacencyElementParentAndSelfSequence(const Isize adjacency_number) {
  if constexpr (AdjacencyElementTrait::kElementType == ElementEnum::Point ||
                AdjacencyElementTrait::kElementType == ElementEnum::Line) {
    return std::make_pair(adjacency_number / VolumeElementTrait::kAdjacencyNumber,
                          adjacency_number % VolumeElementTrait::kAdjacencyNumber);
  } else if constexpr (AdjacencyElementTrait::kElementType == ElementEnum::Triangle) {
    if constexpr (VolumeElementTrait::kElementType == ElementEnum::Tetrahedron) {
      return std::make_pair(adjacency_number / VolumeElementTrait::kAdjacencyNumber,
                            adjacency_number % VolumeElementTrait::kAdjacencyNumber);
    } else if constexpr (VolumeElementTrait::kElementType == ElementEnum::Pyramid) {
      return std::make_pair(adjacency_number / (VolumeElementTrait::kAdjacencyNumber - 1),
                            adjacency_number % (VolumeElementTrait::kAdjacencyNumber - 1));
    } else {
      static_assert(false, "Unsupported VolumeElementTrait for triangle adjacency.");
    }
  } else if constexpr (AdjacencyElementTrait::kElementType == ElementEnum::Quadrangle) {
    if constexpr (VolumeElementTrait::kElementType == ElementEnum::Pyramid) {
      return std::make_pair(adjacency_number, 4);
    } else if constexpr (VolumeElementTrait::kElementType == ElementEnum::Hexahedron) {
      return std::make_pair(adjacency_number / VolumeElementTrait::kAdjacencyNumber,
                            adjacency_number % VolumeElementTrait::kAdjacencyNumber);
    } else {
      static_assert(false, "Unsupported VolumeElementTrait for quadrangle adjacency.");
    }
  } else {
    static_assert(false, "Unsupported AdjacencyElementTrait.");
  }
}

template <int Dimension>
struct HilbertCurve {
  static constexpr Usize kDimension{static_cast<Usize>(Dimension)};
  static constexpr std::uint32_t kBits{(Dimension == 3) ? 21U : 31U};
  static constexpr std::uint32_t kMaxQuantizedInteger{(std::uint32_t{1} << kBits) - 1U};
  static constexpr double kMaxQuantizedCoordinate{static_cast<double>(kMaxQuantizedInteger)};

  [[nodiscard]] static std::uint64_t encode(std::array<std::uint32_t, kDimension> coordinates) {
    if constexpr (Dimension == 1) {
      return static_cast<std::uint64_t>(coordinates[0]);
    } else {
      constexpr std::uint32_t kMaxBit{std::uint32_t{1} << (kBits - 1U)};
      // Skilling's AxestoTranspose transforms integer grid coordinates into transposed Hilbert bits.
      for (std::uint32_t bit = kMaxBit; bit > 1U; bit >>= 1U) {
        const std::uint32_t mask = bit - 1U;
        for (Usize axis = 0; axis < kDimension; axis++) {
          if ((coordinates[axis] & bit) != 0U) {
            coordinates[0] ^= mask;
          } else {
            const std::uint32_t exchange = (coordinates[0] ^ coordinates[axis]) & mask;
            coordinates[0] ^= exchange;
            coordinates[axis] ^= exchange;
          }
        }
      }
      for (Usize axis = 1; axis < kDimension; axis++) {
        coordinates[axis] ^= coordinates[axis - 1];
      }
      std::uint32_t gray_shift = 0U;
      for (std::uint32_t bit = kMaxBit; bit > 1U; bit >>= 1U) {
        if ((coordinates[kDimension - 1] & bit) != 0U) {
          gray_shift ^= bit - 1U;
        }
      }
      for (Usize axis = 0; axis < kDimension; axis++) {
        coordinates[axis] ^= gray_shift;
      }
      std::uint64_t key{0};
      for (std::uint32_t bit_index = kBits; bit_index > 0U; bit_index--) {
        const std::uint32_t shift = bit_index - 1U;
        for (Usize axis = 0; axis < kDimension; axis++) {
          key = (key << 1U) | static_cast<std::uint64_t>((coordinates[axis] >> shift) & 1U);
        }
      }
      return key;
    }
  }
};

template <typename AdjacencyElementTrait>
template <Is1dElement VolumeElementTrait>
inline void AdjacencyElementMeshSupplemental<AdjacencyElementTrait>::getAdjacencyElementPerVolumeInformationMap(
    const MeshPhysical& physical)
  requires Is0dElement<AdjacencyElementTrait>
{
  std::vector<std::size_t> element_tags;
  std::vector<std::size_t> element_node_tags;
  gmsh::model::mesh::getElementsByType(VolumeElementTrait::kGmshTypeNumber, element_tags, element_node_tags);
  std::vector<std::size_t> adjacency_node_tags;
  const Usize element_number = static_cast<Usize>(element_tags.size());
  const Usize all_adjacency_number = static_cast<Usize>(element_tags.size() * 2);
  for (Usize i = 0; i < element_number; i++) {
    adjacency_node_tags.emplace_back(element_node_tags[i * VolumeElementTrait::kAllNodeNumber]);
    adjacency_node_tags.emplace_back(element_node_tags[i * VolumeElementTrait::kAllNodeNumber + 1]);
  }
  for (Usize i = 0; i < all_adjacency_number; i++) {
    const Isize point_tag = static_cast<Isize>(adjacency_node_tags[i]);
    const auto [entry, is_inserted] = this->information_map_.try_emplace(point_tag);
    PerAdjacencyElementInformation<AdjacencyElementTrait>& adjacency_information = entry->second;
    if (is_inserted) {
      adjacency_information.node_tag_[0] = point_tag;
    } else {
      adjacency_information.is_recorded_ = true;
    }
    const std::pair<Isize, Isize> parent_and_self_sequence =
        getAdjacencyElementParentAndSelfSequence<AdjacencyElementTrait, VolumeElementTrait>(static_cast<Isize>(i));
    const Isize parent_gmsh_tag = static_cast<Isize>(element_tags[static_cast<Usize>(parent_and_self_sequence.first)]);
    const Usize parent_gmsh_physical_index =
        static_cast<Usize>(physical.gmsh_tag_to_element_physical_information_.at(parent_gmsh_tag).gmsh_physical_index_);
    const InteriorConditionEnum parent_interior_condition_type =
        physical.information_[parent_gmsh_physical_index - 1].interior_condition_type_ == InteriorConditionEnum::Rotate
            ? InteriorConditionEnum::Rotate
            : InteriorConditionEnum::Static;
    adjacency_information.parents_.push_back(AdjacencyParentRecord{
        .gmsh_tag_ = parent_gmsh_tag,
        .adjacency_sequence_ = parent_and_self_sequence.second,
        .gmsh_type_ = VolumeElementTrait::kGmshTypeNumber,
        .interior_condition_type_ = parent_interior_condition_type,
    });
  }
}

template <typename AdjacencyElementTrait>
template <Is2dElement VolumeElementTrait>
inline void AdjacencyElementMeshSupplemental<AdjacencyElementTrait>::getAdjacencyElementPerVolumeInformationMap(
    const MeshPhysical& physical)
  requires Is1dElement<AdjacencyElementTrait>
{
  std::vector<std::size_t> adjacency_node_tags;
  gmsh::model::mesh::getElementEdgeNodes(VolumeElementTrait::kGmshTypeNumber, adjacency_node_tags);
  std::vector<std::size_t> adjacency_basic_node_tags;
  gmsh::model::mesh::getElementEdgeNodes(VolumeElementTrait::kGmshTypeNumber, adjacency_basic_node_tags, -1, true);
  const Usize all_adjacency_number =
      static_cast<Usize>(adjacency_node_tags.size() / AdjacencyElementTrait::kAllNodeNumber);
  std::vector<std::size_t> edge_tags;
  std::vector<int> edge_orientations;
  gmsh::model::mesh::getEdges(adjacency_basic_node_tags, edge_tags, edge_orientations);
  std::vector<std::size_t> element_tags;
  std::vector<std::size_t> element_node_tags;
  gmsh::model::mesh::getElementsByType(VolumeElementTrait::kGmshTypeNumber, element_tags, element_node_tags);
  for (Usize i = 0; i < all_adjacency_number; i++) {
    const Isize edge_tag = static_cast<Isize>(edge_tags[i]);
    const auto [entry, is_inserted] = this->information_map_.try_emplace(edge_tag);
    PerAdjacencyElementInformation<AdjacencyElementTrait>& adjacency_information = entry->second;
    if (is_inserted) {
      for (Usize j = 0; j < AdjacencyElementTrait::kAllNodeNumber; j++) {
        adjacency_information.node_tag_[j] =
            static_cast<Isize>(adjacency_node_tags[i * AdjacencyElementTrait::kAllNodeNumber + j]);
      }
    } else {
      for (Usize j = 0; j < AdjacencyElementTrait::kAllNodeNumber; j++) {
        adjacency_information.right_node_tag_[j] =
            static_cast<Isize>(adjacency_node_tags[i * AdjacencyElementTrait::kAllNodeNumber + j]);
      }
      adjacency_information.is_recorded_ = true;
    }
    const std::pair<Isize, Isize> parent_and_self_sequence =
        getAdjacencyElementParentAndSelfSequence<AdjacencyElementTrait, VolumeElementTrait>(static_cast<Isize>(i));
    const Isize parent_gmsh_tag = static_cast<Isize>(element_tags[static_cast<Usize>(parent_and_self_sequence.first)]);
    const Usize parent_gmsh_physical_index =
        static_cast<Usize>(physical.gmsh_tag_to_element_physical_information_.at(parent_gmsh_tag).gmsh_physical_index_);
    const InteriorConditionEnum parent_interior_condition_type =
        physical.information_[parent_gmsh_physical_index - 1].interior_condition_type_ == InteriorConditionEnum::Rotate
            ? InteriorConditionEnum::Rotate
            : InteriorConditionEnum::Static;
    adjacency_information.parents_.push_back(AdjacencyParentRecord{
        .gmsh_tag_ = parent_gmsh_tag,
        .adjacency_sequence_ = parent_and_self_sequence.second,
        .gmsh_type_ = VolumeElementTrait::kGmshTypeNumber,
        .interior_condition_type_ = parent_interior_condition_type,
    });
  }
}

template <typename AdjacencyElementTrait>
template <Is3dElement VolumeElementTrait>
inline void AdjacencyElementMeshSupplemental<AdjacencyElementTrait>::getAdjacencyElementPerVolumeInformationMap(
    const MeshPhysical& physical)
  requires Is2dElement<AdjacencyElementTrait>
{
  std::vector<std::size_t> adjacency_node_tags;
  gmsh::model::mesh::getElementFaceNodes(VolumeElementTrait::kGmshTypeNumber, AdjacencyElementTrait::kBasicNodeNumber,
                                         adjacency_node_tags);
  std::vector<std::size_t> adjacency_basic_node_tags;
  gmsh::model::mesh::getElementFaceNodes(VolumeElementTrait::kGmshTypeNumber, AdjacencyElementTrait::kBasicNodeNumber,
                                         adjacency_basic_node_tags, -1, true);
  const Usize all_adjacency_number =
      static_cast<Usize>(adjacency_node_tags.size() / AdjacencyElementTrait::kAllNodeNumber);
  std::vector<std::size_t> face_tags;
  std::vector<int> face_orientations;
  gmsh::model::mesh::getFaces(AdjacencyElementTrait::kBasicNodeNumber, adjacency_basic_node_tags, face_tags,
                              face_orientations);
  std::vector<std::size_t> element_tags;
  std::vector<std::size_t> element_node_tags;
  gmsh::model::mesh::getElementsByType(VolumeElementTrait::kGmshTypeNumber, element_tags, element_node_tags);
  std::array<std::size_t, AdjacencyElementTrait::kBasicNodeNumber> right_basic_node_tag;
  for (Usize i = 0; i < all_adjacency_number; i++) {
    const Isize face_tag = static_cast<Isize>(face_tags[i]);
    const auto [entry, is_inserted] = this->information_map_.try_emplace(face_tag);
    PerAdjacencyElementInformation<AdjacencyElementTrait>& adjacency_information = entry->second;
    if (is_inserted) {
      for (Usize j = 0; j < AdjacencyElementTrait::kAllNodeNumber; j++) {
        adjacency_information.node_tag_[j] =
            static_cast<Isize>(adjacency_node_tags[i * AdjacencyElementTrait::kAllNodeNumber + j]);
      }
    } else {
      if (adjacency_information.is_recorded_) [[unlikely]] {
        throw std::runtime_error(std::format("The adjacency element with node tag {:n} is recorded more than twice.",
                                             adjacency_information.node_tag_));
      }
      for (Usize j = 0; j < AdjacencyElementTrait::kAllNodeNumber; j++) {
        adjacency_information.right_node_tag_[j] =
            static_cast<Isize>(adjacency_node_tags[i * AdjacencyElementTrait::kAllNodeNumber + j]);
      }
      for (Usize j = 0; j < AdjacencyElementTrait::kBasicNodeNumber; j++) {
        right_basic_node_tag[j] = adjacency_node_tags[i * AdjacencyElementTrait::kAllNodeNumber + j];
      }
      adjacency_information.right_rotation_ = static_cast<Isize>(std::distance(
          right_basic_node_tag.begin(),
          std::ranges::find(right_basic_node_tag, static_cast<std::size_t>(adjacency_information.node_tag_[0]))));
      adjacency_information.is_recorded_ = true;
    }
    const std::pair<Isize, Isize> parent_and_self_sequence =
        getAdjacencyElementParentAndSelfSequence<AdjacencyElementTrait, VolumeElementTrait>(static_cast<Isize>(i));
    const Isize parent_gmsh_tag = static_cast<Isize>(element_tags[static_cast<Usize>(parent_and_self_sequence.first)]);
    const Usize parent_gmsh_physical_index =
        static_cast<Usize>(physical.gmsh_tag_to_element_physical_information_.at(parent_gmsh_tag).gmsh_physical_index_);
    const InteriorConditionEnum parent_interior_condition_type =
        physical.information_[parent_gmsh_physical_index - 1].interior_condition_type_ == InteriorConditionEnum::Rotate
            ? InteriorConditionEnum::Rotate
            : InteriorConditionEnum::Static;
    adjacency_information.parents_.push_back(AdjacencyParentRecord{
        .gmsh_tag_ = parent_gmsh_tag,
        .adjacency_sequence_ = parent_and_self_sequence.second,
        .gmsh_type_ = VolumeElementTrait::kGmshTypeNumber,
        .interior_condition_type_ = parent_interior_condition_type,
    });
  }
}

template <typename AdjacencyElementTrait>
inline void AdjacencyElementMeshSupplemental<AdjacencyElementTrait>::fixAdjacencyElementInformationMap(
    const MeshPhysical& physical)
  requires Is0dElement<AdjacencyElementTrait>
{
  for (Isize i = 0; i < physical.number_; i++) {
    if (physical.information_[static_cast<Usize>(i)].boundary_condition_type_ != BoundaryConditionEnum::Periodic) {
      continue;
    }
    std::vector<int> entity_tags;
    gmsh::model::getEntitiesForPhysicalGroup(0, i + 1, entity_tags);
    std::vector<std::size_t> element_tags;
    std::vector<std::size_t> element_node_tags;
    gmsh::model::mesh::getElementsByType(AdjacencyElementTrait::kGmshTypeNumber, element_tags, element_node_tags);
    const std::pair<Isize, Isize> node_tag =
        std::make_pair(static_cast<Isize>(element_node_tags[0]), static_cast<Isize>(element_node_tags[1]));
    PerAdjacencyElementInformation<AdjacencyElementTrait>& master_information = this->information_map_[node_tag.first];
    const PerAdjacencyElementInformation<AdjacencyElementTrait>& slave_information =
        this->information_map_[node_tag.second];
    master_information.is_recorded_ = true;
    master_information.right_node_tag_ = slave_information.node_tag_;
    master_information.parents_.push_back(slave_information.parents_[0]);
    this->information_map_.erase(node_tag.second);
  }
}

template <typename AdjacencyElementTrait>
inline void AdjacencyElementMeshSupplemental<AdjacencyElementTrait>::fixAdjacencyElementInformationMap(
    const MeshPhysical& physical)
  requires Is1dElement<AdjacencyElementTrait>
{
  for (Isize i = 0; i < physical.number_; i++) {
    if (physical.information_[static_cast<Usize>(i)].boundary_condition_type_ != BoundaryConditionEnum::Periodic) {
      continue;
    }
    std::vector<int> entity_tags;
    gmsh::model::getEntitiesForPhysicalGroup(AdjacencyElementTrait::kDimension, i + 1, entity_tags);
    std::vector<int> entity_tags_master;
    gmsh::model::mesh::getPeriodic(AdjacencyElementTrait::kDimension, entity_tags, entity_tags_master);
    std::flat_map<int, int> periodic_entity_tag_map;
    for (const auto [entity_tag, entity_tag_master] : std::views::zip(entity_tags, entity_tags_master)) {
      if (entity_tag != entity_tag_master) {
        periodic_entity_tag_map.emplace(entity_tag, entity_tag_master);
      }
    }
    for (const auto [entity_tag, entity_tag_master] : periodic_entity_tag_map) {
      std::vector<std::size_t> element_tags_master;
      std::vector<std::size_t> element_node_tags_master;
      gmsh::model::mesh::getElementsByType(AdjacencyElementTrait::kGmshTypeNumber, element_tags_master,
                                           element_node_tags_master, entity_tag_master);
      if (element_tags_master.empty()) {
        continue;
      }
      int tag_master = 0;
      std::vector<std::size_t> node_tags;
      std::vector<std::size_t> node_tags_master;
      std::vector<double> affine_transform;
      gmsh::model::mesh::getPeriodicNodes(AdjacencyElementTrait::kDimension, entity_tag, tag_master, node_tags,
                                          node_tags_master, affine_transform);
      const std::flat_map<std::size_t, std::size_t> node_tags_map{std::move(node_tags_master), std::move(node_tags)};
      const Usize element_number = static_cast<Usize>(element_tags_master.size());
      std::vector<std::size_t> basic_node_tags_master(element_number * AdjacencyElementTrait::kBasicNodeNumber);
      std::vector<std::size_t> basic_node_tags(element_number * AdjacencyElementTrait::kBasicNodeNumber);
      for (Usize j = 0; j < element_number; j++) {
        for (Usize k = 0; k < AdjacencyElementTrait::kBasicNodeNumber; k++) {
          const std::size_t node_tag_master = element_node_tags_master[j * AdjacencyElementTrait::kAllNodeNumber + k];
          basic_node_tags_master[j * AdjacencyElementTrait::kBasicNodeNumber + k] = node_tag_master;
          basic_node_tags[j * AdjacencyElementTrait::kBasicNodeNumber + k] = node_tags_map.at(node_tag_master);
        }
      }
      std::vector<std::size_t> edge_tags_master;
      std::vector<int> edge_orientations_master;
      gmsh::model::mesh::getEdges(basic_node_tags_master, edge_tags_master, edge_orientations_master);
      std::vector<std::size_t> edge_tags;
      std::vector<int> edge_orientations;
      gmsh::model::mesh::getEdges(basic_node_tags, edge_tags, edge_orientations);
      for (const auto [raw_edge_tag_master, raw_edge_tag] : std::views::zip(edge_tags_master, edge_tags)) {
        const Isize edge_tag_master = static_cast<Isize>(raw_edge_tag_master);
        const Isize edge_tag = static_cast<Isize>(raw_edge_tag);
        PerAdjacencyElementInformation<AdjacencyElementTrait>& master_information =
            this->information_map_.at(edge_tag_master);
        const PerAdjacencyElementInformation<AdjacencyElementTrait>& slave_information =
            this->information_map_.at(edge_tag);
        master_information.is_recorded_ = true;
        master_information.right_node_tag_ = slave_information.node_tag_;
        master_information.parents_.push_back(slave_information.parents_[0]);
        this->information_map_.erase(edge_tag);
      }
    }
  }
}

template <typename AdjacencyElementTrait>
inline void AdjacencyElementMeshSupplemental<AdjacencyElementTrait>::fixAdjacencyElementInformationMap(
    const MeshPhysical& physical)
  requires Is2dElement<AdjacencyElementTrait>
{
  for (Isize i = 0; i < physical.number_; i++) {
    if (physical.information_[static_cast<Usize>(i)].boundary_condition_type_ != BoundaryConditionEnum::Periodic) {
      continue;
    }
    std::vector<int> entity_tags;
    gmsh::model::getEntitiesForPhysicalGroup(AdjacencyElementTrait::kDimension, i + 1, entity_tags);
    std::vector<int> entity_tags_master;
    gmsh::model::mesh::getPeriodic(AdjacencyElementTrait::kDimension, entity_tags, entity_tags_master);
    // NOTE: Here the entity_tags contains both master and slave entity tags, and the order is not guaranteed.
    // So we have to find the master entity (entity_tags_master) which contains only master entity tags.
    std::flat_map<int, int> periodic_entity_tag_map;
    for (const auto [entity_tag, entity_tag_master] : std::views::zip(entity_tags, entity_tags_master)) {
      if (entity_tag != entity_tag_master) {
        periodic_entity_tag_map.emplace(entity_tag, entity_tag_master);
      }
    }
    for (const auto [entity_tag, entity_tag_master] : periodic_entity_tag_map) {
      std::vector<std::size_t> element_tags_master;
      std::vector<std::size_t> element_node_tags_master;
      gmsh::model::mesh::getElementsByType(AdjacencyElementTrait::kGmshTypeNumber, element_tags_master,
                                           element_node_tags_master, entity_tag_master);
      if (element_tags_master.empty()) {
        continue;
      }
      int tag_master = 0;
      std::vector<std::size_t> node_tags;
      std::vector<std::size_t> node_tags_master;
      std::vector<double> affine_transform;
      gmsh::model::mesh::getPeriodicNodes(AdjacencyElementTrait::kDimension, entity_tag, tag_master, node_tags,
                                          node_tags_master, affine_transform);
      const std::flat_map<std::size_t, std::size_t> node_tags_map{std::move(node_tags_master), std::move(node_tags)};
      const Usize element_number = static_cast<Usize>(element_tags_master.size());
      std::vector<std::size_t> basic_node_tags_master(element_number * AdjacencyElementTrait::kBasicNodeNumber);
      std::vector<std::size_t> basic_node_tags(element_number * AdjacencyElementTrait::kBasicNodeNumber);
      for (Usize j = 0; j < element_number; j++) {
        for (Usize k = 0; k < AdjacencyElementTrait::kBasicNodeNumber; k++) {
          const std::size_t node_tag_master = element_node_tags_master[j * AdjacencyElementTrait::kAllNodeNumber + k];
          basic_node_tags_master[j * AdjacencyElementTrait::kBasicNodeNumber + k] = node_tag_master;
          basic_node_tags[j * AdjacencyElementTrait::kBasicNodeNumber + k] = node_tags_map.at(node_tag_master);
        }
      }
      std::vector<std::size_t> face_tags_master;
      std::vector<int> face_orientations_master;
      gmsh::model::mesh::getFaces(AdjacencyElementTrait::kBasicNodeNumber, basic_node_tags_master, face_tags_master,
                                  face_orientations_master);
      std::vector<std::size_t> face_tags;
      std::vector<int> face_orientations;
      gmsh::model::mesh::getFaces(AdjacencyElementTrait::kBasicNodeNumber, basic_node_tags, face_tags,
                                  face_orientations);
      for (const auto [raw_face_tag_master, raw_face_tag] : std::views::zip(face_tags_master, face_tags)) {
        const Isize face_tag_master = static_cast<Isize>(raw_face_tag_master);
        const Isize face_tag = static_cast<Isize>(raw_face_tag);
        PerAdjacencyElementInformation<AdjacencyElementTrait>& master_information =
            this->information_map_.at(face_tag_master);
        const PerAdjacencyElementInformation<AdjacencyElementTrait>& slave_information =
            this->information_map_.at(face_tag);
        master_information.is_recorded_ = true;
        master_information.right_node_tag_ = slave_information.node_tag_;
        const Isize mapped_first_node_tag =
            static_cast<Isize>(node_tags_map.at(static_cast<std::size_t>(master_information.node_tag_[0])));
        const std::span<const Isize, AdjacencyElementTrait::kBasicNodeNumber> slave_basic_node_tag{
            slave_information.node_tag_.data(), AdjacencyElementTrait::kBasicNodeNumber};
        master_information.right_rotation_ = static_cast<Isize>(std::distance(
            slave_basic_node_tag.begin(), std::ranges::find(slave_basic_node_tag, mapped_first_node_tag)));
        master_information.parents_.push_back(slave_information.parents_[0]);
        this->information_map_.erase(face_tag);
      }
    }
  }
}

template <typename AdjacencyElementTrait>
template <MeshModelEnum MeshModelType>
inline void AdjacencyElementMeshSupplemental<AdjacencyElementTrait>::getAdjacencyElementMeshSupplemental(
    const MeshPhysical& physical) {
  if constexpr (AdjacencyElementTrait::kElementType == ElementEnum::Point) {
    this->template getAdjacencyElementPerVolumeInformationMap<VolumeLineTrait<AdjacencyElementTrait::kPolynomialOrder>>(
        physical);
  } else if constexpr (AdjacencyElementTrait::kElementType == ElementEnum::Line) {
    if constexpr (HasTriangle<MeshModelType>) {
      this->template getAdjacencyElementPerVolumeInformationMap<
          VolumeTriangleTrait<AdjacencyElementTrait::kPolynomialOrder>>(physical);
    }
    if constexpr (HasQuadrangle<MeshModelType>) {
      this->template getAdjacencyElementPerVolumeInformationMap<
          VolumeQuadrangleTrait<AdjacencyElementTrait::kPolynomialOrder>>(physical);
    }
  } else if constexpr (AdjacencyElementTrait::kElementType == ElementEnum::Triangle) {
    if constexpr (HasTetrahedron<MeshModelType>) {
      this->template getAdjacencyElementPerVolumeInformationMap<
          VolumeTetrahedronTrait<AdjacencyElementTrait::kPolynomialOrder>>(physical);
    }
    if constexpr (HasPyramid<MeshModelType>) {
      this->template getAdjacencyElementPerVolumeInformationMap<
          VolumePyramidTrait<AdjacencyElementTrait::kPolynomialOrder>>(physical);
    }
  } else if constexpr (AdjacencyElementTrait::kElementType == ElementEnum::Quadrangle) {
    if constexpr (HasPyramid<MeshModelType>) {
      this->template getAdjacencyElementPerVolumeInformationMap<
          VolumePyramidTrait<AdjacencyElementTrait::kPolynomialOrder>>(physical);
    }
    if constexpr (HasHexahedron<MeshModelType>) {
      this->template getAdjacencyElementPerVolumeInformationMap<
          VolumeHexahedronTrait<AdjacencyElementTrait::kPolynomialOrder>>(physical);
    }
  }
  this->fixAdjacencyElementInformationMap(physical);
  for (const auto& [adjacency_tag, per_adjacency_element_information] : this->information_map_) {
    if (per_adjacency_element_information.is_recorded_) {
      if (per_adjacency_element_information.parents_[0].interior_condition_type_ == InteriorConditionEnum::Static &&
          per_adjacency_element_information.parents_[1].interior_condition_type_ == InteriorConditionEnum::Static) {
        this->interior_static_tag_.emplace_back(adjacency_tag);
      } else if (per_adjacency_element_information.parents_[0].interior_condition_type_ ==
                     InteriorConditionEnum::Rotate &&
                 per_adjacency_element_information.parents_[1].interior_condition_type_ ==
                     InteriorConditionEnum::Rotate) {
        this->interior_rotate_tag_.emplace_back(adjacency_tag);
      } else {
        this->interface_tag_.emplace_back(adjacency_tag);
      }
    } else {
      if (per_adjacency_element_information.parents_[0].interior_condition_type_ == InteriorConditionEnum::Static) {
        this->boundary_static_tag_.emplace_back(adjacency_tag);
      } else {
        this->boundary_rotate_tag_.emplace_back(adjacency_tag);
      }
    }
  }
}

template <typename AdjacencyElementTrait>
inline void AdjacencyElementMeshSupplemental<AdjacencyElementTrait>::sortAdjacencyElementTag(
    const MeshPhysical& physical) {
  const auto get_interior_sort_key = [&](const Isize tag) -> std::array<Isize, 4> {
    const PerAdjacencyElementInformation<AdjacencyElementTrait>& adjacency_element_information =
        this->information_map_.at(tag);
    const AdjacencyParentRecord& left_parent = adjacency_element_information.parents_[0];
    const AdjacencyParentRecord& right_parent = adjacency_element_information.parents_[1];
    return {
        left_parent.gmsh_type_,
        left_parent.adjacency_sequence_,
        physical.gmsh_tag_to_element_physical_information_.at(left_parent.gmsh_tag_).element_index_,
        physical.gmsh_tag_to_element_physical_information_.at(right_parent.gmsh_tag_).element_index_,
    };
  };
  std::ranges::sort(this->interior_static_tag_, {}, get_interior_sort_key);
  std::ranges::sort(this->interior_rotate_tag_, {}, get_interior_sort_key);

  if (!this->boundary_static_tag_.empty() || !this->boundary_rotate_tag_.empty()) {
    std::vector<std::size_t> element_tags;
    std::vector<std::size_t> node_tags;
    gmsh::model::mesh::getElementsByType(AdjacencyElementTrait::kGmshTypeNumber, element_tags, node_tags);
    std::unordered_map<unordered_array<Isize, AdjacencyElementTrait::kBasicNodeNumber>, Isize> node_tag_element_map;
    for (std::size_t i = 0; i < element_tags.size(); i++) {
      unordered_array<Isize, AdjacencyElementTrait::kBasicNodeNumber> node_tag;
      for (Isize j = 0; j < AdjacencyElementTrait::kBasicNodeNumber; j++) {
        node_tag[static_cast<Usize>(j)] =
            static_cast<Isize>(node_tags[i * AdjacencyElementTrait::kAllNodeNumber + static_cast<std::size_t>(j)]);
      }
      node_tag_element_map[node_tag] = static_cast<Isize>(element_tags[i]);
    }
    for (const Isize boundary_tag : std::views::concat(this->boundary_static_tag_, this->boundary_rotate_tag_)) {
      PerAdjacencyElementInformation<AdjacencyElementTrait>& adjacency_element_information =
          this->information_map_.at(boundary_tag);
      unordered_array<Isize, AdjacencyElementTrait::kBasicNodeNumber> node_tag;
      for (Isize j = 0; j < AdjacencyElementTrait::kBasicNodeNumber; j++) {
        node_tag[static_cast<Usize>(j)] = adjacency_element_information.node_tag_[static_cast<Usize>(j)];
      }
      try {
        adjacency_element_information.gmsh_tag_ = node_tag_element_map.at(node_tag);
      } catch (const std::out_of_range& error) {
        throw std::runtime_error(
            std::format("Cannot find adjacency element with node tag: {:n}. Check your physical group definition or "
                        "computational mesh type.",
                        node_tag));
      }
    }
    const auto get_boundary_sort_key = [&](const Isize tag) -> std::array<Isize, 4> {
      const PerAdjacencyElementInformation<AdjacencyElementTrait>& adjacency_element_information =
          this->information_map_.at(tag);
      const Usize gmsh_physical_index = static_cast<Usize>(
          physical.gmsh_tag_to_element_physical_information_.at(adjacency_element_information.gmsh_tag_)
              .gmsh_physical_index_);
      const AdjacencyParentRecord& left_parent = adjacency_element_information.parents_[0];
      return {
          static_cast<Isize>(
              std::to_underlying(physical.information_[gmsh_physical_index - 1].boundary_condition_type_)),
          left_parent.gmsh_type_,
          left_parent.adjacency_sequence_,
          physical.gmsh_tag_to_element_physical_information_.at(left_parent.gmsh_tag_).element_index_,
      };
    };
    std::ranges::sort(this->boundary_static_tag_, {}, get_boundary_sort_key);
    std::ranges::sort(this->boundary_rotate_tag_, {}, get_boundary_sort_key);
  }

  const auto get_interface_sort_key = [&](const Isize tag) -> std::array<Isize, 4> {
    const PerAdjacencyElementInformation<AdjacencyElementTrait>& adjacency_element_information =
        this->information_map_.at(tag);
    const Usize static_parent_index =
        adjacency_element_information.parents_[0].interior_condition_type_ == InteriorConditionEnum::Static ? 0U : 1U;
    const Usize rotate_parent_index = 1U - static_parent_index;
    const AdjacencyParentRecord& static_parent = adjacency_element_information.parents_[static_parent_index];
    const AdjacencyParentRecord& rotate_parent = adjacency_element_information.parents_[rotate_parent_index];
    return {
        static_parent.gmsh_type_,
        static_parent.adjacency_sequence_,
        physical.gmsh_tag_to_element_physical_information_.at(static_parent.gmsh_tag_).element_index_,
        physical.gmsh_tag_to_element_physical_information_.at(rotate_parent.gmsh_tag_).element_index_,
    };
  };
  std::ranges::sort(this->interface_tag_, {}, get_interface_sort_key);
}

template <typename VolumeElementTrait>
inline void VolumeElementMesh<VolumeElementTrait>::reorderVolumeElementIndicesByHilbert(
    std::vector<std::size_t>& source_indices, const std::span<const std::size_t> element_tags,
    const std::span<const std::size_t> node_tags,
    const Eigen::Matrix<Real, VolumeElementTrait::kDimension, Eigen::Dynamic>& node_coordinate) {
  if (source_indices.size() <= 1) {
    return;
  }
  using Hilbert = HilbertCurve<VolumeElementTrait::kDimension>;
  constexpr Real kInverseBasicNodeNumber = 1.0_r / static_cast<Real>(VolumeElementTrait::kBasicNodeNumber);
  // Use only corner vertices (kBasicNodeNumber) so P1..P5 meshes of the same geometry produce the exact same order.
  std::vector<Eigen::Vector<Real, VolumeElementTrait::kDimension>> centroids(source_indices.size());
  Eigen::Vector<Real, VolumeElementTrait::kDimension> min_coordinate =
      Eigen::Vector<Real, VolumeElementTrait::kDimension>::Constant(kRealMax);
  Eigen::Vector<Real, VolumeElementTrait::kDimension> max_coordinate =
      Eigen::Vector<Real, VolumeElementTrait::kDimension>::Constant(-kRealMax);
  for (std::size_t k = 0; k < source_indices.size(); k++) {
    const std::size_t source_index = source_indices[k];
    Eigen::Vector<Real, VolumeElementTrait::kDimension> centroid =
        Eigen::Vector<Real, VolumeElementTrait::kDimension>::Zero();
    for (Isize j = 0; j < VolumeElementTrait::kBasicNodeNumber; j++) {
      const Isize node_tag =
          static_cast<Isize>(node_tags[source_index * static_cast<std::size_t>(VolumeElementTrait::kAllNodeNumber) +
                                       static_cast<std::size_t>(j)]);
      centroid += node_coordinate.col(node_tag - 1);
    }
    centroid *= kInverseBasicNodeNumber;
    centroids[k] = centroid;
    min_coordinate = min_coordinate.cwiseMin(centroid);
    max_coordinate = max_coordinate.cwiseMax(centroid);
  }
  std::vector<std::uint64_t> hilbert_keys(element_tags.size());
  const Eigen::Vector<Real, VolumeElementTrait::kDimension> span = max_coordinate - min_coordinate;
  for (std::size_t k = 0; k < source_indices.size(); k++) {
    std::array<std::uint32_t, Hilbert::kDimension> quantized_coordinate{};
    for (Isize axis = 0; axis < VolumeElementTrait::kDimension; axis++) {
      if (span(axis) > 0.0_r) {
        const double normalized = std::clamp(
            static_cast<double>(centroids[k](axis) - min_coordinate(axis)) / static_cast<double>(span(axis)), 0.0, 1.0);
        quantized_coordinate[static_cast<Usize>(axis)] = std::min(
            static_cast<std::uint32_t>(normalized * Hilbert::kMaxQuantizedCoordinate), Hilbert::kMaxQuantizedInteger);
      } else {
        quantized_coordinate[static_cast<Usize>(axis)] = 0U;
      }
    }
    hilbert_keys[source_indices[k]] = Hilbert::encode(quantized_coordinate);
  }
  std::ranges::sort(source_indices, {}, [&](const std::size_t source_index) -> std::pair<std::uint64_t, std::size_t> {
    return {hilbert_keys[source_index], element_tags[source_index]};
  });
}

template <typename VolumeElementTrait>
inline std::vector<std::uint8_t> VolumeElementMesh<VolumeElementTrait>::classifyAffineVolumeElements(
    const std::span<const std::size_t> node_tags,
    const Eigen::Matrix<Real, VolumeElementTrait::kDimension, Eigen::Dynamic>& node_coordinate) const
  requires SupportsAffineGeometry<VolumeElementTrait>
{
  // Stage 1 + Stage 2 affine classification in double precision before building adjacency connectivity so all
  // face parent indices naturally target the final 4-segment bucketed element indices.
  std::vector<std::uint8_t> is_affine_flags(static_cast<std::size_t>(this->number_), 0U);
  tbb::parallel_for(tbb::blocked_range<Isize>(0, this->number_), [&](const tbb::blocked_range<Isize>& range) -> void {
    for (Isize i = range.begin(); i != range.end(); i++) {
      Eigen::Matrix<Real, VolumeElementTrait::kDimension, VolumeElementTrait::kAllNodeNumber> element_nodes;
      for (Isize j = 0; j < VolumeElementTrait::kAllNodeNumber; j++) {
        const Isize node_tag = static_cast<Isize>(
            node_tags[static_cast<std::size_t>(i) * VolumeElementTrait::kAllNodeNumber + static_cast<Usize>(j)]);
        element_nodes.col(j) = node_coordinate.col(node_tag - 1);
      }
      const AffineGeometryMetrics<VolumeElementTrait::kDimension> metrics =
          VolumeElementMesh<VolumeElementTrait>::evaluateAffineGeometryMetrics(
              element_nodes, this->basis_1d_double_, this->gradient_basis_1d_double_,
              this->quadrature_weight_1d_double_, true, kAffineJacobianVariationTolerance);
      const bool is_affine = (metrics.min_determinant_ > 0.0) &&
                             (metrics.jacobian_variation_ <= kAffineJacobianVariationTolerance) &&
                             (metrics.discrete_gcl_error_ <= kAffineGclTolerance);
      is_affine_flags[static_cast<std::size_t>(i)] = is_affine ? 1U : 0U;
    }
  });
  return is_affine_flags;
}

template <typename VolumeElementTrait>
inline void VolumeElementMesh<VolumeElementTrait>::demoteSmallAffineBuckets(
    std::vector<std::size_t>& static_affine_index, std::vector<std::size_t>& static_non_affine_index,
    std::vector<std::size_t>& rotate_non_affine_index, std::vector<std::size_t>& rotate_affine_index) {
  // Demote tiny Affine buckets into the adjacent Non-Affine bucket when Non-Affine is non-empty to avoid GPU tail
  // effect and redundant tiny kernel launches.
  if (static_non_affine_index.empty() && rotate_non_affine_index.empty()) {
    return;
  }
  auto demote_if_small = [](std::vector<std::size_t>& affine_bucket, std::vector<std::size_t>& non_affine_bucket) {
    if (!affine_bucket.empty() && static_cast<Isize>(affine_bucket.size()) < kMinAffineBucketSize) {
      non_affine_bucket.insert(non_affine_bucket.end(), affine_bucket.begin(), affine_bucket.end());
      affine_bucket.clear();
    }
  };
  demote_if_small(static_affine_index, static_non_affine_index);
  demote_if_small(rotate_affine_index, rotate_non_affine_index);
}

template <typename VolumeElementTrait>
inline void VolumeElementMesh<VolumeElementTrait>::alignBucketsToAoSoA(
    std::vector<std::size_t>& static_affine_index, std::vector<std::size_t>& static_non_affine_index,
    std::vector<std::size_t>& rotate_non_affine_index, std::vector<std::size_t>& rotate_affine_index,
    const std::span<const std::size_t> element_tags, const std::span<const std::size_t> node_tags,
    const Eigen::Matrix<Real, VolumeElementTrait::kDimension, Eigen::Dynamic>& node_coordinate) {
  // Dual-end AoSoA B=4 alignment whenever Non-Affine is non-empty so Static-Affine, Non-Affine, and Rotate-Affine
  // kernel launches all begin on B=4 boundaries in both global and compact arrays.
  if (static_non_affine_index.empty() && rotate_non_affine_index.empty()) {
    return;
  }
  constexpr std::size_t kAlign = static_cast<std::size_t>(Device::kAoSoABlockSize);
  auto demote_tail = [&](std::vector<std::size_t>& affine_bucket, std::vector<std::size_t>& non_affine_bucket,
                         const std::size_t shift_count) -> void {
    const std::size_t demote_count = std::min(affine_bucket.size(), shift_count);
    if (demote_count == 0) {
      return;
    }
    non_affine_bucket.insert(non_affine_bucket.end(), affine_bucket.end() - static_cast<std::ptrdiff_t>(demote_count),
                             affine_bucket.end());
    affine_bucket.resize(affine_bucket.size() - demote_count);
    reorderVolumeElementIndicesByHilbert(non_affine_bucket, element_tags, node_tags, node_coordinate);
  };
  demote_tail(static_affine_index, static_non_affine_index, static_affine_index.size() % kAlign);
  if (!rotate_affine_index.empty()) {
    const std::size_t non_affine_count = static_non_affine_index.size() + rotate_non_affine_index.size();
    demote_tail(rotate_affine_index, rotate_non_affine_index, (kAlign - (non_affine_count % kAlign)) % kAlign);
  }
}

template <typename VolumeElementTrait>
inline void VolumeElementMesh<VolumeElementTrait>::getVolumeElementMesh(
    const Eigen::Matrix<Real, VolumeElementTrait::kDimension, Eigen::Dynamic>& node_coordinate, MeshPhysical& physical,
    const bool build_recursive_woodbury_face_operator) {
  std::vector<std::size_t> element_tags;
  std::vector<std::size_t> node_tags;
  gmsh::model::mesh::getElementsByType(VolumeElementTrait::kGmshTypeNumber, element_tags, node_tags);
  this->number_ = static_cast<Isize>(element_tags.size());
  if (this->number_ == 0) [[unlikely]] {
    throw std::runtime_error(
        std::format("{} element number is zero.", magic_enum::enum_name(VolumeElementTrait::kElementType)));
  }
  this->node_coordinate_.resize(this->number_);
  this->quadrature_node_coordinate_.resize(this->number_);
  std::array<std::vector<std::size_t>, 4> bucket_indices;
  std::vector<std::size_t>& static_affine_index = bucket_indices[0];
  std::vector<std::size_t>& static_non_affine_index = bucket_indices[1];
  std::vector<std::size_t>& rotate_non_affine_index = bucket_indices[2];
  std::vector<std::size_t>& rotate_affine_index = bucket_indices[3];
  std::vector<std::uint8_t> is_affine_flags;
  if constexpr (SupportsAffineGeometry<VolumeElementTrait>) {
    is_affine_flags = this->classifyAffineVolumeElements(node_tags, node_coordinate);
  }
  for (Isize i = 0; i < this->number_; i++) {
    const Isize gmsh_tag = static_cast<Isize>(element_tags[static_cast<Usize>(i)]);
    const Usize gmsh_physical_index =
        static_cast<Usize>(physical.gmsh_tag_to_element_physical_information_.at(gmsh_tag).gmsh_physical_index_);
    const bool is_rotate =
        physical.information_[gmsh_physical_index - 1].interior_condition_type_ == InteriorConditionEnum::Rotate;
    const bool is_affine =
        SupportsAffineGeometry<VolumeElementTrait> && (is_affine_flags[static_cast<std::size_t>(i)] != 0U);
    if (is_rotate) {
      (is_affine ? rotate_affine_index : rotate_non_affine_index).emplace_back(static_cast<std::size_t>(i));
    } else {
      (is_affine ? static_affine_index : static_non_affine_index).emplace_back(static_cast<std::size_t>(i));
    }
  }
  if constexpr (SupportsAffineGeometry<VolumeElementTrait>) {
    demoteSmallAffineBuckets(static_affine_index, static_non_affine_index, rotate_non_affine_index,
                             rotate_affine_index);
  }
  for (std::vector<std::size_t>& bucket : bucket_indices) {
    reorderVolumeElementIndicesByHilbert(bucket, element_tags, node_tags, node_coordinate);
  }
  if constexpr (SupportsAffineGeometry<VolumeElementTrait>) {
    alignBucketsToAoSoA(static_affine_index, static_non_affine_index, rotate_non_affine_index, rotate_affine_index,
                        element_tags, node_tags, node_coordinate);
  }
  this->static_affine_number_ = static_cast<Isize>(static_affine_index.size());
  this->static_non_affine_number_ = static_cast<Isize>(static_non_affine_index.size());
  this->rotate_non_affine_number_ = static_cast<Isize>(rotate_non_affine_index.size());
  this->rotate_affine_number_ = static_cast<Isize>(rotate_affine_index.size());
  this->static_number_ = this->static_affine_number_ + this->static_non_affine_number_;
  this->rotate_number_ = this->rotate_non_affine_number_ + this->rotate_affine_number_;
  this->non_affine_number_ = this->static_non_affine_number_ + this->rotate_non_affine_number_;
  this->affine_number_ = this->static_affine_number_ + this->rotate_affine_number_;
  if (this->non_affine_number_ > 0) {
    assert(this->static_affine_number_ % Device::kAoSoABlockSize == 0);
    if (this->rotate_affine_number_ > 0) {
      assert((this->static_affine_number_ + this->non_affine_number_) % Device::kAoSoABlockSize == 0);
    }
  }
  this->jacobian_determinant_multiply_weight_.resize(this->non_affine_number_);
  this->jacobian_transpose_inverse_multiply_determinant_and_weight_.resize(this->non_affine_number_);
  this->jacobian_transpose_inverse_multiply_determinant_and_weight_initial_.resize(this->rotate_non_affine_number_);
  if constexpr (!UsesRecursiveWoodburyMassInverse<VolumeElementTrait>) {
    this->local_mass_matrix_inverse_.resize(this->non_affine_number_);
  }
  if constexpr (SupportsAffineGeometry<VolumeElementTrait>) {
    this->affine_jacobian_cofactor_.resize(this->affine_number_);
    this->affine_jacobian_determinant_.resize(this->affine_number_);
    this->affine_inverse_jacobian_determinant_.resize(this->affine_number_);
    this->affine_jacobian_cofactor_initial_.resize(this->rotate_affine_number_);
  }
  std::vector<std::size_t> ordered_source_indices;
  ordered_source_indices.reserve(static_cast<std::size_t>(this->number_));
  for (const std::vector<std::size_t>& bucket : bucket_indices) {
    ordered_source_indices.insert(ordered_source_indices.end(), bucket.begin(), bucket.end());
  }
  this->node_coordinate_initial_.resize(this->rotate_number_);
  for (const auto [index, source_element_index] : std::views::enumerate(ordered_source_indices)) {
    const Isize i = static_cast<Isize>(index);
    const Isize gmsh_tag = static_cast<Isize>(element_tags[source_element_index]);
    physical.gmsh_tag_to_element_physical_information_[gmsh_tag].element_index_ = i;
    for (Isize j = 0; j < VolumeElementTrait::kAllNodeNumber; j++) {
      const Isize node_tag = static_cast<Isize>(
          node_tags[source_element_index * VolumeElementTrait::kAllNodeNumber + static_cast<Usize>(j)]);
      this->node_coordinate_(i).col(j) = node_coordinate.col(node_tag - 1);
    }
    if (i >= this->static_number_) {
      this->node_coordinate_initial_(i - this->static_number_) = this->node_coordinate_(i);
    }
  }
  this->computeVolumeElementQuadratureNodeCoordinate();
  this->computeVolumeElementJacobian();
  this->computeVolumeElementLocalMassMatrixInverse(build_recursive_woodbury_face_operator);
}

template <typename AdjacencyElementTrait>
inline void AdjacencyElementMesh<AdjacencyElementTrait>::getAdjacencyElementInteriorMesh(
    const Eigen::Matrix<Real, AdjacencyElementTrait::kDimension + 1, Eigen::Dynamic>& node_coordinate,
    const AdjacencyElementMeshSupplemental<AdjacencyElementTrait>& adjacency_element_mesh_supplemental,
    MeshPhysical& physical) {
  std::size_t max_tag;
  gmsh::model::mesh::getMaxElementTag(max_tag);
  const int entity_tag = gmsh::model::addDiscreteEntity(AdjacencyElementTrait::kDimension);
  std::vector<std::size_t> interior_gmsh_tag(static_cast<Usize>(this->interior_number_));
  std::vector<std::size_t> interior_node_tag(
      static_cast<Usize>(this->interior_number_ * AdjacencyElementTrait::kAllNodeNumber));
  for (const auto [index, interior_tag] :
       std::views::enumerate(std::views::concat(adjacency_element_mesh_supplemental.interior_static_tag_,
                                                adjacency_element_mesh_supplemental.interior_rotate_tag_))) {
    const Isize i = static_cast<Isize>(index);
    const Isize element_index = i;
    interior_gmsh_tag[static_cast<Usize>(i)] = max_tag + static_cast<std::size_t>(i) + 1;
    const PerAdjacencyElementInformation<AdjacencyElementTrait>& adjacency_element_information =
        adjacency_element_mesh_supplemental.information_map_.at(interior_tag);
    for (Isize j = 0; j < AdjacencyElementTrait::kAllNodeNumber; j++) {
      this->node_coordinate_(element_index).col(j) =
          node_coordinate.col(adjacency_element_information.node_tag_[static_cast<Usize>(j)] - 1);
      this->node_tag_(element_index)(j) = adjacency_element_information.node_tag_[static_cast<Usize>(j)];
      interior_node_tag[static_cast<Usize>(i * AdjacencyElementTrait::kAllNodeNumber + j)] =
          static_cast<std::size_t>(adjacency_element_information.node_tag_[static_cast<Usize>(j)]);
    }
    this->adjacency_right_rotation_(element_index) = adjacency_element_information.right_rotation_;
    const AdjacencyParentRecord& left_parent = adjacency_element_information.parents_[0];
    const AdjacencyParentRecord& right_parent = adjacency_element_information.parents_[1];
    this->left_parent_(element_index) = {
        .index_ = physical.gmsh_tag_to_element_physical_information_.at(left_parent.gmsh_tag_).element_index_,
        .adjacency_sequence_ = left_parent.adjacency_sequence_,
        .gmsh_type_ = left_parent.gmsh_type_};
    this->right_parent_(element_index) = {
        .index_ = physical.gmsh_tag_to_element_physical_information_.at(right_parent.gmsh_tag_).element_index_,
        .adjacency_sequence_ = right_parent.adjacency_sequence_,
        .gmsh_type_ = right_parent.gmsh_type_};
    this->node_coordinate_initial_(element_index) = this->node_coordinate_(element_index);
  }
  gmsh::model::mesh::addElementsByType(entity_tag, AdjacencyElementTrait::kGmshTypeNumber, interior_gmsh_tag,
                                       interior_node_tag);
}

template <typename AdjacencyElementTrait>
inline void AdjacencyElementMesh<AdjacencyElementTrait>::getAdjacencyElementBoundaryMesh(
    const Eigen::Matrix<Real, AdjacencyElementTrait::kDimension + 1, Eigen::Dynamic>& node_coordinate,
    const AdjacencyElementMeshSupplemental<AdjacencyElementTrait>& adjacency_element_mesh_supplemental,
    MeshPhysical& physical) {
  for (const auto [index, boundary_tag] :
       std::views::enumerate(std::views::concat(adjacency_element_mesh_supplemental.boundary_static_tag_,
                                                adjacency_element_mesh_supplemental.boundary_rotate_tag_))) {
    const Isize i = static_cast<Isize>(index);
    const Isize element_index = i + this->interior_number_;
    const PerAdjacencyElementInformation<AdjacencyElementTrait>& adjacency_element_information =
        adjacency_element_mesh_supplemental.information_map_.at(boundary_tag);
    for (Isize j = 0; j < AdjacencyElementTrait::kAllNodeNumber; j++) {
      this->node_coordinate_(element_index).col(j) =
          node_coordinate.col(adjacency_element_information.node_tag_[static_cast<Usize>(j)] - 1);
      this->node_tag_(element_index)(j) = adjacency_element_information.node_tag_[static_cast<Usize>(j)];
    }
    const Usize gmsh_physical_index = static_cast<Usize>(
        physical.gmsh_tag_to_element_physical_information_.at(adjacency_element_information.gmsh_tag_)
            .gmsh_physical_index_);
    this->gmsh_physical_index_(element_index) = static_cast<Isize>(gmsh_physical_index);
    this->boundary_condition_type_(element_index) =
        physical.information_[gmsh_physical_index - 1].boundary_condition_type_;
    if constexpr (AdjacencyElementTrait::kDimension >= 1) {
      physical.information_[gmsh_physical_index - 1]
          .template getBoundaryIndex<AdjacencyElementTrait::kElementType>()
          .emplace_back(i);
    }
    const AdjacencyParentRecord& left_parent = adjacency_element_information.parents_[0];
    this->left_parent_(element_index) = {
        .index_ = physical.gmsh_tag_to_element_physical_information_.at(left_parent.gmsh_tag_).element_index_,
        .adjacency_sequence_ = left_parent.adjacency_sequence_,
        .gmsh_type_ = left_parent.gmsh_type_};
    this->node_coordinate_initial_(element_index) = this->node_coordinate_(element_index);
  }
}

template <typename AdjacencyElementTrait>
inline void AdjacencyElementMesh<AdjacencyElementTrait>::getAdjacencyElementInterfaceMesh(
    const Eigen::Matrix<Real, AdjacencyElementTrait::kDimension + 1, Eigen::Dynamic>& node_coordinate,
    const AdjacencyElementMeshSupplemental<AdjacencyElementTrait>& adjacency_element_mesh_supplemental,
    MeshPhysical& physical) {
  std::size_t max_tag;
  gmsh::model::mesh::getMaxElementTag(max_tag);
  const int entity_tag = gmsh::model::addDiscreteEntity(AdjacencyElementTrait::kDimension);
  std::vector<std::size_t> interface_gmsh_tag(2 * static_cast<Usize>(this->interface_number_));
  std::vector<std::size_t> interface_node_tag(
      2 * static_cast<Usize>(this->interface_number_ * AdjacencyElementTrait::kAllNodeNumber));
  for (Isize i = 0; i < this->interface_number_; i++) {
    const PerAdjacencyElementInformation<AdjacencyElementTrait>& adjacency_element_information =
        adjacency_element_mesh_supplemental.information_map_.at(
            adjacency_element_mesh_supplemental.interface_tag_[static_cast<Usize>(i)]);
    for (const auto [parent, parent_record] : std::views::enumerate(adjacency_element_information.parents_)) {
      const bool is_static = parent_record.interior_condition_type_ == InteriorConditionEnum::Static;
      const Isize interface_local_index = i + (is_static ? 0 : this->interface_number_);
      const Isize element_index = this->interior_number_ + this->boundary_number_ + interface_local_index;
      interface_gmsh_tag[static_cast<Usize>(interface_local_index)] =
          max_tag + static_cast<std::size_t>(i) + 1UZ +
          static_cast<std::size_t>(parent) * static_cast<std::size_t>(this->interface_number_);
      this->boundary_condition_type_(element_index) =
          is_static ? BoundaryConditionEnum::InterfaceStatic : BoundaryConditionEnum::InterfaceRotate;
      const std::array<Isize, AdjacencyElementTrait::kAllNodeNumber>& parent_node_tag =
          parent == 0 ? adjacency_element_information.node_tag_ : adjacency_element_information.right_node_tag_;
      for (Isize j = 0; j < AdjacencyElementTrait::kAllNodeNumber; j++) {
        const Isize node_tag = parent_node_tag[static_cast<Usize>(j)];
        this->node_tag_(element_index)(j) = node_tag;
        this->node_coordinate_(element_index).col(j) = node_coordinate.col(node_tag - 1);
        interface_node_tag[static_cast<Usize>(interface_local_index * AdjacencyElementTrait::kAllNodeNumber + j)] =
            static_cast<std::size_t>(node_tag);
      }
      this->left_parent_(element_index) = {
          .index_ = physical.gmsh_tag_to_element_physical_information_.at(parent_record.gmsh_tag_).element_index_,
          .adjacency_sequence_ = parent_record.adjacency_sequence_,
          .gmsh_type_ = parent_record.gmsh_type_};
      this->node_coordinate_initial_(element_index) = this->node_coordinate_(element_index);
    }
  }
  gmsh::model::mesh::addElementsByType(entity_tag, AdjacencyElementTrait::kGmshTypeNumber, interface_gmsh_tag,
                                       interface_node_tag);
}

template <typename AdjacencyElementTrait>
template <MeshModelEnum MeshModelType>
inline void AdjacencyElementMesh<AdjacencyElementTrait>::getAdjacencyElementMesh(
    const Eigen::Matrix<Real, AdjacencyElementTrait::kDimension + 1, Eigen::Dynamic>& node_coordinate,
    MeshPhysical& physical) {
  AdjacencyElementMeshSupplemental<AdjacencyElementTrait> adjacency_element_mesh_supplemental;
  adjacency_element_mesh_supplemental.template getAdjacencyElementMeshSupplemental<MeshModelType>(physical);
  adjacency_element_mesh_supplemental.sortAdjacencyElementTag(physical);
  this->interface_number_ = static_cast<Isize>(adjacency_element_mesh_supplemental.interface_tag_.size());
  this->interior_static_number_ = static_cast<Isize>(adjacency_element_mesh_supplemental.interior_static_tag_.size());
  this->boundary_static_number_ = static_cast<Isize>(adjacency_element_mesh_supplemental.boundary_static_tag_.size());
  this->interior_rotate_number_ = static_cast<Isize>(adjacency_element_mesh_supplemental.interior_rotate_tag_.size());
  this->boundary_rotate_number_ = static_cast<Isize>(adjacency_element_mesh_supplemental.boundary_rotate_tag_.size());
  this->rotate_number_ = this->interior_rotate_number_ + this->boundary_rotate_number_ + this->interface_number_;
  this->interior_number_ = this->interior_static_number_ + this->interior_rotate_number_;
  this->boundary_number_ = this->boundary_static_number_ + this->boundary_rotate_number_;
  this->number_ = this->interior_number_ + this->boundary_number_ + 2 * this->interface_number_;
  this->gmsh_physical_index_.resize(this->number_);
  this->node_tag_.resize(this->number_);
  this->jacobian_determinant_multiply_weight_.resize(this->number_);
  this->node_coordinate_.resize(this->number_);
  this->quadrature_node_coordinate_.resize(this->number_);
  this->adjacency_right_rotation_.resize(this->number_);
  this->boundary_condition_type_.resize(this->number_);
  this->left_parent_.resize(this->number_);
  this->right_parent_.resize(this->number_);
  this->normal_vector_.resize(this->number_);
  this->node_coordinate_initial_.resize(this->number_);
  this->quadrature_node_coordinate_initial_.resize(this->rotate_number_);
  this->normal_vector_initial_.resize(this->rotate_number_);
  this->interface_opposite_element_index_.resize(2 * this->interface_number_);
  this->interface_basis_function_.resize(2 * this->interface_number_);
  this->center_node_coordinate_.resize(2 * this->interface_number_);
  this->vertical_vector_.resize(2 * this->interface_number_);
  this->edge_normal_vector_.resize(2 * this->interface_number_);
  this->getAdjacencyElementInteriorMesh(node_coordinate, adjacency_element_mesh_supplemental, physical);
  this->getAdjacencyElementBoundaryMesh(node_coordinate, adjacency_element_mesh_supplemental, physical);
  this->getAdjacencyElementInterfaceMesh(node_coordinate, adjacency_element_mesh_supplemental, physical);
  this->computeAdjacencyElementQuadratureNodeCoordinate();
  this->computeAdjacencyElementJacobianDeterminant();
  this->computeAdjacencyElementNormalVector();
  this->computeAdjacencyElementInterfaceSelectionGeometry();
}

}  // namespace SubrosaDG

#endif  // SUBROSA_DG_ELEMENT_CPP_

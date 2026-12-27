/**
 * @file WorkGroup.cpp
 * @brief The header file of SubrosaDG work group.
 *
 * @author Yufei.Liu, Calm.Liu@outlook.com
 * @date 2026-12-05
 *
 * @version 0.1.0
 * @copyright Copyright (c) 2022 - 2027 by SubrosaDG developers. All rights reserved.
 * SubrosaDG is free software and is distributed under the MIT license.
 */

#ifndef SUBROSA_DG_WORK_GROUP_CPP_
#define SUBROSA_DG_WORK_GROUP_CPP_

#include <algorithm>
#include <bit>
#include <cstddef>
#include <sycl/sycl.hpp>

#include "Cmake.cpp"
#include "Utils/BasicDataType.cpp"
#include "Utils/Concept.cpp"
#include "Utils/MatrixDevice.cpp"

namespace SubrosaDG::Device {

template <int ElementBlock, int ThreadPerElement>
struct ElementWorkItem {
  const sycl::nd_item<1> item_;
  const Isize local_element_;
  const Isize local_thread_;
  const Isize element_index_;
  const bool valid_element_;

  ElementWorkItem(const sycl::nd_item<1> item, const Isize element_number)
      : item_(item),
        local_element_(static_cast<Isize>(item.get_local_id(0)) % ElementBlock),
        local_thread_(static_cast<Isize>(item.get_local_id(0)) / ElementBlock),
        element_index_(static_cast<Isize>(item.get_group_linear_id()) * ElementBlock + this->local_element_),
        valid_element_(this->element_index_ < element_number) {}

  ElementWorkItem(const sycl::nd_item<1> item, const Isize local_element, const Isize local_thread,
                  const Isize element_index, const bool valid_element)
      : item_(item),
        local_element_(local_element),
        local_thread_(local_thread),
        element_index_(element_index),
        valid_element_(valid_element) {}

  [[nodiscard]] bool isValid() const { return this->valid_element_; }

  // Mask inactive elements (e.g., static elements in a mixed static/rotating work-group) while keeping barriers
  // uniform.
  [[nodiscard]] ElementWorkItem withValid(const bool valid) const {
    return ElementWorkItem{this->item_, this->local_element_, this->local_thread_, this->element_index_,
                           this->valid_element_ && valid};
  }

  void barrier() const { sycl::group_barrier(this->item_.get_group()); }
};

template <int ElementBlock, int ThreadPerElement>
struct ElementWorkGroup {
  using WorkItem = ElementWorkItem<ElementBlock, ThreadPerElement>;
  static constexpr Isize kElementBlock = ElementBlock;
  static constexpr Isize kThreadPerElement = ThreadPerElement;
  static constexpr Isize kWorkGroupSize = ElementBlock * ThreadPerElement;

  [[nodiscard]] static consteval Isize getColumnsPerThread(const Isize basis_number) {
    return (basis_number + kThreadPerElement - 1) / kThreadPerElement;
  }

  [[nodiscard]] static sycl::nd_range<1> getNdRange(const Isize element_number) {
    const std::size_t group_count = static_cast<std::size_t>((element_number + kElementBlock - 1) / kElementBlock);
    return {sycl::range<1>{group_count * static_cast<std::size_t>(kWorkGroupSize)},
            sycl::range<1>{static_cast<std::size_t>(kWorkGroupSize)}};
  }
};

// NOLINTBEGIN(readability-identifier-naming)
inline constexpr Usize KiB{1024};
// NOLINTEND(readability-identifier-naming)

// Keep P3 element blocking at 32 KiB while letting high-SMEM GPUs use wider gradient batches for fused BR2 and P4/P5
// (136 KiB covers A100 P4 Hexahedron fused BR2: 15 * (2 * 125 + 25) * 4 * 8 = 132,000 bytes;
//  96 KiB covers sm_89 P3/P5 Hexahedron fused BR2: 69,120 / 74,880 bytes).
consteval Usize getGradientBatchSharedMemoryBudget() {
#if defined(SUBROSA_DG_GPU) && !defined(SUBROSA_DG_DEVELOP)
  if constexpr (kDeviceMaxSharedMemoryBytes >= 136 * KiB) {
    return 136 * KiB;
  } else if constexpr (kDeviceMaxSharedMemoryBytes >= 96 * KiB) {
    return 96 * KiB;
  } else if constexpr (kDeviceMaxSharedMemoryBytes >= 64 * KiB) {
    return 64 * KiB;
  } else {
    return 32 * KiB;
  }
#else   // defined(SUBROSA_DG_GPU) && !defined(SUBROSA_DG_DEVELOP)
  return 32 * KiB;
#endif  // defined(SUBROSA_DG_GPU) && !defined(SUBROSA_DG_DEVELOP)
}

inline constexpr Usize kGradientBatchSharedMemoryBudget{getGradientBatchSharedMemoryBudget()};
inline constexpr Usize kSharedMemoryAlignmentHeadroomBytes{1024};

static_assert(kDeviceMaxSharedMemoryBytes >= 32 * KiB,
              makeStaticAssertMessage("kDeviceMaxSharedMemoryBytes (", kDeviceMaxSharedMemoryBytes,
                                      " bytes) must be at least 32 KiB (", 32 * KiB, " bytes)."));

// Align all volume work-groups to AoSoA kAoSoABlockSize = 4 so no warp splits across two AoSoA blocks; scale
// threads/element to 64 for N_p > 32 shared-memory volume kernels to keep 256 threads/block at half the shared memory.
template <int BasisFunctionNumber, int SharedRows = 0>
consteval int getVolumeThreadPerElement() {
  if constexpr (BasisFunctionNumber > 64 || (SharedRows > 0 && BasisFunctionNumber > 32)) {
    return 64;
  } else {
    return 32;
  }
}

template <int BasisFunctionNumber, int SharedRows = 0>
using VolumeWorkGroup = ElementWorkGroup<kAoSoABlockSize, getVolumeThreadPerElement<BasisFunctionNumber, SharedRows>()>;

// Align tensor-product volume work-groups to AoSoA kAoSoABlockSize = 4 and map each 2D (i_q, j_q) slice to one
// thread per slice quadrature point rounded up to a warp/half-warp tier (32 for P1-P3, 64 for P4-P5).
template <typename VolumeElementTrait>
  requires IsTensorProductElement<VolumeElementTrait>
consteval int getTensorVolumeThreadPerElement() {
  constexpr int kSliceQuadratureNumber{VolumeElementTrait::kQuadratureNumber1d *
                                       VolumeElementTrait::kQuadratureNumber1d};
  if constexpr (kSliceQuadratureNumber <= 32) {
    return 32;
  } else if constexpr (kSliceQuadratureNumber <= 64) {
    return 64;
  } else {
    return 128;
  }
}

template <typename VolumeElementTrait>
  requires IsTensorProductElement<VolumeElementTrait>
using TensorVolumeWorkGroup = ElementWorkGroup<kAoSoABlockSize, getTensorVolumeThreadPerElement<VolumeElementTrait>()>;

// Keep per-thread node accumulators minimal (1 node/thread for P1-P4, 2 nodes/thread at P5 Hex) so (C * d)-row
// VolGradQuad stays within the <= 128 register tier with high occupancy and zero spills.
template <typename VolumeElementTrait>
  requires IsTensorProductElement<VolumeElementTrait>
consteval int getTensorVolumeGradientThreadPerElement() {
  constexpr int kBaseThreads{getTensorVolumeThreadPerElement<VolumeElementTrait>()};
  if constexpr (VolumeElementTrait::kBasisFunctionNumber > kBaseThreads && kBaseThreads < 128) {
    return 2 * kBaseThreads;
  } else {
    return kBaseThreads;
  }
}

template <typename VolumeElementTrait>
  requires IsTensorProductElement<VolumeElementTrait>
using TensorVolumeGradientWorkGroup =
    ElementWorkGroup<kAoSoABlockSize, getTensorVolumeGradientThreadPerElement<VolumeElementTrait>()>;

// Unlike kGradientBatchSharedMemoryBudget (tiered caps for dense BR2 gradient batches), tensor-product slice streaming
// uses the full device shared-memory limit minus alignment headroom (capped at 32 KiB in Develop/CPU builds).
consteval Usize getTensorSharedMemoryBudget() {
#if defined(SUBROSA_DG_GPU) && !defined(SUBROSA_DG_DEVELOP)
  return static_cast<Usize>(kDeviceMaxSharedMemoryBytes) - kSharedMemoryAlignmentHeadroomBytes;
#else   // defined(SUBROSA_DG_GPU) && !defined(SUBROSA_DG_DEVELOP)
  return std::min<Usize>(static_cast<Usize>(kDeviceMaxSharedMemoryBytes), 32 * KiB) -
         kSharedMemoryAlignmentHeadroomBytes;
#endif  // defined(SUBROSA_DG_GPU) && !defined(SUBROSA_DG_DEVELOP)
}

inline constexpr Usize kTensorSharedMemoryBudget{getTensorSharedMemoryBudget()};

[[nodiscard]] consteval bool canStageTensorFieldInShared(const Usize basis_bytes, const Usize field_bytes,
                                                         const Usize full_slice_bytes,
                                                         const Usize budget_bytes = kTensorSharedMemoryBudget) {
  return basis_bytes + field_bytes + full_slice_bytes <= budget_bytes;
}

template <int TotalRows, int ScalarsPerRow, int ElementBlock>
[[nodiscard]] consteval int getTensorSliceBatchSize(const Usize available_bytes) {
  static_assert(TotalRows > 0 && ScalarsPerRow > 0 && ElementBlock > 0,
                makeStaticAssertMessage("Tensor slice batch parameters must be positive (TotalRows=", TotalRows,
                                        ", ScalarsPerRow=", ScalarsPerRow, ", ElementBlock=", ElementBlock, ")."));
  constexpr Usize kBytesPerRow{static_cast<Usize>(ScalarsPerRow) * static_cast<Usize>(ElementBlock) * sizeof(Real)};
  for (int batch = TotalRows; batch >= 1; batch--) {
    if (TotalRows % batch == 0 && static_cast<Usize>(batch) * kBytesPerRow <= available_bytes) {
      return batch;
    }
  }
  return 1;
}

// Group-shared 1D Lagrange basis and derivative tables (shared across all elements in ElementBlock).
template <typename ScalarType, int QuadratureNumber1d, int NodeNumber1d>
struct SharedBasis1d {
  using Scalar = ScalarType;
  static constexpr int kQuadratureNumber1d{QuadratureNumber1d};
  static constexpr int kNodeNumber1d{NodeNumber1d};
  static constexpr int kTableSize{QuadratureNumber1d * NodeNumber1d};
  static constexpr Usize kBufferSize{static_cast<Usize>(2 * kTableSize)};
  static constexpr Usize kBufferBytes{kBufferSize * sizeof(ScalarType)};

  const sycl::local_accessor<ScalarType, 1>& buffer_;
  const Usize base_offset_{0};

  SharedBasis1d(const sycl::local_accessor<ScalarType, 1>& buffer, const Usize base_offset = 0)
      : buffer_(buffer), base_offset_(base_offset) {}

  // Load 1D tables cooperatively across all work-items (unconditional on work_item.isValid() so tail groups populate
  // every entry). Caller must execute work_item.barrier() before reading.
  template <int ElementBlock, int ThreadPerElement>
  void load(const ElementWorkItem<ElementBlock, ThreadPerElement>& work_item,
            const DenseMatrixView<const ScalarType, QuadratureNumber1d, NodeNumber1d> basis_1d,
            const DenseMatrixView<const ScalarType, QuadratureNumber1d, NodeNumber1d> gradient_basis_1d) const {
    constexpr Isize kGroupSize{ElementBlock * ThreadPerElement};
    const Isize local_id = static_cast<Isize>(work_item.item_.get_local_id(0));
    for (Isize entry_index = local_id; entry_index < kTableSize; entry_index += kGroupSize) {
      const Isize quadrature_index = entry_index / kNodeNumber1d;
      const Isize node_index = entry_index % kNodeNumber1d;
      this->buffer_[this->base_offset_ + static_cast<Usize>(entry_index)] = basis_1d(quadrature_index, node_index);
      this->buffer_[this->base_offset_ + static_cast<Usize>(kTableSize + entry_index)] =
          gradient_basis_1d(quadrature_index, node_index);
    }
  }

  [[nodiscard]] ScalarType basis(const Isize quadrature_index, const Isize node_index) const {
    return this->buffer_[this->base_offset_ + static_cast<Usize>(quadrature_index * kNodeNumber1d + node_index)];
  }

  [[nodiscard]] ScalarType gradientBasis(const Isize quadrature_index, const Isize node_index) const {
    return this
        ->buffer_[this->base_offset_ + static_cast<Usize>(kTableSize + quadrature_index * kNodeNumber1d + node_index)];
  }
};

// Scale threads/element with N_p so SMEM-limited gradient blocks sustain 256 threads/block for N_p > 32 (16 warps/SM at
// 2 blocks/SM on A100) and 512 threads/block for N_p > 64 (16 warps/SM at 1 block/SM on A100 at 64 regs/thread) with
// zero extra shared memory.
template <int BasisFunctionNumber>
consteval int getGradientThreadPerElement() {
  if constexpr (BasisFunctionNumber > 64) {
    return 128;
  } else if constexpr (BasisFunctionNumber > 32) {
    return 64;
  } else {
    return 32;
  }
}

template <int BasisFunctionNumber>
using GradientWorkGroup = ElementWorkGroup<kAoSoABlockSize, getGradientThreadPerElement<BasisFunctionNumber>()>;

template <int ConservedNumber, int Dimension, int Cols, int ElementBlock>
consteval int getGradientBatchSize() {
  if constexpr (SharedMatrix<Real, ConservedNumber * Dimension, Cols, ElementBlock>::kBufferBytes <=
                kGradientBatchSharedMemoryBudget) {
    return ConservedNumber * Dimension;
  } else if constexpr (SharedMatrix<Real, ConservedNumber, Cols, ElementBlock>::kBufferBytes <=
                       kGradientBatchSharedMemoryBudget) {
    return ConservedNumber;
  } else if constexpr (SharedMatrix<Real, Dimension, Cols, ElementBlock>::kBufferBytes <=
                       kGradientBatchSharedMemoryBudget) {
    return Dimension;
  } else {
    return 1;
  }
}

template <Usize BaseBytes, Usize StagingBytes, int MaxFaceQuadrature>
[[nodiscard]] consteval bool canStageFaceInShared() {
  return (MaxFaceQuadrature > 1) &&
         (BaseBytes + StagingBytes + kSharedMemoryAlignmentHeadroomBytes <= kDeviceMaxSharedMemoryBytes);
}

template <typename ScalarType, int ElementBlock, int MaxScalarsPerElement>
struct SharedFaceStaging {
  static_assert(MaxScalarsPerElement > 0, makeStaticAssertMessage("SharedFaceStaging MaxScalarsPerElement (",
                                                                  MaxScalarsPerElement, ") must be positive."));
  // Odd element stride keeps both warp-contiguous stores along q_local and multi-element broadcasts bank-conflict-free.
  static constexpr int kElementStride{(MaxScalarsPerElement % 2 == 0) ? (MaxScalarsPerElement + 1)
                                                                      : MaxScalarsPerElement};
  static constexpr Usize kBufferSize{static_cast<Usize>(ElementBlock * kElementStride)};
  static constexpr Usize kBufferBytes{kBufferSize * sizeof(ScalarType)};

  const sycl::local_accessor<ScalarType, 1>& buffer_;

  [[nodiscard]] Usize elementOffset(const Isize local_element) const {
    return static_cast<Usize>(local_element * kElementStride);
  }

  template <typename VolumeElementTrait, int ComponentCount, int ThreadPerElement>
  void load(const ElementWorkItem<ElementBlock, ThreadPerElement>& work_item, const Isize element_number,
            const FaceContiguousArrayView<const ScalarType, VolumeElementTrait, ComponentCount> face_array,
            const Isize face_index, const Isize quadrature_number, const Isize destination_offset) const {
    // Coalesced-memory performance contract: warp-aligned ThreadPerElement keeps face_array loads coalesced.
    static_assert(ThreadPerElement >= 32 && std::has_single_bit(static_cast<Usize>(ThreadPerElement)),
                  makeStaticAssertMessage(
                      "SharedFaceStaging::load requires power-of-two warp-aligned ThreadPerElement (>= 32, got ",
                      ThreadPerElement, ")."));
    const Isize local_id = static_cast<Isize>(work_item.item_.get_local_id(0));
    const Isize load_local_element = local_id / ThreadPerElement;
    const Isize load_lane = local_id % ThreadPerElement;
    const Isize load_element_index =
        static_cast<Isize>(work_item.item_.get_group_linear_id()) * ElementBlock + load_local_element;
    if (load_element_index < element_number) {
      const ScalarType* face_data = face_array.faceData(load_element_index, face_index);
      const Usize destination_base = this->elementOffset(load_local_element) + static_cast<Usize>(destination_offset);
      const Isize scalar_count = ComponentCount * quadrature_number;
      for (Isize offset = load_lane; offset < scalar_count; offset += ThreadPerElement) {
        this->buffer_[destination_base + static_cast<Usize>(offset)] = face_data[offset];
      }
    }
  }
};

template <int QuadratureNumber>
consteval int getAdjacencyElementBlock() {
  if constexpr (QuadratureNumber == 1) {
    return 64;
  } else if constexpr (QuadratureNumber <= 8) {
    return 8;
  } else {
    return 4;
  }
}

template <int QuadratureNumber>
consteval int getAdjacencyThreadPerElement() {
  if constexpr (QuadratureNumber == 1) {
    return 1;
  } else if constexpr (QuadratureNumber <= 8) {
    return 8;
  } else if constexpr (QuadratureNumber <= 16) {
    return 16;
  } else if constexpr (QuadratureNumber <= 32) {
    return 32;
  } else if constexpr (QuadratureNumber <= 64) {
    return 64;
  } else {
    return 128;
  }
}

template <int QuadratureNumber>
using AdjacencyWorkGroup =
    ElementWorkGroup<getAdjacencyElementBlock<QuadratureNumber>(), getAdjacencyThreadPerElement<QuadratureNumber>()>;

}  // namespace SubrosaDG::Device

#endif  // SUBROSA_DG_WORK_GROUP_CPP_

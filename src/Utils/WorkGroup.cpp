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

#ifdef SUBROSA_DG_GPU
#include <algorithm>
#include <bit>
#include <concepts>
#include <cstddef>
#include <sycl/sub_group.hpp>
#include <sycl/sycl.hpp>
#include <type_traits>

#include "Cmake.cpp"
#include "Utils/Concept.cpp"
#include "Utils/MatrixDevice.cpp"
#endif  // SUBROSA_DG_GPU

#include "Utils/BasicDataType.cpp"

namespace SubrosaDG {

struct ElementBucketRange {
  Isize global_offset_{0};
  Isize bucket_offset_{0};
  Isize count_{0};

  [[nodiscard]] constexpr bool empty() const { return this->count_ == 0; }
};

}  // namespace SubrosaDG

#ifdef SUBROSA_DG_GPU

namespace SubrosaDG::Device {

template <int ElementBlock, int ThreadPerElement>
struct ElementWorkItem {
  static constexpr Isize kElementBlock = ElementBlock;
  static constexpr Isize kThreadPerElement = ThreadPerElement;
  static constexpr Isize kWorkGroupSize = ElementBlock * ThreadPerElement;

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

  ElementWorkItem(const sycl::nd_item<1> item, const ElementBucketRange bucket)
      : item_(item),
        local_element_(static_cast<Isize>(item.get_local_id(0)) % ElementBlock),
        local_thread_(static_cast<Isize>(item.get_local_id(0)) / ElementBlock),
        element_index_(bucket.global_offset_ + static_cast<Isize>(item.get_group_linear_id()) * ElementBlock +
                       this->local_element_),
        valid_element_(static_cast<Isize>(item.get_group_linear_id()) * ElementBlock + this->local_element_ <
                       bucket.count_) {}

  ElementWorkItem(const sycl::nd_item<1> item, const Isize local_element, const Isize local_thread,
                  const Isize element_index, const bool valid_element)
      : item_(item),
        local_element_(local_element),
        local_thread_(local_thread),
        element_index_(element_index),
        valid_element_(valid_element) {}

  [[nodiscard]] [[gnu::always_inline]] Isize localId() const { return static_cast<Isize>(this->item_.get_local_id(0)); }

  [[nodiscard]] [[gnu::always_inline]] Isize groupId() const {
    return static_cast<Isize>(this->item_.get_group_linear_id());
  }

  [[nodiscard]] [[gnu::always_inline]] Isize groupElementBase() const {
    return static_cast<Isize>(this->item_.get_group_linear_id()) * ElementBlock;
  }

  [[nodiscard]] [[gnu::always_inline]] Isize bucketIndex(const ElementBucketRange bucket) const {
    return this->element_index_ - bucket.global_offset_ + bucket.bucket_offset_;
  }

  [[nodiscard]] bool isValid() const { return this->valid_element_; }

  // Mask inactive elements (e.g., static elements in a mixed static/rotating work-group) while keeping barriers
  // uniform.
  [[nodiscard]] ElementWorkItem withValid(const bool valid) const {
    return ElementWorkItem{this->item_, this->local_element_, this->local_thread_, this->element_index_,
                           this->valid_element_ && valid};
  }

  void barrier() const { sycl::group_barrier(this->item_.get_group()); }
};

template <typename SourceScalar, typename DestinationScalar, int SourceRows, int SharedRows, int ColCount,
          int ElementBlock, int ThreadPerElement, LayoutEnum Layout>
  requires std::same_as<std::remove_const_t<SourceScalar>, DestinationScalar>
[[gnu::always_inline]] inline void loadMatrixToShared(
    const ElementWorkItem<ElementBlock, ThreadPerElement>& work_item,
    const MatrixView<SourceScalar, SourceRows, ColCount, Layout> source,
    SharedMatrix<DestinationScalar, SharedRows, ColCount, ElementBlock>& destination, const Isize row_offset = 0) {
  for (Isize col = work_item.local_thread_; col < ColCount; col += ThreadPerElement) {
#pragma unroll
    for (Isize row = 0; row < SharedRows; row++) {
      destination(row, col) = source(row_offset + row, col);
    }
  }
}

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

// Tiered shared-memory budget for dense-mass BR1/BR2 gradient batches (capped at 32 KiB in Develop builds).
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
// threads/element to 64 for N_p > 64 or N_p > 32 shared-memory volume kernels to stay within shared-memory limits.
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

// Align factorized volume work-groups to AoSoA kAoSoABlockSize = 4 and map each 2D slice (i_q x j_q for
// Quadrangle/Hexahedron, or triangular cross-section for Prism) to one thread per slice quadrature point rounded up to
// a warp tier.
template <typename VolumeElementTrait>
  requires IsFactorizedElement<VolumeElementTrait>
consteval int getFactorizedVolumeThreadPerElement() {
  constexpr int kSliceQuadratureNumber = []() consteval -> int {
    if constexpr (IsTensorProductElement<VolumeElementTrait>) {
      return VolumeElementTrait::kQuadratureNumber1d * VolumeElementTrait::kQuadratureNumber1d;
    } else {
      return VolumeElementTrait::kQuadratureNumberTri;
    }
  }();
  if constexpr (kSliceQuadratureNumber <= 32) {
    return 32;
  } else if constexpr (kSliceQuadratureNumber <= 64) {
    return 64;
  } else {
    return 128;
  }
}

template <typename VolumeElementTrait>
  requires IsFactorizedElement<VolumeElementTrait>
using FactorizedVolumeWorkGroup =
    ElementWorkGroup<kAoSoABlockSize, getFactorizedVolumeThreadPerElement<VolumeElementTrait>()>;

// Keep per-thread node accumulators minimal so (C * d)-row factorized volume gradient quadrature stays within the
// <= 128 register tier with high occupancy and zero spills across P1-P5.
template <typename VolumeElementTrait>
  requires IsFactorizedElement<VolumeElementTrait>
consteval int getFactorizedVolumeGradientThreadPerElement() {
  constexpr int kBaseThreads{getFactorizedVolumeThreadPerElement<VolumeElementTrait>()};
  if constexpr (VolumeElementTrait::kBasisFunctionNumber > kBaseThreads && kBaseThreads < 128) {
    return 2 * kBaseThreads;
  } else {
    return kBaseThreads;
  }
}

template <typename VolumeElementTrait>
  requires IsFactorizedElement<VolumeElementTrait>
using FactorizedVolumeGradientWorkGroup =
    ElementWorkGroup<kAoSoABlockSize, getFactorizedVolumeGradientThreadPerElement<VolumeElementTrait>()>;

// Tensor-product operators (slice streaming, Affine, Recursive Woodbury, and residual plans) use the full device
// shared-memory limit minus alignment headroom (capped at 32 KiB in Develop builds).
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
    const Isize local_id = work_item.localId();
    for (Isize entry_index = local_id; entry_index < kTableSize;
         entry_index += ElementWorkItem<ElementBlock, ThreadPerElement>::kWorkGroupSize) {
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

// Group-shared semi-tensor Lagrange basis and derivative tables (1D axial + 2D triangular cross-section, shared across
// all elements in ElementBlock).
template <typename ScalarType, int QuadratureNumber1d, int NodeNumber1d, int QuadratureNumberTri, int NodeNumberTri>
struct SharedSemiTensorBasis {
  using Scalar = ScalarType;
  static constexpr int kTableSize1d{QuadratureNumber1d * NodeNumber1d};
  static constexpr int kTableSizeTri{QuadratureNumberTri * NodeNumberTri};
  static constexpr Usize kBasis1dOffset{0};
  static constexpr Usize kGradientBasis1dOffset{static_cast<Usize>(kTableSize1d)};
  static constexpr Usize kBasisTriOffset{static_cast<Usize>(2 * kTableSize1d)};
  static constexpr Usize kGradientBasisTriUOffset{kBasisTriOffset + static_cast<Usize>(kTableSizeTri)};
  static constexpr Usize kGradientBasisTriVOffset{kGradientBasisTriUOffset + static_cast<Usize>(kTableSizeTri)};
  static constexpr Usize kBufferSize{static_cast<Usize>(2 * kTableSize1d + 3 * kTableSizeTri)};
  static constexpr Usize kBufferBytes{kBufferSize * sizeof(ScalarType)};

  const sycl::local_accessor<ScalarType, 1>& buffer_;
  const Usize base_offset_{0};

  SharedSemiTensorBasis(const sycl::local_accessor<ScalarType, 1>& buffer, const Usize base_offset = 0)
      : buffer_(buffer), base_offset_(base_offset) {}

  // Load 1D and triangular tables cooperatively across all work-items (unconditional on work_item.isValid() so tail
  // groups populate every entry). Caller must execute work_item.barrier() before reading.
  template <int ElementBlock, int ThreadPerElement>
  void load(const ElementWorkItem<ElementBlock, ThreadPerElement>& work_item,
            const DenseMatrixView<const ScalarType, QuadratureNumber1d, NodeNumber1d> basis_1d,
            const DenseMatrixView<const ScalarType, QuadratureNumber1d, NodeNumber1d> gradient_basis_1d,
            const DenseMatrixView<const ScalarType, QuadratureNumberTri, NodeNumberTri> basis_tri,
            const DenseMatrixView<const ScalarType, QuadratureNumberTri, NodeNumberTri> gradient_basis_tri_u,
            const DenseMatrixView<const ScalarType, QuadratureNumberTri, NodeNumberTri> gradient_basis_tri_v) const {
    const Isize local_id = work_item.localId();
    for (Isize entry_index = local_id; entry_index < kTableSize1d;
         entry_index += ElementWorkItem<ElementBlock, ThreadPerElement>::kWorkGroupSize) {
      const Isize quadrature_index = entry_index / NodeNumber1d;
      const Isize node_index = entry_index % NodeNumber1d;
      this->buffer_[this->base_offset_ + kBasis1dOffset + static_cast<Usize>(entry_index)] =
          basis_1d(quadrature_index, node_index);
      this->buffer_[this->base_offset_ + kGradientBasis1dOffset + static_cast<Usize>(entry_index)] =
          gradient_basis_1d(quadrature_index, node_index);
    }
    for (Isize entry_index = local_id; entry_index < kTableSizeTri;
         entry_index += ElementWorkItem<ElementBlock, ThreadPerElement>::kWorkGroupSize) {
      const Isize quadrature_index = entry_index / NodeNumberTri;
      const Isize node_index = entry_index % NodeNumberTri;
      this->buffer_[this->base_offset_ + kBasisTriOffset + static_cast<Usize>(entry_index)] =
          basis_tri(quadrature_index, node_index);
      this->buffer_[this->base_offset_ + kGradientBasisTriUOffset + static_cast<Usize>(entry_index)] =
          gradient_basis_tri_u(quadrature_index, node_index);
      this->buffer_[this->base_offset_ + kGradientBasisTriVOffset + static_cast<Usize>(entry_index)] =
          gradient_basis_tri_v(quadrature_index, node_index);
    }
  }

  [[nodiscard]] [[gnu::always_inline]] ScalarType basis1d(const Isize quadrature_index, const Isize node_index) const {
    return this->buffer_[this->base_offset_ + kBasis1dOffset +
                         static_cast<Usize>(quadrature_index * NodeNumber1d + node_index)];
  }

  [[nodiscard]] [[gnu::always_inline]] ScalarType gradientBasis1d(const Isize quadrature_index,
                                                                  const Isize node_index) const {
    return this->buffer_[this->base_offset_ + kGradientBasis1dOffset +
                         static_cast<Usize>(quadrature_index * NodeNumber1d + node_index)];
  }

  [[nodiscard]] [[gnu::always_inline]] ScalarType basisTri(const Isize quadrature_index, const Isize node_index) const {
    return this->buffer_[this->base_offset_ + kBasisTriOffset +
                         static_cast<Usize>(quadrature_index * NodeNumberTri + node_index)];
  }

  [[nodiscard]] [[gnu::always_inline]] ScalarType gradientBasisTriU(const Isize quadrature_index,
                                                                    const Isize node_index) const {
    return this->buffer_[this->base_offset_ + kGradientBasisTriUOffset +
                         static_cast<Usize>(quadrature_index * NodeNumberTri + node_index)];
  }

  [[nodiscard]] [[gnu::always_inline]] ScalarType gradientBasisTriV(const Isize quadrature_index,
                                                                    const Isize node_index) const {
    return this->buffer_[this->base_offset_ + kGradientBasisTriVOffset +
                         static_cast<Usize>(quadrature_index * NodeNumberTri + node_index)];
  }
};

// Group-shared dense operator or lookup table (shared across all elements in ElementBlock).
template <typename ScalarType, int RowCount, int ColCount = 1>
struct SharedDenseMatrix {
  using Scalar = ScalarType;
  static constexpr int kRowCount{RowCount};
  static constexpr int kColCount{ColCount};
  static constexpr int kTableSize{RowCount * ColCount};
  static constexpr Usize kBufferSize{static_cast<Usize>(kTableSize)};
  static constexpr Usize kBufferBytes{kBufferSize * sizeof(ScalarType)};

  const sycl::local_accessor<ScalarType, 1>& buffer_;
  const Usize base_offset_{0};

  SharedDenseMatrix(const sycl::local_accessor<ScalarType, 1>& buffer, const Usize base_offset = 0)
      : buffer_(buffer), base_offset_(base_offset) {}

  // Strided collaborative load covers kTableSize > kWorkGroupSize (e.g., 2D P5 n=6 on a 32-thread warp).
  // Caller must execute work_item.barrier() before reading.
  template <typename WorkItemType>
  [[gnu::always_inline]] void load(const WorkItemType& work_item,
                                   const DenseMatrixView<const ScalarType, RowCount, ColCount> table_view) const {
    const Isize local_id = work_item.localId();
    for (Isize entry_index = local_id; entry_index < kTableSize; entry_index += WorkItemType::kWorkGroupSize) {
      this->buffer_[this->base_offset_ + static_cast<Usize>(entry_index)] =
          table_view(entry_index / kColCount, entry_index % kColCount);
    }
  }

  [[nodiscard]] [[gnu::always_inline]] ScalarType operator()(const Isize row, const Isize col = 0) const {
    return this->buffer_[this->base_offset_ + static_cast<Usize>(row * kColCount + col)];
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

// Warp-shuffle work-item and work-group mapping for Recursive Woodbury solves:
//   2D Quad (P3-P5): 1 warp (32 threads) covers all n lines x 4 AoSoA elements.
//   3D Hex P3 (n=4): 2 planes/warp, 2 warps = 64 threads/block.
//   3D Hex P4/P5 (n=5,6): 1 plane/warp, n warps = 160/192 threads/block.
template <typename VolumeElementTrait>
  requires UsesRecursiveWoodburyMassInverse<VolumeElementTrait>
struct RecursiveWoodburyWorkItem {
  static constexpr Isize kElementBlock{kAoSoABlockSize};
  static constexpr Isize kSubGroupSize{32};
  static constexpr bool kTwoPlanesPerWarp{(VolumeElementTrait::kDimension == 3) &&
                                          (kElementBlock * VolumeElementTrait::kNodeNumber1d <= 16)};
  static constexpr Isize kWarpCount = []() consteval -> Isize {
    if constexpr (VolumeElementTrait::kDimension == 2) {
      return 1;
    } else if constexpr (VolumeElementTrait::kDimension == 3) {
      return kTwoPlanesPerWarp ? ((VolumeElementTrait::kNodeNumber1d + 1) / 2) : VolumeElementTrait::kNodeNumber1d;
    } else {
      static_assert(false, "Unsupported dimension.");
    }
  }();
  static constexpr Isize kWorkGroupSize{kSubGroupSize * kWarpCount};

  const sycl::nd_item<1> item_;
  const Isize local_id_;
  const Isize plane_base_lane_;
  const Isize local_element_;
  const Isize node_j_;
  const Isize node_k_;
  const bool active_plane_;
  const Isize group_element_base_;
  const Isize element_index_;
  const bool valid_lane_;

  [[nodiscard]] static constexpr Isize computePlaneBaseLane(const Isize local_id) {
    if constexpr (kTwoPlanesPerWarp) {
      const Isize lane_in_warp = local_id % kSubGroupSize;
      const Isize plane_slot = lane_in_warp / 16;
      return plane_slot * 16;
    } else {
      return 0;
    }
  }

  [[nodiscard]] static constexpr Isize computeLocalElement(const Isize local_id) {
    const Isize lane_in_warp = local_id % kSubGroupSize;
    if constexpr (kTwoPlanesPerWarp) {
      return (lane_in_warp % 16) % kElementBlock;
    } else {
      return lane_in_warp % kElementBlock;
    }
  }

  [[nodiscard]] static constexpr Isize computeNodeJ(const Isize local_id) {
    const Isize lane_in_warp = local_id % kSubGroupSize;
    if constexpr (kTwoPlanesPerWarp) {
      return (lane_in_warp % 16) / kElementBlock;
    } else {
      return lane_in_warp / kElementBlock;
    }
  }

  [[nodiscard]] static constexpr Isize computeNodeK(const Isize local_id) {
    if constexpr (VolumeElementTrait::kDimension == 2) {
      return 0;
    } else if constexpr (VolumeElementTrait::kDimension == 3) {
      if constexpr (kTwoPlanesPerWarp) {
        const Isize warp_index = local_id / kSubGroupSize;
        const Isize plane_slot = (local_id % kSubGroupSize) / 16;
        return warp_index * 2 + plane_slot;
      } else {
        return local_id / kSubGroupSize;
      }
    } else {
      static_assert(false, "Unsupported dimension.");
    }
  }

  [[nodiscard]] static constexpr bool computeActivePlane(const Isize local_id) {
    if constexpr (kTwoPlanesPerWarp) {
      return (computeNodeJ(local_id) < VolumeElementTrait::kNodeNumber1d) &&
             (computeNodeK(local_id) < VolumeElementTrait::kNodeNumber1d);
    } else {
      return (local_id % kSubGroupSize) < (kElementBlock * VolumeElementTrait::kNodeNumber1d);
    }
  }

  RecursiveWoodburyWorkItem(const sycl::nd_item<1> item, const ElementBucketRange bucket)
      : item_(item),
        local_id_(static_cast<Isize>(item.get_local_id(0))),
        plane_base_lane_(computePlaneBaseLane(this->local_id_)),
        local_element_(computeLocalElement(this->local_id_)),
        node_j_(computeNodeJ(this->local_id_)),
        node_k_(computeNodeK(this->local_id_)),
        active_plane_(computeActivePlane(this->local_id_)),
        group_element_base_(static_cast<Isize>(item.get_group_linear_id()) * kElementBlock),
        element_index_(bucket.global_offset_ + this->group_element_base_ + this->local_element_),
        valid_lane_(this->active_plane_ && (this->group_element_base_ + this->local_element_ < bucket.count_)) {}

  [[nodiscard]] [[gnu::always_inline]] Isize localId() const { return this->local_id_; }

  [[nodiscard]] [[gnu::always_inline]] Isize groupId() const {
    return static_cast<Isize>(this->item_.get_group_linear_id());
  }

  [[nodiscard]] [[gnu::always_inline]] Isize groupElementBase() const { return this->group_element_base_; }

  [[nodiscard]] [[gnu::always_inline]] Isize bucketIndex(const ElementBucketRange bucket) const {
    return this->element_index_ - bucket.global_offset_ + bucket.bucket_offset_;
  }

  [[nodiscard]] [[gnu::always_inline]] bool isValid() const { return this->valid_lane_; }

  [[nodiscard]] [[gnu::always_inline]] Isize flatRow() const {
    return this->node_j_ + VolumeElementTrait::kNodeNumber1d * this->node_k_;
  }

  [[nodiscard]] [[gnu::always_inline]] sycl::sub_group subGroup() const { return this->item_.get_sub_group(); }

  [[gnu::always_inline]] void barrier() const { sycl::group_barrier(this->item_.get_group()); }
};

template <typename VolumeElementTrait>
  requires UsesRecursiveWoodburyMassInverse<VolumeElementTrait>
struct RecursiveWoodburyWorkGroup {
  using WorkItem = RecursiveWoodburyWorkItem<VolumeElementTrait>;
  static constexpr Isize kElementBlock{WorkItem::kElementBlock};
  static constexpr Isize kSubGroupSize{WorkItem::kSubGroupSize};
  static constexpr bool kTwoPlanesPerWarp{WorkItem::kTwoPlanesPerWarp};
  static constexpr Isize kWarpCount{WorkItem::kWarpCount};
  static constexpr Isize kWorkGroupSize{WorkItem::kWorkGroupSize};

  [[nodiscard]] static sycl::nd_range<1> getNdRange(const Isize bucket_count) {
    const std::size_t group_count = static_cast<std::size_t>((bucket_count + kElementBlock - 1) / kElementBlock);
    return {sycl::range<1>{group_count * static_cast<std::size_t>(kWorkGroupSize)},
            sycl::range<1>{static_cast<std::size_t>(kWorkGroupSize)}};
  }
};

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
  const Usize base_offset_{0};

  [[nodiscard]] Usize elementOffset(const Isize local_element) const {
    return this->base_offset_ + static_cast<Usize>(local_element * kElementStride);
  }

  template <typename VolumeElementTrait, int ComponentCount, int ThreadPerElement>
  void load(const ElementWorkItem<ElementBlock, ThreadPerElement>& work_item, const ElementBucketRange bucket,
            const FaceContiguousArrayView<const ScalarType, VolumeElementTrait, ComponentCount> face_array,
            const Isize face_index, const Isize quadrature_number, const Isize destination_offset) const {
    // Coalesced-memory performance contract: warp-aligned ThreadPerElement keeps face_array loads coalesced.
    static_assert(ThreadPerElement >= 32 && std::has_single_bit(static_cast<Usize>(ThreadPerElement)),
                  makeStaticAssertMessage(
                      "SharedFaceStaging::load requires power-of-two warp-aligned ThreadPerElement (>= 32, got ",
                      ThreadPerElement, ")."));
    const Isize local_id = work_item.localId();
    const Isize load_local_element = local_id / ThreadPerElement;
    const Isize load_lane = local_id % ThreadPerElement;
    const Isize local_bucket_index = work_item.groupElementBase() + load_local_element;
    if (local_bucket_index < bucket.count_) {
      const ScalarType* face_data = face_array.faceData(bucket.global_offset_ + local_bucket_index, face_index);
      const Usize destination_base = this->elementOffset(load_local_element) + static_cast<Usize>(destination_offset);
      const Isize scalar_count = ComponentCount * quadrature_number;
      for (Isize offset = load_lane; offset < scalar_count; offset += ThreadPerElement) {
        this->buffer_[destination_base + static_cast<Usize>(offset)] = face_data[offset];
      }
    }
  }

  template <typename VolumeElementTrait, int ComponentCount, int ThreadPerElement>
  void load(const ElementWorkItem<ElementBlock, ThreadPerElement>& work_item, const Isize element_number,
            const FaceContiguousArrayView<const ScalarType, VolumeElementTrait, ComponentCount> face_array,
            const Isize face_index, const Isize quadrature_number, const Isize destination_offset) const {
    this->load(work_item, ElementBucketRange{.global_offset_ = 0, .bucket_offset_ = 0, .count_ = element_number},
               face_array, face_index, quadrature_number, destination_offset);
  }

  template <typename VolumeElementTrait, int ComponentCount>
    requires(ElementBlock == RecursiveWoodburyWorkItem<VolumeElementTrait>::kElementBlock)
  [[gnu::always_inline]] void load(
      const RecursiveWoodburyWorkItem<VolumeElementTrait>& work_item, const ElementBucketRange bucket,
      const FaceContiguousArrayView<const ScalarType, VolumeElementTrait, ComponentCount> face_array,
      const Isize face_index, const Isize quadrature_number, const Isize destination_offset) const {
    const Isize group_element_base = work_item.groupElementBase();
    const Isize local_id = work_item.localId();
    const Isize valid_elements =
        (group_element_base + ElementBlock <= bucket.count_) ? ElementBlock : (bucket.count_ - group_element_base);
    const Isize scalar_count = [&]() -> Isize {
      if constexpr (FaceContiguousArrayView<const ScalarType, VolumeElementTrait,
                                            ComponentCount>::Layout::kHasUniformFaces) {
        return ComponentCount * VolumeElementTrait::kMaxAdjacencyQuadratureNumber;
      } else {
        return ComponentCount * quadrature_number;
      }
    }();
    for (Isize entry_index = local_id; entry_index < valid_elements * scalar_count;
         entry_index += RecursiveWoodburyWorkItem<VolumeElementTrait>::kWorkGroupSize) {
      const Isize load_local_element = entry_index / scalar_count;
      const Isize offset = entry_index % scalar_count;
      const Isize global_element = bucket.global_offset_ + group_element_base + load_local_element;
      this->buffer_[this->elementOffset(load_local_element) + static_cast<Usize>(destination_offset + offset)] =
          face_array.faceData(global_element, face_index)[offset];
    }
  }

  template <typename VolumeElementTrait, int FirstComponentCount, int SecondComponentCount, int ThreadPerElement>
  [[gnu::always_inline]] void loadPair(
      const ElementWorkItem<ElementBlock, ThreadPerElement>& work_item, const ElementBucketRange bucket,
      const FaceContiguousArrayView<const ScalarType, VolumeElementTrait, FirstComponentCount> first_array,
      const FaceContiguousArrayView<const ScalarType, VolumeElementTrait, SecondComponentCount> second_array,
      const Isize face_index, const Isize quadrature_number, const Isize second_destination_offset) const {
    const Isize group_element_base = work_item.groupElementBase();
    const Isize local_id = work_item.localId();
    const Isize valid_elements =
        (group_element_base + ElementBlock <= bucket.count_) ? ElementBlock : (bucket.count_ - group_element_base);
    const Isize first_scalars = FirstComponentCount * quadrature_number;
    const Isize total_per_element = (FirstComponentCount + SecondComponentCount) * quadrature_number;
    for (Isize entry_index = local_id; entry_index < valid_elements * total_per_element;
         entry_index += ElementWorkItem<ElementBlock, ThreadPerElement>::kWorkGroupSize) {
      const Isize load_local_element = entry_index / total_per_element;
      const Isize offset = entry_index % total_per_element;
      const Isize global_element = bucket.global_offset_ + group_element_base + load_local_element;
      if (offset < first_scalars) {
        this->buffer_[this->elementOffset(load_local_element) + static_cast<Usize>(offset)] =
            first_array.faceData(global_element, face_index)[offset];
      } else {
        this->buffer_[this->elementOffset(load_local_element) +
                      static_cast<Usize>(second_destination_offset + offset - first_scalars)] =
            second_array.faceData(global_element, face_index)[offset - first_scalars];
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

#endif  // SUBROSA_DG_GPU

#endif  // SUBROSA_DG_WORK_GROUP_CPP_

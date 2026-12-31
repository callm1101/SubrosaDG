/**
 * @file MatrixDevice.cpp
 * @brief The header file of SubrosaDG device matrix.
 *
 * @author Yufei.Liu, Calm.Liu@outlook.com
 * @date 2025-12-18
 *
 * @version 0.1.0
 * @copyright Copyright (c) 2022 - 2027 by SubrosaDG developers. All rights reserved.
 * SubrosaDG is free software and is distributed under the MIT license.
 */

#ifndef SUBROSA_DG_MATRIX_DEVICE_CPP_
#define SUBROSA_DG_MATRIX_DEVICE_CPP_

#include <bit>

#ifdef SUBROSA_DG_GPU
#include <algorithm>
#include <array>
#include <cassert>
#include <concepts>
#include <cstddef>
#include <memory>
#include <sycl/sycl.hpp>
#include <type_traits>
#include <utility>

#include "Cmake.cpp"
#include "Utils/Constant.cpp"
#include "Utils/Enum.cpp"
#endif  // SUBROSA_DG_GPU

#include "Utils/BasicDataType.cpp"

namespace SubrosaDG::Device {

inline constexpr int kAoSoABlockSize{4};
static_assert(kAoSoABlockSize > 0 && std::has_single_bit(static_cast<Usize>(kAoSoABlockSize)),
              makeStaticAssertMessage("kAoSoABlockSize (", kAoSoABlockSize, ") must be a power of two."));

#ifdef SUBROSA_DG_GPU

template <typename Self, typename ScalarType>
using CopyConst = std::conditional_t<std::is_const_v<std::remove_reference_t<Self>>, const ScalarType, ScalarType>;

template <int Extent>
struct Slice {
  Isize start_{0};

  [[nodiscard]] static constexpr Slice all() { return Slice{.start_ = 0}; }

  [[nodiscard]] static constexpr Slice seqN(const Isize start) { return Slice{.start_ = start}; }
};

template <typename ScalarType, int RowCount, int ColCount = 1, LayoutEnum Layout = LayoutEnum::BlockedSoA>
struct MatrixView;

template <typename ScalarType, int RowCount, int ColCount>
struct MatrixView<ScalarType, RowCount, ColCount, LayoutEnum::Dense> {
  using Scalar = std::remove_const_t<ScalarType>;
  static constexpr int kRows = RowCount;
  static constexpr int kCols = ColCount;
  static constexpr bool kIsConst = std::is_const_v<ScalarType>;

  ScalarType* data_{nullptr};

  constexpr MatrixView() = default;

  constexpr explicit MatrixView(ScalarType* data) noexcept : data_(data) {}

  template <typename OtherScalar>
    requires(kIsConst && std::same_as<OtherScalar, Scalar>)
  constexpr MatrixView(const MatrixView<OtherScalar, RowCount, ColCount, LayoutEnum::Dense>& other) noexcept
      : data_(other.data_) {}

  [[nodiscard]] constexpr ScalarType* data() const { return this->data_; }

  [[nodiscard]] constexpr Isize rows() const { return kRows; }

  [[nodiscard]] constexpr Isize cols() const { return kCols; }

  [[nodiscard]] constexpr ScalarType& operator()(const Isize row, const Isize col = 0) const {
    return this->data_[row + col * kRows];
  }

  void setZero() const
    requires(!kIsConst)
  {
    for (Isize col = 0; col < kCols; col++) {
      for (Isize row = 0; row < kRows; row++) {
        (*this)(row, col) = Scalar(0);
      }
    }
  }

  [[nodiscard]] Scalar squaredNorm() const {
    Scalar result = Scalar(0);
    for (Isize col = 0; col < kCols; col++) {
      for (Isize row = 0; row < kRows; row++) {
        const Scalar value = (*this)(row, col);
        result += value * value;
      }
    }
    return result;
  }

  template <int SliceRows, int SliceCols = 1>
  [[nodiscard]] constexpr MatrixView<ScalarType, SliceRows, SliceCols, LayoutEnum::Dense> slice(
      const Slice<SliceRows> row_slice = Slice<SliceRows>::all(),
      const Slice<SliceCols> col_slice = Slice<SliceCols>::all()) const {
    static_assert(SliceRows <= kRows && SliceCols <= kCols,
                  makeStaticAssertMessage("Slice (", SliceRows, "x", SliceCols,
                                          ") exceeds Dense MatrixView dimensions (", kRows, "x", kCols, ")."));
    static_assert(SliceCols == 1 || SliceRows == kRows,
                  makeStaticAssertMessage("Dense MatrixView::slice (", SliceRows, "x", SliceCols,
                                          ") requires SliceCols == 1 or SliceRows == ", kRows, "."));
    return MatrixView<ScalarType, SliceRows, SliceCols, LayoutEnum::Dense>{this->data_ + row_slice.start_ +
                                                                           col_slice.start_ * kRows};
  }

  template <int NewRows, int NewCols = 1>
  [[nodiscard]] constexpr MatrixView<ScalarType, NewRows, NewCols, LayoutEnum::Dense> reshaped() const {
    static_assert(
        NewRows * NewCols == kRows * kCols,
        makeStaticAssertMessage("Reshaped MatrixView (", NewRows, "x", NewCols, " = ", NewRows * NewCols,
                                ") must preserve element count (", kRows, "x", kCols, " = ", kRows * kCols, ")."));
    return MatrixView<ScalarType, NewRows, NewCols, LayoutEnum::Dense>{this->data_};
  }
};

template <typename ScalarType, int RowCount, int ColCount>
struct MatrixView<ScalarType, RowCount, ColCount, LayoutEnum::BlockedSoA> {
  using Scalar = std::remove_const_t<ScalarType>;
  static constexpr int kRows = RowCount;
  static constexpr int kCols = ColCount;
  static constexpr bool kIsConst = std::is_const_v<ScalarType>;

  ScalarType* data_{nullptr};

  constexpr MatrixView() = default;

  constexpr explicit MatrixView(ScalarType* data) noexcept : data_(data) {}

  template <typename OtherScalar>
    requires(kIsConst && std::same_as<OtherScalar, Scalar>)
  constexpr MatrixView(const MatrixView<OtherScalar, RowCount, ColCount, LayoutEnum::BlockedSoA>& other) noexcept
      : data_(other.data_) {}

  [[nodiscard]] constexpr ScalarType* data() const { return this->data_; }

  [[nodiscard]] constexpr Isize rows() const { return kRows; }

  [[nodiscard]] constexpr Isize cols() const { return kCols; }

  [[nodiscard]] constexpr ScalarType& operator()(const Isize row, const Isize col = 0) const {
    return this->data_[(row + col * kRows) * kAoSoABlockSize];
  }

  void setZero() const
    requires(!kIsConst)
  {
    for (Isize col = 0; col < kCols; col++) {
      for (Isize row = 0; row < kRows; row++) {
        (*this)(row, col) = Scalar(0);
      }
    }
  }

  [[nodiscard]] Scalar squaredNorm() const {
    Scalar result = Scalar(0);
    for (Isize col = 0; col < kCols; col++) {
      for (Isize row = 0; row < kRows; row++) {
        const Scalar value = (*this)(row, col);
        result += value * value;
      }
    }
    return result;
  }

  template <int SliceRows, int SliceCols = 1>
  [[nodiscard]] constexpr MatrixView<ScalarType, SliceRows, SliceCols, LayoutEnum::BlockedSoA> slice(
      const Slice<SliceRows> row_slice = Slice<SliceRows>::all(),
      const Slice<SliceCols> col_slice = Slice<SliceCols>::all()) const {
    static_assert(SliceRows <= kRows && SliceCols <= kCols,
                  makeStaticAssertMessage("Slice (", SliceRows, "x", SliceCols,
                                          ") exceeds BlockedSoA MatrixView dimensions (", kRows, "x", kCols, ")."));
    static_assert(SliceCols == 1 || SliceRows == kRows,
                  makeStaticAssertMessage("BlockedSoA MatrixView::slice (", SliceRows, "x", SliceCols,
                                          ") requires SliceCols == 1 or SliceRows == ", kRows, "."));
    ScalarType* sliced_data = this->data_ + (row_slice.start_ + col_slice.start_ * kRows) * kAoSoABlockSize;
    return MatrixView<ScalarType, SliceRows, SliceCols, LayoutEnum::BlockedSoA>{sliced_data};
  }
};

template <typename ScalarType, int RowCount, LayoutEnum Layout = LayoutEnum::BlockedSoA>
using VectorView = MatrixView<ScalarType, RowCount, 1, Layout>;

template <typename ScalarType, int RowCount, int ColCount>
using DenseMatrixView = MatrixView<ScalarType, RowCount, ColCount, LayoutEnum::Dense>;

template <typename ScalarType, int RowCount>
using DenseVectorView = VectorView<ScalarType, RowCount, LayoutEnum::Dense>;

template <typename ScalarType, int RowCount = 0, int ColCount = 1>
struct ArrayView {
  using Scalar = std::remove_const_t<ScalarType>;
  static constexpr int kRows = RowCount;
  static constexpr int kCols = ColCount;
  static constexpr bool kIsScalar = (RowCount == 0);
  static constexpr bool kIsConst = std::is_const_v<ScalarType>;

  ScalarType* data_{nullptr};

  constexpr ArrayView() = default;

  constexpr explicit ArrayView(ScalarType* data) noexcept : data_(data) {}

  template <typename OtherScalar>
    requires(kIsConst && std::same_as<OtherScalar, Scalar>)
  constexpr ArrayView(const ArrayView<OtherScalar, RowCount, ColCount>& other) noexcept : data_(other.data_) {}

  [[nodiscard]] constexpr ScalarType* data() const { return this->data_; }

  [[nodiscard]] constexpr ScalarType& operator()(const Isize index) const
    requires kIsScalar
  {
    return this->data_[index];
  }

  [[nodiscard]] constexpr ScalarType* elementData(const Isize batch_index) const
    requires(!kIsScalar)
  {
    constexpr std::size_t kBlockStride =
        static_cast<std::size_t>(kAoSoABlockSize) * static_cast<std::size_t>(kRows) * static_cast<std::size_t>(kCols);
    const Usize unsigned_index = static_cast<Usize>(batch_index);
    const Usize block = unsigned_index / static_cast<Usize>(kAoSoABlockSize);
    const Usize lane = unsigned_index % static_cast<Usize>(kAoSoABlockSize);
    return this->data_ + static_cast<std::size_t>(block) * kBlockStride + static_cast<std::size_t>(lane);
  }

  [[nodiscard]] constexpr MatrixView<ScalarType, RowCount, ColCount, LayoutEnum::BlockedSoA> view(
      const Isize batch_index) const
    requires(!kIsScalar)
  {
    return MatrixView<ScalarType, RowCount, ColCount, LayoutEnum::BlockedSoA>{this->elementData(batch_index)};
  }

  template <int SliceRows, int SliceCols = 1>
  [[nodiscard]] constexpr MatrixView<ScalarType, SliceRows, SliceCols, LayoutEnum::BlockedSoA> slice(
      const Isize batch_index, const Slice<SliceRows> row_slice = Slice<SliceRows>::all(),
      const Slice<SliceCols> col_slice = Slice<SliceCols>::all()) const
    requires(!kIsScalar)
  {
    return this->view(batch_index).template slice<SliceRows, SliceCols>(row_slice, col_slice);
  }
};

template <typename ScalarType, int RowCount, int ColCount>
struct StaticMatrix {
  static_assert(!std::is_const_v<ScalarType>, "StaticMatrix scalar type must be non-const.");
  static_assert(RowCount > 0 && ColCount > 0, "StaticMatrix dimensions must be positive.");

  using Scalar = ScalarType;
  static constexpr int kRows = RowCount;
  static constexpr int kCols = ColCount;

  ScalarType data_[RowCount * ColCount];

  template <typename Self>
  [[nodiscard]] constexpr CopyConst<Self, ScalarType>* data(this Self&& self) {
    return self.data_;
  }

  [[nodiscard]] constexpr Isize rows() const { return kRows; }

  [[nodiscard]] constexpr Isize cols() const { return kCols; }

  template <typename Self>
  [[nodiscard]] constexpr CopyConst<Self, ScalarType>& operator()(this Self&& self, const Isize row,
                                                                  const Isize col = 0) {
    return self.data_[row + col * kRows];
  }

  void setZero() {
    for (Isize col = 0; col < kCols; col++) {
      for (Isize row = 0; row < kRows; row++) {
        (*this)(row, col) = ScalarType(0);
      }
    }
  }

  [[nodiscard]] ScalarType squaredNorm() const {
    ScalarType result = ScalarType(0);
    for (Isize col = 0; col < kCols; col++) {
      for (Isize row = 0; row < kRows; row++) {
        const ScalarType value = (*this)(row, col);
        result += value * value;
      }
    }
    return result;
  }

  template <typename Self>
  [[nodiscard]] constexpr MatrixView<CopyConst<Self, ScalarType>, RowCount, ColCount, LayoutEnum::Dense> view(
      this Self&& self) {
    return MatrixView<CopyConst<Self, ScalarType>, RowCount, ColCount, LayoutEnum::Dense>{self.data_};
  }

  template <int SliceRows, int SliceCols = 1, typename Self>
  [[nodiscard]] constexpr MatrixView<CopyConst<Self, ScalarType>, SliceRows, SliceCols, LayoutEnum::Dense> slice(
      this Self&& self, const Slice<SliceRows> row_slice = Slice<SliceRows>::all(),
      const Slice<SliceCols> col_slice = Slice<SliceCols>::all()) {
    return self.view().template slice<SliceRows, SliceCols>(row_slice, col_slice);
  }
};

template <typename ScalarType, int RowCount>
using StaticVector = StaticMatrix<ScalarType, RowCount, 1>;

template <typename ScalarType, int RowCount, int ColCount, int ElementBlock>
struct SharedMatrix {
  using Scalar = ScalarType;
  static constexpr int kRows = RowCount;
  static constexpr int kCols = ColCount;
  static constexpr Isize kElementBlock = ElementBlock;
  static constexpr Usize kBufferSize = static_cast<Usize>(kRows * kCols * kElementBlock);
  static constexpr Usize kBufferBytes = kBufferSize * sizeof(ScalarType);

  const sycl::local_accessor<ScalarType, 1>& buffer_;
  const Isize local_element_;
  const Usize base_offset_{0};

  SharedMatrix(const sycl::local_accessor<ScalarType, 1>& buffer, const Isize local_element,
               const Usize base_offset = 0)
      : buffer_(buffer), local_element_(local_element), base_offset_(base_offset) {
    static_assert(kBufferBytes <= kDeviceMaxSharedMemoryBytes,
                  makeStaticAssertMessage("SharedMatrix buffer (", kBufferBytes, " bytes for ", kRows, "x", kCols, "x",
                                          kElementBlock, ") exceeds kDeviceMaxSharedMemoryBytes (",
                                          kDeviceMaxSharedMemoryBytes, " bytes)."));
  }

  [[nodiscard]] constexpr Isize rows() const { return kRows; }

  [[nodiscard]] constexpr Isize cols() const { return kCols; }

  template <typename Self>
  [[nodiscard]] CopyConst<Self, ScalarType>& operator()(this Self&& self, const Isize row, const Isize col) {
    return self
        .buffer_[self.base_offset_ + static_cast<Usize>((row * kCols + col) * kElementBlock + self.local_element_)];
  }
};

template <typename Scalar, int RowCount, int InnerCount, int ColCount, int ElementBlock, LayoutEnum Layout>
inline void multiplySharedByMatrixColumn(const SharedMatrix<Scalar, RowCount, InnerCount, ElementBlock>& shared_matrix,
                                         const MatrixView<const Scalar, InnerCount, ColCount, Layout> right_matrix,
                                         const Isize col_index, StaticVector<Scalar, RowCount>& result) {
  result.setZero();
  // Unroll by 4 rows so AoSoA B=4 issues all four 32-byte sectors of each 128-byte cache line concurrently.
#pragma clang loop unroll_count(4)
  for (Isize inner_index = 0; inner_index < InnerCount; inner_index++) {
    const Scalar right_value = right_matrix(inner_index, col_index);
#pragma unroll
    for (Isize row = 0; row < RowCount; row++) {
      result(row) += shared_matrix(row, inner_index) * right_value;
    }
  }
}

template <typename Scalar, int RowCount, int InnerCount, int MatrixRows, int ElementBlock, LayoutEnum Layout>
[[gnu::always_inline]] inline void multiplySharedByMatrixRow(
    const SharedMatrix<Scalar, RowCount, InnerCount, ElementBlock>& shared_matrix,
    const MatrixView<const Scalar, MatrixRows, InnerCount, Layout> matrix, const Isize row_index,
    StaticVector<Scalar, RowCount>& result) {
  result.setZero();
#pragma clang loop unroll(disable)
  for (Isize inner_index = 0; inner_index < InnerCount; inner_index++) {
    const Scalar weight = matrix(row_index, inner_index);
#pragma unroll
    for (Isize row = 0; row < RowCount; row++) {
      result(row) += shared_matrix(row, inner_index) * weight;
    }
  }
}

template <typename ScalarType>
struct UsmBuffer {
  using Scalar = ScalarType;

  ScalarType* data_{nullptr};
  std::size_t count_{0};

  UsmBuffer() = default;

  UsmBuffer(const UsmBuffer&) = delete ("Device USM buffers are move-only; pass lightweight views to SYCL kernels.");

  UsmBuffer& operator=(const UsmBuffer&) =
      delete ("Device USM buffers are move-only; pass lightweight views to SYCL kernels.");

  UsmBuffer(UsmBuffer&& other) noexcept
      : data_(std::exchange(other.data_, nullptr)), count_(std::exchange(other.count_, 0)) {}

  UsmBuffer& operator=(UsmBuffer&& other) noexcept {
    if (this != &other) {
      this->reset();
      this->data_ = std::exchange(other.data_, nullptr);
      this->count_ = std::exchange(other.count_, 0);
    }
    return *this;
  }

  ~UsmBuffer() noexcept {
    try {
      this->reset();
    } catch (...) {  // NOLINT(bugprone-empty-catch) -- Destructors must not throw when releasing device USM.
    }
  }

  void allocate(const std::size_t count, const std::size_t alignment = 0) {
    if (count == this->count_) {
      return;
    }
    this->reset();
    if (count > 0) {
      if (alignment > alignof(ScalarType)) {
        this->data_ = sycl::aligned_alloc_device<ScalarType>(alignment, count, queue);
      } else {
        this->data_ = sycl::malloc_device<ScalarType>(count, queue);
      }
      this->count_ = count;
    }
  }

  void reset() {
    if (this->data_ != nullptr) {
      queue.wait();
      sycl::free(this->data_, queue);
      this->data_ = nullptr;
      this->count_ = 0;
    }
  }

  template <typename Self>
  [[nodiscard]] CopyConst<Self, ScalarType>* data(this Self&& self) {
    return self.data_;
  }

  [[nodiscard]] std::size_t count() const { return this->count_; }

  [[nodiscard]] bool empty() const { return this->count_ == 0; }
};

template <typename ScalarType, int RowCount, int ColCount>
struct Matrix {
  using Scalar = ScalarType;
  static constexpr int kRows = RowCount;
  static constexpr int kCols = ColCount;

  UsmBuffer<ScalarType> buffer_;

  Matrix() = default;

  Matrix(const Matrix&) = delete ("Device USM containers are move-only; pass lightweight views to SYCL kernels.");

  Matrix& operator=(const Matrix&) =
      delete ("Device USM containers are move-only; pass lightweight views to SYCL kernels.");

  Matrix(Matrix&&) noexcept = default;

  Matrix& operator=(Matrix&&) noexcept = default;

  ~Matrix() = default;

  void allocate() { this->buffer_.allocate(static_cast<std::size_t>(kRows) * static_cast<std::size_t>(kCols)); }

  [[nodiscard]] bool empty() const { return this->buffer_.empty(); }

  [[nodiscard]] static constexpr std::size_t byteSize() {
    return static_cast<std::size_t>(kRows) * static_cast<std::size_t>(kCols) * sizeof(ScalarType);
  }

  template <typename Self>
  [[nodiscard]] CopyConst<Self, ScalarType>* data(this Self&& self) {
    return self.buffer_.data();
  }

  [[nodiscard]] constexpr Isize rows() const { return kRows; }

  [[nodiscard]] constexpr Isize cols() const { return kCols; }

  template <typename Self>
  [[nodiscard]] MatrixView<CopyConst<Self, ScalarType>, RowCount, ColCount, LayoutEnum::Dense> view(this Self&& self) {
    return MatrixView<CopyConst<Self, ScalarType>, RowCount, ColCount, LayoutEnum::Dense>{self.buffer_.data()};
  }
};

template <typename ScalarType, int RowCount>
using Vector = Matrix<ScalarType, RowCount, 1>;

template <typename ScalarType, int RowCount = 0, int ColCount = 1>
struct Array {
  using Scalar = ScalarType;
  static constexpr int kRows = RowCount;
  static constexpr int kCols = ColCount;
  static constexpr bool kIsScalar = (RowCount == 0);

  UsmBuffer<ScalarType> buffer_;
  Isize size_{0};

  Array() = default;

  Array(const Array&) = delete ("Device USM containers are move-only; pass lightweight views to SYCL kernels.");

  Array& operator=(const Array&) =
      delete ("Device USM containers are move-only; pass lightweight views to SYCL kernels.");

  Array(Array&& other) noexcept : buffer_(std::move(other.buffer_)), size_(std::exchange(other.size_, 0)) {}

  Array& operator=(Array&& other) noexcept {
    if (this != &other) {
      this->buffer_ = std::move(other.buffer_);
      this->size_ = std::exchange(other.size_, 0);
    }
    return *this;
  }

  ~Array() = default;

  void resize(const Isize size) {
    assert(size >= 0 && "Device::Array::resize requires a non-negative size.");
    this->size_ = size;
    if constexpr (kIsScalar) {
      this->buffer_.allocate(static_cast<std::size_t>(this->size_));
    } else {
      const std::size_t padded_size =
          ((static_cast<std::size_t>(this->size_) + static_cast<std::size_t>(kAoSoABlockSize - 1)) /
           static_cast<std::size_t>(kAoSoABlockSize)) *
          static_cast<std::size_t>(kAoSoABlockSize);
      const std::size_t element_count = padded_size * static_cast<std::size_t>(kRows) * static_cast<std::size_t>(kCols);
      this->buffer_.allocate(element_count);
    }
  }

  [[nodiscard]] Isize size() const { return this->size_; }

  [[nodiscard]] bool empty() const { return this->size_ == 0; }

  [[nodiscard]] std::size_t allocatedCount() const { return this->buffer_.count(); }

  [[nodiscard]] std::size_t byteSize() const { return this->buffer_.count() * sizeof(ScalarType); }

  template <typename Self>
  [[nodiscard]] CopyConst<Self, ScalarType>* data(this Self&& self) {
    return self.buffer_.data();
  }

  template <typename Self>
  [[nodiscard]] ArrayView<CopyConst<Self, ScalarType>, RowCount, ColCount> view(this Self&& self) {
    return ArrayView<CopyConst<Self, ScalarType>, RowCount, ColCount>{self.buffer_.data()};
  }
};

inline constexpr int kFaceSectorBytes{32};
static_assert(kFaceSectorBytes > 0 && std::has_single_bit(static_cast<Usize>(kFaceSectorBytes)),
              makeStaticAssertMessage("kFaceSectorBytes (", kFaceSectorBytes, ") must be a power of two."));

template <typename ScalarType>
inline constexpr std::size_t kFaceSectorAlignment{
    std::max<std::size_t>(static_cast<std::size_t>(kFaceSectorBytes), alignof(std::remove_const_t<ScalarType>))};

template <typename ScalarType>
[[nodiscard]] consteval int getFaceSectorScalars() {
  return (kFaceSectorBytes > static_cast<int>(sizeof(ScalarType)))
             ? (kFaceSectorBytes / static_cast<int>(sizeof(ScalarType)))
             : 1;
}

template <typename ScalarType>
[[nodiscard]] consteval int alignFaceScalarCount(const int count) {
  constexpr int kSectorScalars = getFaceSectorScalars<ScalarType>();
  return ((count + kSectorScalars - 1) / kSectorScalars) * kSectorScalars;
}

template <typename ScalarType, typename VolumeElementTrait, int ComponentCount,
          FaceExtentEnum FaceExtent = FaceExtentEnum::Quadrature>
struct FaceContiguousLayout {
  static_assert(ComponentCount > 0, "FaceContiguousLayout ComponentCount must be positive.");

  static constexpr int kAdjacencyNumber = VolumeElementTrait::kAdjacencyNumber;
  static constexpr std::array<int, kAdjacencyNumber> kPerFaceColumnNumber = []() consteval {
    if constexpr (FaceExtent == FaceExtentEnum::Quadrature) {
      return VolumeElementTrait::kPerAdjacencyQuadratureNumber;
    } else if constexpr (FaceExtent == FaceExtentEnum::Node) {
      return VolumeElementTrait::kPerAdjacencyNodeNumber;
    } else {
      static_assert(false, "Unsupported FaceExtentEnum.");
    }
  }();

  [[nodiscard]] static consteval bool computeHasUniformFaces() {
    for (int face = 1; face < kAdjacencyNumber; face++) {
      if (kPerFaceColumnNumber[static_cast<Usize>(face)] != kPerFaceColumnNumber[0]) {
        return false;
      }
    }
    return true;
  }

  [[nodiscard]] static consteval std::array<int, kAdjacencyNumber> computePerFacePaddedScalarCount() {
    std::array<int, kAdjacencyNumber> counts{};
    for (int face = 0; face < kAdjacencyNumber; face++) {
      counts[static_cast<Usize>(face)] =
          alignFaceScalarCount<ScalarType>(ComponentCount * kPerFaceColumnNumber[static_cast<Usize>(face)]);
    }
    return counts;
  }

  [[nodiscard]] static consteval std::array<int, kAdjacencyNumber + 1> computeFaceOffset() {
    constexpr std::array<int, kAdjacencyNumber> kPaddedCounts = computePerFacePaddedScalarCount();
    std::array<int, kAdjacencyNumber + 1> offsets{};
    offsets[0] = 0;
    for (int face = 0; face < kAdjacencyNumber; face++) {
      offsets[static_cast<Usize>(face + 1)] =
          offsets[static_cast<Usize>(face)] + kPaddedCounts[static_cast<Usize>(face)];
    }
    return offsets;
  }

  static constexpr bool kHasUniformFaces = computeHasUniformFaces();
  static constexpr std::array<int, kAdjacencyNumber> kPerFacePaddedScalarCount = computePerFacePaddedScalarCount();
  static constexpr std::array<int, kAdjacencyNumber + 1> kFaceOffset = computeFaceOffset();
  static constexpr int kElementStride = kFaceOffset[static_cast<Usize>(kAdjacencyNumber)];
  static_assert((static_cast<std::size_t>(kElementStride) * sizeof(ScalarType)) % kFaceSectorAlignment<ScalarType> == 0,
                "FaceContiguousLayout element stride must preserve kFaceSectorAlignment.");

  [[nodiscard]] static constexpr std::size_t getFaceOffset(const Isize face_index) {
    if constexpr (kHasUniformFaces) {
      return static_cast<std::size_t>(face_index) * static_cast<std::size_t>(kPerFacePaddedScalarCount[0]);
    } else {
      return static_cast<std::size_t>(kFaceOffset[static_cast<Usize>(face_index)]);
    }
  }

  [[nodiscard]] static constexpr Isize getFaceColumnNumber(const Isize face_index) {
    if constexpr (kHasUniformFaces) {
      return kPerFaceColumnNumber[0];
    } else {
      return kPerFaceColumnNumber[static_cast<Usize>(face_index)];
    }
  }
};

// Row-major (component, col_local) view over one 32-byte sector-aligned face block.
// ColumnNumber > 0 is a single-pointer compile-time stride view; ColumnNumber == 0 carries runtime col count.
template <typename ScalarType, int ComponentCount, int ColumnNumber = 0>
struct FaceMatrixView {
  static_assert(ComponentCount > 0 && ColumnNumber > 0, "FaceMatrixView dimensions must be positive.");

  using Scalar = std::remove_const_t<ScalarType>;
  static constexpr int kRows = ComponentCount;
  static constexpr int kCols = ColumnNumber;
  static constexpr int kRawScalarCount = ComponentCount * ColumnNumber;
  static constexpr int kPaddedScalarCount = alignFaceScalarCount<Scalar>(kRawScalarCount);
  static constexpr int kPadScalarCount = kPaddedScalarCount - kRawScalarCount;
  static constexpr bool kIsConst = std::is_const_v<ScalarType>;

  ScalarType* data_{nullptr};

  constexpr FaceMatrixView() = default;

  constexpr explicit FaceMatrixView(ScalarType* data) noexcept : data_(data) {}

  template <typename OtherScalar>
    requires(kIsConst && std::same_as<OtherScalar, Scalar>)
  constexpr FaceMatrixView(const FaceMatrixView<OtherScalar, ComponentCount, ColumnNumber>& other) noexcept
      : data_(other.data_) {}

  [[nodiscard]] constexpr ScalarType* data() const {
    return std::assume_aligned<kFaceSectorAlignment<Scalar>>(this->data_);
  }

  [[nodiscard]] constexpr Isize rows() const { return kRows; }

  [[nodiscard]] constexpr Isize cols() const { return kCols; }

  [[nodiscard]] constexpr ScalarType& operator()(const Isize row, const Isize col) const {
    return this->data()[row * kCols + col];
  }

  // Write one quadrature column and zero trailing sector-alignment scalars so every 32-byte sector is written in full.
  void storeQuadrature(const Isize col, const StaticVector<Scalar, ComponentCount>& values) const
    requires(!kIsConst)
  {
    ScalarType* aligned_data = this->data();
    for (Isize row = 0; row < kRows; row++) {
      aligned_data[row * kCols + col] = values(row);
    }
    if constexpr (kPadScalarCount > 0) {
      for (Isize pad = col; pad < kPadScalarCount; pad += kCols) {
        aligned_data[kRawScalarCount + pad] = Scalar(0);
      }
    }
  }

  void storeNegatedQuadrature(const Isize col, const StaticVector<Scalar, ComponentCount>& values) const
    requires(!kIsConst)
  {
    ScalarType* aligned_data = this->data();
    for (Isize row = 0; row < kRows; row++) {
      aligned_data[row * kCols + col] = -values(row);
    }
    if constexpr (kPadScalarCount > 0) {
      for (Isize pad = col; pad < kPadScalarCount; pad += kCols) {
        aligned_data[kRawScalarCount + pad] = Scalar(0);
      }
    }
  }

  void zeroAllPadding() const
    requires(!kIsConst)
  {
    if constexpr (kPadScalarCount > 0) {
      ScalarType* aligned_data = this->data();
      for (Isize pad = 0; pad < kPadScalarCount; pad++) {
        aligned_data[kRawScalarCount + pad] = Scalar(0);
      }
    }
  }
};

template <typename ScalarType, int ComponentCount>
struct FaceMatrixView<ScalarType, ComponentCount, 0> {
  static_assert(ComponentCount > 0, "FaceMatrixView ComponentCount must be positive.");

  using Scalar = std::remove_const_t<ScalarType>;
  static constexpr int kRows = ComponentCount;
  static constexpr bool kIsConst = std::is_const_v<ScalarType>;

  ScalarType* data_{nullptr};
  Isize cols_{0};

  constexpr FaceMatrixView() = default;

  constexpr FaceMatrixView(ScalarType* data, const Isize cols) noexcept : data_(data), cols_(cols) {}

  template <typename OtherScalar>
    requires(kIsConst && std::same_as<OtherScalar, Scalar>)
  constexpr FaceMatrixView(const FaceMatrixView<OtherScalar, ComponentCount, 0>& other) noexcept
      : data_(other.data_), cols_(other.cols_) {}

  template <typename OtherScalar, int ColumnNumber>
    requires(ColumnNumber > 0 && std::same_as<std::remove_const_t<OtherScalar>, Scalar> &&
             (kIsConst || !std::is_const_v<OtherScalar>))
  constexpr FaceMatrixView(const FaceMatrixView<OtherScalar, ComponentCount, ColumnNumber>& other) noexcept
      : data_(other.data_), cols_(ColumnNumber) {}

  [[nodiscard]] constexpr ScalarType* data() const {
    return std::assume_aligned<kFaceSectorAlignment<Scalar>>(this->data_);
  }

  [[nodiscard]] constexpr Isize rows() const { return kRows; }

  [[nodiscard]] constexpr Isize cols() const { return this->cols_; }

  [[nodiscard]] constexpr ScalarType& operator()(const Isize row, const Isize col) const {
    return this->data()[row * this->cols_ + col];
  }
};

template <typename ScalarType, typename VolumeElementTrait, int ComponentCount,
          FaceExtentEnum FaceExtent = FaceExtentEnum::Quadrature>
struct FaceContiguousArrayView {
  using Scalar = std::remove_const_t<ScalarType>;
  using Layout = FaceContiguousLayout<Scalar, VolumeElementTrait, ComponentCount, FaceExtent>;
  static constexpr bool kIsConst = std::is_const_v<ScalarType>;

  ScalarType* data_{nullptr};

  constexpr FaceContiguousArrayView() = default;

  constexpr explicit FaceContiguousArrayView(ScalarType* data) noexcept : data_(data) {}

  template <typename OtherScalar>
    requires(kIsConst && std::same_as<OtherScalar, Scalar>)
  constexpr FaceContiguousArrayView(
      const FaceContiguousArrayView<OtherScalar, VolumeElementTrait, ComponentCount, FaceExtent>& other) noexcept
      : data_(other.data_) {}

  [[nodiscard]] constexpr ScalarType* data() const {
    return std::assume_aligned<kFaceSectorAlignment<Scalar>>(this->data_);
  }

  [[nodiscard]] constexpr ScalarType* faceData(const Isize element_index, const Isize face_index) const {
    return std::assume_aligned<kFaceSectorAlignment<Scalar>>(
        this->data_ + static_cast<std::size_t>(element_index) * static_cast<std::size_t>(Layout::kElementStride) +
        Layout::getFaceOffset(face_index));
  }

  template <int ColumnNumber>
  [[nodiscard]] constexpr FaceMatrixView<ScalarType, ComponentCount, ColumnNumber> face(const Isize element_index,
                                                                                        const Isize face_index) const {
    return FaceMatrixView<ScalarType, ComponentCount, ColumnNumber>{this->faceData(element_index, face_index)};
  }

  [[nodiscard]] constexpr FaceMatrixView<ScalarType, ComponentCount> face(const Isize element_index,
                                                                          const Isize face_index) const {
    return FaceMatrixView<ScalarType, ComponentCount>{this->faceData(element_index, face_index),
                                                      Layout::getFaceColumnNumber(face_index)};
  }
};

template <typename ScalarType, typename VolumeElementTrait, int ComponentCount,
          FaceExtentEnum FaceExtent = FaceExtentEnum::Quadrature>
struct FaceContiguousArray {
  using Scalar = ScalarType;
  using Layout = FaceContiguousLayout<ScalarType, VolumeElementTrait, ComponentCount, FaceExtent>;

  UsmBuffer<ScalarType> buffer_;
  Isize size_{0};

  FaceContiguousArray() = default;

  FaceContiguousArray(const FaceContiguousArray&) =
      delete ("Device USM containers are move-only; pass lightweight views to SYCL kernels.");

  FaceContiguousArray& operator=(const FaceContiguousArray&) =
      delete ("Device USM containers are move-only; pass lightweight views to SYCL kernels.");

  FaceContiguousArray(FaceContiguousArray&& other) noexcept
      : buffer_(std::move(other.buffer_)), size_(std::exchange(other.size_, 0)) {}

  FaceContiguousArray& operator=(FaceContiguousArray&& other) noexcept {
    if (this != &other) {
      this->buffer_ = std::move(other.buffer_);
      this->size_ = std::exchange(other.size_, 0);
    }
    return *this;
  }

  ~FaceContiguousArray() = default;

  void resize(const Isize size) {
    assert(size >= 0 && "Device::FaceContiguousArray::resize requires a non-negative size.");
    this->size_ = size;
    const std::size_t element_count =
        static_cast<std::size_t>(this->size_) * static_cast<std::size_t>(Layout::kElementStride);
    this->buffer_.allocate(element_count, kFaceSectorAlignment<ScalarType>);
  }

  [[nodiscard]] Isize size() const { return this->size_; }

  [[nodiscard]] bool empty() const { return this->size_ == 0; }

  [[nodiscard]] std::size_t byteSize() const { return this->buffer_.count() * sizeof(ScalarType); }

  template <typename Self>
  [[nodiscard]] CopyConst<Self, ScalarType>* data(this Self&& self) {
    return self.buffer_.data();
  }

  template <typename Self>
  [[nodiscard]] FaceContiguousArrayView<CopyConst<Self, ScalarType>, VolumeElementTrait, ComponentCount, FaceExtent>
  view(this Self&& self) {
    return FaceContiguousArrayView<CopyConst<Self, ScalarType>, VolumeElementTrait, ComponentCount, FaceExtent>{
        self.buffer_.data()};
  }
};

#endif  // SUBROSA_DG_GPU

}  // namespace SubrosaDG::Device

#endif  // SUBROSA_DG_MATRIX_DEVICE_CPP_

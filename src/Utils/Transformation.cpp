/**
 * @file Transformation.cpp
 * @brief Rotation transformations and Host/Device memory transfer utilities for SubrosaDG.
 *
 * @author Yufei.Liu, Calm.Liu@outlook.com
 * @date 2025-02-22
 *
 * @version 0.1.0
 * @copyright Copyright (c) 2022 - 2027 by SubrosaDG developers. All rights reserved.
 * SubrosaDG is free software and is distributed under the MIT license.
 */

#ifndef SUBROSA_DG_TRANSFORMATION_CPP_
#define SUBROSA_DG_TRANSFORMATION_CPP_

#include <Eigen/Core>
#include <cmath>

#ifdef SUBROSA_DG_GPU
#include <oneapi/tbb.h>

#include <cstddef>
#include <sycl/sycl.hpp>

#include "Utils/MatrixDevice.cpp"
#endif  // SUBROSA_DG_GPU

#include "Utils/BasicDataType.cpp"

namespace SubrosaDG::Transformation {

struct Rotation {
  static void getMatrix(const Real angle, Eigen::Matrix<Real, 2, 2>& rotation_matrix) {
    const Real cos_angle = std::cos(angle);
    const Real sin_angle = std::sin(angle);
    rotation_matrix(0, 0) = cos_angle;
    rotation_matrix(0, 1) = -sin_angle;
    rotation_matrix(1, 0) = sin_angle;
    rotation_matrix(1, 1) = cos_angle;
  }
};

#ifdef SUBROSA_DG_GPU
struct RotationDevice {
  static void getMatrix(const Real angle, const Device::DenseMatrixView<Real, 2, 2> rotation_matrix) {
    const Real cos_angle = sycl::cos(angle);
    const Real sin_angle = sycl::sin(angle);
    rotation_matrix(0, 0) = cos_angle;
    rotation_matrix(0, 1) = -sin_angle;
    rotation_matrix(1, 0) = sin_angle;
    rotation_matrix(1, 1) = cos_angle;
  }
};
#endif  // SUBROSA_DG_GPU

struct AngleAxis {
  static void getMatrix(const Eigen::Vector<Real, 3>& axis, const Real angle,
                        Eigen::Matrix<Real, 3, 3>& rotation_matrix) {
    const Real cos_angle = std::cos(angle);
    const Real sin_angle = std::sin(angle);
    Eigen::Matrix<Real, 3, 3> axis_matrix;
    axis_matrix(0, 0) = 0.0_r;
    axis_matrix(0, 1) = -axis(2);
    axis_matrix(0, 2) = axis(1);
    axis_matrix(1, 0) = axis(2);
    axis_matrix(1, 1) = 0.0_r;
    axis_matrix(1, 2) = -axis(0);
    axis_matrix(2, 0) = -axis(1);
    axis_matrix(2, 1) = axis(0);
    axis_matrix(2, 2) = 0.0_r;
    rotation_matrix = Eigen::Matrix<Real, 3, 3>::Identity() + sin_angle * axis_matrix +
                      (1.0_r - cos_angle) * axis_matrix * axis_matrix;
  }
};

#ifdef SUBROSA_DG_GPU
struct AngleAxisDevice {
  static void getMatrix(const Device::DenseVectorView<const Real, 3> axis, const Real angle,
                        const Device::DenseMatrixView<Real, 3, 3> rotation_matrix) {
    const Real cos_angle = sycl::cos(angle);
    const Real sin_angle = sycl::sin(angle);
    Device::StaticMatrix<Real, 3, 3> axis_matrix;
    axis_matrix(0, 0) = 0.0_r;
    axis_matrix(0, 1) = -axis(2);
    axis_matrix(0, 2) = axis(1);
    axis_matrix(1, 0) = axis(2);
    axis_matrix(1, 1) = 0.0_r;
    axis_matrix(1, 2) = -axis(0);
    axis_matrix(2, 0) = -axis(1);
    axis_matrix(2, 1) = axis(0);
    axis_matrix(2, 2) = 0.0_r;
    for (Isize m = 0; m < 3; m++) {
      for (Isize n = 0; n < 3; n++) {
        Real sum = 0.0_r;
        for (Isize k = 0; k < 3; k++) {
          sum += axis_matrix(m, k) * axis_matrix(k, n);
        }
        rotation_matrix(m, n) = (m == n ? 1.0_r : 0.0_r) + sin_angle * axis_matrix(m, n) + (1.0_r - cos_angle) * sum;
      }
    }
  }
};
#endif  // SUBROSA_DG_GPU

}  // namespace SubrosaDG::Transformation

#ifdef SUBROSA_DG_GPU

namespace SubrosaDG::Utils {

template <typename Scalar, int Rows, int Cols = 1>
inline void transferToDevice(const Eigen::Matrix<Scalar, Rows, Cols>& matrix_host,
                             Device::Matrix<Scalar, Rows, Cols>& matrix_device) {
  matrix_device.allocate();
  queue.memcpy(matrix_device.data(), matrix_host.data(), matrix_device.byteSize()).wait();
}

template <typename Scalar, int Rows, int Cols>
inline void transferToDeviceTranspose(const Eigen::Matrix<Scalar, Rows, Cols>& matrix_host,
                                      Device::Matrix<Scalar, Cols, Rows>& matrix_device) {
  matrix_device.allocate();
  Scalar* transpose_host = sycl::malloc_host<Scalar>(static_cast<std::size_t>(Rows * Cols), queue);
  Eigen::Map<Eigen::Matrix<Scalar, Cols, Rows>, Eigen::Unaligned> transpose_map(transpose_host);
  transpose_map = matrix_host.transpose();
  queue.memcpy(matrix_device.data(), transpose_host, matrix_device.byteSize()).wait();
  sycl::free(transpose_host, queue);
}

template <typename Scalar>
inline void transferToDevice(const Eigen::Array<Scalar, Eigen::Dynamic, 1>& array_host,
                             Device::Array<Scalar>& array_device) {
  array_device.resize(static_cast<Isize>(array_host.size()));
  if (array_device.empty()) {
    return;
  }
  queue.memcpy(array_device.data(), array_host.data(), array_device.byteSize()).wait();
}

template <typename Scalar, int Rows, int Cols = 1>
inline void transferToDevice(const Eigen::Array<Eigen::Matrix<Scalar, Rows, Cols>, Eigen::Dynamic, 1>& array_host,
                             Device::Array<Scalar, Rows, Cols>& array_device) {
  array_device.resize(static_cast<Isize>(array_host.size()));
  if (array_device.empty()) {
    return;
  }
  const Isize size = array_device.size();
  const Isize block_count = (size + Device::kAoSoABlockSize - 1) / Device::kAoSoABlockSize;
  Scalar* array_span_host = sycl::malloc_host<Scalar>(array_device.allocatedCount(), queue);
  const Device::ArrayView<Scalar, Rows, Cols> array_view{array_span_host};
  tbb::parallel_for(tbb::blocked_range<Isize>(0, block_count), [&](const tbb::blocked_range<Isize>& range) -> void {
    for (Isize block = range.begin(); block != range.end(); block++) {
      const Isize base = block * Device::kAoSoABlockSize;
      for (Isize lane = 0; lane < Device::kAoSoABlockSize; lane++) {
        const Isize element = base + lane;
        const Device::MatrixView<Scalar, Rows, Cols> dst = array_view.view(element);
        if (element < size) {
          const Eigen::Matrix<Scalar, Rows, Cols>& src = array_host(element);
          for (Isize col = 0; col < Cols; col++) {
            for (Isize row = 0; row < Rows; row++) {
              dst(row, col) = src(row, col);
            }
          }
        } else {
          dst.setZero();
        }
      }
    }
  });
  queue.memcpy(array_device.data(), array_span_host, array_device.byteSize()).wait();
  sycl::free(array_span_host, queue);
}

template <typename Scalar, typename VolumeElementTrait, int ComponentCount>
inline void transferToDevice(
    const Eigen::Array<Eigen::Matrix<Scalar, ComponentCount, VolumeElementTrait::kAllAdjacencyQuadratureNumber>,
                       Eigen::Dynamic, 1>& array_host,
    Device::FaceContiguousArray<Scalar, VolumeElementTrait, ComponentCount>& array_device) {
  using Layout = Device::FaceContiguousLayout<Scalar, VolumeElementTrait, ComponentCount>;
  array_device.resize(static_cast<Isize>(array_host.size()));
  if (array_device.empty()) {
    return;
  }
  const std::size_t size = static_cast<std::size_t>(array_host.size());
  Scalar* array_span_host = sycl::aligned_alloc_host<Scalar>(
      Device::kFaceSectorAlignment<Scalar>, size * static_cast<std::size_t>(Layout::kElementStride), queue);
  const Device::FaceContiguousArrayView<Scalar, VolumeElementTrait, ComponentCount> array_view{array_span_host};
  tbb::parallel_for(
      tbb::blocked_range<Isize>(0, static_cast<Isize>(size)), [&](const tbb::blocked_range<Isize>& range) -> void {
        for (Isize i = range.begin(); i != range.end(); i++) {
          static_for<VolumeElementTrait::kAdjacencyNumber>([&]<Usize FaceIndex> {
            constexpr int kQuadratureStart = VolumeElementTrait::kAdjacencyQuadratureSequence[FaceIndex];
            constexpr int kQuadratureNumber = VolumeElementTrait::kPerAdjacencyQuadratureNumber[FaceIndex];
            const Device::FaceMatrixView<Scalar, ComponentCount, kQuadratureNumber> face_dst =
                array_view.template face<kQuadratureNumber>(i, static_cast<Isize>(FaceIndex));
            for (Isize component = 0; component < ComponentCount; component++) {
              for (Isize q = 0; q < kQuadratureNumber; q++) {
                face_dst(component, q) = array_host(i)(component, kQuadratureStart + q);
              }
            }
            face_dst.zeroAllPadding();
          });
        }
      });
  queue.memcpy(array_device.data(), array_span_host, array_device.byteSize()).wait();
  sycl::free(array_span_host, queue);
}

template <typename Scalar, int Rows, int Cols = 1>
inline void transferToHost(const Device::Matrix<Scalar, Rows, Cols>& matrix_device,
                           Eigen::Matrix<Scalar, Rows, Cols>& matrix_host) {
  if (matrix_device.empty()) {
    return;
  }
  queue.memcpy(matrix_host.data(), matrix_device.data(), matrix_device.byteSize()).wait();
}

template <typename Scalar, int Rows, int Cols = 1>
inline void transferToHost(const Device::Array<Scalar, Rows, Cols>& array_device,
                           Eigen::Array<Eigen::Matrix<Scalar, Rows, Cols>, Eigen::Dynamic, 1>& array_host) {
  if (array_device.empty()) {
    return;
  }
  const Isize size = static_cast<Isize>(array_host.size());
  Scalar* array_span_host = sycl::malloc_host<Scalar>(array_device.allocatedCount(), queue);
  queue.memcpy(array_span_host, array_device.data(), array_device.byteSize()).wait();
  const Device::ArrayView<const Scalar, Rows, Cols> array_view{array_span_host};
  tbb::parallel_for(tbb::blocked_range<Isize>(0, size), [&](const tbb::blocked_range<Isize>& range) -> void {
    for (Isize i = range.begin(); i != range.end(); i++) {
      const Device::MatrixView<const Scalar, Rows, Cols> src = array_view.view(i);
      Eigen::Matrix<Scalar, Rows, Cols>& dst = array_host(i);
      for (Isize col = 0; col < Cols; col++) {
        for (Isize row = 0; row < Rows; row++) {
          dst(row, col) = src(row, col);
        }
      }
    }
  });
  sycl::free(array_span_host, queue);
}

template <typename Scalar, typename VolumeElementTrait, int ComponentCount>
inline void transferToHost(
    const Device::FaceContiguousArray<Scalar, VolumeElementTrait, ComponentCount>& array_device,
    Eigen::Array<Eigen::Matrix<Scalar, ComponentCount, VolumeElementTrait::kAllAdjacencyQuadratureNumber>,
                 Eigen::Dynamic, 1>& array_host) {
  using Layout = Device::FaceContiguousLayout<Scalar, VolumeElementTrait, ComponentCount>;
  if (array_device.empty()) {
    return;
  }
  const Isize size = static_cast<Isize>(array_host.size());
  Scalar* array_span_host = sycl::aligned_alloc_host<Scalar>(
      Device::kFaceSectorAlignment<Scalar>,
      static_cast<std::size_t>(size) * static_cast<std::size_t>(Layout::kElementStride), queue);
  queue.memcpy(array_span_host, array_device.data(), array_device.byteSize()).wait();
  const Device::FaceContiguousArrayView<const Scalar, VolumeElementTrait, ComponentCount> array_view{array_span_host};
  tbb::parallel_for(tbb::blocked_range<Isize>(0, size), [&](const tbb::blocked_range<Isize>& range) -> void {
    for (Isize i = range.begin(); i != range.end(); i++) {
      for (Usize face = 0; face < VolumeElementTrait::kAdjacencyNumber; face++) {
        const Isize quadrature_start = VolumeElementTrait::kAdjacencyQuadratureSequence[face];
        const Isize quadrature_number = VolumeElementTrait::kPerAdjacencyQuadratureNumber[face];
        const Device::FaceMatrixView<const Scalar, ComponentCount> face_src =
            array_view.face(i, static_cast<Isize>(face));
        for (Isize quadrature_index = 0; quadrature_index < quadrature_number; quadrature_index++) {
          for (Isize component = 0; component < ComponentCount; component++) {
            array_host(i)(component, quadrature_start + quadrature_index) = face_src(component, quadrature_index);
          }
        }
      }
    }
  });
  sycl::free(array_span_host, queue);
}

}  // namespace SubrosaDG::Utils

#endif  // SUBROSA_DG_GPU

#endif  // SUBROSA_DG_TRANSFORMATION_CPP_

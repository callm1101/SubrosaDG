/**
 * @file BasicDataType.cpp
 * @brief The head file of SubrosaDG basic data type.
 *
 * @author Yufei.Liu, Calm.Liu@outlook.com
 * @date 2022-11-02
 *
 * @version 0.1.0
 * @copyright Copyright (c) 2022 - 2027 by SubrosaDG developers. All rights reserved.
 * SubrosaDG is free software and is distributed under the MIT license.
 */

#ifndef SUBROSA_DG_BASIC_DATA_TYPE_CPP_
#define SUBROSA_DG_BASIC_DATA_TYPE_CPP_

#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <functional>
#include <numeric>
#include <string_view>
#include <type_traits>
#include <utility>
#ifdef SUBROSA_DG_GPU
#include <sycl/sycl.hpp>
#endif  // SUBROSA_DG_GPU

namespace SubrosaDG {

using Usize = unsigned int;
using Isize = int;

#ifdef SUBROSA_DG_SINGLE_PRECISION
using Real = float;
#else
using Real = double;
#endif

inline namespace Literals {

consteval Real operator""_r(long double x) { return static_cast<Real>(x); }

}  // namespace Literals

template <std::size_t Capacity = 256>
struct StaticAssertMessage {
  std::array<char, Capacity> data_{};
  std::size_t size_{0};

  [[nodiscard]] consteval std::size_t size() const { return this->size_; }

  [[nodiscard]] consteval const char* data() const { return this->data_.data(); }

  consteval void append(const char ch) {
    if (this->size_ < Capacity) {
      this->data_[this->size_++] = ch;
    }
  }

  consteval void append(const std::string_view text) {
    for (const char ch : text) {
      this->append(ch);
    }
  }

  template <std::integral IntegerType>
    requires(!std::same_as<std::remove_cvref_t<IntegerType>, bool> &&
             !std::same_as<std::remove_cvref_t<IntegerType>, char>)
  consteval void append(const IntegerType value) {
    using UnsignedType = std::make_unsigned_t<IntegerType>;
    UnsignedType magnitude{};
    if constexpr (std::is_signed_v<IntegerType>) {
      if (value < 0) {
        this->append('-');
        magnitude = static_cast<UnsignedType>(0) - static_cast<UnsignedType>(value);
      } else {
        magnitude = static_cast<UnsignedType>(value);
      }
    } else {
      magnitude = value;
    }
    std::array<char, 24> digits{};
    std::size_t count = 0;
    do {
      digits[count++] = static_cast<char>(static_cast<UnsignedType>('0') + (magnitude % static_cast<UnsignedType>(10)));
      magnitude /= static_cast<UnsignedType>(10);
    } while (magnitude > 0);
    while (count > 0) {
      this->append(digits[--count]);
    }
  }
};

template <std::size_t Capacity = 256, typename... Args>
[[nodiscard]] consteval StaticAssertMessage<Capacity> makeStaticAssertMessage(const Args&... args) {
  StaticAssertMessage<Capacity> message{};
  (message.append(args), ...);
  return message;
}

template <std::integral ResultType, std::integral InputType>
[[nodiscard]] constexpr ResultType saturatingCast(const InputType value) noexcept {
#if defined(__cpp_lib_saturation_arithmetic) && __cpp_lib_saturation_arithmetic >= 202603L
  return std::saturating_cast<ResultType>(value);
#elif defined(__cpp_lib_saturation_arithmetic) && __cpp_lib_saturation_arithmetic >= 202311L
  return std::saturate_cast<ResultType>(value);
#else
  if (std::cmp_less(value, std::numeric_limits<ResultType>::min())) {
    return std::numeric_limits<ResultType>::min();
  }
  if (std::cmp_greater(value, std::numeric_limits<ResultType>::max())) {
    return std::numeric_limits<ResultType>::max();
  }
  return static_cast<ResultType>(value);
#endif
}

namespace Math {

template <std::floating_point FloatType>
[[nodiscard]] inline FloatType sqrt(const FloatType value) {
#ifndef __SYCL_DEVICE_ONLY__
  return std::sqrt(value);
#else   // __SYCL_DEVICE_ONLY__
  return sycl::sqrt(value);
#endif  // __SYCL_DEVICE_ONLY__
}

template <std::floating_point FloatType>
[[nodiscard]] inline FloatType exp(const FloatType value) {
#ifndef __SYCL_DEVICE_ONLY__
  return std::exp(value);
#else   // __SYCL_DEVICE_ONLY__
  return sycl::exp(value);
#endif  // __SYCL_DEVICE_ONLY__
}

template <std::floating_point FloatType>
[[nodiscard]] inline FloatType log(const FloatType value) {
#ifndef __SYCL_DEVICE_ONLY__
  return std::log(value);
#else   // __SYCL_DEVICE_ONLY__
  return sycl::log(value);
#endif  // __SYCL_DEVICE_ONLY__
}

template <std::floating_point FloatType>
[[nodiscard]] inline FloatType pow(const FloatType base, const FloatType exponent) {
#ifndef __SYCL_DEVICE_ONLY__
  return std::pow(base, exponent);
#else   // __SYCL_DEVICE_ONLY__
  return sycl::pow(base, exponent);
#endif  // __SYCL_DEVICE_ONLY__
}

}  // namespace Math

}  // namespace SubrosaDG

// NOLINTBEGIN(readability-identifier-naming)

template <std::size_t N, typename F>
constexpr void static_for(F&& f) {
  [&f]<std::size_t... I>(std::integer_sequence<std::size_t, I...>) {
    (f.template operator()<I>(), ...);
  }(std::make_integer_sequence<std::size_t, N>{});
}

template <typename T, std::size_t N>
struct unordered_array : std::array<T, N> {};

template <typename T, std::size_t N>
struct std::hash<unordered_array<T, N>> {
  static std::size_t operator()(const unordered_array<T, N>& arr) {
    unordered_array<T, N> sorted_arr = arr;
    std::ranges::sort(sorted_arr);
    std::size_t hash_value = 0;
    for (const T& element : sorted_arr) {
      hash_value ^= std::hash<T>()(element) + 0x9e3779b9U + (hash_value << 6U) + (hash_value >> 2U);
    }
    return hash_value;
  }
};

template <typename T, std::size_t N>
struct std::equal_to<unordered_array<T, N>> {
  static bool operator()(const unordered_array<T, N>& arr1, const unordered_array<T, N>& arr2) {
    unordered_array<T, N> sorted_arr1 = arr1;
    unordered_array<T, N> sorted_arr2 = arr2;
    std::ranges::sort(sorted_arr1);
    std::ranges::sort(sorted_arr2);
    return sorted_arr1 == sorted_arr2;
  }
};

// NOLINTEND(readability-identifier-naming)

#endif  // SUBROSA_DG_BASIC_DATA_TYPE_CPP_

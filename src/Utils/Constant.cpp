/**
 * @file Constant.cpp
 * @brief The constants head file to define some constants.
 *
 * @author Yufei.Liu, Calm.Liu@outlook.com
 * @date 2023-04-10
 *
 * @version 0.1.0
 * @copyright Copyright (c) 2022 - 2027 by SubrosaDG developers. All rights reserved.
 * SubrosaDG is free software and is distributed under the MIT license.
 */

#ifndef SUBROSA_DG_CONSTANT_CPP_
#define SUBROSA_DG_CONSTANT_CPP_

#include <concepts>
#include <ios>
#include <limits>
#include <numbers>

#ifdef SUBROSA_DG_GPU
#include <sycl/sycl.hpp>
#endif  // SUBROSA_DG_GPU

#include "Utils/BasicDataType.cpp"

namespace SubrosaDG {

inline constexpr Real kPi{std::numbers::pi_v<Real>};

inline constexpr std::streamsize kRealSize{sizeof(Real)};

inline constexpr Real kRealMin{std::numeric_limits<Real>::min()};
inline constexpr Real kRealMax{std::numeric_limits<Real>::max()};
inline constexpr Real kRealTolerance{std::same_as<Real, float> ? 1.0e-5_r : 1.0e-14_r};

inline constexpr Real kBR2StabilizationMultiplier{1.0_r};

inline constexpr Isize kInterfaceMaxNewtonIteration{20};
inline constexpr Real kInterfaceStagnationTolerance{kRealTolerance * 10.0_r};
inline constexpr Real kInterfaceAngularTolerance{std::same_as<Real, float> ? 1.0e-4_r : 1.0e-6_r};

inline constexpr double kAffineGclTolerance{std::same_as<Real, float> ? 1.0e-6 : 1.0e-12};
inline constexpr double kAffineJacobianVariationTolerance{std::same_as<Real, float> ? 1.0e-5 : 1.0e-10};

// Demote tiny non-empty affine buckets into adjacent non-affine buckets when non-affine elements exist so A100 avoids
// low-occupancy launch tail effects.
inline constexpr Isize kMinAffineBucketSize{64};

#ifdef SUBROSA_DG_GPU
#ifdef SUBROSA_DG_DEVELOP
const sycl::device kDevice = sycl::device(sycl::cpu_selector_v);
#else   // SUBROSA_DG_DEVELOP
const sycl::device kDevice = sycl::device(sycl::gpu_selector_v);
#endif  // SUBROSA_DG_DEVELOP

sycl::queue queue(kDevice, sycl::property::queue::in_order{});
#endif  // SUBROSA_DG_GPU

inline namespace Literals {

constexpr Real operator""_deg(long double x) { return static_cast<Real>(x) * kPi / 180.0_r; }

}  // namespace Literals

}  // namespace SubrosaDG

#endif  // SUBROSA_DG_CONSTANT_CPP_

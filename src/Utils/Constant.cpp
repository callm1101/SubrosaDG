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

#include <iosfwd>
#include <limits>
#include <numbers>
#include <sycl/sycl.hpp>

#include "Utils/BasicDataType.cpp"

namespace SubrosaDG {

inline constexpr Real kPi{std::numbers::pi_v<Real>};

inline constexpr std::streamsize kRealSize{sizeof(Real)};

inline constexpr Real kRealMin{std::numeric_limits<Real>::min()};
inline constexpr Real kRealMax{std::numeric_limits<Real>::max()};
inline constexpr Real kRealTolerance{std::numeric_limits<Real>::epsilon() * 100.0_r};

inline constexpr Real kBR2StabilizationMultiplier{1.0_r};

inline constexpr Isize kInterfaceMaxNewtonIteration{20};
inline constexpr Real kInterfaceStagnationTolerance{kRealTolerance * 10.0_r};
inline constexpr Real kInterfaceAngularTolerance{1.0e-6_r};

#if !defined(SUBROSA_DG_GPU) || defined(SUBROSA_DG_DEVELOP)
const sycl::device kDevice = sycl::device(sycl::cpu_selector_v);
#else   // !defined(SUBROSA_DG_GPU) || defined(SUBROSA_DG_DEVELOP)
const sycl::device kDevice = sycl::device(sycl::gpu_selector_v);
#endif  // !defined(SUBROSA_DG_GPU) || defined(SUBROSA_DG_DEVELOP)

sycl::queue queue(kDevice, sycl::property::queue::in_order{});

inline namespace Literals {

constexpr Real operator""_deg(long double x) { return static_cast<Real>(x) * kPi / 180.0_r; }

}  // namespace Literals

}  // namespace SubrosaDG

#endif  // SUBROSA_DG_CONSTANT_CPP_

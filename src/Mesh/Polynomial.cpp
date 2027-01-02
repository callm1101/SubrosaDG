/**
 * @file Polynomial.cpp
 * @brief The header file of SubrosaDG polynomial.
 *
 * @author Yufei.Liu, Calm.Liu@outlook.com
 * @date 2026-04-17
 *
 * @version 0.1.0
 * @copyright Copyright (c) 2022 - 2027 by SubrosaDG developers. All rights reserved.
 * SubrosaDG is free software and is distributed under the MIT license.
 */

#ifndef SUBROSA_DG_POLYNOMIAL_CPP_
#define SUBROSA_DG_POLYNOMIAL_CPP_

#include <array>

#include "Utils/BasicDataType.cpp"

namespace SubrosaDG {

inline Real power(const Real x, const Isize exponent) {
  Real result = 1.0_r;
  for (Isize i = 0; i < exponent; i++) {
    result *= x;
  }
  return result;
}

template <int PolynomialOrder>
struct Bernstein {
  static Real value(const Isize index, const Real coordinate) {
    Real coefficient = 1.0_r;
    for (Isize i = 1; i <= index; i++) {
      coefficient *= static_cast<Real>(PolynomialOrder - i + 1) / static_cast<Real>(i);
    }
    return coefficient * power(coordinate, index) * power(1.0_r - coordinate, PolynomialOrder - index);
  }
};

// 1D Lagrange basis on equispaced reference nodes in [-1, 1].
template <int PolynomialOrder, typename Scalar = Real>
struct Lagrange {
  static constexpr int kNodeNumber{PolynomialOrder + 1};

  static consteval std::array<Scalar, kNodeNumber> getNodes() {
    std::array<Scalar, kNodeNumber> nodes{};
    for (Isize i = 0; i < kNodeNumber; i++) {
      nodes[static_cast<Usize>(i)] = static_cast<Scalar>(-1.0) + static_cast<Scalar>(2.0) * static_cast<Scalar>(i) /
                                                                     static_cast<Scalar>(PolynomialOrder);
    }
    return nodes;
  }

  static consteval std::array<Scalar, kNodeNumber> getWeights() {
    constexpr std::array<Scalar, kNodeNumber> kNodeCoordinates{getNodes()};
    std::array<Scalar, kNodeNumber> weights{};
    for (Isize i = 0; i < kNodeNumber; i++) {
      Scalar denominator = static_cast<Scalar>(1.0);
      for (Isize j = 0; j < kNodeNumber; j++) {
        if (j != i) {
          denominator *= (kNodeCoordinates[static_cast<Usize>(i)] - kNodeCoordinates[static_cast<Usize>(j)]);
        }
      }
      weights[static_cast<Usize>(i)] = static_cast<Scalar>(1.0) / denominator;
    }
    return weights;
  }

  static constexpr std::array<Scalar, kNodeNumber> kNodes{getNodes()};
  static constexpr std::array<Scalar, kNodeNumber> kWeights{getWeights()};

  static void value(const Scalar coordinate, std::array<Scalar, kNodeNumber>& basis_value) {
    for (Isize i = 0; i < kNodeNumber; i++) {
      Scalar product = static_cast<Scalar>(1.0);
      for (Isize j = 0; j < kNodeNumber; j++) {
        if (j != i) {
          product *= (coordinate - kNodes[static_cast<Usize>(j)]);
        }
      }
      basis_value[static_cast<Usize>(i)] = kWeights[static_cast<Usize>(i)] * product;
    }
  }

  // Evaluate both 1D Lagrange basis values and derivatives without division using the product rule.
  static void valueAndDerivative(const Scalar coordinate, std::array<Scalar, kNodeNumber>& basis_value,
                                 std::array<Scalar, kNodeNumber>& basis_derivative) {
    for (Isize i = 0; i < kNodeNumber; i++) {
      Scalar product = static_cast<Scalar>(1.0);
      Scalar derivative_sum = static_cast<Scalar>(0.0);
      for (Isize j = 0; j < kNodeNumber; j++) {
        if (j != i) {
          const Scalar factor = coordinate - kNodes[static_cast<Usize>(j)];
          derivative_sum = derivative_sum * factor + product;
          product *= factor;
        }
      }
      const Scalar weight = kWeights[static_cast<Usize>(i)];
      basis_value[static_cast<Usize>(i)] = weight * product;
      basis_derivative[static_cast<Usize>(i)] = weight * derivative_sum;
    }
  }

  // Select by value comparison so the small 1D basis array stays in registers instead of spilling to local memory.
  [[nodiscard]] static Scalar selectValue(const std::array<Scalar, kNodeNumber>& values, const Isize index) {
    Scalar result = values[0];
#pragma unroll
    for (Isize i = 1; i < kNodeNumber; i++) {
      if (index == i) {
        result = values[static_cast<Usize>(i)];
      }
    }
    return result;
  }
};

}  // namespace SubrosaDG

#endif  // SUBROSA_DG_POLYNOMIAL_CPP_

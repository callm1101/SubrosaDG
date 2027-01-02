/**
 * @file TimeIntegration.cpp
 * @brief The header file of TimeIntegration.
 *
 * @author Yufei.Liu, Calm.Liu@outlook.com
 * @date 2023-11-07
 *
 * @version 0.1.0
 * @copyright Copyright (c) 2022 - 2027 by SubrosaDG developers. All rights reserved.
 * SubrosaDG is free software and is distributed under the MIT license.
 */

#ifndef SUBROSA_DG_TIME_INTEGRATION_CPP_
#define SUBROSA_DG_TIME_INTEGRATION_CPP_

#include <oneapi/tbb.h>

#include <Eigen/Core>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <ios>
#ifdef SUBROSA_DG_GPU
#include <sycl/sycl.hpp>
#endif  // SUBROSA_DG_GPU

#include "Mesh/ReadControl.cpp"
#include "Solver/PhysicalModel.cpp"
#include "Solver/SolveControl.cpp"
#include "Solver/SourceTerm.cpp"
#include "Solver/VariableConvertor.cpp"
#include "Utils/BasicDataType.cpp"
#include "Utils/Concept.cpp"
#include "Utils/Constant.cpp"
#include "Utils/Enum.cpp"
#include "Utils/MassOperator.cpp"
#include "Utils/TensorOperator.cpp"
#ifdef SUBROSA_DG_GPU
#include "Utils/Transformation.cpp"
#endif  // SUBROSA_DG_GPU
#include "Utils/WorkGroup.cpp"

namespace SubrosaDG {

struct TimeIntegrationBase {
  int iteration_start_{0};
  int iteration_end_;
  int iteration_{0};
  Real courant_friedrichs_lewy_number_;
  Real delta_time_{0.0_r};
  Real time_start_{0.0_r};
};

template <typename SimulationControl, TimeIntegrationEnum TimeIntegrationType = SimulationControl::kTimeIntegration>
struct TimeIntegrationData;

template <typename SimulationControl>
struct TimeIntegrationData<SimulationControl, TimeIntegrationEnum::ForwardEuler> : TimeIntegrationBase {
  static constexpr int kStep = 1;
  static constexpr std::array<std::array<Real, 3>, kStep> kStepCoefficients{{{1.0_r, 0.0_r, 1.0_r}}};
  static constexpr std::array<Real, kStep> kButcherCoefficients{0.0_r};
  // Pure inviscid DG + ForwardEuler is linearly unstable for p >= 1; entries are conservative fallback scales.
  static constexpr std::array<Real, 5> kAdvectiveCFLScale{1.0_r / 6.0_r, 0.083476_r, 0.051773_r, 0.035693_r,
                                                          0.026306_r};
  static constexpr Real kViscousRealStabilityRadius = 2.0_r;
};

template <typename SimulationControl>
struct TimeIntegrationData<SimulationControl, TimeIntegrationEnum::HeunRK2> : TimeIntegrationBase {
  static constexpr int kStep = 2;
  static constexpr std::array<std::array<Real, 3>, kStep> kStepCoefficients{
      {{1.0_r, 0.0_r, 1.0_r}, {0.5_r, 0.5_r, 0.5_r}}};
  static constexpr std::array<Real, kStep> kButcherCoefficients{0.0_r, 1.0_r};
  // P1 matches the exact 1D upwind DG limit 1/3; p >= 2 are conservative fallbacks (inviscid RK2 is unstable for p>=2).
  static constexpr std::array<Real, 5> kAdvectiveCFLScale{1.0_r / 3.0_r, 0.166952_r, 0.103547_r, 0.071386_r,
                                                          0.052612_r};
  static constexpr Real kViscousRealStabilityRadius = 2.0_r;
};

template <typename SimulationControl>
struct TimeIntegrationData<SimulationControl, TimeIntegrationEnum::SSPRK3> : TimeIntegrationBase {
  static constexpr int kStep = 3;
  static constexpr std::array<std::array<Real, 3>, kStep> kStepCoefficients{
      {{1.0_r, 0.0_r, 1.0_r},
       {3.0_r / 4.0_r, 1.0_r / 4.0_r, 1.0_r / 4.0_r},
       {1.0_r / 3.0_r, 2.0_r / 3.0_r, 2.0_r / 3.0_r}}};
  static constexpr std::array<Real, kStep> kButcherCoefficients{0.0_r, 1.0_r, 0.5_r};
  // Exact 1D upwind Legendre DG stability limits for P1..P5 under SSPRK3.
  static constexpr std::array<Real, 5> kAdvectiveCFLScale{0.409590_r, 0.209754_r, 0.130094_r, 0.089687_r, 0.066100_r};
  static constexpr Real kViscousRealStabilityRadius = 2.512745_r;
};

template <typename SimulationControl, TimeIntegrationEnum TimeIntegrationType>
struct TimeIntegration : TimeIntegrationData<SimulationControl, TimeIntegrationType> {
  [[nodiscard]] Real getTime(const int iteration) const {
    return this->time_start_ + static_cast<Real>(iteration - this->iteration_start_) * this->delta_time_;
  }

  [[nodiscard]] Real getStageTime(const int rk_step) const {
    return this->time_start_ + (static_cast<Real>(this->iteration_ - this->iteration_start_) +
                                TimeIntegration<SimulationControl>::kButcherCoefficients[static_cast<Usize>(rk_step)]) *
                                   this->delta_time_;
  }

  inline void readTime(Solver<SimulationControl>& solver);

  inline void computeDeltaTime(const Mesh<SimulationControl>& mesh, Solver<SimulationControl>& solver);
};

template <typename SimulationControl, TimeIntegrationEnum TimeIntegrationType>
inline void TimeIntegration<SimulationControl, TimeIntegrationType>::readTime(Solver<SimulationControl>& solver) {
  solver.raw_binary_ss_.seekg(0, std::ios::beg);
  solver.raw_binary_ss_.read(reinterpret_cast<char*>(&this->time_start_), kRealSize);
  if constexpr (SimulationControl::kInitialCondition == InitialConditionEnum::LastStep) {
    solver.raw_binary_ss_.read(reinterpret_cast<char*>(&this->delta_time_), kRealSize);
  }
}

template <typename SimulationControl>
[[nodiscard]] constexpr Real getViscousSpectralRadius(const Real viscous_stabilization_factor) {
  constexpr Usize kOrderIndex = static_cast<Usize>(SimulationControl::kPolynomialOrder - 1);
  if constexpr (SimulationControl::kViscousFlux == ViscousFluxEnum::BR1) {
    // Exact 1D Legendre BR1 diffusion spectral radii for P1..P5 (h = 1, nu = 1).
    constexpr std::array<Real, 5> kBR1SpectralRadius{16.0000_r, 65.3067_r, 176.2805_r, 387.1915_r, 746.7009_r};
    return kBR1SpectralRadius[kOrderIndex];
  } else if constexpr (SimulationControl::kViscousFlux == ViscousFluxEnum::BR2) {
    // 1D Legendre BR2 diffusion spectral radius: exact at eta = 1 and a tight (+0.3% max) upper bound for eta >= 2.
    constexpr std::array<Real, 5> kBR2UnitSpectralRadius{13.3485_r, 60.0000_r, 170.1249_r, 380.2351_r, 738.9049_r};
    constexpr std::array<Real, 5> kBR2SpectralRadiusSlope{24.0_r, 108.0_r, 320.0_r, 750.0_r, 1512.0_r};
    constexpr std::array<Real, 5> kBR2SpectralRadiusIntercept{12.0000_r, 69.8531_r, 220.0000_r, 524.0533_r,
                                                              1059.5918_r};
    return std::max(
        kBR2UnitSpectralRadius[kOrderIndex],
        kBR2SpectralRadiusSlope[kOrderIndex] * viscous_stabilization_factor - kBR2SpectralRadiusIntercept[kOrderIndex]);
  } else {
    return 0.0_r;
  }
}

template <typename VolumeElementTrait, typename SimulationControl>
inline void VolumeElementSolver<VolumeElementTrait, SimulationControl>::computeVolumeElementDeltaTime(
    const Mesh<SimulationControl>& mesh, const Real courant_friedrichs_lewy_number, Real& delta_time) {
  const VolumeElementMesh<VolumeElementTrait>& volume_element_mesh =
      mesh.*Mesh<SimulationControl>::template getVolumeElement<VolumeElementTrait>();
  using TimeIntegrationScheme = TimeIntegrationData<SimulationControl, SimulationControl::kTimeIntegration>;
  constexpr Usize kOrderIndex = static_cast<Usize>(SimulationControl::kPolynomialOrder - 1);
  constexpr Real kInverseAdvectiveCFLScale = 1.0_r / TimeIntegrationScheme::kAdvectiveCFLScale[kOrderIndex];
  [[maybe_unused]] constexpr Real kInverseViscousRealStabilityRadius =
      1.0_r / TimeIntegrationScheme::kViscousRealStabilityRadius;
  [[maybe_unused]] constexpr Real kBaseViscousStabilizationFactor =
      SimulationControl::kViscousFlux == ViscousFluxEnum::BR2
          ? kBR2StabilizationMultiplier * static_cast<Real>(VolumeElementTrait::kAdjacencyNumber)
          : 1.0_r;
  [[maybe_unused]] constexpr Real kBaseViscousOrderFactor =
      getViscousSpectralRadius<SimulationControl>(kBaseViscousStabilizationFactor) * kInverseViscousRealStabilityRadius;
  constexpr bool kUsePerElementBR2StabilizationFactor =
      IsNS<SimulationControl::kEquationModel> && SimulationControl::kViscousFlux == ViscousFluxEnum::BR2 &&
      VolumeElementTrait::kAdjacencyNumber < getMaxVolumeElementAdjacencyNumber<SimulationControl>();
  const Real local_delta_time = tbb::parallel_reduce(
      tbb::blocked_range<Isize>(0, this->number_), kRealMax,
      [&](const tbb::blocked_range<Isize>& range, Real min_delta_time) -> Real {
        for (Isize i = range.begin(); i != range.end(); i++) {
          Real max_advective_frequency = 0.0_r;
          [[maybe_unused]] Real max_viscous_frequency = 0.0_r;
          const bool is_affine =
              SupportsAffineGeometry<VolumeElementTrait> ? volume_element_mesh.isAffineElement(i) : false;
          const Isize non_affine_index =
              (SupportsAffineGeometry<VolumeElementTrait> && !is_affine) ? volume_element_mesh.getNonAffineIndex(i) : i;
          std::array<Eigen::Vector<Real, SimulationControl::kDimension>, SimulationControl::kDimension>
              affine_metric_vectors;
          std::array<Real, SimulationControl::kDimension> affine_metric_norms{};
          [[maybe_unused]] Real affine_metric_squared_norm_sum = 0.0_r;
          if constexpr (SupportsAffineGeometry<VolumeElementTrait>) {
            if (is_affine) {
              const Isize affine_index = volume_element_mesh.getAffineIndex(i);
              const Real inverse_jacobian_determinant =
                  volume_element_mesh.affine_inverse_jacobian_determinant_(affine_index);
              const Eigen::Matrix<Real, SimulationControl::kDimension, SimulationControl::kDimension>& affine_cofactor =
                  volume_element_mesh.affine_jacobian_cofactor_(affine_index);
              for (Isize m = 0; m < SimulationControl::kDimension; m++) {
                // Constant metric column is C_E.col(m) = det(J_E) * grad_x(xi_m); normalize by det(J_E) * l_ref,m.
                affine_metric_vectors[static_cast<Usize>(m)] =
                    (inverse_jacobian_determinant / VolumeElementTrait::kReferenceAxisLength[static_cast<Usize>(m)]) *
                    affine_cofactor.col(m);
                const Real metric_squared_norm = affine_metric_vectors[static_cast<Usize>(m)].squaredNorm();
                affine_metric_norms[static_cast<Usize>(m)] = std::sqrt(metric_squared_norm);
                if constexpr (IsNS<SimulationControl::kEquationModel>) {
                  affine_metric_squared_norm_sum += metric_squared_norm;
                }
              }
            }
          }
          Eigen::Vector<Real, SimulationControl::kConservedVariableNumber> quadrature_node_conserved_variable;
          Eigen::Vector<Real, SimulationControl::kComputationalVariableNumber> quadrature_node_computational_variable;
          Eigen::Vector<Real, SimulationControl::kDimension> quadrature_node_rotation_velocity;
          for (Isize j = 0; j < VolumeElementTrait::kQuadratureNumber; j++) {
            VolumeElementVariable<VolumeElementTrait, SimulationControl>::getRotationVelocity(
                volume_element_mesh, *this, quadrature_node_rotation_velocity, i, j);
            VolumeElementVariable<VolumeElementTrait, SimulationControl>::get(volume_element_mesh, *this,
                                                                              quadrature_node_conserved_variable, i, j);
            Variable<SimulationControl>::convertComputationalFromConserved(quadrature_node_conserved_variable,
                                                                           quadrature_node_computational_variable);
            const Real sound_speed =
                PhysicalModel<SimulationControl, PhysicalModelData>::computeSoundSpeedFromDensityPressure(
                    Variable<SimulationControl>::template getScalar<ComputationalVariableEnum::Density>(
                        quadrature_node_computational_variable),
                    Variable<SimulationControl>::template getScalar<ComputationalVariableEnum::Pressure>(
                        quadrature_node_computational_variable));
            const Eigen::Vector<Real, SimulationControl::kDimension> relative_velocity =
                Variable<SimulationControl>::template getVector<ComputationalVariableEnum::Velocity>(
                    quadrature_node_computational_variable) -
                quadrature_node_rotation_velocity;
            Real advective_frequency = 0.0_r;
            [[maybe_unused]] Real metric_squared_norm_sum = 0.0_r;
            if (is_affine) {
              for (Isize m = 0; m < SimulationControl::kDimension; m++) {
                advective_frequency += std::abs(relative_velocity.dot(affine_metric_vectors[static_cast<Usize>(m)])) +
                                       sound_speed * affine_metric_norms[static_cast<Usize>(m)];
              }
              if constexpr (IsNS<SimulationControl::kEquationModel>) {
                metric_squared_norm_sum = affine_metric_squared_norm_sum;
              }
            } else {
              const Real inverse_jacobian_determinant_multiply_weight =
                  1.0_r / volume_element_mesh.jacobian_determinant_multiply_weight_(non_affine_index)(j);
              for (Isize m = 0; m < SimulationControl::kDimension; m++) {
                // Stored metric column is det(J)_q * w_q * grad_x(xi_m); normalize by det(J)_q * w_q * l_ref,m.
                const Eigen::Vector<Real, SimulationControl::kDimension> metric_vector =
                    (inverse_jacobian_determinant_multiply_weight /
                     VolumeElementTrait::kReferenceAxisLength[static_cast<Usize>(m)]) *
                    volume_element_mesh.jacobian_transpose_inverse_multiply_determinant_and_weight_(non_affine_index)
                        .col(j * SimulationControl::kDimension + m);
                const Real metric_squared_norm = metric_vector.squaredNorm();
                advective_frequency +=
                    std::abs(relative_velocity.dot(metric_vector)) + sound_speed * std::sqrt(metric_squared_norm);
                if constexpr (IsNS<SimulationControl::kEquationModel>) {
                  metric_squared_norm_sum += metric_squared_norm;
                }
              }
            }
            max_advective_frequency = std::max(max_advective_frequency, advective_frequency);
            if constexpr (IsNS<SimulationControl::kEquationModel>) {
              const Real density = Variable<SimulationControl>::template getScalar<ComputationalVariableEnum::Density>(
                  quadrature_node_computational_variable);
              const Real temperature =
                  PhysicalModel<SimulationControl, PhysicalModelData>::computeTemperatureFromInternalEnergy(
                      Variable<SimulationControl>::template getScalar<ComputationalVariableEnum::InternalEnergy>(
                          quadrature_node_computational_variable));
              const Real momentum_diffusivity =
                  4.0_r / 3.0_r *
                  PhysicalModel<SimulationControl, PhysicalModelData>::computeDynamicViscosity(temperature) / density;
              // The energy variable uses e = c_v*T, so its thermal diffusion scale is kappa/(rho*c_v).
              const Real thermal_diffusivity =
                  PhysicalModel<SimulationControl, PhysicalModelData>::computeThermalConductivity(temperature) /
                  (density * ThermodynamicModel<PhysicalModelData,
                                                SimulationControl::kThermodynamicModel>::kSpecificHeatConstantVolume);
              const Real diffusivity = std::max(momentum_diffusivity, thermal_diffusivity);
              max_viscous_frequency = std::max(max_viscous_frequency, diffusivity * metric_squared_norm_sum);
            }
          }
          // Calibrated 1D RK-DG advective and BR1/BR2 viscous spectral radii with L1 coupling (upwind and BR2 share
          // negative-real checkerboard modes).
          Real inverse_delta_time = kInverseAdvectiveCFLScale * max_advective_frequency;
          if constexpr (IsNS<SimulationControl::kEquationModel>) {
            Real viscous_order_factor = kBaseViscousOrderFactor;
            if constexpr (kUsePerElementBR2StabilizationFactor) {
              const Real element_stabilization_factor =
                  kBR2StabilizationMultiplier *
                  static_cast<Real>(volume_element_mesh.br2_face_multiplier_(i).maxCoeff());
              viscous_order_factor = getViscousSpectralRadius<SimulationControl>(element_stabilization_factor) *
                                     kInverseViscousRealStabilityRadius;
            }
            inverse_delta_time += viscous_order_factor * max_viscous_frequency;
          }
          min_delta_time = std::min(min_delta_time, courant_friedrichs_lewy_number / inverse_delta_time);
        }
        return min_delta_time;
      },
      [](const Real a, const Real b) -> Real { return std::min(a, b); });
  delta_time = std::min(delta_time, local_delta_time);
}

template <typename SimulationControl, TimeIntegrationEnum TimeIntegrationType>
inline void TimeIntegration<SimulationControl, TimeIntegrationType>::computeDeltaTime(
    const Mesh<SimulationControl>& mesh, Solver<SimulationControl>& solver) {
  this->delta_time_ = kRealMax;
  template for ([[maybe_unused]] const auto element_tag : ActiveVolumeElementTuple<SimulationControl>{}) {
    using VolumeElementTrait = decltype(element_tag)::type;
    VolumeElementSolver<VolumeElementTrait, SimulationControl>& volume_element_solver =
        solver.*Solver<SimulationControl>::template getVolumeElement<VolumeElementTrait>();
    volume_element_solver.computeVolumeElementDeltaTime(mesh, this->courant_friedrichs_lewy_number_, this->delta_time_);
  }
}

template <typename VolumeElementTrait, typename SimulationControl>
inline void VolumeElementSolver<VolumeElementTrait, SimulationControl>::copyVolumeElementBasisFunctionCoefficient() {
  tbb::parallel_for(tbb::blocked_range<Isize>(0, this->number_), [&](const tbb::blocked_range<Isize>& range) -> void {
    for (Isize i = range.begin(); i != range.end(); i++) {
      this->variable_basis_function_coefficient_last_(i).noalias() = this->variable_basis_function_coefficient_(i);
    }
  });
}

template <typename SimulationControl>
inline void Solver<SimulationControl>::copyBasisFunctionCoefficient() {
  template for ([[maybe_unused]] const auto element_tag : ActiveVolumeElementTuple<SimulationControl>{}) {
    using VolumeElementTrait = decltype(element_tag)::type;
    VolumeElementSolver<VolumeElementTrait, SimulationControl>& volume_element_solver =
        this->*getVolumeElement<VolumeElementTrait>();
    volume_element_solver.copyVolumeElementBasisFunctionCoefficient();
  }
}

#ifdef SUBROSA_DG_GPU
template <typename VolumeElementTrait, typename SimulationControl>
inline void
VolumeElementSolverDevice<VolumeElementTrait, SimulationControl>::copyVolumeElementBasisFunctionCoefficient() {
  queue.memcpy(this->variable_basis_function_coefficient_last_.data(),
               this->variable_basis_function_coefficient_.data(),
               this->variable_basis_function_coefficient_.byteSize());
}

template <typename SimulationControl>
inline void SolverDevice<SimulationControl>::copyBasisFunctionCoefficient() {
  template for ([[maybe_unused]] const auto element_tag : ActiveVolumeElementTuple<SimulationControl>{}) {
    using VolumeElementTrait = decltype(element_tag)::type;
    VolumeElementSolverDevice<VolumeElementTrait, SimulationControl>& volume_element_solver =
        this->*getVolumeElement<VolumeElementTrait>();
    volume_element_solver.copyVolumeElementBasisFunctionCoefficient();
  }
}
#endif  // SUBROSA_DG_GPU

template <typename VolumeElementTrait, typename SimulationControl>
inline void VolumeElementSolver<VolumeElementTrait, SimulationControl>::subtractAdjacencyQuadratureProjection(
    const VolumeElementMesh<VolumeElementTrait>& volume_element_mesh,
    const Eigen::Matrix<Real, SimulationControl::kConservedVariableNumber,
                        VolumeElementTrait::kAllAdjacencyQuadratureNumber>& adjacency_quadrature,
    Eigen::Matrix<Real, SimulationControl::kConservedVariableNumber, VolumeElementTrait::kBasisFunctionNumber>&
        residual) {
  static_for<VolumeElementTrait::kAdjacencyNumber>([&]<Usize I> {
    const Eigen::Map<const Eigen::Matrix<Real, VolumeElementTrait::kPerAdjacencyQuadratureNumber[I],
                                         VolumeElementTrait::kPerAdjacencyNodeNumber[I]>>
        nodal_adjacency_basis_function(volume_element_mesh.nodal_adjacency_basis_function_.data() +
                                       VolumeElementTrait::kAdjacencyBasisValueSequence[I]);
    Eigen::Matrix<Real, SimulationControl::kConservedVariableNumber, VolumeElementTrait::kPerAdjacencyNodeNumber[I]>
        projection;
    projection.noalias() =
        adjacency_quadrature(Eigen::placeholders::all,
                             Eigen::seqN(Eigen::fix<VolumeElementTrait::kAdjacencyQuadratureSequence[I]>,
                                         Eigen::fix<VolumeElementTrait::kPerAdjacencyQuadratureNumber[I]>)) *
        nodal_adjacency_basis_function;
    for (Isize a = 0; a < VolumeElementTrait::kPerAdjacencyNodeNumber[I]; a++) {
      const Isize n = VolumeElementTrait::kPerAdjacencyNodeIndex[static_cast<Usize>(
          VolumeElementTrait::kAdjacencyNodeSequence[I] + a)];
      residual.col(n) -= projection.col(a);
    }
  });
}

template <typename VolumeElementTrait, typename SimulationControl>
template <int Rows>
inline void VolumeElementSolver<VolumeElementTrait, SimulationControl>::applyVolumeElementMassInverse(
    const VolumeElementMesh<VolumeElementTrait>& volume_element_mesh, const Isize element_index,
    const Eigen::Matrix<Real, Rows, VolumeElementTrait::kBasisFunctionNumber>& rhs,
    Eigen::Matrix<Real, Rows, VolumeElementTrait::kBasisFunctionNumber>& solution) {
  if constexpr (SupportsAffineGeometry<VolumeElementTrait>) {
    if (volume_element_mesh.isAffineElement(element_index)) {
      if constexpr (IsTensorProductElement<VolumeElementTrait>) {
        MassOperator<VolumeElementTrait>::applyAffineMassInverseFromGmsh(
            rhs, volume_element_mesh.mass_matrix_inverse_1d_,
            volume_element_mesh.affine_inverse_jacobian_determinant_(volume_element_mesh.getAffineIndex(element_index)),
            solution);
      } else if constexpr (IsSemiTensorProductElement<VolumeElementTrait>) {
        MassOperator<VolumeElementTrait>::applyAffineMassInverseFromGmsh(
            rhs, volume_element_mesh.mass_matrix_inverse_1d_, volume_element_mesh.mass_matrix_inverse_tri_,
            volume_element_mesh.affine_inverse_jacobian_determinant_(volume_element_mesh.getAffineIndex(element_index)),
            solution);
      } else if constexpr (IsSimplexElement<VolumeElementTrait>) {
        MassOperator<VolumeElementTrait>::applyAffineMassInverse(
            rhs, volume_element_mesh.reference_mass_matrix_inverse_,
            volume_element_mesh.affine_inverse_jacobian_determinant_(volume_element_mesh.getAffineIndex(element_index)),
            solution);
      } else {
        static_assert(false, "Unsupported affine-capable volume element.");
      }
      return;
    }
  }
  if constexpr (UsesRecursiveWoodburyMassInverse<VolumeElementTrait>) {
    MassOperator<VolumeElementTrait>::applyRecursiveWoodburyFromGmsh(
        volume_element_mesh.recursive_woodbury_factor_(volume_element_mesh.getNonAffineIndex(element_index)),
        volume_element_mesh.recursive_woodbury_transform_1d_, rhs, solution);
  } else {
    const Isize non_affine_index = SupportsAffineGeometry<VolumeElementTrait>
                                       ? volume_element_mesh.getNonAffineIndex(element_index)
                                       : element_index;
    solution.noalias() = rhs * volume_element_mesh.local_mass_matrix_inverse_(non_affine_index);
  }
}

template <typename VolumeElementTrait, typename SimulationControl>
inline void VolumeElementSolver<VolumeElementTrait, SimulationControl>::updateVolumeElementBasisFunctionCoefficient(
    const VolumeElementMesh<VolumeElementTrait>& volume_element_mesh,
    const TimeIntegration<SimulationControl>& time_integration, const int rk_step,
    [[maybe_unused]] const bool store_residual) {
  const Real coeff_last = TimeIntegration<SimulationControl>::kStepCoefficients[static_cast<Usize>(rk_step)][0];
  const Real coeff_current = TimeIntegration<SimulationControl>::kStepCoefficients[static_cast<Usize>(rk_step)][1];
  const Real coeff_rhs_dt = TimeIntegration<SimulationControl>::kStepCoefficients[static_cast<Usize>(rk_step)][2] *
                            time_integration.delta_time_;
  tbb::parallel_for(tbb::blocked_range<Isize>(0, this->number_), [&](const tbb::blocked_range<Isize>& range) -> void {
    for (Isize i = range.begin(); i != range.end(); i++) {
      Eigen::Matrix<Real, SimulationControl::kConservedVariableNumber, VolumeElementTrait::kBasisFunctionNumber>&
          variable_residual = this->variable_residual_(i);
      VolumeElementSolver::subtractAdjacencyQuadratureProjection(
          volume_element_mesh, this->variable_adjacency_quadrature_(i), variable_residual);
      Eigen::Matrix<Real, SimulationControl::kConservedVariableNumber, VolumeElementTrait::kBasisFunctionNumber>
          time_derivative;
      VolumeElementSolver::applyVolumeElementMassInverse(volume_element_mesh, i, variable_residual, time_derivative);
      this->variable_basis_function_coefficient_(i) *= coeff_current;
      this->variable_basis_function_coefficient_(i).noalias() +=
          coeff_last * this->variable_basis_function_coefficient_last_(i) + coeff_rhs_dt * time_derivative;
    }
  });
}

template <typename SimulationControl>
inline void Solver<SimulationControl>::updateBasisFunctionCoefficient(
    const Mesh<SimulationControl>& mesh, const TimeIntegration<SimulationControl>& time_integration, const int rk_step,
    const bool store_residual) {
  template for ([[maybe_unused]] const auto element_tag : ActiveVolumeElementTuple<SimulationControl>{}) {
    using VolumeElementTrait = decltype(element_tag)::type;
    VolumeElementSolver<VolumeElementTrait, SimulationControl>& volume_element_solver =
        this->*getVolumeElement<VolumeElementTrait>();
    const VolumeElementMesh<VolumeElementTrait>& volume_element_mesh =
        mesh.*Mesh<SimulationControl>::template getVolumeElement<VolumeElementTrait>();
    volume_element_solver.updateVolumeElementBasisFunctionCoefficient(volume_element_mesh, time_integration, rk_step,
                                                                      store_residual);
  }
}

#ifdef SUBROSA_DG_GPU
template <typename VolumeElementTrait, typename SimulationControl>
template <bool StageFace, bool ToTensorLex, int BatchSize, int ElementBlock, int ThreadPerElement>
[[gnu::always_inline]] inline void
VolumeElementSolverDevice<VolumeElementTrait, SimulationControl>::subtractAdjacencyQuadratureProjectionFromShared(
    const Device::ElementWorkItem<ElementBlock, ThreadPerElement>& work_item,
    [[maybe_unused]] const ElementBucketRange bucket,
    const Device::DenseVectorView<const Real, VolumeElementTrait::kAllAdjacencyBasisValueNumber>
        nodal_adjacency_basis_function,
    const Device::FaceContiguousArrayView<const Real, VolumeElementTrait, SimulationControl::kConservedVariableNumber>
        adjacency_quadrature_array,
    [[maybe_unused]] const Device::SharedFaceStaging<
        Real, ElementBlock,
        SimulationControl::kConservedVariableNumber * VolumeElementTrait::kMaxAdjacencyQuadratureNumber>& shared_face,
    Device::SharedMatrix<Real, BatchSize, VolumeElementTrait::kBasisFunctionNumber, ElementBlock>& shared_residual,
    const Isize component_offset) {
  static_assert(!StageFace || BatchSize == SimulationControl::kConservedVariableNumber,
                "StageFace requires full conserved-variable batch.");
#pragma clang loop unroll(disable)
  for (Usize face = 0; face < VolumeElementTrait::kAdjacencyNumber; face++) {
    const Isize face_index = static_cast<Isize>(face);
    const Isize quadrature_number = VolumeElementTrait::kPerAdjacencyQuadratureNumber[face];
    const Isize basis_start = VolumeElementTrait::kAdjacencyBasisValueSequence[face];
    const Isize node_start = VolumeElementTrait::kAdjacencyNodeSequence[face];
    const Isize node_number = VolumeElementTrait::kPerAdjacencyNodeNumber[face];
    if constexpr (StageFace) {
      shared_face.load(work_item, bucket, adjacency_quadrature_array, face_index, quadrature_number, 0);
      work_item.barrier();
    }
    if (work_item.isValid()) {
      const Isize total_entries = BatchSize * node_number;
      for (Isize entry = work_item.local_thread_; entry < total_entries; entry += ThreadPerElement) {
        const Isize local_component = entry / node_number;
        const Isize face_node = entry % node_number;
        const Isize target_basis_index = [&]() -> Isize {
          if constexpr (ToTensorLex) {
            return VolumeElementTrait::kFaceNodeToTensorNodeIndex[static_cast<Usize>(node_start + face_node)];
          } else {
            return VolumeElementTrait::kPerAdjacencyNodeIndex[static_cast<Usize>(node_start + face_node)];
          }
        }();
        const Isize value_start = basis_start + face_node * quadrature_number;
        Real face_sum = 0.0_r;
        if constexpr (StageFace) {
          const Usize row_base = shared_face.elementOffset(work_item.local_element_) +
                                 static_cast<Usize>(local_component * quadrature_number);
#pragma clang loop unroll_count(4)
          for (Isize quadrature_index = 0; quadrature_index < quadrature_number; quadrature_index++) {
            face_sum += shared_face.buffer_[row_base + static_cast<Usize>(quadrature_index)] *
                        nodal_adjacency_basis_function(value_start + quadrature_index);
          }
        } else {
          const Device::FaceMatrixView<const Real, SimulationControl::kConservedVariableNumber> face_quadrature =
              adjacency_quadrature_array.face(work_item.element_index_, face_index);
#pragma clang loop unroll_count(4)
          for (Isize quadrature_index = 0; quadrature_index < quadrature_number; quadrature_index++) {
            face_sum += face_quadrature(component_offset + local_component, quadrature_index) *
                        nodal_adjacency_basis_function(value_start + quadrature_index);
          }
        }
        shared_residual(local_component, target_basis_index) -= face_sum;
      }
    }
    work_item.barrier();
  }
}

template <typename VolumeElementTrait, typename SimulationControl>
template <bool StoreResidual>
inline void VolumeElementSolverDevice<VolumeElementTrait, SimulationControl>::
    updateAffineFactorizedVolumeElementBasisFunctionCoefficient(
        const VolumeElementMeshDevice<VolumeElementTrait>& volume_element_mesh,
        const TimeIntegration<SimulationControl>& time_integration, const int rk_step, const ElementBucketRange bucket)
  requires IsFactorizedElement<VolumeElementTrait>
{
  using Plan = AffineFactorizedMassUpdatePlan<VolumeElementTrait, SimulationControl::kConservedVariableNumber>;
  using WorkGroup = Plan::WorkGroup;
  using SharedBatch = Plan::SharedBatch;
  using SharedFace = Plan::SharedFace;
  const Real coeff_last = TimeIntegration<SimulationControl>::kStepCoefficients[static_cast<Usize>(rk_step)][0];
  const Real coeff_current = TimeIntegration<SimulationControl>::kStepCoefficients[static_cast<Usize>(rk_step)][1];
  const Real coeff_rhs_dt = TimeIntegration<SimulationControl>::kStepCoefficients[static_cast<Usize>(rk_step)][2] *
                            time_integration.delta_time_;
  const Device::DenseVectorView<const Real, VolumeElementTrait::kAllAdjacencyBasisValueNumber>
      nodal_adjacency_basis_function = volume_element_mesh.nodal_adjacency_basis_function_.view();
  const AffineMassInverseDeviceView<VolumeElementTrait> mass_inverse_view =
      [&]() -> AffineMassInverseDeviceView<VolumeElementTrait> {
    if constexpr (IsTensorProductElement<VolumeElementTrait>) {
      return {.mass_matrix_inverse_1d_ = volume_element_mesh.mass_matrix_inverse_1d_.view()};
    } else {
      return {.mass_matrix_inverse_1d_ = volume_element_mesh.mass_matrix_inverse_1d_.view(),
              .mass_matrix_inverse_tri_ = volume_element_mesh.mass_matrix_inverse_tri_.view()};
    }
  }();
  const Device::ArrayView<const Real> affine_inverse_jacobian_determinant_array =
      volume_element_mesh.affine_inverse_jacobian_determinant_.view();
  const Device::ArrayView<Real, SimulationControl::kConservedVariableNumber, VolumeElementTrait::kBasisFunctionNumber>
      variable_residual_array = this->variable_residual_.view();
  const Device::FaceContiguousArrayView<const Real, VolumeElementTrait, SimulationControl::kConservedVariableNumber>
      variable_adjacency_quadrature_array = this->variable_adjacency_quadrature_.view();
  const Device::ArrayView<Real, SimulationControl::kConservedVariableNumber, VolumeElementTrait::kBasisFunctionNumber>
      variable_basis_function_coefficient_array = this->variable_basis_function_coefficient_.view();
  const Device::ArrayView<const Real, SimulationControl::kConservedVariableNumber,
                          VolumeElementTrait::kBasisFunctionNumber>
      variable_basis_function_coefficient_last_array = this->variable_basis_function_coefficient_last_.view();
  queue.submit([&](sycl::handler& cgh) -> void {
    sycl::local_accessor<Real, 1> shared_buffer{sycl::range<1>{Plan::kSharedBufferSize}, cgh};
    // Omit reqd_work_group_size here so ptxas does not force 32-reg throttling and spill on sm_80.
    cgh.parallel_for(WorkGroup::getNdRange(bucket.count_), [=] [[gnu::always_inline]] (sycl::nd_item<1> index) -> void {
      const typename WorkGroup::WorkItem work_item{index, bucket};
      mass_inverse_view.loadToShared(work_item, shared_buffer);
      SharedBatch buffer_a{shared_buffer, work_item.local_element_, Plan::kBufferAOffset};
      SharedBatch buffer_b{shared_buffer, work_item.local_element_, Plan::kBufferBOffset};
      const SharedFace shared_face{shared_buffer, Plan::kStageFace ? Plan::kFaceOffset : Usize{0}};
      const Real inverse_jacobian_determinant =
          work_item.isValid() ? affine_inverse_jacobian_determinant_array(work_item.bucketIndex(bucket)) : 0.0_r;
      for (Isize component_base = 0; component_base < SimulationControl::kConservedVariableNumber;
           component_base += Plan::kBatchSize) {
        if (work_item.isValid()) {
          const Device::MatrixView<const Real, SimulationControl::kConservedVariableNumber,
                                   VolumeElementTrait::kBasisFunctionNumber>
              variable_residual = variable_residual_array.view(work_item.element_index_);
          for (Isize factorized_node = work_item.local_thread_;
               factorized_node < VolumeElementTrait::kBasisFunctionNumber;
               factorized_node += WorkGroup::kThreadPerElement) {
            const Isize gmsh_node = VolumeElementTrait::kTensorToGmshNodeIndex[static_cast<Usize>(factorized_node)];
#pragma unroll
            for (Isize local_component = 0; local_component < Plan::kBatchSize; local_component++) {
              buffer_a(local_component, factorized_node) =
                  variable_residual(component_base + local_component, gmsh_node);
            }
          }
        }
        work_item.barrier();
        VolumeElementSolverDevice::template subtractAdjacencyQuadratureProjectionFromShared<Plan::kStageFace, true>(
            work_item, bucket, nodal_adjacency_basis_function, variable_adjacency_quadrature_array, shared_face,
            buffer_a, component_base);
        if constexpr (StoreResidual) {
          if (work_item.isValid()) {
            const Device::MatrixView<Real, SimulationControl::kConservedVariableNumber,
                                     VolumeElementTrait::kBasisFunctionNumber>
                variable_residual = variable_residual_array.view(work_item.element_index_);
            for (Isize factorized_node = work_item.local_thread_;
                 factorized_node < VolumeElementTrait::kBasisFunctionNumber;
                 factorized_node += WorkGroup::kThreadPerElement) {
              const Isize gmsh_node = VolumeElementTrait::kTensorToGmshNodeIndex[static_cast<Usize>(factorized_node)];
#pragma unroll
              for (Isize local_component = 0; local_component < Plan::kBatchSize; local_component++) {
                variable_residual(component_base + local_component, gmsh_node) =
                    buffer_a(local_component, factorized_node);
              }
            }
          }
        }
        const SharedBatch solution_shared =
            MassOperatorDevice<VolumeElementTrait>::template applyAffineMassInverseInShared<Plan::kBatchSize>(
                work_item, inverse_jacobian_determinant, shared_buffer, buffer_a, buffer_b);
        if (work_item.isValid()) {
          const Device::MatrixView<Real, SimulationControl::kConservedVariableNumber,
                                   VolumeElementTrait::kBasisFunctionNumber>
              variable_basis_function_coefficient =
                  variable_basis_function_coefficient_array.view(work_item.element_index_);
          const Device::MatrixView<const Real, SimulationControl::kConservedVariableNumber,
                                   VolumeElementTrait::kBasisFunctionNumber>
              variable_basis_function_coefficient_last =
                  variable_basis_function_coefficient_last_array.view(work_item.element_index_);
          for (Isize factorized_node = work_item.local_thread_;
               factorized_node < VolumeElementTrait::kBasisFunctionNumber;
               factorized_node += WorkGroup::kThreadPerElement) {
            const Isize gmsh_node = VolumeElementTrait::kTensorToGmshNodeIndex[static_cast<Usize>(factorized_node)];
#pragma unroll
            for (Isize local_component = 0; local_component < Plan::kBatchSize; local_component++) {
              const Isize component = component_base + local_component;
              Real updated = variable_basis_function_coefficient(component, gmsh_node) * coeff_current;
              updated += coeff_last * variable_basis_function_coefficient_last(component, gmsh_node);
              updated += coeff_rhs_dt * solution_shared(local_component, factorized_node);
              variable_basis_function_coefficient(component, gmsh_node) = updated;
            }
          }
        }
        if constexpr (Plan::kBatchSize < SimulationControl::kConservedVariableNumber) {
          if (component_base + Plan::kBatchSize < SimulationControl::kConservedVariableNumber) {
            work_item.barrier();
          }
        }
      }
    });
  });
}

template <typename VolumeElementTrait, typename SimulationControl>
template <bool StoreResidual>
inline void VolumeElementSolverDevice<VolumeElementTrait, SimulationControl>::
    updateRecursiveWoodburyVolumeElementBasisFunctionCoefficient(
        const VolumeElementMeshDevice<VolumeElementTrait>& volume_element_mesh,
        const TimeIntegration<SimulationControl>& time_integration, const int rk_step, const ElementBucketRange bucket)
  requires UsesRecursiveWoodburyMassInverse<VolumeElementTrait>
{
  using Layout = RecursiveWoodburyLayout<VolumeElementTrait>;
  using Plan = RecursiveWoodburyUpdatePlan<VolumeElementTrait, SimulationControl::kConservedVariableNumber>;
  using Workspace = RecursiveWoodburyWorkspace<VolumeElementTrait, Plan>;
  using WorkGroup = Plan::WorkGroup;
  using SharedFace = Plan::SharedFace;
  const Real coeff_last = TimeIntegration<SimulationControl>::kStepCoefficients[static_cast<Usize>(rk_step)][0];
  const Real coeff_current = TimeIntegration<SimulationControl>::kStepCoefficients[static_cast<Usize>(rk_step)][1];
  const Real coeff_rhs_dt = TimeIntegration<SimulationControl>::kStepCoefficients[static_cast<Usize>(rk_step)][2] *
                            time_integration.delta_time_;
  const Device::DenseVectorView<const Real, VolumeElementTrait::kAllAdjacencyBasisValueNumber>
      nodal_adjacency_basis_function = volume_element_mesh.nodal_adjacency_basis_function_.view();
  const Device::DenseMatrixView<const Real, VolumeElementTrait::kNodeNumber1d, VolumeElementTrait::kNodeNumber1d>
      transform_1d = volume_element_mesh.recursive_woodbury_transform_1d_.view();
  const Device::ArrayView<const Real, Layout::kBaseScalars> recursive_woodbury_factor_array =
      volume_element_mesh.recursive_woodbury_factor_.view();
  const Device::ArrayView<Real, SimulationControl::kConservedVariableNumber, VolumeElementTrait::kBasisFunctionNumber>
      variable_residual_array = this->variable_residual_.view();
  const Device::FaceContiguousArrayView<const Real, VolumeElementTrait, SimulationControl::kConservedVariableNumber>
      variable_adjacency_quadrature_array = this->variable_adjacency_quadrature_.view();
  const Device::ArrayView<Real, SimulationControl::kConservedVariableNumber, VolumeElementTrait::kBasisFunctionNumber>
      variable_basis_function_coefficient_array = this->variable_basis_function_coefficient_.view();
  const Device::ArrayView<const Real, SimulationControl::kConservedVariableNumber,
                          VolumeElementTrait::kBasisFunctionNumber>
      variable_basis_function_coefficient_last_array = this->variable_basis_function_coefficient_last_.view();
  queue.submit([&](sycl::handler& cgh) -> void {
    sycl::local_accessor<Real, 1> shared_buffer{sycl::range<1>{Plan::kSharedBufferSize}, cgh};
    cgh.parallel_for(
        WorkGroup::getNdRange(bucket.count_),
        [=] [[gnu::always_inline]] (sycl::nd_item<1> index) [[sycl::reqd_work_group_size(
            WorkGroup::kWorkGroupSize)]] [[sycl::reqd_sub_group_size(32)]] -> void {
          const typename WorkGroup::WorkItem work_item{index, bucket};
          const Workspace workspace{shared_buffer, work_item.local_element_};
          [[maybe_unused]] const SharedFace shared_face{shared_buffer, Plan::kStageFace ? Plan::kFaceOffset : Usize{0}};
          MassOperatorDevice<VolumeElementTrait>::loadRecursiveWoodburySharedTail(
              work_item, bucket, recursive_woodbury_factor_array, workspace);
          workspace.transform1d().load(work_item, transform_1d);
          auto load_residual_into = [&] [[gnu::always_inline]] (auto&& get_target_slice, const Isize component_offset,
                                                                const Isize component_count) -> void {
            constexpr Isize kTotalNodes = WorkGroup::kElementBlock * VolumeElementTrait::kBasisFunctionNumber;
            for (Isize index_flat = work_item.local_id_; index_flat < kTotalNodes;
                 index_flat += WorkGroup::kWorkGroupSize) {
              const Isize local_element = index_flat % WorkGroup::kElementBlock;
              const Isize tensor_node = index_flat / WorkGroup::kElementBlock;
              const Isize element_in_bucket = work_item.group_element_base_ + local_element;
              if (element_in_bucket < bucket.count_) {
                const Isize gmsh_node = VolumeElementTrait::kTensorToGmshNodeIndex[static_cast<Usize>(tensor_node)];
                const Device::MatrixView<const Real, SimulationControl::kConservedVariableNumber,
                                         VolumeElementTrait::kBasisFunctionNumber>
                    variable_residual = variable_residual_array.view(bucket.global_offset_ + element_in_bucket);
                auto target_slice = get_target_slice(local_element);
                for (Isize local_component = 0; local_component < component_count; local_component++) {
                  target_slice(local_component, tensor_node) =
                      variable_residual(component_offset + local_component, gmsh_node);
                }
              }
            }
          };
          auto subtract_faces_into = [&] [[gnu::always_inline]] (auto&& get_target_slice, const Isize component_offset,
                                                                 const Isize component_count) -> void {
#pragma clang loop unroll(disable)
            for (Usize face = 0; face < VolumeElementTrait::kAdjacencyNumber; face++) {
              const Isize face_index = static_cast<Isize>(face);
              const Isize quadrature_number = VolumeElementTrait::kPerAdjacencyQuadratureNumber[face];
              const Isize basis_start = VolumeElementTrait::kAdjacencyBasisValueSequence[face];
              const Isize node_start = VolumeElementTrait::kAdjacencyNodeSequence[face];
              const Isize node_number = VolumeElementTrait::kPerAdjacencyNodeNumber[face];
              if constexpr (Plan::kStageFace) {
                shared_face.load(work_item, bucket, variable_adjacency_quadrature_array, face_index, quadrature_number,
                                 0);
                work_item.barrier();
              }
              const Isize total_tasks = WorkGroup::kElementBlock * component_count * node_number;
              for (Isize task = work_item.local_id_; task < total_tasks; task += WorkGroup::kWorkGroupSize) {
                const Isize local_element = task % WorkGroup::kElementBlock;
                const Isize element_in_bucket = work_item.group_element_base_ + local_element;
                if (element_in_bucket < bucket.count_) {
                  const Isize remainder = task / WorkGroup::kElementBlock;
                  const Isize local_component = remainder / node_number;
                  const Isize face_node = remainder % node_number;
                  const Isize value_start = basis_start + face_node * quadrature_number;
                  Real face_sum = 0.0_r;
                  if constexpr (Plan::kStageFace) {
                    const Usize row_base = shared_face.elementOffset(local_element) +
                                           static_cast<Usize>((component_offset + local_component) * quadrature_number);
#pragma clang loop unroll_count(4)
                    for (Isize quadrature_index = 0; quadrature_index < quadrature_number; quadrature_index++) {
                      face_sum += shared_face.buffer_[row_base + static_cast<Usize>(quadrature_index)] *
                                  nodal_adjacency_basis_function(value_start + quadrature_index);
                    }
                  } else {
                    const Device::FaceMatrixView<const Real, SimulationControl::kConservedVariableNumber>
                        face_quadrature = variable_adjacency_quadrature_array.face(
                            bucket.global_offset_ + element_in_bucket, face_index);
#pragma clang loop unroll_count(4)
                    for (Isize quadrature_index = 0; quadrature_index < quadrature_number; quadrature_index++) {
                      face_sum += face_quadrature(component_offset + local_component, quadrature_index) *
                                  nodal_adjacency_basis_function(value_start + quadrature_index);
                    }
                  }
                  const Isize tensor_node =
                      VolumeElementTrait::kFaceNodeToTensorNodeIndex[static_cast<Usize>(node_start + face_node)];
                  get_target_slice(local_element)(local_component, tensor_node) -= face_sum;
                }
              }
              work_item.barrier();
            }
          };
          auto store_residual_from = [&] [[gnu::always_inline]] (auto&& get_source_slice, const Isize component_offset,
                                                                 const Isize component_count) -> void {
            if constexpr (StoreResidual) {
              constexpr Isize kTotalNodes = WorkGroup::kElementBlock * VolumeElementTrait::kBasisFunctionNumber;
              for (Isize index_flat = work_item.local_id_; index_flat < kTotalNodes;
                   index_flat += WorkGroup::kWorkGroupSize) {
                const Isize local_element = index_flat % WorkGroup::kElementBlock;
                const Isize tensor_node = index_flat / WorkGroup::kElementBlock;
                const Isize element_in_bucket = work_item.group_element_base_ + local_element;
                if (element_in_bucket < bucket.count_) {
                  const Isize gmsh_node = VolumeElementTrait::kTensorToGmshNodeIndex[static_cast<Usize>(tensor_node)];
                  const Device::MatrixView<Real, SimulationControl::kConservedVariableNumber,
                                           VolumeElementTrait::kBasisFunctionNumber>
                      variable_residual = variable_residual_array.view(bucket.global_offset_ + element_in_bucket);
                  const auto source_slice = get_source_slice(local_element);
                  for (Isize local_component = 0; local_component < component_count; local_component++) {
                    variable_residual(component_offset + local_component, gmsh_node) =
                        source_slice(local_component, tensor_node);
                  }
                }
              }
            }
          };
          auto apply_rk_line_update =
              [&] [[gnu::always_inline]] (
                  const Isize component,
                  const Device::StaticVector<Real, VolumeElementTrait::kNodeNumber1d>& solution_vector) -> void {
            const Device::MatrixView<Real, SimulationControl::kConservedVariableNumber,
                                     VolumeElementTrait::kBasisFunctionNumber>
                variable_basis_function_coefficient =
                    variable_basis_function_coefficient_array.view(work_item.element_index_);
            const Device::MatrixView<const Real, SimulationControl::kConservedVariableNumber,
                                     VolumeElementTrait::kBasisFunctionNumber>
                variable_basis_function_coefficient_last =
                    variable_basis_function_coefficient_last_array.view(work_item.element_index_);
            const Isize base_tensor_node = VolumeElementTrait::kNodeNumber1d *
                                           (work_item.node_j_ + VolumeElementTrait::kNodeNumber1d * work_item.node_k_);
#pragma unroll
            for (Isize node_i = 0; node_i < VolumeElementTrait::kNodeNumber1d; node_i++) {
              const Isize gmsh_node =
                  VolumeElementTrait::kTensorToGmshNodeIndex[static_cast<Usize>(base_tensor_node + node_i)];
              variable_basis_function_coefficient(component, gmsh_node) =
                  variable_basis_function_coefficient(component, gmsh_node) * coeff_current +
                  coeff_last * variable_basis_function_coefficient_last(component, gmsh_node) +
                  coeff_rhs_dt * solution_vector(node_i);
            }
          };
          auto prepare_residual_slice = [&] [[gnu::always_inline]] (auto&& get_slice, const Isize component_offset,
                                                                    const Isize component_count) -> void {
            load_residual_into(get_slice, component_offset, component_count);
            work_item.barrier();
            subtract_faces_into(get_slice, component_offset, component_count);
            store_residual_from(get_slice, component_offset, component_count);
          };
          if constexpr (VolumeElementTrait::kDimension == 2) {
            auto get_full_residual = [&] [[gnu::always_inline]] (const Isize local_element) ->
                typename Workspace::SharedFullResidual { return workspace.fullResidual(local_element); };
            prepare_residual_slice(get_full_residual, 0, SimulationControl::kConservedVariableNumber);
            RecursiveWoodburyThreadFactors<VolumeElementTrait> thread_factors;
            MassOperatorDevice<VolumeElementTrait>::loadRecursiveWoodburyThreadFactors(
                work_item, bucket, recursive_woodbury_factor_array, thread_factors);
            const typename Workspace::SharedFullResidual full_residual = workspace.fullResidual();
#pragma clang loop unroll(disable)
            for (Isize component = 0; component < SimulationControl::kConservedVariableNumber; component++) {
              Device::StaticVector<Real, VolumeElementTrait::kNodeNumber1d> rhs_vector;
              rhs_vector.setZero();
              if (work_item.isValid()) {
                const Isize row_base = VolumeElementTrait::kNodeNumber1d * work_item.node_j_;
#pragma unroll
                for (Isize node_i = 0; node_i < VolumeElementTrait::kNodeNumber1d; node_i++) {
                  rhs_vector(node_i) = full_residual(component, row_base + node_i);
                }
              }
              Device::StaticVector<Real, VolumeElementTrait::kNodeNumber1d> solution_vector;
              MassOperatorDevice<VolumeElementTrait>::solveRecursiveWoodbury2dSingle(
                  work_item, thread_factors, workspace, rhs_vector, solution_vector);
              if (work_item.isValid()) {
                apply_rk_line_update(component, solution_vector);
              }
            }
          } else if constexpr (VolumeElementTrait::kDimension == 3) {
            auto get_batch_vector = [&] [[gnu::always_inline]] (const Isize local_element) ->
                typename Workspace::SharedBatchVector { return workspace.vector(local_element); };
            auto solve_3d_batch = [&] [[gnu::always_inline]] (
                                      const RecursiveWoodburyThreadFactors<VolumeElementTrait>& thread_factors,
                                      const Isize component_base) -> void {
              MassOperatorDevice<VolumeElementTrait>::solveRecursiveWoodbury3dBatch(
                  work_item, bucket, recursive_woodbury_factor_array, thread_factors, workspace,
                  [&] [[gnu::always_inline]] (
                      const Isize batch_index,
                      const Device::StaticVector<Real, VolumeElementTrait::kNodeNumber1d>& solution_vector) -> void {
                    apply_rk_line_update(component_base + batch_index, solution_vector);
                  });
            };
            if constexpr (Plan::kBatchSize == SimulationControl::kConservedVariableNumber) {
              prepare_residual_slice(get_batch_vector, 0, SimulationControl::kConservedVariableNumber);
              RecursiveWoodburyThreadFactors<VolumeElementTrait> thread_factors;
              MassOperatorDevice<VolumeElementTrait>::loadRecursiveWoodburyThreadFactors(
                  work_item, bucket, recursive_woodbury_factor_array, thread_factors);
              solve_3d_batch(thread_factors, 0);
            } else if constexpr (Plan::kHasFullResidualBuffer) {
              auto get_full_residual = [&] [[gnu::always_inline]] (const Isize local_element) ->
                  typename Workspace::SharedFullResidual { return workspace.fullResidual(local_element); };
              prepare_residual_slice(get_full_residual, 0, SimulationControl::kConservedVariableNumber);
              RecursiveWoodburyThreadFactors<VolumeElementTrait> thread_factors;
              MassOperatorDevice<VolumeElementTrait>::loadRecursiveWoodburyThreadFactors(
                  work_item, bucket, recursive_woodbury_factor_array, thread_factors);
#pragma clang loop unroll(disable)
              for (Isize component_base = 0; component_base < SimulationControl::kConservedVariableNumber;
                   component_base += Plan::kBatchSize) {
                constexpr Isize kTotalNodes = WorkGroup::kElementBlock * VolumeElementTrait::kBasisFunctionNumber;
                for (Isize index_flat = work_item.local_id_; index_flat < kTotalNodes;
                     index_flat += WorkGroup::kWorkGroupSize) {
                  const Isize local_element = index_flat % WorkGroup::kElementBlock;
                  const Isize tensor_node = index_flat / WorkGroup::kElementBlock;
                  typename Workspace::SharedBatchVector batch_vector = workspace.vector(local_element);
                  const typename Workspace::SharedFullResidual full_residual = workspace.fullResidual(local_element);
#pragma unroll
                  for (Isize local_component = 0; local_component < Plan::kBatchSize; local_component++) {
                    batch_vector(local_component, tensor_node) =
                        full_residual(component_base + local_component, tensor_node);
                  }
                }
                work_item.barrier();
                solve_3d_batch(thread_factors, component_base);
                if (component_base + Plan::kBatchSize < SimulationControl::kConservedVariableNumber) {
                  work_item.barrier();
                }
              }
            } else {
              RecursiveWoodburyThreadFactors<VolumeElementTrait> thread_factors;
              MassOperatorDevice<VolumeElementTrait>::loadRecursiveWoodburyThreadFactors(
                  work_item, bucket, recursive_woodbury_factor_array, thread_factors);
#pragma clang loop unroll(disable)
              for (Isize component_base = 0; component_base < SimulationControl::kConservedVariableNumber;
                   component_base += Plan::kBatchSize) {
                prepare_residual_slice(get_batch_vector, component_base, Plan::kBatchSize);
                solve_3d_batch(thread_factors, component_base);
                if (component_base + Plan::kBatchSize < SimulationControl::kConservedVariableNumber) {
                  work_item.barrier();
                }
              }
            }
          }
        });
  });
}

template <typename VolumeElementTrait, typename SimulationControl>
template <bool StoreResidual, bool IsAffine>
inline void
VolumeElementSolverDevice<VolumeElementTrait, SimulationControl>::updateDenseVolumeElementBasisFunctionCoefficient(
    const VolumeElementMeshDevice<VolumeElementTrait>& volume_element_mesh,
    const TimeIntegration<SimulationControl>& time_integration, const int rk_step, const ElementBucketRange bucket)
  requires(!UsesRecursiveWoodburyMassInverse<VolumeElementTrait> && (!IsAffine || IsSimplexElement<VolumeElementTrait>))
{
  using Plan = DenseMassUpdatePlan<VolumeElementTrait, SimulationControl::kConservedVariableNumber>;
  using WorkGroup = Plan::WorkGroup;
  using SharedResidual = Plan::SharedResidual;
  using SharedFace = Plan::SharedFace;
  const Real coeff_last = TimeIntegration<SimulationControl>::kStepCoefficients[static_cast<Usize>(rk_step)][0];
  const Real coeff_current = TimeIntegration<SimulationControl>::kStepCoefficients[static_cast<Usize>(rk_step)][1];
  const Real coeff_rhs_dt = TimeIntegration<SimulationControl>::kStepCoefficients[static_cast<Usize>(rk_step)][2] *
                            time_integration.delta_time_;
  const Device::DenseVectorView<const Real, VolumeElementTrait::kAllAdjacencyBasisValueNumber>
      nodal_adjacency_basis_function = volume_element_mesh.nodal_adjacency_basis_function_.view();
  [[maybe_unused]] Device::DenseMatrixView<const Real, VolumeElementTrait::kBasisFunctionNumber,
                                           VolumeElementTrait::kBasisFunctionNumber> reference_mass_matrix_inverse;
  [[maybe_unused]] Device::ArrayView<const Real> affine_inverse_jacobian_determinant_array;
  [[maybe_unused]] Device::ArrayView<const Real, VolumeElementTrait::kBasisFunctionNumber,
                                     VolumeElementTrait::kBasisFunctionNumber> local_mass_matrix_inverse_array;
  if constexpr (IsAffine) {
    reference_mass_matrix_inverse = volume_element_mesh.reference_mass_matrix_inverse_.view();
    affine_inverse_jacobian_determinant_array = volume_element_mesh.affine_inverse_jacobian_determinant_.view();
  } else {
    local_mass_matrix_inverse_array = volume_element_mesh.local_mass_matrix_inverse_.view();
  }
  const Device::ArrayView<Real, SimulationControl::kConservedVariableNumber, VolumeElementTrait::kBasisFunctionNumber>
      variable_residual_array = this->variable_residual_.view();
  const Device::FaceContiguousArrayView<const Real, VolumeElementTrait, SimulationControl::kConservedVariableNumber>
      variable_adjacency_quadrature_array = this->variable_adjacency_quadrature_.view();
  const Device::ArrayView<Real, SimulationControl::kConservedVariableNumber, VolumeElementTrait::kBasisFunctionNumber>
      variable_basis_function_coefficient_array = this->variable_basis_function_coefficient_.view();
  const Device::ArrayView<const Real, SimulationControl::kConservedVariableNumber,
                          VolumeElementTrait::kBasisFunctionNumber>
      variable_basis_function_coefficient_last_array = this->variable_basis_function_coefficient_last_.view();
  queue.submit([&](sycl::handler& cgh) -> void {
    sycl::local_accessor<Real, 1> shared_buffer{sycl::range<1>{Plan::kSharedBufferSize}, cgh};
    cgh.parallel_for(WorkGroup::getNdRange(bucket.count_), [=] [[gnu::always_inline]] (sycl::nd_item<1> index) -> void {
      const typename WorkGroup::WorkItem work_item{index, bucket};
      SharedResidual shared_residual{shared_buffer, work_item.local_element_, Plan::kResidualOffset};
      [[maybe_unused]] const SharedFace shared_face{shared_buffer, Plan::kStageFace ? Plan::kFaceOffset : Usize{0}};
      if (work_item.isValid()) {
        Device::loadMatrixToShared(work_item, variable_residual_array.view(work_item.element_index_), shared_residual);
      }
      work_item.barrier();
      VolumeElementSolverDevice::template subtractAdjacencyQuadratureProjectionFromShared<Plan::kStageFace, false>(
          work_item, bucket, nodal_adjacency_basis_function, variable_adjacency_quadrature_array, shared_face,
          shared_residual);
      if (work_item.isValid()) {
        Real scaled_coeff_rhs_dt = coeff_rhs_dt;
        [[maybe_unused]] Device::MatrixView<const Real, VolumeElementTrait::kBasisFunctionNumber,
                                            VolumeElementTrait::kBasisFunctionNumber> local_mass_matrix_inverse;
        if constexpr (IsAffine) {
          scaled_coeff_rhs_dt *= affine_inverse_jacobian_determinant_array(work_item.bucketIndex(bucket));
        } else {
          local_mass_matrix_inverse = local_mass_matrix_inverse_array.view(work_item.bucketIndex(bucket));
        }
        [[maybe_unused]] const Device::MatrixView<Real, SimulationControl::kConservedVariableNumber,
                                                  VolumeElementTrait::kBasisFunctionNumber> variable_residual =
            variable_residual_array.view(work_item.element_index_);
        const Device::MatrixView<Real, SimulationControl::kConservedVariableNumber,
                                 VolumeElementTrait::kBasisFunctionNumber>
            variable_basis_function_coefficient =
                variable_basis_function_coefficient_array.view(work_item.element_index_);
        const Device::MatrixView<const Real, SimulationControl::kConservedVariableNumber,
                                 VolumeElementTrait::kBasisFunctionNumber>
            variable_basis_function_coefficient_last =
                variable_basis_function_coefficient_last_array.view(work_item.element_index_);
        for (Isize basis_index = work_item.local_thread_; basis_index < VolumeElementTrait::kBasisFunctionNumber;
             basis_index += WorkGroup::kThreadPerElement) {
          if constexpr (StoreResidual) {
#pragma unroll
            for (Isize component = 0; component < SimulationControl::kConservedVariableNumber; component++) {
              variable_residual(component, basis_index) = shared_residual(component, basis_index);
            }
          }
          Device::StaticVector<Real, SimulationControl::kConservedVariableNumber> mass_sums;
          if constexpr (IsAffine) {
            MassOperatorDevice<VolumeElementTrait>::multiplySharedBySymmetricDenseColumn(
                shared_residual, reference_mass_matrix_inverse, basis_index, mass_sums);
          } else {
            Device::multiplySharedByMatrixColumn(shared_residual, local_mass_matrix_inverse, basis_index, mass_sums);
          }
#pragma unroll
          for (Isize component = 0; component < SimulationControl::kConservedVariableNumber; component++) {
            Real updated = variable_basis_function_coefficient(component, basis_index) * coeff_current;
            updated += coeff_last * variable_basis_function_coefficient_last(component, basis_index);
            updated += scaled_coeff_rhs_dt * mass_sums(component);
            variable_basis_function_coefficient(component, basis_index) = updated;
          }
        }
      }
    });
  });
}

template <typename VolumeElementTrait, typename SimulationControl>
inline void
VolumeElementSolverDevice<VolumeElementTrait, SimulationControl>::updateVolumeElementBasisFunctionCoefficient(
    const VolumeElementMeshDevice<VolumeElementTrait>& volume_element_mesh,
    const TimeIntegration<SimulationControl>& time_integration, const int rk_step, const bool store_residual) {
  auto dispatch = [&]<bool StoreResidual>() -> void {
    if constexpr (SupportsAffineGeometry<VolumeElementTrait>) {
      volume_element_mesh.forEachAffineBucket([&](const ElementBucketRange bucket) -> void {
        if constexpr (IsFactorizedElement<VolumeElementTrait>) {
          this->template updateAffineFactorizedVolumeElementBasisFunctionCoefficient<StoreResidual>(
              volume_element_mesh, time_integration, rk_step, bucket);
        } else if constexpr (IsSimplexElement<VolumeElementTrait>) {
          this->template updateDenseVolumeElementBasisFunctionCoefficient<StoreResidual, true>(
              volume_element_mesh, time_integration, rk_step, bucket);
        } else {
          static_assert(false, "Unsupported affine-capable volume element.");
        }
      });
    }
    const ElementBucketRange non_affine_bucket = volume_element_mesh.nonAffineBucket();
    if (!non_affine_bucket.empty()) {
      if constexpr (UsesRecursiveWoodburyMassInverse<VolumeElementTrait>) {
        this->template updateRecursiveWoodburyVolumeElementBasisFunctionCoefficient<StoreResidual>(
            volume_element_mesh, time_integration, rk_step, non_affine_bucket);
      } else {
        this->template updateDenseVolumeElementBasisFunctionCoefficient<StoreResidual, false>(
            volume_element_mesh, time_integration, rk_step, non_affine_bucket);
      }
    }
  };
  if (store_residual) {
    dispatch.template operator()<true>();
  } else {
    dispatch.template operator()<false>();
  }
}

template <typename SimulationControl>
inline void SolverDevice<SimulationControl>::updateBasisFunctionCoefficient(
    const MeshDevice<SimulationControl>& mesh, const TimeIntegration<SimulationControl>& time_integration,
    const int rk_step, const bool store_residual) {
  template for ([[maybe_unused]] const auto element_tag : ActiveVolumeElementTuple<SimulationControl>{}) {
    using VolumeElementTrait = decltype(element_tag)::type;
    VolumeElementSolverDevice<VolumeElementTrait, SimulationControl>& volume_element_solver =
        this->*getVolumeElement<VolumeElementTrait>();
    const VolumeElementMeshDevice<VolumeElementTrait>& volume_element_mesh =
        mesh.*MeshDevice<SimulationControl>::template getVolumeElement<VolumeElementTrait>();
    volume_element_solver.updateVolumeElementBasisFunctionCoefficient(volume_element_mesh, time_integration, rk_step,
                                                                      store_residual);
  }
}
#endif  // SUBROSA_DG_GPU

template <typename VolumeElementTrait, typename SimulationControl>
inline void VolumeElementSolver<VolumeElementTrait, SimulationControl>::computeVolumeElementMeanAbsoluteResidual(
    const VolumeElementMesh<VolumeElementTrait>& volume_element_mesh,
    Eigen::Vector<Real, SimulationControl::kConservedVariableNumber>& residual) {
  const Eigen::Vector<Real, SimulationControl::kConservedVariableNumber> zero_residual =
      Eigen::Vector<Real, SimulationControl::kConservedVariableNumber>::Zero();
  residual += tbb::parallel_reduce(
      tbb::blocked_range<Isize>(0, this->number_), zero_residual,
      [&](const tbb::blocked_range<Isize>& range, Eigen::Vector<Real, SimulationControl::kConservedVariableNumber> sum)
          -> Eigen::Vector<Real, SimulationControl::kConservedVariableNumber> {
        for (Isize i = range.begin(); i != range.end(); i++) {
          Eigen::Matrix<Real, SimulationControl::kConservedVariableNumber, VolumeElementTrait::kBasisFunctionNumber>
              derivative;
          VolumeElementSolver::applyVolumeElementMassInverse(volume_element_mesh, i, this->variable_residual_(i),
                                                             derivative);
          Eigen::Matrix<Real, SimulationControl::kConservedVariableNumber, VolumeElementTrait::kQuadratureNumber>
              quadrature_node_residual;
          if constexpr (IsTensorProductElement<VolumeElementTrait>) {
            TensorOperator<VolumeElementTrait>::evaluateFromGmsh(derivative, volume_element_mesh.basis_1d_,
                                                                 quadrature_node_residual);
          } else if constexpr (IsSemiTensorProductElement<VolumeElementTrait>) {
            TensorOperator<VolumeElementTrait>::evaluateFromGmsh(
                derivative, volume_element_mesh.basis_1d_, volume_element_mesh.basis_tri_, quadrature_node_residual);
          } else {
            quadrature_node_residual.noalias() = derivative * volume_element_mesh.nodal_basis_function_.transpose();
          }
          const Eigen::Vector<Real, VolumeElementTrait::kQuadratureNumber>& weights =
              [&]() -> const Eigen::Vector<Real, VolumeElementTrait::kQuadratureNumber>& {
            if constexpr (SupportsAffineGeometry<VolumeElementTrait>) {
              if (volume_element_mesh.isAffineElement(i)) {
                // Constant |J_E| cancels between numerator and denominator.
                return volume_element_mesh.quadrature_weight_;
              }
              return volume_element_mesh.jacobian_determinant_multiply_weight_(
                  volume_element_mesh.getNonAffineIndex(i));
            } else {
              return volume_element_mesh.jacobian_determinant_multiply_weight_(i);
            }
          }();
          sum.noalias() += (quadrature_node_residual.cwiseAbs() * weights) / weights.sum();
        }
        return sum;
      },
      [](const Eigen::Vector<Real, SimulationControl::kConservedVariableNumber>& a,
         const Eigen::Vector<Real, SimulationControl::kConservedVariableNumber>& b)
          -> Eigen::Vector<Real, SimulationControl::kConservedVariableNumber> { return a + b; });
}

template <typename SimulationControl>
inline void Solver<SimulationControl>::computeMeanAbsoluteResidual(const Mesh<SimulationControl>& mesh) {
  this->residual_.setZero();
  template for ([[maybe_unused]] const auto element_tag : ActiveVolumeElementTuple<SimulationControl>{}) {
    using VolumeElementTrait = decltype(element_tag)::type;
    VolumeElementSolver<VolumeElementTrait, SimulationControl>& volume_element_solver =
        this->*getVolumeElement<VolumeElementTrait>();
    const VolumeElementMesh<VolumeElementTrait>& volume_element_mesh =
        mesh.*Mesh<SimulationControl>::template getVolumeElement<VolumeElementTrait>();
    volume_element_solver.computeVolumeElementMeanAbsoluteResidual(volume_element_mesh, this->residual_);
  }
  this->residual_ = this->residual_ / static_cast<Real>(mesh.volume_element_number_);
}

#ifdef SUBROSA_DG_GPU
template <typename VolumeElementTrait, typename SimulationControl>
inline void VolumeElementSolverDevice<VolumeElementTrait, SimulationControl>::
    computeAffineFactorizedVolumeElementMeanAbsoluteResidual(
        const VolumeElementMeshDevice<VolumeElementTrait>& volume_element_mesh,
        Device::Array<Real, SimulationControl::kConservedVariableNumber>& residual_partial_buffer,
        Isize& partial_offset, const ElementBucketRange bucket)
  requires IsFactorizedElement<VolumeElementTrait>
{
  using Plan = AffineFactorizedResidualPlan<VolumeElementTrait, SimulationControl::kConservedVariableNumber>;
  using WorkGroup = Plan::WorkGroup;
  using SharedVector = Plan::SharedVector;
  constexpr Real kInverseReferenceVolume{1.0_r / VolumeElementTrait::kReferenceVolume};
  const Isize output_offset = partial_offset;
  partial_offset += (bucket.count_ + WorkGroup::kElementBlock - 1) / WorkGroup::kElementBlock;
  const AffineMassInverseDeviceView<VolumeElementTrait> mass_inverse_view =
      [&]() -> AffineMassInverseDeviceView<VolumeElementTrait> {
    if constexpr (IsTensorProductElement<VolumeElementTrait>) {
      return {.mass_matrix_inverse_1d_ = volume_element_mesh.mass_matrix_inverse_1d_.view()};
    } else {
      return {.mass_matrix_inverse_1d_ = volume_element_mesh.mass_matrix_inverse_1d_.view(),
              .mass_matrix_inverse_tri_ = volume_element_mesh.mass_matrix_inverse_tri_.view()};
    }
  }();
  const FactorizedResidualBasisDeviceView<VolumeElementTrait> basis_view =
      [&]() -> FactorizedResidualBasisDeviceView<VolumeElementTrait> {
    if constexpr (IsTensorProductElement<VolumeElementTrait>) {
      return {.basis_1d_ = volume_element_mesh.basis_1d_.view()};
    } else {
      return {.basis_1d_ = volume_element_mesh.basis_1d_.view(), .basis_tri_ = volume_element_mesh.basis_tri_.view()};
    }
  }();
  const TensorAffineWeightDeviceView<VolumeElementTrait> weight_view =
      [&]() -> TensorAffineWeightDeviceView<VolumeElementTrait> {
    if constexpr (IsTensorProductElement<VolumeElementTrait>) {
      return {.quadrature_weight_1d_ = volume_element_mesh.quadrature_weight_1d_.view()};
    } else {
      return {.quadrature_weight_1d_ = volume_element_mesh.quadrature_weight_1d_.view(),
              .quadrature_weight_tri_ = volume_element_mesh.quadrature_weight_tri_.view()};
    }
  }();
  const Device::ArrayView<const Real> affine_inverse_jacobian_determinant_array =
      volume_element_mesh.affine_inverse_jacobian_determinant_.view();
  const Device::ArrayView<const Real, SimulationControl::kConservedVariableNumber,
                          VolumeElementTrait::kBasisFunctionNumber>
      variable_residual_array = this->variable_residual_.view();
  const Device::ArrayView<Real, SimulationControl::kConservedVariableNumber> partial_buffer_array =
      residual_partial_buffer.view();
  queue.submit([&](sycl::handler& cgh) -> void {
    sycl::local_accessor<Real, 1> shared_buffer{sycl::range<1>{Plan::kSharedBufferSize}, cgh};
    cgh.parallel_for(WorkGroup::getNdRange(bucket.count_), [=] [[gnu::always_inline]] (sycl::nd_item<1> index) -> void {
      const typename WorkGroup::WorkItem work_item{index, bucket};
      mass_inverse_view.loadToShared(work_item, shared_buffer);
      basis_view.template loadToShared<Plan>(work_item, shared_buffer);
      weight_view.template loadToShared<Plan>(work_item, shared_buffer);
      work_item.barrier();
      const Real inverse_jacobian_determinant =
          work_item.isValid() ? affine_inverse_jacobian_determinant_array(work_item.bucketIndex(bucket)) : 0.0_r;
      // Place the output of applyAffineMassInverseInShared at kSolutionOffset so kScratchOffset is free for quadrature
      // evaluation (2D Tensor and Prism run 2 passes landing in buffer_a; 3D Tensor runs 3 passes landing in buffer_b).
      constexpr bool kSolutionInBufferA{IsSemiTensorProductElement<VolumeElementTrait> ||
                                        VolumeElementTrait::kDimension == 2};
      constexpr Usize kBufferAOffset{kSolutionInBufferA ? Plan::kSolutionOffset : Plan::kScratchOffset};
      constexpr Usize kBufferBOffset{kSolutionInBufferA ? Plan::kScratchOffset : Plan::kSolutionOffset};
      SharedVector buffer_a{shared_buffer, work_item.local_element_, kBufferAOffset};
      SharedVector buffer_b{shared_buffer, work_item.local_element_, kBufferBOffset};
#pragma clang loop unroll(disable)
      for (Isize component = 0; component < SimulationControl::kConservedVariableNumber; component++) {
        if (work_item.isValid()) {
          const Device::MatrixView<const Real, SimulationControl::kConservedVariableNumber,
                                   VolumeElementTrait::kBasisFunctionNumber>
              variable_residual = variable_residual_array.view(work_item.element_index_);
          for (Isize factorized_node = work_item.local_thread_;
               factorized_node < VolumeElementTrait::kBasisFunctionNumber;
               factorized_node += WorkGroup::kThreadPerElement) {
            const Isize gmsh_node = VolumeElementTrait::kTensorToGmshNodeIndex[static_cast<Usize>(factorized_node)];
            buffer_a(0, factorized_node) = variable_residual(component, gmsh_node);
          }
        }
        work_item.barrier();
        MassOperatorDevice<VolumeElementTrait>::template applyAffineMassInverseInShared<1>(
            work_item, inverse_jacobian_determinant, shared_buffer, buffer_a, buffer_b);
        MassOperatorDevice<VolumeElementTrait>::template accumulateAffineQuadratureAbsoluteIntegral<
            Plan, SimulationControl::kConservedVariableNumber>(work_item, bucket, shared_buffer, Plan::kSolutionOffset,
                                                               kInverseReferenceVolume, component);
      }
      MassOperatorDevice<VolumeElementTrait>::template storeResidualGroupPartialSum<
          SimulationControl::kConservedVariableNumber>(work_item, shared_buffer, Plan::kGroupSumOffset,
                                                       partial_buffer_array, output_offset);
    });
  });
}

template <typename VolumeElementTrait, typename SimulationControl>
inline void VolumeElementSolverDevice<VolumeElementTrait, SimulationControl>::
    computeRecursiveWoodburyVolumeElementMeanAbsoluteResidual(
        const VolumeElementMeshDevice<VolumeElementTrait>& volume_element_mesh,
        Device::Array<Real, SimulationControl::kConservedVariableNumber>& residual_partial_buffer,
        Isize& partial_offset, const ElementBucketRange bucket)
  requires UsesRecursiveWoodburyMassInverse<VolumeElementTrait>
{
  using Layout = RecursiveWoodburyLayout<VolumeElementTrait>;
  using Plan = RecursiveWoodburyResidualPlan<VolumeElementTrait, SimulationControl::kConservedVariableNumber>;
  using Workspace = RecursiveWoodburyWorkspace<VolumeElementTrait, Plan>;
  using WorkGroup = Plan::WorkGroup;
  using Scratch = Plan::Scratch;
  using SharedBasis1d = Plan::SharedBasis1d;
  using SharedVector = Plan::SharedVector;
  static_assert(WorkGroup::kElementBlock == Device::kAoSoABlockSize,
                "Mean-absolute-residual partial buffer sizing assumes WorkGroup::kElementBlock == kAoSoABlockSize.");
  const Isize output_offset = partial_offset;
  partial_offset += (bucket.count_ + WorkGroup::kElementBlock - 1) / WorkGroup::kElementBlock;
  const Device::DenseMatrixView<const Real, VolumeElementTrait::kNodeNumber1d, VolumeElementTrait::kNodeNumber1d>
      transform_1d = volume_element_mesh.recursive_woodbury_transform_1d_.view();
  const Device::DenseMatrixView<const Real, VolumeElementTrait::kQuadratureNumber1d, VolumeElementTrait::kNodeNumber1d>
      basis_1d = volume_element_mesh.basis_1d_.view();
  const Device::ArrayView<const Real, Layout::kBaseScalars> recursive_woodbury_factor_array =
      volume_element_mesh.recursive_woodbury_factor_.view();
  const Device::ArrayView<const Real, VolumeElementTrait::kQuadratureNumber> weights_array =
      volume_element_mesh.jacobian_determinant_multiply_weight_.view();
  const Device::ArrayView<const Real, SimulationControl::kConservedVariableNumber,
                          VolumeElementTrait::kBasisFunctionNumber>
      variable_residual_array = this->variable_residual_.view();
  const Device::ArrayView<Real, SimulationControl::kConservedVariableNumber> partial_buffer_array =
      residual_partial_buffer.view();
  queue.submit([&](sycl::handler& cgh) -> void {
    sycl::local_accessor<Real, 1> shared_buffer{sycl::range<1>{Plan::kSharedBufferSize}, cgh};
    cgh.parallel_for(
        WorkGroup::getNdRange(bucket.count_),
        [=] [[gnu::always_inline]] (sycl::nd_item<1> index) [[sycl::reqd_work_group_size(
            WorkGroup::kWorkGroupSize)]] [[sycl::reqd_sub_group_size(32)]] -> void {
          const typename WorkGroup::WorkItem work_item{index, bucket};
          const Workspace workspace{shared_buffer, work_item.local_element_};
          const SharedBasis1d shared_basis_1d{shared_buffer, Plan::kBasis1dOffset};
          // Synchronized by computeElementInverseVolumes's internal barriers below.
          MassOperatorDevice<VolumeElementTrait>::loadRecursiveWoodburySharedTail(
              work_item, bucket, recursive_woodbury_factor_array, workspace);
          workspace.transform1d().load(work_item, transform_1d);
          shared_basis_1d.load(work_item, basis_1d);
          MassOperatorDevice<VolumeElementTrait>::template computeElementInverseVolumes<Scratch>(
              work_item, bucket, weights_array, shared_buffer, Plan::kScratchOffset, Plan::kInverseVolumeOffset);
          RecursiveWoodburyThreadFactors<VolumeElementTrait> thread_factors;
          MassOperatorDevice<VolumeElementTrait>::loadRecursiveWoodburyThreadFactors(
              work_item, bucket, recursive_woodbury_factor_array, thread_factors);
          const Isize base_tensor_node = VolumeElementTrait::kNodeNumber1d *
                                         (work_item.node_j_ + VolumeElementTrait::kNodeNumber1d * work_item.node_k_);
#pragma clang loop unroll(disable)
          for (Isize component = 0; component < SimulationControl::kConservedVariableNumber; component++) {
            if constexpr (VolumeElementTrait::kDimension == 2) {
              Device::StaticVector<Real, VolumeElementTrait::kNodeNumber1d> rhs_vector;
              rhs_vector.setZero();
              if (work_item.isValid()) {
                const Device::MatrixView<const Real, SimulationControl::kConservedVariableNumber,
                                         VolumeElementTrait::kBasisFunctionNumber>
                    variable_residual = variable_residual_array.view(work_item.element_index_);
#pragma unroll
                for (Isize node_i = 0; node_i < VolumeElementTrait::kNodeNumber1d; node_i++) {
                  const Isize gmsh_node =
                      VolumeElementTrait::kTensorToGmshNodeIndex[static_cast<Usize>(base_tensor_node + node_i)];
                  rhs_vector(node_i) = variable_residual(component, gmsh_node);
                }
              }
              Device::StaticVector<Real, VolumeElementTrait::kNodeNumber1d> solution_vector;
              MassOperatorDevice<VolumeElementTrait>::solveRecursiveWoodbury2dSingle(
                  work_item, thread_factors, workspace, rhs_vector, solution_vector);
              if (work_item.isValid()) {
                SharedVector shared_derivative{shared_buffer, work_item.local_element_, Plan::kVectorOffset};
#pragma unroll
                for (Isize node_i = 0; node_i < VolumeElementTrait::kNodeNumber1d; node_i++) {
                  shared_derivative(0, base_tensor_node + node_i) = solution_vector(node_i);
                }
              }
              work_item.barrier();
            } else if constexpr (VolumeElementTrait::kDimension == 3) {
              constexpr Isize kTotalNodes{WorkGroup::kElementBlock * VolumeElementTrait::kBasisFunctionNumber};
              for (Isize index_flat = work_item.local_id_; index_flat < kTotalNodes;
                   index_flat += WorkGroup::kWorkGroupSize) {
                const Isize local_element = index_flat % WorkGroup::kElementBlock;
                const Isize tensor_node = index_flat / WorkGroup::kElementBlock;
                const Isize element_in_bucket = work_item.group_element_base_ + local_element;
                if (element_in_bucket < bucket.count_) {
                  const Isize gmsh_node = VolumeElementTrait::kTensorToGmshNodeIndex[static_cast<Usize>(tensor_node)];
                  const Device::MatrixView<const Real, SimulationControl::kConservedVariableNumber,
                                           VolumeElementTrait::kBasisFunctionNumber>
                      variable_residual = variable_residual_array.view(bucket.global_offset_ + element_in_bucket);
                  workspace.vector(local_element)(0, tensor_node) = variable_residual(component, gmsh_node);
                }
              }
              work_item.barrier();
              Device::StaticVector<Real, VolumeElementTrait::kNodeNumber1d> derivative_line;
              MassOperatorDevice<VolumeElementTrait>::solveRecursiveWoodbury3dBatch(
                  work_item, bucket, recursive_woodbury_factor_array, thread_factors, workspace,
                  [&] [[gnu::always_inline]] (
                      [[maybe_unused]] const Isize batch_index,
                      const Device::StaticVector<Real, VolumeElementTrait::kNodeNumber1d>& solution_vector) -> void {
                    derivative_line = solution_vector;
                  });
              // Synchronize before overwriting workspace.vector(), which solveRecursiveWoodbury3dBatch reads through
              // its final stage.
              work_item.barrier();
              if (work_item.isValid()) {
                typename Workspace::SharedBatchVector shared_derivative = workspace.vector();
#pragma unroll
                for (Isize node_i = 0; node_i < VolumeElementTrait::kNodeNumber1d; node_i++) {
                  shared_derivative(0, base_tensor_node + node_i) = derivative_line(node_i);
                }
              }
              work_item.barrier();
            }
            MassOperatorDevice<VolumeElementTrait>::template accumulateNonAffineQuadratureAbsoluteIntegral<
                Plan, SimulationControl::kConservedVariableNumber>(work_item, bucket, shared_buffer,
                                                                   Plan::kVectorOffset, weights_array, component);
          }
          MassOperatorDevice<VolumeElementTrait>::template storeResidualGroupPartialSum<
              SimulationControl::kConservedVariableNumber>(work_item, shared_buffer, Plan::kGroupSumOffset,
                                                           partial_buffer_array, output_offset);
        });
  });
}

template <typename VolumeElementTrait, typename SimulationControl>
template <bool IsAffine>
inline void
VolumeElementSolverDevice<VolumeElementTrait, SimulationControl>::computeDenseVolumeElementMeanAbsoluteResidual(
    const VolumeElementMeshDevice<VolumeElementTrait>& volume_element_mesh,
    Device::Array<Real, SimulationControl::kConservedVariableNumber>& residual_partial_buffer, Isize& partial_offset,
    const ElementBucketRange bucket)
  requires(!UsesRecursiveWoodburyMassInverse<VolumeElementTrait> && (!IsAffine || IsSimplexElement<VolumeElementTrait>))
{
  const Device::ArrayView<const Real, SimulationControl::kConservedVariableNumber,
                          VolumeElementTrait::kBasisFunctionNumber>
      variable_residual_array = this->variable_residual_.view();
  const Device::ArrayView<Real, SimulationControl::kConservedVariableNumber> partial_buffer_array =
      residual_partial_buffer.view();
  if constexpr (IsFactorizedElement<VolumeElementTrait>) {
    using Plan = DenseMassFactorizedResidualPlan<VolumeElementTrait, SimulationControl::kConservedVariableNumber>;
    using WorkGroup = Plan::WorkGroup;
    using Scratch = Plan::Scratch;
    using SharedVector = Plan::SharedVector;
    const Isize output_offset = partial_offset;
    partial_offset += (bucket.count_ + WorkGroup::kElementBlock - 1) / WorkGroup::kElementBlock;
    const FactorizedResidualBasisDeviceView<VolumeElementTrait> basis_view =
        [&]() -> FactorizedResidualBasisDeviceView<VolumeElementTrait> {
      if constexpr (IsTensorProductElement<VolumeElementTrait>) {
        return {.basis_1d_ = volume_element_mesh.basis_1d_.view()};
      } else {
        return {.basis_1d_ = volume_element_mesh.basis_1d_.view(), .basis_tri_ = volume_element_mesh.basis_tri_.view()};
      }
    }();
    const Device::ArrayView<const Real, VolumeElementTrait::kBasisFunctionNumber,
                            VolumeElementTrait::kBasisFunctionNumber>
        local_mass_matrix_inverse_array = volume_element_mesh.local_mass_matrix_inverse_.view();
    const Device::ArrayView<const Real, VolumeElementTrait::kQuadratureNumber> weights_array =
        volume_element_mesh.jacobian_determinant_multiply_weight_.view();
    queue.submit([&](sycl::handler& cgh) -> void {
      sycl::local_accessor<Real, 1> shared_buffer{sycl::range<1>{Plan::kSharedBufferSize}, cgh};
      cgh.parallel_for(
          WorkGroup::getNdRange(bucket.count_), [=] [[gnu::always_inline]] (sycl::nd_item<1> index) -> void {
            const typename WorkGroup::WorkItem work_item{index, bucket};
            // Synchronized by computeElementInverseVolumes's internal barriers below.
            basis_view.template loadToShared<Plan>(work_item, shared_buffer);
            MassOperatorDevice<VolumeElementTrait>::template computeElementInverseVolumes<Scratch>(
                work_item, bucket, weights_array, shared_buffer, Plan::kScratchOffset, Plan::kInverseVolumeOffset);
            SharedVector shared_gmsh_residual{shared_buffer, work_item.local_element_, Plan::kScratchOffset};
            SharedVector shared_factorized_derivative{shared_buffer, work_item.local_element_, Plan::kDerivativeOffset};
#pragma clang loop unroll(disable)
            for (Isize component = 0; component < SimulationControl::kConservedVariableNumber; component++) {
              if (work_item.isValid()) {
                const Device::MatrixView<const Real, SimulationControl::kConservedVariableNumber,
                                         VolumeElementTrait::kBasisFunctionNumber>
                    variable_residual = variable_residual_array.view(work_item.element_index_);
                for (Isize basis_index = work_item.local_thread_;
                     basis_index < VolumeElementTrait::kBasisFunctionNumber;
                     basis_index += WorkGroup::kThreadPerElement) {
                  shared_gmsh_residual(0, basis_index) = variable_residual(component, basis_index);
                }
              }
              work_item.barrier();
              if (work_item.isValid()) {
                const Device::MatrixView<const Real, VolumeElementTrait::kBasisFunctionNumber,
                                         VolumeElementTrait::kBasisFunctionNumber>
                    local_mass_matrix_inverse = local_mass_matrix_inverse_array.view(work_item.bucketIndex(bucket));
                for (Isize basis_index = work_item.local_thread_;
                     basis_index < VolumeElementTrait::kBasisFunctionNumber;
                     basis_index += WorkGroup::kThreadPerElement) {
                  Device::StaticVector<Real, 1> mass_sum;
                  Device::multiplySharedByMatrixColumn(shared_gmsh_residual, local_mass_matrix_inverse, basis_index,
                                                       mass_sum);
                  const Isize factorized_node =
                      VolumeElementTrait::kGmshToTensorNodeIndex[static_cast<Usize>(basis_index)];
                  shared_factorized_derivative(0, factorized_node) = mass_sum(0);
                }
              }
              work_item.barrier();
              MassOperatorDevice<VolumeElementTrait>::template accumulateNonAffineQuadratureAbsoluteIntegral<
                  Plan, SimulationControl::kConservedVariableNumber>(work_item, bucket, shared_buffer,
                                                                     Plan::kDerivativeOffset, weights_array, component);
            }
            MassOperatorDevice<VolumeElementTrait>::template storeResidualGroupPartialSum<
                SimulationControl::kConservedVariableNumber>(work_item, shared_buffer, Plan::kGroupSumOffset,
                                                             partial_buffer_array, output_offset);
          });
    });
  } else {
    using Plan = DenseResidualPlan<VolumeElementTrait, SimulationControl::kConservedVariableNumber, IsAffine>;
    using WorkGroup = Plan::WorkGroup;
    using SharedDerivative = Plan::SharedDerivative;
    using SharedReduction = Plan::SharedReduction;
    [[maybe_unused]] const Real inverse_reference_volume = [&]() -> Real {
      if constexpr (IsAffine) {
        return volume_element_mesh.reference_quadrature_weight_sum_inverse_;
      } else {
        return 0.0_r;
      }
    }();
    const Isize output_offset = partial_offset;
    partial_offset += (bucket.count_ + WorkGroup::kElementBlock - 1) / WorkGroup::kElementBlock;
    const Device::DenseMatrixView<const Real, VolumeElementTrait::kQuadratureNumber,
                                  VolumeElementTrait::kBasisFunctionNumber>
        nodal_basis_function = volume_element_mesh.nodal_basis_function_.view();
    [[maybe_unused]] Device::DenseMatrixView<const Real, VolumeElementTrait::kBasisFunctionNumber,
                                             VolumeElementTrait::kBasisFunctionNumber> reference_mass_matrix_inverse;
    [[maybe_unused]] Device::DenseVectorView<const Real, VolumeElementTrait::kQuadratureNumber>
        reference_quadrature_weight;
    [[maybe_unused]] Device::ArrayView<const Real> affine_inverse_jacobian_determinant_array;
    [[maybe_unused]] Device::ArrayView<const Real, VolumeElementTrait::kBasisFunctionNumber,
                                       VolumeElementTrait::kBasisFunctionNumber> local_mass_matrix_inverse_array;
    [[maybe_unused]] Device::ArrayView<const Real, VolumeElementTrait::kQuadratureNumber> weights_array;
    if constexpr (IsAffine) {
      reference_mass_matrix_inverse = volume_element_mesh.reference_mass_matrix_inverse_.view();
      reference_quadrature_weight = volume_element_mesh.reference_quadrature_weight_.view();
      affine_inverse_jacobian_determinant_array = volume_element_mesh.affine_inverse_jacobian_determinant_.view();
    } else {
      local_mass_matrix_inverse_array = volume_element_mesh.local_mass_matrix_inverse_.view();
      weights_array = volume_element_mesh.jacobian_determinant_multiply_weight_.view();
    }
    queue.submit([&](sycl::handler& cgh) -> void {
      sycl::local_accessor<Real, 1> shared_buffer{sycl::range<1>{Plan::kSharedBufferSize}, cgh};
      cgh.parallel_for(
          WorkGroup::getNdRange(bucket.count_), [=] [[gnu::always_inline]] (sycl::nd_item<1> index) -> void {
            const typename WorkGroup::WorkItem work_item{index, bucket};
            SharedDerivative shared_matrix{shared_buffer, work_item.local_element_};
            if (work_item.isValid()) {
              Device::loadMatrixToShared(work_item, variable_residual_array.view(work_item.element_index_),
                                         shared_matrix);
            }
            work_item.barrier();
            Device::StaticMatrix<Real, SimulationControl::kConservedVariableNumber, Plan::kColumnsPerThread>
                derivative_columns;
            if (work_item.isValid()) {
              [[maybe_unused]] Real inverse_jacobian_determinant = 0.0_r;
              [[maybe_unused]] Device::MatrixView<const Real, VolumeElementTrait::kBasisFunctionNumber,
                                                  VolumeElementTrait::kBasisFunctionNumber> local_mass_matrix_inverse;
              if constexpr (IsAffine) {
                inverse_jacobian_determinant = affine_inverse_jacobian_determinant_array(work_item.bucketIndex(bucket));
              } else {
                local_mass_matrix_inverse = local_mass_matrix_inverse_array.view(work_item.bucketIndex(bucket));
              }
#pragma unroll
              for (Isize column_index = 0; column_index < Plan::kColumnsPerThread; column_index++) {
                const Isize basis_index = work_item.local_thread_ + column_index * WorkGroup::kThreadPerElement;
                if (basis_index < VolumeElementTrait::kBasisFunctionNumber) {
                  Device::StaticVector<Real, SimulationControl::kConservedVariableNumber> mass_sums;
                  if constexpr (IsAffine) {
                    MassOperatorDevice<VolumeElementTrait>::multiplySharedBySymmetricDenseColumn(
                        shared_matrix, reference_mass_matrix_inverse, basis_index, mass_sums);
#pragma unroll
                    for (Isize component = 0; component < SimulationControl::kConservedVariableNumber; component++) {
                      derivative_columns(component, column_index) = mass_sums(component) * inverse_jacobian_determinant;
                    }
                  } else {
                    Device::multiplySharedByMatrixColumn(shared_matrix, local_mass_matrix_inverse, basis_index,
                                                         mass_sums);
#pragma unroll
                    for (Isize component = 0; component < SimulationControl::kConservedVariableNumber; component++) {
                      derivative_columns(component, column_index) = mass_sums(component);
                    }
                  }
                }
              }
            }
            work_item.barrier();
            if (work_item.isValid()) {
#pragma unroll
              for (Isize column_index = 0; column_index < Plan::kColumnsPerThread; column_index++) {
                const Isize basis_index = work_item.local_thread_ + column_index * WorkGroup::kThreadPerElement;
                if (basis_index < VolumeElementTrait::kBasisFunctionNumber) {
#pragma unroll
                  for (Isize component = 0; component < SimulationControl::kConservedVariableNumber; component++) {
                    shared_matrix(component, basis_index) = derivative_columns(component, column_index);
                  }
                }
              }
            }
            work_item.barrier();
            [[maybe_unused]] Real local_volume = 0.0_r;
            Device::StaticVector<Real, SimulationControl::kConservedVariableNumber> local_integral;
            local_integral.setZero();
            if (work_item.isValid()) {
              [[maybe_unused]] Device::VectorView<const Real, VolumeElementTrait::kQuadratureNumber> weights;
              if constexpr (!IsAffine) {
                weights = weights_array.view(work_item.bucketIndex(bucket));
              }
              for (Isize quadrature_index = work_item.local_thread_;
                   quadrature_index < VolumeElementTrait::kQuadratureNumber;
                   quadrature_index += WorkGroup::kThreadPerElement) {
                const Real weight = [&]() -> Real {
                  if constexpr (IsAffine) {
                    return reference_quadrature_weight(quadrature_index);
                  } else {
                    return weights(quadrature_index);
                  }
                }();
                if constexpr (!IsAffine) {
                  local_volume += weight;
                }
                Device::StaticVector<Real, SimulationControl::kConservedVariableNumber> values;
                Device::multiplySharedByMatrixRow(shared_matrix, nodal_basis_function, quadrature_index, values);
#pragma unroll
                for (Isize component = 0; component < SimulationControl::kConservedVariableNumber; component++) {
                  local_integral(component) += weight * sycl::fabs(values(component));
                }
              }
            }
            work_item.barrier();
            SharedReduction shared_reduction{shared_buffer, work_item.local_element_};
            if (work_item.isValid()) {
#pragma unroll
              for (Isize component = 0; component < SimulationControl::kConservedVariableNumber; component++) {
                shared_reduction(component, work_item.local_thread_) = local_integral(component);
              }
              if constexpr (!IsAffine) {
                shared_reduction(SimulationControl::kConservedVariableNumber, work_item.local_thread_) = local_volume;
              }
            }
            work_item.barrier();
            for (Isize stride = WorkGroup::kThreadPerElement / 2; stride > 0; stride /= 2) {
              if (work_item.isValid() && work_item.local_thread_ < stride) {
#pragma unroll
                for (Isize row = 0; row < Plan::kReductionRows; row++) {
                  shared_reduction(row, work_item.local_thread_) +=
                      shared_reduction(row, work_item.local_thread_ + stride);
                }
              }
              work_item.barrier();
            }
            const Isize local_id = work_item.localId();
            if (local_id < SimulationControl::kConservedVariableNumber) {
              const Isize group_element_base = work_item.groupElementBase();
              Real group_sum = 0.0_r;
#pragma unroll
              for (Isize local_element = 0; local_element < WorkGroup::kElementBlock; local_element++) {
                if (group_element_base + local_element < bucket.count_) {
                  const SharedReduction element_reduction{shared_buffer, local_element};
                  if constexpr (IsAffine) {
                    group_sum += element_reduction(local_id, 0) * inverse_reference_volume;
                  } else {
                    group_sum += element_reduction(local_id, 0) /
                                 element_reduction(SimulationControl::kConservedVariableNumber, 0);
                  }
                }
              }
              partial_buffer_array.view(output_offset + work_item.groupId())(local_id) = group_sum;
            }
          });
    });
  }
}

template <typename VolumeElementTrait, typename SimulationControl>
inline void VolumeElementSolverDevice<VolumeElementTrait, SimulationControl>::computeVolumeElementMeanAbsoluteResidual(
    const VolumeElementMeshDevice<VolumeElementTrait>& volume_element_mesh,
    Device::Array<Real, SimulationControl::kConservedVariableNumber>& residual_partial_buffer, Isize& partial_offset) {
  if constexpr (SupportsAffineGeometry<VolumeElementTrait>) {
    volume_element_mesh.forEachAffineBucket([&](const ElementBucketRange bucket) -> void {
      if constexpr (IsFactorizedElement<VolumeElementTrait>) {
        this->computeAffineFactorizedVolumeElementMeanAbsoluteResidual(volume_element_mesh, residual_partial_buffer,
                                                                       partial_offset, bucket);
      } else if constexpr (IsSimplexElement<VolumeElementTrait>) {
        this->template computeDenseVolumeElementMeanAbsoluteResidual<true>(volume_element_mesh, residual_partial_buffer,
                                                                           partial_offset, bucket);
      } else {
        static_assert(false, "Unsupported affine-capable volume element.");
      }
    });
  }
  const ElementBucketRange non_affine_bucket = volume_element_mesh.nonAffineBucket();
  if (!non_affine_bucket.empty()) {
    if constexpr (UsesRecursiveWoodburyMassInverse<VolumeElementTrait>) {
      this->computeRecursiveWoodburyVolumeElementMeanAbsoluteResidual(volume_element_mesh, residual_partial_buffer,
                                                                      partial_offset, non_affine_bucket);
    } else {
      this->template computeDenseVolumeElementMeanAbsoluteResidual<false>(volume_element_mesh, residual_partial_buffer,
                                                                          partial_offset, non_affine_bucket);
    }
  }
}

template <typename SimulationControl>
inline void SolverDevice<SimulationControl>::computeMeanAbsoluteResidual(const MeshDevice<SimulationControl>& mesh,
                                                                         Solver<SimulationControl>& solver) {
  Isize required_partials = 0;
  auto add_bucket_partials = [&](const ElementBucketRange bucket) -> void {
    if (!bucket.empty()) {
      required_partials += (bucket.count_ + Device::kAoSoABlockSize - 1) / Device::kAoSoABlockSize;
    }
  };
  template for ([[maybe_unused]] const auto element_tag : ActiveVolumeElementTuple<SimulationControl>{}) {
    using VolumeElementTrait = decltype(element_tag)::type;
    const VolumeElementMeshDevice<VolumeElementTrait>& volume_element_mesh =
        mesh.*MeshDevice<SimulationControl>::template getVolumeElement<VolumeElementTrait>();
    if constexpr (SupportsAffineGeometry<VolumeElementTrait>) {
      volume_element_mesh.forEachAffineBucket(add_bucket_partials);
    }
    add_bucket_partials(volume_element_mesh.nonAffineBucket());
  }
  if (this->residual_partial_buffer_.size() < required_partials) {
    this->residual_partial_buffer_.resize(required_partials);
  }
  Isize partial_offset = 0;
  template for ([[maybe_unused]] const auto element_tag : ActiveVolumeElementTuple<SimulationControl>{}) {
    using VolumeElementTrait = decltype(element_tag)::type;
    VolumeElementSolverDevice<VolumeElementTrait, SimulationControl>& volume_element_solver =
        this->*getVolumeElement<VolumeElementTrait>();
    const VolumeElementMeshDevice<VolumeElementTrait>& volume_element_mesh =
        mesh.*MeshDevice<SimulationControl>::template getVolumeElement<VolumeElementTrait>();
    volume_element_solver.computeVolumeElementMeanAbsoluteResidual(volume_element_mesh, this->residual_partial_buffer_,
                                                                   partial_offset);
  }
  // Stage 2: deterministic single-work-group tree reduction across all work-group partial sums.
  constexpr Isize kReductionThreads{256};
  using SharedReduction = Device::SharedMatrix<Real, SimulationControl::kConservedVariableNumber, kReductionThreads, 1>;
  static_assert(SharedReduction::kBufferBytes <= kDeviceMaxSharedMemoryBytes,
                makeStaticAssertMessage("Mean-absolute-residual Stage 2 shared memory (", SharedReduction::kBufferBytes,
                                        " bytes) exceeds kDeviceMaxSharedMemoryBytes (", kDeviceMaxSharedMemoryBytes,
                                        " bytes)."));
  const Isize total_partials = partial_offset;
  const Device::ArrayView<const Real, SimulationControl::kConservedVariableNumber> partial_buffer_array =
      this->residual_partial_buffer_.view();
  const Device::DenseVectorView<Real, SimulationControl::kConservedVariableNumber> residual_view =
      this->residual_.view();
  queue.submit([&](sycl::handler& cgh) -> void {
    sycl::local_accessor<Real, 1> shared_buffer{sycl::range<1>{SharedReduction::kBufferSize}, cgh};
    cgh.parallel_for(
        sycl::nd_range<1>{sycl::range<1>{static_cast<std::size_t>(kReductionThreads)},
                          sycl::range<1>{static_cast<std::size_t>(kReductionThreads)}},
        [=] [[gnu::always_inline]] (sycl::nd_item<1> item) -> void {
          const Isize local_id = static_cast<Isize>(item.get_local_id(0));
          SharedReduction shared_reduction{shared_buffer, 0};
          Device::StaticVector<Real, SimulationControl::kConservedVariableNumber> accumulator;
          accumulator.setZero();
          for (Isize partial_index = local_id; partial_index < total_partials; partial_index += kReductionThreads) {
            const Device::VectorView<const Real, SimulationControl::kConservedVariableNumber> partial =
                partial_buffer_array.view(partial_index);
#pragma unroll
            for (Isize component = 0; component < SimulationControl::kConservedVariableNumber; component++) {
              accumulator(component) += partial(component);
            }
          }
#pragma unroll
          for (Isize component = 0; component < SimulationControl::kConservedVariableNumber; component++) {
            shared_reduction(component, local_id) = accumulator(component);
          }
          sycl::group_barrier(item.get_group());
          for (Isize stride = kReductionThreads / 2; stride > 0; stride /= 2) {
            if (local_id < stride) {
#pragma unroll
              for (Isize component = 0; component < SimulationControl::kConservedVariableNumber; component++) {
                shared_reduction(component, local_id) += shared_reduction(component, local_id + stride);
              }
            }
            sycl::group_barrier(item.get_group());
          }
          if (local_id < SimulationControl::kConservedVariableNumber) {
            residual_view(local_id) = shared_reduction(local_id, 0);
          }
        });
  });
  Utils::transferToHost(this->residual_, solver.residual_);
  solver.residual_ = solver.residual_ / static_cast<Real>(mesh.volume_element_number_);
}

template <typename VolumeElementTrait, typename SimulationControl>
inline void VolumeElementSolverDevice<VolumeElementTrait, SimulationControl>::transferVolumeElementCoefficientToDevice(
    const VolumeElementSolver<VolumeElementTrait, SimulationControl>& volume_element_solver) {
  Utils::transferToDevice(volume_element_solver.variable_basis_function_coefficient_,
                          this->variable_basis_function_coefficient_);
}

template <typename SimulationControl>
inline void SolverDevice<SimulationControl>::transferCoefficientToDevice(const Solver<SimulationControl>& solver) {
  template for ([[maybe_unused]] const auto element_tag : ActiveVolumeElementTuple<SimulationControl>{}) {
    using VolumeElementTrait = decltype(element_tag)::type;
    VolumeElementSolverDevice<VolumeElementTrait, SimulationControl>& volume_element_solver_device =
        this->*getVolumeElement<VolumeElementTrait>();
    const VolumeElementSolver<VolumeElementTrait, SimulationControl>& volume_element_solver =
        solver.*Solver<SimulationControl>::template getVolumeElement<VolumeElementTrait>();
    volume_element_solver_device.transferVolumeElementCoefficientToDevice(volume_element_solver);
  }
}

template <typename VolumeElementTrait, typename SimulationControl>
inline void VolumeElementSolverDevice<VolumeElementTrait, SimulationControl>::transferVolumeElementCoefficientToHost(
    VolumeElementSolver<VolumeElementTrait, SimulationControl>& volume_element_solver) {
  Utils::transferToHost(this->variable_basis_function_coefficient_,
                        volume_element_solver.variable_basis_function_coefficient_);
}

template <typename SimulationControl>
inline void SolverDevice<SimulationControl>::transferCoefficientToHost(Solver<SimulationControl>& solver) {
  template for ([[maybe_unused]] const auto element_tag : ActiveVolumeElementTuple<SimulationControl>{}) {
    using VolumeElementTrait = decltype(element_tag)::type;
    VolumeElementSolverDevice<VolumeElementTrait, SimulationControl>& volume_element_solver_device =
        this->*getVolumeElement<VolumeElementTrait>();
    VolumeElementSolver<VolumeElementTrait, SimulationControl>& volume_element_solver =
        solver.*Solver<SimulationControl>::template getVolumeElement<VolumeElementTrait>();
    volume_element_solver_device.transferVolumeElementCoefficientToHost(volume_element_solver);
  }
}

template <typename VolumeElementTrait, typename SimulationControl>
inline void VolumeElementSolverDevice<VolumeElementTrait, SimulationControl>::transferVolumeElementGradientToHost(
    VolumeElementSolver<VolumeElementTrait, SimulationControl>& volume_element_solver)
  requires IsNS<SimulationControl::kEquationModel>
{
  Utils::transferToHost(this->variable_gradient_basis_function_coefficient_,
                        volume_element_solver.variable_gradient_basis_function_coefficient_);
  if constexpr (SimulationControl::kViscousFlux == ViscousFluxEnum::BR2) {
    Utils::transferToHost(this->variable_volume_gradient_residual_,
                          volume_element_solver.variable_volume_gradient_residual_);
    Utils::transferToHost(this->variable_gradient_adjacency_quadrature_,
                          volume_element_solver.variable_gradient_adjacency_quadrature_);
  }
}

template <typename SimulationControl>
inline void SolverDevice<SimulationControl>::transferGradientToHost(Solver<SimulationControl>& solver)
  requires IsNS<SimulationControl::kEquationModel>
{
  template for ([[maybe_unused]] const auto element_tag : ActiveVolumeElementTuple<SimulationControl>{}) {
    using VolumeElementTrait = decltype(element_tag)::type;
    VolumeElementSolverDevice<VolumeElementTrait, SimulationControl>& volume_element_solver_device =
        this->*getVolumeElement<VolumeElementTrait>();
    VolumeElementSolver<VolumeElementTrait, SimulationControl>& volume_element_solver =
        solver.*Solver<SimulationControl>::template getVolumeElement<VolumeElementTrait>();
    volume_element_solver_device.transferVolumeElementGradientToHost(volume_element_solver);
  }
}
#endif  // SUBROSA_DG_GPU

template <typename SimulationControl>
inline void Solver<SimulationControl>::stepSolver(Mesh<SimulationControl>& mesh,
                                                  const SourceTerm<SimulationControl>& source_term,
                                                  const TimeIntegration<SimulationControl>& time_integration,
                                                  const bool store_residual) {
  this->copyBasisFunctionCoefficient();
  for (int i = 0; i < TimeIntegration<SimulationControl>::kStep; i++) {
    const Real stage_time = time_integration.getStageTime(i);
    this->rotateMesh(mesh, stage_time);
    if constexpr (SimulationControl::kBoundaryTime == BoundaryTimeEnum::TimeVarying) {
      this->updateBoundaryVariable(mesh, stage_time);
    }
    this->updateInterfaceVariable(mesh);
    if constexpr (IsNS<SimulationControl::kEquationModel>) {
      this->computeVolumeGradientQuadrature(mesh);
      this->computeAdjacencyGradientQuadrature(mesh);
      this->updateGradientBasisFunctionCoefficient(mesh);
      this->updateInterfaceVariableGradient(mesh);
    }
    this->computeVolumeQuadrature(mesh, source_term);
    this->computeAdjacencyQuadrature(mesh);
    const bool stage_store_residual = store_residual && (i == TimeIntegration<SimulationControl>::kStep - 1);
    this->updateBasisFunctionCoefficient(mesh, time_integration, i, stage_store_residual);
  }
}

#ifdef SUBROSA_DG_GPU
template <typename SimulationControl>
inline void SolverDevice<SimulationControl>::stepSolver(MeshDevice<SimulationControl>& mesh,
                                                        const SourceTermDevice<SimulationControl>& source_term,
                                                        const TimeIntegration<SimulationControl>& time_integration,
                                                        const bool store_residual) {
  this->copyBasisFunctionCoefficient();
  for (int i = 0; i < TimeIntegration<SimulationControl>::kStep; i++) {
    const Real stage_time = time_integration.getStageTime(i);
    this->rotateMesh(mesh, stage_time);
    if constexpr (SimulationControl::kBoundaryTime == BoundaryTimeEnum::TimeVarying) {
      this->updateBoundaryVariable(mesh, stage_time);
    }
    this->updateInterfaceVariable(mesh);
    if constexpr (IsNS<SimulationControl::kEquationModel>) {
      this->computeVolumeGradientQuadrature(mesh);
      this->computeAdjacencyGradientQuadrature(mesh);
      this->updateGradientBasisFunctionCoefficient(mesh);
      this->updateInterfaceVariableGradient(mesh);
    }
    this->computeVolumeQuadrature(mesh, source_term);
    this->computeAdjacencyQuadrature(mesh);
    const bool stage_store_residual = store_residual && (i == TimeIntegration<SimulationControl>::kStep - 1);
    this->updateBasisFunctionCoefficient(mesh, time_integration, i, stage_store_residual);
  }
}
#endif  // SUBROSA_DG_GPU

}  // namespace SubrosaDG

#endif  // SUBROSA_DG_TIME_INTEGRATION_CPP_

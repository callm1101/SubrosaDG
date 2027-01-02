/**
 * @file RiemannSolver.cpp
 * @brief The header file of SubrosaDG RiemannSolver.
 *
 * @author Yufei.Liu, Calm.Liu@outlook.com
 * @date 2027-01-02
 *
 * @version 0.1.0
 * @copyright Copyright (c) 2022 - 2027 by SubrosaDG developers. All rights reserved.
 * SubrosaDG is free software and is distributed under the MIT license.
 */

#ifndef SUBROSA_DG_RIEMANN_SOLVER_CPP_
#define SUBROSA_DG_RIEMANN_SOLVER_CPP_

#include <Eigen/Core>
#include <algorithm>
#include <cmath>
#ifdef SUBROSA_DG_GPU
#include <sycl/sycl.hpp>
#endif  // SUBROSA_DG_GPU

#include "Solver/PhysicalModel.cpp"
#include "Solver/VariableConvertor.cpp"
#include "Utils/BasicDataType.cpp"
#include "Utils/Concept.cpp"
#include "Utils/Enum.cpp"
#ifdef SUBROSA_DG_GPU
#include "Utils/MatrixDevice.cpp"
#endif  // SUBROSA_DG_GPU

namespace SubrosaDG {

template <typename SimulationControl>
struct RiemannWaveSolver {
  static void computeTRRSNormalState(const Real left_density, const Real left_normal_velocity,
                                     [[maybe_unused]] const Real left_internal_energy,
                                     [[maybe_unused]] const Real left_pressure, const Real right_density,
                                     const Real right_normal_velocity,
                                     [[maybe_unused]] const Real right_internal_energy,
                                     [[maybe_unused]] const Real right_pressure, const Real rotation_normal_velocity,
                                     bool& use_right_state, Real& star_density, Real& star_normal_velocity,
                                     Real& star_internal_energy, Real& star_pressure) {
    if constexpr (SimulationControl::kEquationOfState == EquationOfStateEnum::IdealGas) {
      const Real specific_heat_ratio = PhysicalModel<SimulationControl, PhysicalModelData>::getSpecificHeatRatio();
      const Real gamma_minus_one = specific_heat_ratio - 1.0_r;
      const Real pressure_exponent = gamma_minus_one / (2.0_r * specific_heat_ratio);
      const Real inverse_pressure_exponent = (2.0_r * specific_heat_ratio) / gamma_minus_one;
      const Real left_sound_speed =
          PhysicalModel<SimulationControl, PhysicalModelData>::computeSoundSpeedFromDensityPressure(left_density,
                                                                                                    left_pressure);
      const Real right_sound_speed =
          PhysicalModel<SimulationControl, PhysicalModelData>::computeSoundSpeedFromDensityPressure(right_density,
                                                                                                    right_pressure);
      const Real inverse_left_pressure_power = 1.0_r / Math::pow(left_pressure, pressure_exponent);
      const Real inverse_right_pressure_power = 1.0_r / Math::pow(right_pressure, pressure_exponent);
      const Real left_wave_weight = left_sound_speed * inverse_left_pressure_power;
      const Real right_wave_weight = right_sound_speed * inverse_right_pressure_power;
      const Real wave_weight_sum = left_wave_weight + right_wave_weight;
      const Real star_sound_numerator = left_sound_speed + right_sound_speed +
                                        0.5_r * gamma_minus_one * (left_normal_velocity - right_normal_velocity);
      star_pressure = Math::pow(star_sound_numerator / wave_weight_sum, inverse_pressure_exponent);
      // Express V* in antisymmetric form so stationary contacts satisfy V* = V_g without cancellation error.
      star_normal_velocity =
          0.5_r * (left_normal_velocity + right_normal_velocity) +
          (0.5_r * (right_wave_weight - left_wave_weight) * (left_normal_velocity - right_normal_velocity) +
           (2.0_r * left_sound_speed * right_sound_speed / gamma_minus_one) *
               (inverse_right_pressure_power - inverse_left_pressure_power)) /
              wave_weight_sum;
      const Real star_relative_normal_velocity = star_normal_velocity - rotation_normal_velocity;
      use_right_state = star_relative_normal_velocity < 0.0_r;
      const Real upwind_density = use_right_state ? right_density : left_density;
      const Real upwind_pressure = use_right_state ? right_pressure : left_pressure;
      star_density = upwind_density * Math::pow(star_pressure / upwind_pressure, 1.0_r / specific_heat_ratio);
      star_internal_energy = star_pressure / (gamma_minus_one * star_density);
    } else if constexpr (SimulationControl::kEquationOfState == EquationOfStateEnum::WeakCompressibleFluid) {
      const Real sound_speed =
          PhysicalModel<SimulationControl, PhysicalModelData>::computeSoundSpeedFromDensityPressure(0.0_r, 0.0_r);
      const Real inverse_sound_speed = 1.0_r / sound_speed;
      star_density = Math::sqrt(left_density * right_density *
                                Math::exp((left_normal_velocity - right_normal_velocity) * inverse_sound_speed));
      star_normal_velocity = (left_normal_velocity + right_normal_velocity) / 2.0_r +
                             Math::log(left_density / right_density) * sound_speed / 2.0_r;
      const Real star_relative_normal_velocity = star_normal_velocity - rotation_normal_velocity;
      use_right_state = star_relative_normal_velocity < 0.0_r;
      star_internal_energy = use_right_state ? right_internal_energy : left_internal_energy;
      star_pressure = PhysicalModel<SimulationControl, PhysicalModelData>::computePressureFromDensityInternalEnergy(
          star_density, star_internal_energy);
    } else {
      static_assert(false, "Unsupported EquationOfStateEnum.");
    }
  }

  static void computeVelocityInflowNormalState(const Real left_density, const Real left_normal_velocity,
                                               [[maybe_unused]] const Real left_internal_energy,
                                               [[maybe_unused]] const Real left_pressure,
                                               const Real right_normal_velocity, const Real right_internal_energy,
                                               const Real rotation_normal_velocity, bool& use_right_state,
                                               Real& boundary_density, Real& boundary_normal_velocity,
                                               Real& boundary_internal_energy, Real& boundary_pressure) {
    boundary_normal_velocity = right_normal_velocity;
    const Real normal_velocity_difference = left_normal_velocity - boundary_normal_velocity;
    const Real boundary_relative_normal_velocity = boundary_normal_velocity - rotation_normal_velocity;
    use_right_state = boundary_relative_normal_velocity <= 0.0_r;
    if constexpr (SimulationControl::kEquationOfState == EquationOfStateEnum::IdealGas) {
      const Real specific_heat_ratio = PhysicalModel<SimulationControl, PhysicalModelData>::getSpecificHeatRatio();
      const Real gamma_minus_one = specific_heat_ratio - 1.0_r;
      const Real left_sound_speed =
          PhysicalModel<SimulationControl, PhysicalModelData>::computeSoundSpeedFromDensityPressure(left_density,
                                                                                                    left_pressure);
      const Real sound_speed_ratio = 1.0_r + 0.5_r * gamma_minus_one * normal_velocity_difference / left_sound_speed;
      boundary_pressure = left_pressure * Math::pow(sound_speed_ratio, (2.0_r * specific_heat_ratio) / gamma_minus_one);
      if (use_right_state) {
        boundary_internal_energy = right_internal_energy;
        boundary_density = boundary_pressure / (gamma_minus_one * boundary_internal_energy);
      } else {
        boundary_density = left_density * Math::pow(boundary_pressure / left_pressure, 1.0_r / specific_heat_ratio);
        boundary_internal_energy = boundary_pressure / (gamma_minus_one * boundary_density);
      }
    } else if constexpr (SimulationControl::kEquationOfState == EquationOfStateEnum::WeakCompressibleFluid) {
      const Real sound_speed =
          PhysicalModel<SimulationControl, PhysicalModelData>::computeSoundSpeedFromDensityPressure(0.0_r, 0.0_r);
      boundary_density = left_density * Math::exp(normal_velocity_difference / sound_speed);
      boundary_internal_energy = use_right_state ? right_internal_energy : left_internal_energy;
      boundary_pressure = PhysicalModel<SimulationControl, PhysicalModelData>::computePressureFromDensityInternalEnergy(
          boundary_density, boundary_internal_energy);
    } else {
      static_assert(false, "Unsupported EquationOfStateEnum.");
    }
  }

  static void computePressureOutflowNormalState(const Real left_density, const Real left_normal_velocity,
                                                [[maybe_unused]] const Real left_internal_energy,
                                                [[maybe_unused]] const Real left_pressure,
                                                [[maybe_unused]] const Real right_density,
                                                const Real right_internal_energy, const Real right_pressure,
                                                const Real rotation_normal_velocity, bool& use_right_state,
                                                Real& boundary_density, Real& boundary_normal_velocity,
                                                Real& boundary_internal_energy, Real& boundary_pressure) {
    boundary_pressure = right_pressure;
    if constexpr (SimulationControl::kEquationOfState == EquationOfStateEnum::IdealGas) {
      const Real specific_heat_ratio = PhysicalModel<SimulationControl, PhysicalModelData>::getSpecificHeatRatio();
      const Real gamma_minus_one = specific_heat_ratio - 1.0_r;
      const Real left_sound_speed =
          PhysicalModel<SimulationControl, PhysicalModelData>::computeSoundSpeedFromDensityPressure(left_density,
                                                                                                    left_pressure);
      const Real pressure_ratio = boundary_pressure / left_pressure;
      const Real pressure_exponent = gamma_minus_one / (2.0_r * specific_heat_ratio);
      boundary_normal_velocity = left_normal_velocity + (2.0_r * left_sound_speed / gamma_minus_one) *
                                                            (1.0_r - Math::pow(pressure_ratio, pressure_exponent));
      const Real boundary_relative_normal_velocity = boundary_normal_velocity - rotation_normal_velocity;
      use_right_state = boundary_relative_normal_velocity < 0.0_r;
      if (use_right_state) {
        boundary_internal_energy = right_internal_energy;
        boundary_density = boundary_pressure / (gamma_minus_one * boundary_internal_energy);
      } else {
        boundary_density = left_density * Math::pow(pressure_ratio, 1.0_r / specific_heat_ratio);
        boundary_internal_energy = boundary_pressure / (gamma_minus_one * boundary_density);
      }
    } else if constexpr (SimulationControl::kEquationOfState == EquationOfStateEnum::WeakCompressibleFluid) {
      const Real sound_speed =
          PhysicalModel<SimulationControl, PhysicalModelData>::computeSoundSpeedFromDensityPressure(0.0_r, 0.0_r);
      boundary_density = right_density;
      boundary_normal_velocity = left_normal_velocity + sound_speed * Math::log(left_density / boundary_density);
      const Real boundary_relative_normal_velocity = boundary_normal_velocity - rotation_normal_velocity;
      use_right_state = boundary_relative_normal_velocity < 0.0_r;
      boundary_internal_energy = use_right_state ? right_internal_energy : left_internal_energy;
    } else {
      static_assert(false, "Unsupported EquationOfStateEnum.");
    }
  }
};

template <typename SimulationControl>
struct RiemannSolver {
  static void writeComputationalState(
      const Eigen::Vector<Real, SimulationControl::kDimension>& normal_vector,
      const Eigen::Ref<const Eigen::Vector<Real, SimulationControl::kDimension>>& left_velocity,
      const Real left_normal_velocity,
      const Eigen::Ref<const Eigen::Vector<Real, SimulationControl::kDimension>>& right_velocity,
      const Real right_normal_velocity, const bool use_right_state, const Real state_density,
      const Real state_normal_velocity, const Real state_internal_energy, const Real state_pressure,
      Eigen::Vector<Real, SimulationControl::kComputationalVariableNumber>& output_computational_variable) {
    Variable<SimulationControl>::template getScalar<ComputationalVariableEnum::Density>(output_computational_variable) =
        state_density;
    if (use_right_state) {
      Variable<SimulationControl>::template getVector<ComputationalVariableEnum::Velocity>(
          output_computational_variable) =
          right_velocity + (state_normal_velocity - right_normal_velocity) * normal_vector;
    } else {
      Variable<SimulationControl>::template getVector<ComputationalVariableEnum::Velocity>(
          output_computational_variable) =
          left_velocity + (state_normal_velocity - left_normal_velocity) * normal_vector;
    }
    Variable<SimulationControl>::template getScalar<ComputationalVariableEnum::InternalEnergy>(
        output_computational_variable) = state_internal_energy;
    Variable<SimulationControl>::template getScalar<ComputationalVariableEnum::Pressure>(
        output_computational_variable) = state_pressure;
  }

  static void computeRoeAverage(
      const Real left_density,
      const Eigen::Ref<const Eigen::Vector<Real, SimulationControl::kDimension>>& left_velocity,
      const Real left_internal_energy, const Real left_pressure, const Real right_density,
      const Eigen::Ref<const Eigen::Vector<Real, SimulationControl::kDimension>>& right_velocity,
      const Real right_internal_energy, const Real right_pressure, Real& roe_density,
      Eigen::Vector<Real, SimulationControl::kDimension>& roe_velocity, Real& roe_total_enthalpy,
      Real& roe_kinetic_energy, Real& roe_sound_speed_squared, Real& roe_sound_speed)
    requires(SimulationControl::kEquationOfState == EquationOfStateEnum::IdealGas &&
             IsCompressible<SimulationControl::kEquationModel>)
  {
    const Real left_sqrt_density = std::sqrt(left_density);
    const Real right_sqrt_density = std::sqrt(right_density);
    roe_density = left_sqrt_density * right_sqrt_density;
    const Real inverse_sqrt_density_sum = 1.0_r / (left_sqrt_density + right_sqrt_density);
    roe_velocity = (left_sqrt_density * left_velocity + right_sqrt_density * right_velocity) * inverse_sqrt_density_sum;
    const Real left_total_enthalpy =
        left_internal_energy + left_velocity.squaredNorm() / 2.0_r + left_pressure / left_density;
    const Real right_total_enthalpy =
        right_internal_energy + right_velocity.squaredNorm() / 2.0_r + right_pressure / right_density;
    roe_total_enthalpy = (left_sqrt_density * left_total_enthalpy + right_sqrt_density * right_total_enthalpy) *
                         inverse_sqrt_density_sum;
    const Real specific_heat_ratio = PhysicalModel<SimulationControl, PhysicalModelData>::getSpecificHeatRatio();
    roe_kinetic_energy = roe_velocity.squaredNorm() / 2.0_r;
    roe_sound_speed_squared = (specific_heat_ratio - 1.0_r) * (roe_total_enthalpy - roe_kinetic_energy);
    roe_sound_speed = std::sqrt(roe_sound_speed_squared);
  }

  static void computeHLLCWaveSpeeds(
      const Eigen::Vector<Real, SimulationControl::kDimension>& normal_vector,
      const Eigen::Vector<Real, SimulationControl::kDimension>& quadrature_node_rotation_velocity,
      const Eigen::Vector<Real, SimulationControl::kComputationalVariableNumber>&
          left_quadrature_node_computational_variable,
      const Eigen::Vector<Real, SimulationControl::kComputationalVariableNumber>&
          right_quadrature_node_computational_variable,
      Real& left_wave_speed, Real& right_wave_speed)
    requires(SimulationControl::kEquationOfState == EquationOfStateEnum::IdealGas &&
             IsCompressible<SimulationControl::kEquationModel>)
  {
    const Real left_density = Variable<SimulationControl>::template getScalar<ComputationalVariableEnum::Density>(
        left_quadrature_node_computational_variable);
    const Real right_density = Variable<SimulationControl>::template getScalar<ComputationalVariableEnum::Density>(
        right_quadrature_node_computational_variable);
    const Eigen::Ref<const Eigen::Vector<Real, SimulationControl::kDimension>> left_velocity =
        Variable<SimulationControl>::template getVector<ComputationalVariableEnum::Velocity>(
            left_quadrature_node_computational_variable);
    const Eigen::Ref<const Eigen::Vector<Real, SimulationControl::kDimension>> right_velocity =
        Variable<SimulationControl>::template getVector<ComputationalVariableEnum::Velocity>(
            right_quadrature_node_computational_variable);
    const Real left_internal_energy =
        Variable<SimulationControl>::template getScalar<ComputationalVariableEnum::InternalEnergy>(
            left_quadrature_node_computational_variable);
    const Real right_internal_energy =
        Variable<SimulationControl>::template getScalar<ComputationalVariableEnum::InternalEnergy>(
            right_quadrature_node_computational_variable);
    const Real left_pressure = Variable<SimulationControl>::template getScalar<ComputationalVariableEnum::Pressure>(
        left_quadrature_node_computational_variable);
    const Real right_pressure = Variable<SimulationControl>::template getScalar<ComputationalVariableEnum::Pressure>(
        right_quadrature_node_computational_variable);
    Real roe_density = 0.0_r;
    Eigen::Vector<Real, SimulationControl::kDimension> roe_velocity;
    Real roe_total_enthalpy = 0.0_r;
    Real roe_kinetic_energy = 0.0_r;
    Real roe_sound_speed_squared = 0.0_r;
    Real roe_sound_speed = 0.0_r;
    computeRoeAverage(left_density, left_velocity, left_internal_energy, left_pressure, right_density, right_velocity,
                      right_internal_energy, right_pressure, roe_density, roe_velocity, roe_total_enthalpy,
                      roe_kinetic_energy, roe_sound_speed_squared, roe_sound_speed);
    const Real rotation_normal_velocity = quadrature_node_rotation_velocity.transpose() * normal_vector;
    const Real roe_normal_velocity = roe_velocity.transpose() * normal_vector;
    const Real left_sound_speed =
        PhysicalModel<SimulationControl, PhysicalModelData>::computeSoundSpeedFromDensityPressure(left_density,
                                                                                                  left_pressure);
    const Real right_sound_speed =
        PhysicalModel<SimulationControl, PhysicalModelData>::computeSoundSpeedFromDensityPressure(right_density,
                                                                                                  right_pressure);
    const Eigen::Vector<Real, SimulationControl::kDimension> left_relative_velocity =
        left_velocity - quadrature_node_rotation_velocity;
    const Eigen::Vector<Real, SimulationControl::kDimension> right_relative_velocity =
        right_velocity - quadrature_node_rotation_velocity;
    const Real left_relative_normal_velocity = left_relative_velocity.transpose() * normal_vector;
    const Real right_relative_normal_velocity = right_relative_velocity.transpose() * normal_vector;
    left_wave_speed = std::min(left_relative_normal_velocity - left_sound_speed,
                               roe_normal_velocity - rotation_normal_velocity - roe_sound_speed);
    right_wave_speed = std::max(right_relative_normal_velocity + right_sound_speed,
                                roe_normal_velocity - rotation_normal_velocity + roe_sound_speed);
  }

  static void computeHLLCStarVariable(
      const Eigen::Vector<Real, SimulationControl::kDimension>& normal_vector,
      const Eigen::Vector<Real, SimulationControl::kDimension>& quadrature_node_rotation_velocity,
      const Eigen::Vector<Real, SimulationControl::kComputationalVariableNumber>&
          left_quadrature_node_computational_variable,
      const Eigen::Vector<Real, SimulationControl::kComputationalVariableNumber>&
          right_quadrature_node_computational_variable,
      const Real left_wave_speed, const Real right_wave_speed, Real& contact_wave_speed, Real& contact_pressure,
      Eigen::Vector<Real, SimulationControl::kConservedVariableNumber>& contact_conserved_variable)
    requires(SimulationControl::kEquationOfState == EquationOfStateEnum::IdealGas &&
             IsCompressible<SimulationControl::kEquationModel>)
  {
    const Real left_density = Variable<SimulationControl>::template getScalar<ComputationalVariableEnum::Density>(
        left_quadrature_node_computational_variable);
    const Real right_density = Variable<SimulationControl>::template getScalar<ComputationalVariableEnum::Density>(
        right_quadrature_node_computational_variable);
    const Eigen::Ref<const Eigen::Vector<Real, SimulationControl::kDimension>> left_velocity =
        Variable<SimulationControl>::template getVector<ComputationalVariableEnum::Velocity>(
            left_quadrature_node_computational_variable);
    const Eigen::Ref<const Eigen::Vector<Real, SimulationControl::kDimension>> right_velocity =
        Variable<SimulationControl>::template getVector<ComputationalVariableEnum::Velocity>(
            right_quadrature_node_computational_variable);
    const Real left_pressure = Variable<SimulationControl>::template getScalar<ComputationalVariableEnum::Pressure>(
        left_quadrature_node_computational_variable);
    const Real right_pressure = Variable<SimulationControl>::template getScalar<ComputationalVariableEnum::Pressure>(
        right_quadrature_node_computational_variable);
    const Real left_total_energy =
        Variable<SimulationControl>::template getScalar<ComputationalVariableEnum::InternalEnergy>(
            left_quadrature_node_computational_variable) +
        left_velocity.squaredNorm() / 2.0_r;
    const Real right_total_energy =
        Variable<SimulationControl>::template getScalar<ComputationalVariableEnum::InternalEnergy>(
            right_quadrature_node_computational_variable) +
        right_velocity.squaredNorm() / 2.0_r;
    const Real rotation_normal_velocity = quadrature_node_rotation_velocity.transpose() * normal_vector;
    const Eigen::Vector<Real, SimulationControl::kDimension> left_relative_velocity =
        left_velocity - quadrature_node_rotation_velocity;
    const Eigen::Vector<Real, SimulationControl::kDimension> right_relative_velocity =
        right_velocity - quadrature_node_rotation_velocity;
    const Real left_relative_normal_velocity = left_relative_velocity.transpose() * normal_vector;
    const Real right_relative_normal_velocity = right_relative_velocity.transpose() * normal_vector;
    contact_wave_speed =
        (right_density * right_relative_normal_velocity * (right_wave_speed - right_relative_normal_velocity) -
         left_density * left_relative_normal_velocity * (left_wave_speed - left_relative_normal_velocity) +
         left_pressure - right_pressure) /
        (right_density * (right_wave_speed - right_relative_normal_velocity) -
         left_density * (left_wave_speed - left_relative_normal_velocity));
    contact_pressure = left_density * (left_relative_normal_velocity - left_wave_speed) *
                           (left_relative_normal_velocity - contact_wave_speed) +
                       left_pressure;
    // The pressure jump times the mesh normal velocity converts the pressure work to the inertial frame.
    if (contact_wave_speed >= 0.0_r) {
      Variable<SimulationControl>::template getScalar<ConservedVariableEnum::Density>(contact_conserved_variable) =
          (left_wave_speed - left_relative_normal_velocity) * left_density;
      Variable<SimulationControl>::template getVector<ConservedVariableEnum::Momentum>(contact_conserved_variable) =
          (left_wave_speed - left_relative_normal_velocity) * left_density * left_velocity +
          (contact_pressure - left_pressure) * normal_vector;
      Variable<SimulationControl>::template getScalar<ConservedVariableEnum::DensityTotalEnergy>(
          contact_conserved_variable) =
          (left_wave_speed - left_relative_normal_velocity) * left_density * left_total_energy -
          left_pressure * left_relative_normal_velocity + contact_pressure * contact_wave_speed +
          (contact_pressure - left_pressure) * rotation_normal_velocity;
      contact_conserved_variable *= 1.0_r / (left_wave_speed - contact_wave_speed);
    } else {
      Variable<SimulationControl>::template getScalar<ConservedVariableEnum::Density>(contact_conserved_variable) =
          (right_wave_speed - right_relative_normal_velocity) * right_density;
      Variable<SimulationControl>::template getVector<ConservedVariableEnum::Momentum>(contact_conserved_variable) =
          (right_wave_speed - right_relative_normal_velocity) * right_density * right_velocity +
          (contact_pressure - right_pressure) * normal_vector;
      Variable<SimulationControl>::template getScalar<ConservedVariableEnum::DensityTotalEnergy>(
          contact_conserved_variable) =
          (right_wave_speed - right_relative_normal_velocity) * right_density * right_total_energy -
          right_pressure * right_relative_normal_velocity + contact_pressure * contact_wave_speed +
          (contact_pressure - right_pressure) * rotation_normal_velocity;
      contact_conserved_variable *= 1.0_r / (right_wave_speed - contact_wave_speed);
    }
  }

  static void computeRoeDissipation(
      const Eigen::Vector<Real, SimulationControl::kDimension>& normal_vector,
      const Eigen::Vector<Real, SimulationControl::kDimension>& quadrature_node_rotation_velocity,
      const Eigen::Vector<Real, SimulationControl::kComputationalVariableNumber>&
          left_quadrature_node_computational_variable,
      const Eigen::Vector<Real, SimulationControl::kComputationalVariableNumber>&
          right_quadrature_node_computational_variable,
      Eigen::Vector<Real, SimulationControl::kConservedVariableNumber>& roe_dissipation)
    requires(SimulationControl::kEquationOfState == EquationOfStateEnum::IdealGas &&
             IsCompressible<SimulationControl::kEquationModel>)
  {
    const Real left_density = Variable<SimulationControl>::template getScalar<ComputationalVariableEnum::Density>(
        left_quadrature_node_computational_variable);
    const Real right_density = Variable<SimulationControl>::template getScalar<ComputationalVariableEnum::Density>(
        right_quadrature_node_computational_variable);
    const Eigen::Ref<const Eigen::Vector<Real, SimulationControl::kDimension>> left_velocity =
        Variable<SimulationControl>::template getVector<ComputationalVariableEnum::Velocity>(
            left_quadrature_node_computational_variable);
    const Eigen::Ref<const Eigen::Vector<Real, SimulationControl::kDimension>> right_velocity =
        Variable<SimulationControl>::template getVector<ComputationalVariableEnum::Velocity>(
            right_quadrature_node_computational_variable);
    const Real left_internal_energy =
        Variable<SimulationControl>::template getScalar<ComputationalVariableEnum::InternalEnergy>(
            left_quadrature_node_computational_variable);
    const Real right_internal_energy =
        Variable<SimulationControl>::template getScalar<ComputationalVariableEnum::InternalEnergy>(
            right_quadrature_node_computational_variable);
    const Real left_pressure = Variable<SimulationControl>::template getScalar<ComputationalVariableEnum::Pressure>(
        left_quadrature_node_computational_variable);
    const Real right_pressure = Variable<SimulationControl>::template getScalar<ComputationalVariableEnum::Pressure>(
        right_quadrature_node_computational_variable);
    Real roe_density = 0.0_r;
    Eigen::Vector<Real, SimulationControl::kDimension> roe_velocity;
    Real roe_total_enthalpy = 0.0_r;
    Real roe_kinetic_energy = 0.0_r;
    Real roe_sound_speed_squared = 0.0_r;
    Real roe_sound_speed = 0.0_r;
    computeRoeAverage(left_density, left_velocity, left_internal_energy, left_pressure, right_density, right_velocity,
                      right_internal_energy, right_pressure, roe_density, roe_velocity, roe_total_enthalpy,
                      roe_kinetic_energy, roe_sound_speed_squared, roe_sound_speed);
    const Real roe_normal_velocity = roe_velocity.dot(normal_vector);
    const Real rotation_normal_velocity = quadrature_node_rotation_velocity.dot(normal_vector);
    const Real roe_relative_normal_velocity = roe_normal_velocity - rotation_normal_velocity;
    const Real delta_density = right_density - left_density;
    const Eigen::Vector<Real, SimulationControl::kDimension> delta_velocity = right_velocity - left_velocity;
    const Real delta_pressure = right_pressure - left_pressure;
    const Real delta_normal_velocity = delta_velocity.dot(normal_vector);
    const Real harten_delta = roe_sound_speed / 20.0_r;
    const Real lambda_minus = roe_relative_normal_velocity - roe_sound_speed;
    const Real lambda_plus = roe_relative_normal_velocity + roe_sound_speed;
    const Real abs_lambda_minus =
        std::fabs(lambda_minus) > harten_delta
            ? std::fabs(lambda_minus)
            : (lambda_minus * lambda_minus + harten_delta * harten_delta) / (2.0_r * harten_delta);
    const Real abs_lambda_contact = std::fabs(roe_relative_normal_velocity);
    const Real abs_lambda_plus =
        std::fabs(lambda_plus) > harten_delta
            ? std::fabs(lambda_plus)
            : (lambda_plus * lambda_plus + harten_delta * harten_delta) / (2.0_r * harten_delta);
    const Real inverse_roe_sound_speed_squared = 1.0_r / roe_sound_speed_squared;
    const Real half_inverse_roe_sound_speed_squared = 0.5_r * inverse_roe_sound_speed_squared;
    const Real coeff_minus = abs_lambda_minus *
                             (delta_pressure - roe_density * roe_sound_speed * delta_normal_velocity) *
                             half_inverse_roe_sound_speed_squared;
    const Real coeff_entropy = abs_lambda_contact * (delta_density - delta_pressure * inverse_roe_sound_speed_squared);
    const Real coeff_plus = abs_lambda_plus * (delta_pressure + roe_density * roe_sound_speed * delta_normal_velocity) *
                            half_inverse_roe_sound_speed_squared;
    NormalFlux<SimulationControl>::template getScalar<ConservedVariableEnum::Density>(roe_dissipation) =
        coeff_minus + coeff_entropy + coeff_plus;
    NormalFlux<SimulationControl>::template getVector<ConservedVariableEnum::Momentum>(roe_dissipation) =
        coeff_minus * (roe_velocity - roe_sound_speed * normal_vector) + coeff_entropy * roe_velocity +
        coeff_plus * (roe_velocity + roe_sound_speed * normal_vector);
    NormalFlux<SimulationControl>::template getScalar<ConservedVariableEnum::DensityTotalEnergy>(roe_dissipation) =
        coeff_minus * (roe_total_enthalpy - roe_sound_speed * roe_normal_velocity) +
        coeff_entropy * roe_kinetic_energy + coeff_plus * (roe_total_enthalpy + roe_sound_speed * roe_normal_velocity);
    if constexpr (SimulationControl::kDimension >= 2) {
      const Real coeff_shear = abs_lambda_contact * roe_density;
      NormalFlux<SimulationControl>::template getVector<ConservedVariableEnum::Momentum>(roe_dissipation) +=
          coeff_shear * (delta_velocity - delta_normal_velocity * normal_vector);
      NormalFlux<SimulationControl>::template getScalar<ConservedVariableEnum::DensityTotalEnergy>(roe_dissipation) +=
          coeff_shear * (roe_velocity.dot(delta_velocity) - roe_normal_velocity * delta_normal_velocity);
    }
  }

  static void computeTRRSVariable(
      const Eigen::Vector<Real, SimulationControl::kDimension>& normal_vector,
      const Eigen::Vector<Real, SimulationControl::kDimension>& quadrature_node_rotation_velocity,
      const Eigen::Vector<Real, SimulationControl::kComputationalVariableNumber>&
          left_quadrature_node_computational_variable,
      const Eigen::Vector<Real, SimulationControl::kComputationalVariableNumber>&
          right_quadrature_node_computational_variable,
      Eigen::Vector<Real, SimulationControl::kComputationalVariableNumber>&
          star_quadrature_node_computational_variable) {
    const Real left_density = Variable<SimulationControl>::template getScalar<ComputationalVariableEnum::Density>(
        left_quadrature_node_computational_variable);
    const Real right_density = Variable<SimulationControl>::template getScalar<ComputationalVariableEnum::Density>(
        right_quadrature_node_computational_variable);
    const Eigen::Ref<const Eigen::Vector<Real, SimulationControl::kDimension>> left_velocity =
        Variable<SimulationControl>::template getVector<ComputationalVariableEnum::Velocity>(
            left_quadrature_node_computational_variable);
    const Eigen::Ref<const Eigen::Vector<Real, SimulationControl::kDimension>> right_velocity =
        Variable<SimulationControl>::template getVector<ComputationalVariableEnum::Velocity>(
            right_quadrature_node_computational_variable);
    const Real left_internal_energy =
        Variable<SimulationControl>::template getScalar<ComputationalVariableEnum::InternalEnergy>(
            left_quadrature_node_computational_variable);
    const Real right_internal_energy =
        Variable<SimulationControl>::template getScalar<ComputationalVariableEnum::InternalEnergy>(
            right_quadrature_node_computational_variable);
    const Real left_pressure = Variable<SimulationControl>::template getScalar<ComputationalVariableEnum::Pressure>(
        left_quadrature_node_computational_variable);
    const Real right_pressure = Variable<SimulationControl>::template getScalar<ComputationalVariableEnum::Pressure>(
        right_quadrature_node_computational_variable);
    const Real left_normal_velocity = left_velocity.dot(normal_vector);
    const Real right_normal_velocity = right_velocity.dot(normal_vector);
    const Real rotation_normal_velocity = quadrature_node_rotation_velocity.dot(normal_vector);
    bool use_right_state = false;
    Real star_density = 0.0_r;
    Real star_normal_velocity = 0.0_r;
    Real star_internal_energy = 0.0_r;
    Real star_pressure = 0.0_r;
    RiemannWaveSolver<SimulationControl>::computeTRRSNormalState(
        left_density, left_normal_velocity, left_internal_energy, left_pressure, right_density, right_normal_velocity,
        right_internal_energy, right_pressure, rotation_normal_velocity, use_right_state, star_density,
        star_normal_velocity, star_internal_energy, star_pressure);
    writeComputationalState(normal_vector, left_velocity, left_normal_velocity, right_velocity, right_normal_velocity,
                            use_right_state, star_density, star_normal_velocity, star_internal_energy, star_pressure,
                            star_quadrature_node_computational_variable);
  }

  static void computeVelocityInflowVariable(
      const Eigen::Vector<Real, SimulationControl::kDimension>& normal_vector,
      const Eigen::Vector<Real, SimulationControl::kDimension>& quadrature_node_rotation_velocity,
      const Eigen::Vector<Real, SimulationControl::kComputationalVariableNumber>&
          left_quadrature_node_computational_variable,
      const Eigen::Vector<Real, SimulationControl::kComputationalVariableNumber>&
          right_quadrature_node_computational_variable,
      Eigen::Vector<Real, SimulationControl::kComputationalVariableNumber>&
          boundary_quadrature_node_computational_variable) {
    const Real left_density = Variable<SimulationControl>::template getScalar<ComputationalVariableEnum::Density>(
        left_quadrature_node_computational_variable);
    const Eigen::Ref<const Eigen::Vector<Real, SimulationControl::kDimension>> left_velocity =
        Variable<SimulationControl>::template getVector<ComputationalVariableEnum::Velocity>(
            left_quadrature_node_computational_variable);
    const Eigen::Ref<const Eigen::Vector<Real, SimulationControl::kDimension>> right_velocity =
        Variable<SimulationControl>::template getVector<ComputationalVariableEnum::Velocity>(
            right_quadrature_node_computational_variable);
    const Real left_internal_energy =
        Variable<SimulationControl>::template getScalar<ComputationalVariableEnum::InternalEnergy>(
            left_quadrature_node_computational_variable);
    const Real right_internal_energy =
        Variable<SimulationControl>::template getScalar<ComputationalVariableEnum::InternalEnergy>(
            right_quadrature_node_computational_variable);
    const Real left_pressure = Variable<SimulationControl>::template getScalar<ComputationalVariableEnum::Pressure>(
        left_quadrature_node_computational_variable);
    const Real left_normal_velocity = left_velocity.dot(normal_vector);
    const Real right_normal_velocity = right_velocity.dot(normal_vector);
    const Real rotation_normal_velocity = quadrature_node_rotation_velocity.dot(normal_vector);
    bool use_right_state = false;
    Real boundary_density = 0.0_r;
    Real boundary_normal_velocity = 0.0_r;
    Real boundary_internal_energy = 0.0_r;
    Real boundary_pressure = 0.0_r;
    RiemannWaveSolver<SimulationControl>::computeVelocityInflowNormalState(
        left_density, left_normal_velocity, left_internal_energy, left_pressure, right_normal_velocity,
        right_internal_energy, rotation_normal_velocity, use_right_state, boundary_density, boundary_normal_velocity,
        boundary_internal_energy, boundary_pressure);
    writeComputationalState(normal_vector, left_velocity, left_normal_velocity, right_velocity, right_normal_velocity,
                            use_right_state, boundary_density, boundary_normal_velocity, boundary_internal_energy,
                            boundary_pressure, boundary_quadrature_node_computational_variable);
  }

  static void computePressureOutflowVariable(
      const Eigen::Vector<Real, SimulationControl::kDimension>& normal_vector,
      const Eigen::Vector<Real, SimulationControl::kDimension>& quadrature_node_rotation_velocity,
      const Eigen::Vector<Real, SimulationControl::kComputationalVariableNumber>&
          left_quadrature_node_computational_variable,
      const Eigen::Vector<Real, SimulationControl::kComputationalVariableNumber>&
          right_quadrature_node_computational_variable,
      Eigen::Vector<Real, SimulationControl::kComputationalVariableNumber>&
          boundary_quadrature_node_computational_variable) {
    const Real left_density = Variable<SimulationControl>::template getScalar<ComputationalVariableEnum::Density>(
        left_quadrature_node_computational_variable);
    const Real right_density = Variable<SimulationControl>::template getScalar<ComputationalVariableEnum::Density>(
        right_quadrature_node_computational_variable);
    const Eigen::Ref<const Eigen::Vector<Real, SimulationControl::kDimension>> left_velocity =
        Variable<SimulationControl>::template getVector<ComputationalVariableEnum::Velocity>(
            left_quadrature_node_computational_variable);
    const Eigen::Ref<const Eigen::Vector<Real, SimulationControl::kDimension>> right_velocity =
        Variable<SimulationControl>::template getVector<ComputationalVariableEnum::Velocity>(
            right_quadrature_node_computational_variable);
    const Real left_internal_energy =
        Variable<SimulationControl>::template getScalar<ComputationalVariableEnum::InternalEnergy>(
            left_quadrature_node_computational_variable);
    const Real right_internal_energy =
        Variable<SimulationControl>::template getScalar<ComputationalVariableEnum::InternalEnergy>(
            right_quadrature_node_computational_variable);
    const Real left_pressure = Variable<SimulationControl>::template getScalar<ComputationalVariableEnum::Pressure>(
        left_quadrature_node_computational_variable);
    const Real right_pressure = Variable<SimulationControl>::template getScalar<ComputationalVariableEnum::Pressure>(
        right_quadrature_node_computational_variable);
    const Real left_normal_velocity = left_velocity.dot(normal_vector);
    const Real right_normal_velocity = right_velocity.dot(normal_vector);
    const Real rotation_normal_velocity = quadrature_node_rotation_velocity.dot(normal_vector);
    bool use_right_state = false;
    Real boundary_density = 0.0_r;
    Real boundary_normal_velocity = 0.0_r;
    Real boundary_internal_energy = 0.0_r;
    Real boundary_pressure = 0.0_r;
    RiemannWaveSolver<SimulationControl>::computePressureOutflowNormalState(
        left_density, left_normal_velocity, left_internal_energy, left_pressure, right_density, right_internal_energy,
        right_pressure, rotation_normal_velocity, use_right_state, boundary_density, boundary_normal_velocity,
        boundary_internal_energy, boundary_pressure);
    writeComputationalState(normal_vector, left_velocity, left_normal_velocity, right_velocity, right_normal_velocity,
                            use_right_state, boundary_density, boundary_normal_velocity, boundary_internal_energy,
                            boundary_pressure, boundary_quadrature_node_computational_variable);
  }
};

#ifdef SUBROSA_DG_GPU
template <typename SimulationControl>
struct RiemannSolverDevice {
  static void writeComputationalState(
      const Device::VectorView<const Real, SimulationControl::kDimension> normal_vector,
      const Device::DenseVectorView<const Real, SimulationControl::kDimension> left_velocity,
      const Real left_normal_velocity,
      const Device::DenseVectorView<const Real, SimulationControl::kDimension> right_velocity,
      const Real right_normal_velocity, const bool use_right_state, const Real state_density,
      const Real state_normal_velocity, const Real state_internal_energy, const Real state_pressure,
      Device::StaticVector<Real, SimulationControl::kComputationalVariableNumber>& output_computational_variable) {
    VariableDevice<SimulationControl>::template getScalar<ComputationalVariableEnum::Density>(
        output_computational_variable) = state_density;
    const Device::DenseVectorView<Real, SimulationControl::kDimension> output_velocity =
        VariableDevice<SimulationControl>::template getVector<ComputationalVariableEnum::Velocity>(
            output_computational_variable);
    if (use_right_state) {
      for (Isize m = 0; m < SimulationControl::kDimension; m++) {
        output_velocity(m) = right_velocity(m) + (state_normal_velocity - right_normal_velocity) * normal_vector(m);
      }
    } else {
      for (Isize m = 0; m < SimulationControl::kDimension; m++) {
        output_velocity(m) = left_velocity(m) + (state_normal_velocity - left_normal_velocity) * normal_vector(m);
      }
    }
    VariableDevice<SimulationControl>::template getScalar<ComputationalVariableEnum::InternalEnergy>(
        output_computational_variable) = state_internal_energy;
    VariableDevice<SimulationControl>::template getScalar<ComputationalVariableEnum::Pressure>(
        output_computational_variable) = state_pressure;
  }

  static void computeRoeAverage(const Real left_density,
                                const Device::DenseVectorView<const Real, SimulationControl::kDimension> left_velocity,
                                const Real left_internal_energy, const Real left_pressure, const Real right_density,
                                const Device::DenseVectorView<const Real, SimulationControl::kDimension> right_velocity,
                                const Real right_internal_energy, const Real right_pressure, Real& roe_density,
                                Device::StaticVector<Real, SimulationControl::kDimension>& roe_velocity,
                                Real& roe_total_enthalpy, Real& roe_kinetic_energy, Real& roe_sound_speed_squared,
                                Real& roe_sound_speed)
    requires(SimulationControl::kEquationOfState == EquationOfStateEnum::IdealGas &&
             IsCompressible<SimulationControl::kEquationModel>)
  {
    const Real left_sqrt_density = sycl::sqrt(left_density);
    const Real right_sqrt_density = sycl::sqrt(right_density);
    roe_density = left_sqrt_density * right_sqrt_density;
    const Real inverse_sqrt_density_sum = 1.0_r / (left_sqrt_density + right_sqrt_density);
    for (Isize m = 0; m < SimulationControl::kDimension; m++) {
      roe_velocity(m) =
          (left_sqrt_density * left_velocity(m) + right_sqrt_density * right_velocity(m)) * inverse_sqrt_density_sum;
    }
    const Real left_total_enthalpy =
        left_internal_energy + left_velocity.squaredNorm() / 2.0_r + left_pressure / left_density;
    const Real right_total_enthalpy =
        right_internal_energy + right_velocity.squaredNorm() / 2.0_r + right_pressure / right_density;
    roe_total_enthalpy = (left_sqrt_density * left_total_enthalpy + right_sqrt_density * right_total_enthalpy) *
                         inverse_sqrt_density_sum;
    const Real specific_heat_ratio = PhysicalModel<SimulationControl, PhysicalModelData>::getSpecificHeatRatio();
    roe_kinetic_energy = roe_velocity.squaredNorm() / 2.0_r;
    roe_sound_speed_squared = (specific_heat_ratio - 1.0_r) * (roe_total_enthalpy - roe_kinetic_energy);
    roe_sound_speed = sycl::sqrt(roe_sound_speed_squared);
  }

  static void computeHLLCWaveSpeeds(
      const Device::VectorView<const Real, SimulationControl::kDimension> normal_vector,
      const Device::StaticVector<Real, SimulationControl::kDimension>& quadrature_node_rotation_velocity,
      const Device::StaticVector<Real, SimulationControl::kComputationalVariableNumber>&
          left_quadrature_node_computational_variable,
      const Device::StaticVector<Real, SimulationControl::kComputationalVariableNumber>&
          right_quadrature_node_computational_variable,
      Real& left_wave_speed, Real& right_wave_speed)
    requires(SimulationControl::kEquationOfState == EquationOfStateEnum::IdealGas &&
             IsCompressible<SimulationControl::kEquationModel>)
  {
    const Real left_density = VariableDevice<SimulationControl>::template getScalar<ComputationalVariableEnum::Density>(
        left_quadrature_node_computational_variable);
    const Real right_density =
        VariableDevice<SimulationControl>::template getScalar<ComputationalVariableEnum::Density>(
            right_quadrature_node_computational_variable);
    const Device::DenseVectorView<const Real, SimulationControl::kDimension> left_velocity =
        VariableDevice<SimulationControl>::template getVector<ComputationalVariableEnum::Velocity>(
            left_quadrature_node_computational_variable);
    const Device::DenseVectorView<const Real, SimulationControl::kDimension> right_velocity =
        VariableDevice<SimulationControl>::template getVector<ComputationalVariableEnum::Velocity>(
            right_quadrature_node_computational_variable);
    const Real left_internal_energy =
        VariableDevice<SimulationControl>::template getScalar<ComputationalVariableEnum::InternalEnergy>(
            left_quadrature_node_computational_variable);
    const Real right_internal_energy =
        VariableDevice<SimulationControl>::template getScalar<ComputationalVariableEnum::InternalEnergy>(
            right_quadrature_node_computational_variable);
    const Real left_pressure =
        VariableDevice<SimulationControl>::template getScalar<ComputationalVariableEnum::Pressure>(
            left_quadrature_node_computational_variable);
    const Real right_pressure =
        VariableDevice<SimulationControl>::template getScalar<ComputationalVariableEnum::Pressure>(
            right_quadrature_node_computational_variable);
    Real roe_density = 0.0_r;
    Device::StaticVector<Real, SimulationControl::kDimension> roe_velocity;
    Real roe_total_enthalpy = 0.0_r;
    Real roe_kinetic_energy = 0.0_r;
    Real roe_sound_speed_squared = 0.0_r;
    Real roe_sound_speed = 0.0_r;
    computeRoeAverage(left_density, left_velocity, left_internal_energy, left_pressure, right_density, right_velocity,
                      right_internal_energy, right_pressure, roe_density, roe_velocity, roe_total_enthalpy,
                      roe_kinetic_energy, roe_sound_speed_squared, roe_sound_speed);
    Real rotation_normal_velocity = 0.0_r;
    Real roe_normal_velocity = 0.0_r;
    Real left_relative_normal_velocity = 0.0_r;
    Real right_relative_normal_velocity = 0.0_r;
    for (Isize m = 0; m < SimulationControl::kDimension; m++) {
      rotation_normal_velocity += quadrature_node_rotation_velocity(m) * normal_vector(m);
      roe_normal_velocity += roe_velocity(m) * normal_vector(m);
      left_relative_normal_velocity += (left_velocity(m) - quadrature_node_rotation_velocity(m)) * normal_vector(m);
      right_relative_normal_velocity += (right_velocity(m) - quadrature_node_rotation_velocity(m)) * normal_vector(m);
    }
    const Real left_sound_speed =
        PhysicalModel<SimulationControl, PhysicalModelData>::computeSoundSpeedFromDensityPressure(left_density,
                                                                                                  left_pressure);
    const Real right_sound_speed =
        PhysicalModel<SimulationControl, PhysicalModelData>::computeSoundSpeedFromDensityPressure(right_density,
                                                                                                  right_pressure);
    left_wave_speed = sycl::min(left_relative_normal_velocity - left_sound_speed,
                                roe_normal_velocity - rotation_normal_velocity - roe_sound_speed);
    right_wave_speed = sycl::max(right_relative_normal_velocity + right_sound_speed,
                                 roe_normal_velocity - rotation_normal_velocity + roe_sound_speed);
  }

  static void computeHLLCStarVariable(
      const Device::VectorView<const Real, SimulationControl::kDimension> normal_vector,
      const Device::StaticVector<Real, SimulationControl::kDimension>& quadrature_node_rotation_velocity,
      const Device::StaticVector<Real, SimulationControl::kComputationalVariableNumber>&
          left_quadrature_node_computational_variable,
      const Device::StaticVector<Real, SimulationControl::kComputationalVariableNumber>&
          right_quadrature_node_computational_variable,
      const Real left_wave_speed, const Real right_wave_speed, Real& contact_wave_speed, Real& contact_pressure,
      Device::StaticVector<Real, SimulationControl::kConservedVariableNumber>& contact_conserved_variable)
    requires(SimulationControl::kEquationOfState == EquationOfStateEnum::IdealGas &&
             IsCompressible<SimulationControl::kEquationModel>)
  {
    const Real left_density = VariableDevice<SimulationControl>::template getScalar<ComputationalVariableEnum::Density>(
        left_quadrature_node_computational_variable);
    const Real right_density =
        VariableDevice<SimulationControl>::template getScalar<ComputationalVariableEnum::Density>(
            right_quadrature_node_computational_variable);
    const Device::DenseVectorView<const Real, SimulationControl::kDimension> left_velocity =
        VariableDevice<SimulationControl>::template getVector<ComputationalVariableEnum::Velocity>(
            left_quadrature_node_computational_variable);
    const Device::DenseVectorView<const Real, SimulationControl::kDimension> right_velocity =
        VariableDevice<SimulationControl>::template getVector<ComputationalVariableEnum::Velocity>(
            right_quadrature_node_computational_variable);
    const Real left_pressure =
        VariableDevice<SimulationControl>::template getScalar<ComputationalVariableEnum::Pressure>(
            left_quadrature_node_computational_variable);
    const Real right_pressure =
        VariableDevice<SimulationControl>::template getScalar<ComputationalVariableEnum::Pressure>(
            right_quadrature_node_computational_variable);
    const Real left_total_energy =
        VariableDevice<SimulationControl>::template getScalar<ComputationalVariableEnum::InternalEnergy>(
            left_quadrature_node_computational_variable) +
        left_velocity.squaredNorm() / 2.0_r;
    const Real right_total_energy =
        VariableDevice<SimulationControl>::template getScalar<ComputationalVariableEnum::InternalEnergy>(
            right_quadrature_node_computational_variable) +
        right_velocity.squaredNorm() / 2.0_r;
    Real rotation_normal_velocity = 0.0_r;
    Real left_relative_normal_velocity = 0.0_r;
    Real right_relative_normal_velocity = 0.0_r;
    for (Isize m = 0; m < SimulationControl::kDimension; m++) {
      rotation_normal_velocity += quadrature_node_rotation_velocity(m) * normal_vector(m);
      left_relative_normal_velocity += (left_velocity(m) - quadrature_node_rotation_velocity(m)) * normal_vector(m);
      right_relative_normal_velocity += (right_velocity(m) - quadrature_node_rotation_velocity(m)) * normal_vector(m);
    }
    contact_wave_speed =
        (right_density * right_relative_normal_velocity * (right_wave_speed - right_relative_normal_velocity) -
         left_density * left_relative_normal_velocity * (left_wave_speed - left_relative_normal_velocity) +
         left_pressure - right_pressure) /
        (right_density * (right_wave_speed - right_relative_normal_velocity) -
         left_density * (left_wave_speed - left_relative_normal_velocity));
    contact_pressure = left_density * (left_relative_normal_velocity - left_wave_speed) *
                           (left_relative_normal_velocity - contact_wave_speed) +
                       left_pressure;
    const Device::DenseVectorView<Real, SimulationControl::kDimension> contact_momentum =
        VariableDevice<SimulationControl>::template getVector<ConservedVariableEnum::Momentum>(
            contact_conserved_variable);
    // The pressure jump times the mesh normal velocity converts the pressure work to the inertial frame.
    if (contact_wave_speed >= 0.0_r) {
      VariableDevice<SimulationControl>::template getScalar<ConservedVariableEnum::Density>(
          contact_conserved_variable) = (left_wave_speed - left_relative_normal_velocity) * left_density;
      for (Isize m = 0; m < SimulationControl::kDimension; m++) {
        contact_momentum(m) = (left_wave_speed - left_relative_normal_velocity) * left_density * left_velocity(m) +
                              (contact_pressure - left_pressure) * normal_vector(m);
      }
      VariableDevice<SimulationControl>::template getScalar<ConservedVariableEnum::DensityTotalEnergy>(
          contact_conserved_variable) =
          (left_wave_speed - left_relative_normal_velocity) * left_density * left_total_energy -
          left_pressure * left_relative_normal_velocity + contact_pressure * contact_wave_speed +
          (contact_pressure - left_pressure) * rotation_normal_velocity;
      const Real inverse_wave_speed_diff = 1.0_r / (left_wave_speed - contact_wave_speed);
      for (Isize m = 0; m < SimulationControl::kConservedVariableNumber; m++) {
        contact_conserved_variable(m) *= inverse_wave_speed_diff;
      }
    } else {
      VariableDevice<SimulationControl>::template getScalar<ConservedVariableEnum::Density>(
          contact_conserved_variable) = (right_wave_speed - right_relative_normal_velocity) * right_density;
      for (Isize m = 0; m < SimulationControl::kDimension; m++) {
        contact_momentum(m) = (right_wave_speed - right_relative_normal_velocity) * right_density * right_velocity(m) +
                              (contact_pressure - right_pressure) * normal_vector(m);
      }
      VariableDevice<SimulationControl>::template getScalar<ConservedVariableEnum::DensityTotalEnergy>(
          contact_conserved_variable) =
          (right_wave_speed - right_relative_normal_velocity) * right_density * right_total_energy -
          right_pressure * right_relative_normal_velocity + contact_pressure * contact_wave_speed +
          (contact_pressure - right_pressure) * rotation_normal_velocity;
      const Real inverse_wave_speed_diff = 1.0_r / (right_wave_speed - contact_wave_speed);
      for (Isize m = 0; m < SimulationControl::kConservedVariableNumber; m++) {
        contact_conserved_variable(m) *= inverse_wave_speed_diff;
      }
    }
  }

  static void computeRoeDissipation(
      const Device::VectorView<const Real, SimulationControl::kDimension> normal_vector,
      const Device::StaticVector<Real, SimulationControl::kDimension>& quadrature_node_rotation_velocity,
      const Device::StaticVector<Real, SimulationControl::kComputationalVariableNumber>&
          left_quadrature_node_computational_variable,
      const Device::StaticVector<Real, SimulationControl::kComputationalVariableNumber>&
          right_quadrature_node_computational_variable,
      Device::StaticVector<Real, SimulationControl::kConservedVariableNumber>& roe_dissipation)
    requires(SimulationControl::kEquationOfState == EquationOfStateEnum::IdealGas &&
             IsCompressible<SimulationControl::kEquationModel>)
  {
    const Real left_density = VariableDevice<SimulationControl>::template getScalar<ComputationalVariableEnum::Density>(
        left_quadrature_node_computational_variable);
    const Real right_density =
        VariableDevice<SimulationControl>::template getScalar<ComputationalVariableEnum::Density>(
            right_quadrature_node_computational_variable);
    const Device::DenseVectorView<const Real, SimulationControl::kDimension> left_velocity =
        VariableDevice<SimulationControl>::template getVector<ComputationalVariableEnum::Velocity>(
            left_quadrature_node_computational_variable);
    const Device::DenseVectorView<const Real, SimulationControl::kDimension> right_velocity =
        VariableDevice<SimulationControl>::template getVector<ComputationalVariableEnum::Velocity>(
            right_quadrature_node_computational_variable);
    const Real left_internal_energy =
        VariableDevice<SimulationControl>::template getScalar<ComputationalVariableEnum::InternalEnergy>(
            left_quadrature_node_computational_variable);
    const Real right_internal_energy =
        VariableDevice<SimulationControl>::template getScalar<ComputationalVariableEnum::InternalEnergy>(
            right_quadrature_node_computational_variable);
    const Real left_pressure =
        VariableDevice<SimulationControl>::template getScalar<ComputationalVariableEnum::Pressure>(
            left_quadrature_node_computational_variable);
    const Real right_pressure =
        VariableDevice<SimulationControl>::template getScalar<ComputationalVariableEnum::Pressure>(
            right_quadrature_node_computational_variable);
    Real roe_density = 0.0_r;
    Device::StaticVector<Real, SimulationControl::kDimension> roe_velocity;
    Real roe_total_enthalpy = 0.0_r;
    Real roe_kinetic_energy = 0.0_r;
    Real roe_sound_speed_squared = 0.0_r;
    Real roe_sound_speed = 0.0_r;
    computeRoeAverage(left_density, left_velocity, left_internal_energy, left_pressure, right_density, right_velocity,
                      right_internal_energy, right_pressure, roe_density, roe_velocity, roe_total_enthalpy,
                      roe_kinetic_energy, roe_sound_speed_squared, roe_sound_speed);
    Real roe_normal_velocity = 0.0_r;
    Real rotation_normal_velocity = 0.0_r;
    Real delta_normal_velocity = 0.0_r;
    for (Isize m = 0; m < SimulationControl::kDimension; m++) {
      roe_normal_velocity += roe_velocity(m) * normal_vector(m);
      rotation_normal_velocity += quadrature_node_rotation_velocity(m) * normal_vector(m);
      delta_normal_velocity += (right_velocity(m) - left_velocity(m)) * normal_vector(m);
    }
    const Real roe_relative_normal_velocity = roe_normal_velocity - rotation_normal_velocity;
    const Real delta_density = right_density - left_density;
    const Real delta_pressure = right_pressure - left_pressure;
    const Real harten_delta = roe_sound_speed / 20.0_r;
    const Real lambda_minus = roe_relative_normal_velocity - roe_sound_speed;
    const Real lambda_plus = roe_relative_normal_velocity + roe_sound_speed;
    const Real abs_lambda_minus =
        sycl::fabs(lambda_minus) > harten_delta
            ? sycl::fabs(lambda_minus)
            : (lambda_minus * lambda_minus + harten_delta * harten_delta) / (2.0_r * harten_delta);
    const Real abs_lambda_contact = sycl::fabs(roe_relative_normal_velocity);
    const Real abs_lambda_plus =
        sycl::fabs(lambda_plus) > harten_delta
            ? sycl::fabs(lambda_plus)
            : (lambda_plus * lambda_plus + harten_delta * harten_delta) / (2.0_r * harten_delta);
    const Real inverse_roe_sound_speed_squared = 1.0_r / roe_sound_speed_squared;
    const Real half_inverse_roe_sound_speed_squared = 0.5_r * inverse_roe_sound_speed_squared;
    const Real coeff_minus = abs_lambda_minus *
                             (delta_pressure - roe_density * roe_sound_speed * delta_normal_velocity) *
                             half_inverse_roe_sound_speed_squared;
    const Real coeff_entropy = abs_lambda_contact * (delta_density - delta_pressure * inverse_roe_sound_speed_squared);
    const Real coeff_plus = abs_lambda_plus * (delta_pressure + roe_density * roe_sound_speed * delta_normal_velocity) *
                            half_inverse_roe_sound_speed_squared;
    NormalFluxDevice<SimulationControl>::template getScalar<ConservedVariableEnum::Density>(roe_dissipation) =
        coeff_minus + coeff_entropy + coeff_plus;
    const Device::DenseVectorView<Real, SimulationControl::kDimension> momentum_dissipation =
        NormalFluxDevice<SimulationControl>::template getVector<ConservedVariableEnum::Momentum>(roe_dissipation);
    for (Isize m = 0; m < SimulationControl::kDimension; m++) {
      momentum_dissipation(m) = coeff_minus * (roe_velocity(m) - roe_sound_speed * normal_vector(m)) +
                                coeff_entropy * roe_velocity(m) +
                                coeff_plus * (roe_velocity(m) + roe_sound_speed * normal_vector(m));
    }
    NormalFluxDevice<SimulationControl>::template getScalar<ConservedVariableEnum::DensityTotalEnergy>(
        roe_dissipation) = coeff_minus * (roe_total_enthalpy - roe_sound_speed * roe_normal_velocity) +
                           coeff_entropy * roe_kinetic_energy +
                           coeff_plus * (roe_total_enthalpy + roe_sound_speed * roe_normal_velocity);
    if constexpr (SimulationControl::kDimension >= 2) {
      const Real coeff_shear = abs_lambda_contact * roe_density;
      Real roe_velocity_dot_delta_velocity = 0.0_r;
      for (Isize m = 0; m < SimulationControl::kDimension; m++) {
        const Real delta_velocity_m = right_velocity(m) - left_velocity(m);
        momentum_dissipation(m) += coeff_shear * (delta_velocity_m - delta_normal_velocity * normal_vector(m));
        roe_velocity_dot_delta_velocity += roe_velocity(m) * delta_velocity_m;
      }
      NormalFluxDevice<SimulationControl>::template getScalar<ConservedVariableEnum::DensityTotalEnergy>(
          roe_dissipation) +=
          coeff_shear * (roe_velocity_dot_delta_velocity - roe_normal_velocity * delta_normal_velocity);
    }
  }

  static void computeTRRSVariable(
      const Device::VectorView<const Real, SimulationControl::kDimension> normal_vector,
      const Device::StaticVector<Real, SimulationControl::kDimension>& quadrature_node_rotation_velocity,
      const Device::StaticVector<Real, SimulationControl::kComputationalVariableNumber>&
          left_quadrature_node_computational_variable,
      const Device::StaticVector<Real, SimulationControl::kComputationalVariableNumber>&
          right_quadrature_node_computational_variable,
      Device::StaticVector<Real, SimulationControl::kComputationalVariableNumber>&
          star_quadrature_node_computational_variable) {
    const Real left_density = VariableDevice<SimulationControl>::template getScalar<ComputationalVariableEnum::Density>(
        left_quadrature_node_computational_variable);
    const Real right_density =
        VariableDevice<SimulationControl>::template getScalar<ComputationalVariableEnum::Density>(
            right_quadrature_node_computational_variable);
    const Device::DenseVectorView<const Real, SimulationControl::kDimension> left_velocity =
        VariableDevice<SimulationControl>::template getVector<ComputationalVariableEnum::Velocity>(
            left_quadrature_node_computational_variable);
    const Device::DenseVectorView<const Real, SimulationControl::kDimension> right_velocity =
        VariableDevice<SimulationControl>::template getVector<ComputationalVariableEnum::Velocity>(
            right_quadrature_node_computational_variable);
    const Real left_internal_energy =
        VariableDevice<SimulationControl>::template getScalar<ComputationalVariableEnum::InternalEnergy>(
            left_quadrature_node_computational_variable);
    const Real right_internal_energy =
        VariableDevice<SimulationControl>::template getScalar<ComputationalVariableEnum::InternalEnergy>(
            right_quadrature_node_computational_variable);
    const Real left_pressure =
        VariableDevice<SimulationControl>::template getScalar<ComputationalVariableEnum::Pressure>(
            left_quadrature_node_computational_variable);
    const Real right_pressure =
        VariableDevice<SimulationControl>::template getScalar<ComputationalVariableEnum::Pressure>(
            right_quadrature_node_computational_variable);
    Real left_normal_velocity = 0.0_r;
    Real right_normal_velocity = 0.0_r;
    Real rotation_normal_velocity = 0.0_r;
    for (Isize m = 0; m < SimulationControl::kDimension; m++) {
      left_normal_velocity += left_velocity(m) * normal_vector(m);
      right_normal_velocity += right_velocity(m) * normal_vector(m);
      rotation_normal_velocity += quadrature_node_rotation_velocity(m) * normal_vector(m);
    }
    bool use_right_state = false;
    Real star_density = 0.0_r;
    Real star_normal_velocity = 0.0_r;
    Real star_internal_energy = 0.0_r;
    Real star_pressure = 0.0_r;
    RiemannWaveSolver<SimulationControl>::computeTRRSNormalState(
        left_density, left_normal_velocity, left_internal_energy, left_pressure, right_density, right_normal_velocity,
        right_internal_energy, right_pressure, rotation_normal_velocity, use_right_state, star_density,
        star_normal_velocity, star_internal_energy, star_pressure);
    writeComputationalState(normal_vector, left_velocity, left_normal_velocity, right_velocity, right_normal_velocity,
                            use_right_state, star_density, star_normal_velocity, star_internal_energy, star_pressure,
                            star_quadrature_node_computational_variable);
  }

  static void computeVelocityInflowVariable(
      const Device::VectorView<const Real, SimulationControl::kDimension> normal_vector,
      const Device::StaticVector<Real, SimulationControl::kDimension>& quadrature_node_rotation_velocity,
      const Device::StaticVector<Real, SimulationControl::kComputationalVariableNumber>&
          left_quadrature_node_computational_variable,
      const Device::StaticVector<Real, SimulationControl::kComputationalVariableNumber>&
          right_quadrature_node_computational_variable,
      Device::StaticVector<Real, SimulationControl::kComputationalVariableNumber>&
          boundary_quadrature_node_computational_variable) {
    const Real left_density = VariableDevice<SimulationControl>::template getScalar<ComputationalVariableEnum::Density>(
        left_quadrature_node_computational_variable);
    const Device::DenseVectorView<const Real, SimulationControl::kDimension> left_velocity =
        VariableDevice<SimulationControl>::template getVector<ComputationalVariableEnum::Velocity>(
            left_quadrature_node_computational_variable);
    const Device::DenseVectorView<const Real, SimulationControl::kDimension> right_velocity =
        VariableDevice<SimulationControl>::template getVector<ComputationalVariableEnum::Velocity>(
            right_quadrature_node_computational_variable);
    const Real left_internal_energy =
        VariableDevice<SimulationControl>::template getScalar<ComputationalVariableEnum::InternalEnergy>(
            left_quadrature_node_computational_variable);
    const Real right_internal_energy =
        VariableDevice<SimulationControl>::template getScalar<ComputationalVariableEnum::InternalEnergy>(
            right_quadrature_node_computational_variable);
    const Real left_pressure =
        VariableDevice<SimulationControl>::template getScalar<ComputationalVariableEnum::Pressure>(
            left_quadrature_node_computational_variable);
    Real left_normal_velocity = 0.0_r;
    Real right_normal_velocity = 0.0_r;
    Real rotation_normal_velocity = 0.0_r;
    for (Isize m = 0; m < SimulationControl::kDimension; m++) {
      left_normal_velocity += left_velocity(m) * normal_vector(m);
      right_normal_velocity += right_velocity(m) * normal_vector(m);
      rotation_normal_velocity += quadrature_node_rotation_velocity(m) * normal_vector(m);
    }
    bool use_right_state = false;
    Real boundary_density = 0.0_r;
    Real boundary_normal_velocity = 0.0_r;
    Real boundary_internal_energy = 0.0_r;
    Real boundary_pressure = 0.0_r;
    RiemannWaveSolver<SimulationControl>::computeVelocityInflowNormalState(
        left_density, left_normal_velocity, left_internal_energy, left_pressure, right_normal_velocity,
        right_internal_energy, rotation_normal_velocity, use_right_state, boundary_density, boundary_normal_velocity,
        boundary_internal_energy, boundary_pressure);
    writeComputationalState(normal_vector, left_velocity, left_normal_velocity, right_velocity, right_normal_velocity,
                            use_right_state, boundary_density, boundary_normal_velocity, boundary_internal_energy,
                            boundary_pressure, boundary_quadrature_node_computational_variable);
  }

  static void computePressureOutflowVariable(
      const Device::VectorView<const Real, SimulationControl::kDimension> normal_vector,
      const Device::StaticVector<Real, SimulationControl::kDimension>& quadrature_node_rotation_velocity,
      const Device::StaticVector<Real, SimulationControl::kComputationalVariableNumber>&
          left_quadrature_node_computational_variable,
      const Device::StaticVector<Real, SimulationControl::kComputationalVariableNumber>&
          right_quadrature_node_computational_variable,
      Device::StaticVector<Real, SimulationControl::kComputationalVariableNumber>&
          boundary_quadrature_node_computational_variable) {
    const Real left_density = VariableDevice<SimulationControl>::template getScalar<ComputationalVariableEnum::Density>(
        left_quadrature_node_computational_variable);
    const Real right_density =
        VariableDevice<SimulationControl>::template getScalar<ComputationalVariableEnum::Density>(
            right_quadrature_node_computational_variable);
    const Device::DenseVectorView<const Real, SimulationControl::kDimension> left_velocity =
        VariableDevice<SimulationControl>::template getVector<ComputationalVariableEnum::Velocity>(
            left_quadrature_node_computational_variable);
    const Device::DenseVectorView<const Real, SimulationControl::kDimension> right_velocity =
        VariableDevice<SimulationControl>::template getVector<ComputationalVariableEnum::Velocity>(
            right_quadrature_node_computational_variable);
    const Real left_internal_energy =
        VariableDevice<SimulationControl>::template getScalar<ComputationalVariableEnum::InternalEnergy>(
            left_quadrature_node_computational_variable);
    const Real right_internal_energy =
        VariableDevice<SimulationControl>::template getScalar<ComputationalVariableEnum::InternalEnergy>(
            right_quadrature_node_computational_variable);
    const Real left_pressure =
        VariableDevice<SimulationControl>::template getScalar<ComputationalVariableEnum::Pressure>(
            left_quadrature_node_computational_variable);
    const Real right_pressure =
        VariableDevice<SimulationControl>::template getScalar<ComputationalVariableEnum::Pressure>(
            right_quadrature_node_computational_variable);
    Real left_normal_velocity = 0.0_r;
    Real right_normal_velocity = 0.0_r;
    Real rotation_normal_velocity = 0.0_r;
    for (Isize m = 0; m < SimulationControl::kDimension; m++) {
      left_normal_velocity += left_velocity(m) * normal_vector(m);
      right_normal_velocity += right_velocity(m) * normal_vector(m);
      rotation_normal_velocity += quadrature_node_rotation_velocity(m) * normal_vector(m);
    }
    bool use_right_state = false;
    Real boundary_density = 0.0_r;
    Real boundary_normal_velocity = 0.0_r;
    Real boundary_internal_energy = 0.0_r;
    Real boundary_pressure = 0.0_r;
    RiemannWaveSolver<SimulationControl>::computePressureOutflowNormalState(
        left_density, left_normal_velocity, left_internal_energy, left_pressure, right_density, right_internal_energy,
        right_pressure, rotation_normal_velocity, use_right_state, boundary_density, boundary_normal_velocity,
        boundary_internal_energy, boundary_pressure);
    writeComputationalState(normal_vector, left_velocity, left_normal_velocity, right_velocity, right_normal_velocity,
                            use_right_state, boundary_density, boundary_normal_velocity, boundary_internal_energy,
                            boundary_pressure, boundary_quadrature_node_computational_variable);
  }
};
#endif  // SUBROSA_DG_GPU

}  // namespace SubrosaDG

#endif  // SUBROSA_DG_RIEMANN_SOLVER_CPP_

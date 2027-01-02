/**
 * @file SolveControl.cpp
 * @brief The header file of SubrosaDG solve control.
 *
 * @author Yufei.Liu, Calm.Liu@outlook.com
 * @date 2023-11-09
 *
 * @version 0.1.0
 * @copyright Copyright (c) 2022 - 2027 by SubrosaDG developers. All rights reserved.
 * SubrosaDG is free software and is distributed under the MIT license.
 */

#ifndef SUBROSA_DG_SOLVE_CONTROL_CPP_
#define SUBROSA_DG_SOLVE_CONTROL_CPP_

#include <Eigen/Core>
#include <filesystem>
#include <fstream>
#include <future>
#include <sstream>
#include <type_traits>
#include <utility>

#include "Mesh/ReadControl.cpp"
#include "Solver/SimulationControl.cpp"
#include "Utils/BasicDataType.cpp"
#include "Utils/Concept.cpp"
#include "Utils/Enum.cpp"
#include "Utils/WorkGroup.cpp"

namespace SubrosaDG {

template <typename SimulationControl, SourceTermEnum SourceTermType = SimulationControl::kSourceTerm>
struct SourceTerm;
#ifdef SUBROSA_DG_GPU
template <typename SimulationControl, SourceTermEnum SourceTermType = SimulationControl::kSourceTerm>
struct SourceTermDevice;
#endif  // SUBROSA_DG_GPU
template <typename SimulationControl, TimeIntegrationEnum TimeIntegrationType = SimulationControl::kTimeIntegration>
struct TimeIntegration;
template <typename SimulationControl>
struct Solver;
#ifdef SUBROSA_DG_GPU
template <typename SimulationControl>
struct SolverDevice;
#endif  // SUBROSA_DG_GPU
template <typename SimulationControl>
struct ViewSolver;

template <typename VolumeElementTrait, typename SimulationControl,
          EquationModelEnum EquationModelType = SimulationControl::kEquationModel>
struct VolumeElementSolverBase;

template <typename VolumeElementTrait, typename SimulationControl>
struct VolumeElementSolverBase<VolumeElementTrait, SimulationControl, EquationModelEnum::Euler> {
  Eigen::Array<
      Eigen::Matrix<Real, SimulationControl::kConservedVariableNumber, VolumeElementTrait::kBasisFunctionNumber>,
      Eigen::Dynamic, 1>
      variable_basis_function_coefficient_last_;
  Eigen::Array<
      Eigen::Matrix<Real, SimulationControl::kConservedVariableNumber, VolumeElementTrait::kBasisFunctionNumber>,
      Eigen::Dynamic, 1>
      variable_basis_function_coefficient_;

  Eigen::Array<Eigen::Matrix<Real, SimulationControl::kConservedVariableNumber,
                             VolumeElementTrait::kAllAdjacencyQuadratureNumber>,
               Eigen::Dynamic, 1>
      variable_adjacency_quadrature_;

  Eigen::Array<
      Eigen::Matrix<Real, SimulationControl::kConservedVariableNumber, VolumeElementTrait::kBasisFunctionNumber>,
      Eigen::Dynamic, 1>
      variable_residual_;

  Eigen::Array<Eigen::Matrix<Real, SimulationControl::kDimension, VolumeElementTrait::kAllNodeNumber>, Eigen::Dynamic,
               1>
      variable_rotation_velocity_coefficient_;
};

template <typename VolumeElementTrait, typename SimulationControl>
struct VolumeElementSolverBase<VolumeElementTrait, SimulationControl, EquationModelEnum::NS>
    : VolumeElementSolverBase<VolumeElementTrait, SimulationControl, EquationModelEnum::Euler> {
  Eigen::Array<Eigen::Matrix<Real, SimulationControl::kConservedVariableNumber * SimulationControl::kDimension,
                             VolumeElementTrait::kBasisFunctionNumber>,
               Eigen::Dynamic, 1>
      variable_gradient_basis_function_coefficient_;
};

#ifdef SUBROSA_DG_GPU
template <typename VolumeElementTrait, typename SimulationControl,
          EquationModelEnum EquationModelType = SimulationControl::kEquationModel>
struct VolumeElementSolverDeviceBase;

template <typename VolumeElementTrait, typename SimulationControl>
struct VolumeElementSolverDeviceBase<VolumeElementTrait, SimulationControl, EquationModelEnum::Euler> {
  Device::Array<Real, SimulationControl::kConservedVariableNumber, VolumeElementTrait::kBasisFunctionNumber>
      variable_basis_function_coefficient_last_;
  Device::Array<Real, SimulationControl::kConservedVariableNumber, VolumeElementTrait::kBasisFunctionNumber>
      variable_basis_function_coefficient_;

  Device::FaceContiguousArray<Real, VolumeElementTrait, SimulationControl::kConservedVariableNumber>
      variable_adjacency_quadrature_;

  Device::Array<Real, SimulationControl::kConservedVariableNumber, VolumeElementTrait::kBasisFunctionNumber>
      variable_residual_;

  Device::Array<Real, SimulationControl::kDimension, VolumeElementTrait::kAllNodeNumber>
      variable_rotation_velocity_coefficient_;
};

template <typename VolumeElementTrait, typename SimulationControl>
struct VolumeElementSolverDeviceBase<VolumeElementTrait, SimulationControl, EquationModelEnum::NS>
    : VolumeElementSolverDeviceBase<VolumeElementTrait, SimulationControl, EquationModelEnum::Euler> {
  Device::Array<Real, SimulationControl::kConservedVariableNumber * SimulationControl::kDimension,
                VolumeElementTrait::kBasisFunctionNumber>
      variable_gradient_basis_function_coefficient_;
};
#endif  // SUBROSA_DG_GPU

template <typename VolumeElementTrait, typename SimulationControl,
          ViscousFluxEnum ViscousFluxType = SimulationControl::kViscousFlux>
struct VolumeElementGradientSolver;

// Host keeps volume-gradient buffers for ViscousFluxEnum::None so Solver::stepView() can output Euler vorticity.
template <typename VolumeElementTrait, typename SimulationControl>
struct VolumeElementGradientSolver<VolumeElementTrait, SimulationControl, ViscousFluxEnum::None> {
  Eigen::Array<Eigen::Matrix<Real, SimulationControl::kConservedVariableNumber * SimulationControl::kDimension,
                             VolumeElementTrait::kBasisFunctionNumber>,
               Eigen::Dynamic, 1>
      variable_volume_gradient_basis_function_coefficient_;

  Eigen::Array<Eigen::Matrix<Real, SimulationControl::kConservedVariableNumber * SimulationControl::kDimension,
                             VolumeElementTrait::kBasisFunctionNumber>,
               Eigen::Dynamic, 1>
      variable_volume_gradient_residual_;
};

template <typename VolumeElementTrait, typename SimulationControl>
struct VolumeElementGradientSolverBase {
  Eigen::Array<Eigen::Matrix<Real, SimulationControl::kConservedVariableNumber * SimulationControl::kDimension,
                             VolumeElementTrait::kBasisFunctionNumber>,
               Eigen::Dynamic, 1>
      variable_volume_gradient_residual_;

  Eigen::Array<Eigen::Matrix<Real, SimulationControl::kConservedVariableNumber,
                             VolumeElementTrait::kAllAdjacencyQuadratureNumber>,
               Eigen::Dynamic, 1>
      variable_gradient_adjacency_quadrature_;
};

// BR1 fuses base and face lifting directly into variable_gradient_basis_function_coefficient_.
template <typename VolumeElementTrait, typename SimulationControl>
struct VolumeElementGradientSolver<VolumeElementTrait, SimulationControl, ViscousFluxEnum::BR1>
    : VolumeElementGradientSolverBase<VolumeElementTrait, SimulationControl> {};

template <typename VolumeElementTrait, typename SimulationControl>
struct VolumeElementGradientSolver<VolumeElementTrait, SimulationControl, ViscousFluxEnum::BR2>
    : VolumeElementGradientSolverBase<VolumeElementTrait, SimulationControl> {
  // Stores pre-merged BR2 face gradients G_face = G_base|_{I_f} + eta_{E,f} * r_E^f|_{I_f}.
  Eigen::Array<Eigen::Matrix<Real, SimulationControl::kConservedVariableNumber * SimulationControl::kDimension,
                             VolumeElementTrait::kAllAdjacencyNodeNumber>,
               Eigen::Dynamic, 1>
      variable_interface_gradient_basis_function_coefficient_;
};

#ifdef SUBROSA_DG_GPU
template <typename VolumeElementTrait, typename SimulationControl,
          ViscousFluxEnum ViscousFluxType = SimulationControl::kViscousFlux>
struct VolumeElementGradientSolverDevice;

// Host keeps volume-gradient buffers for ViscousFluxEnum::None so Solver::stepView() can output Euler vorticity;
// device Euler stepping never evaluates gradients, so its None specialization stays empty to skip USM allocations.
template <typename VolumeElementTrait, typename SimulationControl>
struct VolumeElementGradientSolverDevice<VolumeElementTrait, SimulationControl, ViscousFluxEnum::None> {};

template <typename VolumeElementTrait, typename SimulationControl>
struct VolumeElementGradientSolverDeviceBase {
  Device::Array<Real, SimulationControl::kConservedVariableNumber * SimulationControl::kDimension,
                VolumeElementTrait::kBasisFunctionNumber>
      variable_volume_gradient_residual_;

  Device::FaceContiguousArray<Real, VolumeElementTrait, SimulationControl::kConservedVariableNumber>
      variable_gradient_adjacency_quadrature_;
};

// Device BR1 fuses base and face lifting directly into variable_gradient_basis_function_coefficient_; no separate
// volume- or interface-gradient coefficient buffers are needed on device.
template <typename VolumeElementTrait, typename SimulationControl>
struct VolumeElementGradientSolverDevice<VolumeElementTrait, SimulationControl, ViscousFluxEnum::BR1>
    : VolumeElementGradientSolverDeviceBase<VolumeElementTrait, SimulationControl> {};

template <typename VolumeElementTrait, typename SimulationControl>
struct VolumeElementGradientSolverDevice<VolumeElementTrait, SimulationControl, ViscousFluxEnum::BR2>
    : VolumeElementGradientSolverDeviceBase<VolumeElementTrait, SimulationControl> {
  // Stores pre-merged BR2 face gradients G_face = G_base|_{I_f} + eta_{E,f} * r_E^f|_{I_f} in face-contiguous order.
  Device::FaceContiguousArray<Real, VolumeElementTrait,
                              SimulationControl::kConservedVariableNumber * SimulationControl::kDimension,
                              FaceExtentEnum::Node>
      variable_interface_gradient_basis_function_coefficient_;
};
#endif  // SUBROSA_DG_GPU

template <typename VolumeElementTrait, typename SimulationControl>
struct VolumeElementSolverData
    : VolumeElementSolverBase<VolumeElementTrait, SimulationControl,
                              IsNS<SimulationControl::kEquationModel> ? EquationModelEnum::NS
                                                                      : EquationModelEnum::Euler>,
      VolumeElementGradientSolver<VolumeElementTrait, SimulationControl,
                                  IsNS<SimulationControl::kEquationModel> ? SimulationControl::kViscousFlux
                                                                          : ViscousFluxEnum::None> {};

#ifdef SUBROSA_DG_GPU
template <typename VolumeElementTrait, typename SimulationControl>
struct VolumeElementSolverDataDevice
    : VolumeElementSolverDeviceBase<VolumeElementTrait, SimulationControl,
                                    IsNS<SimulationControl::kEquationModel> ? EquationModelEnum::NS
                                                                            : EquationModelEnum::Euler>,
      VolumeElementGradientSolverDevice<VolumeElementTrait, SimulationControl,
                                        IsNS<SimulationControl::kEquationModel> ? SimulationControl::kViscousFlux
                                                                                : ViscousFluxEnum::None> {};
#endif  // SUBROSA_DG_GPU

template <typename VolumeElementTrait, typename SimulationControl>
struct VolumeElementSolver : VolumeElementSolverData<VolumeElementTrait, SimulationControl> {
  Isize number_{0};

  Isize static_number_{0};
  Isize rotate_number_{0};

  inline void initializeVolumeElementSolver(const VolumeElementMesh<VolumeElementTrait>& volume_element_mesh);

  inline void copyVolumeElementBasisFunctionCoefficient();

  inline void computeVolumeElementDeltaTime(const Mesh<SimulationControl>& mesh,
                                            /*const*/ Real courant_friedrichs_lewy_number, Real& delta_time);

  inline void rotateVolumeElementMesh(
      VolumeElementMesh<VolumeElementTrait>& volume_element_mesh,
      const Eigen::Vector<Real, SimulationControl::kDimension>& rotation_center,
      [[maybe_unused]] const Eigen::Vector<Real, 3>& rotation_axis, /*const*/ Real rotation_angular_velocity,
      const Eigen::Matrix<Real, SimulationControl::kDimension, SimulationControl::kDimension>& rotation_matrix);

  static inline void evaluateVolumeQuadraturePointFlux(
      const Eigen::Vector<Real, SimulationControl::kDimension>& quadrature_node_rotation_velocity,
      const Eigen::Vector<Real, SimulationControl::kConservedVariableNumber>& quadrature_node_conserved_variable,
      [[maybe_unused]] const Eigen::Vector<Real,
                                           SimulationControl::kConservedVariableNumber * SimulationControl::kDimension>&
          quadrature_node_conserved_variable_gradient,
      const Eigen::Matrix<Real, SimulationControl::kDimension, SimulationControl::kDimension>&
          jacobian_transpose_inverse_multiply_determinant_and_weight,
      [[maybe_unused]] /*const*/ Real jacobian_determinant_multiply_weight,
      [[maybe_unused]] const SourceTerm<SimulationControl>& source_term,
      Eigen::Matrix<Real, SimulationControl::kConservedVariableNumber, SimulationControl::kDimension>&
          quadrature_node_variable_quadrature,
      [[maybe_unused]] const Eigen::Ref<Eigen::Vector<Real, SimulationControl::kConservedVariableNumber>>&
          quadrature_node_source_quadrature);

  inline void computeVolumeElementQuadrature(const VolumeElementMesh<VolumeElementTrait>& volume_element_mesh,
                                             [[maybe_unused]] const SourceTerm<SimulationControl>& source_term);

  inline void computeVolumeElementGradientQuadrature(const VolumeElementMesh<VolumeElementTrait>& volume_element_mesh);

  static inline void subtractAdjacencyQuadratureProjection(
      const VolumeElementMesh<VolumeElementTrait>& volume_element_mesh,
      const Eigen::Matrix<Real, SimulationControl::kConservedVariableNumber,
                          VolumeElementTrait::kAllAdjacencyQuadratureNumber>& adjacency_quadrature,
      Eigen::Matrix<Real, SimulationControl::kConservedVariableNumber, VolumeElementTrait::kBasisFunctionNumber>&
          residual);

  [[nodiscard]] static inline Real getBR2StabilizationFactor(
      [[maybe_unused]] const VolumeElementMesh<VolumeElementTrait>& volume_element_mesh,
      [[maybe_unused]] /*const*/ Isize element_index, [[maybe_unused]] /*const*/ Isize face_index);

  template <Usize FaceIndex>
  static inline void applyBR2FaceOperator(
      const VolumeElementMesh<VolumeElementTrait>& volume_element_mesh, /*const*/ Isize element_index,
      const Eigen::Matrix<Real, SimulationControl::kConservedVariableNumber * SimulationControl::kDimension,
                          VolumeElementTrait::kPerAdjacencyNodeNumber[FaceIndex]>& face_projection,
      Eigen::Matrix<Real, SimulationControl::kConservedVariableNumber * SimulationControl::kDimension,
                    VolumeElementTrait::kPerAdjacencyNodeNumber[FaceIndex]>& face_lift)
    requires(SupportsAffineGeometry<VolumeElementTrait> || UsesRecursiveWoodburyMassInverse<VolumeElementTrait>);

  template <Usize FaceIndex>
  inline void computeAdjacencyGradientFaceProjection(
      const VolumeElementMesh<VolumeElementTrait>& volume_element_mesh, /*const*/ Isize element_index,
      Eigen::Matrix<Real, SimulationControl::kConservedVariableNumber * SimulationControl::kDimension,
                    VolumeElementTrait::kPerAdjacencyNodeNumber[FaceIndex]>& projection) const;

  template <Usize FaceIndex>
  inline void computeBR2BoundaryFaceGradient(
      const VolumeElementMesh<VolumeElementTrait>& volume_element_mesh, /*const*/ Isize element_index,
      Eigen::Matrix<Real, SimulationControl::kConservedVariableNumber * SimulationControl::kDimension,
                    VolumeElementTrait::kPerAdjacencyNodeNumber[FaceIndex]>& boundary_gradient) const;

  template <int Rows>
  static inline void applyVolumeElementMassInverse(
      const VolumeElementMesh<VolumeElementTrait>& volume_element_mesh, /*const*/ Isize element_index,
      const Eigen::Matrix<Real, Rows, VolumeElementTrait::kBasisFunctionNumber>& rhs,
      Eigen::Matrix<Real, Rows, VolumeElementTrait::kBasisFunctionNumber>& solution);

  inline void updateVolumeElementBasisFunctionCoefficient(
      const VolumeElementMesh<VolumeElementTrait>& volume_element_mesh,
      const TimeIntegration<SimulationControl>& time_integration, /*const*/ int rk_step,
      /*const*/ bool store_residual = true);

  inline void updateVolumeElementGradientBasisFunctionCoefficient(
      const VolumeElementMesh<VolumeElementTrait>& volume_element_mesh);

  inline void computeVolumeElementMeanAbsoluteResidual(
      const VolumeElementMesh<VolumeElementTrait>& volume_element_mesh,
      Eigen::Vector<Real, SimulationControl::kConservedVariableNumber>& residual);

  inline void readVolumeElementRawBinary(std::stringstream& raw_binary_ss);

  inline void writeVolumeElementRawBinary(std::stringstream& raw_binary_ss) const;
};

#ifdef SUBROSA_DG_GPU
template <typename VolumeElementTrait, typename SimulationControl>
struct VolumeElementSolverDevice : VolumeElementSolverDataDevice<VolumeElementTrait, SimulationControl> {
  Isize number_{0};

  Isize static_number_{0};
  Isize rotate_number_{0};

  inline void transferVolumeElementSolverToDevice(
      const VolumeElementSolver<VolumeElementTrait, SimulationControl>& volume_element_solver);

  inline void copyVolumeElementBasisFunctionCoefficient();

  inline void rotateVolumeElementMesh(
      const VolumeElementMeshDevice<VolumeElementTrait>& volume_element_mesh,
      const Device::Vector<Real, SimulationControl::kDimension>& rotation_center,
      [[maybe_unused]] const Device::Vector<Real, 3>& rotation_axis, /*const*/ Real rotation_angular_velocity,
      const Device::Matrix<Real, SimulationControl::kDimension, SimulationControl::kDimension>& rotation_matrix);

  template <int ElementBlock, int ThreadPerElement>
  [[nodiscard]] [[gnu::always_inline]] static inline bool groupHasRotatingElement(
      const Device::ElementWorkItem<ElementBlock, ThreadPerElement>& work_item, ElementBucketRange bucket,
      /*const*/ Isize static_number);

  template <bool Accumulate, bool Negate, bool ScaleWeight = false, int QuadratureRows, int SharedColumns,
            int ElementBlock>
  [[gnu::always_inline]] static inline void projectRawFluxToSharedQuadrature(
      const Device::StaticMatrix<Real, SimulationControl::kDimension, SimulationControl::kConservedVariableNumber>&
          raw_flux,
      Device::MatrixView<const Real, SimulationControl::kDimension, SimulationControl::kDimension> jacobian_matrix,
      /*const*/ Isize shared_column,
      Device::SharedMatrix<Real, QuadratureRows, SharedColumns, ElementBlock>& shared_quadrature,
      /*const*/ Real quadrature_weight = 1.0_r);

  template <bool IsAffine>
  inline void computeFactorizedVolumeElementQuadratureBucket(
      const VolumeElementMeshDevice<VolumeElementTrait>& volume_element_mesh,
      [[maybe_unused]] const SourceTermDevice<SimulationControl>& source_term, ElementBucketRange bucket)
    requires IsFactorizedElement<VolumeElementTrait>;

  inline void computeFactorizedVolumeElementQuadrature(
      const VolumeElementMeshDevice<VolumeElementTrait>& volume_element_mesh,
      [[maybe_unused]] const SourceTermDevice<SimulationControl>& source_term)
    requires IsFactorizedElement<VolumeElementTrait>;

  template <bool IsAffine>
  inline void computeDenseVolumeElementQuadratureBucket(
      const VolumeElementMeshDevice<VolumeElementTrait>& volume_element_mesh,
      [[maybe_unused]] const SourceTermDevice<SimulationControl>& source_term, ElementBucketRange bucket)
    requires(!IsFactorizedElement<VolumeElementTrait> && (!IsAffine || IsSimplexElement<VolumeElementTrait>));

  inline void computeDenseVolumeElementQuadrature(
      const VolumeElementMeshDevice<VolumeElementTrait>& volume_element_mesh,
      [[maybe_unused]] const SourceTermDevice<SimulationControl>& source_term)
    requires(!IsFactorizedElement<VolumeElementTrait>);

  inline void computeVolumeElementQuadrature(const VolumeElementMeshDevice<VolumeElementTrait>& volume_element_mesh,
                                             [[maybe_unused]] const SourceTermDevice<SimulationControl>& source_term);

  template <typename StoreCallback>
  [[gnu::always_inline]] static inline void applyWeightedJacobianToReferenceGradient(
      const Device::StaticMatrix<Real, SimulationControl::kConservedVariableNumber, SimulationControl::kDimension>&
          reference_gradient,
      Device::MatrixView<const Real, SimulationControl::kDimension, SimulationControl::kDimension>
          jacobian_transpose_inverse_multiply_determinant_and_weight,
      StoreCallback&& store_weighted_gradient);

  inline void computeAffineTensorVolumeElementGradientQuadrature(
      const VolumeElementMeshDevice<VolumeElementTrait>& volume_element_mesh, ElementBucketRange bucket)
    requires IsTensorProductElement<VolumeElementTrait>;

  inline void computeAffineSemiTensorVolumeElementGradientQuadrature(
      const VolumeElementMeshDevice<VolumeElementTrait>& volume_element_mesh, ElementBucketRange bucket)
    requires IsSemiTensorProductElement<VolumeElementTrait>;

  inline void computeNonAffineFactorizedVolumeElementGradientQuadrature(
      const VolumeElementMeshDevice<VolumeElementTrait>& volume_element_mesh, ElementBucketRange bucket)
    requires IsFactorizedElement<VolumeElementTrait>;

  inline void computeFactorizedVolumeElementGradientQuadrature(
      const VolumeElementMeshDevice<VolumeElementTrait>& volume_element_mesh)
    requires IsFactorizedElement<VolumeElementTrait>;

  inline void computeAffineSimplexVolumeElementGradientQuadrature(
      const VolumeElementMeshDevice<VolumeElementTrait>& volume_element_mesh, ElementBucketRange bucket)
    requires IsSimplexElement<VolumeElementTrait>;

  inline void computeNonAffineDenseVolumeElementGradientQuadrature(
      const VolumeElementMeshDevice<VolumeElementTrait>& volume_element_mesh, ElementBucketRange bucket)
    requires(!IsFactorizedElement<VolumeElementTrait>);

  inline void computeDenseVolumeElementGradientQuadrature(
      const VolumeElementMeshDevice<VolumeElementTrait>& volume_element_mesh)
    requires(!IsFactorizedElement<VolumeElementTrait>);

  inline void computeVolumeElementGradientQuadrature(
      const VolumeElementMeshDevice<VolumeElementTrait>& volume_element_mesh);

  template <bool StageFace, bool ToTensorLex = false, int BatchSize, int ElementBlock, int ThreadPerElement>
  [[gnu::always_inline]] static inline void subtractAdjacencyQuadratureProjectionFromShared(
      const Device::ElementWorkItem<ElementBlock, ThreadPerElement>& work_item, ElementBucketRange bucket,
      Device::DenseVectorView<const Real, VolumeElementTrait::kAllAdjacencyBasisValueNumber>
          nodal_adjacency_basis_function,
      Device::FaceContiguousArrayView<const Real, VolumeElementTrait, SimulationControl::kConservedVariableNumber>
          adjacency_quadrature_array,
      const Device::SharedFaceStaging<Real, ElementBlock,
                                      SimulationControl::kConservedVariableNumber *
                                          VolumeElementTrait::kMaxAdjacencyQuadratureNumber>& shared_face,
      Device::SharedMatrix<Real, BatchSize, VolumeElementTrait::kBasisFunctionNumber, ElementBlock>& shared_residual,
      /*const*/ Isize component_offset = 0);

  template <bool AccumulateToVolume, bool ToTensorLex, bool StageFace, int BatchSize, int SharedCols, int ElementBlock,
            int ThreadPerElement>
  [[gnu::always_inline]] static inline void projectRank1FaceGradientToShared(
      const Device::ElementWorkItem<ElementBlock, ThreadPerElement>& work_item, ElementBucketRange bucket,
      Device::DenseVectorView<const Real, VolumeElementTrait::kAllAdjacencyBasisValueNumber>
          nodal_adjacency_basis_function,
      Device::FaceContiguousArrayView<const Real, VolumeElementTrait, SimulationControl::kConservedVariableNumber>
          gradient_adjacency_quadrature_array,
      Device::FaceContiguousArrayView<const Real, VolumeElementTrait, VolumeElementTrait::kDimension>
          adjacency_normal_array,
      /*const*/ Usize face, /*const*/ Isize component_base,
      const Device::SharedFaceStaging<Real, ElementBlock,
                                      (SimulationControl::kConservedVariableNumber + VolumeElementTrait::kDimension) *
                                          VolumeElementTrait::kMaxAdjacencyQuadratureNumber>& shared_face,
      Device::SharedMatrix<Real, BatchSize, SharedCols, ElementBlock>& shared_target);

  template <bool StoreResidual>
  inline void updateAffineFactorizedVolumeElementBasisFunctionCoefficient(
      const VolumeElementMeshDevice<VolumeElementTrait>& volume_element_mesh,
      const TimeIntegration<SimulationControl>& time_integration, /*const*/ int rk_step, ElementBucketRange bucket)
    requires IsFactorizedElement<VolumeElementTrait>;

  template <bool StoreResidual>
  inline void updateRecursiveWoodburyVolumeElementBasisFunctionCoefficient(
      const VolumeElementMeshDevice<VolumeElementTrait>& volume_element_mesh,
      const TimeIntegration<SimulationControl>& time_integration, /*const*/ int rk_step, ElementBucketRange bucket)
    requires UsesRecursiveWoodburyMassInverse<VolumeElementTrait>;

  template <bool StoreResidual, bool IsAffine = false>
  inline void updateDenseVolumeElementBasisFunctionCoefficient(
      const VolumeElementMeshDevice<VolumeElementTrait>& volume_element_mesh,
      const TimeIntegration<SimulationControl>& time_integration, /*const*/ int rk_step, ElementBucketRange bucket)
    requires(!UsesRecursiveWoodburyMassInverse<VolumeElementTrait> &&
             (!IsAffine || IsSimplexElement<VolumeElementTrait>));

  inline void updateVolumeElementBasisFunctionCoefficient(
      const VolumeElementMeshDevice<VolumeElementTrait>& volume_element_mesh,
      const TimeIntegration<SimulationControl>& time_integration, /*const*/ int rk_step,
      /*const*/ bool store_residual = true);

  [[nodiscard]] [[gnu::always_inline]] static inline Real getBR2StabilizationFactor(
      [[maybe_unused]] Device::ArrayView<const std::uint8_t, VolumeElementTrait::kAdjacencyNumber>
          br2_face_multiplier_array,
      [[maybe_unused]] /*const*/ Isize element_index, [[maybe_unused]] /*const*/ Isize face_index);

  template <int NodesPerThread, int ElementBlock, int ThreadPerElement>
  [[gnu::always_inline]] static inline void accumulateFaceProjectionToThreadResidual(
      const Device::ElementWorkItem<ElementBlock, ThreadPerElement>& work_item, /*const*/ Isize face_index,
      const Device::SharedMatrix<Real, SimulationControl::kConservedVariableNumber * SimulationControl::kDimension,
                                 VolumeElementTrait::kMaxAdjacencyNodeNumber, ElementBlock>& shared_face_projection,
      Device::StaticMatrix<Real, SimulationControl::kConservedVariableNumber * SimulationControl::kDimension,
                           NodesPerThread>& face_residual_sum);

  template <int NodesPerThread, int ElementBlock, int ThreadPerElement>
  [[gnu::always_inline]] static inline void writeVolumePlusFaceResidual(
      const Device::ElementWorkItem<ElementBlock, ThreadPerElement>& work_item,
      Device::ArrayView<const Real, SimulationControl::kConservedVariableNumber * SimulationControl::kDimension,
                        VolumeElementTrait::kBasisFunctionNumber>
          variable_volume_gradient_residual_array,
      const Device::StaticMatrix<Real, SimulationControl::kConservedVariableNumber * SimulationControl::kDimension,
                                 NodesPerThread>& face_residual_sum,
      Device::ArrayView<Real, SimulationControl::kConservedVariableNumber * SimulationControl::kDimension,
                        VolumeElementTrait::kBasisFunctionNumber>
          variable_gradient_basis_function_coefficient_array);

  template <Isize ComponentGroup, Isize TotalComponents, typename Body>
  [[gnu::always_inline]] static inline void forEachValidSingleSlotComponent(/*const*/ Isize component_start,
                                                                            Body&& body);

  template <int FaceNodeNumber, int BatchSize, int ElementBlock, int ThreadPerElement>
  [[gnu::always_inline]] static inline void writeStagedFaceGradientToGlobal(
      const Device::ElementWorkItem<ElementBlock, ThreadPerElement>& work_item, ElementBucketRange bucket,
      const sycl::local_accessor<Real, 1>& shared_buffer, /*const*/ Usize staging_offset, /*const*/ Isize face_index,
      /*const*/ Isize component_base,
      Device::FaceContiguousArrayView<Real, VolumeElementTrait,
                                      SimulationControl::kConservedVariableNumber * SimulationControl::kDimension,
                                      FaceExtentEnum::Node>
          variable_interface_gradient_basis_function_coefficient_array);

  inline void updateAffineFactorizedVolumeElementBR1Gradient(
      const VolumeElementMeshDevice<VolumeElementTrait>& volume_element_mesh, ElementBucketRange bucket)
    requires IsFactorizedElement<VolumeElementTrait>;

  inline void updateAffineTensorVolumeElementBR2Gradient(
      const VolumeElementMeshDevice<VolumeElementTrait>& volume_element_mesh, ElementBucketRange bucket)
    requires IsTensorProductElement<VolumeElementTrait>;

  inline void updateAffineSemiTensorVolumeElementBR2Gradient(
      const VolumeElementMeshDevice<VolumeElementTrait>& volume_element_mesh, ElementBucketRange bucket)
    requires IsSemiTensorProductElement<VolumeElementTrait>;

  inline void updateAffineSimplexVolumeElementBR2Gradient(
      const VolumeElementMeshDevice<VolumeElementTrait>& volume_element_mesh, ElementBucketRange bucket)
    requires IsSimplexElement<VolumeElementTrait>;

  inline void assembleRecursiveWoodburyVolumeElementBR1GradientResidual(
      const VolumeElementMeshDevice<VolumeElementTrait>& volume_element_mesh, ElementBucketRange bucket)
    requires UsesRecursiveWoodburyMassInverse<VolumeElementTrait>;

  inline void assembleRecursiveWoodburyVolumeElementBR2FaceGradient(
      const VolumeElementMeshDevice<VolumeElementTrait>& volume_element_mesh, ElementBucketRange bucket)
    requires UsesRecursiveWoodburyMassInverse<VolumeElementTrait>;

  template <bool ReadFromGradientOutput>
  inline void solveRecursiveWoodburyVolumeElementGradientBatch(
      const VolumeElementMeshDevice<VolumeElementTrait>& volume_element_mesh, ElementBucketRange bucket)
    requires UsesRecursiveWoodburyMassInverse<VolumeElementTrait>;

  template <bool IsAffine = false>
  inline void updateDenseVolumeElementBR1Gradient(
      const VolumeElementMeshDevice<VolumeElementTrait>& volume_element_mesh, ElementBucketRange bucket)
    requires(!UsesRecursiveWoodburyMassInverse<VolumeElementTrait> &&
             (!IsAffine || IsSimplexElement<VolumeElementTrait>));

  inline void updateDenseVolumeElementBR2Gradient(
      const VolumeElementMeshDevice<VolumeElementTrait>& volume_element_mesh, ElementBucketRange bucket)
    requires(!UsesRecursiveWoodburyMassInverse<VolumeElementTrait>);

  inline void updateVolumeElementGradientBasisFunctionCoefficient(
      const VolumeElementMeshDevice<VolumeElementTrait>& volume_element_mesh);

  inline void computeAffineFactorizedVolumeElementMeanAbsoluteResidual(
      const VolumeElementMeshDevice<VolumeElementTrait>& volume_element_mesh,
      Device::Array<Real, SimulationControl::kConservedVariableNumber>& residual_partial_buffer, Isize& partial_offset,
      ElementBucketRange bucket)
    requires IsFactorizedElement<VolumeElementTrait>;

  inline void computeRecursiveWoodburyVolumeElementMeanAbsoluteResidual(
      const VolumeElementMeshDevice<VolumeElementTrait>& volume_element_mesh,
      Device::Array<Real, SimulationControl::kConservedVariableNumber>& residual_partial_buffer, Isize& partial_offset,
      ElementBucketRange bucket)
    requires UsesRecursiveWoodburyMassInverse<VolumeElementTrait>;

  template <bool IsAffine = false>
  inline void computeDenseVolumeElementMeanAbsoluteResidual(
      const VolumeElementMeshDevice<VolumeElementTrait>& volume_element_mesh,
      Device::Array<Real, SimulationControl::kConservedVariableNumber>& residual_partial_buffer, Isize& partial_offset,
      ElementBucketRange bucket)
    requires(!UsesRecursiveWoodburyMassInverse<VolumeElementTrait> &&
             (!IsAffine || IsSimplexElement<VolumeElementTrait>));

  inline void computeVolumeElementMeanAbsoluteResidual(
      const VolumeElementMeshDevice<VolumeElementTrait>& volume_element_mesh,
      Device::Array<Real, SimulationControl::kConservedVariableNumber>& residual_partial_buffer, Isize& partial_offset);

  inline void transferVolumeElementCoefficientToDevice(
      const VolumeElementSolver<VolumeElementTrait, SimulationControl>& volume_element_solver);

  inline void transferVolumeElementCoefficientToHost(
      VolumeElementSolver<VolumeElementTrait, SimulationControl>& volume_element_solver);

  inline void transferVolumeElementGradientToHost(
      VolumeElementSolver<VolumeElementTrait, SimulationControl>& volume_element_solver)
    requires IsNS<SimulationControl::kEquationModel>;
};
#endif  // SUBROSA_DG_GPU

template <typename AdjacencyElementTrait, typename SimulationControl,
          EquationModelEnum EquationModelType =
              IsNS<SimulationControl::kEquationModel> ? EquationModelEnum::NS : EquationModelEnum::Euler>
struct AdjacencyElementSolverData;

template <typename AdjacencyElementTrait, typename SimulationControl>
struct AdjacencyElementSolverData<AdjacencyElementTrait, SimulationControl, EquationModelEnum::Euler> {
  Eigen::Array<
      Eigen::Matrix<Real, SimulationControl::kConservedVariableNumber, AdjacencyElementTrait::kQuadratureNumber>,
      Eigen::Dynamic, 1>
      interface_right_conserved_variable_;
  Eigen::Array<
      Eigen::Matrix<Real, SimulationControl::kComputationalVariableNumber, AdjacencyElementTrait::kQuadratureNumber>,
      Eigen::Dynamic, 1>
      boundary_dummy_right_computational_variable_;
};

template <typename AdjacencyElementTrait, typename SimulationControl>
struct AdjacencyElementSolverData<AdjacencyElementTrait, SimulationControl, EquationModelEnum::NS>
    : AdjacencyElementSolverData<AdjacencyElementTrait, SimulationControl, EquationModelEnum::Euler> {
  Eigen::Array<Eigen::Matrix<Real, SimulationControl::kConservedVariableNumber * SimulationControl::kDimension,
                             AdjacencyElementTrait::kQuadratureNumber>,
               Eigen::Dynamic, 1>
      interface_right_conserved_variable_gradient_;
};

#ifdef SUBROSA_DG_GPU
template <typename AdjacencyElementTrait, typename SimulationControl,
          EquationModelEnum EquationModelType =
              IsNS<SimulationControl::kEquationModel> ? EquationModelEnum::NS : EquationModelEnum::Euler>
struct AdjacencyElementSolverDataDevice;

template <typename AdjacencyElementTrait, typename SimulationControl>
struct AdjacencyElementSolverDataDevice<AdjacencyElementTrait, SimulationControl, EquationModelEnum::Euler> {
  Device::Array<Real, SimulationControl::kConservedVariableNumber, AdjacencyElementTrait::kQuadratureNumber>
      interface_right_conserved_variable_;
  Device::Array<Real, SimulationControl::kComputationalVariableNumber, AdjacencyElementTrait::kQuadratureNumber>
      boundary_dummy_right_computational_variable_;
};

template <typename AdjacencyElementTrait, typename SimulationControl>
struct AdjacencyElementSolverDataDevice<AdjacencyElementTrait, SimulationControl, EquationModelEnum::NS>
    : AdjacencyElementSolverDataDevice<AdjacencyElementTrait, SimulationControl, EquationModelEnum::Euler> {
  Device::Array<Real, SimulationControl::kConservedVariableNumber * SimulationControl::kDimension,
                AdjacencyElementTrait::kQuadratureNumber>
      interface_right_conserved_variable_gradient_;
};
#endif  // SUBROSA_DG_GPU

template <typename AdjacencyElementTrait, typename SimulationControl>
struct AdjacencyElementSolver : AdjacencyElementSolverData<AdjacencyElementTrait, SimulationControl> {
  Isize number_{0};

  Isize interior_number_{0};
  Isize boundary_number_{0};
  Isize interface_number_{0};

  Isize interior_static_number_{0};
  Isize boundary_static_number_{0};

  Isize rotate_number_{0};
  Isize interior_rotate_number_{0};
  Isize boundary_rotate_number_{0};

  inline void initializeAdjacencyElementSolver(
      const AdjacencyElementMesh<AdjacencyElementTrait>& adjacency_element_mesh);

  inline void updateAdjacencyElementBoundaryVariable(
      const AdjacencyElementMesh<AdjacencyElementTrait>& adjacency_element_mesh, /*const*/ Real time);

  inline void updateAdjacencyElementInterfaceVariable(Mesh<SimulationControl>& mesh,
                                                      const Solver<SimulationControl>& solver);

  inline void updateAdjacencyElementInterfaceVariableGradient(const Mesh<SimulationControl>& mesh,
                                                              const Solver<SimulationControl>& solver);

  inline void rotateAdjacencyElementMesh(
      AdjacencyElementMesh<AdjacencyElementTrait>& adjacency_element_mesh,
      const Eigen::Vector<Real, SimulationControl::kDimension>& rotation_center,
      const Eigen::Matrix<Real, SimulationControl::kDimension, SimulationControl::kDimension>& rotation_matrix);

  [[nodiscard]] inline Eigen::Ref<
      Eigen::Matrix<Real, SimulationControl::kConservedVariableNumber, AdjacencyElementTrait::kQuadratureNumber>>
  getVariableAdjacencyQuadrature(Solver<SimulationControl>& solver, const AdjacencyParent& parent);

  inline void computeInteriorAdjacencyElementQuadrature(const Mesh<SimulationControl>& mesh,
                                                        Solver<SimulationControl>& solver);

  inline void computeBoundaryAdjacencyElementQuadrature(const Mesh<SimulationControl>& mesh,
                                                        Solver<SimulationControl>& solver);

  inline void computeInterfaceAdjacencyElementQuadrature(const Mesh<SimulationControl>& mesh,
                                                         Solver<SimulationControl>& solver);

  [[nodiscard]] inline Eigen::Ref<
      Eigen::Matrix<Real, SimulationControl::kConservedVariableNumber, AdjacencyElementTrait::kQuadratureNumber>>
  getVariableGradientAdjacencyQuadrature(Solver<SimulationControl>& solver, const AdjacencyParent& parent);

  inline void computeInteriorAdjacencyElementGradientQuadrature(const Mesh<SimulationControl>& mesh,
                                                                Solver<SimulationControl>& solver);

  inline void computeBoundaryAdjacencyElementGradientQuadrature(const Mesh<SimulationControl>& mesh,
                                                                Solver<SimulationControl>& solver);

  inline void computeInterfaceAdjacencyElementGradientQuadrature(const Mesh<SimulationControl>& mesh,
                                                                 Solver<SimulationControl>& solver);
};

#ifdef SUBROSA_DG_GPU
template <int Tag>
struct EmptyParentVolumeViewDevice {};

template <typename VolumeElementTrait, typename SimulationControl,
          ViscousFluxEnum ViscousFluxType =
              IsNS<SimulationControl::kEquationModel> ? SimulationControl::kViscousFlux : ViscousFluxEnum::None>
struct AdjacencyParentGradientViewDevice {};

template <typename VolumeElementTrait, typename SimulationControl>
struct AdjacencyParentGradientViewDevice<VolumeElementTrait, SimulationControl, ViscousFluxEnum::BR1> {
  Device::ArrayView<const Real, SimulationControl::kConservedVariableNumber * SimulationControl::kDimension,
                    VolumeElementTrait::kBasisFunctionNumber>
      variable_gradient_basis_function_coefficient_;
};

template <typename VolumeElementTrait, typename SimulationControl>
struct AdjacencyParentGradientViewDevice<VolumeElementTrait, SimulationControl, ViscousFluxEnum::BR2> {
  Device::FaceContiguousArrayView<const Real, VolumeElementTrait,
                                  SimulationControl::kConservedVariableNumber * SimulationControl::kDimension,
                                  FaceExtentEnum::Node>
      variable_interface_gradient_basis_function_coefficient_;
};

template <typename VolumeElementTrait, typename SimulationControl>
struct AdjacencyInterfaceParentViewDevice : AdjacencyParentGradientViewDevice<VolumeElementTrait, SimulationControl> {
  Device::ArrayView<const Real, SimulationControl::kConservedVariableNumber, VolumeElementTrait::kBasisFunctionNumber>
      variable_basis_function_coefficient_;

  [[nodiscard]] static AdjacencyInterfaceParentViewDevice make(const SolverDevice<SimulationControl>& solver) {
    const VolumeElementSolverDevice<VolumeElementTrait, SimulationControl>& volume_element_solver =
        solver.*SolverDevice<SimulationControl>::template getVolumeElement<VolumeElementTrait>();
    AdjacencyInterfaceParentViewDevice view;
    view.variable_basis_function_coefficient_ = volume_element_solver.variable_basis_function_coefficient_.view();
    if constexpr (IsNS<SimulationControl::kEquationModel>) {
      if constexpr (SimulationControl::kViscousFlux == ViscousFluxEnum::BR1) {
        view.variable_gradient_basis_function_coefficient_ =
            volume_element_solver.variable_gradient_basis_function_coefficient_.view();
      } else if constexpr (SimulationControl::kViscousFlux == ViscousFluxEnum::BR2) {
        view.variable_interface_gradient_basis_function_coefficient_ =
            volume_element_solver.variable_interface_gradient_basis_function_coefficient_.view();
      }
    }
    return view;
  }
};

template <typename VolumeElementTrait, typename SimulationControl,
          bool HasGradient = IsNS<SimulationControl::kEquationModel>>
struct AdjacencyFluxParentGradientViewDevice {};

template <typename VolumeElementTrait, typename SimulationControl>
struct AdjacencyFluxParentGradientViewDevice<VolumeElementTrait, SimulationControl, true> {
  Device::FaceContiguousArrayView<Real, VolumeElementTrait, SimulationControl::kConservedVariableNumber>
      variable_gradient_adjacency_quadrature_;
};

template <typename VolumeElementTrait, typename SimulationControl>
struct AdjacencyFluxParentViewDevice : AdjacencyInterfaceParentViewDevice<VolumeElementTrait, SimulationControl>,
                                       AdjacencyFluxParentGradientViewDevice<VolumeElementTrait, SimulationControl> {
  Device::DenseVectorView<const Real, VolumeElementTrait::kAllAdjacencyBasisValueNumber>
      nodal_adjacency_basis_function_;
  Device::ArrayView<const Real, SimulationControl::kDimension, VolumeElementTrait::kAllNodeNumber>
      variable_rotation_velocity_coefficient_;
  Device::FaceContiguousArrayView<Real, VolumeElementTrait, SimulationControl::kConservedVariableNumber>
      variable_adjacency_quadrature_;

  [[nodiscard]] static AdjacencyFluxParentViewDevice make(const MeshDevice<SimulationControl>& mesh,
                                                          SolverDevice<SimulationControl>& solver) {
    const VolumeElementMeshDevice<VolumeElementTrait>& volume_element_mesh =
        mesh.*MeshDevice<SimulationControl>::template getVolumeElement<VolumeElementTrait>();
    VolumeElementSolverDevice<VolumeElementTrait, SimulationControl>& volume_element_solver =
        solver.*SolverDevice<SimulationControl>::template getVolumeElement<VolumeElementTrait>();
    AdjacencyFluxParentViewDevice view;
    static_cast<AdjacencyInterfaceParentViewDevice<VolumeElementTrait, SimulationControl>&>(view) =
        AdjacencyInterfaceParentViewDevice<VolumeElementTrait, SimulationControl>::make(solver);
    view.nodal_adjacency_basis_function_ = volume_element_mesh.nodal_adjacency_basis_function_.view();
    view.variable_rotation_velocity_coefficient_ = volume_element_solver.variable_rotation_velocity_coefficient_.view();
    view.variable_adjacency_quadrature_ = volume_element_solver.variable_adjacency_quadrature_.view();
    if constexpr (IsNS<SimulationControl::kEquationModel>) {
      view.variable_gradient_adjacency_quadrature_ =
          volume_element_solver.variable_gradient_adjacency_quadrature_.view();
    }
    return view;
  }
};

template <typename AdjacencyElementTrait, typename SimulationControl, template <typename, typename> typename ParentView>
struct AdjacencyParentPackDataDevice;

template <int PolynomialOrder, typename SimulationControl, template <typename, typename> typename ParentView>
struct AdjacencyParentPackDataDevice<AdjacencyPointTrait<PolynomialOrder>, SimulationControl, ParentView> {
  using LineTrait = VolumeLineTrait<PolynomialOrder>;

  ParentView<LineTrait, SimulationControl> line_;

  template <typename VolumeElementTrait, typename Self>
  [[nodiscard]] constexpr decltype(auto) get(this Self&& self) {
    if constexpr (VolumeElementTrait::kElementType == ElementEnum::Line) {
      return std::forward_like<Self>(self.line_);
    } else {
      static_assert(false, "Unsupported VolumeElementTrait for AdjacencyPointTrait.");
    }
  }
};

template <int PolynomialOrder, typename SimulationControl, template <typename, typename> typename ParentView>
struct AdjacencyParentPackDataDevice<AdjacencyLineTrait<PolynomialOrder>, SimulationControl, ParentView> {
  using TriangleTrait = VolumeTriangleTrait<PolynomialOrder>;
  using QuadrangleTrait = VolumeQuadrangleTrait<PolynomialOrder>;

  [[no_unique_address]] std::conditional_t<HasTriangle<SimulationControl::kMeshModel>,
                                           ParentView<TriangleTrait, SimulationControl>, EmptyParentVolumeViewDevice<0>>
      triangle_;
  [[no_unique_address]] std::conditional_t<HasQuadrangle<SimulationControl::kMeshModel>,
                                           ParentView<QuadrangleTrait, SimulationControl>,
                                           EmptyParentVolumeViewDevice<1>> quadrangle_;

  template <typename VolumeElementTrait, typename Self>
  [[nodiscard]] constexpr decltype(auto) get(this Self&& self) {
    using enum ElementEnum;
    if constexpr (HasTriangle<SimulationControl::kMeshModel> && VolumeElementTrait::kElementType == Triangle) {
      return std::forward_like<Self>(self.triangle_);
    } else if constexpr (HasQuadrangle<SimulationControl::kMeshModel> &&
                         VolumeElementTrait::kElementType == Quadrangle) {
      return std::forward_like<Self>(self.quadrangle_);
    } else {
      static_assert(false, "Unsupported VolumeElementTrait for AdjacencyLineTrait.");
    }
  }
};

template <int PolynomialOrder, typename SimulationControl, template <typename, typename> typename ParentView>
struct AdjacencyParentPackDataDevice<AdjacencyTriangleTrait<PolynomialOrder>, SimulationControl, ParentView> {
  using TetrahedronTrait = VolumeTetrahedronTrait<PolynomialOrder>;
  using PyramidTrait = VolumePyramidTrait<PolynomialOrder>;
  using PrismTrait = VolumePrismTrait<PolynomialOrder>;

  [[no_unique_address]] std::conditional_t<HasTetrahedron<SimulationControl::kMeshModel>,
                                           ParentView<TetrahedronTrait, SimulationControl>,
                                           EmptyParentVolumeViewDevice<0>> tetrahedron_;
  [[no_unique_address]] std::conditional_t<HasPyramid<SimulationControl::kMeshModel>,
                                           ParentView<PyramidTrait, SimulationControl>, EmptyParentVolumeViewDevice<1>>
      pyramid_;
  [[no_unique_address]] std::conditional_t<HasPrism<SimulationControl::kMeshModel>,
                                           ParentView<PrismTrait, SimulationControl>, EmptyParentVolumeViewDevice<2>>
      prism_;

  template <typename VolumeElementTrait, typename Self>
  [[nodiscard]] constexpr decltype(auto) get(this Self&& self) {
    using enum ElementEnum;
    if constexpr (HasTetrahedron<SimulationControl::kMeshModel> && VolumeElementTrait::kElementType == Tetrahedron) {
      return std::forward_like<Self>(self.tetrahedron_);
    } else if constexpr (HasPyramid<SimulationControl::kMeshModel> && VolumeElementTrait::kElementType == Pyramid) {
      return std::forward_like<Self>(self.pyramid_);
    } else if constexpr (HasPrism<SimulationControl::kMeshModel> && VolumeElementTrait::kElementType == Prism) {
      return std::forward_like<Self>(self.prism_);
    } else {
      static_assert(false, "Unsupported VolumeElementTrait for AdjacencyTriangleTrait.");
    }
  }
};

template <int PolynomialOrder, typename SimulationControl, template <typename, typename> typename ParentView>
struct AdjacencyParentPackDataDevice<AdjacencyQuadrangleTrait<PolynomialOrder>, SimulationControl, ParentView> {
  using PyramidTrait = VolumePyramidTrait<PolynomialOrder>;
  using PrismTrait = VolumePrismTrait<PolynomialOrder>;
  using HexahedronTrait = VolumeHexahedronTrait<PolynomialOrder>;

  [[no_unique_address]] std::conditional_t<HasPyramid<SimulationControl::kMeshModel>,
                                           ParentView<PyramidTrait, SimulationControl>, EmptyParentVolumeViewDevice<0>>
      pyramid_;
  [[no_unique_address]] std::conditional_t<HasPrism<SimulationControl::kMeshModel>,
                                           ParentView<PrismTrait, SimulationControl>, EmptyParentVolumeViewDevice<1>>
      prism_;
  [[no_unique_address]] std::conditional_t<HasHexahedron<SimulationControl::kMeshModel>,
                                           ParentView<HexahedronTrait, SimulationControl>,
                                           EmptyParentVolumeViewDevice<2>> hexahedron_;

  template <typename VolumeElementTrait, typename Self>
  [[nodiscard]] constexpr decltype(auto) get(this Self&& self) {
    using enum ElementEnum;
    if constexpr (HasPyramid<SimulationControl::kMeshModel> && VolumeElementTrait::kElementType == Pyramid) {
      return std::forward_like<Self>(self.pyramid_);
    } else if constexpr (HasPrism<SimulationControl::kMeshModel> && VolumeElementTrait::kElementType == Prism) {
      return std::forward_like<Self>(self.prism_);
    } else if constexpr (HasHexahedron<SimulationControl::kMeshModel> &&
                         VolumeElementTrait::kElementType == Hexahedron) {
      return std::forward_like<Self>(self.hexahedron_);
    } else {
      static_assert(false, "Unsupported VolumeElementTrait for AdjacencyQuadrangleTrait.");
    }
  }
};

template <typename AdjacencyElementTrait, typename SimulationControl, template <typename, typename> typename ParentView>
struct AdjacencyParentPackDevice : AdjacencyParentPackDataDevice<AdjacencyElementTrait, SimulationControl, ParentView> {
  template <typename Callback>
  constexpr decltype(auto) dispatch(const Isize parent_gmsh_type, Callback&& callback) const {
    return dispatchAdjacencyParentVolumeElement<AdjacencyElementTrait, SimulationControl>(
        parent_gmsh_type, [&]<typename VolumeElementTrait>() -> decltype(auto) {
          return callback.template operator()<VolumeElementTrait>(this->template get<VolumeElementTrait>());
        });
  }

  template <typename... Args>
  void fill(Args&&... args) {
    forEachAdjacencyParentVolumeElement<AdjacencyElementTrait, SimulationControl::kMeshModel>(
        [&]<typename VolumeElementTrait>() -> void {
          this->template get<VolumeElementTrait>() =
              ParentView<VolumeElementTrait, SimulationControl>::make(std::forward<Args>(args)...);
        });
  }

  template <typename... Args>
  [[nodiscard]] static AdjacencyParentPackDevice make(Args&&... args) {
    AdjacencyParentPackDevice pack;
    pack.fill(std::forward<Args>(args)...);
    return pack;
  }
};

template <typename AdjacencyElementTrait, typename SimulationControl>
using AdjacencyInterfaceParentPackDevice =
    AdjacencyParentPackDevice<AdjacencyElementTrait, SimulationControl, AdjacencyInterfaceParentViewDevice>;

template <typename AdjacencyElementTrait, typename SimulationControl>
struct AdjacencyFluxParentPackDevice
    : AdjacencyParentPackDevice<AdjacencyElementTrait, SimulationControl, AdjacencyFluxParentViewDevice> {
  [[nodiscard]] static AdjacencyFluxParentPackDevice make(const MeshDevice<SimulationControl>& mesh,
                                                          SolverDevice<SimulationControl>& solver) {
    AdjacencyFluxParentPackDevice pack;
    pack.fill(mesh, solver);
    return pack;
  }

  [[nodiscard]] const Real* getAdjacencyBasisFunctionSlice(const AdjacencyParent& parent) const {
    return this->dispatch(
        parent.gmsh_type_,
        [&]<typename VolumeElementTrait>(
            const AdjacencyFluxParentViewDevice<VolumeElementTrait, SimulationControl>& parent_view) -> const Real* {
          return parent_view.nodal_adjacency_basis_function_.data() +
                 VolumeElementTrait::kAdjacencyBasisValueSequence[static_cast<Usize>(parent.adjacency_sequence_)];
        });
  }

  [[nodiscard]] Device::FaceMatrixView<const Real,
                                       SimulationControl::kConservedVariableNumber * SimulationControl::kDimension,
                                       AdjacencyElementTrait::kBasisFunctionNumber>
  getVariableInterfaceGradientFace(const AdjacencyParent& parent) const
    requires(IsNS<SimulationControl::kEquationModel> && SimulationControl::kViscousFlux == ViscousFluxEnum::BR2)
  {
    return this->dispatch(
        parent.gmsh_type_,
        [&]<typename VolumeElementTrait>(
            const AdjacencyFluxParentViewDevice<VolumeElementTrait, SimulationControl>& parent_view)
            -> Device::FaceMatrixView<const Real,
                                      SimulationControl::kConservedVariableNumber * SimulationControl::kDimension,
                                      AdjacencyElementTrait::kBasisFunctionNumber> {
          return parent_view.variable_interface_gradient_basis_function_coefficient_
              .template face<AdjacencyElementTrait::kBasisFunctionNumber>(parent.index_, parent.adjacency_sequence_);
        });
  }

  [[nodiscard]] Device::FaceMatrixView<Real, SimulationControl::kConservedVariableNumber,
                                       AdjacencyElementTrait::kQuadratureNumber>
  getVariableAdjacencyQuadratureFace(const AdjacencyParent& parent) const {
    return this->dispatch(
        parent.gmsh_type_,
        [&]<typename VolumeElementTrait>(
            const AdjacencyFluxParentViewDevice<VolumeElementTrait, SimulationControl>& parent_view)
            -> Device::FaceMatrixView<Real, SimulationControl::kConservedVariableNumber,
                                      AdjacencyElementTrait::kQuadratureNumber> {
          return parent_view.variable_adjacency_quadrature_.template face<AdjacencyElementTrait::kQuadratureNumber>(
              parent.index_, parent.adjacency_sequence_);
        });
  }

  [[nodiscard]] Device::FaceMatrixView<Real, SimulationControl::kConservedVariableNumber,
                                       AdjacencyElementTrait::kQuadratureNumber>
  getVariableGradientAdjacencyQuadratureFace(const AdjacencyParent& parent) const {
    return this->dispatch(parent.gmsh_type_,
                          [&]<typename VolumeElementTrait>(
                              const AdjacencyFluxParentViewDevice<VolumeElementTrait, SimulationControl>& parent_view)
                              -> Device::FaceMatrixView<Real, SimulationControl::kConservedVariableNumber,
                                                        AdjacencyElementTrait::kQuadratureNumber> {
                            return parent_view.variable_gradient_adjacency_quadrature_
                                .template face<AdjacencyElementTrait::kQuadratureNumber>(parent.index_,
                                                                                         parent.adjacency_sequence_);
                          });
  }
};

template <typename AdjacencyElementTrait, typename SimulationControl>
struct AdjacencyElementSolverDevice : AdjacencyElementSolverDataDevice<AdjacencyElementTrait, SimulationControl> {
  Isize number_{0};

  Isize interior_number_{0};
  Isize boundary_number_{0};
  Isize interface_number_{0};

  Isize interior_static_number_{0};
  Isize boundary_static_number_{0};

  Isize rotate_number_{0};
  Isize interior_rotate_number_{0};
  Isize boundary_rotate_number_{0};

  inline void transferAdjacencyElementSolverToDevice(
      const AdjacencyElementSolver<AdjacencyElementTrait, SimulationControl>& adjacency_element_solver);

  inline void updateAdjacencyElementBoundaryVariable(
      const AdjacencyElementMeshDevice<AdjacencyElementTrait>& adjacency_element_mesh, /*const*/ Real time);

  inline void updateAdjacencyElementInterfaceVariable(MeshDevice<SimulationControl>& mesh,
                                                      const SolverDevice<SimulationControl>& solver);

  inline void updateAdjacencyElementInterfaceVariableGradient(const MeshDevice<SimulationControl>& mesh,
                                                              const SolverDevice<SimulationControl>& solver);

  inline void rotateAdjacencyElementMesh(
      AdjacencyElementMeshDevice<AdjacencyElementTrait>& adjacency_element_mesh,
      const Device::Vector<Real, SimulationControl::kDimension>& rotation_center,
      const Device::Matrix<Real, SimulationControl::kDimension, SimulationControl::kDimension>& rotation_matrix);

  inline void computeInteriorAdjacencyElementQuadrature(const MeshDevice<SimulationControl>& mesh,
                                                        SolverDevice<SimulationControl>& solver);

  inline void computeBoundaryAdjacencyElementQuadrature(const MeshDevice<SimulationControl>& mesh,
                                                        SolverDevice<SimulationControl>& solver);

  inline void computeInterfaceAdjacencyElementQuadrature(const MeshDevice<SimulationControl>& mesh,
                                                         SolverDevice<SimulationControl>& solver);

  inline void computeInteriorAdjacencyElementGradientQuadrature(const MeshDevice<SimulationControl>& mesh,
                                                                SolverDevice<SimulationControl>& solver);

  inline void computeBoundaryAdjacencyElementGradientQuadrature(const MeshDevice<SimulationControl>& mesh,
                                                                SolverDevice<SimulationControl>& solver);

  inline void computeInterfaceAdjacencyElementGradientQuadrature(const MeshDevice<SimulationControl>& mesh,
                                                                 SolverDevice<SimulationControl>& solver);
};
#endif  // SUBROSA_DG_GPU

template <typename SimulationControl>
struct SolverBase {
#ifdef SUBROSA_DG_DEVELOP
  const int error_output_interval_{1};
#else
  const int error_output_interval_{10};
#endif
  std::filesystem::path raw_binary_path_;
  std::stringstream raw_binary_ss_;
  std::fstream error_finout_;
  std::future<void> write_raw_binary_future_;

  bool has_rotate_{false};
  Eigen::Vector<Real, SimulationControl::kDimension> rotation_center_;
  Eigen::Vector<Real, 3> rotation_axis_{0.0_r, 0.0_r, 1.0_r};
  Real rotation_angular_velocity_{0.0_r};
  Eigen::Matrix<Real, SimulationControl::kDimension, SimulationControl::kDimension> rotation_matrix_{
      Eigen::Matrix<Real, SimulationControl::kDimension, SimulationControl::kDimension>::Identity()};

  Eigen::Vector<Real, SimulationControl::kConservedVariableNumber> residual_;
};

#ifdef SUBROSA_DG_GPU
template <typename SimulationControl>
struct SolverDeviceBase {
  bool has_rotate_{false};
  Device::Vector<Real, SimulationControl::kDimension> rotation_center_;
  Device::Vector<Real, 3> rotation_axis_;
  Real rotation_angular_velocity_{0.0_r};
  Device::Matrix<Real, SimulationControl::kDimension, SimulationControl::kDimension> rotation_matrix_;

  Device::Vector<Real, SimulationControl::kConservedVariableNumber> residual_;
  Device::Array<Real, SimulationControl::kConservedVariableNumber> residual_partial_buffer_;
};
#endif  // SUBROSA_DG_GPU

template <typename SimulationControl, int Dimension = SimulationControl::kDimension>
struct SolverData;

template <typename SimulationControl>
struct SolverData<SimulationControl, 1> : SolverBase<SimulationControl> {
  VolumeElementSolver<VolumeLineTrait<SimulationControl::kPolynomialOrder>, SimulationControl> line_;
  AdjacencyElementSolver<AdjacencyPointTrait<SimulationControl::kPolynomialOrder>, SimulationControl> point_;
};

template <typename SimulationControl>
struct SolverData<SimulationControl, 2> : SolverBase<SimulationControl> {
  VolumeElementSolver<VolumeTriangleTrait<SimulationControl::kPolynomialOrder>, SimulationControl> triangle_;
  VolumeElementSolver<VolumeQuadrangleTrait<SimulationControl::kPolynomialOrder>, SimulationControl> quadrangle_;
  AdjacencyElementSolver<AdjacencyLineTrait<SimulationControl::kPolynomialOrder>, SimulationControl> line_;
};

template <typename SimulationControl>
struct SolverData<SimulationControl, 3> : SolverBase<SimulationControl> {
  VolumeElementSolver<VolumeTetrahedronTrait<SimulationControl::kPolynomialOrder>, SimulationControl> tetrahedron_;
  VolumeElementSolver<VolumePyramidTrait<SimulationControl::kPolynomialOrder>, SimulationControl> pyramid_;
  VolumeElementSolver<VolumePrismTrait<SimulationControl::kPolynomialOrder>, SimulationControl> prism_;
  VolumeElementSolver<VolumeHexahedronTrait<SimulationControl::kPolynomialOrder>, SimulationControl> hexahedron_;
  AdjacencyElementSolver<AdjacencyTriangleTrait<SimulationControl::kPolynomialOrder>, SimulationControl> triangle_;
  AdjacencyElementSolver<AdjacencyQuadrangleTrait<SimulationControl::kPolynomialOrder>, SimulationControl> quadrangle_;
};

#ifdef SUBROSA_DG_GPU
template <typename SimulationControl, int Dimension = SimulationControl::kDimension>
struct SolverDataDevice;

template <typename SimulationControl>
struct SolverDataDevice<SimulationControl, 1> : SolverDeviceBase<SimulationControl> {
  VolumeElementSolverDevice<VolumeLineTrait<SimulationControl::kPolynomialOrder>, SimulationControl> line_;
  AdjacencyElementSolverDevice<AdjacencyPointTrait<SimulationControl::kPolynomialOrder>, SimulationControl> point_;
};

template <typename SimulationControl>
struct SolverDataDevice<SimulationControl, 2> : SolverDeviceBase<SimulationControl> {
  VolumeElementSolverDevice<VolumeTriangleTrait<SimulationControl::kPolynomialOrder>, SimulationControl> triangle_;
  VolumeElementSolverDevice<VolumeQuadrangleTrait<SimulationControl::kPolynomialOrder>, SimulationControl> quadrangle_;
  AdjacencyElementSolverDevice<AdjacencyLineTrait<SimulationControl::kPolynomialOrder>, SimulationControl> line_;
};

template <typename SimulationControl>
struct SolverDataDevice<SimulationControl, 3> : SolverDeviceBase<SimulationControl> {
  VolumeElementSolverDevice<VolumeTetrahedronTrait<SimulationControl::kPolynomialOrder>, SimulationControl>
      tetrahedron_;
  VolumeElementSolverDevice<VolumePyramidTrait<SimulationControl::kPolynomialOrder>, SimulationControl> pyramid_;
  VolumeElementSolverDevice<VolumePrismTrait<SimulationControl::kPolynomialOrder>, SimulationControl> prism_;
  VolumeElementSolverDevice<VolumeHexahedronTrait<SimulationControl::kPolynomialOrder>, SimulationControl> hexahedron_;
  AdjacencyElementSolverDevice<AdjacencyTriangleTrait<SimulationControl::kPolynomialOrder>, SimulationControl>
      triangle_;
  AdjacencyElementSolverDevice<AdjacencyQuadrangleTrait<SimulationControl::kPolynomialOrder>, SimulationControl>
      quadrangle_;
};
#endif  // SUBROSA_DG_GPU

template <typename SimulationControl>
struct Solver : SolverData<SimulationControl> {
  template <typename VolumeElementTrait>
  static VolumeElementSolver<VolumeElementTrait, SimulationControl> Solver::* getVolumeElement() {
    using enum ElementEnum;
    if constexpr (SimulationControl::kDimension == 1 && VolumeElementTrait::kElementType == Line) {
      return &Solver<SimulationControl>::line_;
    } else if constexpr (SimulationControl::kDimension == 2 && VolumeElementTrait::kElementType == Triangle) {
      return &Solver<SimulationControl>::triangle_;
    } else if constexpr (SimulationControl::kDimension == 2 && VolumeElementTrait::kElementType == Quadrangle) {
      return &Solver<SimulationControl>::quadrangle_;
    } else if constexpr (SimulationControl::kDimension == 3 && VolumeElementTrait::kElementType == Tetrahedron) {
      return &Solver<SimulationControl>::tetrahedron_;
    } else if constexpr (SimulationControl::kDimension == 3 && VolumeElementTrait::kElementType == Pyramid) {
      return &Solver<SimulationControl>::pyramid_;
    } else if constexpr (SimulationControl::kDimension == 3 && VolumeElementTrait::kElementType == Prism) {
      return &Solver<SimulationControl>::prism_;
    } else if constexpr (SimulationControl::kDimension == 3 && VolumeElementTrait::kElementType == Hexahedron) {
      return &Solver<SimulationControl>::hexahedron_;
    } else {
      static_assert(false, "Unsupported VolumeElementTrait.");
    }
  }

  template <typename AdjacencyElementTrait>
  static AdjacencyElementSolver<AdjacencyElementTrait, SimulationControl> Solver::* getAdjacencyElement() {
    using enum ElementEnum;
    if constexpr (SimulationControl::kDimension == 1 && AdjacencyElementTrait::kElementType == Point) {
      return &Solver<SimulationControl>::point_;
    } else if constexpr (SimulationControl::kDimension == 2 && AdjacencyElementTrait::kElementType == Line) {
      return &Solver<SimulationControl>::line_;
    } else if constexpr (SimulationControl::kDimension == 3 && AdjacencyElementTrait::kElementType == Triangle) {
      return &Solver<SimulationControl>::triangle_;
    } else if constexpr (SimulationControl::kDimension == 3 && AdjacencyElementTrait::kElementType == Quadrangle) {
      return &Solver<SimulationControl>::quadrangle_;
    } else {
      static_assert(false, "Unsupported AdjacencyElementTrait.");
    }
  }

  inline void initializeSolver(const Mesh<SimulationControl>& mesh);

  inline void initializeBasisFunctionCoefficient(const Mesh<SimulationControl>& mesh);

  inline void updateBoundaryVariable(const Mesh<SimulationControl>& mesh, /*const*/ Real time);

  inline void updateInterfaceVariable(Mesh<SimulationControl>& mesh);

  inline void updateInterfaceVariableGradient(const Mesh<SimulationControl>& mesh);

  inline void copyBasisFunctionCoefficient();

  inline void rotateMesh(Mesh<SimulationControl>& mesh, /*const*/ Real time);

  inline void computeVolumeQuadrature(const Mesh<SimulationControl>& mesh,
                                      const SourceTerm<SimulationControl>& source_term);

  inline void computeVolumeGradientQuadrature(const Mesh<SimulationControl>& mesh);

  inline void computeAdjacencyQuadrature(const Mesh<SimulationControl>& mesh);

  inline void computeAdjacencyGradientQuadrature(const Mesh<SimulationControl>& mesh);

  inline void updateBasisFunctionCoefficient(const Mesh<SimulationControl>& mesh,
                                             const TimeIntegration<SimulationControl>& time_integration,
                                             /*const*/ int rk_step, /*const*/ bool store_residual = true);

  inline void updateGradientBasisFunctionCoefficient(const Mesh<SimulationControl>& mesh);

  inline void stepSolver(Mesh<SimulationControl>& mesh, const SourceTerm<SimulationControl>& source_term,
                         const TimeIntegration<SimulationControl>& time_integration,
                         /*const*/ bool store_residual = true);

  inline void stepView(Mesh<SimulationControl>& mesh, ViewSolver<SimulationControl>& view_solver,
                       const std::filesystem::path& raw_binary_path);

  inline void computeMeanAbsoluteResidual(const Mesh<SimulationControl>& mesh);

  inline void readRawBinary(const std::filesystem::path& raw_binary_path, Real& time);

  inline void writeRawBinary(const std::filesystem::path& raw_binary_path, /*const*/ Real time,
                             /*const*/ Real delta_time);
};

#ifdef SUBROSA_DG_GPU
template <typename SimulationControl>
struct SolverDevice : SolverDataDevice<SimulationControl> {
  template <typename VolumeElementTrait>
  static VolumeElementSolverDevice<VolumeElementTrait, SimulationControl> SolverDevice::* getVolumeElement() {
    using enum ElementEnum;
    if constexpr (SimulationControl::kDimension == 1 && VolumeElementTrait::kElementType == Line) {
      return &SolverDevice<SimulationControl>::line_;
    } else if constexpr (SimulationControl::kDimension == 2 && VolumeElementTrait::kElementType == Triangle) {
      return &SolverDevice<SimulationControl>::triangle_;
    } else if constexpr (SimulationControl::kDimension == 2 && VolumeElementTrait::kElementType == Quadrangle) {
      return &SolverDevice<SimulationControl>::quadrangle_;
    } else if constexpr (SimulationControl::kDimension == 3 && VolumeElementTrait::kElementType == Tetrahedron) {
      return &SolverDevice<SimulationControl>::tetrahedron_;
    } else if constexpr (SimulationControl::kDimension == 3 && VolumeElementTrait::kElementType == Pyramid) {
      return &SolverDevice<SimulationControl>::pyramid_;
    } else if constexpr (SimulationControl::kDimension == 3 && VolumeElementTrait::kElementType == Prism) {
      return &SolverDevice<SimulationControl>::prism_;
    } else if constexpr (SimulationControl::kDimension == 3 && VolumeElementTrait::kElementType == Hexahedron) {
      return &SolverDevice<SimulationControl>::hexahedron_;
    } else {
      static_assert(false, "Unsupported VolumeElementTrait.");
    }
  }

  template <typename AdjacencyElementTrait>
  static AdjacencyElementSolverDevice<AdjacencyElementTrait, SimulationControl> SolverDevice::* getAdjacencyElement() {
    using enum ElementEnum;
    if constexpr (SimulationControl::kDimension == 1 && AdjacencyElementTrait::kElementType == Point) {
      return &SolverDevice<SimulationControl>::point_;
    } else if constexpr (SimulationControl::kDimension == 2 && AdjacencyElementTrait::kElementType == Line) {
      return &SolverDevice<SimulationControl>::line_;
    } else if constexpr (SimulationControl::kDimension == 3 && AdjacencyElementTrait::kElementType == Triangle) {
      return &SolverDevice<SimulationControl>::triangle_;
    } else if constexpr (SimulationControl::kDimension == 3 && AdjacencyElementTrait::kElementType == Quadrangle) {
      return &SolverDevice<SimulationControl>::quadrangle_;
    } else {
      static_assert(false, "Unsupported AdjacencyElementTrait.");
    }
  }

  inline void transferSolverToDevice(const Solver<SimulationControl>& solver);

  inline void updateBoundaryVariable(const MeshDevice<SimulationControl>& mesh, /*const*/ Real time);

  inline void updateInterfaceVariable(MeshDevice<SimulationControl>& mesh);

  inline void updateInterfaceVariableGradient(const MeshDevice<SimulationControl>& mesh);

  inline void copyBasisFunctionCoefficient();

  inline void rotateMesh(MeshDevice<SimulationControl>& mesh, /*const*/ Real time);

  inline void computeVolumeQuadrature(const MeshDevice<SimulationControl>& mesh,
                                      [[maybe_unused]] const SourceTermDevice<SimulationControl>& source_term);

  inline void computeVolumeGradientQuadrature(const MeshDevice<SimulationControl>& mesh);

  inline void computeAdjacencyQuadrature(const MeshDevice<SimulationControl>& mesh);

  inline void computeAdjacencyGradientQuadrature(const MeshDevice<SimulationControl>& mesh);

  inline void updateBasisFunctionCoefficient(const MeshDevice<SimulationControl>& mesh,
                                             const TimeIntegration<SimulationControl>& time_integration,
                                             /*const*/ int rk_step, /*const*/ bool store_residual = true);

  inline void updateGradientBasisFunctionCoefficient(const MeshDevice<SimulationControl>& mesh);

  inline void stepSolver(MeshDevice<SimulationControl>& mesh, const SourceTermDevice<SimulationControl>& source_term,
                         const TimeIntegration<SimulationControl>& time_integration,
                         /*const*/ bool store_residual = true);

  inline void computeViewGradient(MeshDevice<SimulationControl>& mesh, /*const*/ Real time)
    requires IsNS<SimulationControl::kEquationModel>;

  inline void computeMeanAbsoluteResidual(const MeshDevice<SimulationControl>& mesh, Solver<SimulationControl>& solver);

  inline void transferCoefficientToDevice(const Solver<SimulationControl>& solver);

  inline void transferCoefficientToHost(Solver<SimulationControl>& solver);

  inline void transferGradientToHost(Solver<SimulationControl>& solver)
    requires IsNS<SimulationControl::kEquationModel>;
};
#endif  // SUBROSA_DG_GPU

}  // namespace SubrosaDG

#endif  // SUBROSA_DG_SOLVE_CONTROL_CPP_

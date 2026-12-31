/**
 * @file RotatingInterface.cpp
 * @brief The header file of rotating interface.
 *
 * @author Yufei.Liu, Calm.Liu@outlook.com
 * @date 2026-05-29
 *
 * @version 0.1.0
 * @copyright Copyright (c) 2022 - 2027 by SubrosaDG developers. All rights reserved.
 * SubrosaDG is free software and is distributed under the MIT license.
 */

#ifndef SUBROSA_DG_ROTATING_INTERFACE_CPP_
#define SUBROSA_DG_ROTATING_INTERFACE_CPP_

#include <oneapi/tbb.h>

#include <Eigen/Core>
#include <array>
#ifdef SUBROSA_DG_GPU
#include <sycl/sycl.hpp>
#endif  // SUBROSA_DG_GPU

#include "Mesh/InterfaceGeometry.cpp"
#include "Mesh/Polynomial.cpp"
#include "Mesh/ReadControl.cpp"
#include "Solver/SolveControl.cpp"
#include "Solver/ViscousFlux.cpp"
#include "Utils/WorkGroup.cpp"

namespace SubrosaDG {

template <typename VolumeElementTrait, typename SimulationControl>
inline void VolumeElementSolver<VolumeElementTrait, SimulationControl>::rotateVolumeElementMesh(
    VolumeElementMesh<VolumeElementTrait>& volume_element_mesh,
    const Eigen::Vector<Real, SimulationControl::kDimension>& rotation_center,
    [[maybe_unused]] const Eigen::Vector<Real, 3>& rotation_axis, const Real rotation_angular_velocity,
    const Eigen::Matrix<Real, SimulationControl::kDimension, SimulationControl::kDimension>& rotation_matrix) {
  if (this->rotate_number_ == 0) {
    return;
  }
  tbb::parallel_for(
      tbb::blocked_range<Isize>(0, this->rotate_number_), [&](const tbb::blocked_range<Isize>& range) -> void {
        for (Isize i = range.begin(); i != range.end(); i++) {
          const Isize element_index = i + this->static_number_;
          for (Isize j = 0; j < VolumeElementTrait::kAllNodeNumber; j++) {
            const Eigen::Vector<Real, SimulationControl::kDimension> rotated_offset =
                rotation_matrix * (volume_element_mesh.node_coordinate_initial_(i).col(j) - rotation_center);
            volume_element_mesh.node_coordinate_(element_index).col(j) = rotation_center + rotated_offset;
            if constexpr (SimulationControl::kDimension == 2) {
              this->variable_rotation_velocity_coefficient_(element_index)(0, j) =
                  -rotation_angular_velocity * rotated_offset(1);
              this->variable_rotation_velocity_coefficient_(element_index)(1, j) =
                  rotation_angular_velocity * rotated_offset(0);
            } else if constexpr (SimulationControl::kDimension == 3) {
              this->variable_rotation_velocity_coefficient_(element_index).col(j) =
                  rotation_angular_velocity * rotation_axis.cross(rotated_offset);
            }
          }
        }
      });
}

#ifdef SUBROSA_DG_GPU
template <typename VolumeElementTrait, typename SimulationControl>
inline void VolumeElementSolverDevice<VolumeElementTrait, SimulationControl>::rotateVolumeElementMesh(
    const VolumeElementMeshDevice<VolumeElementTrait>& volume_element_mesh,
    const Device::Vector<Real, SimulationControl::kDimension>& rotation_center,
    [[maybe_unused]] const Device::Vector<Real, 3>& rotation_axis, const Real rotation_angular_velocity,
    const Device::Matrix<Real, SimulationControl::kDimension, SimulationControl::kDimension>& rotation_matrix) {
  if (this->rotate_number_ == 0) {
    return;
  }
  using WorkGroup = Device::VolumeWorkGroup<VolumeElementTrait::kAllNodeNumber>;
  const Isize rotate_number = this->rotate_number_;
  const Isize static_number = this->static_number_;
  const Device::DenseVectorView<const Real, SimulationControl::kDimension> rotation_center_view =
      rotation_center.view();
  [[maybe_unused]] const Device::DenseVectorView<const Real, 3> rotation_axis_view = rotation_axis.view();
  const Device::DenseMatrixView<const Real, SimulationControl::kDimension, SimulationControl::kDimension>
      rotation_matrix_view = rotation_matrix.view();
  const Device::ArrayView<const Real, VolumeElementTrait::kDimension, VolumeElementTrait::kAllNodeNumber>
      node_coordinate_initial_array = volume_element_mesh.node_coordinate_initial_.view();
  const Device::ArrayView<Real, SimulationControl::kDimension, VolumeElementTrait::kAllNodeNumber>
      variable_rotation_velocity_coefficient_array = this->variable_rotation_velocity_coefficient_.view();
  queue.submit([&](sycl::handler& cgh) -> void {
    cgh.parallel_for(WorkGroup::getNdRange(rotate_number), [=](sycl::nd_item<1> index) -> void {
      const typename WorkGroup::WorkItem work_item{index, rotate_number};
      if (!work_item.isValid()) {
        return;
      }
      const Isize rotate_index = work_item.element_index_;
      const Isize element_index = rotate_index + static_number;
      const Device::MatrixView<const Real, VolumeElementTrait::kDimension, VolumeElementTrait::kAllNodeNumber>
          node_coordinate_initial = node_coordinate_initial_array.view(rotate_index);
      const Device::MatrixView<Real, SimulationControl::kDimension, VolumeElementTrait::kAllNodeNumber>
          variable_rotation_velocity_coefficient = variable_rotation_velocity_coefficient_array.view(element_index);
      for (Isize j = work_item.local_thread_; j < VolumeElementTrait::kAllNodeNumber;
           j += WorkGroup::kThreadPerElement) {
        Device::StaticVector<Real, SimulationControl::kDimension> initial_offset;
        for (Isize n = 0; n < SimulationControl::kDimension; n++) {
          initial_offset(n) = node_coordinate_initial(n, j) - rotation_center_view(n);
        }
        Device::StaticVector<Real, SimulationControl::kDimension> rotated_offset;
        for (Isize m = 0; m < SimulationControl::kDimension; m++) {
          Real sum = 0.0_r;
          for (Isize n = 0; n < SimulationControl::kDimension; n++) {
            sum += rotation_matrix_view(m, n) * initial_offset(n);
          }
          rotated_offset(m) = sum;
        }
        if constexpr (SimulationControl::kDimension == 2) {
          variable_rotation_velocity_coefficient(0, j) = -rotation_angular_velocity * rotated_offset(1);
          variable_rotation_velocity_coefficient(1, j) = rotation_angular_velocity * rotated_offset(0);
        } else if constexpr (SimulationControl::kDimension == 3) {
          variable_rotation_velocity_coefficient(0, j) =
              rotation_angular_velocity *
              (rotation_axis_view(1) * rotated_offset(2) - rotation_axis_view(2) * rotated_offset(1));
          variable_rotation_velocity_coefficient(1, j) =
              rotation_angular_velocity *
              (rotation_axis_view(2) * rotated_offset(0) - rotation_axis_view(0) * rotated_offset(2));
          variable_rotation_velocity_coefficient(2, j) =
              rotation_angular_velocity *
              (rotation_axis_view(0) * rotated_offset(1) - rotation_axis_view(1) * rotated_offset(0));
        }
      }
    });
  });
}
#endif  // SUBROSA_DG_GPU

template <typename AdjacencyElementTrait, typename SimulationControl>
inline void AdjacencyElementSolver<AdjacencyElementTrait, SimulationControl>::rotateAdjacencyElementMesh(
    AdjacencyElementMesh<AdjacencyElementTrait>& adjacency_element_mesh,
    const Eigen::Vector<Real, SimulationControl::kDimension>& rotation_center,
    const Eigen::Matrix<Real, SimulationControl::kDimension, SimulationControl::kDimension>& rotation_matrix) {
  if (this->rotate_number_ == 0) {
    return;
  }
  tbb::parallel_for(
      tbb::blocked_range<Isize>(0, this->rotate_number_), [&](const tbb::blocked_range<Isize>& range) -> void {
        for (Isize i = range.begin(); i != range.end(); i++) {
          const Isize element_index = adjacency_element_mesh.getRotateElementIndex(i);
          for (Isize j = 0; j < AdjacencyElementTrait::kAllNodeNumber; j++) {
            adjacency_element_mesh.node_coordinate_(element_index).col(j) =
                rotation_center +
                rotation_matrix *
                    (adjacency_element_mesh.node_coordinate_initial_(element_index).col(j) - rotation_center);
          }
        }
      });
}

#ifdef SUBROSA_DG_GPU
template <typename AdjacencyElementTrait, typename SimulationControl>
inline void AdjacencyElementSolverDevice<AdjacencyElementTrait, SimulationControl>::rotateAdjacencyElementMesh(
    AdjacencyElementMeshDevice<AdjacencyElementTrait>& adjacency_element_mesh,
    const Device::Vector<Real, SimulationControl::kDimension>& rotation_center,
    const Device::Matrix<Real, SimulationControl::kDimension, SimulationControl::kDimension>& rotation_matrix) {
  if (this->rotate_number_ == 0) {
    return;
  }
  using WorkGroup = Device::AdjacencyWorkGroup<AdjacencyElementTrait::kAllNodeNumber>;
  const Isize rotate_number = this->rotate_number_;
  const AdjacencyRotateIndexViewDevice rotate_index_view = adjacency_element_mesh.rotateIndexView();
  const Device::DenseVectorView<const Real, SimulationControl::kDimension> rotation_center_view =
      rotation_center.view();
  const Device::DenseMatrixView<const Real, SimulationControl::kDimension, SimulationControl::kDimension>
      rotation_matrix_view = rotation_matrix.view();
  const Device::ArrayView<const Real, AdjacencyElementTrait::kDimension + 1, AdjacencyElementTrait::kAllNodeNumber>
      node_coordinate_initial_array = adjacency_element_mesh.node_coordinate_initial_.view();
  const Device::ArrayView<Real, AdjacencyElementTrait::kDimension + 1, AdjacencyElementTrait::kAllNodeNumber>
      node_coordinate_array = adjacency_element_mesh.node_coordinate_.view();
  queue.submit([&](sycl::handler& cgh) -> void {
    cgh.parallel_for(WorkGroup::getNdRange(rotate_number), [=](sycl::nd_item<1> index) -> void {
      const typename WorkGroup::WorkItem work_item{index, rotate_number};
      const Isize j = work_item.local_thread_;
      if (!work_item.isValid() || j >= AdjacencyElementTrait::kAllNodeNumber) {
        return;
      }
      const Isize element_index = rotate_index_view.getRotateElementIndex(work_item.element_index_);
      const Device::MatrixView<const Real, AdjacencyElementTrait::kDimension + 1, AdjacencyElementTrait::kAllNodeNumber>
          node_coordinate_initial = node_coordinate_initial_array.view(element_index);
      const Device::MatrixView<Real, AdjacencyElementTrait::kDimension + 1, AdjacencyElementTrait::kAllNodeNumber>
          node_coordinate = node_coordinate_array.view(element_index);
      Device::StaticVector<Real, SimulationControl::kDimension> initial_offset;
      for (Isize n = 0; n < SimulationControl::kDimension; n++) {
        initial_offset(n) = node_coordinate_initial(n, j) - rotation_center_view(n);
      }
      for (Isize m = 0; m < SimulationControl::kDimension; m++) {
        Real sum = 0.0_r;
        for (Isize n = 0; n < SimulationControl::kDimension; n++) {
          sum += rotation_matrix_view(m, n) * initial_offset(n);
        }
        node_coordinate(m, j) = rotation_center_view(m) + sum;
      }
    });
  });
}
#endif  // SUBROSA_DG_GPU

template <typename SimulationControl>
inline void Solver<SimulationControl>::rotateMesh(Mesh<SimulationControl>& mesh, const Real time) {
  if constexpr (SimulationControl::kDimension >= 2) {
    if (!this->has_rotate_) {
      return;
    }
    const Real angle = time * this->rotation_angular_velocity_;
    if constexpr (SimulationControl::kDimension == 2) {
      Transformation::Rotation::getMatrix(angle, this->rotation_matrix_);
    } else if constexpr (SimulationControl::kDimension == 3) {
      Transformation::AngleAxis::getMatrix(this->rotation_axis_, angle, this->rotation_matrix_);
    }
    forEachVolumeElementType<SimulationControl>([&]<typename VolumeElementTrait>() -> void {
      VolumeElementSolver<VolumeElementTrait, SimulationControl>& volume_element_solver =
          this->*getVolumeElement<VolumeElementTrait>();
      VolumeElementMesh<VolumeElementTrait>& volume_element_mesh =
          mesh.*Mesh<SimulationControl>::template getVolumeElement<VolumeElementTrait>();
      volume_element_solver.rotateVolumeElementMesh(volume_element_mesh, this->rotation_center_, this->rotation_axis_,
                                                    this->rotation_angular_velocity_, this->rotation_matrix_);
      volume_element_mesh.template rotateVolumeElementGeometry<IsNS<SimulationControl::kEquationModel>>(
          this->rotation_matrix_);
    });
    forEachAdjacencyElementType<SimulationControl>([&]<typename AdjacencyElementTrait>() -> void {
      AdjacencyElementSolver<AdjacencyElementTrait, SimulationControl>& adjacency_element_solver =
          this->*getAdjacencyElement<AdjacencyElementTrait>();
      AdjacencyElementMesh<AdjacencyElementTrait>& adjacency_element_mesh =
          mesh.*Mesh<SimulationControl>::template getAdjacencyElement<AdjacencyElementTrait>();
      adjacency_element_solver.rotateAdjacencyElementMesh(adjacency_element_mesh, this->rotation_center_,
                                                          this->rotation_matrix_);
      adjacency_element_mesh.rotateAdjacencyElementGeometry(this->rotation_center_, this->rotation_matrix_);
    });
  }
}

#ifdef SUBROSA_DG_GPU
template <typename SimulationControl>
inline void SolverDevice<SimulationControl>::rotateMesh(MeshDevice<SimulationControl>& mesh, const Real time) {
  if constexpr (SimulationControl::kDimension >= 2) {
    if (!this->has_rotate_) {
      return;
    }
    const Real rotation_angular_velocity = this->rotation_angular_velocity_;
    [[maybe_unused]] const Device::DenseVectorView<const Real, 3> rotation_axis_view = this->rotation_axis_.view();
    const Device::DenseMatrixView<Real, SimulationControl::kDimension, SimulationControl::kDimension>
        rotation_matrix_view = this->rotation_matrix_.view();
    queue.submit([&](sycl::handler& cgh) -> void {
      cgh.single_task([=]() -> void {
        const Real angle = time * rotation_angular_velocity;
        if constexpr (SimulationControl::kDimension == 2) {
          Transformation::RotationDevice::getMatrix(angle, rotation_matrix_view);
        } else if constexpr (SimulationControl::kDimension == 3) {
          Transformation::AngleAxisDevice::getMatrix(rotation_axis_view, angle, rotation_matrix_view);
        }
      });
    });
    forEachVolumeElementType<SimulationControl>([&]<typename VolumeElementTrait>() -> void {
      VolumeElementSolverDevice<VolumeElementTrait, SimulationControl>& volume_element_solver =
          this->*getVolumeElement<VolumeElementTrait>();
      VolumeElementMeshDevice<VolumeElementTrait>& volume_element_mesh =
          mesh.*MeshDevice<SimulationControl>::template getVolumeElement<VolumeElementTrait>();
      volume_element_solver.rotateVolumeElementMesh(volume_element_mesh, this->rotation_center_, this->rotation_axis_,
                                                    this->rotation_angular_velocity_, this->rotation_matrix_);
      volume_element_mesh.template rotateVolumeElementGeometry<IsNS<SimulationControl::kEquationModel>>(
          this->rotation_matrix_);
    });
    forEachAdjacencyElementType<SimulationControl>([&]<typename AdjacencyElementTrait>() -> void {
      AdjacencyElementSolverDevice<AdjacencyElementTrait, SimulationControl>& adjacency_element_solver =
          this->*getAdjacencyElement<AdjacencyElementTrait>();
      AdjacencyElementMeshDevice<AdjacencyElementTrait>& adjacency_element_mesh =
          mesh.*MeshDevice<SimulationControl>::template getAdjacencyElement<AdjacencyElementTrait>();
      adjacency_element_solver.rotateAdjacencyElementMesh(adjacency_element_mesh, this->rotation_center_,
                                                          this->rotation_matrix_);
      adjacency_element_mesh.rotateAdjacencyElementGeometry(this->rotation_center_, this->rotation_matrix_);
    });
  }
}
#endif  // SUBROSA_DG_GPU

template <typename AdjacencyElementTrait, typename SimulationControl>
inline void AdjacencyElementSolver<AdjacencyElementTrait, SimulationControl>::updateAdjacencyElementInterfaceVariable(
    Mesh<SimulationControl>& mesh, const Solver<SimulationControl>& solver) {
  AdjacencyElementMesh<AdjacencyElementTrait>& adjacency_element_mesh =
      mesh.*Mesh<SimulationControl>::template getAdjacencyElement<AdjacencyElementTrait>();
  tbb::parallel_for(
      tbb::blocked_range<Isize>(0, 2 * this->interface_number_), [&](const tbb::blocked_range<Isize>& range) -> void {
        for (Isize i = range.begin(); i != range.end(); i++) {
          const Isize element_index = i + this->interior_number_ + this->boundary_number_;
          Eigen::Vector<Real, AdjacencyElementTrait::kDimension + 1> adjacency_quadrature_node_coordinate;
          Eigen::Vector<Real, AdjacencyElementTrait::kBasisFunctionNumber> interface_basis_function;
          for (Isize j = 0; j < AdjacencyElementTrait::kQuadratureNumber; j++) {
            adjacency_quadrature_node_coordinate =
                adjacency_element_mesh.quadrature_node_coordinate_(element_index).col(j);
            Isize interface_opposite_element_index = -1;
            adjacency_element_mesh.resolveAdjacencyOppositeElement(
                solver.rotation_center_, solver.rotation_matrix_, adjacency_quadrature_node_coordinate, i,
                interface_opposite_element_index, interface_basis_function);
            adjacency_element_mesh.interface_opposite_element_index_(i)(j) = interface_opposite_element_index;
            const AdjacencyParent& interface_parent =
                adjacency_element_mesh.left_parent_(interface_opposite_element_index);
            adjacency_element_mesh.interface_basis_function_(i).col(j) = interface_basis_function;
            dispatchAdjacencyParentVolumeElement<AdjacencyElementTrait, SimulationControl>(
                interface_parent.gmsh_type_, [&]<typename VolumeElementTrait>() -> void {
                  const VolumeElementSolver<VolumeElementTrait, SimulationControl>& volume_element_solver =
                      solver.*Solver<SimulationControl>::template getVolumeElement<VolumeElementTrait>();
                  const Isize node_offset = VolumeElementTrait::kAdjacencyNodeSequence[static_cast<Usize>(
                      interface_parent.adjacency_sequence_)];
                  const Eigen::Map<const Eigen::Vector<Isize, AdjacencyElementTrait::kBasisFunctionNumber>> node_index(
                      VolumeElementTrait::kPerAdjacencyNodeIndex.data() + node_offset);
                  this->interface_right_conserved_variable_(i).col(j) =
                      volume_element_solver.variable_basis_function_coefficient_(interface_parent.index_)(
                          Eigen::placeholders::all, node_index) *
                      interface_basis_function;
                });
          }
        }
      });
}

template <typename SimulationControl>
inline void Solver<SimulationControl>::updateInterfaceVariable(Mesh<SimulationControl>& mesh) {
  if constexpr (HasAdjacencyLine<SimulationControl::kMeshModel>) {
    this->line_.updateAdjacencyElementInterfaceVariable(mesh, *this);
  } else if constexpr (HasAdjacencyQuadrangle<SimulationControl::kMeshModel>) {
    this->quadrangle_.updateAdjacencyElementInterfaceVariable(mesh, *this);
  }
}

template <typename AdjacencyElementTrait, typename SimulationControl>
inline void
AdjacencyElementSolver<AdjacencyElementTrait, SimulationControl>::updateAdjacencyElementInterfaceVariableGradient(
    const Mesh<SimulationControl>& mesh, const Solver<SimulationControl>& solver) {
  const AdjacencyElementMesh<AdjacencyElementTrait>& adjacency_element_mesh =
      mesh.*Mesh<SimulationControl>::template getAdjacencyElement<AdjacencyElementTrait>();
  tbb::parallel_for(
      tbb::blocked_range<Isize>(0, 2 * this->interface_number_), [&](const tbb::blocked_range<Isize>& range) -> void {
        for (Isize i = range.begin(); i != range.end(); i++) {
          for (Isize j = 0; j < AdjacencyElementTrait::kQuadratureNumber; j++) {
            const Isize interface_opposite_element_index =
                adjacency_element_mesh.interface_opposite_element_index_(i)(j);
            const AdjacencyParent& interface_parent =
                adjacency_element_mesh.left_parent_(interface_opposite_element_index);
            dispatchAdjacencyParentVolumeElement<AdjacencyElementTrait, SimulationControl>(
                interface_parent.gmsh_type_, [&]<typename VolumeElementTrait>() -> void {
                  const VolumeElementSolver<VolumeElementTrait, SimulationControl>& volume_element_solver =
                      solver.*Solver<SimulationControl>::template getVolumeElement<VolumeElementTrait>();
                  const Isize node_offset = VolumeElementTrait::kAdjacencyNodeSequence[static_cast<Usize>(
                      interface_parent.adjacency_sequence_)];
                  if constexpr (SimulationControl::kViscousFlux == ViscousFluxEnum::BR1) {
                    const Eigen::Map<const Eigen::Vector<Isize, AdjacencyElementTrait::kBasisFunctionNumber>>
                        node_index(VolumeElementTrait::kPerAdjacencyNodeIndex.data() + node_offset);
                    this->interface_right_conserved_variable_gradient_(i).col(j) =
                        volume_element_solver.variable_gradient_basis_function_coefficient_(interface_parent.index_)(
                            Eigen::placeholders::all, node_index) *
                        adjacency_element_mesh.interface_basis_function_(i).col(j);
                  } else if constexpr (SimulationControl::kViscousFlux == ViscousFluxEnum::BR2) {
                    this->interface_right_conserved_variable_gradient_(i).col(j) =
                        volume_element_solver.variable_interface_gradient_basis_function_coefficient_(
                            interface_parent.index_)(
                            Eigen::placeholders::all,
                            Eigen::seqN(node_offset, Eigen::fix<AdjacencyElementTrait::kBasisFunctionNumber>)) *
                        adjacency_element_mesh.interface_basis_function_(i).col(j);
                  }
                });
          }
        }
      });
}

template <typename SimulationControl>
inline void Solver<SimulationControl>::updateInterfaceVariableGradient(const Mesh<SimulationControl>& mesh) {
  if constexpr (HasAdjacencyLine<SimulationControl::kMeshModel>) {
    this->line_.updateAdjacencyElementInterfaceVariableGradient(mesh, *this);
  } else if constexpr (HasAdjacencyQuadrangle<SimulationControl::kMeshModel>) {
    this->quadrangle_.updateAdjacencyElementInterfaceVariableGradient(mesh, *this);
  }
}

#ifdef SUBROSA_DG_GPU
template <typename AdjacencyElementTrait, typename SimulationControl>
inline void
AdjacencyElementSolverDevice<AdjacencyElementTrait, SimulationControl>::updateAdjacencyElementInterfaceVariable(
    MeshDevice<SimulationControl>& mesh, const SolverDevice<SimulationControl>& solver) {
  if (this->interface_number_ == 0) {
    return;
  }
  using WorkGroup = Device::AdjacencyWorkGroup<AdjacencyElementTrait::kQuadratureNumber>;
  AdjacencyElementMeshDevice<AdjacencyElementTrait>& adjacency_element_mesh =
      mesh.*MeshDevice<SimulationControl>::template getAdjacencyElement<AdjacencyElementTrait>();
  const Isize total_interface_number = 2 * this->interface_number_;
  const Isize interface_element_offset = this->interior_number_ + this->boundary_number_;
  const Device::DenseVectorView<const Real, SimulationControl::kDimension> rotation_center_view =
      solver.rotation_center_.view();
  const Device::DenseMatrixView<const Real, SimulationControl::kDimension, SimulationControl::kDimension>
      rotation_matrix_view = solver.rotation_matrix_.view();
  const AdjacencyInterfaceLookupViewDevice<AdjacencyElementTrait> lookup_view =
      adjacency_element_mesh.interfaceLookupView();
  const Device::ArrayView<const Real, AdjacencyElementTrait::kDimension + 1, AdjacencyElementTrait::kQuadratureNumber>
      quadrature_node_coordinate_array = adjacency_element_mesh.quadrature_node_coordinate_.view();
  const Device::ArrayView<const AdjacencyParent> left_parent_array = adjacency_element_mesh.left_parent_.view();
  const Device::ArrayView<Isize, AdjacencyElementTrait::kQuadratureNumber> interface_opposite_element_index_array =
      adjacency_element_mesh.interface_opposite_element_index_.view();
  const Device::ArrayView<Real, AdjacencyElementTrait::kBasisFunctionNumber, AdjacencyElementTrait::kQuadratureNumber>
      interface_basis_function_array = adjacency_element_mesh.interface_basis_function_.view();
  const Device::ArrayView<Real, SimulationControl::kConservedVariableNumber, AdjacencyElementTrait::kQuadratureNumber>
      interface_right_conserved_variable_array = this->interface_right_conserved_variable_.view();
  const AdjacencyInterfaceParentPackDevice<AdjacencyElementTrait, SimulationControl> parent_pack =
      AdjacencyInterfaceParentPackDevice<AdjacencyElementTrait, SimulationControl>::make(solver);
  queue.submit([&](sycl::handler& cgh) -> void {
    cgh.parallel_for(WorkGroup::getNdRange(total_interface_number), [=](sycl::nd_item<1> index) -> void {
      const typename WorkGroup::WorkItem work_item{index, total_interface_number};
      const Isize j = work_item.local_thread_;
      if (!work_item.isValid() || j >= AdjacencyElementTrait::kQuadratureNumber) {
        return;
      }
      const Isize i = work_item.element_index_;
      const Isize element_index = i + interface_element_offset;
      const Device::MatrixView<const Real, AdjacencyElementTrait::kDimension + 1,
                               AdjacencyElementTrait::kQuadratureNumber>
          quadrature_node_coordinate = quadrature_node_coordinate_array.view(element_index);
      Device::StaticVector<Real, AdjacencyElementTrait::kDimension + 1> adjacency_quadrature_node_coordinate;
      for (Isize m = 0; m < AdjacencyElementTrait::kDimension + 1; m++) {
        adjacency_quadrature_node_coordinate(m) = quadrature_node_coordinate(m, j);
      }
      Isize interface_element_index = -1;
      Device::StaticVector<Real, AdjacencyElementTrait::kDimension> local_coordinate;
      lookup_view.resolveAdjacencyOppositeElement(rotation_center_view, rotation_matrix_view,
                                                  adjacency_quadrature_node_coordinate, i, interface_element_index,
                                                  local_coordinate);
      const Device::VectorView<Isize, AdjacencyElementTrait::kQuadratureNumber> interface_opposite_element_index =
          interface_opposite_element_index_array.view(i);
      interface_opposite_element_index(j) = interface_element_index;
      std::array<Real, Lagrange<AdjacencyElementTrait::kPolynomialOrder>::kNodeNumber> basis_xi;
      Lagrange<AdjacencyElementTrait::kPolynomialOrder>::value(local_coordinate(0), basis_xi);
      [[maybe_unused]] std::array<Real, Lagrange<AdjacencyElementTrait::kPolynomialOrder>::kNodeNumber> basis_eta;
      if constexpr (AdjacencyElementTrait::kElementType == ElementEnum::Quadrangle) {
        Lagrange<AdjacencyElementTrait::kPolynomialOrder>::value(local_coordinate(1), basis_eta);
      }
      {
        const Device::MatrixView<Real, AdjacencyElementTrait::kBasisFunctionNumber,
                                 AdjacencyElementTrait::kQuadratureNumber>
            cached_interface_basis_function = interface_basis_function_array.view(i);
#pragma clang loop unroll(disable)
        for (Isize a = 0; a < AdjacencyElementTrait::kBasisFunctionNumber; a++) {
          cached_interface_basis_function(a, j) = lookup_view.evaluateTensorBasisValue(basis_xi, basis_eta, a);
        }
      }
      const AdjacencyParent& interface_parent = left_parent_array(interface_element_index);
      parent_pack.dispatch(
          interface_parent.gmsh_type_,
          [&]<typename VolumeElementTrait>(
              const AdjacencyInterfaceParentViewDevice<VolumeElementTrait, SimulationControl>& parent_view) -> void {
            const Isize node_offset =
                VolumeElementTrait::kAdjacencyNodeSequence[static_cast<Usize>(interface_parent.adjacency_sequence_)];
            const Device::MatrixView<const Real, SimulationControl::kConservedVariableNumber,
                                     VolumeElementTrait::kBasisFunctionNumber>
                variable_basis_function_coefficient =
                    parent_view.variable_basis_function_coefficient_.view(interface_parent.index_);
            const Device::VectorView<Real, SimulationControl::kConservedVariableNumber> interface_conserved_variable =
                interface_right_conserved_variable_array.slice(
                    i, Device::Slice<SimulationControl::kConservedVariableNumber>::all(), Device::Slice<1>::seqN(j));
            Device::StaticVector<Real, SimulationControl::kConservedVariableNumber> conserved_sum;
            conserved_sum.setZero();
#pragma clang loop unroll(disable)
            for (Isize a = 0; a < AdjacencyElementTrait::kBasisFunctionNumber; a++) {
              const Real basis_value = lookup_view.evaluateTensorBasisValue(basis_xi, basis_eta, a);
              const Isize n = VolumeElementTrait::kPerAdjacencyNodeIndex[static_cast<Usize>(node_offset + a)];
#pragma unroll
              for (Isize m = 0; m < SimulationControl::kConservedVariableNumber; m++) {
                conserved_sum(m) += variable_basis_function_coefficient(m, n) * basis_value;
              }
            }
#pragma unroll
            for (Isize m = 0; m < SimulationControl::kConservedVariableNumber; m++) {
              interface_conserved_variable(m) = conserved_sum(m);
            }
          });
    });
  });
}

template <typename SimulationControl>
inline void SolverDevice<SimulationControl>::updateInterfaceVariable(MeshDevice<SimulationControl>& mesh) {
  if constexpr (HasAdjacencyLine<SimulationControl::kMeshModel>) {
    this->line_.updateAdjacencyElementInterfaceVariable(mesh, *this);
  } else if constexpr (HasAdjacencyQuadrangle<SimulationControl::kMeshModel>) {
    this->quadrangle_.updateAdjacencyElementInterfaceVariable(mesh, *this);
  }
}

template <typename AdjacencyElementTrait, typename SimulationControl>
inline void
AdjacencyElementSolverDevice<AdjacencyElementTrait, SimulationControl>::updateAdjacencyElementInterfaceVariableGradient(
    const MeshDevice<SimulationControl>& mesh, const SolverDevice<SimulationControl>& solver) {
  if (this->interface_number_ == 0) {
    return;
  }
  using WorkGroup = Device::AdjacencyWorkGroup<AdjacencyElementTrait::kQuadratureNumber>;
  const AdjacencyElementMeshDevice<AdjacencyElementTrait>& adjacency_element_mesh =
      mesh.*MeshDevice<SimulationControl>::template getAdjacencyElement<AdjacencyElementTrait>();
  const Isize total_interface_number = 2 * this->interface_number_;
  const Device::ArrayView<const Isize, AdjacencyElementTrait::kQuadratureNumber>
      interface_opposite_element_index_array = adjacency_element_mesh.interface_opposite_element_index_.view();
  const Device::ArrayView<const Real, AdjacencyElementTrait::kBasisFunctionNumber,
                          AdjacencyElementTrait::kQuadratureNumber>
      interface_basis_function_array = adjacency_element_mesh.interface_basis_function_.view();
  const Device::ArrayView<const AdjacencyParent> left_parent_array = adjacency_element_mesh.left_parent_.view();
  const Device::ArrayView<Real, SimulationControl::kConservedVariableNumber * SimulationControl::kDimension,
                          AdjacencyElementTrait::kQuadratureNumber>
      interface_right_conserved_variable_gradient_array = this->interface_right_conserved_variable_gradient_.view();
  const AdjacencyInterfaceParentPackDevice<AdjacencyElementTrait, SimulationControl> parent_pack =
      AdjacencyInterfaceParentPackDevice<AdjacencyElementTrait, SimulationControl>::make(solver);
  queue.submit([&](sycl::handler& cgh) -> void {
    cgh.parallel_for(WorkGroup::getNdRange(total_interface_number), [=](sycl::nd_item<1> index) -> void {
      const typename WorkGroup::WorkItem work_item{index, total_interface_number};
      const Isize j = work_item.local_thread_;
      if (!work_item.isValid() || j >= AdjacencyElementTrait::kQuadratureNumber) {
        return;
      }
      const Isize i = work_item.element_index_;
      const Device::VectorView<const Isize, AdjacencyElementTrait::kQuadratureNumber> interface_opposite_element_index =
          interface_opposite_element_index_array.view(i);
      const Device::MatrixView<const Real, AdjacencyElementTrait::kBasisFunctionNumber,
                               AdjacencyElementTrait::kQuadratureNumber>
          interface_basis_function = interface_basis_function_array.view(i);
      const Isize interface_element_index = interface_opposite_element_index(j);
      const AdjacencyParent& interface_parent = left_parent_array(interface_element_index);
      const Device::VectorView<Real, SimulationControl::kConservedVariableNumber * SimulationControl::kDimension>
          interface_conserved_variable_gradient = interface_right_conserved_variable_gradient_array.slice(
              i, Device::Slice<SimulationControl::kConservedVariableNumber * SimulationControl::kDimension>::all(),
              Device::Slice<1>::seqN(j));
      parent_pack.dispatch(
          interface_parent.gmsh_type_,
          [&]<typename VolumeElementTrait>(
              const AdjacencyInterfaceParentViewDevice<VolumeElementTrait, SimulationControl>& parent_view) -> void {
            const Isize node_offset =
                VolumeElementTrait::kAdjacencyNodeSequence[static_cast<Usize>(interface_parent.adjacency_sequence_)];
            constexpr Isize kGradientComponentNumber =
                SimulationControl::kConservedVariableNumber * SimulationControl::kDimension;
            Device::StaticVector<Real, kGradientComponentNumber> gradient_sum;
            gradient_sum.setZero();
            if constexpr (SimulationControl::kViscousFlux == ViscousFluxEnum::BR1) {
              const Device::MatrixView<const Real, kGradientComponentNumber, VolumeElementTrait::kBasisFunctionNumber>
                  variable_gradient_basis_function_coefficient =
                      parent_view.variable_gradient_basis_function_coefficient_.view(interface_parent.index_);
              for (Isize a = 0; a < AdjacencyElementTrait::kBasisFunctionNumber; a++) {
                const Real basis_value = interface_basis_function(a, j);
                const Isize n = VolumeElementTrait::kPerAdjacencyNodeIndex[static_cast<Usize>(node_offset + a)];
#pragma unroll
                for (Isize m = 0; m < kGradientComponentNumber; m++) {
                  gradient_sum(m) += variable_gradient_basis_function_coefficient(m, n) * basis_value;
                }
              }
            } else if constexpr (SimulationControl::kViscousFlux == ViscousFluxEnum::BR2) {
              const Device::FaceMatrixView<const Real, kGradientComponentNumber,
                                           AdjacencyElementTrait::kBasisFunctionNumber>
                  variable_interface_gradient_basis_function_coefficient =
                      parent_view.variable_interface_gradient_basis_function_coefficient_
                          .template face<AdjacencyElementTrait::kBasisFunctionNumber>(
                              interface_parent.index_, interface_parent.adjacency_sequence_);
              for (Isize a = 0; a < AdjacencyElementTrait::kBasisFunctionNumber; a++) {
                const Real basis_value = interface_basis_function(a, j);
#pragma unroll
                for (Isize m = 0; m < kGradientComponentNumber; m++) {
                  gradient_sum(m) += variable_interface_gradient_basis_function_coefficient(m, a) * basis_value;
                }
              }
            }
#pragma unroll
            for (Isize m = 0; m < kGradientComponentNumber; m++) {
              interface_conserved_variable_gradient(m) = gradient_sum(m);
            }
          });
    });
  });
}

template <typename SimulationControl>
inline void SolverDevice<SimulationControl>::updateInterfaceVariableGradient(
    const MeshDevice<SimulationControl>& mesh) {
  if constexpr (HasAdjacencyLine<SimulationControl::kMeshModel>) {
    this->line_.updateAdjacencyElementInterfaceVariableGradient(mesh, *this);
  } else if constexpr (HasAdjacencyQuadrangle<SimulationControl::kMeshModel>) {
    this->quadrangle_.updateAdjacencyElementInterfaceVariableGradient(mesh, *this);
  }
}
#endif  // SUBROSA_DG_GPU

}  // namespace SubrosaDG

#endif  // SUBROSA_DG_ROTATING_INTERFACE_CPP_

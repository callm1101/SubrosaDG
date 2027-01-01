/**
 * @file Environment.cpp
 * @brief The header file of SubrosaDG environment.
 *
 * @author Yufei.Liu, Calm.Liu@outlook.com
 * @date 2023-12-06
 *
 * @version 0.1.0
 * @copyright Copyright (c) 2022 - 2027 by SubrosaDG developers. All rights reserved.
 * SubrosaDG is free software and is distributed under the MIT license.
 */

#ifndef SUBROSA_DG_ENVIRONMENT_CPP_
#define SUBROSA_DG_ENVIRONMENT_CPP_

#include <gmsh.h>
#include <oneapi/tbb.h>

#include <memory>
#include <string>

#include "Cmake.cpp"  // IWYU pragma: keep

namespace SubrosaDG {

struct Environment {
  std::unique_ptr<oneapi::tbb::global_control> global_limit_;

  Environment() {
    gmsh::initialize();
#ifdef SUBROSA_DG_DEVELOP
    global_limit_ =
        std::make_unique<oneapi::tbb::global_control>(oneapi::tbb::global_control::max_allowed_parallelism, 1);
    gmsh::option::setNumber("General.NumThreads", 1);
#else   // SUBROSA_DG_DEVELOP
    global_limit_ = std::make_unique<oneapi::tbb::global_control>(oneapi::tbb::global_control::max_allowed_parallelism,
                                                                  kNumberOfPhysicalCores - 1);
    gmsh::option::setNumber("General.NumThreads", kNumberOfPhysicalCores - 1);
#endif  // SUBROSA_DG_DEVELOP
    gmsh::option::setNumber("Mesh.SaveAll", 1);
    gmsh::option::setNumber("Mesh.Reproducible", 1);
  }

  ~Environment() { gmsh::finalize(); }
};

}  // namespace SubrosaDG

#endif  // SUBROSA_DG_ENVIRONMENT_CPP_

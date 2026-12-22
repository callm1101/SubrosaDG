#[[
# @file CmakeFormat.cmake
# @brief On-demand gersemi formatting and check targets for project CMake scripts.
#
# @author Yufei.Liu, Calm.Liu@outlook.com | Chenyu.Bao, bcynuaa@163.com
# @date 2026-12-22
#
# @version 0.1.0
# @copyright Copyright (c) 2022 - 2026 by SubrosaDG developers. All rights reserved.
# SubrosaDG is free software and is distributed under the MIT license.
#]]

file(GLOB SUBROSA_DG_CMAKE_MODULE_FILES CONFIGURE_DEPENDS
    "${PROJECT_SOURCE_DIR}/cmake/*.cmake"
)
list(FILTER SUBROSA_DG_CMAKE_MODULE_FILES EXCLUDE REGEX "GetGitRevisionDescription\\.cmake$")
list(SORT SUBROSA_DG_CMAKE_MODULE_FILES)

set(SUBROSA_DG_CMAKE_FORMAT_FILES
    "${PROJECT_SOURCE_DIR}/CMakeLists.txt"
    "${PROJECT_SOURCE_DIR}/examples/CMakeLists.txt"
    "${PROJECT_SOURCE_DIR}/docs/CMakeLists.txt"
    "${PROJECT_SOURCE_DIR}/docs/develop-note/CMakeLists.txt"
    ${SUBROSA_DG_CMAKE_MODULE_FILES}
)

add_custom_target(cmake-format
    COMMENT "Running gersemi to format CMake files"
    COMMAND ${GERSEMI} -i ${SUBROSA_DG_CMAKE_FORMAT_FILES}
    WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}"
    VERBATIM
)

add_custom_target(cmake-format-check
    COMMENT "Checking CMake formatting with gersemi"
    COMMAND ${GERSEMI} --check --diff ${SUBROSA_DG_CMAKE_FORMAT_FILES}
    WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}"
    VERBATIM
)

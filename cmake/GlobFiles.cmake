#[[
# @file GlobFiles.cmake
# @brief Discover SubrosaDG headers, runtime sources, templates, develop, and example sources deterministically.
#
# @author Yufei.Liu, Calm.Liu@outlook.com
# @date 2022-11-03
#
# @version 0.1.0
# @copyright Copyright (c) 2022 - 2027 by SubrosaDG developers. All rights reserved.
# SubrosaDG is free software and is distributed under the MIT license.
#]]

set(SUBROSA_DG_SOURCES_DIR ${CMAKE_CURRENT_SOURCE_DIR}/src)
set(SUBROSA_DG_RUNTIME_DIR ${CMAKE_CURRENT_SOURCE_DIR}/lib)
set(SUBROSA_DG_CMAKE_IN_DIR ${CMAKE_CURRENT_SOURCE_DIR}/cmake/source)
set(SUBROSA_DG_EXAMPLES_DIR ${CMAKE_CURRENT_SOURCE_DIR}/examples)

file(GLOB_RECURSE SUBROSA_DG_RUNTIME_SOURCES CONFIGURE_DEPENDS
    ${SUBROSA_DG_RUNTIME_DIR}/*.cpp
)
list(SORT SUBROSA_DG_RUNTIME_SOURCES)

file(GLOB_RECURSE SUBROSA_DG_SOURCES CONFIGURE_DEPENDS
    ${SUBROSA_DG_SOURCES_DIR}/*.cpp
)
list(SORT SUBROSA_DG_SOURCES)

file(GLOB_RECURSE SUBROSA_DG_CMAKE_IN CONFIGURE_DEPENDS
    ${SUBROSA_DG_CMAKE_IN_DIR}/*.cpp.in
)
list(SORT SUBROSA_DG_CMAKE_IN)

file(GLOB_RECURSE SUBROSA_DG_SOURCES_RELATIVE RELATIVE ${SUBROSA_DG_SOURCES_DIR} CONFIGURE_DEPENDS
    ${SUBROSA_DG_SOURCES_DIR}/*.cpp
)
list(FILTER SUBROSA_DG_SOURCES_RELATIVE EXCLUDE REGEX "(^|/)SubrosaDG\\.cpp$")
list(SORT SUBROSA_DG_SOURCES_RELATIVE)

file(GLOB_RECURSE SUBROSA_DG_CMAKE_IN_RELATIVE RELATIVE ${SUBROSA_DG_CMAKE_IN_DIR} CONFIGURE_DEPENDS
    ${SUBROSA_DG_CMAKE_IN_DIR}/*.cpp.in
)
list(FILTER SUBROSA_DG_CMAKE_IN_RELATIVE EXCLUDE REGEX "(^|/)SubrosaDG\\.cpp\\.in$")
list(SORT SUBROSA_DG_CMAKE_IN_RELATIVE)

set(_subrosa_dg_includes)
foreach(_file IN LISTS SUBROSA_DG_CMAKE_IN_RELATIVE)
    string(REGEX REPLACE "\\.in$" "" _generated_header "${_file}")
    list(APPEND _subrosa_dg_includes "#include \"${_generated_header}\"\n")
endforeach()
foreach(_file IN LISTS SUBROSA_DG_SOURCES_RELATIVE)
    list(APPEND _subrosa_dg_includes "#include \"${_file}\"\n")
endforeach()
string(JOIN "" SUBROSA_DG_SOURCES_RELATIVE_INCLUDE ${_subrosa_dg_includes})

file(GLOB_RECURSE SUBROSA_DG_EXAMPLES CONFIGURE_DEPENDS
    ${SUBROSA_DG_EXAMPLES_DIR}/*.cpp
)
list(SORT SUBROSA_DG_EXAMPLES)

set(SUBROSA_DG_DEVELOP_SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/utils/develop.cpp)

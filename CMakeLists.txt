#[[
# @file CMakeLists.txt
# @brief The main cmake file for SubrosaDG Project.
#
# @author Yufei.Liu, Calm.Liu@outlook.com | Chenyu.Bao, bcynuaa@163.com
# @date 2022-11-01
#
# @version 0.1.0
# @copyright Copyright (c) 2022 - 2026 by SubrosaDG developers. All rights reserved.
# SubrosaDG is free software and is distributed under the MIT license.
#]]

cmake_minimum_required(VERSION 3.31)

# Reject in-source builds before any configure work.
if(CMAKE_CURRENT_SOURCE_DIR STREQUAL CMAKE_CURRENT_BINARY_DIR)
    message(FATAL_ERROR
        "In-source builds are not allowed. Please create a separate build directory and run CMake from there.")
endif()

# Check supported operating system and Linux distributions (Ubuntu and Fedora only).
cmake_host_system_information(RESULT DISTRO_ID QUERY DISTRIB_ID)
if(NOT (DISTRO_ID STREQUAL ubuntu OR DISTRO_ID STREQUAL fedora))
    message(FATAL_ERROR "SubrosaDG only supports Ubuntu or Fedora on Linux.")
endif()

project(subrosa_dg
    VERSION 0.1.0
    DESCRIPTION "SubrosaDG"
    LANGUAGES CXX
)

# Register local CMake module directory and project helpers.
list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_LIST_DIR}/cmake")
include(DeviceSharedMemory)
include(GlobFiles)
include(Utils)

# Core build and numerical options.
option(SUBROSA_DG_DEVELOP "Build SubrosaDG in Develop mode" OFF)
option(SUBROSA_DG_SINGLE_PRECISION "Use single precision for SubrosaDG" OFF)
option(SUBROSA_DG_GPU_FAST_MATH "Enable fast math for GPU kernels in Release builds" OFF)
option(SUBROSA_DG_EMBED_GIT_INFO "Embed Git revision info in generated headers" ON)

# Unified mutually exclusive execution backend.
set(SUBROSA_DG_BACKEND "CPU" CACHE STRING "Execution backend (CPU, SYCL_CPU, SYCL, CUDA, ROCM)")
set_property(CACHE SUBROSA_DG_BACKEND PROPERTY STRINGS "CPU" "SYCL_CPU" "SYCL" "CUDA" "ROCM")
set(_subrosa_dg_valid_backends CPU SYCL_CPU SYCL CUDA ROCM)
if(NOT SUBROSA_DG_BACKEND IN_LIST _subrosa_dg_valid_backends)
    message(FATAL_ERROR
        "Invalid SUBROSA_DG_BACKEND='${SUBROSA_DG_BACKEND}'. Valid values: ${_subrosa_dg_valid_backends}")
endif()

# Default target GPU architectures for non-preset builds.
set(SUBROSA_DG_SYCL_ARCH "bmg_g21" CACHE STRING "Target Intel GPU architecture for SYCL builds")
set(SUBROSA_DG_CUDA_ARCH "sm_89" CACHE STRING "Target NVIDIA GPU architecture for CUDA builds")
set(SUBROSA_DG_ROCM_ARCH "gfx1010" CACHE STRING "Target AMD GPU architecture for ROCm builds")

if(PROJECT_IS_TOP_LEVEL)
    option(SUBROSA_DG_BUILD_EXAMPLES "Build SubrosaDG example cases" OFF)
    option(SUBROSA_DG_BUILD_DOCS "Build SubrosaDG documentation" OFF)
    option(SUBROSA_DG_GENERATE_DEV_CONFIGS "Generate VS Code and GDB config files" ON)
endif()

# Assemble version string (optionally embedding Git revision info).
if(SUBROSA_DG_EMBED_GIT_INFO)
    include(GetGitRevisionDescription)
    get_git_head_revision(GIT_REFSPEC GIT_SHA1)
    if(GIT_SHA1 AND NOT GIT_SHA1 STREQUAL "GITDIR-NOTFOUND")
        string(SUBSTRING "${GIT_SHA1}" 0 8 SHORT_SHA1)
        git_local_changes(GIT_CHANGE)
        set(SUBROSA_DG_VERSION_STRING "${PROJECT_VERSION} - ${SHORT_SHA1} - ${GIT_CHANGE}")
    else()
        set(SUBROSA_DG_VERSION_STRING "${PROJECT_VERSION}")
    endif()
else()
    set(SUBROSA_DG_VERSION_STRING "${PROJECT_VERSION}")
endif()

message(STATUS "Build SubrosaDG: ${SUBROSA_DG_VERSION_STRING}")
message(STATUS "Build type: ${CMAKE_BUILD_TYPE}")
message(STATUS "Backend: ${SUBROSA_DG_BACKEND}")

# Query physical CPU core count for runtime parallelism and developer tooling.
cmake_host_system_information(RESULT NUMBER_OF_PHYSICAL_CORES QUERY NUMBER_OF_PHYSICAL_CORES)

# Derive companion LLVM/oneAPI tool hints from the selected C++ compiler.
get_filename_component(SUBROSA_DG_COMPILER_BIN_DIR "${CMAKE_CXX_COMPILER}" DIRECTORY)
set(SUBROSA_DG_TOOL_HINTS
    "${SUBROSA_DG_COMPILER_BIN_DIR}/compiler"
    "${SUBROSA_DG_COMPILER_BIN_DIR}"
)

if(PROJECT_IS_TOP_LEVEL)
    set(CMAKE_CXX_EXTENSIONS OFF)
    set(CMAKE_EXPORT_COMPILE_COMMANDS ON CACHE BOOL "Generate compile_commands.json")

    # Prefer LLD when available.
    set(CMAKE_LINKER_TYPE LLD)
    if(CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM" AND NOT DEFINED CMAKE_CXX_USING_LINKER_LLD)
        # CMake's Linux-IntelLLVM platform module does not define CMAKE_CXX_USING_LINKER_LLD.
        set(CMAKE_CXX_USING_LINKER_LLD "-fuse-ld=lld")
    endif()

    # Enable IPO only for Release builds (skip when develop mode is active).
    if(NOT SUBROSA_DG_DEVELOP)
        include(CheckIPOSupported)
        check_ipo_supported(RESULT _subrosa_dg_ipo_supported OUTPUT _subrosa_dg_ipo_error LANGUAGES CXX)
        if(_subrosa_dg_ipo_supported)
            set(CMAKE_INTERPROCEDURAL_OPTIMIZATION_RELEASE ON)
        else()
            message(STATUS "IPO is not supported: ${_subrosa_dg_ipo_error}")
        endif()
    endif()

    # Use ccache to speed up compilation when available.
    find_program(CCACHE NAMES ccache)
    if(CCACHE)
        set(CMAKE_CXX_COMPILER_LAUNCHER "${CCACHE}")
        message(STATUS "Enable ccache in ${CCACHE}")
    else()
        message(WARNING "ccache not found. Please install ccache.")
    endif()

    set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/libs")
    set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/libs")
    set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
endif()

# Core header-only INTERFACE library target.
add_library(subrosa_dg INTERFACE)
add_library(SubrosaDG::SubrosaDG ALIAS subrosa_dg)
set_target_properties(subrosa_dg PROPERTIES EXPORT_NAME SubrosaDG)
target_compile_features(subrosa_dg INTERFACE cxx_std_26)

# Resolve backend-specific SYCL device compilation and link flags.
set(SUBROSA_DG_DEVICE_FLAGS) # https://intel.github.io/llvm/UsersManual.html
if(SUBROSA_DG_BACKEND STREQUAL "SYCL")
    set(SUBROSA_DG_DEVICE_FLAGS "-fsycl-targets=intel_gpu_${SUBROSA_DG_SYCL_ARCH}")
elseif(SUBROSA_DG_BACKEND STREQUAL "CUDA")
    set(SUBROSA_DG_DEVICE_FLAGS "-fsycl-targets=nvidia_gpu_${SUBROSA_DG_CUDA_ARCH}")
elseif(SUBROSA_DG_BACKEND STREQUAL "ROCM")
    set(SUBROSA_DG_DEVICE_FLAGS "-fsycl-targets=amd_gpu_${SUBROSA_DG_ROCM_ARCH}")
    find_path(SUBROSA_DG_ROCM_DEVICE_LIB_PATH
        NAMES ocml.bc
        HINTS ENV ROCM_PATH
        PATHS /opt/rocm /usr/lib/x86_64-linux-gnu /usr/lib64/rocm/llvm/lib/clang/*
        PATH_SUFFIXES amdgcn/bitcode
        DOC "Path to ROCm AMDGCN device bitcode library directory"
    )
    if(SUBROSA_DG_ROCM_DEVICE_LIB_PATH)
        list(APPEND SUBROSA_DG_DEVICE_FLAGS "--rocm-device-lib-path=${SUBROSA_DG_ROCM_DEVICE_LIB_PATH}")
    endif()
else()
    set(SUBROSA_DG_DEVICE_FLAGS "-fsycl-targets=spir64_x86_64")
endif()

# Resolve per-work-group shared memory limit in bytes.
resolve_device_max_shared_memory(DEVICE_MAX_SHARED_MEMORY_BYTES)
message(STATUS "Device max shared memory bytes: ${DEVICE_MAX_SHARED_MEMORY_BYTES}")

target_compile_options(subrosa_dg INTERFACE
    $<$<CONFIG:Debug>:-Wall>
    $<$<CONFIG:Debug>:-Wshadow>
    $<$<CONFIG:Debug>:-Wextra>
    $<$<CONFIG:Debug>:-Wconversion>
    $<$<CONFIG:Debug>:-Wdocumentation>
    $<$<CONFIG:Debug>:-Wno-narrowing>
    $<$<CONFIG:Release,RelWithDebInfo>:-march=native>
    ${SUBROSA_DG_DEVICE_FLAGS}
    -Wno-return-type
)

set(_subrosa_dg_gpu_backends SYCL CUDA ROCM)
if(SUBROSA_DG_GPU_FAST_MATH AND SUBROSA_DG_BACKEND IN_LIST _subrosa_dg_gpu_backends)
    # Keep NaN and infinity checks valid when enabling device-side fast math.
    target_compile_options(subrosa_dg INTERFACE
        "$<$<CONFIG:Release>:SHELL:-Xsycl-target-frontend -ffast-math -Xsycl-target-frontend -fno-finite-math-only>")
endif()

target_link_options(subrosa_dg INTERFACE ${SUBROSA_DG_DEVICE_FLAGS})
list(GET SUBROSA_DG_DEVICE_FLAGS 0 SUBROSA_DG_SYCL_TARGET_FLAG)
message(STATUS "SYCL Target: ${SUBROSA_DG_SYCL_TARGET_FLAG}")

# Generate headers strictly out-of-source under ${CMAKE_BINARY_DIR}/generated/include.
set(SUBROSA_DG_GENERATED_INCLUDE_DIR "${CMAKE_BINARY_DIR}/generated/include")
configure_file(
    "${PROJECT_SOURCE_DIR}/cmake/source/Cmake.cpp.in"
    "${SUBROSA_DG_GENERATED_INCLUDE_DIR}/Cmake.cpp"
    @ONLY
)
configure_file(
    "${PROJECT_SOURCE_DIR}/cmake/source/Utils/Version.cpp.in"
    "${SUBROSA_DG_GENERATED_INCLUDE_DIR}/Utils/Version.cpp"
    @ONLY
)
configure_file(
    "${PROJECT_SOURCE_DIR}/cmake/source/SubrosaDG.cpp.in"
    "${SUBROSA_DG_GENERATED_INCLUDE_DIR}/SubrosaDG.cpp"
    @ONLY
)

set(SUBROSA_DG_GENERATED_HEADERS
    "${SUBROSA_DG_GENERATED_INCLUDE_DIR}/Cmake.cpp"
    "${SUBROSA_DG_GENERATED_INCLUDE_DIR}/Utils/Version.cpp"
    "${SUBROSA_DG_GENERATED_INCLUDE_DIR}/SubrosaDG.cpp"
)

target_sources(subrosa_dg
    INTERFACE
        FILE_SET HEADERS
        BASE_DIRS
            "${SUBROSA_DG_GENERATED_INCLUDE_DIR}"
            "${PROJECT_SOURCE_DIR}/src"
        FILES
            ${SUBROSA_DG_GENERATED_HEADERS}
            ${SUBROSA_DG_SOURCES}
)

# Find and link external dependencies.
find_package(IntelSYCL CONFIG REQUIRED HINTS "$ENV{ONEAPI_ROOT}/compiler/latest" PATHS /opt/intel/oneapi/compiler/latest)
find_package(TBB CONFIG REQUIRED HINTS "$ENV{ONEAPI_ROOT}/tbb/latest" PATHS /opt/intel/oneapi/tbb/latest)
find_package(Eigen3 CONFIG REQUIRED)
find_package(gmsh CONFIG REQUIRED)
find_package(lz4 CONFIG REQUIRED)
find_package(magic_enum CONFIG REQUIRED)
find_package(nlohmann_json CONFIG REQUIRED)
find_package(zstd CONFIG REQUIRED)
target_link_libraries(subrosa_dg INTERFACE
    IntelSYCL::SYCL_CXX
    TBB::tbb
    Eigen3::Eigen
    gmsh::lib
    lz4::lz4
    magic_enum::magic_enum
    nlohmann_json::nlohmann_json
    zstd::libzstd
)

# Inject C++ compile definitions while preserving macro semantics.
target_compile_definitions(subrosa_dg INTERFACE
    EIGEN_STACK_ALLOCATION_LIMIT=0
    EIGEN_DONT_PARALLELIZE
)

set(SUBROSA_DG_DOXYGEN_PREDEFINED)
if(SUBROSA_DG_DEVELOP)
    target_compile_definitions(subrosa_dg INTERFACE SUBROSA_DG_DEVELOP)
    list(APPEND SUBROSA_DG_DOXYGEN_PREDEFINED SUBROSA_DG_DEVELOP)
    message(STATUS "Option: SUBROSA_DG_DEVELOP: ON")
else()
    message(STATUS "Option: SUBROSA_DG_DEVELOP: OFF")
endif()

if(SUBROSA_DG_SINGLE_PRECISION)
    target_compile_definitions(subrosa_dg INTERFACE SUBROSA_DG_SINGLE_PRECISION)
    list(APPEND SUBROSA_DG_DOXYGEN_PREDEFINED SUBROSA_DG_SINGLE_PRECISION)
    message(STATUS "Option: SUBROSA_DG_SINGLE_PRECISION: ON")
else()
    message(STATUS "Option: SUBROSA_DG_SINGLE_PRECISION: OFF")
endif()

if(NOT SUBROSA_DG_BACKEND STREQUAL "CPU")
    target_compile_definitions(subrosa_dg INTERFACE SUBROSA_DG_GPU)
    list(APPEND SUBROSA_DG_DOXYGEN_PREDEFINED SUBROSA_DG_GPU)
    message(STATUS "Option: SUBROSA_DG_GPU: ON (backend: ${SUBROSA_DG_BACKEND})")
else()
    message(STATUS "Option: SUBROSA_DG_GPU: OFF (backend: ${SUBROSA_DG_BACKEND})")
endif()

if(PROJECT_IS_TOP_LEVEL)
    # Prefer ${sourceDir}/build/develop-debug/compile_commands.json for clangd;
    # fall back to the active preset under build/ only when develop-debug has not been configured.
    if(CMAKE_EXPORT_COMPILE_COMMANDS)
        set(_build_root "${PROJECT_SOURCE_DIR}/build")
        if(CMAKE_BINARY_DIR MATCHES "^${_build_root}/.+")
            if(EXISTS "${_build_root}/develop-debug/compile_commands.json")
                set(_cc_rel "develop-debug/compile_commands.json")
            else()
                file(RELATIVE_PATH _cc_rel "${_build_root}" "${CMAKE_BINARY_DIR}/compile_commands.json")
            endif()
            file(REMOVE "${_build_root}/compile_commands.json")
            file(CREATE_LINK "${_cc_rel}" "${_build_root}/compile_commands.json" SYMBOLIC)
        endif()
    endif()

    # Generate VS Code and GDB helper configs when requested.
    if(SUBROSA_DG_GENERATE_DEV_CONFIGS)
        configure_file(
            "${PROJECT_SOURCE_DIR}/cmake/debuginit/.gdbinit.in"
            "${PROJECT_SOURCE_DIR}/utils/gdb-pretty-print/.gdbinit"
            @ONLY
        )

        find_program(CLANGD NAMES clangd HINTS ${SUBROSA_DG_TOOL_HINTS})
        if(NOT CLANGD)
            set(CLANGD clangd)
        endif()
        message(STATUS "Use clangd from ${CLANGD}")

        file(MAKE_DIRECTORY "${PROJECT_SOURCE_DIR}/.vscode")
        configure_file(
            "${PROJECT_SOURCE_DIR}/utils/vscode-setting/launch.json.in"
            "${PROJECT_SOURCE_DIR}/.vscode/launch.json"
            @ONLY
        )
        configure_file(
            "${PROJECT_SOURCE_DIR}/utils/vscode-setting/settings.json.in"
            "${PROJECT_SOURCE_DIR}/.vscode/settings.json"
            @ONLY
        )
    endif()

    # Developer tooling targets (IWYU, clang-tidy, clang-format).
    find_package(Python3 QUIET COMPONENTS Interpreter)

    find_program(IWYU NAMES include-what-you-use iwyu)
    find_program(IWYU_TOOL NAMES iwyu_tool.py)
    find_program(IWYU_FIX_TOOL NAMES fix_includes.py)
    if(IWYU AND IWYU_TOOL AND Python3_Interpreter_FOUND)
        include(Iwyu)
        message(STATUS "Enable IWYU in ${IWYU}")
    endif()

    find_program(CLANG_TIDY NAMES clang-tidy HINTS ${SUBROSA_DG_TOOL_HINTS})
    find_program(RUN_CLANG_TIDY NAMES run-clang-tidy HINTS ${SUBROSA_DG_TOOL_HINTS})
    if(CLANG_TIDY AND Python3_Interpreter_FOUND)
        include(ClangTidy)
        message(STATUS "Enable clang-tidy in ${CLANG_TIDY}")
    endif()

    find_program(CLANG_FORMAT NAMES clang-format HINTS ${SUBROSA_DG_TOOL_HINTS})
    if(CLANG_FORMAT)
        include(ClangFormat)
        message(STATUS "Enable clang-format in ${CLANG_FORMAT}")
    endif()

    find_program(GERSEMI NAMES gersemi)
    if(GERSEMI)
        include(CmakeFormat)
        message(STATUS "Enable gersemi in ${GERSEMI}")
    endif()

    # Developer scratch target.
    if(SUBROSA_DG_DEVELOP)
        add_executable(develop "${SUBROSA_DG_DEVELOP_SOURCES}")
        target_link_libraries(develop PRIVATE SubrosaDG::SubrosaDG)
    endif()

    # Simulation example executables.
    if(SUBROSA_DG_BUILD_EXAMPLES)
        add_subdirectory(examples)
        message(STATUS "Generating examples")
    endif()

    # Documentation targets.
    if(SUBROSA_DG_BUILD_DOCS)
        find_package(Doxygen QUIET COMPONENTS dot)
        if(Doxygen_FOUND)
            include(Doxygen)
            if(DEFINED Doxygen_VERSION)
                message(STATUS "Found Doxygen: ${Doxygen_VERSION}")
            elseif(DEFINED DOXYGEN_VERSION)
                message(STATUS "Found Doxygen: ${DOXYGEN_VERSION}")
            endif()
            message(STATUS "Generating documents")
        else()
            message(WARNING "Doxygen or Graphviz dot not found. Skipping API documentation.")
        endif()
        find_package(LATEX QUIET COMPONENTS XELATEX BIBTEX)
        if(LATEX_XELATEX_FOUND AND LATEX_BIBTEX_FOUND)
            add_subdirectory(docs)
            message_tool_version(XeLaTeX "${XELATEX_COMPILER}")
            message_tool_version(BibTeX "${BIBTEX_COMPILER}")
        else()
            message(WARNING "XeLaTeX or BibTeX not found. Skipping development notes.")
        endif()
    endif()
endif()

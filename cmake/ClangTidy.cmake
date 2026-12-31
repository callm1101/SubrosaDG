#[[
# @file ClangTidy.cmake
# @brief On-demand clang-tidy targets using a filtered compilation database.
#
# @author Yufei.Liu, Calm.Liu@outlook.com
# @date 2023-06-05
#
# @version 0.1.0
# @copyright Copyright (c) 2022 - 2027 by SubrosaDG developers. All rights reserved.
# SubrosaDG is free software and is distributed under the MIT license.
#]]

set(CLANG_TIDY_BUILD_DIR "${CMAKE_BINARY_DIR}/clang-tidy")
set(CLANG_TIDY_COMPILE_DATABASE "${CLANG_TIDY_BUILD_DIR}/compile_commands.json")
set(CLANG_TIDY_FILTER_SCRIPT "${PROJECT_SOURCE_DIR}/utils/include-what-you-use/iwyu_compile_commands.py")

set(SUBROSA_DG_CLANG_TIDY_FILES "" CACHE STRING
    "Optional semicolon-separated files (or regexes for run-clang-tidy) to check with clang-tidy")

if(SUBROSA_DG_CLANG_TIDY_FILES)
    set(CLANG_TIDY_TARGETS ${SUBROSA_DG_CLANG_TIDY_FILES})
elseif(SUBROSA_DG_DEVELOP)
    set(CLANG_TIDY_TARGETS ${SUBROSA_DG_DEVELOP_SOURCES})
    get_target_property(_subrosa_dg_runtime_export_cc subrosa_dg_runtime EXPORT_COMPILE_COMMANDS)
    if(_subrosa_dg_runtime_export_cc)
        list(APPEND CLANG_TIDY_TARGETS ${SUBROSA_DG_RUNTIME_SOURCES})
    endif()
else()
    set(CLANG_TIDY_TARGETS)
endif()

add_custom_target(clang-tidy-prepare
    COMMENT "Filtering compilation database for clang-tidy"
    COMMAND ${Python3_EXECUTABLE} ${CLANG_TIDY_FILTER_SCRIPT}
        ${CMAKE_BINARY_DIR}/compile_commands.json ${CLANG_TIDY_COMPILE_DATABASE}
    BYPRODUCTS ${CLANG_TIDY_COMPILE_DATABASE}
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}
    VERBATIM
)

if(RUN_CLANG_TIDY)
    add_custom_target(clang-tidy
        COMMENT "Running clang-tidy with filtered compilation database"
        COMMAND ${RUN_CLANG_TIDY}
            -clang-tidy-binary ${CLANG_TIDY}
            -p ${CLANG_TIDY_BUILD_DIR}
            -j ${NUMBER_OF_PHYSICAL_CORES}
            -use-color=1
            ${CLANG_TIDY_TARGETS}
        WORKING_DIRECTORY ${CMAKE_BINARY_DIR}
        VERBATIM
    )
    add_dependencies(clang-tidy clang-tidy-prepare)

    add_custom_target(clang-tidy-all
        COMMENT "Running clang-tidy in parallel across all compiled targets"
        COMMAND ${RUN_CLANG_TIDY}
            -clang-tidy-binary ${CLANG_TIDY}
            -p ${CLANG_TIDY_BUILD_DIR}
            -j ${NUMBER_OF_PHYSICAL_CORES}
            -use-color=1
        WORKING_DIRECTORY ${CMAKE_BINARY_DIR}
        VERBATIM
    )
    add_dependencies(clang-tidy-all clang-tidy-prepare)
elseif(CLANG_TIDY_TARGETS)
    add_custom_target(clang-tidy
        COMMENT "Running clang-tidy with filtered compilation database"
        COMMAND ${CLANG_TIDY}
            -p ${CLANG_TIDY_BUILD_DIR}
            --use-color
            ${CLANG_TIDY_TARGETS}
        WORKING_DIRECTORY ${CMAKE_BINARY_DIR}
        VERBATIM
    )
    add_dependencies(clang-tidy clang-tidy-prepare)
endif()

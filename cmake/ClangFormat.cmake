#[[
# @file ClangFormat.cmake
# @brief The cmake file to run clang-format checks and formatting targets.
#
# @author Yufei.Liu, Calm.Liu@outlook.com
# @date 2022-11-01
#
# @version 0.1.0
# @copyright Copyright (c) 2022 - 2027 by SubrosaDG developers. All rights reserved.
# SubrosaDG is free software and is distributed under the MIT license.
#]]

set(CLANG_FORMAT_SOURCE_FILES
    ${SUBROSA_DG_SOURCES}
    ${SUBROSA_DG_RUNTIME_SOURCES}
    ${SUBROSA_DG_EXAMPLES}
    ${SUBROSA_DG_DEVELOP_SOURCES}
)

add_custom_target(clang-format
    COMMENT "Running clang-format to format files"
    COMMAND ${CLANG_FORMAT}
    -style=file
    -i
    ${CLANG_FORMAT_SOURCE_FILES}
    WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
    VERBATIM
)

add_custom_target(clang-format-check
    COMMENT "Checking code formatting with clang-format"
    COMMAND ${CLANG_FORMAT}
    -style=file
    --dry-run
    --Werror
    ${CLANG_FORMAT_SOURCE_FILES}
    WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
    VERBATIM
)

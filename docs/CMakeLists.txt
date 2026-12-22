#[[
# @file CMakeLists.txt
# @brief Build configuration for SubrosaDG documents.
#
# @author Yufei.Liu, Calm.Liu@outlook.com | Chenyu.Bao, bcynuaa@163.com
# @date 2023-07-24
#
# @version 0.1.0
# @copyright Copyright (c) 2022 - 2026 by SubrosaDG developers. All rights reserved.
# SubrosaDG is free software and is distributed under the MIT license.
#]]

set(LATEX_COMPILER_FLAGS
    -interaction=batchmode
    -file-line-error
    -halt-on-error
    -no-shell-escape
)

add_subdirectory(develop-note)

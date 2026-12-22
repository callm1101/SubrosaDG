#[[
# @file Utils.cmake
# @brief Helper functions for SubrosaDG CMake configuration.
#
# @author Yufei.Liu, Calm.Liu@outlook.com | Chenyu.Bao, bcynuaa@163.com
# @date 2022-11-03
#
# @version 0.1.0
# @copyright Copyright (c) 2022 - 2026 by SubrosaDG developers. All rights reserved.
# SubrosaDG is free software and is distributed under the MIT license.
#]]

function(message_tool_version toolname toolpath)
    execute_process(
        COMMAND ${toolpath} --version
        RESULT_VARIABLE _
        OUTPUT_VARIABLE _out
    )
    string(REGEX REPLACE "\n" ";" _out "${_out}")
    string(REGEX MATCHALL "([^;]+;|[^;]+$)" _out_list "${_out}")
    list(GET _out_list 0 _output)
    message(STATUS "Found ${toolname}: ${_output}")
endfunction()

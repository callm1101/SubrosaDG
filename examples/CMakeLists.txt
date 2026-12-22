#[[
# @file CMakeLists.txt
# @brief Build configuration for SubrosaDG example cases.
#
# @author Yufei.Liu, Calm.Liu@outlook.com | Chenyu.Bao, bcynuaa@163.com
# @date 2022-11-01
#
# @version 0.1.0
# @copyright Copyright (c) 2022 - 2026 by SubrosaDG developers. All rights reserved.
# SubrosaDG is free software and is distributed under the MIT license.
#]]

add_custom_target(all_examples)

foreach(_example_file IN LISTS SUBROSA_DG_EXAMPLES)
    get_filename_component(_example_name "${_example_file}" NAME_WE)
    add_executable(${_example_name} "${_example_file}")
    target_link_libraries(${_example_name} PRIVATE SubrosaDG::SubrosaDG)
    add_dependencies(all_examples ${_example_name})
endforeach()

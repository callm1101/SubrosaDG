#[[
# @file DeviceSharedMemory.cmake
# @brief The cmake file to resolve the per-work-group device shared memory limit.
#
# @author Yufei.Liu, Calm.Liu@outlook.com | Chenyu.Bao, bcynuaa@163.com
# @date 2026-12-13
#
# @version 0.1.0
# @copyright Copyright (c) 2022 - 2026 by SubrosaDG developers. All rights reserved.
# SubrosaDG is free software and is distributed under the MIT license.
#]]

function(resolve_device_max_shared_memory out_var)
    set(DEVICE_MAX_SHARED_MEMORY_BYTES "0" CACHE STRING
        "Maximum per-work-group shared memory in bytes (0 = auto-detect from target architecture)")

    if(DEVICE_MAX_SHARED_MEMORY_BYTES MATCHES "^[1-9][0-9]*$")
        set(${out_var} "${DEVICE_MAX_SHARED_MEMORY_BYTES}" PARENT_SCOPE)
        return()
    elseif(NOT DEVICE_MAX_SHARED_MEMORY_BYTES STREQUAL "0")
        message(FATAL_ERROR
            "DEVICE_MAX_SHARED_MEMORY_BYTES must be 0 or a positive integer, got: ${DEVICE_MAX_SHARED_MEMORY_BYTES}")
    endif()

    set(_resolved_bytes 65536)
    if(NOT SUBROSA_DG_BACKEND STREQUAL "CPU" AND NOT SUBROSA_DG_DEVELOP)
        if(SUBROSA_DG_BACKEND STREQUAL "CUDA")
            if(SUBROSA_DG_CUDA_ARCH MATCHES "^sm_0*([0-9]+)[a-z]?$")
                set(_sm_version "${CMAKE_MATCH_1}")
                set(_sm_227k 90 100 103)
                set(_sm_163k 80 87)
                set(_sm_99k 86 89 120)
                if(_sm_version IN_LIST _sm_227k)
                    set(_resolved_bytes 232448)
                elseif(_sm_version IN_LIST _sm_163k)
                    set(_resolved_bytes 166912)
                elseif(_sm_version IN_LIST _sm_99k)
                    set(_resolved_bytes 101376)
                elseif(_sm_version EQUAL 70)
                    set(_resolved_bytes 98304)
                elseif(_sm_version GREATER_EQUAL 70)
                    set(_resolved_bytes 65536)
                else()
                    set(_resolved_bytes 49152)
                endif()
            else()
                set(_resolved_bytes 49152)
            endif()
        elseif(SUBROSA_DG_BACKEND STREQUAL "SYCL")
            if(SUBROSA_DG_SYCL_ARCH MATCHES "^pvc")
                set(_resolved_bytes 131072)
            endif()
        endif()
    endif()

    set(${out_var} "${_resolved_bytes}" PARENT_SCOPE)
endfunction()

cmake_minimum_required(VERSION 4.2)
project(GPUArchExamples CUDA)

set(CMAKE_CUDA_STANDARD 20)

set(TARGETS
    1_naive
    2_coalesced
    3_shmem
    4_bank_conflicts
    5_tensor_cores
    6_warp_ops
    7_tma
)

foreach(TARGET ${TARGETS})
    add_executable(${TARGET} main_${TARGET}.cu kernels/${TARGET}.cu)
    set_target_properties(${TARGET} PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
    if (${TARGET} STREQUAL "7_tma")
        set_target_properties(${TARGET} PROPERTIES CUDA_ARCHITECTURES "90a")
        target_link_libraries(${TARGET} PRIVATE cuda)
    else()
        set_target_properties(${TARGET} PROPERTIES CUDA_ARCHITECTURES "80")
    endif()
endforeach()

# Build the mensurflow library and its tests. Backends are added one by one as the plan progresses.
cmake_minimum_required(VERSION 3.20)
project(mensurflow LANGUAGES CXX)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Reuse object files across clean rebuilds when ccache is installed.
find_program(MENSURFLOW_CCACHE ccache)
if(MENSURFLOW_CCACHE)
    set(CMAKE_CXX_COMPILER_LAUNCHER "${MENSURFLOW_CCACHE}")
endif()

# Benchmarks are only meaningful optimized, so default to Release when none is chosen.
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(MENSURFLOW_OPENMP "Parallelize CPU kernels with OpenMP when the compiler has it" ON)
# Off by default: a binary tuned with -march=native crashes on older CPUs. Turn it on locally
# to see what AVX2/FMA buys.
option(MENSURFLOW_NATIVE "Compile for this machine's CPU (not portable to other machines)" OFF)

# GPU backends are chosen at build time: AUTO builds one when its SDK is found, ON requires it
# (configure fails without it), OFF skips it. A built backend is still dropped at run time if
# the machine has no matching device, so one binary works on machines with and without a GPU.
set(MENSURFLOW_CUDA AUTO CACHE STRING "CUDA + cuBLAS backend: AUTO, ON or OFF")
set(MENSURFLOW_METAL AUTO CACHE STRING "Metal + MPSGraph backend: AUTO, ON or OFF (macOS only)")
set(MENSURFLOW_VULKAN AUTO CACHE STRING "Vulkan compute backend: AUTO, ON or OFF (needs the Vulkan headers and glslc)")
foreach(backend CUDA METAL VULKAN)
    set_property(CACHE MENSURFLOW_${backend} PROPERTY STRINGS AUTO ON OFF)
endforeach()

# Core library: public types, backend registry, dispatcher, ops, and the CPU backend.
add_library(mensurflow
    src/core/dtype.cpp
    src/core/device.cpp
    src/core/device_selection.cpp
    src/core/dispatcher.cpp
    src/core/execution.cpp
    src/core/registry.cpp
    src/core/shape.cpp
    src/core/storage.cpp
    src/core/autograd.cpp
    src/core/tensor.cpp
    src/core/tuning.cpp
    src/core/transfer.cpp
    src/core/memory_plan.cpp
    src/core/online_tuning.cpp
    src/ops/blas.cpp
    src/ops/conv.cpp
    src/ops/recurrent.cpp
    src/ops/prepacked.cpp
    src/ops/elementwise.cpp
    src/ops/attention.cpp
    src/ops/indexing.cpp
    src/ops/loss.cpp
    src/ops/movement.cpp
    src/ops/random.cpp
    src/ops/reduction.cpp
    src/ops/softmax.cpp
    src/ops/optimizers.cpp
    src/ops/normalization.cpp
    src/backends/cpu/backend.cpp
    src/backends/cpu/affinity.cpp
    src/backends/cpu/thread_pool.cpp
    src/backends/cpu/buffer_cache.cpp
    src/backends/cpu/ops/blas/blas.cpp
    src/backends/cpu/ops/conv/conv2d.cpp
    src/backends/cpu/ops/conv/pooling.cpp
    src/backends/cpu/ops/gemm/gemm_batched.cpp
    src/backends/cpu/ops/gemm/gemm_packed.cpp
    src/backends/cpu/ops/elementwise/parallel_cutoffs.cpp
    src/backends/cpu/ops/elementwise/elementwise.cpp
    src/backends/cpu/ops/elementwise/cast.cpp
    src/backends/cpu/ops/indexing/indexing.cpp
    src/backends/cpu/ops/indexing/scatter.cpp
    src/backends/cpu/ops/loss/loss.cpp
    src/backends/cpu/ops/movement/movement.cpp
    src/backends/cpu/ops/movement/shape.cpp
    src/backends/cpu/ops/random/random.cpp
    src/backends/cpu/ops/reduction/reduction.cpp
    src/backends/cpu/ops/softmax/softmax.cpp
    src/backends/cpu/ops/optimizer.cpp
    src/backends/cpu/ops/normalization.cpp
    src/backends/cpu/register_reduction_conv.cpp
    src/backends/cpu/ops/reduction/axis_reductions.cpp
    src/backends/cpu/ops/reduction/sort.cpp
    src/backends/cpu/ops/reduction/segment.cpp
    src/backends/cpu/ops/conv/adaptive_pool.cpp
    src/backends/cpu/ops/conv/conv2d_grouped.cpp
    src/backends/cpu/ops/conv/upsample.cpp
    src/backends/cpu/ops/gemm/pairwise_distance.cpp
    src/ops/sort.cpp
    src/ops/segment.cpp
    src/ops/linalg.cpp)
# PUBLIC requirements also apply to programs that link against the library.
target_include_directories(mensurflow
    PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_compile_features(mensurflow PUBLIC cxx_std_17)
if(NOT MSVC)
    target_compile_options(mensurflow PRIVATE -Wall -Wextra -Wpedantic)
    if(MENSURFLOW_NATIVE)
        target_compile_options(mensurflow PRIVATE -march=native)
    endif()
    # The optimizer kernels promise the same bits with and without their AVX2 version. When FMA is on for
    # the whole file (-march=native, -mfma) GCC and Clang contract a * b + c differently in the portable
    # loop and in the intrinsics, so contraction is switched off for this one file.
    set_source_files_properties(src/backends/cpu/ops/optimizer.cpp PROPERTIES
                                COMPILE_OPTIONS -ffp-contract=off)
endif()

# OpenMP is optional: without it the CPU backend runs the sequential kernels.
if(MENSURFLOW_OPENMP)
    find_package(OpenMP COMPONENTS CXX)
endif()
if(OpenMP_CXX_FOUND)
    target_link_libraries(mensurflow PUBLIC OpenMP::OpenMP_CXX)
else()
    message(STATUS "OpenMP not used: CPU kernels will run single-threaded")
endif()

# CUDA: cuBLAS and the runtime are called from plain C++, and our own kernels
# (src/backends/cuda/kernels) are embedded as text and compiled at run time by NVRTC, so nvcc is not
# needed. Loading them uses the runtime's library API, which CUDA 12.9 has.
if(NOT MENSURFLOW_CUDA STREQUAL "OFF")
    find_package(CUDAToolkit 12.9 QUIET)
    if(CUDAToolkit_FOUND)
        target_sources(mensurflow PRIVATE src/backends/cuda/backend.cpp src/backends/cuda/matrix.cpp
                                          src/backends/cuda/pack.cpp src/backends/cuda/level1.cpp
                                          src/backends/cuda/level2.cpp src/backends/cuda/jit.cpp
                                          src/backends/cuda/elementwise.cpp src/backends/cuda/reduction.cpp)
        set(cuda_kernels ${CMAKE_CURRENT_SOURCE_DIR}/src/backends/cuda/kernels)
        set(cuda_generated ${CMAKE_CURRENT_BINARY_DIR}/cuda)
        file(READ ${cuda_kernels}/strided.h MENSURFLOW_CUDA_STRIDED_H)
        file(READ ${cuda_kernels}/elementwise.cu MENSURFLOW_CUDA_ELEMENTWISE_CU)
        file(READ ${cuda_kernels}/reduction.cu reduction_source)
        string(APPEND MENSURFLOW_CUDA_ELEMENTWISE_CU "\n${reduction_source}")
        configure_file(${cuda_kernels}/kernel_sources.hpp.in
                       ${cuda_generated}/cuda_kernel_sources.hpp @ONLY)
        # Editing a kernel reruns CMake, which embeds it again.
        set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
                     ${cuda_kernels}/strided.h ${cuda_kernels}/elementwise.cu ${cuda_kernels}/reduction.cu)
        target_include_directories(mensurflow PRIVATE ${cuda_generated})
        target_link_libraries(mensurflow PRIVATE CUDA::cudart CUDA::cublas CUDA::nvrtc)
        set(MENSURFLOW_HAS_CUDA ON)
        target_compile_definitions(mensurflow PRIVATE MENSURFLOW_HAS_CUDA=1)
        message(STATUS "CUDA backend: enabled (CUDA ${CUDAToolkit_VERSION})")
    elseif(MENSURFLOW_CUDA STREQUAL "ON")
        message(FATAL_ERROR "MENSURFLOW_CUDA=ON but no CUDA Toolkit 12.9 or newer was found")
    else()
        message(STATUS "CUDA backend: disabled (no CUDA Toolkit 12.9 or newer)")
    endif()
endif()

# Metal: Objective-C++ calling MPSGraph, macOS only.
if(NOT MENSURFLOW_METAL STREQUAL "OFF")
    if(APPLE)
        enable_language(OBJCXX)
        set(CMAKE_OBJCXX_STANDARD 17)
        find_library(MENSURFLOW_FOUNDATION Foundation)
        find_library(MENSURFLOW_METAL_FW Metal)
        find_library(MENSURFLOW_MPS MetalPerformanceShaders)
        find_library(MENSURFLOW_MPSGRAPH MetalPerformanceShadersGraph)
        target_sources(mensurflow PRIVATE src/backends/metal/backend.mm src/backends/metal/gemm.mm)
        set_source_files_properties(src/backends/metal/backend.mm src/backends/metal/gemm.mm
                                    PROPERTIES COMPILE_FLAGS -fobjc-arc)
        set(MENSURFLOW_HAS_METAL ON)
        target_link_libraries(mensurflow PRIVATE ${MENSURFLOW_FOUNDATION} ${MENSURFLOW_METAL_FW}
                              ${MENSURFLOW_MPS} ${MENSURFLOW_MPSGRAPH})
        target_compile_definitions(mensurflow PRIVATE MENSURFLOW_HAS_METAL=1)
        message(STATUS "Metal backend: enabled")
    elseif(MENSURFLOW_METAL STREQUAL "ON")
        message(FATAL_ERROR "MENSURFLOW_METAL=ON but this is not macOS")
    endif()
endif()

# Vulkan: plain C++ against the Vulkan headers. The loader is opened at run time (no link to
# libvulkan), so a machine without a Vulkan driver still runs the library, without the backend.
# Shaders in src/backends/vulkan/shaders are compiled to SPIR-V by glslc at build time and embedded
# into the library (cmake/embed_spirv.cmake). docs/VULKAN.md explains the design.
set(MENSURFLOW_VULKAN_SHADERS matmul gemm gemv ger axpby workgroup_sum level1_reduce scal
                              strided_copy)
if(NOT MENSURFLOW_VULKAN STREQUAL "OFF")
    find_path(MENSURFLOW_VULKAN_INCLUDE vulkan/vulkan.h
              HINTS ENV VULKAN_SDK /opt/homebrew /usr/local PATH_SUFFIXES include)
    find_program(MENSURFLOW_GLSLC glslc HINTS ENV VULKAN_SDK PATH_SUFFIXES bin)
    find_library(MENSURFLOW_VULKAN_LOADER NAMES vulkan vulkan-1 vulkan.1
                 HINTS ENV VULKAN_SDK /opt/homebrew /usr/local PATH_SUFFIXES lib Lib)
    if(MENSURFLOW_VULKAN_INCLUDE AND MENSURFLOW_GLSLC)
        set(shader_dir ${CMAKE_CURRENT_SOURCE_DIR}/src/backends/vulkan/shaders)
        set(generated_dir ${CMAKE_CURRENT_BINARY_DIR}/vulkan)
        file(MAKE_DIRECTORY ${generated_dir})
        set(spirv_files "")
        foreach(shader IN LISTS MENSURFLOW_VULKAN_SHADERS)
            add_custom_command(
                OUTPUT ${generated_dir}/${shader}.spv
                COMMAND ${MENSURFLOW_GLSLC} --target-env=vulkan1.2 -O -I ${shader_dir}
                        ${shader_dir}/${shader}.comp -o ${generated_dir}/${shader}.spv
                DEPENDS ${shader_dir}/${shader}.comp ${shader_dir}/common.glsl
                COMMENT "glslc ${shader}.comp"
                VERBATIM)
            list(APPEND spirv_files ${generated_dir}/${shader}.spv)
        endforeach()
        add_custom_command(
            OUTPUT ${generated_dir}/vulkan_shaders.hpp ${generated_dir}/vulkan_shaders.cpp
            COMMAND ${CMAKE_COMMAND} -DSPV_DIR=${generated_dir}
                    "-DSHADERS=${MENSURFLOW_VULKAN_SHADERS}" -DOUTPUT_DIR=${generated_dir}
                    -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_spirv.cmake
            DEPENDS ${spirv_files} ${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_spirv.cmake
            COMMENT "Embedding Vulkan shaders"
            VERBATIM)
        target_sources(mensurflow PRIVATE
            src/backends/vulkan/backend.cpp
            src/backends/vulkan/core/loader.cpp
            src/backends/vulkan/core/device.cpp
            src/backends/vulkan/core/memory.cpp
            src/backends/vulkan/core/pipeline.cpp
            src/backends/vulkan/core/stream.cpp
            src/backends/vulkan/ops/matmul.cpp
            src/backends/vulkan/ops/level1.cpp
            src/backends/vulkan/ops/level2.cpp
            ${generated_dir}/vulkan_shaders.cpp)
        target_include_directories(mensurflow PRIVATE ${MENSURFLOW_VULKAN_INCLUDE} ${generated_dir})
        target_compile_definitions(mensurflow PRIVATE MENSURFLOW_HAS_VULKAN=1)
        # On Windows find_library returns the SDK's import library (Lib/vulkan-1.lib), which is not
        # loadable: LoadLibrary on it raises a modal "Bad Image" (0xc000012f) popup. The loader
        # DLL is vulkan-1.dll in System32, found by name, so no path is baked in there.
        if(MENSURFLOW_VULKAN_LOADER AND NOT WIN32)
            # Tried first at run time (dlopen does not search Homebrew's prefix on its own).
            get_filename_component(loader_path "${MENSURFLOW_VULKAN_LOADER}" REALPATH)
            set_source_files_properties(src/backends/vulkan/core/loader.cpp PROPERTIES
                COMPILE_DEFINITIONS "MENSURFLOW_VULKAN_LOADER_PATH=\"${loader_path}\"")
        endif()
        target_link_libraries(mensurflow PRIVATE ${CMAKE_DL_LIBS})
        set(MENSURFLOW_HAS_VULKAN ON)
        message(STATUS "Vulkan backend: enabled (glslc: ${MENSURFLOW_GLSLC})")
    elseif(MENSURFLOW_VULKAN STREQUAL "ON")
        message(FATAL_ERROR "MENSURFLOW_VULKAN=ON but the Vulkan headers or glslc were not found "
                            "(install the Vulkan SDK, or on macOS: brew install vulkan-headers "
                            "vulkan-loader molten-vk shaderc)")
    else()
        message(STATUS "Vulkan backend: disabled (Vulkan headers or glslc not found)")
    endif()
endif()

# Each test is a small executable registered with CTest.
enable_testing()
function(mensurflow_add_test name source)
    add_executable(${name} ${source})
    target_link_libraries(${name} PRIVATE mensurflow)
    # Tests may include internal kernel headers (src/backends/...) and tests/reference.
    target_include_directories(${name} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests
                                               ${CMAKE_CURRENT_SOURCE_DIR}/src)
    add_test(NAME ${name} COMMAND ${name})
endfunction()

mensurflow_add_test(dtype_test tests/core/dtype_test.cpp)
mensurflow_add_test(device_test tests/core/device_test.cpp)
mensurflow_add_test(shape_test tests/core/shape_test.cpp)
mensurflow_add_test(buffer_cache_test tests/core/buffer_cache_test.cpp)
mensurflow_add_test(tensor_test tests/core/tensor_test.cpp)
mensurflow_add_test(view_test tests/core/view_test.cpp)
mensurflow_add_test(autograd_test tests/core/autograd_test.cpp)
mensurflow_add_test(device_selection_test tests/core/device_selection_test.cpp)
mensurflow_add_test(dispatcher_test tests/core/dispatcher_test.cpp)
mensurflow_add_test(tuning_test tests/core/tuning_test.cpp)
mensurflow_add_test(online_tuning_test tests/core/online_tuning_test.cpp)
mensurflow_add_test(transfer_test tests/core/transfer_test.cpp)
mensurflow_add_test(memory_stats_test tests/core/memory_stats_test.cpp)
mensurflow_add_test(memory_plan_test tests/core/memory_plan_test.cpp)
mensurflow_add_test(elementwise_test tests/ops/elementwise_test.cpp)
mensurflow_add_test(dot_test tests/ops/dot_test.cpp)
mensurflow_add_test(elementwise_ops_test tests/ops/elementwise_ops_test.cpp)
mensurflow_add_test(activation_test tests/ops/activation_test.cpp)
mensurflow_add_test(elementwise_extended_test tests/ops/elementwise_extended_test.cpp)
mensurflow_add_test(selection_test tests/ops/selection_test.cpp)
mensurflow_add_test(parallel_cutoff_test tests/ops/parallel_cutoff_test.cpp)
mensurflow_add_test(cast_test tests/ops/cast_test.cpp)
mensurflow_add_test(thread_count_test tests/ops/thread_count_test.cpp)
mensurflow_add_test(matmul_test tests/ops/matmul_test.cpp)
mensurflow_add_test(matmul_tile_test tests/ops/matmul_tile_test.cpp)
if(MENSURFLOW_HAS_METAL)
    target_compile_definitions(matmul_tile_test PRIVATE MENSURFLOW_TEST_METAL=1)
endif()
mensurflow_add_test(affinity_test tests/core/affinity_test.cpp)
mensurflow_add_test(thread_pool_test tests/core/thread_pool_test.cpp)
mensurflow_add_test(gemm_packed_test tests/ops/gemm_packed_test.cpp)
mensurflow_add_test(gemm_pack_test tests/ops/gemm_pack_test.cpp)
mensurflow_add_test(matvec_test tests/ops/matvec_test.cpp)
mensurflow_add_test(argmax_test tests/ops/argmax_test.cpp)
mensurflow_add_test(reduction_test tests/ops/reduction_test.cpp)
mensurflow_add_test(p0_extended_test tests/ops/p0_extended_test.cpp)
mensurflow_add_test(gemm_batched_test tests/ops/gemm_batched_test.cpp)
mensurflow_add_test(gpu_matrix_test tests/ops/gpu_matrix_test.cpp)
mensurflow_add_test(gpu_level1_test tests/ops/gpu_level1_test.cpp)
mensurflow_add_test(gpu_level2_test tests/ops/gpu_level2_test.cpp)
mensurflow_add_test(gpu_relu_test tests/ops/gpu_relu_test.cpp)
mensurflow_add_test(gpu_reduction_test tests/ops/gpu_reduction_test.cpp)
# The CUDA kernels' own source, run on the CPU one thread at a time: needs no CUDA, so CI covers it.
mensurflow_add_test(cuda_kernel_source_test tests/ops/cuda_kernel_source_test.cpp)
if(MENSURFLOW_HAS_CUDA)
    # Compiles them with NVRTC for several architectures: needs the toolkit but no GPU.
    mensurflow_add_test(cuda_jit_test tests/ops/cuda_jit_test.cpp)
    target_link_libraries(cuda_jit_test PRIVATE CUDA::cudart)
endif()
mensurflow_add_test(ger_test tests/ops/ger_test.cpp)
mensurflow_add_test(movement_test tests/ops/movement_test.cpp)
mensurflow_add_test(activation_movement_test tests/ops/activation_movement_test.cpp)
mensurflow_add_test(random_test tests/ops/random_test.cpp)
mensurflow_add_test(indexing_test tests/ops/indexing_test.cpp)
mensurflow_add_test(conv2d_test tests/ops/conv2d_test.cpp)
mensurflow_add_test(max_pool2d_test tests/ops/max_pool2d_test.cpp)
mensurflow_add_test(avg_pool2d_test tests/ops/avg_pool2d_test.cpp)
mensurflow_add_test(argmin_test tests/ops/argmin_test.cpp)
mensurflow_add_test(var_std_test tests/ops/var_std_test.cpp)
mensurflow_add_test(softmax_loss_test tests/ops/softmax_loss_test.cpp)
mensurflow_add_test(loss_extended_test tests/ops/loss_extended_test.cpp)
mensurflow_add_test(optimizer_normalization_test tests/ops/optimizer_normalization_test.cpp)
mensurflow_add_test(axis_reductions_test tests/ops/axis_reductions_test.cpp)
mensurflow_add_test(sort_test tests/ops/sort_test.cpp)
mensurflow_add_test(pool_upsample_test tests/ops/pool_upsample_test.cpp)
mensurflow_add_test(conv_grouped_test tests/ops/conv_grouped_test.cpp)
mensurflow_add_test(recurrent_test tests/ops/recurrent_test.cpp)
mensurflow_add_test(prepacked_test tests/ops/prepacked_test.cpp)
mensurflow_add_test(segment_test tests/ops/segment_test.cpp)
mensurflow_add_test(einsum_test tests/ops/einsum_test.cpp)
mensurflow_add_test(shape_ops_test tests/ops/shape_ops_test.cpp)
mensurflow_add_test(scatter_masked_test tests/ops/scatter_masked_test.cpp)
mensurflow_add_test(training_ops_test tests/ops/training_ops_test.cpp)
mensurflow_add_test(shape_nd_test tests/ops/shape_nd_test.cpp)
if(MENSURFLOW_HAS_VULKAN)
    # Reaches into the backend (memory and stream statistics), so it needs the Vulkan headers too.
    target_include_directories(gpu_matrix_test PRIVATE ${MENSURFLOW_VULKAN_INCLUDE})
    target_compile_definitions(gpu_matrix_test PRIVATE MF_MATRIX_VULKAN=1)
    target_include_directories(gpu_level1_test PRIVATE ${MENSURFLOW_VULKAN_INCLUDE})
    target_compile_definitions(gpu_level1_test PRIVATE MF_LEVEL1_VULKAN=1)
    target_include_directories(gpu_level2_test PRIVATE ${MENSURFLOW_VULKAN_INCLUDE})
    target_compile_definitions(gpu_level2_test PRIVATE MF_LEVEL2_VULKAN=1)
    mensurflow_add_test(vulkan_test tests/ops/vulkan_test.cpp)
    target_include_directories(vulkan_test PRIVATE ${MENSURFLOW_VULKAN_INCLUDE}
                                                   ${CMAKE_CURRENT_BINARY_DIR}/vulkan)
    # Any misuse of the API the validation layer sees fails the test (when the layer is installed).
    # On macOS the layer's manifest names its dylib without a path, so let dyld look next to the
    # loader CMake found (Homebrew's lib/).
    # Synchronization validation of layer 1.4.363 reports a dispatch reading another dispatch's
    # output without a barrier only with its SPIR-V shader-access analysis on (checked on an RX 5700
    # by removing the compute -> compute barrier: off, no report; on, the two read-after-write hazards
    # of the 2026-12-15 demo). Unknown to older layers, which ignore it.
    set(vulkan_test_env "MENSURFLOW_VULKAN_VALIDATION=1"
                        "VK_KHRONOS_VALIDATION_SYNCVAL_SHADER_ACCESSES_HEURISTIC=true")
    if(APPLE AND MENSURFLOW_VULKAN_LOADER)
        get_filename_component(loader_dir "${MENSURFLOW_VULKAN_LOADER}" DIRECTORY)
        list(APPEND vulkan_test_env "DYLD_FALLBACK_LIBRARY_PATH=${loader_dir}")
    endif()
    set_tests_properties(vulkan_test PROPERTIES ENVIRONMENT "${vulkan_test_env}")
    set_tests_properties(gpu_matrix_test PROPERTIES ENVIRONMENT "${vulkan_test_env}")
    set_tests_properties(gpu_level1_test PROPERTIES ENVIRONMENT "${vulkan_test_env}")
    set_tests_properties(gpu_level2_test PROPERTIES ENVIRONMENT "${vulkan_test_env}")
    add_test(NAME gpu_level1_test_staging COMMAND gpu_level1_test)
    set_tests_properties(gpu_level1_test_staging PROPERTIES
                         ENVIRONMENT "${vulkan_test_env};MENSURFLOW_VULKAN_STAGING=1")
    add_test(NAME gpu_level2_test_staging COMMAND gpu_level2_test)
    set_tests_properties(gpu_level2_test_staging PROPERTIES
                         ENVIRONMENT "${vulkan_test_env};MENSURFLOW_VULKAN_STAGING=1")
    # Again on the discrete-GPU path (staging buffers and transfer commands), which unified-memory
    # machines never take otherwise.
    add_test(NAME vulkan_test_staging COMMAND vulkan_test)
    set_tests_properties(vulkan_test_staging PROPERTIES
                         ENVIRONMENT "${vulkan_test_env};MENSURFLOW_VULKAN_STAGING=1")
    # Again with tensor memory treated as write-combined, as on most integrated GPUs: readbacks
    # copy on the GPU into cached memory instead of reading uncached memory from the CPU.
    add_test(NAME vulkan_test_uncached COMMAND vulkan_test)
    set_tests_properties(vulkan_test_uncached PROPERTIES
                         ENVIRONMENT "${vulkan_test_env};MENSURFLOW_VULKAN_UNCACHED=1")
endif()

# Benchmarks are not tests: run them by hand, e.g. ./elementwise_benchmark.
# The shared harness every benchmark uses (timing, checks, header, table): benchmarks/bench.hpp.
add_library(mensurflow_bench STATIC benchmarks/bench.cpp)
target_link_libraries(mensurflow_bench PUBLIC mensurflow)
target_include_directories(mensurflow_bench PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/benchmarks
                                                   ${CMAKE_CURRENT_SOURCE_DIR}/src
                                                   ${CMAKE_CURRENT_SOURCE_DIR}/tests)

function(mensurflow_add_benchmark name source)
    add_executable(${name} ${source})
    target_link_libraries(${name} PRIVATE mensurflow_bench)
endfunction()

mensurflow_add_benchmark(elementwise_benchmark benchmarks/elementwise_benchmark.cpp)
mensurflow_add_benchmark(bandwidth_benchmark benchmarks/bandwidth_benchmark.cpp)
mensurflow_add_benchmark(activation_movement_benchmark benchmarks/activation_movement_benchmark.cpp)
mensurflow_add_benchmark(optimizer_normalization_benchmark benchmarks/optimizer_normalization_benchmark.cpp)
mensurflow_add_benchmark(dot_benchmark benchmarks/blas/dot_benchmark.cpp)
mensurflow_add_benchmark(matmul_benchmark benchmarks/blas/matmul_benchmark.cpp)
mensurflow_add_benchmark(matmul_tile_benchmark benchmarks/blas/matmul_tile_benchmark.cpp)
if(MENSURFLOW_HAS_METAL)
    target_compile_definitions(matmul_tile_benchmark PRIVATE MENSURFLOW_BENCH_METAL=1)
endif()
# Optional reference: matmul against OpenBLAS. AUTO builds it when OpenBLAS is found, ON requires
# it, OFF skips it. Point CMake at an install with -DOPENBLAS_ROOT=<dir containing include/ lib/ bin/>
# (the prebuilt Windows zip from the OpenBLAS releases works) or with vcpkg's toolchain file.
set(MENSURFLOW_OPENBLAS AUTO CACHE STRING "matmul_openblas_benchmark: AUTO, ON or OFF")
set_property(CACHE MENSURFLOW_OPENBLAS PROPERTY STRINGS AUTO ON OFF)
set(OPENBLAS_ROOT "" CACHE PATH "OpenBLAS install prefix (include/, lib/, bin/)")
if(NOT MENSURFLOW_OPENBLAS STREQUAL "OFF")
    find_package(OpenBLAS CONFIG QUIET)
    set(MENSURFLOW_OPENBLAS_TARGET "")
    set(MENSURFLOW_OPENBLAS_DLL "")
    if(TARGET OpenBLAS::OpenBLAS)
        set(MENSURFLOW_OPENBLAS_TARGET OpenBLAS::OpenBLAS)
    else()
        # OPENBLAS_ROOT first: on macOS the default search finds the SDK's cblas.h (Accelerate)
        # before any hint, and that header has no openblas_* functions.
        find_path(MENSURFLOW_OPENBLAS_INCLUDE cblas.h
                  HINTS ${OPENBLAS_ROOT} ENV OPENBLAS_ROOT
                  PATH_SUFFIXES include include/openblas NO_DEFAULT_PATH)
        find_path(MENSURFLOW_OPENBLAS_INCLUDE cblas.h
                  HINTS ${OPENBLAS_ROOT} ENV OPENBLAS_ROOT
                  PATH_SUFFIXES include include/openblas)
        find_library(MENSURFLOW_OPENBLAS_LIB NAMES openblas libopenblas
                     HINTS ${OPENBLAS_ROOT} ENV OPENBLAS_ROOT PATH_SUFFIXES lib)
        find_file(MENSURFLOW_OPENBLAS_DLL_FILE NAMES libopenblas.dll openblas.dll
                  HINTS ${OPENBLAS_ROOT} ENV OPENBLAS_ROOT PATH_SUFFIXES bin)
        if(MENSURFLOW_OPENBLAS_INCLUDE AND MENSURFLOW_OPENBLAS_LIB)
            add_library(mensurflow_openblas INTERFACE)
            target_include_directories(mensurflow_openblas INTERFACE ${MENSURFLOW_OPENBLAS_INCLUDE})
            target_link_libraries(mensurflow_openblas INTERFACE ${MENSURFLOW_OPENBLAS_LIB})
            set(MENSURFLOW_OPENBLAS_TARGET mensurflow_openblas)
            set(MENSURFLOW_OPENBLAS_DLL "${MENSURFLOW_OPENBLAS_DLL_FILE}")
        endif()
    endif()
    if(MENSURFLOW_OPENBLAS_TARGET)
        mensurflow_add_benchmark(matmul_openblas_benchmark benchmarks/blas/matmul_openblas_benchmark.cpp)
        target_link_libraries(matmul_openblas_benchmark PRIVATE ${MENSURFLOW_OPENBLAS_TARGET})
        if(MENSURFLOW_OPENBLAS_DLL)
            add_custom_command(TARGET matmul_openblas_benchmark POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E copy_if_different "${MENSURFLOW_OPENBLAS_DLL}"
                        "$<TARGET_FILE_DIR:matmul_openblas_benchmark>")
        endif()
        # The DLL is copied next to matmul_openblas_benchmark, which is in the same directory.
        mensurflow_add_benchmark(gemm_shapes_openblas_benchmark
                                 benchmarks/blas/gemm_shapes_openblas_benchmark.cpp)
        target_link_libraries(gemm_shapes_openblas_benchmark PRIVATE ${MENSURFLOW_OPENBLAS_TARGET}
                              ${CMAKE_DL_LIBS})
        # MKL and AOCL-BLIS are loaded at run time by gemm_shapes_openblas_benchmark (they export
        # the same names as OpenBLAS, so they cannot be linked next to it). Only the path of each
        # DLL is recorded here; a library that is not found is left out of the table. The
        # environment variables MENSURFLOW_MKL_DLL and MENSURFLOW_AOCL_BLIS_DLL override the paths.
        set(MKL_ROOT "" CACHE PATH "MKL folder with bin/mkl_rt.*.dll (or lib/libmkl_rt.so)")
        set(AOCL_BLIS_ROOT "" CACHE PATH "AOCL-BLIS folder with bin/AOCL-LibBlis-Win-MT-dll.dll (or lib/libblis-mt.so)")
        find_file(MENSURFLOW_MKL_DLL_FILE NAMES mkl_rt.3.dll mkl_rt.2.dll libmkl_rt.so
                  HINTS ${MKL_ROOT} ENV MKL_ROOT ENV MKLROOT
                  PATH_SUFFIXES bin lib lib/intel64 redist/intel64)
        find_file(MENSURFLOW_AOCL_BLIS_DLL_FILE
                  NAMES AOCL-LibBlis-Win-MT-dll.dll libblis-mt.so
                  HINTS ${AOCL_BLIS_ROOT} ENV AOCL_BLIS_ROOT
                  PATH_SUFFIXES bin lib lib_LP64 lib/LP64 amd-blis/lib/LP64)
        foreach(reference MKL AOCL_BLIS)
            if(MENSURFLOW_${reference}_DLL_FILE)
                file(TO_CMAKE_PATH "${MENSURFLOW_${reference}_DLL_FILE}" reference_path)
                target_compile_definitions(gemm_shapes_openblas_benchmark PRIVATE
                                           MENSURFLOW_${reference}_DLL_DEFAULT="${reference_path}")
                message(STATUS "Shapes benchmark reference ${reference}: ${reference_path}")
            else()
                message(STATUS "Shapes benchmark reference ${reference}: not found")
            endif()
        endforeach()
        message(STATUS "OpenBLAS benchmark: enabled")
    elseif(MENSURFLOW_OPENBLAS STREQUAL "ON")
        message(FATAL_ERROR "MENSURFLOW_OPENBLAS=ON but OpenBLAS was not found (set OPENBLAS_ROOT)")
    else()
        message(STATUS "OpenBLAS benchmark: disabled (OpenBLAS not found, set OPENBLAS_ROOT)")
    endif()
endif()

mensurflow_add_benchmark(gemm_tune_benchmark benchmarks/blas/gemm_tune_benchmark.cpp)
# The auto-tuner on the 25 network shapes (no OpenBLAS needed): docs/plan/MATMUL_PORTING.md
mensurflow_add_benchmark(gemm_shapes_tune_benchmark benchmarks/blas/gemm_shapes_tune_benchmark.cpp)
mensurflow_add_benchmark(gemm_pack_benchmark benchmarks/blas/gemm_pack_benchmark.cpp)
mensurflow_add_benchmark(gemm_thread_benchmark benchmarks/blas/gemm_thread_benchmark.cpp)
mensurflow_add_benchmark(thread_pool_benchmark benchmarks/blas/thread_pool_benchmark.cpp)
mensurflow_add_benchmark(pool_spin_benchmark benchmarks/blas/pool_spin_benchmark.cpp)
mensurflow_add_benchmark(gemm_stride_benchmark benchmarks/blas/gemm_stride_benchmark.cpp)
mensurflow_add_benchmark(gemm_kernel_benchmark benchmarks/blas/gemm_kernel_benchmark.cpp)
# x86 only: it times AVX2/FMA instructions directly (immintrin.h).
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64|i[3-6]86|x86)$")
    mensurflow_add_benchmark(fma_peak_benchmark benchmarks/blas/fma_peak_benchmark.cpp)
endif()
mensurflow_add_benchmark(matvec_benchmark benchmarks/blas/matvec_benchmark.cpp)
mensurflow_add_benchmark(argmax_benchmark benchmarks/blas/argmax_benchmark.cpp)
mensurflow_add_benchmark(conv2d_benchmark benchmarks/conv/conv2d_benchmark.cpp)
mensurflow_add_benchmark(pooling_benchmark benchmarks/conv/pooling_benchmark.cpp)
mensurflow_add_benchmark(argmin_var_std_benchmark benchmarks/blas/argmin_var_std_benchmark.cpp)
mensurflow_add_benchmark(profile_driver benchmarks/profile_driver.cpp)
mensurflow_add_benchmark(reduction_benchmark benchmarks/blas/reduction_benchmark.cpp)
mensurflow_add_benchmark(cpu_parallel_benchmark benchmarks/cpu_parallel_benchmark.cpp)
mensurflow_add_benchmark(selection_benchmark benchmarks/selection_benchmark.cpp)
mensurflow_add_benchmark(parallel_cutoff_benchmark benchmarks/parallel_cutoff_benchmark.cpp)
mensurflow_add_benchmark(cast_benchmark benchmarks/cast_benchmark.cpp)
mensurflow_add_benchmark(gemm_batched_benchmark benchmarks/blas/gemm_batched_benchmark.cpp)
mensurflow_add_benchmark(gpu_matrix_benchmark benchmarks/blas/gpu_matrix_benchmark.cpp)
mensurflow_add_benchmark(vulkan_matmul_tune_benchmark benchmarks/blas/vulkan_matmul_tune_benchmark.cpp)
if(MENSURFLOW_HAS_VULKAN)
    target_include_directories(vulkan_matmul_tune_benchmark PRIVATE ${MENSURFLOW_VULKAN_INCLUDE})
    target_compile_definitions(vulkan_matmul_tune_benchmark PRIVATE MF_TUNE_VULKAN=1)
endif()
mensurflow_add_benchmark(gpu_level1_benchmark benchmarks/blas/gpu_level1_benchmark.cpp)
mensurflow_add_benchmark(gpu_level2_benchmark benchmarks/blas/gpu_level2_benchmark.cpp)
mensurflow_add_benchmark(gpu_relu_benchmark benchmarks/gpu_relu_benchmark.cpp)
mensurflow_add_benchmark(gpu_reduction_benchmark benchmarks/gpu_reduction_benchmark.cpp)
mensurflow_add_benchmark(scheduling_benchmark benchmarks/scheduling_benchmark.cpp)
mensurflow_add_benchmark(ger_benchmark benchmarks/blas/ger_benchmark.cpp)
mensurflow_add_benchmark(movement_benchmark benchmarks/movement_benchmark.cpp)
mensurflow_add_benchmark(random_indexing_benchmark benchmarks/random_indexing_benchmark.cpp)
mensurflow_add_benchmark(softmax_loss_benchmark benchmarks/softmax_loss_benchmark.cpp)
mensurflow_add_benchmark(train_step_benchmark benchmarks/train_step_benchmark.cpp)
mensurflow_add_benchmark(recurrent_benchmark benchmarks/recurrent_benchmark.cpp)
mensurflow_add_benchmark(axis_ops_benchmark benchmarks/blas/axis_ops_benchmark.cpp)
mensurflow_add_benchmark(conv_extra_benchmark benchmarks/conv/conv_extra_benchmark.cpp)
mensurflow_add_benchmark(shape_indexing_benchmark benchmarks/shape_indexing_benchmark.cpp)
mensurflow_add_benchmark(shape_nd_benchmark benchmarks/shape_nd_benchmark.cpp)

# LibTorch from a CPU PyTorch wheel is an optional native reference, not a core dependency.
# Configure a separate build directory with Torch's CMake prefix when enabling this target.
option(MENSURFLOW_TORCH_BENCHMARK "Build native CPU operation comparisons with LibTorch" OFF)
if(MENSURFLOW_TORCH_BENCHMARK)
    find_package(Torch CONFIG REQUIRED)
    if(TORCH_CXX_FLAGS)
        # Keep the ABI consistent across libraries that exchange std::string/vector values.
        separate_arguments(MENSURFLOW_TORCH_CXX_FLAGS NATIVE_COMMAND "${TORCH_CXX_FLAGS}")
        target_compile_options(mensurflow PUBLIC ${MENSURFLOW_TORCH_CXX_FLAGS})
    endif()
    mensurflow_add_benchmark(activation_torch_benchmark benchmarks/activation_torch_benchmark.cpp)
    target_link_libraries(activation_torch_benchmark PRIVATE ${TORCH_LIBRARIES})
    target_link_libraries(selection_benchmark PRIVATE ${TORCH_LIBRARIES})
    target_compile_definitions(selection_benchmark PRIVATE MENSURFLOW_TORCH_REFERENCE=1)
    target_link_libraries(cast_benchmark PRIVATE ${TORCH_LIBRARIES})
    target_compile_definitions(cast_benchmark PRIVATE MENSURFLOW_TORCH_REFERENCE=1)
    target_link_libraries(random_indexing_benchmark PRIVATE ${TORCH_LIBRARIES})
    target_compile_definitions(random_indexing_benchmark PRIVATE MENSURFLOW_TORCH_REFERENCE=1)
    # The imported torch target supplies the C++ standard its installed headers require.
endif()

add_executable(mlp_xor examples/mlp_xor.cpp)
target_link_libraries(mlp_xor PRIVATE mensurflow)
add_executable(tune_mlp examples/tune_mlp.cpp)
target_link_libraries(tune_mlp PRIVATE mensurflow)
add_executable(online_autotune examples/online_autotune.cpp)
target_link_libraries(online_autotune PRIVATE mensurflow)

add_executable(client client/main.cpp)
target_link_libraries(client PRIVATE mensurflow)

add_executable(client_perf client/perf.cpp)
target_link_libraries(client_perf PRIVATE mensurflow)

add_executable(client_tune client/tune.cpp)
target_link_libraries(client_tune PRIVATE mensurflow)

add_executable(client_tune_simple client/tune_simple.cpp)
target_link_libraries(client_tune_simple PRIVATE mensurflow)

# Tracing and the observability dashboard (observability/README.md).
add_subdirectory(observability)

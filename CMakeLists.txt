# Build the mensurflow library and its tests. Backends, tests and tools are added
# one by one as docs/FINAL_PLAN.md progresses; nothing is listed here before it exists.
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

add_library(mensurflow
    src/autograd/autograd.cpp
    src/autograd/conv.cpp
    src/autograd/elementwise.cpp
    src/autograd/losses.cpp
    src/autograd/nn.cpp
    src/autograd/shapes.cpp
    src/backends/cpu/blas/dot.cpp
    src/backends/cpu/blas/gemm.cpp
    src/backends/cpu/detect.cpp
    src/backends/cpu/elementwise/elementwise.cpp
    src/backends/cpu/indexing/indexing.cpp
    src/backends/cpu/loop.cpp
    src/backends/cpu/movement/indexing.cpp
    src/backends/cpu/reduction/reduction.cpp
    src/backends/cpu/sort/sort.cpp
    src/backends/cuda/blas/dot.cpp
    src/backends/cuda/blas/gemm.cpp
    src/backends/cuda/context.cpp
    src/backends/cuda/detect.cpp
    src/backends/cuda/kernels.cpp
    src/backends/cuda/launch.cpp
    src/backends/gpu.cpp
    src/device/device.cpp
    src/ops/blas/checks.cpp
    src/ops/blas/dot.cpp
    src/ops/blas/gemm.cpp
    src/ops/blas/level1.cpp
    src/ops/blas/level2.cpp
    src/ops/blas/matmul.cpp
    src/ops/checks.cpp
    src/ops/conv/conv.cpp
    src/ops/elementwise/elementwise.cpp
    src/ops/indexing/indexing.cpp
    src/ops/linalg/linalg.cpp
    src/ops/movement/movement.cpp
    src/ops/movement/views.cpp
    src/ops/nn/nn.cpp
    src/ops/optim/optim.cpp
    src/ops/parameters.cpp
    src/ops/random/random.cpp
    src/ops/reduction/reduction.cpp
    src/ops/sort/sort.cpp
    src/ops/tuned.cpp
    src/runtime/memory.cpp
    src/runtime/schedule.cpp
    src/runtime/stream.cpp
    src/tensor/layout.cpp
    src/tensor/tensor.cpp
    src/tuning/file.cpp
    src/tuning/optimize.cpp)
target_link_libraries(mensurflow PRIVATE ${CMAKE_DL_LIBS}) # dlopen, for the GPU detectors

# Our GPU kernels (src/backends/kernels/<name>.h), each written once for all three GPU languages. Metal and
# CUDA compile them at run time from strings: each file becomes build/generated/kernels/<name>.inc, a raw
# string literal that src/backends/gpu.cpp includes. Vulkan compiles them here (below).
set(mf_kernels attention compact conv dot gather gemm gemv ger pool rows segments triangle generate map offsets prelude radix reduce scan scatter search sort where)
set(generated ${CMAKE_CURRENT_BINARY_DIR}/generated)
foreach(kernel ${mf_kernels})
    set(source ${CMAKE_CURRENT_SOURCE_DIR}/src/backends/kernels/${kernel}.h)
    add_custom_command(
        OUTPUT ${generated}/kernels/${kernel}.inc
        COMMAND ${CMAKE_COMMAND} -DINPUT=${source} -DSRC=${CMAKE_CURRENT_SOURCE_DIR}/src
                -DOUTPUT=${generated}/kernels/${kernel}.inc -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_kernel.cmake
        DEPENDS ${source} ${CMAKE_CURRENT_SOURCE_DIR}/src/ops/elementwise/table.def
                ${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_kernel.cmake
        COMMENT "embed ${kernel}.h")
    set_property(SOURCE src/backends/gpu.cpp APPEND PROPERTY OBJECT_DEPENDS ${generated}/kernels/${kernel}.inc)
    target_sources(mensurflow PRIVATE ${generated}/kernels/${kernel}.inc)
endforeach()
target_include_directories(mensurflow PRIVATE ${generated})

# The multi-threaded CPU kernels are OpenMP directives. Apple's clang has no OpenMP of its own:
# `brew install libomp`, which is found here without extra flags. GCC and MSVC ship one.
if(APPLE AND NOT OpenMP_ROOT)
    foreach(prefix /opt/homebrew/opt/libomp /usr/local/opt/libomp)
        if(EXISTS ${prefix}/include/omp.h)
            set(OpenMP_ROOT ${prefix})
        endif()
    endforeach()
endif()
find_package(OpenMP REQUIRED COMPONENTS CXX)
target_link_libraries(mensurflow PRIVATE OpenMP::OpenMP_CXX)

# Our CPU kernels are compiled for this machine's CPU: on x86 that turns on AVX2 and FMA, without which
# the SIMD kernels are SSE2 (4 lanes, no fused multiply-add). Turn it off to build a binary for other CPUs.
option(MENSURFLOW_NATIVE "compile for this machine's CPU (-march=native)" ON)
if(MENSURFLOW_NATIVE AND NOT MSVC)
    include(CheckCXXCompilerFlag)
    check_cxx_compiler_flag(-march=native MENSURFLOW_HAS_MARCH_NATIVE)
    if(MENSURFLOW_HAS_MARCH_NATIVE)
        target_compile_options(mensurflow PRIVATE -march=native)
    endif()
endif()

# The CPU's default gemm is the system BLAS when there is one, as the GPUs use MPS and cuBLAS:
# Accelerate on macOS, OpenBLAS (or another library with cblas.h) elsewhere. Without one, or with this off,
# our OpenMP kernel is the default too.
option(MENSURFLOW_SYSTEM_BLAS "run the CPU's gemm on the system BLAS by default" ON)
if(MENSURFLOW_SYSTEM_BLAS AND APPLE)
    target_link_libraries(mensurflow PRIVATE "-framework Accelerate")
    target_compile_definitions(mensurflow PRIVATE MENSURFLOW_HAS_CBLAS=1 ACCELERATE_NEW_LAPACK=1)
elseif(MENSURFLOW_SYSTEM_BLAS)
    find_path(CBLAS_INCLUDE_DIR cblas.h PATH_SUFFIXES openblas)
    find_library(CBLAS_LIBRARY NAMES openblas cblas)
    if(CBLAS_INCLUDE_DIR AND CBLAS_LIBRARY)
        target_include_directories(mensurflow PRIVATE ${CBLAS_INCLUDE_DIR})
        target_link_libraries(mensurflow PRIVATE ${CBLAS_LIBRARY})
        target_compile_definitions(mensurflow PRIVATE MENSURFLOW_HAS_CBLAS=1)
    else()
        message(STATUS "mensurflow: no system BLAS (cblas.h and libopenblas); the CPU uses its own kernels")
    endif()
endif()

# GPU detection loads each driver at run time, so a build without an SDK still finds the GPUs. Metal
# needs Objective-C++ (macOS only); Vulkan needs its headers and glslc, which compiles the shaders.
if(APPLE)
    enable_language(OBJCXX)
    set(CMAKE_OBJCXX_STANDARD 20)
    set(metal_sources src/backends/metal/detect.mm src/backends/metal/blas/gemm.mm
                      src/backends/metal/memory.mm src/backends/metal/stream.mm src/backends/metal/kernels.mm
                      src/backends/metal/launch.mm)
    target_sources(mensurflow PRIVATE ${metal_sources})
    set_source_files_properties(${metal_sources} PROPERTIES COMPILE_OPTIONS -fobjc-arc)
    target_link_libraries(mensurflow PRIVATE "-framework Metal" "-framework MetalPerformanceShaders"
                                             "-framework Foundation")
    target_compile_definitions(mensurflow PRIVATE MENSURFLOW_HAS_METAL=1)
endif()
find_path(MENSURFLOW_VULKAN_INCLUDE vulkan/vulkan.h HINTS $ENV{VULKAN_SDK}/include)
find_program(MENSURFLOW_GLSLC glslc HINTS $ENV{VULKAN_SDK}/bin)
if(MENSURFLOW_VULKAN_INCLUDE AND MENSURFLOW_GLSLC)
    # Our Vulkan kernels: each is backends/vulkan/<group>/<kernel>.comp, a compute shader, and the .cpp next to
    # it that runs it.
    set(vulkan_kernels blas/gemm)
    target_sources(mensurflow PRIVATE src/backends/vulkan/context.cpp src/backends/vulkan/detect.cpp
                                      src/backends/vulkan/launch.cpp src/backends/vulkan/stream.cpp)
    target_include_directories(mensurflow PRIVATE ${MENSURFLOW_VULKAN_INCLUDE})
    target_compile_definitions(mensurflow PRIVATE MENSURFLOW_HAS_VULKAN=1)
    # Each shader (src/X.comp) becomes build/generated/X.spv.inc: its SPIR-V words as C numbers, which
    # X.cpp includes into an array. Nothing is read from disk at run time. Shaders may #include files from
    # src/ (the elementwise table).
    foreach(kernel ${vulkan_kernels})
        set(shader backends/vulkan/${kernel})
        get_filename_component(dir ${generated}/${shader} DIRECTORY)
        add_custom_command(
            OUTPUT ${generated}/${shader}.spv.inc
            COMMAND ${CMAKE_COMMAND} -E make_directory ${dir}
            COMMAND ${MENSURFLOW_GLSLC} --target-env=vulkan1.1 -O -mfmt=num -I ${CMAKE_CURRENT_SOURCE_DIR}/src
                    ${CMAKE_CURRENT_SOURCE_DIR}/src/${shader}.comp -o ${generated}/${shader}.spv.inc
            DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/src/${shader}.comp ${CMAKE_CURRENT_SOURCE_DIR}/src/ops/elementwise/table.def
            COMMENT "glslc ${shader}.comp")
        set_property(SOURCE src/${shader}.cpp APPEND PROPERTY OBJECT_DEPENDS ${generated}/${shader}.spv.inc)
        target_sources(mensurflow PRIVATE src/${shader}.cpp ${generated}/${shader}.spv.inc)
    endforeach()
    include(cmake/vulkan_kernels.cmake)
elseif(MENSURFLOW_VULKAN_INCLUDE)
    message(STATUS "Vulkan: headers found but not glslc; building without Vulkan")
endif()

# PUBLIC requirements also apply to programs that link against the library. C++20 for designated
# initializers, which the "what" and "how" structs are written with: {.beta = 1}.
target_include_directories(mensurflow
    PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_compile_features(mensurflow PUBLIC cxx_std_20)
if(WIN32)
    # <windows.h> (device and CPU detection) would otherwise define min and max as macros.
    # _CRT_SECURE_NO_WARNINGS: getenv and sscanf are standard C++, not the deprecated functions MSVC calls them.
    target_compile_definitions(mensurflow PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS)
endif()
if(MSVC)
    # /openmp:llvm: OpenMP 3.1 (plain /openmp is 2.0); `omp simd` would need /openmp:experimental, so
    # MF_OMP_SIMD leaves it out there.
    target_compile_options(mensurflow PRIVATE /W4 /openmp:llvm)
else()
    target_compile_options(mensurflow PRIVATE -Wall -Wextra -Wpedantic)
    # `omp simd` asks for vectorization; clang notes each loop it could not vectorize (those calling libm).
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        target_compile_options(mensurflow PRIVATE -Wno-pass-failed)
    endif()
endif()

add_subdirectory(client)

enable_testing()
file(GLOB test_sources CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/tests/*_test.cpp)
foreach(source IN LISTS test_sources)
    get_filename_component(name ${source} NAME_WE)
    add_executable(${name} ${source})
    target_link_libraries(${name} PRIVATE mensurflow)
    target_include_directories(${name} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src) # tests may check internals
    add_test(NAME ${name} COMMAND ${name})
endforeach()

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
    src/backends/cpu/detect.cpp
    src/backends/cuda/detect.cpp
    src/device/device.cpp
    src/tensor/tensor.cpp)
target_link_libraries(mensurflow PRIVATE ${CMAKE_DL_LIBS}) # dlopen, for the GPU detectors

# GPU detection loads each driver at run time, so a build without an SDK still finds the GPUs. Metal
# needs Objective-C++ (macOS only); Vulkan needs only its headers to build.
if(APPLE)
    enable_language(OBJCXX)
    set(CMAKE_OBJCXX_STANDARD 20)
    target_sources(mensurflow PRIVATE src/backends/metal/detect.mm)
    set_source_files_properties(src/backends/metal/detect.mm PROPERTIES COMPILE_OPTIONS -fobjc-arc)
    target_link_libraries(mensurflow PRIVATE "-framework Metal" "-framework Foundation")
    target_compile_definitions(mensurflow PRIVATE MENSURFLOW_HAS_METAL=1)
endif()
find_path(MENSURFLOW_VULKAN_INCLUDE vulkan/vulkan.h HINTS $ENV{VULKAN_SDK}/include)
if(MENSURFLOW_VULKAN_INCLUDE)
    target_sources(mensurflow PRIVATE src/backends/vulkan/detect.cpp)
    target_include_directories(mensurflow PRIVATE ${MENSURFLOW_VULKAN_INCLUDE})
    target_compile_definitions(mensurflow PRIVATE MENSURFLOW_HAS_VULKAN=1)
endif()

# PUBLIC requirements also apply to programs that link against the library. C++20 for designated
# initializers, which the "what" and "how" structs are written with: {.beta = 1}.
target_include_directories(mensurflow
    PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_compile_features(mensurflow PUBLIC cxx_std_20)
if(MSVC)
    target_compile_options(mensurflow PRIVATE /W4)
else()
    target_compile_options(mensurflow PRIVATE -Wall -Wextra -Wpedantic)
endif()

add_subdirectory(client)

enable_testing()
file(GLOB test_sources CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/tests/*_test.cpp)
foreach(source IN LISTS test_sources)
    get_filename_component(name ${source} NAME_WE)
    add_executable(${name} ${source})
    target_link_libraries(${name} PRIVATE mensurflow)
    add_test(NAME ${name} COMMAND ${name})
endforeach()

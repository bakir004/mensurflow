// One dispatch of one of our GPU kernels (src/backends/kernels/<kernel>.h), the same for every GPU: the
// ops build it in src/backends/gpu.cpp, and each backend runs it (metal_launch, vulkan_launch, cuda_run).
#pragma once

#include <mensurflow/tensor.hpp>

#include <cstdint>
#include <string>
#include <vector>

namespace mensurflow {

// A tensor's buffer bound to the kernel, and whether the kernel writes it (the Vulkan scheduler orders
// writes after reads). The kernel indexes from the storage's first element: offsets are in its params.
struct GpuBinding {
    const Tensor* tensor;
    bool writes;
};

struct GpuCall {
    const char* kernel = nullptr;      // "map": src/backends/kernels/map.h
    std::string variant;               // its dtypes, "x0o3" (X_ID 0, O_ID 3): see prelude.h
    uint32_t op = 0;                   // the kernel's OP: a specialization constant, on CUDA an argument
    std::vector<GpuBinding> buffers;   // bindings 0, 1, ... in the kernel's order
    std::vector<uint8_t> params;       // the kernel's params struct
    uint32_t groups = 1, block = 256;  // workgroups, and threads in each
};

// The kernel's source in MSL (Metal) or CUDA C++ for the call's variant: the prelude and the kernel file's
// four parts around the language's entry point. Built once per variant and cached. With simdgroup_matrix
// (MSL on Apple GPUs of the M1 and A14 on), MF_SIMDGROUP_MATRIX is defined: kernels then multiply on the
// SIMD-groups' 8 × 8 matrix units.
const std::string& gpu_kernel_source(const GpuCall& call, bool cuda, bool simdgroup_matrix = false);

// The params struct of a call as bytes.
template <class P>
std::vector<uint8_t> params_bytes(const P& params) {
    const auto* first = reinterpret_cast<const uint8_t*>(&params);
    return {first, first + sizeof(P)};
}

} // namespace mensurflow

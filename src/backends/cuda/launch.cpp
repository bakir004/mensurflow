// Running our kernels (src/backends/kernels/) on CUDA: NVRTC compiles each variant's source once; the
// kernel's arguments are its buffers, its params struct, then the op.
#include "backends/cuda/backend.hpp"
#include "backends/cuda/context.hpp"
#include "backends/gpu.hpp"
#include "backends/launch.hpp"
#include "runtime/memory.hpp"
#include "runtime/stream.hpp"

#include <algorithm>
#include <string>
#include <vector>

namespace mensurflow {

void cuda_run(const GpuCall& call, Device device) {
    CudaContext& ctx = cuda_context(device.index);
    std::lock_guard<std::mutex> guard(ctx.lock);
    const std::string module = std::string(call.kernel) + "_" + call.variant;
    void* kernel = cuda_kernel(ctx, module.c_str(), gpu_kernel_source(call, true), "mf_kernel");
    cuda_check(ctx, ctx.cuda->cudaSetDevice(ctx.index), "cudaSetDevice");
    if (call.block > 1024) {
        block_too_large(call.kernel, call.block, 1024, device);
    }
    std::vector<void*> pointers;
    for (const GpuBinding& b : call.buffers) {
        pointers.push_back(device_buffer(*b.tensor, device));
    }
    int op = int(call.op);
    std::vector<void*> arguments;
    for (void*& p : pointers) {
        arguments.push_back(&p);
    }
    arguments.push_back(const_cast<uint8_t*>(call.params.data()));
    arguments.push_back(&op);
    cuda_launch(ctx, kernel, std::min(call.groups, 65535u), call.block, arguments);
    count_work(device, 1, 1, 0);
}

} // namespace mensurflow

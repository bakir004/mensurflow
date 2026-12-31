// The f32 reductions on CUDA: gpu_reduce_body (shared with Metal), compiled with NVRTC.
#include "backends/cuda/backend.hpp"
#include "backends/cuda/context.hpp"
#include "backends/gpu.hpp"
#include "runtime/memory.hpp"
#include "runtime/stream.hpp"
#include "tensor/layout.hpp"
#include "tensor/tensor.hpp"

#include <algorithm>

namespace mensurflow {

static const std::string& reduce_source() {
    static const std::string source = std::string(R"(
#define INFINITY __int_as_float(0x7f800000)
#define BARRIER __syncthreads()
)") + gpu_reduce_struct + R"(
extern "C" __global__ void reduce(const float* x_, float* out_, ReduceParams p, int OP) {
    __shared__ float partial[1024];
    const unsigned int lid = threadIdx.x, block = blockDim.x, wg = blockIdx.x, groups = gridDim.x;
    const unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x, nthreads = gridDim.x * blockDim.x;
)" + gpu_reduce_body + "}\n";
    return source;
}

void cuda_reduce(int op, const Tensor& out, const Tensor& x, const GpuReduceParams& p, GpuLaunch launch, Device device) {
    CudaContext& ctx = cuda_context(device.index);
    std::lock_guard<std::mutex> guard(ctx.lock);
    void* kernel = cuda_kernel(ctx, "reduce", reduce_source(), "reduce");
    cuda_check(ctx, ctx.cuda->cudaSetDevice(ctx.index), "cudaSetDevice");
    void* px = device_buffer(x, device);
    void* po = device_buffer(out, device);
    GpuReduceParams params = p;
    const unsigned block = launch.block; // a power of two: the tree halves it
    if (block > 1024) {
        block_too_large("reduce", block, 1024, device);
    }
    const uint64_t work = p.mode == 0 ? (p.outputs + block - 1) / block : uint64_t(p.outputs) * p.groups_per_out;
    cuda_launch(ctx, kernel, unsigned(std::min<uint64_t>(work, 65535)), block, {&px, &po, &params, &op});
    count_work(device, 1, 1, 0);
}

} // namespace mensurflow

// The elementwise ops on CUDA: one kernel for every f32 op of table.def, generated from the table and
// compiled with NVRTC on first use. The op is an argument: every thread of a launch takes the same branch.
#include "backends/cuda/backend.hpp"
#include "backends/cuda/context.hpp"
#include "backends/gpu.hpp"
#include "runtime/memory.hpp"
#include "runtime/stream.hpp"
#include "tensor/layout.hpp"
#include "tensor/tensor.hpp"

#include <algorithm>

namespace mensurflow {

static const std::string& map_source() {
    static const std::string source = std::string(R"(
#define MF_FN __device__ inline
#define INFINITY __int_as_float(0x7f800000)
#define NAN __int_as_float(0x7fffffff)
)") + gpu_shared_prelude + R"(
__device__ float apply(int op, float x, float y, float a, float b) {
    switch (op) {
)" + gpu_map_cases() + R"(    }
    return 0.0f;
}

extern "C" __global__ void map(const float* x_, const float* y_, float* out_, Params p, int op) {
    for (unsigned int i = blockIdx.x * blockDim.x + threadIdx.x; i < p.n; i += gridDim.x * blockDim.x) {
        unsigned int oo = p.o_off, xo = p.x_off, yo = p.y_off, rest = i;
        for (int d = int(p.rank) - 1; d >= 0; --d) {
            const unsigned int size = p.shape[d];
            const unsigned int at = rest % size;
            rest /= size;
            oo += at * p.o_str[d];
            xo += at * p.x_str[d];
            yo += at * p.y_str[d];
        }
        out_[oo] = apply(op, x_[xo], y_[yo], p.a, p.b);
    }
}
)";
    return source;
}

static void run_map(const char* op, int code, const Tensor& out, const Tensor& x, const Tensor* y, float a, float b,
                    GpuLaunch launch, Device device) {
    if (numel(out) == 0) {
        return;
    }
    GpuMapParams params = gpu_map_params(op, map_loop(out, {&x, y}), a, b);
    CudaContext& ctx = cuda_context(device.index);
    std::lock_guard<std::mutex> guard(ctx.lock);
    void* kernel = cuda_kernel(ctx, "map", map_source(), "map");
    cuda_check(ctx, ctx.cuda->cudaSetDevice(ctx.index), "cudaSetDevice");
    // The storages' first elements: the offsets in params are from there.
    void* px = device_buffer(x, device);
    void* py = y ? device_buffer(*y, device) : px;
    void* po = device_buffer(out, device);
    if (launch.block > 1024) {
        block_too_large(op, launch.block, 1024, device);
    }
    cuda_launch(ctx, kernel, map_groups(params.n, launch, 65535), launch.block, {&px, &py, &po, &params, &code});
    count_work(device, 1, 1, 0);
}

void cuda_unary(UnaryOp op, const Tensor& out, const Tensor& x, float a, float b, GpuLaunch launch, Device device) {
    run_map(name_of(op), int(op), out, x, nullptr, a, b, launch, device);
}

void cuda_binary(BinaryOp op, const Tensor& out, const Tensor& x, const Tensor& y, float a, float b, GpuLaunch launch,
                 Device device) {
    run_map(name_of(op), int(op), out, x, &y, a, b, launch, device);
}

} // namespace mensurflow

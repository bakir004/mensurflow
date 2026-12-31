// The elementwise ops on Metal: one MSL kernel for every f32 op of table.def, generated from the table
// at run time and specialized per op with a function constant.
#include "backends/gpu.hpp"
#include "backends/metal/backend.hpp"
#include "backends/metal/context.hpp"
#include "runtime/memory.hpp"
#include "tensor/layout.hpp"
#include "tensor/tensor.hpp"

#include <algorithm>

namespace mensurflow {

static const std::string& map_source() {
    static const std::string source = std::string("#include <metal_stdlib>\nusing namespace metal;\n#define MF_FN inline\n") +
                                      gpu_shared_prelude + R"(
constant uint OP [[function_constant(0)]];

float apply(float x, float y, float a, float b) {
    switch (OP) {
)" + gpu_map_cases() + R"(    }
    return 0.0f;
}

kernel void map(device const float* x_ [[buffer(0)]], device const float* y_ [[buffer(1)]],
                device float* out_ [[buffer(2)]], constant Params& p [[buffer(3)]],
                uint first [[thread_position_in_grid]], uint nthreads [[threads_per_grid]]) {
    for (uint i = first; i < p.n; i += nthreads) {
    uint oo = p.o_off, xo = p.x_off, yo = p.y_off, rest = i;
    for (int d = int(p.rank) - 1; d >= 0; --d) {
        const uint size = p.shape[d];
        const uint at = rest % size;
        rest /= size;
        oo += at * p.o_str[d];
        xo += at * p.x_str[d];
        yo += at * p.y_str[d];
    }
    out_[oo] = apply(x_[xo], y_[yo], p.a, p.b);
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
    const GpuMapParams params = gpu_map_params(op, map_loop(out, {&x, y}), a, b);
    @autoreleasepool {
        MetalContext& ctx = metal_context(device.index);
        std::lock_guard<std::mutex> guard(ctx.lock);
        id<MTLComputePipelineState> pipeline = metal_pipeline(ctx, "map", map_source(), "map", {uint32_t(code)});
        id<MTLBuffer> bx = metal_buffer(device_buffer(x, device));
        id<MTLBuffer> by = y ? metal_buffer(device_buffer(*y, device)) : bx;
        if (launch.block > pipeline.maxTotalThreadsPerThreadgroup) {
            block_too_large(op, launch.block, pipeline.maxTotalThreadsPerThreadgroup, device);
        }
        metal_dispatch(ctx, pipeline, {bx, by, metal_buffer(device_buffer(out, device))}, &params, sizeof(params),
                       MTLSizeMake(map_groups(params.n, launch, 1u << 20), 1, 1), MTLSizeMake(launch.block, 1, 1));
        mark_used(device, {&x, y, &out});
        metal_encoded(ctx);
    }
}

void metal_unary(UnaryOp op, const Tensor& out, const Tensor& x, float a, float b, GpuLaunch launch, Device device) {
    run_map(name_of(op), int(op), out, x, nullptr, a, b, launch, device);
}

void metal_binary(BinaryOp op, const Tensor& out, const Tensor& x, const Tensor& y, float a, float b, GpuLaunch launch,
                  Device device) {
    run_map(name_of(op), int(op), out, x, &y, a, b, launch, device);
}

} // namespace mensurflow

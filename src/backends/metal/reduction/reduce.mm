// The f32 reductions on Metal: one kernel (gpu_reduce_body, shared with CUDA), the op a function constant.
// MPS has reductions only for images and matrices of one layout; this takes any strided run.
#include "backends/gpu.hpp"
#include "backends/metal/backend.hpp"
#include "backends/metal/context.hpp"
#include "runtime/memory.hpp"
#include "tensor/layout.hpp"
#include "tensor/tensor.hpp"

#include <algorithm>

namespace mensurflow {

static const std::string& reduce_source() {
    static const std::string source = std::string("#include <metal_stdlib>\nusing namespace metal;\n") +
                                      gpu_reduce_struct + R"(
constant uint OP_CODE [[function_constant(0)]];
#define OP int(OP_CODE)
#define BARRIER threadgroup_barrier(mem_flags::mem_threadgroup)
kernel void reduce(device const float* x_ [[buffer(0)]], device float* out_ [[buffer(1)]],
                   constant ReduceParams& p [[buffer(2)]],
                   uint lid [[thread_position_in_threadgroup]], uint block [[threads_per_threadgroup]],
                   uint wg [[threadgroup_position_in_grid]], uint groups [[threadgroups_per_grid]],
                   uint gid [[thread_position_in_grid]], uint nthreads [[threads_per_grid]]) {
    threadgroup float partial[1024];
)" + gpu_reduce_body + "}\n";
    return source;
}

void metal_reduce(int op, const Tensor& out, const Tensor& x, const GpuReduceParams& p, GpuLaunch launch, Device device) {
    @autoreleasepool {
        MetalContext& ctx = metal_context(device.index);
        std::lock_guard<std::mutex> guard(ctx.lock);
        id<MTLComputePipelineState> pipeline = metal_pipeline(ctx, "reduce", reduce_source(), "reduce", {uint32_t(op)});
        const NSUInteger block = launch.block; // a power of two: the tree halves it
        if (block > pipeline.maxTotalThreadsPerThreadgroup) {
            block_too_large("reduce", launch.block, pipeline.maxTotalThreadsPerThreadgroup, device);
        }
        const NSUInteger work = p.mode == 0 ? (p.outputs + block - 1) / block : NSUInteger(p.outputs) * p.groups_per_out;
        metal_dispatch(ctx, pipeline, {metal_buffer(device_buffer(x, device)), metal_buffer(device_buffer(out, device))}, &p,
                       sizeof(p), MTLSizeMake(std::min<NSUInteger>(work, 65535), 1, 1), MTLSizeMake(block, 1, 1));
        mark_used(device, {&x, &out});
        metal_encoded(ctx);
    }
}

} // namespace mensurflow

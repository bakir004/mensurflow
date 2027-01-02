// Running our kernels (src/backends/kernels/) on Metal: the MSL source is compiled once per variant, the
// op is a function constant, and the params go in buffer 30 (prelude.h's MF_PARAMS).
#include "backends/gpu.hpp"
#include "backends/launch.hpp"
#include "backends/metal/backend.hpp"
#include "backends/metal/context.hpp"
#include "runtime/memory.hpp"

#include <string>

namespace mensurflow {

void metal_launch(const GpuCall& call, Device device) {
    @autoreleasepool {
        MetalContext& ctx = metal_context(device.index);
        std::lock_guard<std::mutex> guard(ctx.lock);
        const std::string library = std::string(call.kernel) + "_" + call.variant;
        id<MTLComputePipelineState> pipeline =
            metal_pipeline(ctx, library.c_str(), gpu_kernel_source(call, false, ctx.simdgroup_matrix), "mf_kernel", {call.op});
        if (call.block > pipeline.maxTotalThreadsPerThreadgroup) {
            block_too_large(call.kernel, call.block, pipeline.maxTotalThreadsPerThreadgroup, device);
        }
        id<MTLComputeCommandEncoder> encoder = [metal_commands(ctx) computeCommandEncoder];
        [encoder setComputePipelineState:pipeline];
        for (size_t i = 0; i < call.buffers.size(); ++i) {
            [encoder setBuffer:metal_buffer(device_buffer(*call.buffers[i].tensor, device)) offset:0 atIndex:i];
        }
        [encoder setBytes:call.params.data() length:call.params.size() atIndex:30];
        [encoder dispatchThreadgroups:MTLSizeMake(call.groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(call.block, 1, 1)];
        [encoder endEncoding];
        for (const GpuBinding& b : call.buffers) {
            mark_used(device, {b.tensor});
        }
        metal_encoded(ctx);
    }
}

} // namespace mensurflow

// The Metal objects every Metal op needs. Objective-C++: include it only from .mm files.
#pragma once

#import <Metal/Metal.h>

#include <deque>
#include <initializer_list>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace mensurflow {

struct Storage;

// A committed command buffer and its batch number (src/runtime/memory.hpp).
struct MetalSubmission {
    id<MTLCommandBuffer> commands;
    uint64_t batch;
};

struct MetalContext {
    int index = 0;
    id<MTLDevice> device;
    id<MTLCommandQueue> queue; // one per device, created once
    bool simdgroup_matrix;     // Apple7 or later: 8 × 8 matrix multiply per SIMD-group
    std::mutex lock;           // one op or flush at a time per device

    // The stream (stream.mm): ops encode into `open`, which is committed after `window` ops (without
    // waiting) or by a flush (which waits). Metal tracks hazards between the buffers of its commands, so
    // they run as if one after another.
    id<MTLCommandBuffer> open; // nil when nothing is encoded
    size_t open_ops = 0;
    std::deque<MetalSubmission> in_flight; // committed, oldest first

    // Our own kernels (kernels.mm): compiled MSL libraries by name, and pipelines by library, function and
    // function constants.
    std::map<std::string, id<MTLLibrary>> libraries;
    std::map<std::string, id<MTLComputePipelineState>> pipelines;
};

// metal:index, which device.cpp has already checked is available.
MetalContext& metal_context(int index);

// A storage copy made by metal_allocate (memory.mm) as the MTLBuffer it is.
id<MTLBuffer> metal_buffer(void* buffer);

// The command buffer to encode an op into (stream.mm). Call it with ctx.lock held, then metal_encoded().
id<MTLCommandBuffer> metal_commands(MetalContext& ctx);

// ---- Our own kernels (kernels.mm), for what MPS lacks ----

// The pipeline of `function` in the library `library`, compiled from `source` on first use with fast math
// off (so NaN, infinity and -0 behave as on the CPU), with uint function constants 0, 1, ... set to
// `constants`. Cached. Throws std::runtime_error with the compiler's message. Call with ctx.lock held.
id<MTLComputePipelineState> metal_pipeline(MetalContext& ctx, const char* library, const std::string& source,
                                           const char* function, const std::vector<uint32_t>& constants);

// Encodes a dispatch of `pipeline` into metal_commands(): `buffers` at indices 0, 1, ..., then `bytes` (the
// parameters) at the next index; `groups` threadgroups of `threads` threads each. Call with ctx.lock held,
// then mark the tensors used and call metal_encoded().
void metal_dispatch(MetalContext& ctx, id<MTLComputePipelineState> pipeline, std::initializer_list<id<MTLBuffer>> buffers,
                    const void* bytes, size_t size, MTLSize groups, MTLSize threads);

// After an op has encoded into metal_commands() (and marked its tensors used): commits the command buffer
// without waiting when it holds `window` ops. Call it with ctx.lock held.
void metal_encoded(MetalContext& ctx);

} // namespace mensurflow

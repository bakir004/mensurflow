// The Metal stream: ops encode into one open command buffer per device and return. It is committed, without
// waiting, after `window` ops, or by metal_flush, which commits it and waits. A queue runs its command
// buffers in the order they were committed, so waiting for the last one waits for all.
#include "backends/metal/backend.hpp"
#include "backends/metal/context.hpp"
#include "runtime/memory.hpp"
#include "runtime/stream.hpp"

#include <stdexcept>
#include <string>
#include <utility>

namespace mensurflow {

static constexpr size_t window = 128; // ops per command buffer

static bool finished(id<MTLCommandBuffer> commands) {
    return commands.status == MTLCommandBufferStatusCompleted || commands.status == MTLCommandBufferStatusError;
}

static void commit_open(MetalContext& ctx) {
    if (!ctx.open) {
        return;
    }
    [ctx.open commit];
    ctx.in_flight.push_back({ctx.open, batch_submitted(metal(ctx.index))});
    ctx.open = nil;
    ctx.open_ops = 0;
    count_work(metal(ctx.index), 0, 1, 0);
}

id<MTLCommandBuffer> metal_commands(MetalContext& ctx) {
    if (!ctx.open) {
        ctx.open = [ctx.queue commandBuffer];
    }
    return ctx.open;
}

void metal_encoded(MetalContext& ctx) {
    ctx.open_ops += 1;
    count_work(metal(ctx.index), 1, 0, 0);
    if (ctx.open_ops >= window) {
        commit_open(ctx);
        // Tell the runtime which batches have finished, oldest first.
        while (!ctx.in_flight.empty() && finished(ctx.in_flight.front().commands)) {
            const MetalSubmission done = ctx.in_flight.front();
            ctx.in_flight.pop_front();
            count_work(metal(ctx.index), 0, 0, 0, 0,
                       int64_t((done.commands.GPUEndTime - done.commands.GPUStartTime) * 1e9));
            batch_finished(metal(ctx.index), done.batch);
        }
    }
}

void metal_flush(int index) {
    MetalContext& ctx = metal_context(index);
    std::lock_guard<std::mutex> guard(ctx.lock);
    commit_open(ctx);
    if (ctx.in_flight.empty()) {
        return;
    }
    [ctx.in_flight.back().commands waitUntilCompleted];
    count_work(metal(index), 0, 0, 1);
    std::string error;
    int64_t gpu_ns = 0;
    for (const MetalSubmission& s : ctx.in_flight) {
        if (s.commands.error && error.empty()) {
            error = s.commands.error.localizedDescription.UTF8String;
        }
        gpu_ns += int64_t((s.commands.GPUEndTime - s.commands.GPUStartTime) * 1e9);
    }
    count_work(metal(index), 0, 0, 0, 0, gpu_ns);
    const uint64_t last = ctx.in_flight.back().batch;
    ctx.in_flight.clear();
    batch_finished(metal(index), last);
    if (!error.empty()) {
        throw std::runtime_error("mensurflow: metal:" + std::to_string(index) + ": a command failed: " + error);
    }
}

} // namespace mensurflow

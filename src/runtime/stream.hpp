// Recording GPU work without waiting, and waiting for it (docs/FINAL_PLAN.md, 2.2). An op on a GPU records
// its commands and returns at once; the commands run later, in the order they were recorded. The host
// waits only when it needs a value (host_values() in memory.cpp) or asks to (synchronize()).
//
// Each backend keeps its own queue: Vulkan the dispatches not yet submitted plus the submissions in
// flight (backends/vulkan/stream.cpp), Metal the open command buffer plus those committed
// (backends/metal/stream.mm), CUDA its default stream, which already runs work in order without waiting.
// A recorded command holds a reference to every storage it reads or writes, so a storage, and its device
// buffer, lives until the GPU is done with it, even when the program has dropped every tensor using it.
#pragma once

#include <mensurflow/device.hpp>

#include <cstdint>

namespace mensurflow {

// Waits until `device` (a GPU) has run everything recorded on it. Does nothing for the CPU.
void flush(Device device);

// Adds to the device's work counters (DeviceStats::commands, submissions, waits, barriers).
void count_work(Device device, int64_t commands, int64_t submissions, int64_t waits, int64_t barriers = 0,
                int64_t gpu_ns = 0);

} // namespace mensurflow

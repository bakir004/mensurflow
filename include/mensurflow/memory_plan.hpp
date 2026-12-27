// Liveness analysis of tensor memory: buffers as registers (docs/plan/MEMORY_REUSE.md).
//
// Record the tensors of one stretch of a program (typically one iteration), then plan:
//
//   begin_memory_recording(gpu);
//   run_one_iteration();
//   const MemoryPlan plan = plan_memory(end_memory_recording());
//
// Every tensor is a live interval, from the event that allocated it to the event that freed it (or
// the end of the recording). Two plans come out of it:
//
//   Buffers per size group (register allocation). Tensors of the same byte size can share a buffer
//   when their intervals do not overlap. Intervals form an interval graph, whose chromatic number is
//   the most intervals alive at one point, and linear scan (greedy in order of start) reaches it.
//   That is the fewest buffers a pool of exact-size buffers needs; a free-list pool reaches it
//   online. Sizes are the bytes tensors asked for, not shapes: [1024, 4] and [4, 1024] share.
//
//   One arena (offset assignment). Every tensor gets a byte offset in a single block, so tensors of
//   different sizes share space too. Greedy by size (largest first, lowest offset that fits, as in
//   TFLite); never below peak_bytes, the most bytes alive at one point.
//
// Liveness is in host order: when the host lets go of a tensor. A GPU may still read it afterwards;
// pools keep that safe by ordering the next owner's commands after (Vulkan last_use, stream-ordered
// frees on CUDA), so host order is what a pool can reuse.
#pragma once

#include "mensurflow/device.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace mensurflow {

struct MemoryEvent {
    std::uint64_t tensor = 0; // a number per allocation, from 1
    std::uint64_t bytes = 0;
    bool allocate = true;     // false: freed
};

// Records allocations and frees of tensor memory on `device` (one recording at a time; starting a
// new one drops the old one). Memory freed during the recording but allocated before it is ignored.
void begin_memory_recording(Device device);
std::vector<MemoryEvent> end_memory_recording();

struct MemoryInterval {
    std::uint64_t tensor = 0;
    std::uint64_t bytes = 0;
    std::size_t start = 0, end = 0; // event positions; end is past the last event when never freed
    bool freed = true;
    std::size_t group = 0;          // index into MemoryPlan::groups
    std::size_t buffer = 0;         // buffer within the group (the colour)
    std::uint64_t offset = 0;       // byte offset in the arena
};

struct MemoryGroup {
    std::uint64_t bytes = 0;     // the size every tensor of the group asked for
    std::size_t tensors = 0;
    std::size_t buffers = 0;     // fewest buffers: the most of these tensors alive at once
};

struct MemoryPlan {
    std::vector<MemoryGroup> groups;        // by size, largest first
    std::vector<MemoryInterval> intervals;  // by start
    std::size_t tensors = 0;
    std::size_t buffers = 0;                // sum of groups[i].buffers
    std::uint64_t allocated_bytes = 0;      // every tensor its own memory: no reuse at all
    std::uint64_t grouped_bytes = 0;        // sum of bytes x buffers per group
    std::uint64_t peak_bytes = 0;           // most bytes alive at one point: the lower bound
    std::uint64_t arena_bytes = 0;          // the arena layout's size
};

// alignment: offsets in the arena are multiples of it.
MemoryPlan plan_memory(const std::vector<MemoryEvent>& events, std::uint64_t alignment = 256);

} // namespace mensurflow

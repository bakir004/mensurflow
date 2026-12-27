// Recording tensor lifetimes and planning buffers for them (see mensurflow/memory_plan.hpp).
#include "mensurflow/memory_plan.hpp"

#include "core/memory_recorder.hpp"

#include <algorithm>
#include <atomic>
#include <functional>
#include <map>
#include <mutex>
#include <queue>
#include <unordered_map>
#include <utility>

namespace mensurflow {

namespace {

struct Recorder {
    std::mutex mutex;
    std::atomic<bool> active{false};
    Device device;
    std::vector<MemoryEvent> events;
    std::uint64_t next = 1;
};

Recorder& recorder() {
    static Recorder r;
    return r;
}

} // namespace

namespace detail {

std::uint64_t record_allocation(Device device, std::uint64_t bytes) {
    Recorder& r = recorder();
    if (!r.active.load(std::memory_order_relaxed) || bytes == 0) {
        return 0;
    }
    std::lock_guard<std::mutex> lock(r.mutex);
    if (!r.active || !(r.device == device)) {
        return 0;
    }
    const std::uint64_t id = r.next++;
    r.events.push_back({id, bytes, true});
    return id;
}

void record_free(std::uint64_t tensor, std::uint64_t bytes) {
    Recorder& r = recorder();
    if (tensor == 0 || !r.active.load(std::memory_order_relaxed)) {
        return;
    }
    std::lock_guard<std::mutex> lock(r.mutex);
    if (r.active) {
        r.events.push_back({tensor, bytes, false});
    }
}

} // namespace detail

void begin_memory_recording(Device device) {
    Recorder& r = recorder();
    std::lock_guard<std::mutex> lock(r.mutex);
    r.device = device;
    r.events.clear();
    r.active = true;
}

std::vector<MemoryEvent> end_memory_recording() {
    Recorder& r = recorder();
    std::lock_guard<std::mutex> lock(r.mutex);
    r.active = false;
    return std::move(r.events);
}

MemoryPlan plan_memory(const std::vector<MemoryEvent>& events, std::uint64_t alignment) {
    MemoryPlan plan;
    alignment = std::max<std::uint64_t>(alignment, 1);

    // Intervals from the events.
    std::unordered_map<std::uint64_t, std::size_t> open; // tensor -> index in intervals
    for (std::size_t i = 0; i < events.size(); ++i) {
        const MemoryEvent& e = events[i];
        if (e.allocate) {
            open[e.tensor] = plan.intervals.size();
            plan.intervals.push_back({e.tensor, e.bytes, i, events.size(), false});
        } else if (const auto it = open.find(e.tensor); it != open.end()) {
            plan.intervals[it->second].end = i;
            plan.intervals[it->second].freed = true;
            open.erase(it);
        }
    }
    plan.tensors = plan.intervals.size();

    // Peak: sweep the events.
    std::uint64_t live = 0;
    std::unordered_map<std::uint64_t, bool> counted;
    for (const MemoryInterval& t : plan.intervals) {
        counted[t.tensor] = true;
    }
    for (const MemoryEvent& e : events) {
        if (!counted.count(e.tensor)) {
            continue; // freed here, allocated before the recording
        }
        if (e.allocate) {
            live += e.bytes;
            plan.peak_bytes = std::max(plan.peak_bytes, live);
        } else {
            live -= e.bytes;
        }
    }

    // Buffers per size group: linear scan, which colours an interval graph optimally.
    std::map<std::uint64_t, std::vector<std::size_t>, std::greater<>> by_size;
    for (std::size_t i = 0; i < plan.intervals.size(); ++i) {
        by_size[plan.intervals[i].bytes].push_back(i); // already in order of start
        plan.allocated_bytes += plan.intervals[i].bytes;
    }
    for (auto& [bytes, members] : by_size) {
        MemoryGroup group{bytes, members.size(), 0};
        using Active = std::pair<std::size_t, std::size_t>; // (end, buffer)
        std::priority_queue<Active, std::vector<Active>, std::greater<>> active;
        std::vector<std::size_t> free_buffers;
        for (std::size_t index : members) {
            MemoryInterval& t = plan.intervals[index];
            while (!active.empty() && active.top().first < t.start) {
                free_buffers.push_back(active.top().second);
                active.pop();
            }
            if (free_buffers.empty()) {
                t.buffer = group.buffers++;
            } else {
                t.buffer = free_buffers.back();
                free_buffers.pop_back();
            }
            t.group = plan.groups.size();
            active.push({t.end, t.buffer});
        }
        plan.buffers += group.buffers;
        plan.grouped_bytes += bytes * group.buffers;
        plan.groups.push_back(group);
    }

    // One arena: largest first, each at the lowest aligned offset clear of every placed tensor
    // whose interval overlaps.
    std::vector<std::size_t> order(plan.intervals.size());
    for (std::size_t i = 0; i < order.size(); ++i) {
        order[i] = i;
    }
    std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
        return plan.intervals[a].bytes > plan.intervals[b].bytes;
    });
    std::vector<std::size_t> placed;
    for (std::size_t index : order) {
        MemoryInterval& t = plan.intervals[index];
        std::vector<std::pair<std::uint64_t, std::uint64_t>> taken; // [offset, offset + bytes)
        for (std::size_t other : placed) {
            const MemoryInterval& o = plan.intervals[other];
            if (o.start <= t.end && t.start <= o.end) {
                taken.push_back({o.offset, o.offset + o.bytes});
            }
        }
        std::sort(taken.begin(), taken.end());
        std::uint64_t offset = 0;
        for (const auto& [begin, end] : taken) {
            if (offset + t.bytes <= begin) {
                break; // fits in the gap before this one
            }
            offset = std::max(offset, (end + alignment - 1) / alignment * alignment);
        }
        t.offset = offset;
        plan.arena_bytes = std::max(plan.arena_bytes, offset + t.bytes);
        placed.push_back(index);
    }
    return plan;
}

} // namespace mensurflow

// Tests the liveness planner (mensurflow/memory_plan.hpp): buffers per size group by interval
// colouring, the peak, the arena layout, and recording real tensors.
#include "mensurflow/mensurflow.hpp"
#include "test_util.hpp"

#include <iostream>
#include <vector>

using namespace mensurflow;

namespace {

MemoryEvent alloc(std::uint64_t id, std::uint64_t bytes) { return {id, bytes, true}; }
MemoryEvent release(std::uint64_t id, std::uint64_t bytes) { return {id, bytes, false}; }

void test_same_size() {
    // 1 lives [0,2], 2 lives [1,4], 3 lives [3,5]: at most two alive at once, so two buffers; 3
    // takes 1's buffer.
    const MemoryPlan plan = plan_memory(
        {alloc(1, 100), alloc(2, 100), release(1, 100), alloc(3, 100), release(2, 100),
         release(3, 100)},
        1);
    test::require(plan.tensors == 3 && plan.groups.size() == 1, "one group of three tensors");
    test::require(plan.buffers == 2, "two buffers: the most alive at once");
    test::require(plan.intervals[2].buffer == plan.intervals[0].buffer, "3 reuses 1's buffer");
    test::require(plan.peak_bytes == 200 && plan.arena_bytes == 200, "peak and arena 200 bytes");
    test::require(plan.allocated_bytes == 300 && plan.grouped_bytes == 200, "300 without reuse");
}

void test_mixed_sizes() {
    // 300 bytes dies before 100 and 200 are born: per-size groups need 300 + 200 + 100, one arena
    // fits all of them in the 300-byte peak.
    const MemoryPlan plan = plan_memory(
        {alloc(1, 300), release(1, 300), alloc(2, 100), alloc(3, 200), release(2, 100),
         release(3, 200)},
        1);
    test::require(plan.groups.size() == 3 && plan.buffers == 3, "three sizes, a buffer each");
    test::require(plan.grouped_bytes == 600, "size groups cannot share across sizes");
    test::require(plan.peak_bytes == 300 && plan.arena_bytes == 300, "the arena reaches the peak");
}

void test_recording(Device device) {
    // y = y W, 8 times: the old y dies once the new one exists, so two n x n buffers suffice.
    const std::int64_t n = 32;
    const Tensor x = Tensor::full({n, n}, 0.01, DType::F32, device);
    const Tensor w = Tensor::full({n, n}, 0.01, DType::F32, device);
    begin_memory_recording(device);
    {
        Tensor y = x;
        for (int i = 0; i < 8; ++i) {
            y = matmul(y, w);
        }
    }
    const MemoryPlan plan = plan_memory(end_memory_recording());
    std::size_t square = 0;
    for (const MemoryGroup& g : plan.groups) {
        if (g.bytes == static_cast<std::uint64_t>(n * n * 4)) {
            square = g.buffers;
            test::require(g.tensors >= 8, "every product recorded");
        }
    }
    std::cout << "    " << to_string(device) << ": " << plan.tensors << " tensors, " << plan.buffers
              << " buffers, " << square << " for the n x n group\n";
    test::require(square == 2, "a chain needs two n x n buffers");
}

} // namespace

int main() {
    return test::run("memory_plan_test", [] {
        test_same_size();
        test_mixed_sizes();
        for (Device device : list_devices()) {
            test_recording(device);
        }
    });
}

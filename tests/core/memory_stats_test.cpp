// Tests memory_stats and buffer reuse (docs/plan/MEMORY_REUSE.md) on every available device: a freed
// tensor's buffer serves the next tensor of a similar size, the counters follow, and reused memory
// holds the new tensor's values, not the old one's.
#include "mensurflow/mensurflow.hpp"
#include "test_util.hpp"

#include <iostream>
#include <vector>

using namespace mensurflow;

namespace {

void test_reuse(Device device) {
    // 1 MiB: above the CPU cache's 256 KiB threshold, so every backend pools it.
    const std::int64_t n = 256 * 1024;
    synchronize(device);
    reset_memory_stats(device);
    const MemoryStats start = memory_stats(device);
    test::require(start.allocations == 0 && start.reused == 0, "reset zeroes the counts");
    test::require(start.peak_bytes == start.live_bytes, "reset sets the peak to what is live");

    {
        const Tensor first = Tensor::full({n}, 1.0, DType::F32, device);
        (void)first.to_vector<float>(); // let the GPU finish with it
    }
    const MemoryStats after_first = memory_stats(device);
    if (after_first.allocations == 0) {
        std::cout << "    (this backend does not count yet)\n";
        return;
    }
    test::require(after_first.live_bytes == start.live_bytes, "freed bytes leave live_bytes");
    test::require(after_first.peak_bytes >= start.live_bytes + n * 4, "the peak saw the tensor");
    if (after_first.cached_bytes == 0) {
        // The pool is turned off (MENSURFLOW_METAL_CACHE_MB=0, MENSURFLOW_CPU_CACHE_MB=0).
        std::cout << "    (reuse is off)\n";
        return;
    }
    test::require(after_first.cached_bytes >= static_cast<std::uint64_t>(n) * 4,
                  "the freed buffer waits in the pool");

    // A slightly different size of the same class: the freed buffer is handed out again, and it
    // holds the new values.
    std::vector<float> values(static_cast<std::size_t>(n - 7));
    for (std::size_t i = 0; i < values.size(); ++i) {
        values[i] = static_cast<float>(i % 97);
    }
    const Tensor second = Tensor::from_vector(values, {n - 7}, device);
    const MemoryStats after_second = memory_stats(device);
    test::require(after_second.reused > after_first.reused, "the second tensor reuses the buffer");
    test::require(second.to_vector<float>() == values, "reused memory holds the new values");
    test::require(after_second.live_bytes == start.live_bytes + (n - 7) * 4,
                  "live_bytes counts what tensors asked for");
}

} // namespace

int main() {
    return test::run("memory_stats_test", [] {
        for (Device device : list_devices()) {
            std::cout << "  memory on " << to_string(device) << '\n';
            test_reuse(device);
        }
    });
}

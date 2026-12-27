// Tensor-memory counters a backend keeps for mensurflow::memory_stats (docs/plan/MEMORY_REUSE.md).
// Lock-free: buffers are made and freed on any thread.
#pragma once

#include "mensurflow/device.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>

namespace mensurflow::detail {

class MemoryCounters {
  public:
    // A tensor buffer of `bytes` was handed out; `reused` when it came from a pool or cache.
    void acquired(std::size_t bytes, bool reused) {
        allocations_.fetch_add(1, std::memory_order_relaxed);
        if (reused) {
            reused_.fetch_add(1, std::memory_order_relaxed);
        }
        const std::uint64_t live = live_.fetch_add(bytes, std::memory_order_relaxed) + bytes;
        std::uint64_t peak = peak_.load(std::memory_order_relaxed);
        while (live > peak && !peak_.compare_exchange_weak(peak, live, std::memory_order_relaxed)) {
        }
    }

    void released(std::size_t bytes) { live_.fetch_sub(bytes, std::memory_order_relaxed); }

    // Zeroes the counts and sets the peak to what is live now.
    void reset() {
        allocations_ = 0;
        reused_ = 0;
        peak_ = live_.load();
    }

    MemoryStats snapshot(std::uint64_t cached_bytes) const {
        MemoryStats s;
        s.allocations = allocations_.load(std::memory_order_relaxed);
        s.reused = reused_.load(std::memory_order_relaxed);
        s.live_bytes = live_.load(std::memory_order_relaxed);
        s.peak_bytes = peak_.load(std::memory_order_relaxed);
        s.cached_bytes = cached_bytes;
        return s;
    }

  private:
    std::atomic<std::uint64_t> allocations_{0}, reused_{0}, live_{0}, peak_{0};
};

} // namespace mensurflow::detail

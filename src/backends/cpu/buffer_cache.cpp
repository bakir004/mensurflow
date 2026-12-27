// See buffer_cache.hpp.
#include "backends/cpu/buffer_cache.hpp"

#include <algorithm>
#include <cstdlib>
#include <deque>
#include <list>
#include <mutex>
#include <new>
#include <unordered_map>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <unistd.h>
#endif

namespace mensurflow::cpu {

namespace {

constexpr std::size_t alignment = 64; // a cache line, and the widest SIMD loads (AVX-512)

// The size class of a block: rounded up to 1/8 of its highest power of two (at least a 4 KB page),
// so a class wastes at most 12.5% and nearby sizes share a class.
std::size_t size_class(std::size_t bytes) {
    std::size_t top = 1;
    while (top <= bytes / 2) {
        top *= 2;
    }
    const std::size_t step = std::max<std::size_t>(4096, top / 8);
    return (bytes + step - 1) / step * step;
}

std::size_t physical_memory_bytes() {
#if defined(_WIN32)
    MEMORYSTATUSEX status{};
    status.dwLength = sizeof(status);
    if (GlobalMemoryStatusEx(&status) != 0) {
        return static_cast<std::size_t>(status.ullTotalPhys);
    }
    return 0;
#else
    const long pages = sysconf(_SC_PHYS_PAGES);
    const long page = sysconf(_SC_PAGE_SIZE);
    return pages > 0 && page > 0 ? static_cast<std::size_t>(pages) * static_cast<std::size_t>(page)
                                 : 0;
#endif
}

std::size_t default_limit() {
    if (const char* text = std::getenv("MENSURFLOW_CPU_CACHE_MB")) {
        const long long mb = std::atoll(text);
        return mb > 0 ? static_cast<std::size_t>(mb) * 1024 * 1024 : 0;
    }
    std::size_t limit = std::size_t{1} << 30; // 1 GB
    const std::size_t memory = physical_memory_bytes();
    if (memory > 0) {
        limit = std::min(limit, memory / 4);
    }
    return limit;
}

void* system_allocate(std::size_t bytes) {
    return ::operator new(bytes, std::align_val_t{alignment});
}

void system_free(void* data) { ::operator delete(data, std::align_val_t{alignment}); }

struct Block {
    void* data;
    std::size_t bytes; // the size class
};

struct Cache {
    std::mutex mutex;
    std::size_t limit = default_limit();
    std::size_t cached = 0;
    std::int64_t hits = 0;
    std::int64_t misses = 0;
    // Freed blocks, least recently freed first; and per size class, the same blocks in the same
    // order (so the oldest block of the whole cache is also the oldest of its class).
    std::list<Block> by_age;
    std::unordered_map<std::size_t, std::deque<std::list<Block>::iterator>> by_class;

    // Gives the oldest blocks back until at most `target` bytes are cached. Called with the lock held.
    void shrink_to(std::size_t target) {
        while (cached > target && !by_age.empty()) {
            const Block oldest = by_age.front();
            auto& list = by_class[oldest.bytes];
            list.pop_front();
            if (list.empty()) {
                by_class.erase(oldest.bytes);
            }
            by_age.pop_front();
            cached -= oldest.bytes;
            system_free(oldest.data);
        }
    }
};

// Never destroyed: tensors that outlive main's static objects may still free into it.
Cache& cache() {
    static Cache* instance = new Cache();
    return *instance;
}

} // namespace

void* allocate_buffer(std::size_t bytes, bool* reused) {
    if (reused != nullptr) {
        *reused = false;
    }
    if (bytes == 0) {
        return nullptr;
    }
    if (bytes < cache_min_bytes) {
        return system_allocate(bytes);
    }
    const std::size_t rounded = size_class(bytes);
    Cache& c = cache();
    {
        std::lock_guard<std::mutex> lock(c.mutex);
        const auto found = c.by_class.find(rounded);
        if (found != c.by_class.end()) {
            // The most recently freed block of the class: its pages are the likeliest to be in cache.
            const auto it = found->second.back();
            void* const data = it->data;
            found->second.pop_back();
            if (found->second.empty()) {
                c.by_class.erase(found);
            }
            c.by_age.erase(it);
            c.cached -= rounded;
            ++c.hits;
            if (reused != nullptr) {
                *reused = true;
            }
            return data;
        }
        ++c.misses;
    }
    return system_allocate(rounded);
}

void free_buffer(void* data, std::size_t bytes) {
    if (data == nullptr) {
        return;
    }
    if (bytes < cache_min_bytes) {
        system_free(data);
        return;
    }
    const std::size_t rounded = size_class(bytes);
    Cache& c = cache();
    std::lock_guard<std::mutex> lock(c.mutex);
    if (rounded > c.limit) {
        system_free(data);
        return;
    }
    c.shrink_to(c.limit - rounded);
    c.by_age.push_back({data, rounded});
    c.by_class[rounded].push_back(std::prev(c.by_age.end()));
    c.cached += rounded;
}

void set_buffer_cache_limit(std::size_t bytes) {
    Cache& c = cache();
    std::lock_guard<std::mutex> lock(c.mutex);
    c.limit = bytes;
    c.shrink_to(bytes);
}

std::size_t buffer_cache_limit() {
    Cache& c = cache();
    std::lock_guard<std::mutex> lock(c.mutex);
    return c.limit;
}

BufferCacheStats buffer_cache_stats() {
    Cache& c = cache();
    std::lock_guard<std::mutex> lock(c.mutex);
    return {c.cached, c.hits, c.misses};
}

void release_buffer_cache() {
    Cache& c = cache();
    std::lock_guard<std::mutex> lock(c.mutex);
    c.shrink_to(0);
}

} // namespace mensurflow::cpu

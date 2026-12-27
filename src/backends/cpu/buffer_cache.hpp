// Host memory for CPU tensors, with freed large blocks kept for reuse.
//
// Why: a large block (about 1 MB and up) comes fresh from the operating system on every allocation
// and goes back on free, so the first write to each page faults. When a parallel kernel writes a new
// output, all its threads fault at the same time: mf::matmul on 512 x 3072 x 768 ran at 365 GFLOP/s
// on the Ryzen 9 5900X against 1158 for the same kernel into a reused buffer
// (docs/MATMUL_OPTIMIZATION.md sections 33-34). A network allocates tensors of the same few sizes over
// and over, so a freed block of the right size is usually waiting for the next one.
//
// Blocks of at least cache_min_bytes are rounded up to a size class (at most 1/8 larger) and, when
// freed, kept in a list per class instead of going back to the system. Allocation takes the most
// recently freed block of its class. The cache holds at most a limit of bytes; when a freed block
// would exceed it, the least recently freed blocks are given back first. Smaller blocks use the
// normal heap, which already reuses them.
//
// The limit: MENSURFLOW_CPU_CACHE_MB in the environment (0 turns the cache off), otherwise the
// smaller of 1 GB and a quarter of the physical memory. set_buffer_cache_limit changes it at run
// time. Reused memory is not cleared (tensors from Tensor::empty were never cleared either).
#pragma once

#include <cstddef>
#include <cstdint>

namespace mensurflow::cpu {

// Blocks smaller than this always use the heap.
constexpr std::size_t cache_min_bytes = 256 * 1024;

// A block of at least `bytes` bytes, 64-byte aligned; nullptr for 0 bytes. Throws std::bad_alloc.
// *reused (when given) tells whether the block came from the cache.
void* allocate_buffer(std::size_t bytes, bool* reused = nullptr);
// Frees a block from allocate_buffer, given the same `bytes`.
void free_buffer(void* data, std::size_t bytes);

// The cache's limit in bytes (0: off). Lowering it gives blocks back at once.
void set_buffer_cache_limit(std::size_t bytes);
std::size_t buffer_cache_limit();

// Bytes held by the cache now (freed blocks waiting for reuse), and how often an allocation was
// served from it / from the system since the start (for tests and benchmarks).
struct BufferCacheStats {
    std::size_t cached_bytes = 0;
    std::int64_t hits = 0;
    std::int64_t misses = 0;
};
BufferCacheStats buffer_cache_stats();

// Gives every cached block back to the system.
void release_buffer_cache();

} // namespace mensurflow::cpu

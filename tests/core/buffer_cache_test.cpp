// The CPU buffer cache (src/backends/cpu/buffer_cache.hpp): freed large blocks are reused for the
// same size class, small blocks never enter it, the limit is kept (oldest blocks given back first),
// alignment holds, concurrent use is safe, and tensors still compute correctly on reused memory.
#include "backends/cpu/buffer_cache.hpp"
#include "mensurflow/mensurflow.hpp"
#include "test_util.hpp"

#include <atomic>
#include <cstdint>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

namespace cpu = mensurflow::cpu;
namespace mf = mensurflow;

namespace {

bool aligned(const void* p) { return reinterpret_cast<std::uintptr_t>(p) % 64 == 0; }

} // namespace

int main() {
    return test::run("buffer_cache_test", [] {
        const std::size_t original = cpu::buffer_cache_limit();
        cpu::set_buffer_cache_limit(64u << 20);
        cpu::release_buffer_cache();

        // A freed large block is handed out again for the same size, and for a size of its class.
        const std::size_t big = 6u << 20;
        void* a = cpu::allocate_buffer(big);
        test::require(a != nullptr && aligned(a), "a large block is 64-byte aligned");
        std::memset(a, 1, big); // the whole block is usable
        cpu::free_buffer(a, big);
        test::require(cpu::buffer_cache_stats().cached_bytes >= big, "a freed large block is kept");
        const auto before = cpu::buffer_cache_stats();
        void* b = cpu::allocate_buffer(big);
        test::require(b == a, "the same size gets the cached block back");
        test::require(cpu::buffer_cache_stats().hits == before.hits + 1, "counted as a hit");
        test::require(cpu::buffer_cache_stats().cached_bytes + big <= before.cached_bytes + big &&
                          cpu::buffer_cache_stats().cached_bytes == before.cached_bytes - big,
                      "a reused block leaves the cache");
        cpu::free_buffer(b, big);
        void* c = cpu::allocate_buffer(big - 1000); // same size class
        test::require(c == a, "a slightly smaller size in the same class reuses the block");
        std::memset(c, 2, big - 1000);
        cpu::free_buffer(c, big - 1000);

        // Small blocks never enter the cache.
        cpu::release_buffer_cache();
        void* small = cpu::allocate_buffer(1000);
        test::require(small != nullptr && aligned(small), "a small block is 64-byte aligned");
        cpu::free_buffer(small, 1000);
        test::require(cpu::buffer_cache_stats().cached_bytes == 0, "small blocks are not cached");
        test::require(cpu::allocate_buffer(0) == nullptr, "0 bytes gives nullptr");
        cpu::free_buffer(nullptr, 0);

        // The limit: holding more than it gives the oldest blocks back; lowering it shrinks at once.
        cpu::set_buffer_cache_limit(10u << 20);
        std::vector<void*> blocks;
        for (int i = 0; i < 5; ++i) {
            blocks.push_back(cpu::allocate_buffer(4u << 20)); // 5 x 4 MB, only 2 fit in 10 MB
        }
        for (void* p : blocks) {
            cpu::free_buffer(p, 4u << 20);
        }
        test::require(cpu::buffer_cache_stats().cached_bytes <= (10u << 20),
                      "the cache stays within its limit");
        void* newest = cpu::allocate_buffer(4u << 20);
        test::require(newest == blocks.back(), "the most recently freed block is reused first");
        cpu::free_buffer(newest, 4u << 20);
        cpu::set_buffer_cache_limit(1u << 20);
        test::require(cpu::buffer_cache_stats().cached_bytes <= (1u << 20),
                      "lowering the limit gives blocks back");
        cpu::set_buffer_cache_limit(0);
        void* off = cpu::allocate_buffer(big);
        cpu::free_buffer(off, big);
        test::require(cpu::buffer_cache_stats().cached_bytes == 0, "limit 0 turns the cache off");

        // Concurrent allocation and freeing from several threads.
        cpu::set_buffer_cache_limit(64u << 20);
        std::atomic<bool> bad{false};
        std::vector<std::thread> threads;
        for (int t = 0; t < 6; ++t) {
            threads.emplace_back([&, t] {
                for (int i = 0; i < 300; ++i) {
                    const std::size_t bytes = (std::size_t(1) << 20) * (1 + (i + t) % 4);
                    auto* p = static_cast<unsigned char*>(cpu::allocate_buffer(bytes));
                    p[0] = static_cast<unsigned char>(t);
                    p[bytes - 1] = static_cast<unsigned char>(t);
                    std::this_thread::yield();
                    if (p[0] != t || p[bytes - 1] != t || !aligned(p)) {
                        bad = true;
                    }
                    cpu::free_buffer(p, bytes);
                }
            });
        }
        for (auto& th : threads) {
            th.join();
        }
        test::require(!bad, "no block is handed to two threads at once");

        // Tensors on reused memory: a product repeated into recycled outputs stays correct.
        const mf::Tensor x = mf::uniform({300, 400}, -1, 1, 3);
        const mf::Tensor y = mf::uniform({400, 500}, -1, 1, 4);
        const std::vector<float> first = mf::matmul(x, y, mf::Execution::CPU).to_vector<float>();
        for (int i = 0; i < 5; ++i) {
            const std::vector<float> again = mf::matmul(x, y, mf::Execution::CPU).to_vector<float>();
            test::require(again == first, "the same product on reused output memory, call " +
                                              std::to_string(i));
        }
        test::require(cpu::buffer_cache_stats().hits > 0, "tensor outputs are served from the cache");

        cpu::release_buffer_cache();
        cpu::set_buffer_cache_limit(original);
    });
}

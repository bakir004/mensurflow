#include "backends/cpu/ops/random/random.hpp"

#include "backends/cpu/ops/random/philox.hpp"
#include "backends/cpu/parallel.hpp"
#include "backends/cpu/threads.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace mensurflow::cpu {

namespace {

// Generate each Philox block once. The first/last blocks may be partial, so nonmultiples
// of four and offsets in the middle of a block produce the same stream as a larger call.
template <typename Write>
void random_blocks(std::int64_t n, std::uint64_t seed, std::uint64_t offset, Write write) {
    if (n == 0) {
        return;
    }
    const auto skip = offset % 4;
    const auto count = static_cast<std::uint64_t>(n);
    const auto blocks = static_cast<std::int64_t>(count / 4 + (count % 4 + skip + 3) / 4);
    MENSURFLOW_PARALLEL_FOR(if (n > parallel_threshold))
    for (std::int64_t b = 0; b < blocks; ++b) {
        const auto words = philox_block(seed, offset / 4 + static_cast<std::uint64_t>(b));
        for (std::uint64_t lane = 0; lane < 4; ++lane) {
            const auto position = static_cast<std::uint64_t>(b) * 4 + lane;
            if (position >= skip && position - skip < count) {
                write(words, lane, static_cast<std::int64_t>(position - skip));
            }
        }
    }
}

inline double unit(std::uint32_t word) { return static_cast<double>(word) * 0x1p-32; }

void fill(float* out, std::int64_t n, float value) {
    MENSURFLOW_PARALLEL_FOR(if (n > parallel_work_threshold))
    for (std::int64_t i = 0; i < n; ++i) {
        out[i] = value;
    }
}

} // namespace

void uniform_f32(float* out, std::int64_t n, float low, float high, std::uint64_t seed,
                 std::uint64_t offset) {
    if (low == high) {
        fill(out, n, low);
        return;
    }
    const double width = static_cast<double>(high) - low;
    const float last = std::nextafter(high, low);
    random_blocks(n, seed, offset,
                  [=](const PhiloxCounter& words, std::uint64_t lane, std::int64_t i) {
                      // An exactly representable 24-bit fraction in [0,1). Double scaling
                      // avoids overflow when finite F32 endpoints straddle the full range.
                      const double u = static_cast<double>(words[lane] >> 8) * 0x1p-24;
                      const float value = static_cast<float>(static_cast<double>(low) + width * u);
                      out[i] = std::min(last, std::max(low, value));
                  });
}

void normal_f32(float* out, std::int64_t n, float mean, float stddev, std::uint64_t seed,
                std::uint64_t offset) {
    if (stddev == 0.0f) {
        fill(out, n, mean);
        return;
    }
    if (n == 0) {
        return;
    }
    const auto skip = offset % 4;
    const auto count = static_cast<std::uint64_t>(n);
    const auto blocks = static_cast<std::int64_t>(count / 4 + (count % 4 + skip + 3) / 4);
    MENSURFLOW_PARALLEL_FOR(if (n > parallel_threshold))
    for (std::int64_t b = 0; b < blocks; ++b) {
        const auto words = philox_block(seed, offset / 4 + static_cast<std::uint64_t>(b));
        for (std::uint64_t pair = 0; pair < 2; ++pair) {
            // Midpoints exclude zero and one; log never sees zero. One pair of uniforms
            // yields both the cosine and sine outputs of the Box-Muller transform.
            const double u1 = (static_cast<double>(words[2 * pair]) + 0.5) * 0x1p-32;
            const double u2 = (static_cast<double>(words[2 * pair + 1]) + 0.5) * 0x1p-32;
            const double radius = std::sqrt(-2.0 * std::log(u1));
            const double angle = 6.283185307179586476925286766559 * u2;
            const double z[2] = {radius * std::cos(angle), radius * std::sin(angle)};
            for (std::uint64_t lane = 0; lane < 2; ++lane) {
                const auto position = static_cast<std::uint64_t>(b) * 4 + 2 * pair + lane;
                if (position >= skip && position - skip < count) {
                    out[position - skip] =
                        static_cast<float>(static_cast<double>(mean) + stddev * z[lane]);
                }
            }
        }
    }
}

void bernoulli_f32(float* out, std::int64_t n, float probability, std::uint64_t seed,
                   std::uint64_t offset) {
    if (probability == 0.0f || probability == 1.0f) {
        fill(out, n, probability == 0.0f ? 0.0f : 1.0f);
        return;
    }
    random_blocks(n, seed, offset,
                  [=](const PhiloxCounter& words, std::uint64_t lane, std::int64_t i) {
                      out[i] = unit(words[lane]) < probability ? 1.0f : 0.0f;
                  });
}

void dropout_f32(const float* x, float* out, std::uint8_t* mask, std::int64_t n, float probability,
                 bool training, std::uint64_t seed, std::uint64_t offset) {
    if (!training || probability == 0.0f || probability == 1.0f) {
        const bool keep = !training || probability == 0.0f;
        MENSURFLOW_PARALLEL_FOR(if (n > parallel_work_threshold))
        for (std::int64_t i = 0; i < n; ++i) {
            mask[i] = static_cast<std::uint8_t>(keep);
            out[i] = keep ? x[i] : 0.0f;
        }
        return;
    }
    const float scale = 1.0f / (1.0f - probability);
    random_blocks(n, seed, offset,
                  [=](const PhiloxCounter& words, std::uint64_t lane, std::int64_t i) {
                      const bool keep = unit(words[lane]) >= probability;
                      mask[i] = static_cast<std::uint8_t>(keep);
                      out[i] = keep ? x[i] * scale : 0.0f;
                  });
}

namespace {

// Sort keys: the top 64 - index_bits bits of index i's Philox key, then i itself in the low bits.
void permutation_keys(bool parallel, std::uint64_t* keys, std::int64_t n, std::uint64_t seed,
                      int index_bits) {
    const std::uint64_t low = (std::uint64_t{1} << index_bits) - 1;
    auto body = [&](std::int64_t begin, std::int64_t end) {
        for (std::int64_t block = begin; block < end; ++block) {
            const auto words = philox_block(seed, static_cast<std::uint64_t>(block));
            for (std::int64_t half = 0; half < 2; ++half) {
                const std::int64_t i = 2 * block + half;
                if (i < n) {
                    const std::uint64_t key =
                        std::uint64_t{words[static_cast<std::size_t>(2 * half)]} << 32 |
                        words[static_cast<std::size_t>(2 * half + 1)];
                    keys[i] = (key & ~low) | static_cast<std::uint64_t>(i);
                }
            }
        }
    };
    const std::int64_t blocks = (n + 1) / 2;
    if (parallel) {
        parallel_for(blocks, parallel_threshold / 2, body);
    } else {
        body(0, blocks);
    }
}

// Sorts distinct keys (each holds its index in the low bits). A stable counting pass on the top 8
// bits first splits them into 256 buckets: contiguous blocks of the array count their digits and
// move their keys in parallel. Then every bucket is sorted on its own, by a counting pass on the
// next bits with about one slot per key (the keys are uniform, so the slots hold about one key
// each) and an insertion sort that only has to reorder keys sharing a slot. A bucket of a 16M-key
// sort is 512 KB, so the second step runs in a core's cache, and the buckets are what the threads
// share. Distinct keys have one sorted order, so the split cannot change the result.
void bucket_sort(bool parallel, std::vector<std::uint64_t>& keys) {
    constexpr int top_bits = 8;
    constexpr std::int64_t buckets = std::int64_t{1} << top_bits;
    const auto n = static_cast<std::int64_t>(keys.size());
    const std::int64_t blocks =
        parallel ? std::clamp<std::int64_t>(n / (1 << 16), 1, max_threads()) : 1;
    auto bound = [n, blocks](std::int64_t b) { return n * b / blocks; };
    auto for_each = [parallel](std::int64_t count, auto&& body) {
        if (parallel && count > 1) {
            parallel_for(count, 1, [&](std::int64_t i0, std::int64_t i1) {
                for (std::int64_t i = i0; i < i1; ++i) {
                    body(i);
                }
            });
        } else {
            for (std::int64_t i = 0; i < count; ++i) {
                body(i);
            }
        }
    };

    // Step 1: the top 8 bits, into `other`.
    std::vector<std::uint64_t> other(keys.size());
    std::vector<std::int64_t> position(static_cast<std::size_t>(blocks * buckets));
    const std::uint64_t* in = keys.data();
    for_each(blocks, [&](std::int64_t b) {
        std::int64_t* count = position.data() + b * buckets;
        std::fill(count, count + buckets, std::int64_t{0});
        for (std::int64_t i = bound(b); i < bound(b + 1); ++i) {
            ++count[in[i] >> (64 - top_bits)];
        }
    });
    std::vector<std::int64_t> bucket_start(static_cast<std::size_t>(buckets) + 1);
    std::int64_t next = 0;
    for (std::int64_t d = 0; d < buckets; ++d) {
        bucket_start[static_cast<std::size_t>(d)] = next;
        for (std::int64_t b = 0; b < blocks; ++b) {
            const std::int64_t c = position[static_cast<std::size_t>(b * buckets + d)];
            position[static_cast<std::size_t>(b * buckets + d)] = next;
            next += c;
        }
    }
    bucket_start[static_cast<std::size_t>(buckets)] = n;
    std::uint64_t* moved = other.data();
    for_each(blocks, [&](std::int64_t b) {
        std::int64_t* at = position.data() + b * buckets;
        for (std::int64_t i = bound(b); i < bound(b + 1); ++i) {
            moved[at[in[i] >> (64 - top_bits)]++] = in[i];
        }
    });

    // Step 2: each bucket from `other` back into `keys`, sorted.
    std::uint64_t* sorted = keys.data();
    for_each(buckets, [&](std::int64_t d) {
        const std::int64_t first = bucket_start[static_cast<std::size_t>(d)];
        const std::int64_t size = bucket_start[static_cast<std::size_t>(d) + 1] - first;
        const std::uint64_t* from = moved + first;
        std::uint64_t* to = sorted + first;
        int slot_bits = 0;
        while (slot_bits < 64 - top_bits - 1 && (std::int64_t{1} << slot_bits) < size) {
            ++slot_bits;
        }
        const int shift = 64 - top_bits - slot_bits;
        const std::uint64_t mask = (std::uint64_t{1} << slot_bits) - 1;
        std::vector<std::int64_t> slot(static_cast<std::size_t>(mask) + 2, 0);
        for (std::int64_t i = 0; i < size; ++i) {
            ++slot[static_cast<std::size_t>((from[i] >> shift) & mask) + 1];
        }
        for (std::size_t k = 1; k < slot.size(); ++k) {
            slot[k] += slot[k - 1];
        }
        for (std::int64_t i = 0; i < size; ++i) {
            to[slot[static_cast<std::size_t>((from[i] >> shift) & mask)]++] = from[i];
        }
        // Only keys within one slot can be out of order: an insertion sort is linear here.
        for (std::int64_t i = 1; i < size; ++i) {
            const std::uint64_t key = to[i];
            std::int64_t j = i;
            for (; j > 0 && to[j - 1] > key; --j) {
                to[j] = to[j - 1];
            }
            to[j] = key;
        }
    });
}

void randperm(bool parallel, std::int64_t* out, std::int64_t n, std::uint64_t seed) {
    if (n <= 0) {
        return;
    }
    int index_bits = 1;
    while (index_bits < 63 && (std::int64_t{1} << index_bits) < n) {
        ++index_bits;
    }
    std::vector<std::uint64_t> keys(static_cast<std::size_t>(n));
    permutation_keys(parallel, keys.data(), n, seed, index_bits);
    bucket_sort(parallel, keys);
    const std::uint64_t low = (std::uint64_t{1} << index_bits) - 1;
    auto body = [&](std::int64_t begin, std::int64_t end) {
        for (std::int64_t i = begin; i < end; ++i) {
            out[i] = static_cast<std::int64_t>(keys[static_cast<std::size_t>(i)] & low);
        }
    };
    if (parallel) {
        parallel_for(n, parallel_threshold, body);
    } else {
        body(0, n);
    }
}

} // namespace

void randperm_i64_sequential(std::int64_t* out, std::int64_t n, std::uint64_t seed) {
    randperm(false, out, n, seed);
}

void randperm_i64_parallel(std::int64_t* out, std::int64_t n, std::uint64_t seed) {
    randperm(true, out, n, seed);
}

void dropout_backward_f32(const float* gradient, const std::uint8_t* mask, float* out,
                          std::int64_t n, float probability, bool training) {
    const float scale = training && probability < 1.0f ? 1.0f / (1.0f - probability) : 1.0f;
    MENSURFLOW_PARALLEL_FOR(if (n > parallel_work_threshold))
    for (std::int64_t i = 0; i < n; ++i) {
        if (!training || probability == 0.0f) {
            out[i] = gradient[i];
        } else {
            out[i] = probability < 1.0f && mask[i] != 0 ? gradient[i] * scale : 0.0f;
        }
    }
}

} // namespace mensurflow::cpu

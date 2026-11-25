#include "backends/cpu/ops/reduction/sort.hpp"

#include "backends/cpu/parallel.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <vector>

namespace mensurflow::cpu {

namespace {

// Lines at least this long are radix-sorted; shorter ones use std::sort on (key << 32 | position),
// which is unique per element and so gives the stable order too.
constexpr std::int64_t radix_min_width = 2048;
// A line at least this long, when there are too few lines to keep the threads busy, is sorted by
// the parallel radix sort over chunks of this many elements.
constexpr std::int64_t radix_chunk = std::int64_t{1} << 16;

// The unsigned key whose order is the ascending float order with NaN last and -0 == +0.
inline std::uint32_t ascending_key(float value) {
    std::uint32_t bits;
    std::memcpy(&bits, &value, sizeof bits);
    if ((bits & 0x7fffffffu) > 0x7f800000u) {
        return 0xffffffffu; // NaN: after +inf
    }
    if ((bits & 0x7fffffffu) == 0) {
        bits = 0; // -0 sorts as +0
    }
    return (bits & 0x80000000u) != 0 ? ~bits : (bits | 0x80000000u);
}

inline std::uint32_t sort_key(float value, bool descending) {
    const std::uint32_t key = ascending_key(value);
    return descending ? ~key : key;
}

// Each element is one 64-bit word: the key in the high 32 bits, the position in the low 32. The
// radix sort orders the words by their high half in three passes of 11, 11 and 10 bits; LSD radix
// passes are stable, so equal keys stay in position order.
constexpr int digit_shift[3] = {32, 43, 54};
constexpr std::uint64_t digit_mask = 0x7ff;
constexpr int buckets = 2048;

inline std::uint32_t digit(std::uint64_t word, int pass) {
    return static_cast<std::uint32_t>((word >> digit_shift[pass]) & digit_mask);
}

// Scratch for one line: the words and a second buffer for the radix passes.
struct LineBuffers {
    std::vector<std::uint64_t> packed, other;
    void reserve(std::int64_t n) {
        const auto size = static_cast<std::size_t>(n);
        if (packed.size() < size) {
            packed.resize(size);
        }
        if (other.size() < size) {
            other.resize(size);
        }
    }
};

using Histogram = std::array<std::int64_t, buckets>;

// Turns counts into exclusive offsets; returns false when every word has the same digit (the
// pass would not move anything).
bool offsets(Histogram& h, std::int64_t n) {
    std::int64_t offset = 0;
    for (std::int64_t& c : h) {
        if (c == n) {
            return false;
        }
        const std::int64_t start = offset;
        offset += c;
        c = start;
    }
    return true;
}

// Sorts packed[0 .. n) on one thread; the result ends in b.packed.
void radix_sort(LineBuffers& b, std::int64_t n) {
    std::vector<Histogram> count(3);
    for (Histogram& h : count) {
        h.fill(0);
    }
    std::uint64_t* src = b.packed.data();
    std::uint64_t* dst = b.other.data();
    for (std::int64_t i = 0; i < n; ++i) {
        const std::uint64_t w = src[i];
        ++count[0][digit(w, 0)];
        ++count[1][digit(w, 1)];
        ++count[2][digit(w, 2)];
    }
    for (int pass = 0; pass < 3; ++pass) {
        Histogram& h = count[static_cast<std::size_t>(pass)];
        if (!offsets(h, n)) {
            continue;
        }
        for (std::int64_t i = 0; i < n; ++i) {
            const std::uint64_t w = src[i];
            dst[h[digit(w, pass)]++] = w;
        }
        std::swap(src, dst);
    }
    if (src != b.packed.data()) {
        std::memcpy(b.packed.data(), src, static_cast<std::size_t>(n) * sizeof(std::uint64_t));
    }
}

// The same sort with every pass split into fixed chunks of radix_chunk words: per-chunk digit
// counts, then each chunk scatters to its own offsets (digit-major, chunk-minor), which keeps the
// sort stable. The result does not depend on the thread count.
void radix_sort_parallel(LineBuffers& b, std::int64_t n) {
    const std::int64_t chunks = (n + radix_chunk - 1) / radix_chunk;
    std::vector<Histogram> count(static_cast<std::size_t>(chunks * 3));
    std::uint64_t* src = b.packed.data();
    std::uint64_t* dst = b.other.data();
    parallel_for(chunks, 1, [&](std::int64_t c0, std::int64_t c1) {
        for (std::int64_t c = c0; c < c1; ++c) {
            Histogram* h = count.data() + c * 3;
            h[0].fill(0);
            h[1].fill(0);
            h[2].fill(0);
            const std::int64_t end = std::min(n, (c + 1) * radix_chunk);
            for (std::int64_t i = c * radix_chunk; i < end; ++i) {
                const std::uint64_t w = src[i];
                ++h[0][digit(w, 0)];
                ++h[1][digit(w, 1)];
                ++h[2][digit(w, 2)];
            }
        }
    });
    for (int pass = 0; pass < 3; ++pass) {
        // Offsets digit-major, chunk-minor. A pass where one digit holds every word is skipped.
        // Counts were taken on the input order; a digit's total does not depend on the order, but
        // the per-chunk counts do, so later passes recount their chunks.
        if (pass > 0) {
            parallel_for(chunks, 1, [&](std::int64_t c0, std::int64_t c1) {
                for (std::int64_t c = c0; c < c1; ++c) {
                    Histogram& h = count[static_cast<std::size_t>(c * 3 + pass)];
                    h.fill(0);
                    const std::int64_t end = std::min(n, (c + 1) * radix_chunk);
                    for (std::int64_t i = c * radix_chunk; i < end; ++i) {
                        ++h[digit(src[i], pass)];
                    }
                }
            });
        }
        std::int64_t offset = 0;
        bool moves = true;
        for (int dg = 0; dg < buckets && moves; ++dg) {
            std::int64_t total = 0;
            for (std::int64_t c = 0; c < chunks; ++c) {
                total += count[static_cast<std::size_t>(c * 3 + pass)][static_cast<std::size_t>(dg)];
            }
            moves = total != n;
        }
        if (!moves) {
            continue;
        }
        for (int dg = 0; dg < buckets; ++dg) {
            for (std::int64_t c = 0; c < chunks; ++c) {
                std::int64_t& slot =
                    count[static_cast<std::size_t>(c * 3 + pass)][static_cast<std::size_t>(dg)];
                const std::int64_t start = offset;
                offset += slot;
                slot = start;
            }
        }
        parallel_for(chunks, 1, [&](std::int64_t c0, std::int64_t c1) {
            for (std::int64_t c = c0; c < c1; ++c) {
                Histogram& h = count[static_cast<std::size_t>(c * 3 + pass)];
                const std::int64_t end = std::min(n, (c + 1) * radix_chunk);
                for (std::int64_t i = c * radix_chunk; i < end; ++i) {
                    const std::uint64_t w = src[i];
                    dst[h[digit(w, pass)]++] = w;
                }
            }
        });
        std::swap(src, dst);
    }
    if (src != b.packed.data()) {
        std::memcpy(b.packed.data(), src, static_cast<std::size_t>(n) * sizeof(std::uint64_t));
    }
}

// Sorts line (o, i) and writes its values and indices. parallel_line: use the parallel radix sort.
void sort_line(const float* x, float* values, std::int64_t* indices, const AxisDims& d,
               std::int64_t o, std::int64_t i, bool descending, LineBuffers& b,
               bool parallel_line) {
    const std::int64_t n = d.width;
    const float* line = x + o * d.width * d.inner + i;
    const std::int64_t stride = d.inner;
    auto write = [&](std::int64_t r, std::uint32_t p) {
        const std::int64_t at = o * d.width * d.inner + r * stride + i;
        if (values != nullptr) {
            values[at] = line[static_cast<std::int64_t>(p) * stride];
        }
        if (indices != nullptr) {
            indices[at] = static_cast<std::int64_t>(p);
        }
    };
    b.reserve(n);
    auto& packed = b.packed;
    for (std::int64_t r = 0; r < n; ++r) {
        packed[static_cast<std::size_t>(r)] =
            (static_cast<std::uint64_t>(sort_key(line[r * stride], descending)) << 32) |
            static_cast<std::uint64_t>(r);
    }
    auto position = [&](std::int64_t r) {
        return static_cast<std::uint32_t>(packed[static_cast<std::size_t>(r)]);
    };
    if (n < radix_min_width) {
        if (n <= 32) {
            for (std::int64_t a = 1; a < n; ++a) {
                const std::uint64_t v = packed[static_cast<std::size_t>(a)];
                std::int64_t c = a;
                for (; c > 0 && packed[static_cast<std::size_t>(c - 1)] > v; --c) {
                    packed[static_cast<std::size_t>(c)] = packed[static_cast<std::size_t>(c - 1)];
                }
                packed[static_cast<std::size_t>(c)] = v;
            }
        } else {
            std::sort(packed.begin(), packed.begin() + n);
        }
        for (std::int64_t r = 0; r < n; ++r) {
            write(r, position(r));
        }
        return;
    }
    if (parallel_line) {
        radix_sort_parallel(b, n);
        parallel_for(n, radix_chunk, [&](std::int64_t r0, std::int64_t r1) {
            for (std::int64_t r = r0; r < r1; ++r) {
                write(r, position(r));
            }
        });
    } else {
        radix_sort(b, n);
        for (std::int64_t r = 0; r < n; ++r) {
            write(r, position(r));
        }
    }
}

void sort_lines(const float* x, float* values, std::int64_t* indices, const AxisDims& d,
                bool descending, std::int64_t begin, std::int64_t end) {
    LineBuffers buffers;
    for (std::int64_t line = begin; line < end; ++line) {
        sort_line(x, values, indices, d, line / d.inner, line % d.inner, descending, buffers,
                  false);
    }
}

void scatter_lines(const float* grad, const std::int64_t* indices, float* grad_x,
                   const AxisDims& d, std::int64_t begin, std::int64_t end) {
    for (std::int64_t line = begin; line < end; ++line) {
        const std::int64_t o = line / d.inner;
        const std::int64_t i = line % d.inner;
        const std::int64_t base = o * d.width * d.inner + i;
        for (std::int64_t r = 0; r < d.width; ++r) {
            const std::int64_t at = base + r * d.inner;
            grad_x[base + indices[at] * d.inner] = grad[at];
        }
    }
}

} // namespace

void sort_f32_sequential(const float* x, float* values, std::int64_t* indices, AxisDims d,
                         bool descending) {
    if (d.width == 0) {
        return;
    }
    sort_lines(x, values, indices, d, descending, 0, d.outer * d.inner);
}

void sort_f32_parallel(const float* x, float* values, std::int64_t* indices, AxisDims d,
                       bool descending) {
    if (d.width == 0) {
        return;
    }
    const std::int64_t lines = d.outer * d.inner;
    if (lines < max_threads() && d.width >= 2 * radix_chunk) {
        LineBuffers buffers;
        for (std::int64_t line = 0; line < lines; ++line) {
            sort_line(x, values, indices, d, line / d.inner, line % d.inner, descending, buffers,
                      true);
        }
        return;
    }
    const std::int64_t grain = std::max<std::int64_t>(1, (std::int64_t{1} << 14) / d.width);
    parallel_for(lines, grain, [&](std::int64_t b, std::int64_t e) {
        sort_lines(x, values, indices, d, descending, b, e);
    });
}

void sort_backward_f32_sequential(const float* grad, const std::int64_t* indices, float* grad_x,
                                  AxisDims d) {
    scatter_lines(grad, indices, grad_x, d, 0, d.outer * d.inner);
}

void sort_backward_f32_parallel(const float* grad, const std::int64_t* indices, float* grad_x,
                                AxisDims d) {
    const std::int64_t grain =
        std::max<std::int64_t>(1, (std::int64_t{1} << 15) / std::max<std::int64_t>(d.width, 1));
    parallel_for(d.outer * d.inner, grain, [&](std::int64_t b, std::int64_t e) {
        scatter_lines(grad, indices, grad_x, d, b, e);
    });
}

} // namespace mensurflow::cpu

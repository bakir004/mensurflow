// Sorting lines of a tensor and binary search, on the CPU: one line per thread.
#include "backends/cpu/backend.hpp"
#include "backends/cpu/loop.hpp"
#include "tensor/tensor.hpp"

#include <algorithm>
#include <numeric>

namespace mensurflow {

// a before b ascending, NaN largest.
template <class T>
static bool ascending(T a, T b) {
    return a < b || (a == a && b != b);
}

void cpu_sort(const Tensor& values, const Tensor& indices, const Tensor& x, int axis, bool descending, const Kernel& how) {
    const Tensor packed = host_contiguous(x);
    int64_t outer = 1, size = x.shape[size_t(axis)], inner = 1;
    for (int d = 0; d < rank(x); ++d) {
        if (d != axis) {
            (d < axis ? outer : inner) *= x.shape[size_t(d)];
        }
    }
    with_dtype(x.dtype, [&](auto zero) {
        using T = decltype(zero);
        const T* in = data<const T>(packed);
        T* v = data<T>(values);
        int64_t* ix = data<int64_t>(indices);
        const bool down = descending;
        const int threads = outer * inner > 1 ? threads_for(how, numel(x), 65536) : 1; // a thread per line
#pragma omp parallel for num_threads(threads) schedule(static) if (threads > 1)
        for (int64_t line = 0; line < outer * inner; ++line) {
            const int64_t base = (line / inner) * size * inner + line % inner;
            std::vector<int64_t> order(static_cast<size_t>(size));
            std::iota(order.begin(), order.end(), 0);
            const auto at = [&](int64_t j) { return in[base + j * inner]; };
            std::stable_sort(order.begin(), order.end(), [&at, down](int64_t a, int64_t b) {
                return down ? ascending(at(b), at(a)) : ascending(at(a), at(b));
            });
            for (int64_t j = 0; j < size; ++j) {
                v[base + j * inner] = at(order[size_t(j)]);
                ix[base + j * inner] = order[size_t(j)];
            }
        }
    });
}

void cpu_search(const Tensor& out, const Tensor& sorted, const Tensor& values, bool right, const Kernel& how) {
    const Tensor seq = host_contiguous(sorted), val = host_contiguous(values);
    const int64_t m = sorted.shape.back(), count = numel(values);
    const int64_t per_row = rank(sorted) == 1 ? count : values.shape.back(); // values per sequence
    with_dtype(sorted.dtype, [&](auto zero) {
        using T = decltype(zero);
        const T* s = data<const T>(seq);
        const T* v = data<const T>(val);
        int64_t* o = data<int64_t>(out);
        const int threads = threads_for(how, count, 65536);
#pragma omp parallel for num_threads(threads) schedule(static) if (threads > 1)
        for (int64_t i = 0; i < count; ++i) {
            const T* row = s + (rank(sorted) == 1 ? 0 : (i / per_row) * m);
            const auto less = [](T a, T b) { return ascending(a, b); };
            o[i] = (right ? std::upper_bound(row, row + m, v[i], less) : std::lower_bound(row, row + m, v[i], less)) - row;
        }
    });
}

} // namespace mensurflow

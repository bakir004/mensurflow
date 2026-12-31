// Moving elements by index on the CPU: four primitives the indexing controllers build on. Inputs are packed
// host tensors and offsets are element offsets the controller has checked, so nothing here can fail.
// Scatters run in order on one thread: when indices repeat, the result must not depend on the threads.
#include "backends/cpu/backend.hpp"
#include "backends/cpu/loop.hpp"
#include "tensor/tensor.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <numeric>

namespace mensurflow {

template <class T>
static T combine(ScatterMode mode, T a, T b) {
    switch (mode) {
    case ScatterMode::sum:
    case ScatterMode::mean:
        return T(a + b);
    case ScatterMode::prod:
        return T(a * b);
    case ScatterMode::amax:
        return (b > a || b != b) && a == a ? b : a;
    case ScatterMode::amin:
        return (b < a || b != b) && a == a ? b : a;
    case ScatterMode::assign:
        break;
    }
    return b;
}

void cpu_scatter(const Tensor& out, int axis, const std::vector<int64_t>& index, const Shape& index_shape, const Tensor& src,
                 ScatterMode mode, bool include_self) {
    const Tensor values = host_contiguous(src);
    const Strides out_strides = contiguous_strides(out.shape), src_strides = contiguous_strides(src.shape);
    const int64_t count = numel(index_shape);
    with_dtype(out.dtype, [&](auto zero) {
        using T = decltype(zero);
        T* o = data<T>(out);
        const T* s = data<const T>(values);
        std::vector<int64_t> hits(mode == ScatterMode::mean || !include_self ? size_t(numel(out)) : 0, 0);
        for (int64_t i = 0; i < count; ++i) {
            int64_t rest = i, to = 0, from = 0;
            for (int d = int(index_shape.size()) - 1; d >= 0; --d) {
                const int64_t at = rest % index_shape[size_t(d)];
                rest /= index_shape[size_t(d)];
                to += (d == axis ? index[size_t(i)] : at) * out_strides[size_t(d)];
                from += at * src_strides[size_t(d)];
            }
            const bool first = !hits.empty() && hits[size_t(to)]++ == 0;
            o[to] = mode == ScatterMode::assign || (first && !include_self) ? s[from] : combine(mode, o[to], s[from]);
        }
        if (mode == ScatterMode::mean) { // the sum over x's own value (if included) and every value sent
            for (size_t e = 0; e < hits.size(); ++e) {
                const int64_t n = hits[e] + (include_self ? 1 : 0);
                if (hits[e] > 0) {
                    o[e] = std::is_floating_point_v<T> ? T(double(o[e]) / double(n)) : T(int64_t(o[e]) / n);
                }
            }
        }
    });
}

void cpu_take(const Tensor& out, const Tensor& x, const std::vector<int64_t>& offsets, int64_t inner, const Kernel& how) {
    const Tensor packed = host_contiguous(x);
    with_dtype(x.dtype, [&](auto zero) {
        using T = decltype(zero);
        const T* in = data<const T>(packed);
        T* o = data<T>(out);
        const int64_t rows = int64_t(offsets.size());
        const int threads = threads_for(how, rows * inner, int64_t(1) << 16);
#pragma omp parallel for num_threads(threads) schedule(static) if (threads > 1)
        for (int64_t r = 0; r < rows; ++r) {
            std::copy(in + offsets[size_t(r)], in + offsets[size_t(r)] + inner, o + r * inner);
        }
    });
}

void cpu_put(const Tensor& out, const std::vector<int64_t>& offsets, const Tensor& values, int64_t inner, bool accumulate,
             const Kernel&) { // in order: rows may repeat, so it runs on one thread
    const Tensor packed = host_contiguous(values);
    with_dtype(out.dtype, [&](auto zero) {
        using T = decltype(zero);
        const T* v = data<const T>(packed);
        T* o = data<T>(out);
        for (size_t r = 0; r < offsets.size(); ++r) {
            for (int64_t j = 0; j < inner; ++j) {
                T& target = o[offsets[r] + j];
                target = accumulate ? T(target + v[int64_t(r) * inner + j]) : v[int64_t(r) * inner + j];
            }
        }
    });
}

void cpu_unique(const Tensor& x, Tensor& values, Tensor& inverse, Tensor& counts) {
    const Tensor packed = host_contiguous(x);
    const int64_t n = numel(x);
    with_dtype(x.dtype, [&](auto zero) {
        using T = decltype(zero);
        const T* in = data<const T>(packed);
        std::vector<int64_t> order(static_cast<size_t>(n));
        std::iota(order.begin(), order.end(), 0);
        // NaN last and each NaN its own value, as in PyTorch's sorted unique.
        const auto less = [&](int64_t a, int64_t b) { return in[a] < in[b] || (in[a] == in[a] && in[b] != in[b]); };
        std::stable_sort(order.begin(), order.end(), less);
        std::vector<T> distinct;
        std::vector<int64_t> how_many, where(static_cast<size_t>(n));
        for (int64_t i = 0; i < n; ++i) {
            const T v = in[order[size_t(i)]];
            if (distinct.empty() || !(distinct.back() == v)) {
                distinct.push_back(v);
                how_many.push_back(0);
            }
            ++how_many.back();
            where[size_t(order[size_t(i)])] = int64_t(distinct.size()) - 1;
        }
        values = empty({int64_t(distinct.size())}, x.dtype);
        std::copy(distinct.begin(), distinct.end(), data<T>(values));
        inverse = empty(x.shape, DType::i64);
        std::copy(where.begin(), where.end(), data<int64_t>(inverse));
        counts = empty({int64_t(how_many.size())}, DType::i64);
        std::copy(how_many.begin(), how_many.end(), data<int64_t>(counts));
    });
}

} // namespace mensurflow

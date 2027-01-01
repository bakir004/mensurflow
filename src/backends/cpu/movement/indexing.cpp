// The movement ops that read index tensors, on the CPU. Each reads a contiguous copy of x (a view is
// packed first), checks every index before the parallel loop (an exception must not leave an OpenMP
// region), and writes the contiguous `out` the controller made.
#include "backends/cpu/backend.hpp"
#include "backends/cpu/loop.hpp"
#include "tensor/tensor.hpp"

#include <stdexcept>
#include <string>

namespace mensurflow {

static const int64_t per_thread = int64_t(1) << 15;

// The indices as int64, negative ones counted from the end of an axis of `size`; throws for one out of range.
static std::vector<int64_t> checked_indices(const char* op, const Tensor& indices, int64_t size) {
    std::vector<int64_t> values = to_ints(indices);
    for (int64_t& v : values) {
        if (v < -size || v >= size) {
            throw std::invalid_argument(std::string("mensurflow: ") + op + ": index " + std::to_string(v) +
                                        " is out of range for an axis of size " + std::to_string(size));
        }
        v = v < 0 ? v + size : v;
    }
    return values;
}

// The sizes before axis, at it, and after it (outer, middle, inner) of a contiguous shape.
struct AxisSplit {
    int64_t outer = 1, size = 1, inner = 1;
};
static AxisSplit split_at(const Shape& shape, int axis) {
    AxisSplit s;
    for (int d = 0; d < int(shape.size()); ++d) {
        (d < axis ? s.outer : d == axis ? s.size : s.inner) *= shape[size_t(d)];
    }
    return s;
}

void cpu_triangle(const Tensor& out, const Tensor& x, int64_t diagonal, bool upper, const Kernel& how) {
    const Tensor packed = host_contiguous(x);
    const int64_t rows = x.shape[x.shape.size() - 2], cols = x.shape.back(), count = numel(x);
    const int threads = threads_for(how, count, per_thread);
    with_dtype(x.dtype, [&](auto zero) {
        using T = decltype(zero);
        const T* in = data<const T>(packed);
        T* o = data<T>(out);
        const int team = threads; // a local: MSVC's OpenMP does not see a lambda's captures in clauses
#pragma omp parallel for num_threads(team) schedule(static)
        for (int64_t i = 0; i < count; ++i) {
            const int64_t col = i % cols, row = (i / cols) % rows;
            const bool keep = upper ? col >= row + diagonal : col <= row + diagonal;
            o[i] = keep ? in[i] : T(0);
        }
    });
}

void cpu_gather(const Tensor& out, const Tensor& x, const Tensor& indices, int axis, const Kernel& how) {
    const Tensor packed = host_contiguous(x);
    const std::vector<int64_t> index = checked_indices("gather", indices, x.shape[size_t(axis)]);
    const Strides from = contiguous_strides(x.shape);
    const Shape& shape = out.shape;
    const int64_t count = numel(out);
    const int threads = threads_for(how, count, per_thread);
    with_dtype(x.dtype, [&](auto zero) {
        using T = decltype(zero);
        const T* in = data<const T>(packed);
        T* o = data<T>(out);
        const int team = threads; // a local: MSVC's OpenMP does not see a lambda's captures in clauses
#pragma omp parallel for num_threads(team) schedule(static)
        for (int64_t i = 0; i < count; ++i) {
            int64_t rest = i, at = 0;
            for (int d = int(shape.size()) - 1; d >= 0; --d) {
                const int64_t coordinate = rest % shape[size_t(d)];
                rest /= shape[size_t(d)];
                at += (d == axis ? index[size_t(i)] : coordinate) * from[size_t(d)];
            }
            o[i] = in[at];
        }
    });
}

void cpu_index_select(const Tensor& out, const Tensor& x, const Tensor& indices, int axis, const Kernel& how) {
    const Tensor packed = host_contiguous(x);
    const std::vector<int64_t> index = checked_indices("index_select", indices, x.shape[size_t(axis)]);
    const AxisSplit in_split = split_at(x.shape, axis);
    const int64_t picks = int64_t(index.size()), rows = in_split.outer * picks;
    const int threads = threads_for(how, numel(out), per_thread);
    with_dtype(x.dtype, [&](auto zero) {
        using T = decltype(zero);
        const T* in = data<const T>(packed);
        T* o = data<T>(out);
        // One row is the `inner` elements of one picked slice; rows are copied whole.
        const int team = threads; // a local: MSVC's OpenMP does not see a lambda's captures in clauses
#pragma omp parallel for num_threads(team) schedule(static)
        for (int64_t r = 0; r < rows; ++r) {
            const int64_t outer = r / picks, pick = r % picks;
            const T* source = in + (outer * in_split.size + index[size_t(pick)]) * in_split.inner;
            T* target = o + r * in_split.inner;
            for (int64_t j = 0; j < in_split.inner; ++j) {
                target[j] = source[j];
            }
        }
    });
}

void cpu_reverse_sequence(const Tensor& out, const Tensor& x, const Tensor& lengths, int seq_axis, int batch_axis,
                          const Kernel& how) {
    const Tensor packed = host_contiguous(x);
    const int64_t steps = x.shape[size_t(seq_axis)];
    const std::vector<int64_t> length = to_ints(lengths);
    for (int64_t l : length) {
        if (l < 0 || l > steps) {
            throw std::invalid_argument("mensurflow: reverse_sequence: length " + std::to_string(l) +
                                        " is outside [0, " + std::to_string(steps) + "]");
        }
    }
    const Strides strides = contiguous_strides(x.shape);
    const Shape& shape = x.shape;
    const int64_t count = numel(x);
    const int threads = threads_for(how, count, per_thread);
    with_dtype(x.dtype, [&](auto zero) {
        using T = decltype(zero);
        const T* in = data<const T>(packed);
        T* o = data<T>(out);
        const int team = threads; // a local: MSVC's OpenMP does not see a lambda's captures in clauses
#pragma omp parallel for num_threads(team) schedule(static)
        for (int64_t i = 0; i < count; ++i) {
            const int64_t t = (i / strides[size_t(seq_axis)]) % shape[size_t(seq_axis)];
            const int64_t b = (i / strides[size_t(batch_axis)]) % shape[size_t(batch_axis)];
            const int64_t l = length[size_t(b)];
            o[i] = t < l ? in[i + (l - 1 - 2 * t) * strides[size_t(seq_axis)]] : in[i];
        }
    });
}

} // namespace mensurflow

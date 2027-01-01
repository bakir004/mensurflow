// The reductions and scans on the CPU: one reducer per op, run by reduce_all (loop.hpp) over every output,
// in parallel over outputs or over chunks of one long run. Floats accumulate in double; integer sums and
// products in uint64_t, so overflow wraps as in PyTorch instead of being undefined.
#include "backends/cpu/backend.hpp"
#include "backends/cpu/loop.hpp"
#include "tensor/tensor.hpp"

#include <cmath>
#include <limits>

namespace mensurflow {

namespace {

template <class T>
using Wide = std::conditional_t<std::is_floating_point_v<T>, double, uint64_t>;
template <class T>
using SumOut = std::conditional_t<std::is_floating_point_v<T>, float, int64_t>;

template <class T>
struct Sum {
    using Acc = Wide<T>;
    using Out = SumOut<T>;
    static constexpr bool sum_like = true;
    double scale = 1;
    Acc init() const { return 0; }
    Acc term(T v) const { return Acc(v); }
    void add(Acc& a, T v, int64_t) const { a += term(v); }
    void merge(Acc& a, const Acc& b) const { a += b; }
    Out finish(const Acc& a) const {
        if constexpr (std::is_floating_point_v<T>) {
            return Out(a * scale);
        } else {
            return Out(a);
        }
    }
};

template <class T>
struct SumSquares : Sum<T> {
    using Acc = typename Sum<T>::Acc;
    Acc term(T v) const { return Acc(v) * Acc(v); }
    void add(Acc& a, T v, int64_t) const { a += term(v); }
};

template <class T>
struct SumAbs : Sum<T> {
    using Acc = typename Sum<T>::Acc;
    Acc term(T v) const { return Acc(v) < 0 ? -Acc(v) : Acc(v); }
    void add(Acc& a, T v, int64_t) const { a += term(v); }
};

template <class T>
struct Prod {
    using Acc = Wide<T>;
    using Out = SumOut<T>;
    static constexpr bool sum_like = false;
    Acc init() const { return 1; }
    void add(Acc& a, T v, int64_t) const { a *= Acc(v); }
    void merge(Acc& a, const Acc& b) const { a *= b; }
    Out finish(const Acc& a) const { return Out(a); }
};

// NaN wins: once the accumulator is NaN nothing replaces it, and a NaN replaces anything.
template <class T, bool Largest>
struct Extreme {
    using Acc = T;
    using Out = T;
    static constexpr bool sum_like = false;
    Acc init() const {
        if constexpr (std::is_floating_point_v<T>) {
            return Largest ? -std::numeric_limits<T>::infinity() : std::numeric_limits<T>::infinity();
        } else {
            return Largest ? std::numeric_limits<T>::lowest() : std::numeric_limits<T>::max();
        }
    }
    void add(Acc& a, T v, int64_t) const {
        if ((Largest ? v > a : v < a) || v != v) {
            a = a != a ? a : v;
        }
    }
    void merge(Acc& a, const Acc& b) const { add(a, b, 0); }
    Out finish(const Acc& a) const { return a; }
};

// The first index of the largest (smallest) value; the first NaN beats everything.
template <class T, bool Largest>
struct Arg {
    struct Acc {
        T value;
        int64_t index;
    };
    using Out = int64_t;
    static constexpr bool sum_like = false;
    static bool better(T v, T best) { return best == best && ((Largest ? v > best : v < best) || v != v); }
    Acc init() const { return {T(0), -1}; }
    void add(Acc& a, T v, int64_t index) const {
        if (a.index < 0 || better(v, a.value)) {
            a = {v, index};
        }
    }
    void merge(Acc& a, const Acc& b) const {
        if (b.index >= 0 && (a.index < 0 || better(b.value, a.value))) {
            a = b;
        }
    }
    Out finish(const Acc& a) const { return a.index; }
};

template <class T, bool Every>
struct Logical {
    using Acc = bool;
    using Out = uint8_t;
    static constexpr bool sum_like = false;
    Acc init() const { return Every; }
    void add(Acc& a, T v, int64_t) const { a = Every ? (a && v != T(0)) : (a || v != T(0)); }
    void merge(Acc& a, const Acc& b) const { a = Every ? (a && b) : (a || b); }
    Out finish(const Acc& a) const { return a; }
};

} // namespace

static const int64_t per_thread = int64_t(1) << 15;

void cpu_reduce(ReduceOp op, const Tensor& out, const Tensor& x, const std::vector<int>& axes, double scale,
                const Kernel& how) {
    const ReduceLoop loop = reduce_loop(x, axes, out);
    const int threads = threads_for(how, numel(x), per_thread);
    const bool simd = simd_for(how);
    with_dtype(x.dtype, [&](auto zero) {
        using T = decltype(zero);
        const auto run = [&](const auto& r) {
            using R = std::decay_t<decltype(r)>;
            reduce_all<R, T>(loop, threads, simd, r, data<typename R::Out>(out));
        };
        switch (op) {
        case ReduceOp::sum:
            return run(Sum<T>{scale});
        case ReduceOp::sum_squares:
            return run(SumSquares<T>{{scale}});
        case ReduceOp::sum_abs:
            return run(SumAbs<T>{{scale}});
        case ReduceOp::prod:
            return run(Prod<T>{});
        case ReduceOp::max:
            return run(Extreme<T, true>{});
        case ReduceOp::min:
            return run(Extreme<T, false>{});
        case ReduceOp::argmax:
            return run(Arg<T, true>{});
        case ReduceOp::argmin:
            return run(Arg<T, false>{});
        case ReduceOp::any:
            return run(Logical<T, false>{});
        case ReduceOp::all:
            return run(Logical<T, true>{});
        }
    });
}

void cpu_scan(bool product, const Tensor& out, const Tensor& x, int axis, bool reverse, const Kernel& how) {
    const Tensor packed = host_contiguous(x);
    int64_t outer = 1, size = x.shape[size_t(axis)], inner = 1;
    for (int d = 0; d < rank(x); ++d) {
        if (d != axis) {
            (d < axis ? outer : inner) *= x.shape[size_t(d)];
        }
    }
    const int threads = threads_for(how, numel(x), per_thread);
    with_dtype(x.dtype, [&](auto zero) {
        using T = decltype(zero);
        using Out = SumOut<T>;
        const T* in = data<const T>(packed);
        Out* o = data<Out>(out);
        // One line per (outer, inner) pair: its elements are `inner` apart.
        const int team = threads; // a local: MSVC's OpenMP does not see a lambda's captures in clauses
#pragma omp parallel for num_threads(team) schedule(static)
        for (int64_t line = 0; line < outer * inner; ++line) {
            const int64_t base = (line / inner) * size * inner + line % inner;
            Wide<T> acc = product ? 1 : 0;
            for (int64_t s = 0; s < size; ++s) {
                const int64_t at = base + (reverse ? size - 1 - s : s) * inner;
                acc = product ? acc * Wide<T>(in[at]) : acc + Wide<T>(in[at]);
                o[at] = Out(acc);
            }
        }
    });
}

} // namespace mensurflow

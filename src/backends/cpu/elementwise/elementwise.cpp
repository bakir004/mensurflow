// The elementwise ops on the CPU: every line of table.def becomes a lambda run by the map loop
// (backends/cpu/loop.hpp) for each dtype its kind allows.
#include "backends/cpu/backend.hpp"
#include "backends/cpu/elementwise/prelude.hpp"
#include "backends/cpu/loop.hpp"

#include <cmath>
#include <limits>

namespace mensurflow {

using namespace cpu_prelude;

namespace {

// One map per dtype the kind allows; the kind is a template parameter, so an expression is compiled only
// for its own dtypes (~x for integers only). The controller has checked the dtypes and made `out`.
// fill writes `a` without reading x: as a map that ignores its input it crashed MSVC's optimizer, and
// `if constexpr` in a template never instantiates the discarded map.
template <UnaryOp Op, OpKind Kind, class F>
void run_unary(const Tensor& out, const Tensor& x, int threads, bool simd, F f) {
    const auto same = [&](auto zero) {
        using T = decltype(zero);
        cpu_map<T, T>(out, threads, simd, f, x);
    };
    if constexpr (Op == UnaryOp::fill) {
        with_dtype(x.dtype, [&](auto zero) { cpu_fill(out, threads, f(zero)); });
    } else if constexpr (Kind == OpKind::F) {
        same(float{});
    } else if constexpr (Kind == OpKind::FP) {
        cpu_map<uint8_t, float>(out, threads, simd, f, x);
    } else if constexpr (Kind == OpKind::N) {
        x.dtype == DType::i32 ? same(int32_t{}) : x.dtype == DType::i64 ? same(int64_t{}) : same(float{});
    } else if constexpr (Kind == OpKind::I) {
        x.dtype == DType::i32 ? same(int32_t{}) : same(int64_t{});
    } else if constexpr (Kind == OpKind::A) {
        with_dtype(x.dtype, same);
    } else {
        with_dtype(x.dtype, [&](auto zero) {
            using T = decltype(zero);
            cpu_map<uint8_t, T>(out, threads, simd, f, x);
        });
    }
}

template <OpKind Kind, class F>
void run_binary(const Tensor& out, const Tensor& x, const Tensor& y, int threads, bool simd, F f) {
    const auto same = [&](auto zero) {
        using T = decltype(zero);
        cpu_map<T, T, T>(out, threads, simd, f, x, y);
    };
    if constexpr (Kind == OpKind::F) {
        same(float{});
    } else if constexpr (Kind == OpKind::FP) {
        cpu_map<uint8_t, float, float>(out, threads, simd, f, x, y);
    } else if constexpr (Kind == OpKind::N) {
        x.dtype == DType::i32 ? same(int32_t{}) : x.dtype == DType::i64 ? same(int64_t{}) : same(float{});
    } else if constexpr (Kind == OpKind::I) {
        x.dtype == DType::i32 ? same(int32_t{}) : same(int64_t{});
    } else if constexpr (Kind == OpKind::A) {
        with_dtype(x.dtype, same);
    } else {
        with_dtype(x.dtype, [&](auto zero) {
            using T = decltype(zero);
            cpu_map<uint8_t, T, T>(out, threads, simd, f, x, y);
        });
    }
}

// Elementwise work is cheap per element: a thread pays for itself from about 32 K elements.
constexpr int64_t per_thread = int64_t(1) << 15;

} // namespace

void cpu_unary(UnaryOp op, const Tensor& out, const Tensor& x, float a, float b, const Kernel& how) {
    const int threads = threads_for(how, numel(out), per_thread);
    const bool simd = simd_for(how);
    (void)a;
    (void)b;
    switch (op) {
#define MF_UNARY(code, name, kind, expression)                                                               \
    case UnaryOp::name:                                                                                      \
        return run_unary<UnaryOp::name, OpKind::kind>(out, x, threads, simd, [=](auto x) {                \
            using T [[maybe_unused]] = decltype(x);                                                          \
            return expression;                                                                               \
        });
#include "ops/elementwise/table.def"
    }
}

void cpu_binary(BinaryOp op, const Tensor& out, const Tensor& x, const Tensor& y, float a, float b, const Kernel& how) {
    const int threads = threads_for(how, numel(out), per_thread);
    const bool simd = simd_for(how);
    (void)a;
    (void)b;
    switch (op) {
#define MF_BINARY(code, name, kind, expression)                                                              \
    case BinaryOp::name:                                                                                     \
        return run_binary<OpKind::kind>(out, x, y, threads, simd, [=](auto x, auto y) {                    \
            using T [[maybe_unused]] = decltype(x);                                                          \
            return expression;                                                                               \
        });
#include "ops/elementwise/table.def"
    }
}

void cpu_where(const Tensor& out, const Tensor& condition, const Tensor& x, const Tensor& y, const Kernel& how) {
    const int threads = threads_for(how, numel(out), per_thread);
    with_dtype(x.dtype, [&](auto zero) {
        using T = decltype(zero);
        cpu_map<T, uint8_t, T, T>(out, threads, simd_for(how), [](uint8_t c, T a, T b) { return c != 0 ? a : b; },
                                  condition, x, y);
    });
}

// One value converted to `To`: to bool, nonzero; float to integer, truncated toward zero, with NaN,
// infinity and out-of-range values giving the integer's minimum (as the old library and x86's cvttss2si).
template <class To, class From>
static To convert(From v) {
    if constexpr (std::is_same_v<To, uint8_t>) {
        return v != From(0) ? 1 : 0;
    } else if constexpr (std::is_floating_point_v<From> && !std::is_floating_point_v<To>) {
        constexpr double low = double(std::numeric_limits<To>::min());
        constexpr double high = -low; // 2^31 or 2^63: the first value that does not fit
        return v >= From(low) && double(v) < high ? To(v) : std::numeric_limits<To>::min();
    } else {
        return To(v);
    }
}

void cpu_cast(const Tensor& out, const Tensor& x, const Kernel& how) {
    const int threads = threads_for(how, numel(out), per_thread);
    with_dtype(x.dtype, [&](auto from) {
        using From = decltype(from);
        with_dtype(out.dtype, [&](auto to) {
            using To = decltype(to);
            cpu_map<To, From>(out, threads, simd_for(how), [](From v) { return convert<To>(v); }, x);
        });
    });
}

} // namespace mensurflow

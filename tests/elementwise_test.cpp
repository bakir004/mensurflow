// The elementwise ops against a double-precision reference, on the CPU in its four modes and on every GPU
// that runs them: every f32 op of the table, broadcasting, strided views, the integer and bool paths,
// cast, and the argument errors. Through the public header only.
#include <mensurflow.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace mf = mensurflow;

static int failures = 0;

#define CHECK(condition)                                                                           \
    do {                                                                                           \
        if (!(condition)) {                                                                        \
            std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #condition);     \
            ++failures;                                                                            \
        }                                                                                          \
    } while (0)

template <class F>
static bool throws(F f) {
    try {
        f();
    } catch (const std::invalid_argument&) {
        return true;
    }
    return false;
}

// Values in [low, high), deterministic.
static uint32_t rng_state = 12345;
static std::vector<float> values(int64_t n, float low, float high) {
    std::vector<float> v(static_cast<size_t>(n));
    for (float& x : v) {
        rng_state ^= rng_state << 13;
        rng_state ^= rng_state >> 17;
        rng_state ^= rng_state << 5;
        x = low + (high - low) * float(rng_state >> 8) / 16777216.0f;
    }
    return v;
}

// Relative error with a floor, so values near zero are compared absolutely. NaN matches NaN.
static bool close(double got, double want, double tolerance) {
    if (std::isnan(want) || std::isnan(got)) {
        return std::isnan(want) && std::isnan(got);
    }
    if (std::isinf(want)) {
        return got == want;
    }
    return std::fabs(got - want) <= tolerance * std::max(1.0, std::fabs(want));
}

struct UnaryCase {
    const char* name;
    std::function<mf::Tensor(const mf::Tensor&, mf::Kernel)> op;
    std::function<double(double)> reference;
    float low, high; // the inputs' range
};

static double sigmoid_ref(double x) { return 1 / (1 + std::exp(-x)); }
static double softplus_ref(double x) { return x > 20 ? x : std::log1p(std::exp(x)); }

static const std::vector<UnaryCase>& unary_cases() {
    static const std::vector<UnaryCase> cases = {
        {"neg", [](auto& x, auto h) { return mf::neg(x, h); }, [](double x) { return -x; }, -3, 3},
        {"abs", [](auto& x, auto h) { return mf::abs(x, h); }, [](double x) { return std::fabs(x); }, -3, 3},
        {"sign", [](auto& x, auto h) { return mf::sign(x, h); }, [](double x) { return double((x > 0) - (x < 0)); }, -3, 3},
        {"square", [](auto& x, auto h) { return mf::square(x, h); }, [](double x) { return x * x; }, -3, 3},
        {"copy", [](auto& x, auto h) { return mf::copy(x, h); }, [](double x) { return x; }, -3, 3},
        {"clamp", [](auto& x, auto h) { return mf::clamp(x, -0.5f, 1.5f, h); }, [](double x) { return std::min(1.5, std::max(-0.5, x)); }, -3, 3},
        {"reciprocal", [](auto& x, auto h) { return mf::reciprocal(x, h); }, [](double x) { return 1 / x; }, 0.1f, 3},
        {"sqrt", [](auto& x, auto h) { return mf::sqrt(x, h); }, [](double x) { return std::sqrt(x); }, 0, 9},
        {"rsqrt", [](auto& x, auto h) { return mf::rsqrt(x, h); }, [](double x) { return 1 / std::sqrt(x); }, 0.1f, 9},
        {"exp", [](auto& x, auto h) { return mf::exp(x, h); }, [](double x) { return std::exp(x); }, -10, 10},
        {"expm1", [](auto& x, auto h) { return mf::expm1(x, h); }, [](double x) { return std::expm1(x); }, -1e-3f, 1e-3f},
        {"log", [](auto& x, auto h) { return mf::log(x, h); }, [](double x) { return std::log(x); }, 0.01f, 100},
        {"log1p", [](auto& x, auto h) { return mf::log1p(x, h); }, [](double x) { return std::log1p(x); }, -1e-3f, 1e-3f},
        {"log2", [](auto& x, auto h) { return mf::log2(x, h); }, [](double x) { return std::log2(x); }, 0.01f, 100},
        {"log10", [](auto& x, auto h) { return mf::log10(x, h); }, [](double x) { return std::log10(x); }, 0.01f, 100},
        {"sin", [](auto& x, auto h) { return mf::sin(x, h); }, [](double x) { return std::sin(x); }, -6, 6},
        {"cos", [](auto& x, auto h) { return mf::cos(x, h); }, [](double x) { return std::cos(x); }, -6, 6},
        {"tan", [](auto& x, auto h) { return mf::tan(x, h); }, [](double x) { return std::tan(x); }, -1.2f, 1.2f},
        {"asin", [](auto& x, auto h) { return mf::asin(x, h); }, [](double x) { return std::asin(x); }, -0.99f, 0.99f},
        {"acos", [](auto& x, auto h) { return mf::acos(x, h); }, [](double x) { return std::acos(x); }, -0.99f, 0.99f},
        {"atan", [](auto& x, auto h) { return mf::atan(x, h); }, [](double x) { return std::atan(x); }, -5, 5},
        {"sinh", [](auto& x, auto h) { return mf::sinh(x, h); }, [](double x) { return std::sinh(x); }, -5, 5},
        {"cosh", [](auto& x, auto h) { return mf::cosh(x, h); }, [](double x) { return std::cosh(x); }, -5, 5},
        {"tanh", [](auto& x, auto h) { return mf::tanh(x, h); }, [](double x) { return std::tanh(x); }, -12, 12},
        {"asinh", [](auto& x, auto h) { return mf::asinh(x, h); }, [](double x) { return std::asinh(x); }, -5, 5},
        {"acosh", [](auto& x, auto h) { return mf::acosh(x, h); }, [](double x) { return std::acosh(x); }, 1.01f, 9},
        {"atanh", [](auto& x, auto h) { return mf::atanh(x, h); }, [](double x) { return std::atanh(x); }, -0.9f, 0.9f},
        {"erf", [](auto& x, auto h) { return mf::erf(x, h); }, [](double x) { return std::erf(x); }, -3, 3},
        {"floor", [](auto& x, auto h) { return mf::floor(x, h); }, [](double x) { return std::floor(x); }, -9, 9},
        {"ceil", [](auto& x, auto h) { return mf::ceil(x, h); }, [](double x) { return std::ceil(x); }, -9, 9},
        {"trunc", [](auto& x, auto h) { return mf::trunc(x, h); }, [](double x) { return std::trunc(x); }, -9, 9},
        {"round", [](auto& x, auto h) { return mf::round(x, h); }, [](double x) { return std::nearbyint(x); }, -9, 9},
        {"relu", [](auto& x, auto h) { return mf::relu(x, h); }, [](double x) { return x < 0 ? 0 : x; }, -3, 3},
        {"relu6", [](auto& x, auto h) { return mf::relu6(x, h); }, [](double x) { return std::min(6.0, std::max(0.0, x)); }, -9, 9},
        {"sigmoid", [](auto& x, auto h) { return mf::sigmoid(x, h); }, sigmoid_ref, -20, 20},
        {"leaky_relu", [](auto& x, auto h) { return mf::leaky_relu(x, 0.1f, h); }, [](double x) { return x > 0 ? x : 0.1 * x; }, -3, 3},
        {"elu", [](auto& x, auto h) { return mf::elu(x, 1.5f, h); }, [](double x) { return x > 0 ? x : 1.5 * std::expm1(x); }, -3, 3},
        {"selu", [](auto& x, auto h) { return mf::selu(x, h); },
         [](double x) { return 1.0507009873554805 * (x > 0 ? x : 1.6732632423543772 * std::expm1(x)); }, -3, 3},
        {"celu", [](auto& x, auto h) { return mf::celu(x, 2.0f, h); }, [](double x) { return x > 0 ? x : 2 * std::expm1(x / 2); }, -3, 3},
        {"gelu", [](auto& x, auto h) { return mf::gelu(x, false, h); }, [](double x) { return 0.5 * x * (1 + std::erf(x / std::sqrt(2.0))); }, -5, 5},
        {"gelu_tanh", [](auto& x, auto h) { return mf::gelu(x, true, h); },
         [](double x) { return 0.5 * x * (1 + std::tanh(std::sqrt(2 / 3.14159265358979323846) * (x + 0.044715 * x * x * x))); }, -5, 5},
        {"silu", [](auto& x, auto h) { return mf::silu(x, h); }, [](double x) { return x * sigmoid_ref(x); }, -9, 9},
        {"mish", [](auto& x, auto h) { return mf::mish(x, h); }, [](double x) { return x * std::tanh(softplus_ref(x)); }, -9, 9},
        {"softplus", [](auto& x, auto h) { return mf::softplus(x, 1.0f, 20.0f, h); }, softplus_ref, -9, 30},
        {"softsign", [](auto& x, auto h) { return mf::softsign(x, h); }, [](double x) { return x / (1 + std::fabs(x)); }, -9, 9},
        {"hardsigmoid", [](auto& x, auto h) { return mf::hardsigmoid(x, h); }, [](double x) { return std::min(1.0, std::max(0.0, x / 6 + 0.5)); }, -5, 5},
        {"hardswish", [](auto& x, auto h) { return mf::hardswish(x, h); }, [](double x) { return x * std::min(1.0, std::max(0.0, x / 6 + 0.5)); }, -5, 5},
        {"hardtanh", [](auto& x, auto h) { return mf::hardtanh(x, -1, 2, h); }, [](double x) { return std::min(2.0, std::max(-1.0, x)); }, -3, 3},
        {"hardshrink", [](auto& x, auto h) { return mf::hardshrink(x, 0.5f, h); }, [](double x) { return std::fabs(x) > 0.5 ? x : 0; }, -3, 3},
        {"softshrink", [](auto& x, auto h) { return mf::softshrink(x, 0.5f, h); }, [](double x) { return x > 0.5 ? x - 0.5 : x < -0.5 ? x + 0.5 : 0; }, -3, 3},
        {"thresholded_relu", [](auto& x, auto h) { return mf::thresholded_relu(x, 1.0f, h); }, [](double x) { return x > 1 ? x : 0; }, -3, 3},
        {"squared_relu", [](auto& x, auto h) { return mf::squared_relu(x, h); }, [](double x) { return x > 0 ? x * x : 0; }, -3, 3},
    };
    return cases;
}

struct BinaryCase {
    const char* name;
    std::function<mf::Tensor(const mf::Tensor&, const mf::Tensor&, mf::Kernel)> op;
    std::function<double(double, double)> reference;
    float low, high;
};

static const std::vector<BinaryCase>& binary_cases() {
    static const std::vector<BinaryCase> cases = {
        {"add", [](auto& a, auto& b, auto h) { return mf::add(a, b, h); }, [](double a, double b) { return a + b; }, -3, 3},
        {"sub", [](auto& a, auto& b, auto h) { return mf::sub(a, b, h); }, [](double a, double b) { return a - b; }, -3, 3},
        {"mul", [](auto& a, auto& b, auto h) { return mf::mul(a, b, h); }, [](double a, double b) { return a * b; }, -3, 3},
        {"div", [](auto& a, auto& b, auto h) { return mf::div(a, b, h); }, [](double a, double b) { return a / b; }, 0.5f, 3},
        {"maximum", [](auto& a, auto& b, auto h) { return mf::maximum(a, b, h); }, [](double a, double b) { return std::max(a, b); }, -3, 3},
        {"minimum", [](auto& a, auto& b, auto h) { return mf::minimum(a, b, h); }, [](double a, double b) { return std::min(a, b); }, -3, 3},
        {"remainder", [](auto& a, auto& b, auto h) { return mf::remainder(a, b, h); },
         [](double a, double b) { double r = std::fmod(a, b); return r != 0 && ((r < 0) != (b < 0)) ? r + b : r; }, 0.5f, 7},
        {"fmod", [](auto& a, auto& b, auto h) { return mf::fmod(a, b, h); }, [](double a, double b) { return std::fmod(a, b); }, 0.5f, 7},
        {"floor_div", [](auto& a, auto& b, auto h) { return mf::floor_div(a, b, h); }, [](double a, double b) { return std::floor(a / b); }, 0.5f, 7},
        {"pow", [](auto& a, auto& b, auto h) { return mf::pow(a, b, h); }, [](double a, double b) { return std::pow(a, b); }, 0.1f, 3},
        {"atan2", [](auto& a, auto& b, auto h) { return mf::atan2(a, b, h); }, [](double a, double b) { return std::atan2(a, b); }, -3, 3},
        {"axpy", [](auto& a, auto& b, auto h) { return mf::axpy(2.5f, a, b, h); }, [](double a, double b) { return 2.5 * a + b; }, -3, 3},
    };
    return cases;
}

// Every f32 op on `device` against the reference, on a [37, 61] input (not a multiple of any block size)
// and on its transpose (a strided view); binary ops also with b broadcast as a row and as a 0-d scalar.
static void check_f32_ops(mf::Device device, mf::Kernel how, const char* mode) {
    const mf::Shape shape = {37, 61};
    for (const UnaryCase& c : unary_cases()) {
        const std::vector<float> v = values(37 * 61, c.low, c.high);
        const mf::Tensor x = mf::to(mf::tensor(v, shape), device);
        for (const bool view : {false, true}) {
            const mf::Tensor in = view ? mf::transpose(x, 0, 1) : x;
            const std::vector<float> got = mf::to_vector(c.op(in, how));
            int bad = 0;
            for (int64_t i = 0; i < 37 * 61; ++i) {
                // Element i of the result is element (r, c) of `in`: the transpose reads x[c][r].
                const int64_t r = i / in.shape[1], col = i % in.shape[1];
                const float input = view ? v[size_t(col * 61 + r)] : v[size_t(i)];
                bad += !close(got[size_t(i)], c.reference(input), 2e-5) ? 1 : 0;
            }
            if (bad > 0) {
                std::fprintf(stderr, "%s %s%s on %s: %d of %d wrong\n", c.name, view ? "(view) " : "", mode,
                             mf::name(device).c_str(), bad, 37 * 61);
                ++failures;
            }
        }
    }
    for (const BinaryCase& c : binary_cases()) {
        const std::vector<float> va = values(37 * 61, c.low, c.high), vb = values(37 * 61, c.low, c.high);
        const mf::Tensor a = mf::to(mf::tensor(va, shape), device);
        const mf::Tensor b = mf::to(mf::tensor(vb, shape), device);
        const mf::Tensor row = mf::to(mf::tensor(std::vector<float>(vb.begin(), vb.begin() + 61), {61}), device);
        const mf::Tensor one = mf::to(mf::scalar(vb[0]), device);
        struct Variant {
            const char* name;
            const mf::Tensor& b;
            std::function<float(int64_t)> b_at;
        };
        const Variant variants[] = {
            {"", b, [&](int64_t i) { return vb[size_t(i)]; }},
            {"(row) ", row, [&](int64_t i) { return vb[size_t(i % 61)]; }},
            {"(scalar) ", one, [&](int64_t) { return vb[0]; }},
        };
        for (const Variant& w : variants) {
            const std::vector<float> got = mf::to_vector(c.op(a, w.b, how));
            int bad = 0;
            for (int64_t i = 0; i < 37 * 61; ++i) {
                bad += !close(got[size_t(i)], c.reference(va[size_t(i)], w.b_at(i)), 2e-5) ? 1 : 0;
            }
            if (bad > 0) {
                std::fprintf(stderr, "%s %s%s on %s: %d of %d wrong\n", c.name, w.name, mode, mf::name(device).c_str(),
                             bad, 37 * 61);
                ++failures;
            }
        }
    }
}

// Edge values the table handles on purpose.
static void check_special_values(mf::Device device) {
    const float inf = std::numeric_limits<float>::infinity(), nan = std::numeric_limits<float>::quiet_NaN();
    const mf::Tensor x = mf::to(mf::tensor({-inf, inf, nan, -0.0f, 0.0f}, {5}), device);
    const std::vector<float> s = mf::to_vector(mf::sigmoid(x));
    CHECK(s[0] == 0 && s[1] == 1 && std::isnan(s[2]));
    const std::vector<float> g = mf::to_vector(mf::gelu(x));
    CHECK(g[0] == 0 && std::signbit(g[0]) && g[1] == inf && std::isnan(g[2]));
    const std::vector<float> si = mf::to_vector(mf::silu(x));
    CHECK(si[0] == 0 && si[1] == inf);
    const std::vector<float> r = mf::to_vector(mf::relu(x));
    CHECK(r[0] == 0 && r[1] == inf && std::isnan(r[2]));
    const std::vector<float> m = mf::to_vector(mf::maximum(x, mf::to(mf::scalar(1), device)));
    CHECK(m[0] == 1 && m[1] == inf && std::isnan(m[2]));
    const std::vector<float> sg = mf::to_vector(mf::sign(x));
    CHECK(sg[0] == -1 && sg[1] == 1 && std::isnan(sg[2]) && std::signbit(sg[3]));
    const std::vector<float> rd = mf::to_vector(mf::round(mf::to(mf::tensor({0.5f, 1.5f, 2.5f, -0.5f}, {4}), device)));
    CHECK(rd[0] == 0 && rd[1] == 2 && rd[2] == 2 && rd[3] == 0);
    const std::vector<float> p = mf::to_vector(
        mf::pow(mf::to(mf::tensor({-2, -2, 0, 2}, {4}), device), mf::to(mf::tensor({2, 3, 0, 0.5f}, {4}), device)));
    CHECK(p[0] == 4 && p[1] == -8 && p[2] == 1 && close(p[3], std::sqrt(2.0), 1e-6));
}

static void check_integers_and_logic() {
    const mf::Tensor a = mf::int_tensor({7, -7, 7, -7, 5, 0}, {6});
    const mf::Tensor b = mf::int_tensor({2, 2, -2, -2, 0, 3}, {6});
    CHECK(mf::to_ints(mf::div(a, b)) == (std::vector<int64_t>{3, -3, -3, 3, 0, 0}));
    CHECK(mf::to_ints(mf::floor_div(a, b)) == (std::vector<int64_t>{3, -4, -4, 3, 0, 0}));
    CHECK(mf::to_ints(mf::remainder(a, b)) == (std::vector<int64_t>{1, 1, -1, -1, 0, 0}));
    CHECK(mf::to_ints(mf::fmod(a, b)) == (std::vector<int64_t>{1, -1, 1, -1, 0, 0}));
    CHECK(mf::to_ints(mf::abs(a)) == (std::vector<int64_t>{7, 7, 7, 7, 5, 0}));
    CHECK(mf::add(a, b).dtype == mf::DType::i64);
    const mf::Tensor i32 = mf::int_tensor({1, -8, 3}, {3}, mf::DType::i32);
    CHECK(mf::to_ints(mf::shift_left(i32, mf::int_tensor({4, 1, 40}, {3}, mf::DType::i32))) == (std::vector<int64_t>{16, -16, 0}));
    CHECK(mf::to_ints(mf::shift_right(i32, mf::int_tensor({1, 2, 40}, {3}, mf::DType::i32))) == (std::vector<int64_t>{0, -2, 0}));
    CHECK(mf::to_ints(mf::bitwise_and(i32, mf::int_tensor({3, 3, 3}, {3}, mf::DType::i32))) == (std::vector<int64_t>{1, 0, 3}));
    CHECK(mf::to_ints(mf::bitwise_not(i32)) == (std::vector<int64_t>{-2, 7, -4}));

    const mf::Tensor x = mf::tensor({1, 2, std::nanf(""), 4}, {4}), y = mf::tensor({1, 3, std::nanf(""), 2}, {4});
    const mf::Tensor lt = mf::lt(x, y);
    CHECK(lt.dtype == mf::DType::boolean);
    CHECK(mf::to_ints(lt) == (std::vector<int64_t>{0, 1, 0, 0}));
    CHECK(mf::to_ints(mf::eq(x, y)) == (std::vector<int64_t>{1, 0, 0, 0}));
    CHECK(mf::to_ints(mf::ne(x, y)) == (std::vector<int64_t>{0, 1, 1, 1}));
    CHECK(mf::to_ints(mf::isnan(x)) == (std::vector<int64_t>{0, 0, 1, 0}));
    const mf::Tensor p = mf::bool_tensor({true, true, false, false}, {4}), q = mf::bool_tensor({true, false, true, false}, {4});
    CHECK(mf::to_ints(mf::logical_xor(p, q)) == (std::vector<int64_t>{0, 1, 1, 0}));
    CHECK(mf::to_ints(mf::bitwise_or(p, q)) == (std::vector<int64_t>{1, 1, 1, 0}));
    CHECK(mf::to_ints(mf::bitwise_not(p)) == (std::vector<int64_t>{0, 0, 1, 1}));
    const std::vector<float> w = mf::to_vector(mf::where(mf::gt(x, y), x, mf::scalar(0)));
    CHECK(w[0] == 0 && w[1] == 0 && w[2] == 0 && w[3] == 4);

    const mf::Tensor f = mf::tensor({1.9f, -1.9f, std::nanf(""), 3e9f, 0}, {5});
    CHECK(mf::to_ints(mf::cast(f, mf::DType::i32)) == (std::vector<int64_t>{1, -1, INT32_MIN, INT32_MIN, 0}));
    CHECK(mf::to_ints(mf::cast(f, mf::DType::boolean)) == (std::vector<int64_t>{1, 1, 1, 1, 0}));
    CHECK(mf::to_vector(mf::cast(mf::int_tensor({3, -4}, {2}), mf::DType::f32)) == (std::vector<float>{3, -4}));
    CHECK(mf::to_vector(mf::add_n({x, x, x})) [1] == 6);
    CHECK(mf::to_vector(mf::bias_add(mf::tensor({1, 2, 3, 4}, {2, 2}), mf::tensor({10, 20}, {2}))) ==
          (std::vector<float>{11, 22, 13, 24}));
    const std::vector<float> pr = mf::to_vector(mf::prelu(mf::tensor({-1, -1, 2, 2}, {1, 2, 2}), mf::tensor({0.5f, 0.25f}, {2})));
    CHECK(pr == (std::vector<float>{-0.5f, -0.5f, 2, 2}));
}

static void check_errors() {
    const mf::Tensor f = mf::tensor({1, 2}, {2}), i = mf::int_tensor({1, 2}, {2});
    CHECK(throws([&] { mf::add(f, i); }));                                   // no implicit conversion
    CHECK(throws([&] { mf::exp(i); }));                                      // math is f32
    CHECK(throws([&] { mf::shift_left(f, f); }));                            // bits are integers
    CHECK(throws([&] { mf::add(f, mf::tensor({1, 2, 3}, {3})); }));          // shapes do not broadcast
    CHECK(throws([&] { mf::where(f, f, f); }));                              // the condition is bool
    CHECK(throws([&] { mf::clamp(f, 2, 1); }));
    CHECK(throws([&] { mf::softplus(f, 0); }));
    CHECK(throws([&] { mf::hardtanh(f, 1, 1); }));
    CHECK(throws([&] { mf::add(f, mf::Tensor{}); }));
    CHECK(throws([&] { mf::exp(f, {.threads = 100000}); }));
    CHECK(throws([&] { mf::prelu(mf::tensor({1, 2, 3, 4}, {2, 2}), mf::tensor({1, 2, 3}, {3})); }));
}

int main() {
    const mf::Kernel modes[] = {{}, {.threads = 1, .simd = mf::Toggle::off}, {.threads = 1, .simd = mf::Toggle::on},
                                {.threads = 2, .simd = mf::Toggle::off}, {.threads = 2, .simd = mf::Toggle::on}};
    const char* names[] = {"default", "ST", "ST+SIMD", "MT", "MT+SIMD"};
    for (int m = 0; m < 5; ++m) {
        check_f32_ops(mf::cpu(), modes[m], names[m]);
    }
    check_special_values(mf::cpu());
    int gpus = 0;
    for (mf::Device d : mf::list_devices()) {
        if (d.kind == mf::DeviceKind::cpu) {
            continue;
        }
        try {
            check_f32_ops(d, {}, "");
            check_special_values(d);
            ++gpus;
        } catch (const std::runtime_error& e) { // a GPU this build cannot run (no CUDA runtime, ...)
            std::fprintf(stderr, "skipping %s: %s\n", mf::name(d).c_str(), e.what());
        }
    }
    check_integers_and_logic();
    check_errors();
    if (failures == 0) {
        std::printf("elementwise: all checks passed (cpu in 5 modes, %d GPU%s)\n", gpus, gpus == 1 ? "" : "s");
    }
    return failures == 0 ? 0 : 1;
}

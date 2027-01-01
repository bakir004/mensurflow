// The reductions, scans and softmax against a double-precision reference, on the CPU and on every GPU.
// Shapes cover every GPU path: short runs (a thread per output), long runs (a workgroup per output), few
// outputs over long runs (two passes), and axes that are not one run (copied first). Public header only.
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
using mf::Tensor;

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

static uint32_t rng_state = 777;
static std::vector<float> values(int64_t n, float low, float high) {
    std::vector<float> v(static_cast<size_t>(n));
    for (float& x : v) {
        rng_state = rng_state * 1664525u + 1013904223u;
        x = low + (high - low) * float(rng_state >> 8) / float(1u << 24);
    }
    return v;
}

// A reference reduction of a contiguous [shape] array over `axes` (all when empty), keepdim false.
static std::vector<double> reference(const std::vector<float>& x, const mf::Shape& shape, std::vector<int> axes,
                                     const std::function<double(const std::vector<double>&)>& f) {
    if (axes.empty()) {
        for (int d = 0; d < int(shape.size()); ++d) {
            axes.push_back(d);
        }
    }
    for (int& d : axes) {
        d = d < 0 ? d + int(shape.size()) : d;
    }
    std::vector<int64_t> kept_sizes;
    for (int d = 0; d < int(shape.size()); ++d) {
        if (std::find(axes.begin(), axes.end(), d) == axes.end()) {
            kept_sizes.push_back(shape[size_t(d)]);
        }
    }
    int64_t outputs = 1;
    for (int64_t s : kept_sizes) {
        outputs *= s;
    }
    std::vector<std::vector<double>> runs(static_cast<size_t>(outputs));
    std::vector<int64_t> index(shape.size(), 0);
    for (size_t i = 0; i < x.size(); ++i) {
        int64_t o = 0;
        for (int d = 0; d < int(shape.size()); ++d) {
            if (std::find(axes.begin(), axes.end(), d) == axes.end()) {
                o = o * shape[size_t(d)] + index[size_t(d)];
            }
        }
        runs[size_t(o)].push_back(x[i]);
        for (int d = int(shape.size()) - 1; d >= 0 && ++index[size_t(d)] == shape[size_t(d)]; --d) {
            index[size_t(d)] = 0;
        }
    }
    std::vector<double> out;
    for (const auto& run : runs) {
        out.push_back(f(run));
    }
    return out;
}

static bool close_to(const std::vector<float>& got, const std::vector<double>& want, double tolerance, const char* what,
                     const std::string& where) {
    if (got.size() != want.size()) {
        std::fprintf(stderr, "%s on %s: %zu values, want %zu\n", what, where.c_str(), got.size(), want.size());
        return false;
    }
    int64_t wrong = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        const double g = got[i], w = want[i];
        const bool same = (std::isnan(g) && std::isnan(w)) || g == w || std::abs(g - w) <= tolerance * (1 + std::abs(w));
        wrong += same ? 0 : 1;
        if (!same && wrong == 1) {
            std::fprintf(stderr, "%s on %s: [%zu] = %.9g, want %.9g\n", what, where.c_str(), i, g, w);
        }
    }
    return wrong == 0;
}

static double r_sum(const std::vector<double>& v) {
    double s = 0;
    for (double x : v) s += x;
    return s;
}
static double r_max(const std::vector<double>& v) {
    double m = -INFINITY;
    for (double x : v) m = std::isnan(x) || std::isnan(m) ? NAN : std::max(m, x);
    return m;
}
static double r_min(const std::vector<double>& v) {
    double m = INFINITY;
    for (double x : v) m = std::isnan(x) || std::isnan(m) ? NAN : std::min(m, x);
    return m;
}
static double r_var(const std::vector<double>& v) {
    const double m = r_sum(v) / double(v.size());
    double s = 0;
    for (double x : v) s += (x - m) * (x - m);
    return s / double(v.size() - 1);
}

struct Case {
    mf::Shape shape;
    std::vector<int> axes;
};

static void check_float_reductions(mf::Device device, const mf::Kernel& how) {
    const std::string where = mf::name(device);
    const std::vector<Case> cases = {
        {{37, 61}, {1}},          // short-ish runs, many outputs
        {{37, 61}, {0}},          // strided runs
        {{3, 5000}, {1}},         // a workgroup per output
        {{200000}, {}},           // few outputs, long runs: two passes on a GPU
        {{4, 8, 6}, {0, 2}},      // not one run: copied first
        {{4, 1, 6}, {1}},         // a size-1 axis
        {{2, 3, 4}, {-1, 0}},     // negative axes
    };
    for (const Case& c : cases) {
        const std::vector<float> host = values(mf::numel(c.shape), -2, 2);
        const Tensor x = mf::to(mf::tensor(host, c.shape), device);
        const mf::Axes axes(c.axes);
        const auto ref = [&](auto f) { return reference(host, c.shape, c.axes, f); };
        const double big = c.shape.size() == 1 ? 2e-4 : 2e-5; // float accumulation on the GPU over 200000
        CHECK(close_to(mf::to_vector(mf::sum(x, axes, false, how)), ref(r_sum), big, "sum", where));
        CHECK(close_to(mf::to_vector(mf::mean(x, axes, false, how)),
                       ref([](const auto& v) { return r_sum(v) / double(v.size()); }), big, "mean", where));
        CHECK(close_to(mf::to_vector(mf::max(x, axes, false, how)), ref(r_max), 0, "max", where));
        CHECK(close_to(mf::to_vector(mf::min(x, axes, false, how)), ref(r_min), 0, "min", where));
        CHECK(close_to(mf::to_vector(mf::sum_of_squares(x, axes, false, how)), ref([](const auto& v) {
                           double s = 0;
                           for (double a : v) s += a * a;
                           return s;
                       }), big, "sum_of_squares", where));
        CHECK(close_to(mf::to_vector(mf::var(x, axes, 1, false, how)), ref(r_var), big, "var", where));
        CHECK(close_to(mf::to_vector(mf::logsumexp(x, axes, false, how)), ref([](const auto& v) {
                           double s = 0;
                           for (double a : v) s += std::exp(a);
                           return std::log(s);
                       }), big, "logsumexp", where));
        CHECK(close_to(mf::to_vector(mf::norm(x, 3, axes, false, how)), ref([](const auto& v) {
                           double s = 0;
                           for (double a : v) s += std::pow(std::abs(a), 3);
                           return std::cbrt(s);
                       }), 1e-4, "norm 3", where));
        if (mf::numel(c.shape) <= 4096) {
            std::vector<float> near_one = host; // products of values near 1 stay in range
            for (float& v : near_one) {
                v = 0.1f * v + 1;
            }
            const Tensor y = mf::to(mf::tensor(near_one, c.shape), device);
            CHECK(close_to(mf::to_vector(mf::prod(y, axes, false, how)), reference(near_one, c.shape, c.axes, [](const auto& v) {
                               double p = 1;
                               for (double a : v) p *= a;
                               return p;
                           }), 1e-4, "prod", where));
        }
    }
    // keepdim, special values, softmax
    const Tensor m = mf::to(mf::tensor({1, NAN, 3, -INFINITY, -INFINITY, -INFINITY}, {2, 3}), device);
    CHECK(mf::sum(m, 1, true, how).shape == (mf::Shape{2, 1}));
    const std::vector<float> mx = mf::to_vector(mf::max(m, 1, false, how));
    CHECK(std::isnan(mx[0]) && mx[1] == -INFINITY);
    CHECK(mf::to_vector(mf::logsumexp(m, 1, false, how))[1] == -INFINITY);
    const Tensor logits = mf::to(mf::tensor({1, 2, 3, 1000, 1000, -INFINITY}, {2, 3}), device);
    const std::vector<float> p = mf::to_vector(mf::softmax(logits, -1, how));
    CHECK(std::abs(p[0] - 0.09003057f) < 1e-6 && std::abs(p[2] - 0.66524096f) < 1e-6);
    CHECK(p[3] == 0.5f && p[4] == 0.5f && p[5] == 0);
    const std::vector<float> lp = mf::to_vector(mf::log_softmax(logits, -1, how));
    CHECK(std::abs(lp[3] - std::log(0.5f)) < 1e-6 && lp[5] == -INFINITY);
    const std::vector<float> unit = mf::to_vector(mf::normalize(mf::to(mf::tensor({3, 4, 0, 0}, {2, 2}), device), 2, 1, 1e-12, how));
    CHECK(unit[0] == 0.6f && unit[1] == 0.8f && unit[2] == 0 && unit[3] == 0);
    CHECK(mf::to_vector(mf::norm(mf::to(mf::tensor({-3, 4}, {2}), device), INFINITY, {}, false, how))[0] == 4);
    // any and all over one long run, split into chunks across threads: each chunk's result in its own slot
    // (a std::vector<bool> of them lost writes from neighbouring threads, so all() of 1 M trues was false).
    // A lost write needs two threads to finish at once, so the check repeats.
    const mf::Tensor trues = mf::to(mf::bool_tensor(std::vector<bool>(size_t(1) << 22, true), {int64_t(1) << 22}), device);
    const mf::Tensor falses = mf::logical_not(trues);
    for (int repeat = 0; repeat < 20; ++repeat) {
        CHECK(mf::item(mf::all(trues, {}, false, how)) == 1);
        CHECK(mf::item(mf::any(falses, {}, false, how)) == 0);
    }
    CHECK(std::isnan(mf::to_vector(mf::mean(mf::to(mf::tensor({}, {0}), device), {}, false, how))[0]));
    CHECK(mf::to_vector(mf::sum(mf::to(mf::tensor({}, {0, 3}), device), 0, false, how)) == std::vector<float>(3, 0));
}

static void check_cpu_only() {
    const Tensor x = mf::tensor({3, 1, 4, 1, 5, 9, 2, 6, 5}, {3, 3});
    CHECK((mf::to_ints(mf::argmax(x, 1)) == std::vector<int64_t>{2, 2, 1}));
    CHECK((mf::to_ints(mf::argmin(x, 0)) == std::vector<int64_t>{1, 0, 0}));
    CHECK(mf::to_ints(mf::argmax(x))[0] == 5 && mf::argmax(x).shape.empty());
    CHECK(mf::to_ints(mf::argmax(mf::tensor({1, NAN, 5, NAN}, {4})))[0] == 1);
    CHECK(mf::to_ints(mf::argmax(mf::tensor({2, 7, 7}, {3})))[0] == 1); // the first of equal ones
    CHECK(mf::argmax(x, 0, true).shape == (mf::Shape{1, 3}));
    const Tensor i = mf::int_tensor({1, 2, 3, 4}, {2, 2}, mf::DType::i32);
    CHECK(mf::sum(i).dtype == mf::DType::i64 && mf::to_ints(mf::sum(i))[0] == 10);
    CHECK((mf::to_ints(mf::prod(i, 1)) == std::vector<int64_t>{2, 12}));
    CHECK(mf::max(i).dtype == mf::DType::i32 && mf::to_ints(mf::max(i))[0] == 4);
    const Tensor big = mf::int_tensor({int64_t(1) << 62, int64_t(1) << 62, 3}, {3});
    CHECK(mf::to_ints(mf::sum(big))[0] == std::numeric_limits<int64_t>::min() + 3); // wraps, no UB
    const Tensor b = mf::bool_tensor({true, false, false, false}, {2, 2});
    CHECK((mf::to_ints(mf::any(b, 1)) == std::vector<int64_t>{1, 0}));
    CHECK((mf::to_ints(mf::all(mf::tensor({1, 2, 0, 3}, {2, 2}), 1)) == std::vector<int64_t>{1, 0}));
    CHECK(mf::to_ints(mf::sum(b))[0] == 1 && mf::sum(b).dtype == mf::DType::i64);
    CHECK(mf::to_ints(mf::all(mf::tensor({}, {0})))[0] == 1);
    CHECK((mf::to_vector(mf::cumsum(x, 1)) == std::vector<float>{3, 4, 8, 1, 6, 15, 2, 8, 13}));
    CHECK((mf::to_vector(mf::cumsum(x, 0, true)) == std::vector<float>{6, 12, 18, 3, 11, 14, 2, 6, 5}));
    CHECK((mf::to_ints(mf::cumprod(i, 0)) == std::vector<int64_t>{1, 2, 3, 8}));
    CHECK((mf::to_vector(mf::std(mf::tensor({2, 4, 4, 4, 5, 5, 7, 9}, {8}), {}, 0)) == std::vector<float>{2}));
    // var of data far from 0 stays exact (two passes)
    CHECK(close_to(mf::to_vector(mf::var(mf::tensor({1e4f + 1, 1e4f + 2, 1e4f + 3}, {3}))), {1.0}, 1e-6, "var", "cpu"));

    CHECK(throws([&] { mf::sum(x, {1, 1}); }));
    CHECK(throws([&] { mf::sum(x, 2); }));
    CHECK(throws([&] { mf::max(mf::tensor({}, {0})); }));
    CHECK(throws([&] { mf::mean(i); }));
    CHECK(throws([&] { mf::argmax(b, 0); }));
    CHECK(throws([&] { mf::norm(x, 0); }));
    CHECK(throws([&] { mf::var(x, {}, -1); }));
}

int main() {
    check_cpu_only();
    check_float_reductions(mf::cpu(), {});
    for (int threads : {1, 2}) { // every CI runner has 2 hardware threads; some have only 3
        for (mf::Toggle simd : {mf::Toggle::on, mf::Toggle::off}) {
            check_float_reductions(mf::cpu(), {.device = mf::cpu(), .threads = threads, .simd = simd});
        }
    }
    int gpus = 0;
    for (mf::Device device : mf::list_devices()) {
        if (device.kind == mf::DeviceKind::cpu) {
            continue;
        }
        try {
            check_float_reductions(device, {});
            ++gpus;
        } catch (const std::runtime_error& e) {
            std::fprintf(stderr, "skipping %s: %s\n", mf::name(device).c_str(), e.what());
        }
    }
    if (failures == 0) {
        std::printf("reduction: all checks passed (cpu in 5 modes, %d GPU%s)\n", gpus, gpus == 1 ? "" : "s");
    }
    return failures == 0 ? 0 : 1;
}

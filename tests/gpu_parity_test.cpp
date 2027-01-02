// Every op that runs on the GPUs, against the CPU: the same call on cpu and on each GPU device must give
// the same values (integers and bools exactly, floats within a few ulps of float rounding). Inputs are
// made on the host and moved with to(); each case is one lambda, run once per device. Through the public
// header only. The CPU kernels themselves are checked against references in the other tests.
#include <mensurflow.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

namespace mf = mensurflow;

static int failures = 0;
static int cases = 0;

// Values in [low, high), deterministic.
static uint32_t rng_state = 2463534242u;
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
static mf::Tensor floats(mf::Shape shape, float low = -2, float high = 2) {
    return mf::tensor(values(mf::numel(shape), low, high), shape);
}
static mf::Tensor ints(mf::Shape shape, int low, int high, mf::DType dtype = mf::DType::i64) {
    std::vector<int64_t> v;
    for (float x : values(mf::numel(shape), float(low), float(high))) {
        v.push_back(int64_t(std::floor(x)));
    }
    return mf::int_tensor(v, shape, dtype);
}
static mf::Tensor bools(mf::Shape shape, float p = 0.5f) {
    std::vector<bool> v;
    for (float x : values(mf::numel(shape), 0, 1)) {
        v.push_back(x < p);
    }
    return mf::bool_tensor(v, shape);
}

static bool same(const mf::Tensor& got, const mf::Tensor& want, double tolerance, std::string& why) {
    if (got.shape != want.shape || got.dtype != want.dtype) {
        why = std::string("shape or dtype differs (") + mf::dtype_name(got.dtype) + " vs " + mf::dtype_name(want.dtype) + ")";
        return false;
    }
    if (want.dtype != mf::DType::f32) {
        const std::vector<int64_t> g = mf::to_ints(got), w = mf::to_ints(want);
        for (size_t i = 0; i < w.size(); ++i) {
            if (g[i] != w[i]) {
                why = "element " + std::to_string(i) + ": " + std::to_string(g[i]) + " vs " + std::to_string(w[i]);
                return false;
            }
        }
        return true;
    }
    // Every element that differs is counted, and the first few are listed, so a failure on a machine we
    // cannot run (a CI runner's GPU) shows its pattern.
    const std::vector<float> g = mf::to_vector(got), w = mf::to_vector(want);
    size_t wrong = 0;
    for (size_t i = 0; i < w.size(); ++i) {
        const bool both_nan = (std::isnan(g[i]) && std::isnan(w[i])) || g[i] == w[i]; // equal infinities too
        const double scale = std::max(1.0, std::fabs(double(w[i])));
        if (!both_nan && !(std::fabs(double(g[i]) - double(w[i])) <= tolerance * scale)) {
            if (++wrong <= 8) {
                why += (wrong == 1 ? "" : ", ") + std::string("[") + std::to_string(i) + "] " + std::to_string(g[i]) + " vs " +
                       std::to_string(w[i]);
            }
        }
    }
    if (wrong > 0) {
        why = std::to_string(wrong) + " of " + std::to_string(w.size()) + " elements differ: " + why;
    }
    return wrong == 0;
}

// Runs `op` on the CPU and on `device` (inputs moved there by the case through `on`), and compares.
using Case = std::function<std::vector<mf::Tensor>(const std::function<mf::Tensor(const mf::Tensor&)>& on, mf::Device)>;

static void check(const char* name, mf::Device device, const Case& op, double tolerance = 2e-5) {
    ++cases;
    const auto host = [](const mf::Tensor& t) { return t; };
    const auto there = [device](const mf::Tensor& t) { return mf::to(t, device); };
    try {
        const uint32_t state = rng_state; // inputs made inside a case are the same in both runs
        const std::vector<mf::Tensor> want = op(host, mf::cpu());
        rng_state = state;
        const std::vector<mf::Tensor> got = op(there, device);
        for (size_t i = 0; i < want.size(); ++i) {
            if (mf::device_of(got[i]) != device) {
                std::fprintf(stderr, "%s on %s: result %zu was made on %s\n", name, mf::name(device).c_str(), i,
                             mf::name(mf::device_of(got[i])).c_str());
                ++failures;
                continue;
            }
            std::string why;
            if (!same(got[i], want[i], tolerance, why)) {
                std::fprintf(stderr, "%s on %s: result %zu: %s\n", name, mf::name(device).c_str(), i, why.c_str());
                ++failures;
            }
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s on %s: threw: %s\n", name, mf::name(device).c_str(), e.what());
        ++failures;
    }
}

#define CASE(name, tolerance, ...) \
    check(name, device, [&](const auto& on, mf::Device d) -> std::vector<mf::Tensor> { __VA_ARGS__ }, tolerance)

static void elementwise(mf::Device device) {
    const mf::Tensor f = floats({33, 17}), g = floats({33, 17}, 0.5f, 3);
    const mf::Tensor i = ints({33, 17}, -40, 40), j = ints({33, 17}, 1, 9);
    const mf::Tensor i32 = ints({5, 7}, -100, 100, mf::DType::i32), k32 = ints({5, 7}, 0, 31, mf::DType::i32);
    const mf::Tensor b = bools({33, 17}), c = bools({33, 17}, 0.3f);
    CASE("add i64", 0, return {mf::add(on(i), on(j), {.device = d})};);
    CASE("floor_div i64", 0, return {mf::floor_div(on(i), on(j), {.device = d})};);
    CASE("remainder i64", 0, return {mf::remainder(on(i), on(j), {.device = d})};);
    CASE("fmod i64", 0, return {mf::fmod(on(i), on(j), {.device = d})};);
    CASE("div by zero i64", 0, return {mf::div(on(i), on(mf::zeros({33, 17}, mf::DType::i64)), {.device = d})};);
    CASE("abs, neg, sign i32", 0,
         return {mf::abs(on(i32), {.device = d}), mf::neg(on(i32), {.device = d}), mf::sign(on(i32), {.device = d})};);
    CASE("mul, maximum i32", 0, return {mf::mul(on(i32), on(i32), {.device = d}), mf::maximum(on(i32), on(k32), {.device = d})};);
    CASE("bitwise i32", 0,
         return {mf::bitwise_and(on(i32), on(k32), {.device = d}), mf::bitwise_xor(on(i32), on(k32), {.device = d}),
                 mf::bitwise_not(on(i32), {.device = d})};);
    CASE("shifts i32", 0,
         return {mf::shift_left(on(i32), on(k32), {.device = d}), mf::shift_right(on(i32), on(k32), {.device = d})};);
    CASE("shifts i64", 0,
         return {mf::shift_left(on(i), on(j), {.device = d}), mf::shift_right(on(i), on(j), {.device = d})};);
    CASE("comparisons f32", 0,
         return {mf::lt(on(f), on(g), {.device = d}), mf::ge(on(f), on(g), {.device = d}), mf::eq(on(f), on(f), {.device = d})};);
    CASE("comparisons i64", 0, return {mf::lt(on(i), on(j), {.device = d}), mf::ne(on(i), on(j), {.device = d})};);
    CASE("isnan, isinf", 0,
         const mf::Tensor x = mf::tensor({1, NAN, INFINITY, -INFINITY, 0}, {5});
         return {mf::isnan(on(x), {.device = d}), mf::isinf(on(x), {.device = d})};);
    CASE("logical bool", 0,
         return {mf::logical_and(on(b), on(c), {.device = d}), mf::logical_or(on(b), on(c), {.device = d}),
                 mf::logical_xor(on(b), on(c), {.device = d}), mf::logical_not(on(b), {.device = d})};);
    CASE("eq bool", 0, return {mf::eq(on(b), on(c), {.device = d})};);
    CASE("where f32, broadcast", 0, return {mf::where(on(b), on(f), on(mf::scalar(7)), {.device = d})};);
    CASE("where i64 and bool", 0,
         return {mf::where(on(b), on(i), on(j), {.device = d}), mf::where(on(b), on(c), on(b), {.device = d})};);
    CASE("cast", 0,
         const mf::Tensor x = mf::tensor({-2.7f, -0.5f, 0, 0.5f, 2.7f, 1e10f, NAN, INFINITY}, {8});
         return {mf::cast(on(x), mf::DType::i32, {.device = d}), mf::cast(on(x), mf::DType::i64, {.device = d}),
                 mf::cast(on(x), mf::DType::boolean, {.device = d}), mf::cast(on(i), mf::DType::f32, {.device = d}),
                 mf::cast(on(b), mf::DType::i64, {.device = d}), mf::cast(on(i), mf::DType::i32, {.device = d}),
                 mf::cast(on(i32), mf::DType::i64, {.device = d})};);
    CASE("cast of a transposed view", 0, return {mf::cast(mf::transpose(on(i), 0, 1), mf::DType::f32, {.device = d})};);
}

static void reductions(mf::Device device) {
    const mf::Tensor f = floats({64, 300}), small = floats({7, 5});
    const mf::Tensor i = ints({64, 300}, -50, 50), b = bools({64, 300}, 0.01f);
    CASE("sum i64", 0, return {mf::sum(on(i), 1, false, {.device = d}), mf::sum(on(i), 0, false, {.device = d})};);
    CASE("max, min i64", 0, return {mf::max(on(i), 1, false, {.device = d}), mf::min(on(i), 0, false, {.device = d})};);
    CASE("prod i64", 0, return {mf::prod(on(ints({9, 6}, -3, 4)), 1, false, {.device = d})};);
    CASE("sum bool", 0, return {mf::sum(on(b), 1, false, {.device = d})};);
    CASE("any, all", 0,
         return {mf::any(on(b), 1, false, {.device = d}), mf::all(on(mf::logical_not(b)), 0, false, {.device = d}),
                 mf::any(on(b), {}, false, {.device = d})};);
    CASE("argmax, argmin f32", 0,
         return {mf::argmax(on(f), 1, false, {.device = d}), mf::argmin(on(f), 0, false, {.device = d}),
                 mf::argmax(on(f), {.device = d}), mf::argmin(on(small), 1, true, {.device = d})};);
    CASE("argmax ties and NaN", 0,
         const mf::Tensor x = mf::tensor({1, 3, 3, 0, NAN, 2, 5, 5, 5}, {3, 3});
         return {mf::argmax(on(x), 1, false, {.device = d}), mf::argmin(on(x), 1, false, {.device = d})};);
    CASE("argmax i64", 0, return {mf::argmax(on(i), 1, false, {.device = d})};);
    CASE("one long f32 run", 1e-4, return {mf::sum(on(floats({1, 200000})), 1, false, {.device = d})};);
    CASE("one long i64 run", 0, return {mf::sum(on(ints({200000}, -9, 9)), {}, false, {.device = d})};);
    CASE("cumsum f32", 1e-4,
         return {mf::cumsum(on(f), 1, false, {.device = d}), mf::cumsum(on(f), 0, true, {.device = d})};);
    CASE("cumsum i64, bool", 0, return {mf::cumsum(on(i), 1, false, {.device = d}), mf::cumsum(on(b), 0, false, {.device = d})};);
    CASE("cumprod f32", 1e-4, return {mf::cumprod(on(floats({6, 40}, 0.9f, 1.1f)), 1, false, {.device = d})};);
    CASE("cumsum of long lines", 1e-3,
         return {mf::cumsum(on(floats({2, 50000})), 1, false, {.device = d}),
                 mf::cumsum(on(ints({3, 70000}, -5, 5)), 1, true, {.device = d})};);
}

static void random_ops(mf::Device device) {
    CASE("uniform", 1e-6, return {mf::uniform({1000}, -2, 3, 11, d)};);
    CASE("normal", 1e-4, return {mf::normal({1000}, 1, 2, 12, d)};);
    CASE("bernoulli", 0, return {mf::bernoulli({1000}, 0.3f, 13, d)};);
    CASE("randperm", 0, return {mf::randperm(1000, 14, d)};);
    CASE("arange", 0,
         return {mf::arange(-3, 7, 0.5, mf::DType::f32, d), mf::arange(5, -20, -3, mf::DType::i64, d),
                 mf::arange(9, mf::DType::i32, d)};);
    CASE("dropout", 1e-6,
         const mf::DropoutResult r = mf::dropout(on(floats({40, 30})), 0.25f, true, 15, {.device = d});
         return {r.output, r.mask};);
    CASE("kaiming_uniform", 1e-6, return {mf::kaiming_uniform({16, 8, 3, 3}, 0, mf::FanMode::fan_in, mf::Nonlinearity::relu, 16, d)};);
}

static void sorting(mf::Device device) {
    const mf::Tensor f = floats({37, 300}), i = ints({300, 21}, -20, 20);
    CASE("sort f32 rows", 0,
         const mf::SortResult r = mf::sort(on(f), 1, false, {.device = d});
         return {r.values, r.indices};);
    CASE("sort f32 descending, axis 0", 0,
         const mf::SortResult r = mf::sort(on(f), 0, true, {.device = d});
         return {r.values, r.indices};);
    CASE("sort i64 with ties (stable)", 0,
         const mf::SortResult r = mf::sort(on(i), 0, false, {.device = d});
         return {r.values, r.indices};);
    CASE("sort NaN and long lines", 0,
         std::vector<float> v = values(5000, -1, 1);
         v[7] = NAN;
         v[4000] = NAN;
         const mf::SortResult r = mf::sort(on(mf::tensor(v, {5000})), 0, false, {.device = d});
         return {r.values, r.indices};);
    CASE("argsort i32 descending", 0, return {mf::argsort(on(ints({9, 77}, -5, 5, mf::DType::i32)), -1, true, {.device = d})};);
    CASE("searchsorted", 0,
         const mf::Tensor sorted = mf::sort(floats({500}), 0).values;
         const mf::Tensor v = floats({64});
         return {mf::searchsorted(on(sorted), on(v), false, {.device = d}), mf::searchsorted(on(sorted), on(v), true, {.device = d})};);
    CASE("searchsorted rows i64", 0,
         const mf::Tensor sorted = mf::sort(ints({4, 50}, -30, 30), 1).values;
         return {mf::searchsorted(on(sorted), on(ints({4, 9}, -35, 35)), true, {.device = d})};);
    CASE("bucketize", 0, return {mf::bucketize(on(floats({100})), on(mf::tensor({-1, 0, 0.5f, 1}, {4})), false, {.device = d})};);
}

static void indexing(mf::Device device) {
    const mf::Tensor x = floats({6, 8}), w = floats({20, 5});
    CASE("one_hot", 0, return {mf::one_hot(on(ints({4, 3}, 0, 7)), 7, {.device = d})};);
    CASE("embedding", 0, return {mf::embedding(on(w), on(ints({3, 4}, 0, 20, mf::DType::i32)), {.device = d})};);
    CASE("hardmax", 0, return {mf::hardmax(on(x), 1, {.device = d}), mf::hardmax(on(x), 0, {.device = d})};);
    CASE("scatter assign (unique indices)", 0,
         return {mf::scatter(on(x), 1, on(mf::argsort(floats({6, 8}), 1)), on(floats({6, 8})), {.device = d})};);
    CASE("scatter value", 0, return {mf::scatter(on(x), 0, on(ints({1, 8}, 0, 6)), 9.5f, {.device = d})};);
    CASE("scatter_reduce sum f32", 1e-5,
         return {mf::scatter_reduce(on(x), 1, on(ints({6, 20}, 0, 8)), on(floats({6, 20})), mf::ScatterReduction::sum, true,
                                    {.device = d})};);
    CASE("scatter_reduce i64 (serial)", 0,
         const mf::Tensor xi = ints({6, 8}, -9, 9);
         return {mf::scatter_reduce(on(xi), 1, on(ints({6, 20}, 0, 8)), on(ints({6, 20}, -9, 9)), mf::ScatterReduction::sum,
                                    false, {.device = d}),
                 mf::scatter_reduce(on(xi), 0, on(ints({9, 8}, 0, 6)), on(ints({9, 8}, -9, 9)), mf::ScatterReduction::amax, true,
                                    {.device = d})};);
    CASE("scatter_reduce amin, prod, mean", 1e-5,
         const mf::Tensor index = on(ints({6, 12}, 0, 8));
         const mf::Tensor src = on(floats({6, 12}, 0.5f, 1.5f));
         return {mf::scatter_reduce(on(x), 1, index, src, mf::ScatterReduction::amin, false, {.device = d}),
                 mf::scatter_reduce(on(x), 1, index, src, mf::ScatterReduction::prod, true, {.device = d}),
                 mf::scatter_reduce(on(x), 1, index, src, mf::ScatterReduction::mean, true, {.device = d}),
                 mf::scatter_reduce(on(x), 1, index, src, mf::ScatterReduction::mean, false, {.device = d})};);
    CASE("index_put", 1e-5,
         const mf::Tensor rows = on(mf::int_tensor({0, 2, 4, -1}, {4})), cols = on(mf::int_tensor({1, 3, 0, 7}, {4}));
         return {mf::index_put(on(x), {rows, cols}, on(mf::tensor({1, 2, 3, 4}, {4})), false, {.device = d}),
                 mf::index_put(on(x), {rows}, on(floats({4, 8})), false, {.device = d}),
                 mf::index_put(on(x), {on(mf::int_tensor({1, 1, 2}, {3}))}, on(floats({3, 8})), true, {.device = d})};);
    CASE("gather_nd, scatter_nd", 1e-5,
         const mf::Tensor g = floats({4, 5, 6});
         const mf::Tensor rows = on(mf::int_tensor({0, 1, 3, -1, 2, 4}, {3, 2}));
         return {mf::gather_nd(on(g), rows, 0, {.device = d}),
                 mf::gather_nd(on(g), on(mf::int_tensor({1, 2, 3, 0}, {4, 1})), 1, {.device = d}),
                 mf::scatter_nd(on(g), rows, on(floats({3, 6})), false, {.device = d}),
                 mf::scatter_nd(rows, on(floats({3, 6})), {4, 5, 6}, {.device = d})};);
    CASE("masked_select, masked_scatter", 0,
         const mf::Tensor mask = bools({6, 8}, 0.4f);
         return {mf::masked_select(on(x), on(mask), {.device = d}),
                 mf::masked_select(on(x), on(bools({1, 8})), {.device = d}),
                 mf::masked_scatter(on(x), on(mask), on(floats({60})), {.device = d})};);
    CASE("nonzero", 0,
         return {mf::nonzero(on(ints({5, 4, 3}, -1, 2)), {.device = d}), mf::nonzero(on(bools({7}, 0.5f)), {.device = d})};);
    CASE("unique f32 with NaN", 0,
         const mf::Tensor u = mf::tensor({3, 1, NAN, 3, 2, 1, NAN, 1, 0, 2}, {2, 5});
         const mf::UniqueResult r = mf::unique(on(u), {.device = d});
         return {r.values, r.inverse, r.counts};);
    CASE("unique i64", 0,
         const mf::UniqueResult r = mf::unique(on(ints({4000}, -50, 50)), {.device = d});
         return {r.values, r.inverse, r.counts};);
    CASE("segment ops", 1e-5,
         const mf::Tensor data = floats({10, 3});
         const mf::Tensor sorted_ids = on(mf::int_tensor({0, 0, 1, 1, 1, 3, 3, 4, 4, 4}, {10}));
         const mf::Tensor ids = on(ints({10}, 0, 5));
         return {mf::segment_sum(on(data), sorted_ids, {.device = d}),
                 mf::unsorted_segment_sum(on(data), ids, 6, {.device = d}),
                 mf::unsorted_segment_max(on(data), ids, 6, {.device = d}),
                 mf::unsorted_segment_min(on(data), ids, 6, {.device = d}),
                 mf::unsorted_segment_prod(on(data), ids, 6, {.device = d})};);
    CASE("segment max i64", 0,
         return {mf::unsorted_segment_max(on(ints({10, 2}, -9, 9)), on(ints({10}, 0, 4)), 6, {.device = d})};);
}

static void movement_and_layers(mf::Device device) {
    const mf::Tensor x = floats({2, 5, 7}), img = floats({2, 3, 9, 8});
    CASE("tril, triu", 0,
         return {mf::tril(on(x), 0, {.device = d}), mf::tril(on(x), -2, {.device = d}), mf::triu(on(x), 1, {.device = d}),
                 mf::triu(on(ints({6, 4}, -5, 5)), -1, {.device = d})};);
    CASE("gather, index_select", 0,
         return {mf::gather(on(x), on(ints({2, 5, 3}, -7, 7)), 2, {.device = d}),
                 mf::index_select(on(x), on(mf::int_tensor({4, 0, 0, -1}, {4}, mf::DType::i32)), 1, {.device = d})};);
    CASE("reverse_sequence", 0,
         return {mf::reverse_sequence(on(x), on(mf::int_tensor({3, 5}, {2})), 1, 0, {.device = d}),
                 mf::reverse_sequence(on(x), on(mf::int_tensor({0, 1, 7, 4, 2}, {5})), 2, 1, {.device = d})};);
    CASE("max_pool2d_with_indices", 0,
         const mf::MaxPool2dResult r = mf::max_pool2d_with_indices(on(img), {3, 2}, {2, 2}, {1, 1}, {.device = d});
         return {r.output, r.indices};);
    CASE("upsample", 1e-5,
         return {mf::upsample_nearest2d(on(img), {13, 11}, {.device = d}), mf::upsample_bilinear2d(on(img), {14, 5}, false, {.device = d}),
                 mf::upsample_bilinear2d(on(img), {4, 17}, true, {.device = d})};);
    CASE("attention masks", 1e-4,
         const mf::Tensor q = floats({2, 6, 8}), k = floats({2, 9, 8}), v = floats({2, 9, 4});
         const mf::Tensor keep = on(bools({6, 9}, 0.8f));
         return {mf::attention(on(q), on(k), on(v), &keep, false, 0, {.device = d}),
                 mf::attention(on(q), on(k), on(v), nullptr, true, 0, {.device = d})};);
    CASE("causal probabilities", 1e-5, // with v the identity, attention returns its probabilities
         const mf::Tensor q = floats({2, 6, 8}), k = floats({2, 9, 8}), kk = floats({2, 6, 8});
         const mf::Tensor eye9 = mf::contiguous(mf::broadcast_to(mf::eye(9), {2, 9, 9}));
         const mf::Tensor eye6 = mf::contiguous(mf::broadcast_to(mf::eye(6), {2, 6, 6}));
         return {mf::attention(on(q), on(k), on(eye9), nullptr, true, 0, {.device = d}),
                 mf::attention(on(q), on(kk), on(eye6), nullptr, true, 0, {.device = d})};);
    CASE("label losses", 1e-5,
         const mf::Tensor logits = floats({16, 10});
         const mf::Tensor labels = ints({16}, 0, 10);
         return {mf::cross_entropy(on(logits), on(labels), mf::Reduction::mean, 0, {.device = d}),
                 mf::cross_entropy(on(logits), on(labels), mf::Reduction::none, 0.1f, {.device = d}),
                 mf::nll_loss(on(mf::log_softmax(logits, 1)), on(labels), mf::Reduction::sum, {.device = d}),
                 mf::accuracy(on(logits), on(labels), {.device = d})};);
}

// An index out of range on a GPU: no throw at the call, then std::invalid_argument naming the op when the
// values come back, and the device works normally after.
static void index_errors(mf::Device device) {
    ++cases;
    const mf::Tensor w = mf::to(floats({5, 3}), device);
    const mf::Tensor bad = mf::to(mf::int_tensor({1, 7}, {2}), device);
    mf::Tensor rows;
    try {
        rows = mf::embedding(w, bad, {.device = device});
    } catch (const std::exception& e) {
        std::fprintf(stderr, "index error on %s: the call threw: %s\n", mf::name(device).c_str(), e.what());
        ++failures;
        return;
    }
    bool named = false;
    try {
        mf::to_vector(rows);
    } catch (const std::invalid_argument& e) {
        named = std::string(e.what()).find("embedding") != std::string::npos;
    }
    if (!named) {
        std::fprintf(stderr, "index error on %s: reading the values did not throw naming embedding\n", mf::name(device).c_str());
        ++failures;
    }
    const mf::Tensor fine = mf::embedding(w, mf::to(mf::int_tensor({4, 0}, {2}), device), {.device = device});
    if (mf::to_vector(fine).size() != 6) {
        ++failures;
    }
}

int main() {
    for (mf::Device device : mf::list_devices()) {
        if (device.kind == mf::DeviceKind::cpu) {
            continue;
        }
        elementwise(device);
        reductions(device);
        random_ops(device);
        sorting(device);
        indexing(device);
        movement_and_layers(device);
        index_errors(device);
    }
    std::printf("gpu_parity_test: %d cases, %d failures\n", cases, failures);
    return failures == 0 ? 0 : 1;
}

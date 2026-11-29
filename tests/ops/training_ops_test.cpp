// Tests the training ops of the 2026-11-20 plan, week 2: randperm, Xavier and He initialization,
// global-norm gradient clipping, and group / instance normalization (forward, backward, autograd).
// randperm is checked for being a permutation, for its seed and thread-count determinism and for
// uniformity; the initializers against uniform / normal with torch's scales; clipping against a
// double reference and torch; group norm against a double reference written from the definitions
// (tests/reference/shape_indexing.hpp), finite differences and torch, bit for bit across thread
// counts and against the sequential kernels.
#include "backends/cpu/ops/normalization.hpp"
#include "backends/cpu/ops/optimizer.hpp"
#include "backends/cpu/ops/random/random.hpp"
#include "backends/cpu/threads.hpp"
#include "gradient_check.hpp"
#include "mensurflow/mensurflow.hpp"
#include "reference/shape_indexing.hpp"
#include "reference/shape_indexing_torch.hpp"
#include "test_util.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

using namespace mensurflow;
namespace cpu = mensurflow::cpu;
namespace tr = torch_reference;
using reference::Floats;
using Indices = std::vector<std::int64_t>;

namespace {

const int all_threads = cpu::max_threads();

std::vector<int> thread_counts() { return {1, 2, 3, all_threads}; }

Tensor leaf(const Floats& v, Shape shape) {
    Tensor t = Tensor::from_vector(v, std::move(shape));
    t.set_requires_grad();
    return t;
}

// ---- randperm ----------------------------------------------------------------------------------

bool is_permutation(const Indices& p) {
    std::vector<bool> seen(p.size(), false);
    for (const std::int64_t v : p) {
        if (v < 0 || v >= static_cast<std::int64_t>(p.size()) ||
            seen[static_cast<std::size_t>(v)]) {
            return false;
        }
        seen[static_cast<std::size_t>(v)] = true;
    }
    return true;
}

void test_randperm() {
    for (const std::int64_t n : {0, 1, 2, 10, 1000, 300001}) {
        Indices first;
        for (int threads : thread_counts()) {
            cpu::set_max_threads(threads);
            const Tensor p = randperm(n, 7);
            test::require(p.dtype() == DType::I64 && p.shape() == Shape{n}, "randperm shape");
            const Indices v = p.to_vector<std::int64_t>();
            test::require(is_permutation(v),
                          "randperm(" + std::to_string(n) + ") is a permutation");
            if (first.empty()) {
                first = v;
            }
            test::require(v == first, "randperm same at threads=" + std::to_string(threads));
        }
        Indices seq(static_cast<std::size_t>(n));
        cpu::randperm_i64_sequential(seq.data(), n, 7);
        test::require(seq == first, "randperm sequential kernel");
    }
    cpu::set_max_threads(all_threads);
    test::require(randperm(1000, 1).to_vector<std::int64_t>() !=
                      randperm(1000, 2).to_vector<std::int64_t>(),
                  "different seeds differ");
    // Uniformity: each of the 24 permutations of 4 elements over 24000 seeds (expected 1000,
    // standard deviation about 31), and each value at each position of 10 over 20000 seeds
    // (expected 2000, standard deviation about 42).
    std::map<Indices, int> counts;
    for (std::uint64_t seed = 0; seed < 24000; ++seed) {
        ++counts[randperm(4, seed).to_vector<std::int64_t>()];
    }
    test::require(counts.size() == 24, "all 24 permutations of 4 appear");
    for (const auto& [perm, c] : counts) {
        test::require(c > 850 && c < 1150, "permutation frequency " + std::to_string(c));
    }
    std::vector<int> position(100, 0);
    for (std::uint64_t seed = 0; seed < 20000; ++seed) {
        const Indices p = randperm(10, seed + 100000).to_vector<std::int64_t>();
        for (std::size_t i = 0; i < 10; ++i) {
            ++position[i * 10 + static_cast<std::size_t>(p[i])];
        }
    }
    for (const int c : position) {
        test::require(c > 1790 && c < 2210, "value-at-position frequency " + std::to_string(c));
    }
    test::require_throws<std::invalid_argument>([] { (void)randperm(-1); }, "negative n");
}

// ---- initialization ----------------------------------------------------------------------------

void test_initialization() {
    test::require(fans({8, 3, 5, 5}).in == static_cast<std::int64_t>(tr::conv_fan_in) &&
                      fans({8, 3, 5, 5}).out == static_cast<std::int64_t>(tr::conv_fan_out),
                  "conv fans vs torch");
    test::require(fans({20, 10}).in == 10 && fans({20, 10}).out == 20, "linear fans");
    test::require_throws<std::invalid_argument>([] { (void)fans({5}); }, "fans of a vector");
    test::require(std::abs(calculate_gain(Nonlinearity::Tanh) - tr::gain_tanh) < 1e-6 &&
                      std::abs(calculate_gain(Nonlinearity::Selu) - tr::gain_selu) < 1e-7 &&
                      calculate_gain(Nonlinearity::Linear) == 1.0f &&
                      std::abs(calculate_gain(Nonlinearity::Relu) - std::sqrt(2.0)) < 1e-6,
                  "gains");

    const Shape conv{8, 3, 5, 5};
    const auto bound_of = [](double b) { return static_cast<float>(b); };
    // Each initializer is uniform / normal with torch's scale: the same values bit for bit.
    test::require(test::matches_f32(xavier_uniform(conv, 1.5f, 3, 10).to_vector<float>(),
                                    uniform(conv, -bound_of(tr::xavier_uniform_bound),
                                            bound_of(tr::xavier_uniform_bound), 3, 10)
                                        .to_vector<float>()),
                  "xavier_uniform scale vs torch");
    test::require(
        test::matches_f32(kaiming_uniform(conv, 0.2f, FanMode::FanOut, Nonlinearity::LeakyRelu, 4)
                              .to_vector<float>(),
                          uniform(conv, -bound_of(tr::kaiming_uniform_bound),
                                  bound_of(tr::kaiming_uniform_bound), 4)
                              .to_vector<float>()),
        "kaiming_uniform scale vs torch");
    test::require(
        test::matches_f32(
            kaiming_normal(conv, 0.0f, FanMode::FanIn, Nonlinearity::Relu, 5).to_vector<float>(),
            normal(conv, 0.0f, bound_of(tr::kaiming_normal_std), 5).to_vector<float>()),
        "kaiming_normal scale vs torch");
    // Empirical spread of a large draw: bounds for uniform, standard deviation for normal.
    const Shape big{512, 1024};
    const Floats xu = xavier_uniform(big).to_vector<float>();
    const double a = std::sqrt(6.0 / (512 + 1024));
    test::require(*std::max_element(xu.begin(), xu.end()) < a &&
                      *std::min_element(xu.begin(), xu.end()) >= -a,
                  "xavier_uniform bounds");
    const Floats xn = xavier_normal(big, 2.0f, 9).to_vector<float>();
    double sq = 0.0;
    for (const float v : xn) {
        sq += static_cast<double>(v) * v;
    }
    const double want_std = 2.0 * std::sqrt(2.0 / (512 + 1024));
    test::require(std::abs(std::sqrt(sq / static_cast<double>(xn.size())) / want_std - 1.0) < 0.01,
                  "xavier_normal standard deviation");
    const Floats kd = kaiming_uniform(big).to_vector<float>(); // default: leaky_relu(0), fan_in
    const double kb = std::sqrt(2.0) * std::sqrt(3.0 / 1024);
    test::require(*std::max_element(kd.begin(), kd.end()) < kb &&
                      *std::max_element(kd.begin(), kd.end()) > 0.99 * kb,
                  "kaiming_uniform default bound");
    test::require(xavier_uniform({0, 5}).numel() == 0, "empty weight");
    test::require_throws<std::invalid_argument>([] { (void)kaiming_normal({7}); }, "rank 1");
}

// ---- clip_grad_norm ----------------------------------------------------------------------------

// Leaves whose gradient is exactly `g`: backward of sum(p * g).
Tensor with_grad(const Floats& g, Shape shape) {
    Tensor p = leaf(Floats(g.size(), 0.0f), shape);
    sum(mul(p, Tensor::from_vector(g, shape))).backward();
    return p;
}

void test_clip_grad_norm() {
    struct NormCase {
        float p;
        double total;
        const std::vector<float>* g1;
        const std::vector<float>* g2;
    };

    const float inf = std::numeric_limits<float>::infinity();
    const NormCase cases[] = {{2.0f, tr::clip_total_l2, &tr::clip_g1_l2, &tr::clip_g2_l2},
                              {1.0f, tr::clip_total_l1, &tr::clip_g1_l1, &tr::clip_g2_l1},
                              {3.0f, tr::clip_total_l3, &tr::clip_g1_l3, &tr::clip_g2_l3},
                              {inf, tr::clip_total_inf, &tr::clip_g1_inf, &tr::clip_g2_inf}};
    for (const NormCase& c : cases) {
        const Tensor p1 = with_grad(tr::clip_g1, {3, 4});
        const Tensor p2 = with_grad(tr::clip_g2, {5});
        const Tensor without = leaf({1.0f}, {1}); // no gradient: skipped
        const float total = clip_grad_norm({p1, without, p2}, 1.25f, c.p);
        test::require(std::abs(total - c.total) <= 1e-5 * c.total,
                      "clip total p=" + std::to_string(c.p) + " vs torch");
        test::require_close(p1.grad().to_vector<float>(), *c.g1, 1e-7, 1e-5, "clipped g1 vs torch");
        test::require_close(p2.grad().to_vector<float>(), *c.g2, 1e-7, 1e-5, "clipped g2 vs torch");
        test::require(!without.has_grad(), "a parameter without a gradient stays without");
    }
    // Below max_norm nothing changes.
    const Tensor small = with_grad({0.1f, -0.2f}, {2});
    const Tensor before = small.grad();
    test::require(std::abs(clip_grad_norm({small}, 10.0f) - std::sqrt(0.05)) < 1e-7, "small total");
    test::require(small.grad().shares_storage(before), "gradient kept when below max_norm");
    // Gradients shared between parameters (add passes one tensor to both) are replaced, not
    // scaled in place twice.
    Tensor a = leaf({0, 0}, {2}), b = leaf({0, 0}, {2});
    sum(mul(add(a, b), Tensor::from_vector(Floats{3, 4}, {2}))).backward();
    const Tensor shared = a.grad();
    clip_grad_norm({a, b}, 1.0f);
    const double scale = 1.0 / (std::sqrt(50.0) + 1e-6);
    test::require_close(a.grad().to_vector<float>(), std::vector<double>{3 * scale, 4 * scale},
                        1e-7, 1e-6, "shared gradient a");
    test::require_close(b.grad().to_vector<float>(), std::vector<double>{3 * scale, 4 * scale},
                        1e-7, 1e-6, "shared gradient b");
    test::require(shared.to_vector<float>() == Floats{3, 4},
                  "the old gradient tensor is untouched");
    // Large gradients: the same total at every thread count, and the kernels agree.
    const Floats g = test::random_values(1000003, 5);
    float first = 0.0f;
    for (int threads : thread_counts()) {
        cpu::set_max_threads(threads);
        const float total = clip_grad_norm({with_grad(g, {1000003})}, 1e9f);
        first = threads == 1 ? total : first;
        test::require(total == first, "same total at threads=" + std::to_string(threads));
    }
    cpu::set_max_threads(all_threads);
    double sq = 0.0;
    for (const float v : g) {
        sq += static_cast<double>(v) * v;
    }
    test::require(std::abs(first - std::sqrt(sq)) < 1e-5 * std::sqrt(sq), "large total");
    test::require(cpu::gradient_norm_f32_sequential(g.data(), 1000003, 2.0) ==
                      cpu::gradient_norm_f32_parallel(g.data(), 1000003, 2.0),
                  "gradient_norm kernels");
    // Non-finite totals.
    const Tensor bad = with_grad({1.0f, inf}, {2});
    test::require_throws<std::runtime_error>([&] { (void)clip_grad_norm({bad}, 1.0f, 2.0f, true); },
                                             "error_if_nonfinite");
    const Tensor nan_grad = with_grad({1.0f, std::numeric_limits<float>::quiet_NaN()}, {2});
    test::require(std::isnan(clip_grad_norm({nan_grad}, 1.0f)) &&
                      std::isnan(nan_grad.grad().to_vector<float>()[0]),
                  "a NaN total scales by NaN, as torch");
    test::require_throws<std::invalid_argument>([&] { (void)clip_grad_norm({small}, 1.0f, 0.5f); },
                                                "norm_type below 1");
    test::require(clip_grad_norm({leaf({1.0f}, {1})}, 1.0f) == 0.0f, "no gradients at all");
}

// ---- group and instance normalization ---------------------------------------------------------

void test_group_norm() {
    struct Case {
        Shape shape;
        std::int64_t groups;
        bool affine;
    };

    const std::vector<Case> cases = {
        {{2, 6, 5}, 1, true},        {{2, 6, 5}, 2, false},       {{2, 6, 5}, 3, true},
        {{2, 6, 5}, 6, true},        {{3, 4}, 2, true},           {{4, 32, 7, 7}, 8, true},
        {{2, 8, 3, 2, 2}, 4, false}, {{8, 64, 40, 40}, 32, true}, {{1, 4, 70000}, 2, true},
    };
    for (const Case& c : cases) {
        const std::int64_t n = c.shape[0], ch = c.shape[1];
        const std::int64_t s = numel(c.shape) / (n * ch);
        const Floats x = test::random_values(numel(c.shape), 1, -2.0f, 3.0f);
        const Floats dy = test::random_values(numel(c.shape), 2);
        const Floats w = c.affine ? test::random_values(ch, 3, 0.5f, 1.5f) : Floats{};
        const Floats b = c.affine ? test::random_values(ch, 4) : Floats{};
        const auto want = reference::group_norm(x, dy, w, b, n, ch, s, c.groups, 1e-5);
        const Tensor xt = Tensor::from_vector(x, c.shape);
        const Tensor gt = Tensor::from_vector(dy, c.shape);
        const Tensor wt = c.affine ? Tensor::from_vector(w, {ch}) : Tensor();
        const Tensor bt = c.affine ? Tensor::from_vector(b, {ch}) : Tensor();
        const Tensor* wp = c.affine ? &wt : nullptr;
        const Tensor* bp = c.affine ? &bt : nullptr;
        Floats y0, dx0;
        for (int threads : thread_counts()) {
            cpu::set_max_threads(threads);
            const Floats y = group_norm(xt, c.groups, wp, bp).to_vector<float>();
            const NormalizationBackward g = group_norm_backward(xt, gt, c.groups, wp);
            const std::string label = "group_norm " + to_string(c.shape) + " groups " +
                                      std::to_string(c.groups) +
                                      " threads=" + std::to_string(threads);
            test::require_close(y, want.y, 1e-5, 1e-5, label + " forward");
            test::require_close(g.input.to_vector<float>(), want.dx, 2e-5, 1e-4, label + " dx");
            test::require_close(g.weight.to_vector<float>(), want.dw, 1e-4, 1e-4, label + " dw");
            test::require_close(g.bias.to_vector<float>(), want.db, 1e-4, 1e-4, label + " db");
            if (y0.empty()) {
                y0 = y;
                dx0 = g.input.to_vector<float>();
            }
            test::require(test::matches_f32(y, y0) &&
                              test::matches_f32(g.input.to_vector<float>(), dx0),
                          label + " same bits");
        }
        // Sequential kernels: the same bits.
        Floats ys(x.size()), dxs(x.size()), dws(static_cast<std::size_t>(ch)), dbs(dws.size());
        cpu::group_norm_f32_sequential(x.data(), c.affine ? w.data() : nullptr,
                                       c.affine ? b.data() : nullptr, ys.data(), n, ch, s, c.groups,
                                       1e-5f);
        cpu::group_norm_backward_f32_sequential(x.data(), dy.data(), c.affine ? w.data() : nullptr,
                                                dxs.data(), dws.data(), dbs.data(), n, ch, s,
                                                c.groups, 1e-5f);
        test::require(test::matches_f32(ys, y0) && test::matches_f32(dxs, dx0),
                      "group_norm sequential kernels " + to_string(c.shape));
    }
    cpu::set_max_threads(all_threads);

    // Finite differences of a small case through autograd, for x, weight and bias.
    const Shape shape{2, 4, 3};
    const Floats xv = test::random_values(24, 7, -1.0f, 1.0f);
    const Floats wv = test::random_values(4, 8, 0.5f, 1.5f), bv = test::random_values(4, 9);
    const Floats weights = test::random_values(24, 10);
    const Tensor x = leaf(xv, shape), w = leaf(wv, {4}), b = leaf(bv, {4});
    test::weighted_loss(group_norm(x, 2, &w, &b), weights).backward();
    auto forward = [&](const Floats& xs, const Floats& ws, const Floats& bs) {
        const Tensor wt = Tensor::from_vector(ws, {4}), bt = Tensor::from_vector(bs, {4});
        return group_norm(Tensor::from_vector(xs, shape), 2, &wt, &bt).to_vector<float>();
    };
    test::require_close(x.grad().to_vector<float>(),
                        test::numeric_gradient([&](const Floats& v) { return forward(v, wv, bv); },
                                               xv, weights, 1e-3f),
                        2e-3, 2e-3, "group_norm dx finite differences");
    test::require_close(w.grad().to_vector<float>(),
                        test::numeric_gradient([&](const Floats& v) { return forward(xv, v, bv); },
                                               wv, weights, 1e-3f),
                        2e-3, 2e-3, "group_norm dw finite differences");
    test::require_close(b.grad().to_vector<float>(),
                        test::numeric_gradient([&](const Floats& v) { return forward(xv, wv, v); },
                                               bv, weights, 1e-3f),
                        2e-3, 2e-3, "group_norm db finite differences");

    // instance_norm is group_norm with one group per channel.
    const Tensor xi = Tensor::from_vector(test::random_values(2 * 6 * 9, 11), {2, 6, 3, 3});
    test::require(test::matches_f32(instance_norm(xi).to_vector<float>(),
                                    group_norm(xi, 6).to_vector<float>()),
                  "instance_norm = group_norm(C groups)");

    // Against torch: forward and all three gradients, and instance_norm.
    const Tensor tx = leaf(tr::gn_x, {2, 6, 5}), tw = leaf(tr::gn_w, {6}), tb = leaf(tr::gn_b, {6});
    const Tensor ty = group_norm(tx, 3, &tw, &tb);
    test::require_close(ty.to_vector<float>(), tr::gn_y, 1e-5, 1e-5, "group_norm vs torch");
    test::weighted_loss(ty, tr::gn_dy).backward();
    test::require_close(tx.grad().to_vector<float>(), tr::gn_dx, 1e-5, 1e-4, "dx vs torch");
    test::require_close(tw.grad().to_vector<float>(), tr::gn_dw, 1e-5, 1e-4, "dw vs torch");
    test::require_close(tb.grad().to_vector<float>(), tr::gn_db, 1e-5, 1e-4, "db vs torch");
    const Tensor ix = leaf(tr::gn_x, {2, 6, 5});
    const Tensor iw = Tensor::from_vector(tr::gn_w, {6}), ib = Tensor::from_vector(tr::gn_b, {6});
    const Tensor iy = instance_norm(ix, &iw, &ib);
    test::require_close(iy.to_vector<float>(), tr::in_y, 1e-5, 1e-5, "instance_norm vs torch");
    test::weighted_loss(iy, tr::gn_dy).backward();
    test::require_close(ix.grad().to_vector<float>(), tr::in_dx, 1e-5, 1e-4,
                        "instance_norm dx vs torch");

    // Errors and edge cases.
    test::require_throws<std::invalid_argument>(
        [] { (void)group_norm(Tensor::zeros({2, 6, 5}), 4); }, "groups that do not divide C");
    test::require_throws<std::invalid_argument>([] { (void)group_norm(Tensor::zeros({6}), 2); },
                                                "rank 1");
    const Tensor wrong = Tensor::ones({5});
    test::require_throws<std::invalid_argument>(
        [&] { (void)group_norm(Tensor::zeros({2, 6, 5}), 3, &wrong); }, "weight shape");
    test::require_throws<std::invalid_argument>(
        [] { (void)group_norm(Tensor::zeros({2, 6, 5}), 3, nullptr, nullptr, 0.0f); }, "epsilon");
    test::require(group_norm(Tensor::zeros({0, 6, 5}), 3).numel() == 0, "empty batch");
    const Floats constant = group_norm(Tensor::full({1, 2, 4}, 3.0), 1).to_vector<float>();
    test::require(std::all_of(constant.begin(), constant.end(), [](float v) { return v == 0.0f; }),
                  "a constant group normalizes to zero");
}

} // namespace

int main() {
    int failed = 0;
    failed += test::run("randperm", test_randperm);
    failed += test::run("initialization", test_initialization);
    failed += test::run("clip_grad_norm", test_clip_grad_norm);
    failed += test::run("group and instance norm", test_group_norm);
    return failed == 0 ? 0 : 1;
}

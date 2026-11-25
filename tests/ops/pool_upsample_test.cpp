// adaptive_avg_pool2d, global_avg_pool2d, global_max_pool2d, upsample_nearest2d and
// upsample_bilinear2d: against the references in tests/reference/pool_upsample.hpp and values
// PyTorch prints, the backward passes as adjoints of the forward ones (<f(x), g> = <x, f^T(g)>),
// autograd, sequential versus parallel kernels, and errors.
#include "backends/cpu/ops/conv/adaptive_pool.hpp"
#include "backends/cpu/ops/conv/upsample.hpp"
#include "backends/cpu/threads.hpp"
#include "gradient_check.hpp"
#include "mensurflow/mensurflow.hpp"
#include "reference/pool_upsample.hpp"
#include "test_util.hpp"

#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

using namespace mensurflow;

namespace {

const float nan = std::numeric_limits<float>::quiet_NaN();

double dot(const std::vector<float>& a, const std::vector<float>& b) {
    double s = 0.0;
    for (std::size_t k = 0; k < a.size(); ++k) {
        s += static_cast<double>(a[k]) * b[k];
    }
    return s;
}

// <forward(x), g> == <x, backward(g)> for a linear op, and autograd gives backward(g).
void check_adjoint(const std::function<Tensor(const Tensor&)>& forward,
                   const std::function<Tensor(const Tensor&)>& backward, const Shape& x_shape,
                   const std::string& label) {
    const auto x = test::random_values(numel(x_shape), 21);
    const Tensor y = forward(Tensor::from_vector(x, x_shape));
    const auto g = test::random_values(y.numel(), 22);
    const Tensor gx = backward(Tensor::from_vector(g, y.shape()));
    test::require(gx.shape() == x_shape, label + ": backward shape");
    const double lhs = dot(y.to_vector<float>(), g);
    const double rhs = dot(x, gx.to_vector<float>());
    test::require(std::abs(lhs - rhs) <= 1e-4 * (1.0 + std::abs(lhs)),
                  label + ": adjoint " + std::to_string(lhs) + " vs " + std::to_string(rhs));
    Tensor leaf = Tensor::from_vector(x, x_shape);
    leaf.set_requires_grad();
    test::weighted_loss(forward(leaf), g).backward();
    test::require_close(leaf.grad().to_vector<float>(), gx.to_vector<float>(), 0, 0,
                        label + ": autograd");
}

void test_adaptive_avg() {
    struct Case {
        Shape x;
        Size2d out;
    };
    for (const Case& c : std::vector<Case>{{{2, 3, 7, 7}, {1, 1}},
                                           {{1, 2, 10, 9}, {3, 4}},
                                           {{2, 1, 5, 5}, {5, 5}},
                                           {{1, 1, 4, 6}, {7, 9}}, // more bins than cells
                                           {{3, 2, 13, 1}, {4, 1}}}) {
        const std::string label = "adaptive_avg_pool2d " + to_string(c.x) + " to " +
                                  std::to_string(c.out[0]) + "x" + std::to_string(c.out[1]);
        const auto x = test::random_values(numel(c.x), 3);
        const reference::Planes p{c.x[0] * c.x[1], c.x[2], c.x[3]};
        const Tensor y = adaptive_avg_pool2d(Tensor::from_vector(x, c.x), c.out);
        test::require(y.shape() == (Shape{c.x[0], c.x[1], c.out[0], c.out[1]}), label + ": shape");
        test::require_close(y.to_vector<float>(),
                            reference::adaptive_avg_pool2d(x, p, c.out[0], c.out[1]), 1e-7, 1e-6,
                            label);
        check_adjoint([&](const Tensor& t) { return adaptive_avg_pool2d(t, c.out); },
                      [&](const Tensor& g) { return adaptive_avg_pool2d_backward(g, c.x); }, c.x,
                      label);
    }
    // global_avg_pool2d is the 1x1 case.
    const auto x = test::random_values(2 * 3 * 4 * 5, 4);
    const Tensor tx = Tensor::from_vector(x, {2, 3, 4, 5});
    test::require_close(global_avg_pool2d(tx).to_vector<float>(),
                        adaptive_avg_pool2d(tx, {1, 1}).to_vector<float>(), 0, 0,
                        "global_avg_pool2d");
}

void test_global_max() {
    std::vector<float> x = test::random_values(2 * 3 * 4 * 4, 5);
    x[5] = 10.0f;
    x[7] = 10.0f;             // a tie in plane 0: the first wins
    x[16 + 3] = nan;          // plane 1: NaN wins
    x[16 + 9] = nan;          // ... the first NaN
    const Tensor tx = Tensor::from_vector(x, {2, 3, 4, 4});
    const MaxPool2dResult r = global_max_pool2d(tx);
    test::require(r.output.shape() == (Shape{2, 3, 1, 1}), "global_max_pool2d shape");
    const auto idx = r.indices.to_vector<std::int64_t>();
    const auto val = r.output.to_vector<float>();
    test::require(idx[0] == 5 && val[0] == 10.0f, "tie goes to the first cell");
    test::require(idx[1] == 3 && std::isnan(val[1]), "the first NaN wins");
    // The other planes against max_pool2d with a whole-plane window.
    const MaxPool2dResult full = max_pool2d(tx, {4, 4});
    test::require(full.indices.to_vector<std::int64_t>() == idx, "same indices as max_pool2d");
    // Gradient: only the chosen cells.
    Tensor leaf = Tensor::from_vector(x, {2, 3, 4, 4});
    leaf.set_requires_grad();
    sum(global_max_pool2d(leaf).output).backward();
    const auto grad = leaf.grad().to_vector<float>();
    double total = 0;
    for (float v : grad) {
        total += v;
    }
    test::require(total == 6.0 && grad[5] == 1.0f && grad[7] == 0.0f && grad[16 + 3] == 1.0f,
                  "global_max_pool2d gradient");
}

void test_upsample() {
    // Values printed by PyTorch 2.x for a 2x2 input [[1, 2], [3, 4]].
    const Tensor small = Tensor::from_vector(std::vector<float>{1, 2, 3, 4}, {1, 1, 2, 2});
    test::require_close(upsample_nearest2d(small, 2.0).to_vector<float>(),
                        std::vector<float>{1, 1, 2, 2, 1, 1, 2, 2, 3, 3, 4, 4, 3, 3, 4, 4}, 0, 0,
                        "nearest 2x");
    test::require_close(
        upsample_bilinear2d(small, Size2d{4, 4}, false).to_vector<float>(),
        std::vector<float>{1.0f, 1.25f, 1.75f, 2.0f, 1.5f, 1.75f, 2.25f, 2.5f, 2.5f, 2.75f, 3.25f,
                           3.5f, 3.0f, 3.25f, 3.75f, 4.0f},
        1e-6, 1e-6, "bilinear 2x, align_corners false");
    test::require_close(upsample_bilinear2d(small, Size2d{3, 3}, true).to_vector<float>(),
                        std::vector<float>{1, 1.5f, 2, 2, 2.5f, 3, 3, 3.5f, 4}, 1e-6, 1e-6,
                        "bilinear 3x3, align_corners true");

    struct Case {
        Shape x;
        Size2d out;
    };
    for (const Case& c : std::vector<Case>{{{2, 3, 5, 7}, {10, 14}},
                                           {{1, 2, 6, 6}, {13, 9}},
                                           {{2, 1, 8, 9}, {3, 4}}, // downsampling
                                           {{1, 1, 1, 1}, {4, 3}},
                                           {{1, 2, 4, 5}, {1, 1}}}) {
        const auto x = test::random_values(numel(c.x), 6);
        const reference::Planes p{c.x[0] * c.x[1], c.x[2], c.x[3]};
        const std::string size = to_string(c.x) + " to " + std::to_string(c.out[0]) + "x" +
                                 std::to_string(c.out[1]);
        test::require_close(upsample_nearest2d(Tensor::from_vector(x, c.x), c.out).to_vector<float>(),
                            reference::upsample_nearest2d(x, p, c.out[0], c.out[1]), 0, 0,
                            "nearest " + size);
        check_adjoint([&](const Tensor& t) { return upsample_nearest2d(t, c.out); },
                      [&](const Tensor& g) { return upsample_nearest2d_backward(g, c.x); }, c.x,
                      "nearest " + size);
        for (bool align : {false, true}) {
            const std::string label = "bilinear " + size + (align ? " align" : "");
            test::require_close(
                upsample_bilinear2d(Tensor::from_vector(x, c.x), c.out, align).to_vector<float>(),
                reference::upsample_bilinear2d(x, p, c.out[0], c.out[1], align), 1e-5, 1e-5,
                label);
            check_adjoint([&](const Tensor& t) { return upsample_bilinear2d(t, c.out, align); },
                          [&](const Tensor& g) {
                              return upsample_bilinear2d_backward(g, c.x, align);
                          },
                          c.x, label);
        }
    }
}

void test_parallel() {
    const int original = cpu::max_threads();
    const cpu::AdaptivePoolShape ap{4, 64, 28, 28, 5, 3};
    const cpu::UpsampleShape us{2, 32, 17, 23, 64, 48, false};
    const cpu::UpsampleShape ua{2, 32, 17, 23, 64, 48, true};
    const auto x = test::random_values(4 * 64 * 28 * 28, 7);
    const auto g = test::random_values(2 * 32 * 64 * 48, 8);
    using Run = std::function<std::vector<float>(bool)>;
    const std::vector<std::pair<std::string, Run>> runs = {
        {"adaptive avg",
         [&](bool par) {
             std::vector<float> y(4 * 64 * 5 * 3);
             (par ? cpu::adaptive_avg_pool2d_f32_parallel : cpu::adaptive_avg_pool2d_f32_sequential)(
                 x.data(), y.data(), ap);
             return y;
         }},
        {"adaptive avg backward",
         [&](bool par) {
             std::vector<float> y(x.size());
             (par ? cpu::adaptive_avg_pool2d_backward_f32_parallel
                  : cpu::adaptive_avg_pool2d_backward_f32_sequential)(g.data(), y.data(), ap);
             return y;
         }},
        {"global max",
         [&](bool par) {
             std::vector<float> y(4 * 64);
             std::vector<std::int64_t> i(4 * 64);
             const cpu::AdaptivePoolShape s{4, 64, 28, 28, 1, 1};
             (par ? cpu::global_max_pool2d_f32_parallel : cpu::global_max_pool2d_f32_sequential)(
                 x.data(), y.data(), i.data(), s);
             for (std::size_t k = 0; k < i.size(); ++k) {
                 y.push_back(static_cast<float>(i[k]));
             }
             return y;
         }},
        {"nearest",
         [&](bool par) {
             std::vector<float> y(g.size());
             (par ? cpu::upsample_nearest2d_f32_parallel : cpu::upsample_nearest2d_f32_sequential)(
                 x.data(), y.data(), us);
             return y;
         }},
        {"nearest backward",
         [&](bool par) {
             std::vector<float> y(2 * 32 * 17 * 23);
             (par ? cpu::upsample_nearest2d_backward_f32_parallel
                  : cpu::upsample_nearest2d_backward_f32_sequential)(g.data(), y.data(), us);
             return y;
         }},
        {"bilinear",
         [&](bool par) {
             std::vector<float> y(g.size());
             (par ? cpu::upsample_bilinear2d_f32_parallel : cpu::upsample_bilinear2d_f32_sequential)(
                 x.data(), y.data(), ua);
             return y;
         }},
        {"bilinear backward",
         [&](bool par) {
             std::vector<float> y(2 * 32 * 17 * 23);
             (par ? cpu::upsample_bilinear2d_backward_f32_parallel
                  : cpu::upsample_bilinear2d_backward_f32_sequential)(g.data(), y.data(), us);
             return y;
         }},
    };
    for (const auto& [name, run] : runs) {
        cpu::set_max_threads(1);
        const auto seq = run(false);
        for (int threads : {2, 5, 12, 24}) {
            cpu::set_max_threads(threads);
            test::require_close(run(true), seq, 0, 0,
                                name + " parallel at " + std::to_string(threads) + " threads");
        }
    }
    cpu::set_max_threads(original);
}

void test_errors() {
    using E = std::invalid_argument;
    const Tensor x = Tensor::ones({1, 2, 4, 4});
    test::require_throws<E>([&] { adaptive_avg_pool2d(x, {0, 2}); }, "zero output size");
    test::require_throws<E>([&] { adaptive_avg_pool2d(Tensor::ones({2, 4, 4}), {1, 1}); },
                            "3-D input");
    test::require_throws<E>([&] { global_max_pool2d(Tensor::ones({1, 1, 0, 3})); },
                            "empty plane");
    test::require_throws<E>([&] { upsample_nearest2d(x, -1.0); }, "negative scale");
    test::require_throws<E>([&] { upsample_bilinear2d_backward(Tensor::ones({1, 2, 8, 8}),
                                                               Shape{1, 3, 4, 4}); },
                            "channels differ");
}

} // namespace

int main() {
    return test::run("pool_upsample_test", [] {
        test_adaptive_avg();
        test_global_max();
        test_upsample();
        test_parallel();
        test_errors();
    });
}

// Training-step benchmark: three models, each timed for a forward pass and for a whole step (zero_grad,
// forward, backward, SGD update), on one device. The same models as train_bench.py.
//
//   ./build/client/train_bench --device metal:0 [--runs 20] [--only mlp]
//
// Prints one JSON line per model: {"model", "device", "forward_us", "step_us", "loss"} (medians).
#include "client.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <functional>
#include <string>

using mf::Var;

struct Model {
    const char* name;
    std::vector<Var> params;
    std::function<Var()> loss; // the forward pass, ending in a scalar loss
};

static Var p(client::Rng& rng, mf::Shape shape, float scale) { return mf::param(client::random_tensor(rng, shape, scale)); }

// batch 256, 784 -> 1024 -> 1024 -> 10, relu, cross-entropy.
static Model mlp(client::Rng& rng) {
    Var x = mf::constant(client::random_tensor(rng, {256, 784}));
    Tensor labels = mf::to(mf::cast(mf::arange(256), mf::DType::i64), client::device());
    labels = mf::remainder(labels, mf::to(mf::full({}, 10, mf::DType::i64), client::device()));
    Var w1 = p(rng, {1024, 784}, 1.0f / 32), b1 = p(rng, {1024}, 1.0f / 32);
    Var w2 = p(rng, {1024, 1024}, 1.0f / 32), b2 = p(rng, {1024}, 1.0f / 32);
    Var w3 = p(rng, {10, 1024}, 1.0f / 32), b3 = p(rng, {10}, 1.0f / 32);
    return {"mlp", {w1, b1, w2, b2, w3, b3}, [=] {
                Var h = mf::relu(mf::linear(x, w1, &b1));
                h = mf::relu(mf::linear(h, w2, &b2));
                return mf::cross_entropy(mf::linear(h, w3, &b3), labels);
            }};
}

// x [64, 3, 32, 32]: conv 3x3 -> 32, relu, max pool 2; conv 3x3 -> 64, relu, max pool 2; linear -> 10.
static Model cnn(client::Rng& rng) {
    Var x = mf::constant(client::random_tensor(rng, {64, 3, 32, 32}));
    Tensor labels = mf::to(mf::remainder(mf::cast(mf::arange(64), mf::DType::i64), mf::full({}, 10, mf::DType::i64)),
                           client::device());
    Var c1 = p(rng, {32, 3, 3, 3}, 1.0f / 4), d1 = p(rng, {32}, 1.0f / 16);
    Var c2 = p(rng, {64, 32, 3, 3}, 1.0f / 16), d2 = p(rng, {64}, 1.0f / 16);
    Var w = p(rng, {10, 4096}, 1.0f / 64), b = p(rng, {10}, 1.0f / 64);
    return {"cnn", {c1, d1, c2, d2, w, b}, [=] {
                Var h = mf::max_pool2d(mf::relu(mf::conv2d(x, c1, &d1, {1, 1}, {1, 1})), {2, 2});
                h = mf::max_pool2d(mf::relu(mf::conv2d(h, c2, &d2, {1, 1}, {1, 1})), {2, 2});
                return mf::cross_entropy(mf::linear(mf::flatten(h, 1), w, &b), labels);
            }};
}

// A pre-norm transformer block on x [16, 128, 256]: 4-head causal attention and a 1024-wide gelu MLP, both
// with residuals, mse against a target.
static Model transformer(client::Rng& rng) {
    const int64_t b = 16, l = 128, d = 256, heads = 4;
    Var x = mf::constant(client::random_tensor(rng, {b, l, d}));
    Var target = mf::constant(client::random_tensor(rng, {b, l, d}));
    Var g1 = mf::param(mf::to(mf::ones({d}), client::device())), e1 = mf::param(mf::to(mf::zeros({d}), client::device()));
    Var g2 = mf::param(mf::to(mf::ones({d}), client::device())), e2 = mf::param(mf::to(mf::zeros({d}), client::device()));
    Var wq = p(rng, {d, d}, 1.0f / 16), wk = p(rng, {d, d}, 1.0f / 16), wv = p(rng, {d, d}, 1.0f / 16);
    Var wo = p(rng, {d, d}, 1.0f / 16);
    Var w1 = p(rng, {4 * d, d}, 1.0f / 16), c1 = p(rng, {4 * d}, 1.0f / 16);
    Var w2 = p(rng, {d, 4 * d}, 1.0f / 32), c2 = p(rng, {d}, 1.0f / 16);
    auto split = [=](const Var& t) { return mf::permute(mf::reshape(t, {b, l, heads, d / heads}), {0, 2, 1, 3}); };
    return {"transformer", {g1, e1, g2, e2, wq, wk, wv, wo, w1, c1, w2, c2}, [=] {
                Var h = mf::layer_norm(x, {d}, &g1, &e1);
                Var a = mf::attention(split(mf::linear(h, wq)), split(mf::linear(h, wk)), split(mf::linear(h, wv)), true);
                Var y = x + mf::linear(mf::reshape(mf::permute(a, {0, 2, 1, 3}), {b, l, d}), wo);
                Var m = mf::linear(mf::gelu(mf::linear(mf::layer_norm(y, {d}, &g2, &e2), w1, &c1)), w2, &c2);
                return mf::mse_loss(y + m, target);
            }};
}

template <typename F>
static double median_us(int runs, F&& f) {
    std::vector<double> times;
    for (int i = 0; i < runs + 3; ++i) { // 3 warm-up runs
        const auto start = std::chrono::steady_clock::now();
        f();
        mf::synchronize(client::device());
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
        if (i >= 3) {
            times.push_back(us);
        }
    }
    std::sort(times.begin(), times.end());
    return times[times.size() / 2];
}

int main(int argc, char** argv) {
    mf::init(argc, argv);
    int runs = 20;
    std::string only;
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::strcmp(argv[i], "--runs") == 0) {
            runs = std::atoi(argv[i + 1]);
        } else if (std::strcmp(argv[i], "--only") == 0) {
            only = argv[i + 1];
        }
    }
    client::Rng rng = {9};
    for (auto make : {mlp, cnn, transformer}) {
        Model m = make(rng);
        if (!only.empty() && only != m.name) {
            continue;
        }
        const double forward = median_us(runs, [&] {
            mf::NoGrad no;
            (void)m.loss();
        });
        float loss = 0;
        const double step = median_us(runs, [&] {
            mf::zero_grad(m.params);
            Var l = m.loss();
            mf::backward(l);
            mf::sgd_step(m.params, 1e-3f);
            loss = 0; // read after the timing
        });
        {
            mf::NoGrad no;
            loss = mf::value(m.loss()).item();
        }
        std::printf("{\"model\": \"%s\", \"device\": \"%s\", \"forward_us\": %.1f, \"step_us\": %.1f, \"loss\": %.6g}\n",
                    m.name, mf::name(client::device()).c_str(), forward, step, loss);
        std::fflush(stdout);
    }
}

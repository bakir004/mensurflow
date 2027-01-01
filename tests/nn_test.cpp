// Normalization and losses against direct double-precision formulas, on the CPU and every GPU (the label
// losses on the CPU). Public header only.
#include <mensurflow.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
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

static uint32_t rng_state = 99;
static std::vector<float> values(int64_t n, float low, float high) {
    std::vector<float> v(static_cast<size_t>(n));
    for (float& x : v) {
        rng_state = rng_state * 1664525u + 1013904223u;
        x = low + (high - low) * float(rng_state >> 8) / float(1u << 24);
    }
    return v;
}

static bool close(const std::vector<float>& got, const std::vector<double>& want, double tolerance) {
    if (got.size() != want.size()) {
        return false;
    }
    for (size_t i = 0; i < got.size(); ++i) {
        if (!(std::abs(got[i] - want[i]) <= tolerance * (1 + std::abs(want[i])))) {
            std::fprintf(stderr, "  [%zu] = %.8g, want %.8g\n", i, got[i], want[i]);
            return false;
        }
    }
    return true;
}

// (v - mean) / sqrt(var + eps) over consecutive groups of `size` values.
static std::vector<double> standardized(const std::vector<float>& v, size_t size, double eps) {
    std::vector<double> out;
    for (size_t g = 0; g < v.size(); g += size) {
        double m = 0, s = 0;
        for (size_t i = 0; i < size; ++i) m += v[g + i];
        m /= double(size);
        for (size_t i = 0; i < size; ++i) s += (v[g + i] - m) * (v[g + i] - m);
        s /= double(size);
        for (size_t i = 0; i < size; ++i) out.push_back((v[g + i] - m) / std::sqrt(s + eps));
    }
    return out;
}

static void check_device(mf::Device device) {
    const auto on = [&](const std::vector<float>& v, mf::Shape s) { return mf::to(mf::tensor(v, s), device); };
    // layer_norm and rms_norm over the last axis, with weight and bias
    const std::vector<float> xv = values(6 * 40, -3, 3), wv = values(40, 0.5f, 1.5f), bv = values(40, -1, 1);
    const Tensor x = on(xv, {6, 40}), w = on(wv, {40}), b = on(bv, {40});
    std::vector<double> want = standardized(xv, 40, 1e-5);
    for (size_t i = 0; i < want.size(); ++i) want[i] = want[i] * wv[i % 40] + bv[i % 40];
    CHECK(close(mf::to_vector(mf::layer_norm(x, {40}, &w, &b)), want, 1e-4));
    std::vector<double> rms;
    for (size_t r = 0; r < 6; ++r) {
        double s = 0;
        for (size_t i = 0; i < 40; ++i) s += double(xv[r * 40 + i]) * xv[r * 40 + i];
        for (size_t i = 0; i < 40; ++i) rms.push_back(xv[r * 40 + i] / std::sqrt(s / 40 + 1e-5) * wv[i]);
    }
    CHECK(close(mf::to_vector(mf::rms_norm(x, {40}, &w)), rms, 1e-4));

    // group_norm: [2, 4, 3] in 2 groups = standardize runs of 2 * 3; instance_norm: runs of 3
    const std::vector<float> gv = values(24, -2, 2);
    const Tensor g = on(gv, {2, 4, 3});
    CHECK(close(mf::to_vector(mf::group_norm(g, 2)), standardized(gv, 6, 1e-5), 1e-4));
    CHECK(close(mf::to_vector(mf::instance_norm(g)), standardized(gv, 3, 1e-5), 1e-4));

    // batch_norm in training: per channel over batch and spatial axes; the running statistics move.
    Tensor running_mean = on({0, 0, 0, 0}, {4}), running_var = on({1, 1, 1, 1}, {4});
    const Tensor y = mf::batch_norm(g, running_mean, running_var, nullptr, nullptr, true, 0.5f);
    std::vector<double> bn(24);
    for (int c = 0; c < 4; ++c) {
        std::vector<float> channel;
        for (int n = 0; n < 2; ++n) for (int s = 0; s < 3; ++s) channel.push_back(gv[size_t(n * 12 + c * 3 + s)]);
        const std::vector<double> z = standardized(channel, 6, 1e-5);
        double m = 0, var = 0;
        for (float v : channel) m += v;
        m /= 6;
        for (float v : channel) var += (v - m) * (v - m);
        CHECK(std::abs(mf::to_vector(running_mean)[size_t(c)] - 0.5 * m) < 1e-5);
        CHECK(std::abs(mf::to_vector(running_var)[size_t(c)] - (0.5 + 0.5 * var / 5)) < 1e-5);
        for (int n = 0; n < 2; ++n) for (int s = 0; s < 3; ++s) bn[size_t(n * 12 + c * 3 + s)] = z[size_t(n * 3 + s)];
    }
    CHECK(close(mf::to_vector(y), bn, 1e-4));
    const Tensor eval = mf::batch_norm(g, running_mean, running_var, nullptr, nullptr, false);
    CHECK(eval.shape == g.shape);

    // losses of two tensors
    const std::vector<float> iv = {0.5f, -1, 3, 0}, tv = {1, 1, 0.5f, 0};
    const Tensor in = on(iv, {4}), tg = on(tv, {4});
    CHECK(close(mf::to_vector(mf::mse_loss(in, tg)), {(0.25 + 4 + 6.25) / 4}, 1e-6));
    CHECK(close(mf::to_vector(mf::huber_loss(in, tg, mf::Reduction::sum)), {0.125 + 1.5 + 2.0}, 1e-6));
    CHECK(close(mf::to_vector(mf::smooth_l1_loss(in, tg, mf::Reduction::none, 2)), {0.0625, 1.0, 1.5, 0}, 1e-6));
    std::vector<double> bce;
    for (size_t i = 0; i < 4; ++i) {
        const double p = 1 / (1 + std::exp(-double(iv[i])));
        const double t = std::min(1.0, std::abs(double(tv[i])));
        bce.push_back(-(t * std::log(p) + (1 - t) * std::log(1 - p)));
    }
    const Tensor probs = on({1, 1, 0.5f, 0}, {4});
    CHECK(close(mf::to_vector(mf::bce_with_logits(in, probs, mf::Reduction::none)), bce, 1e-6));
    const Tensor logq = on({std::log(0.25f), std::log(0.75f)}, {2}), p = on({0.5f, 0.5f}, {2});
    CHECK(close(mf::to_vector(mf::kl_div(logq, p, mf::Reduction::sum)),
                {0.5 * std::log(0.5 / 0.25) + 0.5 * std::log(0.5 / 0.75)}, 1e-6));
    CHECK(close(mf::to_vector(mf::kl_div(logq, on({0, 1}, {2}), mf::Reduction::none)), {0, -std::log(0.75)}, 1e-6));
    const std::vector<float> plain = mf::to_vector(mf::kl_div(logq, p, mf::Reduction::sum));
    CHECK(close(mf::to_vector(mf::kl_div(logq, mf::log(p), mf::Reduction::sum, true)), {plain[0]}, 1e-6));
}

static void check_labels() {
    const Tensor logits = mf::tensor({2, 1, 0.1f, 0.5f, 2.5f, 0.3f}, {2, 3});
    const Tensor labels = mf::int_tensor({0, 2}, {2});
    const auto lse = [](double a, double b, double c) { return std::log(std::exp(a) + std::exp(b) + std::exp(c)); };
    const double l0 = lse(2, 1, 0.1) - 2, l1 = lse(0.5, 2.5, 0.3) - 0.3;
    CHECK(close(mf::to_vector(mf::cross_entropy(logits, labels)), {(l0 + l1) / 2}, 1e-6));
    CHECK(close(mf::to_vector(mf::cross_entropy(logits, labels, mf::Reduction::none)), {l0, l1}, 1e-6));
    const double s0 = lse(2, 1, 0.1) - (2 + 1 + 0.1) / 3, s1 = lse(0.5, 2.5, 0.3) - (0.5 + 2.5 + 0.3) / 3;
    CHECK(close(mf::to_vector(mf::cross_entropy(logits, labels, mf::Reduction::sum, 0.2f)),
                {0.8 * (l0 + l1) + 0.2 * (s0 + s1)}, 1e-6));
    CHECK(close(mf::to_vector(mf::nll_loss(mf::log_softmax(logits, 1), labels)), {(l0 + l1) / 2}, 1e-6));
    CHECK(mf::to_vector(mf::accuracy(logits, mf::int_tensor({0, 1}, {2}, mf::DType::i32)))[0] == 1);
    CHECK(mf::to_vector(mf::accuracy(logits, labels))[0] == 0.5f);

    CHECK(throws([&] { mf::cross_entropy(logits, mf::int_tensor({0, 3}, {2})); }));
    CHECK(throws([&] { mf::cross_entropy(logits, mf::int_tensor({0}, {1})); }));
    CHECK(throws([&] { mf::layer_norm(logits, {2}); }));
    CHECK(throws([&] { mf::group_norm(mf::tensor(values(12, 0, 1), {1, 4, 3}), 3); }));
    CHECK(throws([&] { mf::mse_loss(logits, mf::tensor({1}, {1})); }));
    CHECK(throws([&] { mf::huber_loss(logits, logits, mf::Reduction::mean, 0); }));
}

int main() {
    check_labels();
    check_device(mf::cpu());
    int gpus = 0;
    for (mf::Device device : mf::list_devices()) {
        if (device.kind == mf::DeviceKind::cpu) {
            continue;
        }
        try {
            check_device(device);
            ++gpus;
        } catch (const std::runtime_error& e) {
            std::fprintf(stderr, "skipping %s: %s\n", mf::name(device).c_str(), e.what());
        }
    }
    if (failures == 0) {
        std::printf("nn: all checks passed (cpu, %d GPU%s)\n", gpus, gpus == 1 ? "" : "s");
    }
    return failures == 0 ? 0 : 1;
}

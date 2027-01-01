// Autograd: every differentiable op's gradient against central finite differences on the CPU, and the same
// gradients computed on every GPU against the CPU's. Public header only.
#include <mensurflow.hpp>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace mf = mensurflow;
using mf::Shape;
using mf::Tensor;
using mf::Var;

static int failures = 0;

#define CHECK(condition)                                                                           \
    do {                                                                                           \
        if (!(condition)) {                                                                        \
            std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #condition);     \
            ++failures;                                                                            \
        }                                                                                          \
    } while (0)

static uint32_t rng_state = 7;
static float uniform() {
    rng_state = rng_state * 1664525u + 1013904223u;
    return -1 + 2 * float(rng_state >> 8) / float(1u << 24);
}

// Values away from 0 (kinks of relu, abs, ...) or, for log and the like, in [0.5, 2].
static std::vector<float> values(const Shape& shape, bool positive) {
    std::vector<float> v(size_t(mf::numel(shape)));
    for (float& x : v) {
        const float u = uniform();
        x = positive ? 1.25f + 0.75f * u : (u < 0 ? -1.0f : 1.0f) * (0.15f + 0.85f * std::abs(u));
    }
    return v;
}

struct Case {
    const char* name;
    std::vector<Shape> shapes; // one param per shape
    std::function<Var(const std::vector<Var>&)> f;
    bool positive = false;
};

static Tensor labels(mf::Device d) { return mf::to(mf::int_tensor({2, 0, 3, 1, 2}, {5}), d); }
static Tensor indices(mf::Device d) { return mf::to(mf::int_tensor({1, 3, 1, 0, 3, 3}, {2, 3}), d); }

static std::vector<Case> cases(mf::Device d) {
    using namespace mf;
    auto t = [d](std::vector<float> v, Shape s) { return constant(to(tensor(std::move(v), std::move(s)), d)); };
    return {
        {"add broadcast", {{3, 4}, {4}}, [](auto& p) { return p[0] + p[1]; }},
        {"sub", {{3, 4}, {3, 1}}, [](auto& p) { return p[0] - p[1]; }},
        {"mul broadcast", {{2, 3, 4}, {3, 1}}, [](auto& p) { return p[0] * p[1]; }},
        {"div", {{3, 4}, {4}}, [](auto& p) { return p[0] / p[1]; }, true},
        {"maximum", {{3, 4}, {3, 4}}, [](auto& p) { return maximum(p[0], p[1]); }},
        {"scalars", {{3, 4}}, [](auto& p) { return (p[0] * 3.0f + 1.0f) / 2.0f - 0.5f; }},
        {"pow", {{3, 4}}, [](auto& p) { return pow(p[0], 2.5f); }, true},
        {"exp log sqrt rsqrt", {{3, 4}}, [](auto& p) { return exp(p[0]) + log(p[0]) + sqrt(p[0]) + rsqrt(p[0]); }, true},
        {"square abs neg", {{3, 4}}, [](auto& p) { return square(p[0]) + abs(p[0]) - p[0]; }},
        {"sin cos tanh sigmoid", {{3, 4}}, [](auto& p) { return sin(p[0]) * cos(p[0]) + tanh(p[0]) + sigmoid(p[0]); }},
        {"relu leaky", {{3, 4}}, [](auto& p) { return relu(p[0]) + leaky_relu(p[0], 0.2f); }},
        {"gelu", {{3, 4}}, [](auto& p) { return gelu(p[0]) + gelu(p[0], true); }},
        {"silu softplus", {{3, 4}}, [](auto& p) { return silu(p[0]) + softplus(p[0], 2.0f); }},
        {"clamp", {{3, 4}}, [](auto& p) { return clamp(p[0], -0.6f, 0.7f); }},
        {"sum axes", {{2, 3, 4}}, [](auto& p) { return sum(p[0], {0, 2}) + sum(p[0], {}, false) * 0.5f; }},
        {"mean keepdim", {{2, 3, 4}}, [](auto& p) { return mean(p[0], 1, true) * p[0]; }},
        {"max", {{3, 5}}, [](auto& p) { return max(p[0], 1) + max(p[0], {}, false); }},
        {"logsumexp", {{3, 5}}, [](auto& p) { return logsumexp(p[0], 1, true) * 2.0f; }},
        {"reshape transpose", {{2, 6}}, [](auto& p) { return transpose(reshape(p[0], {3, 4}), 0, 1) * 1.0f; }},
        {"permute flatten", {{2, 3, 4}}, [](auto& p) { return flatten(permute(p[0], {2, 0, 1}), 1) * 1.0f; }},
        {"unsqueeze broadcast", {{3}}, [](auto& p) { return broadcast_to(unsqueeze(p[0], 0), {4, 3}) * 1.0f; }},
        {"slice select", {{4, 6}}, [](auto& p) { return slice(p[0], 1, 1, 6, 2) + unsqueeze(select(p[0], 1, 2), 1); }},
        {"concat stack", {{2, 3}, {1, 3}}, [](auto& p) { return stack({concat({p[0], p[1]}, 0), concat({p[1], p[0]}, 0)}, 1); }},
        {"gather", {{3, 4}}, [d](auto& p) { return gather(p[0], to(int_tensor({0, 3, 3, 1, 2, 0}, {3, 2}), d), 1); }},
        {"embedding", {{4, 3}}, [d](auto& p) { return embedding(p[0], indices(d)); }},
        {"matmul", {{3, 4}, {4, 5}}, [](auto& p) { return matmul(p[0], p[1]); }},
        {"matmul batched", {{2, 3, 4}, {2, 4, 2}}, [](auto& p) { return matmul(p[0], p[1]); }},
        {"matmul vector", {{4}, {4, 3}}, [](auto& p) { return matmul(p[0], p[1]); }},
        {"matmul rows", {{2, 3, 4}, {4, 2}}, [](auto& p) { return matmul(p[0], p[1]); }},
        {"gemm trans", {{4, 3}, {5, 4}, {5}},
         [](auto& p) { return gemm(p[0], p[1], &p[2], {.alpha = 0.5f, .beta = 2, .trans_a = true, .trans_b = true}); }},
        {"gemm", {{3, 4}, {4, 5}, {3, 5}}, [](auto& p) { return gemm(p[0], p[1], &p[2], {.alpha = 1.5f, .beta = 1}); }},
        {"linear", {{2, 3, 4}, {5, 4}, {5}}, [](auto& p) { return linear(p[0], p[1], &p[2]); }},
        {"softmax", {{3, 5}}, [](auto& p) { return softmax(p[0], 1) + softmax(p[0], 0); }},
        {"log_softmax", {{3, 5}}, [](auto& p) { return log_softmax(p[0], -1); }},
        {"layer_norm", {{3, 2, 4}, {2, 4}, {2, 4}}, [](auto& p) { return layer_norm(p[0], {2, 4}, &p[1], &p[2]); }},
        {"rms_norm", {{3, 5}, {5}}, [](auto& p) { return rms_norm(p[0], {5}, &p[1]); }},
        {"dropout", {{4, 5}}, [](auto& p) { return dropout(p[0], 0.3f, true, 11); }},
        {"attention causal", {{2, 3, 4}, {2, 5, 4}, {2, 5, 3}}, [](auto& p) { return attention(p[0], p[1], p[2], true); }},
        {"attention", {{4, 4}, {4, 4}, {4, 2}}, [](auto& p) { return attention(p[0], p[1], p[2], false, 0.7f); }},
        {"conv2d", {{2, 2, 5, 6}, {3, 2, 3, 3}, {3}}, [](auto& p) { return conv2d(p[0], p[1], &p[2], {2, 1}, {1, 1}, {1, 2}); }},
        {"conv2d plain", {{1, 3, 4, 4}, {2, 3, 2, 2}}, [](auto& p) { return conv2d(p[0], p[1]); }},
        {"max_pool2d", {{2, 2, 5, 5}}, [](auto& p) { return max_pool2d(p[0], {2, 2}, {2, 2}, {1, 1}); }},
        {"avg_pool2d", {{2, 2, 5, 6}}, [](auto& p) { return avg_pool2d(p[0], {3, 2}, {2, 2}, {1, 0}); }},
        {"mse_loss", {{4, 3}, {4, 3}}, [](auto& p) { return mse_loss(p[0], p[1]); }},
        {"mse_loss none", {{4, 3}, {4, 3}}, [](auto& p) { return mse_loss(p[0], p[1], Reduction::none); }},
        {"bce_with_logits", {{4, 3}, {4, 3}}, [](auto& p) { return bce_with_logits(p[0], sigmoid(p[1]), Reduction::sum); }},
        {"cross_entropy", {{5, 4}}, [d](auto& p) { return cross_entropy(p[0], labels(d), Reduction::mean, 0.1f); }},
        {"cross_entropy none", {{5, 4}}, [d](auto& p) { return cross_entropy(p[0], labels(d), Reduction::none); }},
        {"nll_loss", {{5, 4}}, [d](auto& p) { return nll_loss(log_softmax(p[0], 1), labels(d)); }},
        {"shared input", {{3, 3}}, [](auto& p) { return matmul(p[0], p[0]) + p[0] * p[0]; }},
        {"mlp", {{4, 3}, {3, 5}, {5}, {5, 2}},
         [t](auto& p) { return mse_loss(matmul(tanh(matmul(p[0], p[1]) + p[2]), p[3]), t(std::vector<float>(8, 0.3f), {4, 2})); }},
    };
}

// The loss the checks differentiate: sum(f(params) * r) with fixed random r, so every output element matters.
static float loss_of(const Case& c, const std::vector<Var>& params, const Tensor& r) {
    mf::NoGrad no;
    return mf::item(mf::sum(mf::mul(mf::value(c.f(params)), r)));
}

// The gradient of each param on `device`.
static std::vector<std::vector<float>> grads_on(const Case& c, const std::vector<std::vector<float>>& inputs,
                                                const std::vector<float>& r_values, mf::Device device,
                                                std::vector<Var>* params_out = nullptr, Tensor* r_out = nullptr) {
    std::vector<Var> params;
    for (size_t i = 0; i < inputs.size(); ++i) {
        params.push_back(mf::param(mf::to(mf::tensor(inputs[i], c.shapes[i]), device)));
    }
    const Var out = c.f(params);
    const Tensor r = mf::to(mf::tensor(r_values, mf::value(out).shape), device);
    mf::backward(mf::sum(mf::mul(out, mf::constant(r))));
    std::vector<std::vector<float>> grads;
    for (const Var& p : params) {
        const Tensor g = mf::grad(p);
        grads.push_back(g.storage ? mf::to_vector(mf::to(g, mf::cpu())) : std::vector<float>());
        CHECK(!g.storage || mf::device_of(g) == device);
    }
    if (params_out) {
        *params_out = params;
        *r_out = r;
    }
    return grads;
}

static bool near(float got, float want, double tolerance) {
    return std::abs(got - want) <= tolerance * (1 + std::abs(want));
}

// c on the CPU; on_gpus the same case built for each GPU (its constants made there).
static void check_case(const Case& c, const std::vector<std::pair<mf::Device, Case>>& on_gpus) {
    std::vector<std::vector<float>> inputs;
    for (const Shape& s : c.shapes) {
        inputs.push_back(values(s, c.positive));
    }
    Shape out_shape;
    {
        std::vector<Var> probe;
        for (size_t i = 0; i < inputs.size(); ++i) {
            probe.push_back(mf::constant(mf::tensor(inputs[i], c.shapes[i])));
        }
        out_shape = mf::value(c.f(probe)).shape;
    }
    const std::vector<float> r_values = values(out_shape, false);

    std::vector<Var> params;
    Tensor r;
    const auto cpu_grads = grads_on(c, inputs, r_values, mf::cpu(), &params, &r);
    // Central differences, one element at a time, on the CPU.
    const float h = 1e-3f;
    for (size_t i = 0; i < params.size(); ++i) {
        CHECK(cpu_grads[i].size() == inputs[i].size());
        for (size_t e = 0; e < inputs[i].size() && e < cpu_grads[i].size(); ++e) {
            std::vector<float> plus = inputs[i], minus = inputs[i];
            plus[e] += h;
            minus[e] -= h;
            std::vector<Var> p = params;
            p[i] = mf::constant(mf::tensor(plus, c.shapes[i]));
            const float up = loss_of(c, p, r);
            p[i] = mf::constant(mf::tensor(minus, c.shapes[i]));
            const float down = loss_of(c, p, r);
            const float want = (up - down) / (2 * h);
            if (!near(cpu_grads[i][e], want, 2e-2)) {
                std::fprintf(stderr, "%s: param %zu [%zu] = %.6g, finite difference %.6g\n", c.name, i, e,
                             cpu_grads[i][e], want);
                ++failures;
                break;
            }
        }
    }
    for (const auto& [d, gc] : on_gpus) {
        const auto got = grads_on(gc, inputs, r_values, d);
        for (size_t i = 0; i < got.size(); ++i) {
            for (size_t e = 0; e < got[i].size(); ++e) {
                if (!near(got[i][e], cpu_grads[i][e], 1e-3)) {
                    std::fprintf(stderr, "%s on %s: param %zu [%zu] = %.6g, CPU %.6g\n", c.name, mf::name(d).c_str(), i,
                                 e, got[i][e], cpu_grads[i][e]);
                    ++failures;
                    break;
                }
            }
        }
    }
}

static void check_api() {
    using namespace mf;
    // Gradients add up until zero_grad; backward frees the records, so a second one throws.
    Var w = param(tensor({1, 2, 3}, {3}));
    Var loss = sum(w * w);
    backward(loss);
    CHECK(to_vector(grad(w)) == (std::vector<float>{2, 4, 6}));
    backward(sum(w * 3.0f));
    CHECK(to_vector(grad(w)) == (std::vector<float>{5, 7, 9}));
    bool threw = false;
    try {
        backward(loss);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    CHECK(threw);
    zero_grad({w});
    CHECK(!grad(w).storage);
    // NoGrad records nothing; constants get no gradient; a non-scalar loss needs a seed.
    {
        NoGrad no;
        CHECK(!requires_grad(w * w));
    }
    Var c = constant(tensor({1, 1, 1}, {3}));
    backward(sum(w * c));
    CHECK(!grad(c).storage);
    threw = false;
    try {
        backward(w * c);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    CHECK(threw);
    // A few sgd steps on (w - 1)² bring w toward 1.
    zero_grad({w});
    for (int step = 0; step < 50; ++step) {
        zero_grad({w});
        backward(sum(square(add(w, -1.0f))));
        sgd_step({w}, 0.1f);
    }
    for (float v : to_vector(value(w))) {
        CHECK(std::abs(v - 1) < 1e-3);
    }
    // Adam on the same.
    Var u = param(tensor({4, -2}, {2}));
    Adam adam = {.lr = 0.1f};
    for (int step = 0; step < 300; ++step) {
        zero_grad({u});
        backward(sum(square(add(u, -1.0f))));
        adam_step({u}, adam);
    }
    for (float v : to_vector(value(u))) {
        CHECK(std::abs(v - 1) < 1e-2);
    }
}

int main() {
    std::vector<mf::Device> gpus;
    for (mf::Device d : mf::list_devices()) {
        if (d.kind != mf::DeviceKind::cpu) {
            gpus.push_back(d);
        }
    }
    check_api();
    std::vector<std::vector<Case>> gpu_cases;
    for (mf::Device d : gpus) {
        gpu_cases.push_back(cases(d));
    }
    int count = 0;
    const std::vector<Case> cpu_cases = cases(mf::cpu());
    for (size_t i = 0; i < cpu_cases.size(); ++i) {
        const Case& c = cpu_cases[i];
        std::vector<std::pair<mf::Device, Case>> on_gpus;
        for (size_t g = 0; g < gpus.size(); ++g) {
            on_gpus.push_back({gpus[g], gpu_cases[g][i]});
        }
        try {
            check_case(c, on_gpus);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "%s: threw %s\n", c.name, e.what());
            ++failures;
        }
        ++count;
    }
    std::printf("autograd: %d cases on the CPU and %zu GPU device%s, %d failure%s\n", count, gpus.size(),
                gpus.size() == 1 ? "" : "s", failures, failures == 1 ? "" : "s");
    return failures == 0 ? 0 : 1;
}

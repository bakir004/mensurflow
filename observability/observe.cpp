// Runner behind the observability dashboard. It uses only the public mensurflow API (plus the trace
// hook) and prints JSON on stdout; observability/serve.py calls it for each request.
//
//   observe list
//       devices, whether tracing is compiled in, and every op with its size unit, default sizes and
//       per-device support (each op is tried once at a tiny size on each device).
//   observe run --op NAME --device cpu:0 [--execution auto|cpu|gpu] [--sizes 1024,65536]
//               [--min-time 0.25 | --repeat N] [--kernel-calls 10] [--check 0|1]
//       times the op at each size: a warm-up call, then either as many calls as fit in min-time
//       seconds or exactly N calls (--repeat), back to back; reports the median (also mean, p10,
//       p90, min, max). Every timed call reads one element of the result, which waits for a GPU
//       to finish. Then, with tracing compiled in, --kernel-calls more calls run with the trace
//       hook installed: the median of their `kernel` spans (kernel_ms) and of their GPU
//       timestamps (gpu_ms) is the time of the kernel alone. --check 1 on a GPU also runs the op on
//       the CPU and reports the largest difference.
//   observe call --op NAME --device cpu:0 [--execution ...] [--size N] [--calls 25]
//       traces single calls: each call gets a "call" span (from entering the op to having its result),
//       split into "<op>()" (the function returning) and "read result" (waiting for the device), with
//       the library's spans inside: the dispatch, the kernel, allocations and copies. Also times the
//       same calls with tracing detached, so the tracing overhead is visible.
//   observe program --name NAME --device cpu:0 [--execution ...] [--iterations 3] [--trace 0|1]
//       runs a demo program from programs/ (see programs/registry.hpp) and returns its trace.
//   observe space --op NAME --device cpu:0 [--execution ...] [--size N]
//       the search space of each tunable kernel call the op makes: its key (input parameters),
//       default settings, and per region the parameters that vary and their values. Measures
//       nothing.
//   observe tune --op NAME --device cpu:0 [--execution ...] [--size N] [--file tuning.txt]
//                [--retune 0|1] [--min-time 0.05] [--search binary|exhaustive|grid]
//                [--give-up 1.3]
//       auto-tunes the op at one size with mf::Tuner (offline, tested): every call it makes to a
//       tunable kernel, with each candidate's time, the chosen and default settings, and the op's
//       time with and without them. grid measures every allowed point of the fixed value lists
//       (the same as exhaustive). While it runs, each measured point is printed to stderr as a line
//       "@progress {json}". With --execution auto it also chooses the device of each call. Results
//       are stored in the file and reused next time.
//
// The thread count comes from OMP_NUM_THREADS, which serve.py sets per request.
#include "mensurflow/mensurflow.hpp"
#include "programs/registry.hpp"
#include "trace_collector.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <limits>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

using namespace mensurflow;
using Clock = std::chrono::steady_clock;

namespace {

// ---- inputs ---------------------------------------------------------------------------------------

std::vector<float> values(std::int64_t n, std::uint32_t seed) {
    std::vector<float> v(static_cast<std::size_t>(std::max<std::int64_t>(n, 0)));
    for (float& x : v) {
        seed = seed * 1664525u + 1013904223u;
        x = 0.1f +
            static_cast<float>(seed >> 8) / 16777216.0f; // [0.1, 1.1): safe for log, sqrt, div
    }
    return v;
}

Tensor rnd(Shape shape, std::uint32_t seed, Device device = {}) {
    return Tensor::from_vector(values(numel(shape), seed), shape, device);
}

Tensor indices(Shape shape, std::int64_t limit, std::uint32_t seed, Device device) {
    std::vector<std::int64_t> v(static_cast<std::size_t>(numel(shape)));
    for (auto& x : v) {
        seed = seed * 1664525u + 1013904223u;
        x = static_cast<std::int64_t>(seed >> 8) % limit;
    }
    return Tensor::from_vector(v, shape, device);
}

// A [rows, 256] matrix with about n elements.
Shape rows_of_256(std::int64_t n) { return {std::max<std::int64_t>(1, n / 256), 256}; }

// ---- op table -------------------------------------------------------------------------------------

struct Case {
    std::vector<Tensor> inputs;
    std::function<Tensor()> run;
    double flops = 0; // 0: memory-bound, rate is GB/s
};

using Make = std::function<Case(std::int64_t size, Device device, Execution execution)>;

struct OpSpec {
    std::string name;
    std::string group;
    std::string unit; // what `size` means
    std::vector<std::int64_t> sizes;
    Make make;
};

const std::vector<std::int64_t> element_sizes = {1 << 10, 1 << 14, 1 << 18,
                                                 1 << 20, 1 << 22, 1 << 24};
const std::vector<std::int64_t> matrix_sizes = {32, 64, 128, 256, 512, 1024};
constexpr const char* elements = "elements";
constexpr const char* side = "matrix side N";

using Unary = Tensor (*)(const Tensor&, Execution);
using Binary = Tensor (*)(const Tensor&, const Tensor&, Execution);

OpSpec unary(const char* name, const char* group, Unary f) {
    return {name, group, elements, element_sizes, [f](std::int64_t n, Device d, Execution e) {
                Tensor x = rnd({n}, 1, d);
                return Case{{x}, [=] { return f(x, e); }};
            }};
}

OpSpec binary(const char* name, const char* group, Binary f) {
    return {name, group, elements, element_sizes, [f](std::int64_t n, Device d, Execution e) {
                Tensor a = rnd({n}, 1, d);
                Tensor b = rnd({n}, 2, d);
                return Case{{a, b}, [=] { return f(a, b, e); }};
            }};
}

using AxisReduce = Tensor (*)(const Tensor&, int, bool, Execution);

OpSpec axis_reduce(const char* name, AxisReduce f) {
    return {name, "reduction", elements, element_sizes, [f](std::int64_t n, Device d, Execution e) {
                Tensor x = rnd(rows_of_256(n), 1, d);
                return Case{{x}, [=] { return f(x, 1, false, e); }};
            }};
}

std::vector<OpSpec> make_ops() {
    std::vector<OpSpec> ops;
    const auto add_op = [&](OpSpec spec) { ops.push_back(std::move(spec)); };

    // BLAS
    add_op({"dot", "blas", elements, element_sizes, [](std::int64_t n, Device d, Execution e) {
                Tensor a = rnd({n}, 1, d), b = rnd({n}, 2, d);
                return Case{{a, b}, [=] { return dot(a, b, e); }, 2.0 * n};
            }});
    add_op({"scal", "blas", elements, element_sizes, [](std::int64_t n, Device d, Execution e) {
                Tensor x = rnd({n}, 1, d);
                return Case{{x}, [=] { return scal(1.5f, x, e); }};
            }});
    add_op(unary("asum", "blas", [](const Tensor& x, Execution e) { return asum(x, e); }));
    add_op(unary("nrm2", "blas", [](const Tensor& x, Execution e) { return nrm2(x, e); }));
    add_op(unary("copy", "blas", [](const Tensor& x, Execution e) { return copy(x, e); }));
    add_op({"matvec", "blas", side, matrix_sizes, [](std::int64_t m, Device d, Execution e) {
                Tensor a = rnd({m, m}, 1, d), x = rnd({m}, 2, d);
                return Case{{a, x}, [=] { return matvec(a, x, e); }, 2.0 * m * m};
            }});
    add_op({"gemv", "blas", side, matrix_sizes, [](std::int64_t m, Device d, Execution e) {
                Tensor a = rnd({m, m}, 1, d), x = rnd({m}, 2, d), y = rnd({m}, 3, d);
                return Case{
                    {a, x, y}, [=] { return gemv(a, x, 1.5f, &y, 0.5f, false, e); }, 2.0 * m * m};
            }});
    add_op({"ger", "blas", side, matrix_sizes, [](std::int64_t m, Device d, Execution e) {
                Tensor x = rnd({m}, 1, d), y = rnd({m}, 2, d), a = rnd({m, m}, 3, d);
                return Case{{x, y, a}, [=] { return ger(1.5f, x, y, &a, e); }, 2.0 * m * m};
            }});
    add_op({"matmul", "blas", side, matrix_sizes, [](std::int64_t m, Device d, Execution e) {
                Tensor a = rnd({m, m}, 1, d), b = rnd({m, m}, 2, d);
                return Case{{a, b}, [=] { return matmul(a, b, e); }, 2.0 * m * m * m};
            }});
    add_op({"gemm", "blas", side, matrix_sizes, [](std::int64_t m, Device d, Execution e) {
                Tensor a = rnd({m, m}, 1, d), b = rnd({m, m}, 2, d), c = rnd({m, m}, 3, d);
                return Case{{a, b, c},
                            [=] { return gemm(a, b, 1.5f, &c, 0.5f, false, true, e); },
                            2.0 * m * m * m};
            }});
    add_op({"gemm_strided_batched",
            "blas",
            "matrix side N (batch 16)",
            {8, 16, 32, 64, 128, 256},
            [](std::int64_t m, Device d, Execution e) {
                Tensor a = rnd({16, m, m}, 1, d), b = rnd({16, m, m}, 2, d);
                return Case{{a, b},
                            [=] {
                                return gemm_strided_batched(a, b, 1.0f, nullptr, 0.0f, false, false,
                                                            e);
                            },
                            16 * 2.0 * m * m * m};
            }});

    // Elementwise, binary
    add_op(binary("add", "elementwise", add));
    add_op(binary("sub", "elementwise", sub));
    add_op(binary("mul", "elementwise", mul));
    add_op(binary("div", "elementwise", div));
    add_op(binary("pow", "elementwise", pow));
    add_op(binary("minimum", "elementwise", minimum));
    add_op(binary("maximum", "elementwise", maximum));
    add_op(binary("eq", "compare", eq));
    add_op(binary("ne", "compare", ne));
    add_op(binary("lt", "compare", lt));
    add_op(binary("le", "compare", le));
    add_op(binary("gt", "compare", gt));
    add_op(binary("ge", "compare", ge));
    add_op(
        {"axpy", "elementwise", elements, element_sizes, [](std::int64_t n, Device d, Execution e) {
             Tensor x = rnd({n}, 1, d), y = rnd({n}, 2, d);
             return Case{{x, y}, [=] { return axpy(1.5f, x, y, e); }, 2.0 * n};
         }});
    add_op({"bias_add", "elementwise", elements, element_sizes,
            [](std::int64_t n, Device d, Execution e) {
                Tensor x = rnd(rows_of_256(n), 1, d), bias = rnd({256}, 2, d);
                return Case{{x, bias}, [=] { return bias_add(x, bias, e); }};
            }});
    add_op({"where", "compare", elements, element_sizes, [](std::int64_t n, Device d, Execution e) {
                Tensor x = rnd({n}, 1, d), y = rnd({n}, 2, d);
                Tensor cond = gt(rnd({n}, 1), rnd({n}, 2), Execution::CPU).to(d);
                return Case{{cond, x, y}, [=] { return where(cond, x, y, e); }};
            }});
    add_op({"clamp", "elementwise", elements, element_sizes,
            [](std::int64_t n, Device d, Execution e) {
                Tensor x = rnd({n}, 1, d);
                return Case{{x}, [=] { return clamp(x, 0.3f, 0.7f, e); }};
            }});
    add_op(
        {"cast", "elementwise", elements, element_sizes, [](std::int64_t n, Device d, Execution e) {
             Tensor x = rnd({n}, 1, d);
             return Case{{x}, [=] { return cast(x, DType::I32, e); }};
         }});

    // Elementwise, unary (math and activations)
    add_op(unary("neg", "elementwise", neg));
    add_op(unary("abs", "elementwise", abs));
    add_op(unary("square", "elementwise", square));
    add_op(unary("sqrt", "elementwise", sqrt));
    add_op(unary("rsqrt", "elementwise", rsqrt));
    add_op(unary("reciprocal", "elementwise", reciprocal));
    add_op(unary("exp", "elementwise", exp));
    add_op(unary("log", "elementwise", log));
    add_op(unary("sin", "elementwise", sin));
    add_op(unary("cos", "elementwise", cos));
    add_op(unary("tanh", "activation", tanh));
    add_op(unary("sigmoid", "activation", sigmoid));
    add_op(unary("relu", "activation", relu));
    add_op(unary("silu", "activation", silu));
    add_op(unary("leaky_relu", "activation",
                 [](const Tensor& x, Execution e) { return leaky_relu(x, 0.01f, e); }));
    add_op(unary("gelu", "activation",
                 [](const Tensor& x, Execution e) { return gelu(x, false, e); }));
    add_op(
        unary("elu", "activation", [](const Tensor& x, Execution e) { return elu(x, 1.0f, e); }));
    add_op(unary("softplus", "activation",
                 [](const Tensor& x, Execution e) { return softplus(x, 1.0f, 20.0f, e); }));
    add_op(binary("relu_backward", "activation", relu_backward));
    add_op(binary("sigmoid_backward", "activation", sigmoid_backward));
    add_op(binary("tanh_backward", "activation", tanh_backward));
    add_op(binary("silu_backward", "activation", silu_backward));
    add_op(binary("gelu_backward", "activation", [](const Tensor& x, const Tensor& g, Execution e) {
        return gelu_backward(x, g, false, e);
    }));

    // Reductions
    add_op(unary("sum", "reduction", [](const Tensor& x, Execution e) { return sum(x, e); }));
    add_op(unary("mean", "reduction", [](const Tensor& x, Execution e) { return mean(x, e); }));
    add_op(unary("max", "reduction", [](const Tensor& x, Execution e) { return max(x, e); }));
    add_op(unary("min", "reduction", [](const Tensor& x, Execution e) { return min(x, e); }));
    add_op(unary("prod", "reduction", [](const Tensor& x, Execution e) { return prod(x, e); }));
    add_op(axis_reduce("sum(axis)", sum));
    add_op(axis_reduce("mean(axis)", mean));
    add_op(axis_reduce("max(axis)", max));
    add_op(axis_reduce("min(axis)", min));
    add_op(axis_reduce("prod(axis)", prod));
    add_op(
        {"argmax", "reduction", elements, element_sizes, [](std::int64_t n, Device d, Execution e) {
             Tensor x = rnd(rows_of_256(n), 1, d);
             return Case{{x}, [=] { return argmax(x, -1, e); }};
         }});

    // Movement
    add_op(
        {"concat", "movement", elements, element_sizes, [](std::int64_t n, Device d, Execution e) {
             Tensor a = rnd(rows_of_256(n / 2), 1, d), b = rnd(rows_of_256(n / 2), 2, d);
             return Case{{a, b}, [=] { return concat({a, b}, 0, e); }};
         }});
    add_op({"split", "movement", elements, element_sizes, [](std::int64_t n, Device d, Execution) {
                Tensor x = rnd(rows_of_256(n), 1, d);
                return Case{{x}, [=] { return split(x, std::int64_t{64}, 1)[0]; }};
            }});
    add_op({"pad", "movement", elements, element_sizes, [](std::int64_t n, Device d, Execution e) {
                Tensor x = rnd(rows_of_256(n), 1, d);
                return Case{{x}, [=] { return pad(x, {1, 1, 1, 1}, 0.0f, e); }};
            }});
    add_op(
        {"gather", "movement", elements, element_sizes, [](std::int64_t n, Device d, Execution e) {
             const Shape shape = rows_of_256(n);
             Tensor x = rnd(shape, 1, d), idx = indices(shape, 256, 7, d);
             return Case{{x, idx}, [=] { return gather(x, idx, 1, e); }};
         }});
    add_op({"index_select", "movement", elements, element_sizes,
            [](std::int64_t n, Device d, Execution e) {
                const Shape shape = rows_of_256(n);
                Tensor x = rnd(shape, 1, d), idx = indices({shape[0]}, shape[0], 7, d);
                return Case{{x, idx}, [=] { return index_select(x, idx, 0, e); }};
            }});

    // Indexing
    add_op({"one_hot", "indexing", "output elements", element_sizes,
            [](std::int64_t n, Device d, Execution e) {
                Tensor idx = indices({std::max<std::int64_t>(1, n / 16)}, 16, 7, d);
                return Case{{idx}, [=] { return one_hot(idx, 16, e); }};
            }});
    add_op({"embedding", "indexing", "output elements", element_sizes,
            [](std::int64_t n, Device d, Execution e) {
                Tensor w = rnd({1024, 64}, 1, d);
                Tensor idx = indices({std::max<std::int64_t>(1, n / 64)}, 1024, 7, d);
                return Case{{w, idx}, [=] { return embedding(w, idx, e); }};
            }});
    add_op({"embedding_backward", "indexing", "gradient elements", element_sizes,
            [](std::int64_t n, Device d, Execution e) {
                const std::int64_t count = std::max<std::int64_t>(1, n / 64);
                Tensor g = rnd({count, 64}, 1, d), idx = indices({count}, 1024, 7, d);
                return Case{{g, idx}, [=] { return embedding_backward(g, idx, 1024, e); }};
            }});

    // Random
    add_op({"uniform", "random", elements, element_sizes, [](std::int64_t n, Device, Execution e) {
                return Case{{}, [=] { return uniform({n}, 0.0f, 1.0f, 42, 0, e); }};
            }});
    add_op({"normal", "random", elements, element_sizes, [](std::int64_t n, Device, Execution e) {
                return Case{{}, [=] { return normal({n}, 0.0f, 1.0f, 42, 0, e); }};
            }});
    add_op(
        {"bernoulli", "random", elements, element_sizes, [](std::int64_t n, Device, Execution e) {
             return Case{{}, [=] { return bernoulli({n}, 0.5f, 42, 0, e); }};
         }});
    add_op(
        {"dropout", "random", elements, element_sizes, [](std::int64_t n, Device d, Execution e) {
             Tensor x = rnd({n}, 1, d);
             return Case{{x}, [=] { return dropout(x, 0.5f, true, 42, 0, e).output; }};
         }});
    add_op({"dropout_backward", "random", elements, element_sizes,
            [](std::int64_t n, Device d, Execution e) {
                Tensor g = rnd({n}, 1, d);
                Tensor mask = dropout(rnd({n}, 2), 0.5f, true, 42, 0, Execution::CPU).mask.to(d);
                return Case{{g, mask}, [=] { return dropout_backward(g, mask, 0.5f, true, e); }};
            }});
    // Softmax and losses: [rows, 1000] logits (a 1000-class head) and per-element losses.
    const auto classes_1000 = [](std::int64_t n) {
        return Shape{std::max<std::int64_t>(1, n / 1000), 1000};
    };
    add_op({"softmax", "softmax & loss", elements, element_sizes,
            [classes_1000](std::int64_t n, Device d, Execution e) {
                Tensor x = rnd(classes_1000(n), 1, d);
                return Case{{x}, [=] { return softmax(x, -1, e); }};
            }});
    add_op({"log_softmax", "softmax & loss", elements, element_sizes,
            [classes_1000](std::int64_t n, Device d, Execution e) {
                Tensor x = rnd(classes_1000(n), 1, d);
                return Case{{x}, [=] { return log_softmax(x, -1, e); }};
            }});
    add_op({"softmax_backward", "softmax & loss", elements, element_sizes,
            [classes_1000](std::int64_t n, Device d, Execution e) {
                Tensor y = softmax(rnd(classes_1000(n), 1), -1, Execution::CPU).to(d);
                Tensor g = rnd(classes_1000(n), 2, d);
                return Case{{y, g}, [=] { return softmax_backward(y, g, -1, e); }};
            }});
    add_op({"log_softmax_backward", "softmax & loss", elements, element_sizes,
            [classes_1000](std::int64_t n, Device d, Execution e) {
                Tensor y = log_softmax(rnd(classes_1000(n), 1), -1, Execution::CPU).to(d);
                Tensor g = rnd(classes_1000(n), 2, d);
                return Case{{y, g}, [=] { return log_softmax_backward(y, g, -1, e); }};
            }});
    add_op({"cross_entropy", "softmax & loss", elements, element_sizes,
            [classes_1000](std::int64_t n, Device d, Execution e) {
                const Shape shape = classes_1000(n);
                Tensor x = rnd(shape, 1, d), labels = indices({shape[0]}, shape[1], 7, d);
                return Case{{x, labels},
                            [=] { return cross_entropy(x, labels, Reduction::Mean, e); }};
            }});
    add_op({"cross_entropy_backward", "softmax & loss", elements, element_sizes,
            [classes_1000](std::int64_t n, Device d, Execution e) {
                const Shape shape = classes_1000(n);
                Tensor x = rnd(shape, 1, d), labels = indices({shape[0]}, shape[1], 7, d);
                Tensor g = Tensor::ones({}, DType::F32, d);
                return Case{{x, labels, g}, [=] {
                                return cross_entropy_backward(x, labels, g, Reduction::Mean, e);
                            }};
            }});
    add_op({"mse_loss", "softmax & loss", elements, element_sizes,
            [](std::int64_t n, Device d, Execution e) {
                Tensor x = rnd({n}, 1, d), t = rnd({n}, 2, d);
                return Case{{x, t}, [=] { return mse_loss(x, t, Reduction::Mean, e); }};
            }});
    add_op({"mse_loss_backward", "softmax & loss", elements, element_sizes,
            [](std::int64_t n, Device d, Execution e) {
                Tensor x = rnd({n}, 1, d), t = rnd({n}, 2, d), g = Tensor::ones({}, DType::F32, d);
                return Case{{x, t, g},
                            [=] { return mse_loss_backward(x, t, g, Reduction::Mean, e); }};
            }});
    add_op({"binary_cross_entropy_with_logits", "softmax & loss", elements, element_sizes,
            [](std::int64_t n, Device d, Execution e) {
                Tensor x = rnd({n}, 1, d), t = rnd({n}, 2, d);
                return Case{{x, t}, [=] {
                                return binary_cross_entropy_with_logits(x, t, Reduction::Mean, e);
                            }};
            }});
    add_op({"binary_cross_entropy_with_logits_backward", "softmax & loss", elements, element_sizes,
            [](std::int64_t n, Device d, Execution e) {
                Tensor x = rnd({n}, 1, d), t = rnd({n}, 2, d), g = Tensor::ones({}, DType::F32, d);
                return Case{{x, t, g}, [=] {
                                return binary_cross_entropy_with_logits_backward(
                                    x, t, g, Reduction::Mean, e);
                            }};
            }});
    // Attention: [1, 8, L, 64], causal; size is the sequence length L. Rate: GFLOP/s of the two GEMMs.
    add_op({"attention",
            "attention",
            "sequence length L ([1, 8, L, 64])",
            {64, 128, 256, 512, 1024},
            [](std::int64_t length, Device d, Execution e) {
                Tensor q = rnd({1, 8, length, 64}, 1, d), k = rnd({1, 8, length, 64}, 2, d),
                       v = rnd({1, 8, length, 64}, 3, d);
                return Case{{q, k, v},
                            [=] { return attention(q, k, v, nullptr, true, 0.0f, e); },
                            4.0 * 8 * static_cast<double>(length) * length * 64};
            }});
    return ops;
}

// ---- timing ---------------------------------------------------------------------------------------

// Reads one element, which waits until the op that produced `t` has finished on its device.
void wait_for(const Tensor& t) {
    if (t.defined() && t.numel() > 0) {
        unsigned char buffer[16];
        t.contiguous().view({t.numel()}).slice(0, 0, 1).copy_to_host(buffer);
    }
}

struct Timing {
    std::vector<double> samples_ms; // sorted; at most max_samples of them (the first ones)
    std::int64_t calls = 0;         // every timed call, also those past max_samples
    double total_ms = 0;            // their summed time
    double elapsed_s = 0;           // wall time of the timed loop
    std::int64_t output_bytes = 0;

    double mean_ms() const { return total_ms / static_cast<double>(calls); }
};

// Percentiles come from the first million calls; the mean uses every call.
constexpr std::size_t max_samples = 1000000;

// Calls `run` back to back for `duration` seconds after one warm-up call: as many calls as fit,
// however many that is (at least one, so a call longer than `duration` still gets measured).
// With repeat > 0, exactly that many calls instead.
Timing time_it(const std::function<Tensor()>& run, double duration, std::int64_t repeat = 0) {
    Timing timing;
    Tensor out = run(); // warm-up: first-touch memory, GPU pipeline compilation
    wait_for(out);
    timing.output_bytes = static_cast<std::int64_t>(out.nbytes());
    const auto start = Clock::now();
    do {
        const auto t0 = Clock::now();
        wait_for(run());
        const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        timing.total_ms += ms;
        ++timing.calls;
        if (timing.samples_ms.size() < max_samples) {
            timing.samples_ms.push_back(ms);
        }
        timing.elapsed_s = std::chrono::duration<double>(Clock::now() - start).count();
    } while (repeat > 0 ? timing.calls < repeat : timing.elapsed_s < duration);
    std::sort(timing.samples_ms.begin(), timing.samples_ms.end());
    return timing;
}

double quantile(const std::vector<double>& sorted, double q) {
    const double pos = q * static_cast<double>(sorted.size() - 1);
    const std::size_t lo = static_cast<std::size_t>(pos);
    const std::size_t hi = std::min(lo + 1, sorted.size() - 1);
    return sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - static_cast<double>(lo));
}

// ---- helpers --------------------------------------------------------------------------------------

using observe::json_escape;
using observe::shape_json;

std::string num(double v) {
    if (!std::isfinite(v)) {
        return "null";
    }
    char buffer[32];
    std::snprintf(buffer, sizeof buffer, "%.9g", v);
    return buffer;
}

int threads() {
#ifdef _OPENMP
    return omp_get_max_threads();
#else
    return 1;
#endif
}

Execution parse_execution(const std::string& text, Device device) {
    if (text == "cpu") {
        return Execution::CPU;
    }
    if (text == "gpu") {
        return Execution::GPU;
    }
    if (text == "auto") {
        return Execution::Auto;
    }
    return device.type == DeviceType::CPU ? Execution::CPU : Execution::GPU;
}

std::string execution_label(Execution e) {
    return e == Execution::CPU ? "cpu" : e == Execution::GPU ? "gpu" : "auto";
}

std::vector<std::int64_t> parse_sizes(const std::string& text) {
    std::vector<std::int64_t> sizes;
    std::stringstream stream(text);
    std::string item;
    while (std::getline(stream, item, ',')) {
        if (!item.empty()) {
            sizes.push_back(std::stoll(item));
        }
    }
    return sizes;
}

std::string sizes_json(const std::vector<std::int64_t>& sizes) {
    std::string out = "[";
    for (std::size_t i = 0; i < sizes.size(); ++i) {
        out += (i ? "," : "") + std::to_string(sizes[i]);
    }
    return out + "]";
}

std::map<std::string, std::string> parse_flags(int argc, char** argv) {
    std::map<std::string, std::string> flags;
    for (int i = 2; i + 1 < argc; i += 2) {
        std::string key = argv[i];
        if (key.rfind("--", 0) != 0) {
            throw std::invalid_argument("expected a --flag, got " + key);
        }
        flags[key.substr(2)] = argv[i + 1];
    }
    return flags;
}

std::string get(const std::map<std::string, std::string>& flags, const std::string& key,
                const std::string& fallback) {
    const auto it = flags.find(key);
    return it == flags.end() ? fallback : it->second;
}

const OpSpec& find_op(const std::vector<OpSpec>& ops, const std::string& name) {
    for (const OpSpec& op : ops) {
        if (op.name == name) {
            return op;
        }
    }
    throw std::invalid_argument("unknown op: " + name);
}

std::string header_json() {
    std::string out = "\"tracing\":";
    out += observe::TraceCollector::enabled() ? "true" : "false";
    out += ",\"threads\":" + std::to_string(threads());
    out += ",\"hardware_threads\":" + std::to_string(std::thread::hardware_concurrency());
#ifdef OBSERVE_SCALAR_BUILD
    out += ",\"build\":\"scalar\""; // library compiled without auto-vectorization
#else
    out += ",\"build\":\"simd\"";
#endif
    out += ",\"devices\":[";
    const std::vector<Device> devices = list_devices();
    for (std::size_t i = 0; i < devices.size(); ++i) {
        out += (i ? ",\"" : "\"") + to_string(devices[i]) + "\"";
    }
    return out + "]";
}

// ---- commands -------------------------------------------------------------------------------------

std::string names_json(const std::vector<std::string>& names) {
    std::string out = "[";
    for (std::size_t i = 0; i < names.size(); ++i) {
        out += (i ? ",\"" : "\"") + json_escape(names[i]) + "\"";
    }
    return out + "]";
}

std::string values_json(const TuningValues& values) {
    std::string out = "[";
    for (std::size_t i = 0; i < values.size(); ++i) {
        out += (i ? ",[\"" : "[\"") + json_escape(values[i].first) + "\"," +
               std::to_string(values[i].second) + "]";
    }
    return out + "]";
}

std::string tunable_json() {
    std::string out = "[";
    const std::vector<TunableKernelInfo> kernels = tunable_kernels();
    for (std::size_t i = 0; i < kernels.size(); ++i) {
        const TunableKernelInfo& k = kernels[i];
        out += (i ? "," : "") + std::string("{\"name\":\"") + json_escape(k.name) +
               "\",\"device\":\"" + k.device + "\",\"key\":" + names_json(k.key) +
               ",\"params\":" + names_json(k.params) + "}";
    }
    return out + "]";
}

std::string programs_json(); // below, with the program command

int cmd_list(const std::vector<OpSpec>& ops) {
    std::cout << "{" << header_json() << ",\"tunable\":" << tunable_json()
              << ",\"programs\":" << programs_json() << ",\"ops\":[";
    const std::vector<Device> devices = list_devices();
    for (std::size_t i = 0; i < ops.size(); ++i) {
        const OpSpec& op = ops[i];
        std::cout << (i ? ",\n" : "\n") << "{\"name\":\"" << json_escape(op.name)
                  << "\",\"group\":\"" << op.group << "\",\"unit\":\"" << op.unit
                  << "\",\"sizes\":" << sizes_json(op.sizes) << ",\"support\":{";
        for (std::size_t k = 0; k < devices.size(); ++k) {
            const Device d = devices[k];
            std::string status = "ok";
            try {
                Case c = op.make(op.unit == std::string(elements) ? 4096 : 16, d,
                                 parse_execution("", d));
                wait_for(c.run());
            } catch (const std::exception& error) {
                status = error.what();
            }
            std::cout << (k ? "," : "") << "\"" << to_string(d) << "\":\"" << json_escape(status)
                      << "\"";
        }
        std::cout << "}}";
    }
    std::cout << "]}\n";
    return 0;
}

int cmd_run(const std::vector<OpSpec>& ops, const std::map<std::string, std::string>& flags) {
    const OpSpec& op = find_op(ops, get(flags, "op", ""));
    const Device device = parse_device(get(flags, "device", "cpu:0"));
    const Execution execution = parse_execution(get(flags, "execution", "default"), device);
    const std::string size_text = get(flags, "sizes", "");
    const std::vector<std::int64_t> sizes = size_text.empty() ? op.sizes : parse_sizes(size_text);
    const double min_time = std::stod(get(flags, "min-time", "0.25"));
    const std::int64_t repeat = std::stoll(get(flags, "repeat", "0"));
    const int kernel_calls = std::max(1, std::stoi(get(flags, "kernel-calls", "10")));
    const bool check = get(flags, "check", "0") == "1" && device.type != DeviceType::CPU &&
                       op.group != "random";

    std::cout << "{" << header_json() << ",\"op\":\"" << json_escape(op.name) << "\",\"unit\":\""
              << op.unit << "\",\"device\":\"" << to_string(device) << "\",\"execution\":\""
              << execution_label(execution) << "\",\"results\":[";
    observe::TraceCollector collector;
    collector.stop();
    for (std::size_t i = 0; i < sizes.size(); ++i) {
        const std::int64_t size = sizes[i];
        std::cout << (i ? ",\n" : "\n") << "{\"size\":" << size;
        try {
            Case c = op.make(size, device, execution);
            std::int64_t input_bytes = 0;
            std::string shapes = "[";
            for (std::size_t k = 0; k < c.inputs.size(); ++k) {
                input_bytes += static_cast<std::int64_t>(c.inputs[k].nbytes());
                shapes += (k ? "," : "") + shape_json(c.inputs[k].shape());
            }
            shapes += "]";
            const Timing t = time_it(c.run, min_time, repeat);

            // The kernel alone: traced calls (after timing, so the hook never runs while timed).
            // Each call's `kernel` spans and GPU-lane spans are summed; the medians are reported.
            // op_ms: the outermost spans of each call (entering the library to returning), which
            // is what a PyTorch op's profiler time covers.
            std::vector<double> kernel_ms, gpu_ms, op_ms;
            if (observe::TraceCollector::enabled()) {
                for (int k = 0; k < kernel_calls; ++k) {
                    collector.clear();
                    collector.start();
                    wait_for(c.run());
                    collector.stop();
                    double kernel = 0, gpu = 0;
                    bool has_kernel = false, has_gpu = false;
                    for (const observe::Record& r : collector.records()) {
                        const double ms = static_cast<double>(r.end_ns - r.start_ns) / 1e6;
                        if (!r.lane.empty()) {
                            gpu += ms;
                            has_gpu = true;
                        } else if (r.name == "kernel") {
                            kernel += ms;
                            has_kernel = true;
                        }
                    }
                    if (has_kernel) {
                        kernel_ms.push_back(kernel);
                    }
                    if (has_gpu) {
                        gpu_ms.push_back(gpu);
                    }
                    std::vector<observe::Record> host;
                    for (observe::Record& r : collector.records()) {
                        if (r.lane.empty()) {
                            host.push_back(std::move(r));
                        }
                    }
                    std::sort(host.begin(), host.end(), [](const auto& a, const auto& b) {
                        return a.start_ns < b.start_ns ||
                               (a.start_ns == b.start_ns && a.end_ns > b.end_ns);
                    });
                    double outer = 0;
                    std::int64_t covered = std::numeric_limits<std::int64_t>::min();
                    for (const observe::Record& r : host) {
                        if (r.start_ns >= covered) { // not inside the previous outermost span
                            outer += static_cast<double>(r.end_ns - r.start_ns) / 1e6;
                            covered = r.end_ns;
                        }
                    }
                    if (!host.empty()) {
                        op_ms.push_back(outer);
                    }
                }
                std::sort(op_ms.begin(), op_ms.end());
                std::sort(kernel_ms.begin(), kernel_ms.end());
                std::sort(gpu_ms.begin(), gpu_ms.end());
            }

            // The same op on the CPU (same inputs: the builders are deterministic).
            std::string check_json = "null";
            if (check) {
                try {
                    const Device cpu{DeviceType::CPU, 0};
                    Case reference = op.make(size, cpu, Execution::CPU);
                    const Tensor want = reference.run();
                    const Tensor got = c.run();
                    if (want.dtype() == DType::F32 && got.dtype() == DType::F32 &&
                        want.numel() == got.numel()) {
                        const std::vector<float> a = want.contiguous().to_vector<float>();
                        const std::vector<float> b = got.contiguous().to(cpu).to_vector<float>();
                        double max_error = 0, max_value = 0;
                        for (std::size_t i = 0; i < a.size(); ++i) {
                            max_error = std::max(max_error, std::abs(static_cast<double>(a[i]) - b[i]));
                            max_value = std::max(max_value, std::abs(static_cast<double>(a[i])));
                        }
                        const bool ok = max_error <= 1e-3 * std::max(1.0, max_value);
                        check_json = "{\"max_abs_error\":" + num(max_error) +
                                     ",\"max_abs_value\":" + num(max_value) +
                                     ",\"ok\":" + (ok ? "true" : "false") + "}";
                    }
                } catch (const std::exception& error) {
                    check_json = "{\"error\":\"" + json_escape(error.what()) + "\"}";
                }
            }

            const double mean = t.mean_ms();
            const double bytes = static_cast<double>(input_bytes + t.output_bytes);
            const bool compute = c.flops > 0 && op.unit != std::string(elements);
            const double rate =
                compute ? c.flops / (mean * 1e-3) / 1e9 : bytes / (mean * 1e-3) / 1e9;

            std::cout << ",\"inputs\":" << shapes << ",\"bytes\":" << num(bytes)
                      << ",\"flops\":" << num(c.flops) << ",\"calls\":" << t.calls
                      << ",\"measured_s\":" << num(t.elapsed_s) << ",\"mean_ms\":" << num(mean)
                      << ",\"median_ms\":" << num(quantile(t.samples_ms, 0.5))
                      << ",\"min_ms\":" << num(t.samples_ms.front())
                      << ",\"max_ms\":" << num(t.samples_ms.back())
                      << ",\"p10_ms\":" << num(quantile(t.samples_ms, 0.1))
                      << ",\"p90_ms\":" << num(quantile(t.samples_ms, 0.9))
                      << ",\"rate\":" << num(rate) << ",\"rate_unit\":\""
                      << (compute ? "GFLOP/s" : "GB/s") << "\",\"samples_ms\":[";
            const std::size_t step = std::max<std::size_t>(1, t.samples_ms.size() / 200);
            for (std::size_t k = 0; k < t.samples_ms.size(); k += step) {
                std::cout << (k ? "," : "") << num(t.samples_ms[k]);
            }
            std::cout << "],\"kernel_ms\":"
                      << (kernel_ms.empty() ? "null" : num(quantile(kernel_ms, 0.5)))
                      << ",\"gpu_ms\":" << (gpu_ms.empty() ? "null" : num(quantile(gpu_ms, 0.5)))
                      << ",\"op_ms\":" << (op_ms.empty() ? "null" : num(quantile(op_ms, 0.5)))
                      << ",\"check\":" << check_json << ",\"trace\":" << collector.events_json();
        } catch (const std::exception& error) {
            std::cout << ",\"error\":\"" << json_escape(error.what()) << "\"";
        }
        std::cout << "}";
        std::cout.flush();
    }
    std::cout << "]}\n";
    return 0;
}

std::int64_t now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch())
        .count();
}

observe::Record client_span(const std::string& name, std::int64_t start, std::int64_t end) {
    observe::Record r;
    r.name = name;
    r.device = "client";
    r.start_ns = start;
    r.end_ns = end;
    return r;
}

int cmd_call(const std::vector<OpSpec>& ops, const std::map<std::string, std::string>& flags) {
    const OpSpec& op = find_op(ops, get(flags, "op", ""));
    const Device device = parse_device(get(flags, "device", "cpu:0"));
    const Execution execution = parse_execution(get(flags, "execution", "default"), device);
    const std::string size_text = get(flags, "size", "");
    const std::int64_t size =
        size_text.empty() ? op.sizes[op.sizes.size() / 2] : std::stoll(size_text);
    const int calls = std::max(1, std::stoi(get(flags, "calls", "25")));

    Case c = op.make(size, device, execution);
    std::string shapes = "[";
    for (std::size_t k = 0; k < c.inputs.size(); ++k) {
        shapes += (k ? "," : "") + shape_json(c.inputs[k].shape());
    }
    shapes += "]";
    for (int i = 0; i < 3; ++i) {
        wait_for(c.run()); // warm-up
    }

    std::vector<double> untraced;
    for (int i = 0; i < calls; ++i) {
        const std::int64_t t0 = now_ns();
        wait_for(c.run());
        untraced.push_back(static_cast<double>(now_ns() - t0) / 1e6);
    }

    observe::TraceCollector collector;
    collector.stop();
    std::vector<double> traced;
    std::vector<std::string> call_json;
    for (int i = 0; i < calls; ++i) {
        collector.clear();
        collector.start();
        const std::int64_t t0 = now_ns();
        Tensor out = c.run();
        const std::int64_t t1 = now_ns();
        wait_for(out);
        const std::int64_t t2 = now_ns();
        collector.stop();
        collector.add(client_span("call", t0, t2));
        collector.add(client_span(op.name + "()", t0, t1));
        collector.add(client_span("read result", t1, t2));
        traced.push_back(static_cast<double>(t2 - t0) / 1e6);
        call_json.push_back("{\"total_ms\":" + num(traced.back()) +
                            ",\"events\":" + collector.events_json(t0) + "}");
    }
    std::sort(untraced.begin(), untraced.end());
    std::vector<double> sorted = traced;
    std::sort(sorted.begin(), sorted.end());

    std::cout << "{" << header_json() << ",\"op\":\"" << json_escape(op.name) << "\",\"unit\":\""
              << op.unit << "\",\"size\":" << size << ",\"inputs\":" << shapes << ",\"device\":\""
              << to_string(device) << "\",\"execution\":\"" << execution_label(execution)
              << "\",\"untraced_median_ms\":" << num(quantile(untraced, 0.5))
              << ",\"traced_median_ms\":" << num(quantile(sorted, 0.5)) << ",\"calls\":[";
    for (std::size_t i = 0; i < call_json.size(); ++i) {
        std::cout << (i ? ",\n" : "\n") << call_json[i];
    }
    std::cout << "]}\n";
    return 0;
}

const observe::Program& find_program(const std::string& name) {
    for (const observe::Program& program : observe::programs()) {
        if (program.name == name) {
            return program;
        }
    }
    std::string known;
    for (const observe::Program& program : observe::programs()) {
        known += (known.empty() ? "" : ", ") + program.name;
    }
    throw std::invalid_argument("unknown program " + name + " (" + known + ")");
}

std::string programs_json() {
    std::vector<const observe::Program*> sorted;
    for (const observe::Program& program : observe::programs()) {
        sorted.push_back(&program);
    }
    std::sort(sorted.begin(), sorted.end(),
              [](const auto* a, const auto* b) { return a->name < b->name; });
    std::string out = "[";
    for (std::size_t i = 0; i < sorted.size(); ++i) {
        out += (i ? "," : "") + std::string("{\"name\":\"") + json_escape(sorted[i]->name) +
               "\",\"description\":\"" + json_escape(sorted[i]->description) +
               "\",\"file\":\"" + json_escape(sorted[i]->file) + "\",\"prefers\":\"" +
               json_escape(sorted[i]->prefers) + "\"}";
    }
    return out + "]";
}

// Runs a program from programs/ (see programs/registry.hpp). With --trace 0 nothing is traced, so
// the time is the program's own (the Benchmarks page uses this).
int cmd_program(const std::map<std::string, std::string>& flags) {
    const observe::Program& program = find_program(get(flags, "name", "mlp"));
    const Device device = parse_device(get(flags, "device", "cpu:0"));
    const bool trace = get(flags, "trace", "1") == "1";

    observe::TraceCollector collector;
    collector.stop();
    observe::ProgramContext ctx;
    ctx.device = device;
    ctx.execution = parse_execution(get(flags, "execution", "default"), device);
    ctx.iterations = std::max(1, std::stoi(get(flags, "iterations", "3")));
    auto begin = Clock::now();
    Clock::time_point finished{};
    ctx.begin = [&] {
        begin = Clock::now();
        if (trace) {
            collector.start();
        }
    };
    ctx.end = [&] {
        finished = Clock::now();
        collector.stop();
    };
    std::string check = "null";
    ctx.check = [&](double max_error, double max_value, std::size_t elements) {
        check = "{\"against\":\"cpu:0\",\"elements\":" + std::to_string(elements) +
                ",\"max_abs_error\":" + num(max_error) + ",\"max_abs_value\":" + num(max_value) +
                ",\"ok\":" + (max_error <= 1e-4 * std::max(1.0, max_value) ? "true" : "false") +
                "}";
    };
    std::string metrics;
    ctx.metric = [&](const std::string& label, double value) {
        metrics += (metrics.empty() ? "" : ",") + std::string("{\"label\":\"") +
                   json_escape(label) + "\",\"value\":" + num(value) + "}";
    };
    // Every program reports how much data it moved, and whether any move was implicit.
    const TransferStats moved_before = transfer_stats();
    // And how its tensors were allocated (docs/plan/MEMORY_REUSE.md).
    synchronize(device);
    reset_memory_stats(device);
    begin_memory_recording(device); // tensor lifetimes, for the buffer plan
    std::string error;
    try {
        program.run(ctx);
    } catch (const std::exception& run_error) {
        error = run_error.what();
    }
    collector.stop();
    if (finished < begin) {
        finished = Clock::now(); // the program threw, or never called end()
    }
    const TransferStats moved = transfer_stats();
    ctx.metric("explicit moves (Tensor::to)", double(moved.explicit_moves - moved_before.explicit_moves));
    ctx.metric("implicit moves", double(moved.implicit_moves - moved_before.implicit_moves));
    ctx.metric("bytes moved", double(moved.explicit_bytes + moved.implicit_bytes -
                                     moved_before.explicit_bytes - moved_before.implicit_bytes));
    const std::vector<MemoryEvent> memory_events = end_memory_recording();
    const MemoryPlan plan = plan_memory(memory_events);
    std::string plan_json = "{\"events\":" + std::to_string(memory_events.size()) +
                            ",\"tensors\":" + std::to_string(plan.tensors) +
                            ",\"buffers\":" + std::to_string(plan.buffers) +
                            ",\"allocated_bytes\":" + num(double(plan.allocated_bytes)) +
                            ",\"grouped_bytes\":" + num(double(plan.grouped_bytes)) +
                            ",\"peak_bytes\":" + num(double(plan.peak_bytes)) +
                            ",\"arena_bytes\":" + num(double(plan.arena_bytes)) + ",\"groups\":[";
    for (std::size_t i = 0; i < plan.groups.size(); ++i) {
        const MemoryGroup& g = plan.groups[i];
        plan_json += (i ? "," : "") + std::string("[") + num(double(g.bytes)) + "," +
                     std::to_string(g.tensors) + "," + std::to_string(g.buffers) + "]";
    }
    // Intervals as [start, end, group, buffer, offset, freed]; capped so the output stays small.
    plan_json += "],\"intervals\":[";
    const std::size_t shown = std::min<std::size_t>(plan.intervals.size(), 3000);
    for (std::size_t i = 0; i < shown; ++i) {
        const MemoryInterval& t = plan.intervals[i];
        plan_json += (i ? "," : "") + std::string("[") + std::to_string(t.start) + "," +
                     std::to_string(t.end) + "," + std::to_string(t.group) + "," +
                     std::to_string(t.buffer) + "," + num(double(t.offset)) + "," +
                     (t.freed ? "1" : "0") + "]";
    }
    plan_json += "]}";
    const MemoryStats memory = memory_stats(device);
    if (memory.allocations > 0) {
        ctx.metric("tensor allocations", double(memory.allocations));
        ctx.metric("reused from the pool", double(memory.reused));
        ctx.metric("new driver allocations", double(memory.allocations - memory.reused));
        ctx.metric("peak tensor MiB", double(memory.peak_bytes) / (1024.0 * 1024.0));
    }
    const double total_ms = std::chrono::duration<double, std::milli>(finished - begin).count();
    std::cout << "{" << header_json() << ",\"program\":\"" << json_escape(program.name)
              << "\",\"file\":\"" << json_escape(program.file) << "\",\"device\":\""
              << to_string(device) << "\",\"execution\":\"" << execution_label(ctx.execution)
              << "\",\"iterations\":" << ctx.iterations << ",\"check\":" << check
              << ",\"transfers\":\"" << transfers_name(transfers()) << "\",\"metrics\":["
              << metrics << "],\"memory_plan\":" << plan_json
              << ",\"total_ms\":" << num(total_ms)
              << ",\"iteration_ms\":" << num(total_ms / ctx.iterations) << ",\"error\":\""
              << json_escape(error) << "\",\"traceEvents\":"
              << collector.events_json(
                     std::chrono::duration_cast<std::chrono::nanoseconds>(begin.time_since_epoch())
                         .count())
              << "}\n";
    return 0;
}

std::string regions_json(const std::vector<TuningRegionInfo>& regions) {
    std::string out = "[";
    for (std::size_t i = 0; i < regions.size(); ++i) {
        const TuningRegionInfo& r = regions[i];
        out += (i ? "," : "") + std::string("{\"name\":\"") + json_escape(r.name) +
               "\",\"start\":" + values_json(r.start) +
               ",\"points\":" + std::to_string(r.points) + ",\"axes\":[";
        for (std::size_t k = 0; k < r.axes.size(); ++k) {
            out += (k ? "," : "") + std::string("{\"param\":\"") + json_escape(r.axes[k].param) +
                   "\",\"values\":" + sizes_json(r.axes[k].values) + "}";
        }
        out += "]}";
    }
    return out + "]";
}

// The search space of each tunable call the op makes at one size, without measuring.
int cmd_space(const std::vector<OpSpec>& ops, const std::map<std::string, std::string>& flags) {
    const OpSpec& op = find_op(ops, get(flags, "op", ""));
    const Device device = parse_device(get(flags, "device", "cpu:0"));
    const Execution execution = parse_execution(get(flags, "execution", "default"), device);
    const std::string size_text = get(flags, "size", "");
    const std::int64_t size =
        size_text.empty() ? op.sizes[op.sizes.size() / 2] : std::stoll(size_text);
    Case c = op.make(size, device, execution);
    std::string shapes = "[";
    for (std::size_t k = 0; k < c.inputs.size(); ++k) {
        shapes += (k ? "," : "") + shape_json(c.inputs[k].shape());
    }
    shapes += "]";
    const Algorithm algorithm(
        [&c](const std::vector<Tensor>&) { return std::vector<Tensor>{c.run()}; });
    TuneOptions options;
    options.space_only = true;
    options.save = false;
    Tuner tuner("");
    const TuneReport report = tuner.tune(algorithm, c.inputs, options);
    std::cout << "{" << header_json() << ",\"op\":\"" << json_escape(op.name) << "\",\"size\":"
              << size << ",\"inputs\":" << shapes << ",\"device\":\"" << to_string(device)
              << "\",\"calls\":[";
    for (std::size_t i = 0; i < report.calls.size(); ++i) {
        const TunedCall& call = report.calls[i];
        std::cout << (i ? "," : "") << "{\"op\":\"" << json_escape(call.op) << "\",\"device\":\""
                  << call.device << "\",\"key\":\"" << json_escape(call.key)
                  << "\",\"default\":" << values_json(call.default_settings)
                  << ",\"space_size\":" << call.space_size
                  << ",\"regions\":" << regions_json(call.regions) << "}";
    }
    std::cout << "]}\n";
    return 0;
}

// The op at one size as an mf::Algorithm, tuned with mf::Tuner.
int cmd_tune(const std::vector<OpSpec>& ops, const std::map<std::string, std::string>& flags) {
    const OpSpec& op = find_op(ops, get(flags, "op", ""));
    const Device device = parse_device(get(flags, "device", "cpu:0"));
    const Execution execution = parse_execution(get(flags, "execution", "default"), device);
    const std::string size_text = get(flags, "size", "");
    const std::int64_t size =
        size_text.empty() ? op.sizes[op.sizes.size() / 2] : std::stoll(size_text);
    const std::string file = get(flags, "file", "mensurflow_tuning.txt");

    Case c = op.make(size, device, execution);
    std::string shapes = "[";
    for (std::size_t k = 0; k < c.inputs.size(); ++k) {
        shapes += (k ? "," : "") + shape_json(c.inputs[k].shape());
    }
    shapes += "]";
    // The case's function already holds its inputs; the algorithm passes them through unused.
    const Algorithm algorithm(
        [&c](const std::vector<Tensor>&) { return std::vector<Tensor>{c.run()}; });
    TuneOptions options;
    options.retune = get(flags, "retune", "0") == "1";
    options.min_time_s = std::stod(get(flags, "min-time", "0.05"));
    const std::string search = get(flags, "search", "binary");
    // grid: every allowed point of each kernel's fixed value lists, which is the exhaustive search.
    options.search = parse_search_method(search == "grid" ? "exhaustive" : search);
    options.on_point = [](const TunedCall& call, const TunedPoint& point) {
        std::cerr << "@progress {\"op\":\"" << json_escape(call.op) << "\",\"device\":\""
                  << call.device << "\",\"key\":\"" << json_escape(call.key)
                  << "\",\"done\":" << call.points.size() << ",\"total\":" << call.space_size
                  << ",\"settings\":" << values_json(point.settings)
                  << ",\"ms\":" << (point.rejected ? "null" : num(point.ms))
                  << ",\"rejected\":" << (point.rejected ? "true" : "false")
                  << ",\"stopped\":" << (point.stopped ? "true" : "false")
                  << ",\"best_ms\":" << num(call.best_ms) << "}" << std::endl;
    };
    options.give_up = std::stod(get(flags, "give-up", "1.3"));
    Tuner tuner(file);
    const auto begin = Clock::now();
    const TuneReport report = tuner.tune(algorithm, c.inputs, options);
    const double seconds = std::chrono::duration<double>(Clock::now() - begin).count();

    std::cout << "{" << header_json() << ",\"op\":\"" << json_escape(op.name) << "\",\"unit\":\""
              << op.unit << "\",\"size\":" << size << ",\"inputs\":" << shapes << ",\"device\":\""
              << to_string(device) << "\",\"execution\":\"" << execution_label(execution)
              << "\",\"file\":\"" << json_escape(file)
              << "\",\"retune\":" << (options.retune ? "true" : "false") << ",\"search\":\""
              << json_escape(search) << "\""
              << ",\"give_up\":" << num(options.give_up) << ",\"seconds\":" << num(seconds)
              << ",\"default_ms\":" << num(report.default_ms)
              << ",\"tuned_ms\":" << num(report.tuned_ms)
              << ",\"kept\":" << (report.kept ? "true" : "false") << ",\"calls\":[";
    for (std::size_t i = 0; i < report.calls.size(); ++i) {
        const TunedCall& call = report.calls[i];
        std::cout << (i ? ",\n" : "\n") << "{\"op\":\"" << json_escape(call.op)
                  << "\",\"device\":\"" << call.device << "\",\"key\":\"" << json_escape(call.key)
                  << "\",\"default\":" << values_json(call.default_settings)
                  << ",\"best\":" << values_json(call.best_settings)
                  << ",\"best_ms\":" << num(call.best_ms)
                  << ",\"default_ms\":" << num(call.default_ms)
                  << ",\"reused\":" << (call.reused ? "true" : "false")
                  << ",\"space_size\":" << call.space_size << ",\"search_s\":" << num(call.search_s)
                  << ",\"regions\":" << regions_json(call.regions)
                  << ",\"points\":[";
        for (std::size_t k = 0; k < call.points.size(); ++k) {
            const TunedPoint& point = call.points[k];
            std::cout << (k ? "," : "") << "{\"settings\":" << values_json(point.settings)
                      << ",\"ms\":" << (point.rejected ? "null" : num(point.ms))
                      << ",\"rejected\":" << (point.rejected ? "true" : "false")
                      << ",\"stopped\":" << (point.stopped ? "true" : "false") << "}";
        }
        std::cout << "]}";
    }
    std::cout << "]}\n";
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    try {
        const std::string command = argc > 1 ? argv[1] : "list";
        const std::vector<OpSpec> ops = make_ops();
        const auto flags = parse_flags(argc, argv);
        if (command == "list") {
            return cmd_list(ops);
        }
        if (command == "run") {
            return cmd_run(ops, flags);
        }
        if (command == "call") {
            return cmd_call(ops, flags);
        }
        if (command == "program") {
            return cmd_program(flags);
        }
        if (command == "tune") {
            return cmd_tune(ops, flags);
        }
        if (command == "space") {
            return cmd_space(ops, flags);
        }
        throw std::invalid_argument("unknown command: " + command +
                                    " (list, run, call, program, space or tune)");
    } catch (const std::exception& error) {
        std::cout << "{\"fatal\":\"" << json_escape(error.what()) << "\"}\n";
        return 1;
    }
}

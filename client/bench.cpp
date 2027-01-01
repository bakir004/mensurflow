// Ours against PyTorch: the same kernels and programs as client/bench.py, on the same inputs, timed the same
// way. Prints one JSON object per case; client/bench_report.py runs both sides and writes the report.
//
//   bench --device metal:0 [--suite kernels,programs,ops|all] [--runs N] [--only NAME] [--tune-only]
//
// Timing: the inputs are made and moved to the device first; one call is "run the case, then wait for the
// device", so GPU work is counted to the end and nothing from the previous call overlaps. Warm-up calls are
// not counted (the first of a size also tunes it when --autotune is on); the reported time is the median.
// Memory: the device's peak bytes during one run of the case, above what it held before (the inputs).
#include <mensurflow.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <string>
#include <vector>

#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#include <psapi.h>
#else
#include <sys/resource.h>
#endif

namespace mf = mensurflow;
using mf::Device;
using mf::Shape;
using mf::Tensor;

namespace {

// The device from --device, else the best one (like client.device() in client.py).
Device bench_device() {
    const Device chosen = mf::default_device();
    return chosen.kind == mf::DeviceKind::automatic ? mf::best_device() : chosen;
}

// The sum of every value and of every |value|, in double precision. The plain sum of zero-mean values
// mostly cancels, so the absolute sum is what shows that both sides computed the same numbers.
void add_sums(const Tensor& t, double& sum, double& abs_sum) {
    for (float value : mf::to_vector(t)) {
        sum += value;
        abs_sum += std::fabs(value);
    }
}

// Value i of input `seed`: a multiplicative hash's top 24 bits as k / 2^23 - 1, in [-1, 1), times a power
// of two. Exact in float32, and cheap to compute for 16 M elements on both sides (bench.py has the same).
Tensor input(Shape shape, uint32_t seed, float scale) {
    const int64_t count = mf::numel(shape);
    std::vector<float> data(static_cast<size_t>(count));
    for (int64_t i = 0; i < count; ++i) {
        const uint32_t h = uint32_t(uint64_t(i + 1) * 2654435761u + uint64_t(seed) * 40503u);
        data[size_t(i)] = (float(h >> 8) * (1.0f / 8388608.0f) - 1.0f) * scale;
    }
    return mf::to(mf::tensor(data, shape), bench_device());
}

using Run = std::function<std::vector<Tensor>()>; // the timed work; its outputs' sum checks both sides agree

struct Case {
    std::string suite, name, shape;
    std::function<Run()> make; // makes the inputs (only when the case runs) and returns the work on them
};

#include "ops_cases.hpp"

// Every case. bench.py lists the same ones in the same order, with the same names, shapes and seeds.
std::vector<Case> cases() {
    std::vector<Case> out;
    auto add = [&](std::string suite, std::string name, std::string shape, std::function<Run()> make) {
        out.push_back({std::move(suite), std::move(name), std::move(shape), std::move(make)});
    };

    for (int64_t n : {int64_t(4096), int64_t(1) << 20, int64_t(1) << 24}) {
        add("kernels", "dot", std::to_string(n), [=]() -> Run {
            Tensor x = input({n}, 1, 1), y = input({n}, 2, 1);
            return [=] { return std::vector<Tensor>{mf::dot(x, y)}; };
        });
    }
    for (int64_t n : {64, 256, 1024, 2048}) {
        const std::string s = std::to_string(n);
        add("kernels", "matmul", s + "x" + s + "x" + s, [=]() -> Run {
            Tensor a = input({n, n}, 3, 1), b = input({n, n}, 4, 1);
            return [=] { return std::vector<Tensor>{mf::matmul(a, b)}; };
        });
    }
    const int64_t n = 1024;
    add("kernels", "gemm_trans_b", "1024x1024x1024", [=]() -> Run {
        Tensor a = input({n, n}, 5, 1), b = input({n, n}, 6, 1);
        return [=] { return std::vector<Tensor>{mf::gemm(a, b, nullptr, {.trans_b = true})}; };
    });
    add("kernels", "gemm_alpha_beta", "1024x1024x1024", [=]() -> Run {
        Tensor a = input({n, n}, 5, 1), b = input({n, n}, 6, 1), c = input({n, n}, 7, 1);
        return [=] { return std::vector<Tensor>{mf::gemm(a, b, &c, {.alpha = 0.5f, .beta = 0.25f})}; };
    });
    add("kernels", "gemm_bias", "1024x1024x1024", [=]() -> Run {
        Tensor a = input({n, n}, 5, 1), b = input({n, n}, 6, 1), bias = input({n}, 8, 1);
        return [=] { return std::vector<Tensor>{mf::gemm(a, b, &bias, {.beta = 1})}; };
    });

    // linear_stack: a 4-layer network without activations, h = h·W + b per layer (torch.addmm).
    add("programs", "linear_stack", "4 layers, 1024x1024", [=]() -> Run {
        const int64_t batch = 1024, width = 1024;
        Tensor x = input({batch, width}, 10, 1);
        std::vector<Tensor> w, b;
        for (uint32_t l = 0; l < 4; ++l) {
            w.push_back(input({width, width}, 11 + 2 * l, 1.0f / 32)); // 1/32 = 1/sqrt(width): values stay bounded
            b.push_back(input({width}, 12 + 2 * l, 1));
        }
        return [=] {
            Tensor h = x;
            for (size_t l = 0; l < w.size(); ++l) {
                h = mf::gemm(h, w[l], &b[l], {.beta = 1});
            }
            return std::vector<Tensor>{h};
        };
    });
    // attention: 8 independent heads of softmax-free attention, O = (Q·Kᵀ / sqrt(d))·V; the heads have no
    // dependencies between them, so a scheduler can run them side by side.
    add("programs", "attention", "8 heads, seq 1024, d 64", [=]() -> Run {
        const int64_t seq = 1024, d = 64, heads = 8;
        std::vector<Tensor> q, k, v;
        for (uint32_t h = 0; h < heads; ++h) {
            q.push_back(input({seq, d}, 20 + 3 * h, 1));
            k.push_back(input({seq, d}, 21 + 3 * h, 1));
            v.push_back(input({seq, d}, 22 + 3 * h, 1.0f / 1024));
        }
        return [=] {
            std::vector<Tensor> outputs;
            for (size_t h = 0; h < q.size(); ++h) {
                Tensor s = mf::gemm(q[h], k[h], nullptr, {.alpha = 0.125f, .trans_b = true}); // 1/sqrt(64)
                outputs.push_back(mf::matmul(s, v[h]));
            }
            return outputs;
        };
    });
    // matrix_power: A^8 by repeated multiplication, each step depending on the last (a chain).
    add("programs", "matrix_power", "A^8, 1024x1024", [=]() -> Run {
        Tensor a = input({n, n}, 40, 1.0f / 16); // each step scales by about sqrt(1024 / 3) / 16 = 1.15
        return [=] {
            Tensor p = a;
            for (int i = 1; i < 8; ++i) {
                p = mf::matmul(p, a);
            }
            return std::vector<Tensor>{p};
        };
    });
    add_op_cases(out);
    return out;
}

double now_ns() {
    return double(std::chrono::duration_cast<std::chrono::nanoseconds>(
                      std::chrono::steady_clock::now().time_since_epoch())
                      .count());
}

} // namespace

// The process's peak resident memory, in bytes.
static long long peak_rss_bytes() {
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS counters{};
    GetProcessMemoryInfo(GetCurrentProcess(), &counters, sizeof(counters));
    return (long long)counters.PeakWorkingSetSize;
#else
    rusage usage{};
    getrusage(RUSAGE_SELF, &usage);
#ifdef __APPLE__
    return (long long)usage.ru_maxrss; // bytes on macOS
#else
    return (long long)usage.ru_maxrss * 1024; // kilobytes on Linux
#endif
#endif
}

int main(int argc, char** argv) {
    mf::TuneOptions tuning = mf::tuning_options();
    if (tuning.file.empty()) {
        tuning.file = "bench_tuning.txt"; // --tuning-file overrides it
    }
    mf::configure_tuning(tuning);
    mf::init(argc, argv);

    std::string suite = "all", only;
    int runs = 30;
    bool tune_only = false;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--suite" && i + 1 < argc) {
            suite = argv[++i];
        } else if (arg == "--runs" && i + 1 < argc) {
            runs = std::stoi(argv[++i]);
        } else if (arg == "--only" && i + 1 < argc) {
            only = argv[++i];
        } else if (arg == "--tune-only") {
            tune_only = true;
        }
    }

    const Device device = bench_device();
    for (const Case& c : cases()) {
        if ((suite != "all" && ("," + suite + ",").find("," + c.suite + ",") == std::string::npos) ||
            (!only.empty() && c.name != only)) {
            continue;
        }
        std::printf("{\"side\": \"ours\", \"suite\": \"%s\", \"name\": \"%s\", \"shape\": \"%s\", \"device\": \"%s\"",
                    c.suite.c_str(), c.name.c_str(), c.shape.c_str(), mf::name(device).c_str());
        try {
            const Run run = c.make();
            std::vector<Tensor> result = run(); // the first call: tunes this size when --autotune is on
            mf::synchronize(device);
            if (tune_only) {
                std::printf(", \"tuned\": true}\n");
                std::fflush(stdout);
                continue;
            }
            // Warm-up: at least 3 calls and 0.25 s, so a GPU has raised its clock before anything is timed.
            const double warm_start = now_ns();
            for (int i = 0; i < 3 || now_ns() - warm_start < 0.25e9; ++i) {
                result = run();
                mf::synchronize(device);
            }

            // Memory: one run on its own, from an empty pool.
            result.clear();
            mf::synchronize(device);
            mf::release_unused_memory(device);
            mf::reset_device_stats();
            const int64_t before = mf::device_stats(device).held_bytes; // the inputs
            result = run();
            mf::synchronize(device);
            const mf::DeviceStats mem = mf::device_stats(device);

            std::vector<double> times;
            for (int i = 0; i < runs; ++i) {
                const double start = now_ns();
                result = run();
                mf::synchronize(device);
                times.push_back(now_ns() - start);
            }
            std::sort(times.begin(), times.end());
            std::printf(", \"median_us\": %.3f, \"min_us\": %.3f, \"p90_us\": %.3f, \"runs\": %d", times[times.size() / 2] / 1e3,
                        times.front() / 1e3, times[times.size() * 9 / 10] / 1e3, runs);

            // Streamed: `batch` calls queued back to back, one wait at the end, as a program that does not read
            // its results in between. The time per call; the median of a few batches.
            const int batch = 20;
            std::vector<double> streamed;
            for (int r = 0; r < 5; ++r) {
                const double start = now_ns();
                for (int i = 0; i < batch; ++i) {
                    result = run();
                }
                mf::synchronize(device);
                streamed.push_back((now_ns() - start) / batch);
            }
            std::sort(streamed.begin(), streamed.end());
            std::printf(", \"streamed_us\": %.3f", streamed[streamed.size() / 2] / 1e3);
            std::printf(", \"peak_bytes\": %lld, \"input_bytes\": %lld", (long long)(mem.peak_bytes - before),
                        (long long)before);
            std::printf(", \"checksum\": ");
            double sum = 0, abs_sum = 0;
            for (const Tensor& t : result) {
                add_sums(t, sum, abs_sum);
            }
            std::printf("%.9g, \"abs_checksum\": %.9g", sum, abs_sum);
            std::printf("}\n");
        } catch (const std::exception& e) {
            std::string message = e.what();
            for (char& ch : message) {
                ch = ch == '"' ? '\'' : ch;
            }
            std::printf(", \"error\": \"%s\"}\n", message.c_str());
        }
        std::fflush(stdout);
    }
    std::printf("{\"side\": \"ours\", \"process_max_rss_bytes\": %lld}\n", peak_rss_bytes());
    return 0;
}

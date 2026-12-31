// Benchmarks the BLAS kernels on the CPU over their settings: every thread count and SIMD off or on, for
// several sizes and gemm variants. Prints one table per case with the throughput of each setting, marks the
// best, and says how much it gains over one scalar thread. Then times the same ops on every GPU device.
//
// Try:  blas_bench
//       blas_bench --op gemm --sizes 256,1024 --runs 3
//       blas_bench --op dot --threads 1,4,8
#include <mensurflow.hpp>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

namespace mf = mensurflow;
using mf::GemmKernel;
using mf::GemmParams;
using mf::Tensor;
using mf::Toggle;

struct Options {
    std::string op = "all"; // dot, matmul, gemm or all
    std::vector<int64_t> sizes = {256, 512, 1024};
    std::vector<int> threads; // empty: 1, 2, 4, ... and the hardware maximum
    int runs = 5;
};

static std::vector<int64_t> parse_list(const char* text) {
    std::vector<int64_t> values;
    for (const char* p = text; *p;) {
        char* end = nullptr;
        values.push_back(std::strtoll(p, &end, 10));
        p = *end == ',' ? end + 1 : end;
        if (end == p && *p) {
            break;
        }
    }
    return values;
}

static Options parse_options(int argc, char** argv) {
    Options o;
    for (int i = 1; i + 1 < argc; ++i) {
        const char* value = argv[i + 1];
        if (std::strcmp(argv[i], "--op") == 0) o.op = value;
        if (std::strcmp(argv[i], "--sizes") == 0) o.sizes = parse_list(value);
        if (std::strcmp(argv[i], "--runs") == 0) o.runs = std::max(1, std::atoi(value));
        if (std::strcmp(argv[i], "--threads") == 0) {
            for (int64_t t : parse_list(value)) o.threads.push_back(int(t));
        }
    }
    return o;
}

// The median of `runs` timings in seconds, after one warm-up call.
static double median_seconds(int runs, const std::function<void()>& call) {
    call();
    std::vector<double> times;
    for (int r = 0; r < runs; ++r) {
        const auto start = std::chrono::steady_clock::now();
        call();
        times.push_back(std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
    }
    std::sort(times.begin(), times.end());
    return times[times.size() / 2];
}

static Tensor random_tensor(mf::Shape shape) {
    std::vector<float> data(size_t(mf::numel(shape)));
    uint32_t state = 2463534242u;
    for (float& v : data) {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        v = float(state >> 8) / 8388608.0f - 1.0f;
    }
    return mf::tensor(data, shape);
}

// One benchmark case: `run(threads, simd)` makes one call; `work` is what one call does (bytes or FLOPs).
struct Case {
    std::string title;
    const char* unit; // "GB/s" or "GFLOP/s"
    double work;
    std::function<void(int threads, Toggle simd)> run;
};

static void bench(const Case& c, const std::vector<int>& thread_counts, int runs) {
    std::printf("\n%s   (%s)\n", c.title.c_str(), c.unit);
    std::printf("  %-8s %12s %12s\n", "threads", "scalar", "simd");
    double base = 0, best = 0;
    int best_threads = 1;
    const char* best_simd = "scalar";
    std::vector<std::vector<double>> rate(thread_counts.size(), std::vector<double>(2));
    for (size_t t = 0; t < thread_counts.size(); ++t) {
        for (int s = 0; s < 2; ++s) {
            const Toggle simd = s ? Toggle::on : Toggle::off;
            const double seconds = median_seconds(runs, [&] { c.run(thread_counts[t], simd); });
            rate[t][size_t(s)] = c.work / seconds / 1e9;
            if (t == 0 && s == 0) {
                base = seconds;
            }
            if (rate[t][size_t(s)] > best) {
                best = rate[t][size_t(s)];
                best_threads = thread_counts[t];
                best_simd = s ? "simd" : "scalar";
            }
        }
    }
    for (size_t t = 0; t < thread_counts.size(); ++t) {
        std::printf("  %-8d", thread_counts[t]);
        for (int s = 0; s < 2; ++s) {
            const bool is_best = rate[t][size_t(s)] == best;
            std::printf(" %11.2f%s", rate[t][size_t(s)], is_best ? "*" : " ");
        }
        std::printf("\n");
    }
    const double best_seconds = c.work / (best * 1e9);
    std::printf("  best: %s, %d thread%s, %.3f ms (x%.1f over 1 scalar thread)\n", best_simd, best_threads,
                best_threads == 1 ? "" : "s", best_seconds * 1e3, base / best_seconds);
}

// Every device other than the CPU that has the op, timed once per size: GPU kernels have no CPU settings
// to sweep. The inputs are moved to the device first (to(), not timed); each call includes reading the
// result on the host.
static void bench_gpus(const Options& o) {
    std::vector<mf::Device> gpus;
    for (mf::Device d : mf::list_devices()) {
        if (d.kind == mf::DeviceKind::cpu) continue;
        try {
            const Tensor one = mf::to(mf::zeros({1, 1}), d);
            mf::gemm(one, one, nullptr, {}, {.device = d});
            gpus.push_back(d);
        } catch (const std::runtime_error&) { // no kernel there yet
        }
    }
    if (gpus.empty()) return;
    std::printf("\nGPU devices (each call includes reading the result on the host; inputs stay on the device)\n");
    std::printf("  %-10s %-26s %12s %14s\n", "device", "case", "time (ms)", "throughput");
    for (mf::Device d : gpus) {
        for (int64_t n : o.sizes) {
            const Tensor a = mf::to(random_tensor({n, n}), d), b = mf::to(random_tensor({n, n}), d);
            const Tensor x = mf::to(random_tensor({n * n}), d), y = mf::to(random_tensor({n * n}), d);
            const std::string shape = std::to_string(n) + "x" + std::to_string(n) + "x" + std::to_string(n);
            const double flops = 2.0 * double(n) * double(n) * double(n);
            if (o.op == "all" || o.op == "dot") {
                const double s = median_seconds(o.runs, [&] { (void)mf::item(mf::dot(x, y)); });
                std::printf("  %-10s %-26s %12.3f %9.2f GB/s\n", mf::name(d).c_str(),
                            ("dot " + std::to_string(n * n)).c_str(), s * 1e3, 8.0 * double(n * n) / s / 1e9);
            }
            if (o.op == "all" || o.op == "matmul" || o.op == "gemm") {
                const double s = median_seconds(o.runs, [&] { (void)mf::to_vector(mf::matmul(a, b)); });
                std::printf("  %-10s %-26s %12.3f %6.2f GFLOP/s\n", mf::name(d).c_str(), ("matmul " + shape).c_str(),
                            s * 1e3, flops / s / 1e9);
            }
        }
    }
}

int main(int argc, char** argv) {
    mf::init(argc, argv);
    Options o = parse_options(argc, argv);
    if (o.threads.empty()) { // 1, 2, 4, ... up to the hardware threads, which are always included
        int most = 1;
        try {
            for (int t = 1;; ++t) { // the largest thread count the checks accept
                mf::dot(mf::zeros({1}), mf::zeros({1}), {.device = mf::cpu(), .threads = t});
                most = t;
            }
        } catch (const std::invalid_argument&) {
        }
        for (int t = 1; t < most; t *= 2) o.threads.push_back(t);
        o.threads.push_back(most);
    }

    std::printf("BLAS on %s, median of %d runs\n", mf::description(mf::cpu()).c_str(), o.runs);
    const bool all = o.op == "all";
    for (int64_t n : o.sizes) {
        if (all || o.op == "dot") {
            const int64_t len = n * n;
            const Tensor x = random_tensor({len});
            const Tensor y = random_tensor({len});
            bench({"dot of " + std::to_string(len) + " elements", "GB/s", 8.0 * double(len),
                   [&](int threads, Toggle simd) {
                       mf::dot(x, y, {.device = mf::cpu(), .threads = threads, .simd = simd});
                   }},
                  o.threads, o.runs);
        }
        const Tensor a = random_tensor({n, n});
        const Tensor b = random_tensor({n, n});
        const Tensor bias = random_tensor({n});
        const double flops = 2.0 * double(n) * double(n) * double(n);
        const std::string shape = std::to_string(n) + "x" + std::to_string(n) + "x" + std::to_string(n);
        if (all || o.op == "matmul") {
            bench({"matmul " + shape, "GFLOP/s", flops,
                   [&](int threads, Toggle simd) {
                       mf::matmul(a, b, {.device = mf::cpu(), .threads = threads, .simd = simd});
                   }},
                  o.threads, o.runs);
        }
        if (all || o.op == "gemm") {
            const struct {
                const char* name;
                GemmParams what;
                const Tensor* c;
            } variants[] = {
                {"A·Bᵀ (trans_b)", {.trans_b = true}, nullptr},
                {"Aᵀ·B (trans_a)", {.trans_a = true}, nullptr},
                {"0.5·A·B + bias row", {.alpha = 0.5f, .beta = 1}, &bias},
            };
            for (const auto& v : variants) {
                bench({"gemm " + shape + "  " + v.name, "GFLOP/s", flops,
                       [&](int threads, Toggle simd) {
                           const GemmKernel how = {.device = mf::cpu(), .threads = threads, .simd = simd};
                           mf::gemm(a, b, v.c, v.what, how);
                       }},
                      o.threads, o.runs);
            }
        }
    }
    bench_gpus(o);
}

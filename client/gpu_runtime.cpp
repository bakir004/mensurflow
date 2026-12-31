// What the GPU runtime does for a program, step by step (docs/FINAL_PLAN.md, layer 2). Two programs of
// matmuls, n × n each:
//
//   chain      x = x·W1·W2·...·WL, like the layers of a network: every op needs the one before
//   branches   B independent chains of L layers each, like attention heads or a batch split up: layer l
//              of one branch does not need any other branch, so B ops can run at once
//
// Each runs on every GPU five ways, each adding one step to the one before:
//
//   round trip   every result is copied back to the host and up again before the next op (two to()
//                calls), so each op waits for the GPU
//
// In every way the inputs and weights are moved to the GPU once with to(), before timing.
//   resident     results stay on the GPU (step 1); each op still waits
//   streamed     ops return without waiting and go to the GPU together (step 2); the host waits once, to
//                read the results. A barrier before every op, so they run one at a time
//   scheduled    the same, with the scheduler (step 3): a barrier only where an op needs an earlier one's
//                result, so the ops of one layer of the branches run together
//   reused       the same, with buffer reuse (step 4): an op's output takes the buffer of a dropped x
//                instead of a new one. The ways before run with reuse off
//
// For each way it prints the time per program, what crossed between the host and the GPU, how often the
// host sent work and waited, the barriers, the new buffers and the reused ones, and the GPU memory: the
// most held at once during a run, and how much of that was the run's own (everything but the weights,
// buffers kept for reuse included).
//
// Try:  gpu_runtime
//       gpu_runtime --n 1024 --layers 16 --runs 3
//       gpu_runtime --n 128 --branches 16
//       gpu_runtime --device vulkan:0
#include <mensurflow.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <string>
#include <vector>

namespace mf = mensurflow;
using mf::Device;
using mf::Tensor;

struct Options {
    int64_t n = 256;
    int layers = 8;
    int branches = 8;
    int runs = 5;
};

// Uniform values in [-scale, scale), from xorshift32.
static Tensor random_tensor(uint32_t& state, mf::Shape shape, float scale = 1.0f) {
    std::vector<float> data(size_t(mf::numel(shape)));
    for (float& v : data) {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        v = (float(state >> 8) / 8388608.0f - 1.0f) * scale;
    }
    return mf::tensor(data, shape);
}

static Options parse(int argc, char** argv) {
    Options o;
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::strcmp(argv[i], "--n") == 0) {
            o.n = std::atoll(argv[++i]);
        } else if (std::strcmp(argv[i], "--layers") == 0) {
            o.layers = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--branches") == 0) {
            o.branches = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--runs") == 0) {
            o.runs = std::atoi(argv[++i]);
        }
    }
    return o;
}

enum class Way { round_trip, resident, streamed, scheduled, reused };

// The program: one chain per input, layer by layer (all branches' layer l before any layer l + 1, as a
// model would write it). Returns the final x of every branch.
static std::vector<Tensor> program(std::vector<Tensor> xs, const std::vector<Tensor>& weights, Device device, Way way) {
    for (const Tensor& w : weights) {
        for (Tensor& x : xs) {
            x = mf::matmul(x, w); // runs where x and w are: the GPU
            if (way == Way::round_trip) {
                x = mf::to(mf::to(x, mf::cpu()), device); // waits, copies the result back, and up again
            } else if (way == Way::resident) {
                mf::synchronize(device);
            }
        }
    }
    return xs;
}

struct Result {
    double ms = 0;         // median time of one run, including reading every final x on the host
    mf::DeviceStats per;   // what one run did
    int64_t own_bytes = 0; // peak GPU memory of the run beyond what live tensors held before it (the weights)
    double total = 0;      // sum of the final xs, to check every way agrees
};

static double read_all(const std::vector<Tensor>& xs) {
    double total = 0;
    for (const Tensor& x : xs) {
        for (float v : mf::to_vector(x)) {
            total += v;
        }
    }
    return total;
}

static Result measure(const std::vector<Tensor>& host_xs, const std::vector<Tensor>& host_weights, Device device,
                      Way way, int runs) {
    mf::configure(device, {.schedule = way >= Way::scheduled, .reuse_buffers = way == Way::reused});
    mf::synchronize(device);
    mf::release_unused_memory(device); // what an earlier way left for reuse
    // The inputs and weights go to the GPU once, before timing, the way a program loads its model.
    std::vector<Tensor> xs, weights;
    for (const Tensor& x : host_xs) {
        xs.push_back(mf::to(x, device));
    }
    for (const Tensor& w : host_weights) {
        weights.push_back(mf::to(w, device));
    }
    // One untimed run first: it compiles the pipelines.
    (void)read_all(program(xs, weights, device, way));
    std::vector<double> times;
    Result r;
    for (int i = 0; i < runs; ++i) {
        mf::synchronize(device);
        mf::reset_device_stats();
        const mf::DeviceStats start_stats = mf::device_stats(device);
        const int64_t before = start_stats.held_bytes - start_stats.pooled_bytes; // live tensors: the weights
        const auto start = std::chrono::steady_clock::now();
        r.total = read_all(program(xs, weights, device, way));
        times.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
        r.per = mf::device_stats(device);
        r.own_bytes = r.per.peak_bytes - before;
    }
    mf::configure(device, {});
    mf::synchronize(device);
    mf::release_unused_memory(device);
    std::sort(times.begin(), times.end());
    r.ms = times[times.size() / 2];
    return r;
}

static std::string megabytes(int64_t bytes) {
    char text[32];
    std::snprintf(text, sizeof(text), "%.2f MB", double(bytes) / 1e6);
    return text;
}

static void print_header() {
    std::printf("  %-10s %9s  %16s  %16s  %5s %5s %8s  %5s %6s  %10s %10s\n", "", "time", "uploads", "downloads",
                "sends", "waits", "barriers", "new", "reused", "GPU peak", "of it, xs");
}

static void print_row(const char* way, const Result& r) {
    std::printf("  %-10s %6.2f ms  %4lld %11s  %4lld %11s  %5lld %5lld %8lld  %5lld %6lld  %10s %10s\n", way, r.ms,
                (long long)r.per.uploads, megabytes(r.per.upload_bytes).c_str(), (long long)r.per.downloads,
                megabytes(r.per.download_bytes).c_str(), (long long)r.per.submissions, (long long)r.per.waits,
                (long long)r.per.barriers, (long long)r.per.allocations, (long long)r.per.reuses,
                megabytes(r.per.peak_bytes).c_str(), megabytes(r.own_bytes).c_str());
}

static void run_program(const char* title, const std::vector<Tensor>& xs, const std::vector<Tensor>& weights,
                        const std::vector<Device>& devices, int runs) {
    std::printf("%s\n", title);
    for (Device d : devices) {
        std::printf(" %s (%s)\n", mf::name(d).c_str(), mf::description(d).c_str());
        try {
            const Way ways[] = {Way::round_trip, Way::resident, Way::streamed, Way::scheduled, Way::reused};
            const char* names[] = {"round trip", "resident", "streamed", "scheduled", "reused"};
            Result results[5];
            for (int w = 0; w < 5; ++w) {
                results[w] = measure(xs, weights, d, ways[w], runs);
            }
            print_header();
            bool same = true;
            for (int w = 0; w < 5; ++w) {
                print_row(names[w], results[w]);
                same = same && std::fabs(results[w].total - results[0].total) / (1.0 + std::fabs(results[0].total)) < 1e-4;
            }
            std::printf("  speed vs round trip: resident %.2f×, streamed %.2f×, scheduled %.2f×, reused %.2f×%s\n",
                        results[0].ms / results[1].ms, results[0].ms / results[2].ms, results[0].ms / results[3].ms,
                        results[0].ms / results[4].ms, same ? "" : "  (results differ!)");
            std::printf("  each step vs the one before: resident %.2f×, streamed %.2f×, scheduled %.2f×, reused %.2f×\n",
                        results[0].ms / results[1].ms, results[1].ms / results[2].ms, results[2].ms / results[3].ms,
                        results[3].ms / results[4].ms);
            std::printf("  xs' GPU memory: round trip %s, resident %s, streamed %s, scheduled %s, reused %s "
                        "(%.1f× less than scheduled)\n\n",
                        megabytes(results[0].own_bytes).c_str(), megabytes(results[1].own_bytes).c_str(),
                        megabytes(results[2].own_bytes).c_str(), megabytes(results[3].own_bytes).c_str(),
                        megabytes(results[4].own_bytes).c_str(),
                        double(results[3].own_bytes) / double(std::max<int64_t>(1, results[4].own_bytes)));
        } catch (const std::exception& e) {
            std::printf("  skipped: %s\n\n", e.what());
        }
    }
}

int main(int argc, char** argv) {
    try {
        mf::init(argc, argv);
        const Options o = parse(argc, argv);
        uint32_t rng = 12345;
        std::vector<Tensor> weights;
        const float scale = 1.0f / std::sqrt(float(o.n)); // keeps x at the same size through the chain
        for (int l = 0; l < o.layers; ++l) {
            weights.push_back(random_tensor(rng, {o.n, o.n}, scale));
        }
        std::vector<Tensor> inputs;
        for (int b = 0; b < o.branches; ++b) {
            inputs.push_back(random_tensor(rng, {o.n, o.n}));
        }

        std::vector<Device> devices;
        if (mf::default_device().kind != mf::DeviceKind::automatic) {
            devices.push_back(mf::default_device());
        } else {
            for (Device d : mf::list_devices()) {
                if (d.kind != mf::DeviceKind::cpu) {
                    devices.push_back(d);
                }
            }
        }
        std::printf("all matmuls %lld × %lld, median of %d runs; the scheduler is used on Vulkan only\n\n",
                    (long long)o.n, (long long)o.n, o.runs);
        char title[128];
        std::snprintf(title, sizeof(title), "chain: x = x·W1·...·W%d", o.layers);
        run_program(title, {inputs[0]}, weights, devices, o.runs);
        std::snprintf(title, sizeof(title), "branches: %d independent chains of %d layers", o.branches, o.layers);
        run_program(title, inputs, weights, devices, o.runs);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "gpu_runtime: %s\n", e.what());
        return 1;
    }
    return 0;
}

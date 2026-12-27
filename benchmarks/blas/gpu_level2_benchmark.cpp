// BLAS level 2 (matvec, gemv, ger) through the public API, on the CPU at several thread caps and on
// every CUDA and Vulkan device. Four timings per case, kept apart because they answer different
// questions:
//
//   wall        inputs already on the device; one call plus reading one element of the result,
//               which waits for the GPU. The latency a caller sees: output allocation, recording,
//               submit, GPU work and the wait.
//   pipelined   inputs on the device; `pipeline` calls back to back and one read at the end, per
//               call. The cost per call while the GPU queue stays full (no host wait in between).
//   transfer    inputs uploaded from host memory, the call, and the whole result read back: an op
//               whose data starts and ends on the host. The host values are made once per case,
//               outside the timing.
//   gpu         Vulkan, tracing builds only: the GPU timestamps of the call's own dispatches (two
//               for a split gemv), without recording, submit, wait or transfers.
//
// Every timing has 3 warm-up calls and then 3 rounds of 9 samples; each row prints the round's
// median, minimum and maximum and every sample, and GB/s from the bytes the op must move (each
// element of A, x, y and the output once). Run it alone on the machine, with validation off.
//
//   gpu_level2_benchmark [--quick]      (--quick: only the 1024 cases, one round; a smoke test)
#include "../../observability/trace_collector.hpp"
#include "backends/cpu/threads.hpp"
#include "mensurflow/mensurflow.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <functional>
#include <iomanip>
#include <iostream>
#include <map>
#include <string>
#include <utility>
#include <vector>

using namespace mensurflow;

namespace {

using Clock = std::chrono::steady_clock;

enum class View { Plain, Transposed, Sliced };

const char* name(View view) {
    return view == View::Plain ? "plain" : view == View::Transposed ? "transposed" : "sliced";
}

struct Case {
    const char* op; // matvec, gemv_n, gemv_t, ger
    const char* label;
    std::int64_t rows, cols; // of A (or of the ger output)
    View view;               // how A is laid out (ger: how a is laid out)
};

// The current case's host buffers, by (size, seed): made once, so that uploads time only the copy.
std::map<std::pair<std::int64_t, int>, std::vector<float>> host_buffers;

const std::vector<float>& host_values(std::int64_t n, int seed) {
    std::vector<float>& v = host_buffers[{n, seed}];
    if (v.empty() && n > 0) {
        v.resize(static_cast<std::size_t>(n));
        for (std::size_t i = 0; i < v.size(); ++i) {
            v[i] = static_cast<float>(
                       static_cast<int>((i * 13 + static_cast<std::size_t>(seed)) % 17) - 8) /
                   32.0f;
        }
    }
    return v;
}

// A [rows, cols] matrix with the case's layout, built from a host buffer uploaded to `d`.
Tensor matrix(std::int64_t rows, std::int64_t cols, View view, Device d, int seed) {
    switch (view) {
    case View::Plain:
        return Tensor::from_vector(host_values(rows * cols, seed), {rows, cols}, d);
    case View::Transposed:
        return Tensor::from_vector(host_values(rows * cols, seed), {cols, rows}, d).transpose(0, 1);
    case View::Sliced:
        return Tensor::from_vector(host_values(4 * rows * cols, seed), {2 * rows, 2 * cols}, d)
            .slice(0, 0, 2 * rows, 2)
            .slice(1, 0, 2 * cols, 2);
    }
    return {};
}

Tensor vec(std::int64_t n, Device d, int seed) {
    return Tensor::from_vector(host_values(n, seed), {n}, d);
}

// The inputs of one case on one device, and the call.
struct Inputs {
    std::vector<Tensor> tensors;
    std::function<Tensor(Execution)> call;
};

Inputs make_inputs(const Case& c, Device d) {
    const std::string op = c.op;
    if (op == "ger") {
        const Tensor x = vec(c.rows, d, 1), y = vec(c.cols, d, 2);
        const Tensor a = matrix(c.rows, c.cols, c.view, d, 3);
        return {{x, y, a}, [=](Execution e) { return ger(0.5f, x, y, &a, e); }};
    }
    const bool transpose = op == "gemv_t";
    const Tensor a = matrix(c.rows, c.cols, c.view, d, 1);
    const Tensor x = vec(transpose ? c.rows : c.cols, d, 2);
    if (op == "matvec") {
        return {{a, x}, [=](Execution e) { return matvec(a, x, e); }};
    }
    const Tensor y = vec(transpose ? c.cols : c.rows, d, 3);
    return {{a, x, y}, [=](Execution e) { return gemv(a, x, 0.75f, &y, -0.5f, transpose, e); }};
}

// Bytes the op has to move at least: every input element read once, the output written once.
double bytes(const Case& c) {
    const std::string op = c.op;
    const double m = static_cast<double>(c.rows), n = static_cast<double>(c.cols);
    if (op == "ger") {
        return 4.0 * (m + n + 2 * m * n);
    }
    const double outputs = op == "gemv_t" ? n : m;
    return 4.0 * (m * n + (m + n) + (op == "matvec" ? 0 : outputs));
}

void wait_for(const Tensor& t) {
    float value;
    t.view({t.numel()}).slice(0, 0, 1).copy_to_host(&value);
}

double ms_since(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

struct Settings {
    int warmups = 3, rounds = 3, samples = 9, pipeline = 20;
};

void print_row(const std::string& device, int threads, const Case& c, const char* metric, int round,
               std::vector<double> samples) {
    auto sorted = samples;
    std::sort(sorted.begin(), sorted.end());
    const double median = sorted.size() % 2
                              ? sorted[sorted.size() / 2]
                              : (sorted[sorted.size() / 2 - 1] + sorted[sorted.size() / 2]) / 2;
    std::cout << device << ',' << threads << ',' << c.op << ',' << c.label << ',' << c.rows << ','
              << c.cols << ',' << name(c.view) << ',' << metric << ',' << round << ','
              << std::setprecision(6) << median << ',' << sorted.front() << ',' << sorted.back()
              << ',' << bytes(c) / (median * 1e6) << ',';
    for (std::size_t i = 0; i < samples.size(); ++i) {
        std::cout << (i ? ";" : "") << samples[i];
    }
    std::cout << '\n';
}

// Times `sample` (which returns milliseconds) after warm-ups, in rounds.
void measure(const Settings& s, const std::string& device, int threads, const Case& c,
             const char* metric, const std::function<double()>& sample) {
    for (int i = 0; i < s.warmups; ++i) {
        sample();
    }
    for (int round = 0; round < s.rounds; ++round) {
        std::vector<double> samples;
        for (int i = 0; i < s.samples; ++i) {
            samples.push_back(sample());
        }
        print_row(device, threads, c, metric, round, samples);
    }
}

// The GPU timestamps of one call's dispatches (the gpu:<shader> spans), in milliseconds; 0 when
// tracing is not compiled in or the device writes no timestamps.
double gpu_time(const Inputs& inputs, Execution execution, const char* shader) {
    observe::TraceCollector trace;
    const Tensor result = inputs.call(execution);
    wait_for(result);
    trace.stop();
    double total = 0;
    for (const auto& r : trace.records()) {
        if (r.name == std::string("gpu:") + shader) {
            total += static_cast<double>(r.end_ns - r.start_ns) / 1e6;
        }
    }
    return total;
}

} // namespace

int main(int argc, char** argv) {
    const bool quick = argc > 1 && std::string(argv[1]) == "--quick";
    Settings s;
    if (quick) {
        s.rounds = 1;
    } else if (argc == 3 && std::string(argv[1]) == "--rounds") {
        s.rounds = std::stoi(argv[2]);
    } else if (argc != 1) {
        std::cerr << "usage: gpu_level2_benchmark [--quick | --rounds N]\n";
        return 1;
    }
    if (s.rounds < 1) {
        std::cerr << "rounds must be positive\n";
        return 1;
    }
    // Small, medium and large squares of every op, then the family's edge shapes: tall and wide
    // matrices (short reductions, and few outputs that take the split reduction), a single row,
    // and views read in place.
    std::vector<Case> cases;
    for (const char* op : {"matvec", "gemv_n", "gemv_t", "ger"}) {
        for (const std::int64_t n : {256, 1024, 4096}) {
            if (quick && n != 1024) {
                continue;
            }
            cases.push_back({op,
                             n == 256    ? "small"
                             : n == 1024 ? "medium"
                                         : "large",
                             n, n, View::Plain});
        }
    }
    if (!quick) {
        const Case edges[] = {
            {"gemv_n", "tall", 65536, 32, View::Plain},
            {"gemv_t", "tall", 65536, 32, View::Plain},
            {"gemv_n", "wide", 32, 65536, View::Plain},
            {"gemv_t", "wide", 32, 65536, View::Plain},
            {"matvec", "one row", 1, 1 << 20, View::Plain},
            {"gemv_n", "transposed view", 4096, 4096, View::Transposed},
            {"gemv_n", "sliced view", 1024, 1024, View::Sliced},
            {"ger", "tall", 65536, 32, View::Plain},
            {"ger", "wide", 32, 65536, View::Plain},
            {"ger", "transposed a", 4096, 4096, View::Transposed},
        };
        cases.insert(cases.end(), std::begin(edges), std::end(edges));
    }

    std::cout << "device,threads,op,case,rows,cols,view,metric,round,median_ms,min_ms,max_ms,"
                 "gb_per_s,samples_ms\n";
    for (const Device device : list_devices()) {
        if (device.type == DeviceType::Metal) {
            continue; // no level-2 kernels on Metal yet
        }
        const bool gpu = device.type != DeviceType::CPU;
        const Execution execution = gpu ? Execution::GPU : Execution::CPU;
        const std::vector<int> caps =
            gpu ? std::vector<int>{cpu::max_threads()}
                : std::vector<int>{1, std::max(1, cpu::max_threads() / 2), cpu::max_threads()};
        for (const int threads : caps) {
            cpu::set_max_threads(threads);
            for (const Case& c : cases) {
                host_buffers.clear();
                const std::string where = to_string(device);
                const Inputs inputs = make_inputs(c, device);
                measure(s, where, threads, c, "wall", [&] {
                    const auto start = Clock::now();
                    wait_for(inputs.call(execution));
                    return ms_since(start);
                });
                measure(s, where, threads, c, "pipelined", [&] {
                    const auto start = Clock::now();
                    Tensor last;
                    for (int i = 0; i < s.pipeline; ++i) {
                        last = inputs.call(execution);
                    }
                    wait_for(last);
                    return ms_since(start) / s.pipeline;
                });
                measure(s, where, threads, c, "transfer", [&] {
                    const auto start = Clock::now();
                    const Inputs uploaded = make_inputs(c, device);
                    (void)uploaded.call(execution).to_vector<float>();
                    return ms_since(start);
                });
                if (device.type == DeviceType::Vulkan && observe::TraceCollector::enabled()) {
                    const char* shader = std::string(c.op) == "ger" ? "ger" : "gemv";
                    measure(s, where, threads, c, "gpu",
                            [&] { return gpu_time(inputs, execution, shader); });
                }
            }
        }
    }
}

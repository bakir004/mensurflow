// BLAS level 1 (dot, scal, asum, nrm2, copy) through the public API, on the CPU at several thread
// caps and on every CUDA and Vulkan device. Four timings per case, kept apart because they answer
// different questions:
//
//   wall        inputs already on the device; one call plus reading one element of the result,
//               which waits for the GPU. The latency a caller sees: output allocation, recording,
//               submit, GPU work and the wait.
//   pipelined   inputs on the device; `pipeline` calls back to back and one read at the end, per
//               call. The cost per call while the GPU queue stays full (no host wait in between).
//   transfer    inputs uploaded from host memory, the call, and the whole result read back: an op
//               whose data starts and ends on the host. The host values are made once per case,
//               outside the timing.
//   gpu         Vulkan, tracing builds only: the GPU timestamps of the call's own commands (both
//               passes of a two-pass reduction; the transfer command of a contiguous copy), without
//               recording, submit, wait or transfers.
//
// Every timing has 3 warm-up calls and then 3 rounds of 9 samples; each row prints the round's
// median, minimum and maximum and every sample, and GB/s from the bytes the op must move (each
// element it reads and writes once). Run it alone on the machine, with validation off.
//
//   gpu_level1_benchmark [--quick]      (--quick: only the medium cases, one round; a smoke test)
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

enum class View { Plain, Stepped, Transposed };

const char* name(View view) {
    return view == View::Plain ? "plain" : view == View::Stepped ? "stepped" : "transposed";
}

struct Case {
    const char* op; // dot, scal, asum, nrm2, copy
    const char* label;
    std::int64_t n; // elements of each operand (copy of a transposed view: rows = cols = side)
    View view;      // stepped: every second element; transposed: copy of a square's transpose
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

// An operand with the case's layout, built from a host buffer uploaded to `d`.
Tensor operand(const Case& c, Device d, int seed) {
    switch (c.view) {
    case View::Plain:
        return Tensor::from_vector(host_values(c.n, seed), {c.n}, d);
    case View::Stepped:
        return Tensor::from_vector(host_values(2 * c.n, seed), {2 * c.n}, d)
            .slice(0, 0, 2 * c.n, 2);
    case View::Transposed: {
        std::int64_t side = 1;
        while (side * side < c.n) {
            ++side;
        }
        return Tensor::from_vector(host_values(side * side, seed), {side, side}, d).transpose(0, 1);
    }
    }
    return {};
}

// The inputs of one case on one device, and the call.
struct Inputs {
    std::vector<Tensor> tensors;
    std::function<Tensor(Execution)> call;
};

Inputs make_inputs(const Case& c, Device d) {
    const std::string op = c.op;
    const Tensor x = operand(c, d, 1);
    if (op == "dot") {
        const Tensor y = operand(c, d, 2);
        return {{x, y}, [=](Execution e) { return dot(x, y, e); }};
    }
    if (op == "scal") {
        return {{x}, [=](Execution e) { return scal(0.75f, x, e); }};
    }
    if (op == "asum") {
        return {{x}, [=](Execution e) { return asum(x, e); }};
    }
    if (op == "nrm2") {
        return {{x}, [=](Execution e) { return nrm2(x, e); }};
    }
    return {{x}, [=](Execution e) { return copy(x, e); }};
}

// Bytes the op has to move at least: every input element read once, the output written once.
double bytes(const Case& c) {
    const std::string op = c.op;
    const double n = static_cast<double>(c.n);
    if (op == "dot") {
        return 4.0 * 2 * n;
    }
    if (op == "scal" || op == "copy") {
        return 4.0 * 2 * n;
    }
    return 4.0 * n;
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
    std::cout << device << ',' << threads << ',' << c.op << ',' << c.label << ',' << c.n << ','
              << name(c.view) << ',' << metric << ',' << round << ',' << std::setprecision(6)
              << median << ',' << sorted.front() << ',' << sorted.back() << ','
              << bytes(c) / (median * 1e6) << ',';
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

// The GPU timestamps of one call's commands (the gpu:<name> spans), in milliseconds; 0 when
// tracing is not compiled in or the device writes no timestamps.
double gpu_time(const Inputs& inputs, Execution execution, const std::vector<std::string>& names) {
    observe::TraceCollector trace;
    const Tensor result = inputs.call(execution);
    wait_for(result);
    trace.stop();
    double total = 0;
    for (const auto& r : trace.records()) {
        for (const auto& name : names) {
            if (r.name == "gpu:" + name) {
                total += static_cast<double>(r.end_ns - r.start_ns) / 1e6;
            }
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
        std::cerr << "usage: gpu_level1_benchmark [--quick | --rounds N]\n";
        return 1;
    }
    if (s.rounds < 1) {
        std::cerr << "rounds must be positive\n";
        return 1;
    }
    // Small (16 KB, one Vulkan workgroup), medium (4 MB) and large (64 MB) vectors of every op,
    // then the family's edge shapes: every second element read in place, and copy of a transposed
    // square (a strided gather on the device).
    std::vector<Case> cases;
    for (const char* op : {"dot", "scal", "asum", "nrm2", "copy"}) {
        for (const std::int64_t n :
             {std::int64_t{4096}, std::int64_t{1} << 20, std::int64_t{1} << 24}) {
            if (quick && n != (1 << 20)) {
                continue;
            }
            cases.push_back({op,
                             n == 4096        ? "small"
                             : n == (1 << 20) ? "medium"
                                              : "large",
                             n, View::Plain});
        }
    }
    if (!quick) {
        const Case edges[] = {
            {"dot", "stepped", 1 << 22, View::Stepped},
            {"scal", "stepped", 1 << 22, View::Stepped},
            {"asum", "stepped", 1 << 22, View::Stepped},
            {"nrm2", "stepped", 1 << 22, View::Stepped},
            {"copy", "stepped", 1 << 22, View::Stepped},
            {"copy", "transposed", 4096 * 4096, View::Transposed},
        };
        cases.insert(cases.end(), std::begin(edges), std::end(edges));
    }

    std::cout << "device,threads,op,case,n,view,metric,round,median_ms,min_ms,max_ms,gb_per_s,"
                 "samples_ms\n";
    for (const Device device : list_devices()) {
        if (device.type == DeviceType::Metal) {
            continue; // Metal has dot only so far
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
                    const std::vector<std::string> names = {"level1_reduce", "scal", "strided_copy",
                                                            "copy"};
                    measure(s, where, threads, c, "gpu",
                            [&] { return gpu_time(inputs, execution, names); });
                }
            }
        }
    }
}

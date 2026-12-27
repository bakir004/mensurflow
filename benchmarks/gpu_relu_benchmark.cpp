// relu through the public API, on the CPU at several thread caps and on every CUDA device, and
// relu(matmul(a, b)) with everything on the device. The metrics are those of gpu_level1_benchmark:
//
//   wall        inputs already on the device; one call plus reading one element of the result,
//               which waits for the GPU. Includes the output's allocation.
//   pipelined   20 calls back to back and one read at the end, per call. CUDA only: CPU calls are
//               synchronous.
//   transfer    input uploaded from host memory, the call, and the whole result read back. CUDA only.
//
// Every case is checked bit for bit against a scalar reference before it is timed. Then 3 warm-up
// calls and rounds of 9 samples; each row has the round's median, minimum, maximum and samples, and
// GB/s from the bytes relu must move (each element read once and written once; the matmul case has
// no such figure and prints 0). The first CUDA call also compiles the kernel; that time is printed
// to stderr and is not in any row. Run it alone on the machine.
//
//   gpu_relu_benchmark [--quick | --rounds N]
#include "backends/cpu/threads.hpp"
#include "bench.hpp"
#include "mensurflow/mensurflow.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <functional>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

using namespace mensurflow;

namespace {

using Clock = std::chrono::steady_clock;

struct Case {
    std::string label;
    std::int64_t n;   // elements of the result
    std::string view; // plain, stepped (every second element), transposed, matmul
};

std::int64_t side_of(std::int64_t n) {
    std::int64_t side = 1;
    while (side * side < n) {
        ++side;
    }
    return side;
}

std::vector<float> host_values(std::int64_t n, int seed) {
    std::vector<float> v(static_cast<std::size_t>(n));
    for (std::size_t i = 0; i < v.size(); ++i) {
        v[i] = static_cast<float>(static_cast<int>((i * 13 + static_cast<std::size_t>(seed)) % 17) -
                                  8) /
               32.0f;
    }
    return v;
}

// The case's input on `d`, from host values made outside the timing.
Tensor operand(const Case& c, const std::vector<float>& host, Device d) {
    const auto count = static_cast<std::int64_t>(host.size());
    if (c.view == "stepped") {
        return Tensor::from_vector(host, {count}, d).slice(0, 0, count, 2);
    }
    if (c.view == "transposed") {
        return Tensor::from_vector(host, {side_of(count), side_of(count)}, d).transpose(0, 1);
    }
    if (c.view == "matmul") {
        return Tensor::from_vector(host, {side_of(count), side_of(count)}, d);
    }
    return Tensor::from_vector(host, {count}, d);
}

Tensor call(const Case& c, const Tensor& x, Execution on) {
    return c.view == "matmul" ? relu(matmul(x, x, on), on) : relu(x, on);
}

void wait_for(const Tensor& t) {
    float value;
    t.view({t.numel()}).slice(0, 0, 1).copy_to_host(&value);
}

double ms_since(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

void check(const Case& c, const Tensor& x, Execution on) {
    // The matmul case's values are multiples of 1/32 with exact products, so its bits agree too.
    const Tensor on_cpu = x.to(Device{});
    std::vector<float> want =
        (c.view == "matmul" ? matmul(on_cpu, on_cpu, Execution::CPU) : on_cpu).to_vector<float>();
    for (float& v : want) {
        v = v < 0.0f ? 0.0f : v;
    }
    const auto got = call(c, x, on).to_vector<float>();
    bench::check_bits(want.data(), got.data(), want.size(), "relu " + c.label);
}

void measure(const std::string& device, int threads, const Case& c, const char* metric, int rounds,
             const std::function<double()>& sample) {
    for (int i = 0; i < 3; ++i) {
        sample();
    }
    for (int round = 0; round < rounds; ++round) {
        std::vector<double> samples;
        for (int i = 0; i < 9; ++i) {
            samples.push_back(sample());
        }
        auto sorted = samples;
        std::sort(sorted.begin(), sorted.end());
        const double median = sorted[sorted.size() / 2];
        const double bytes = c.view == "matmul" ? 0.0 : 8.0 * static_cast<double>(c.n);
        std::cout << device << ',' << threads << ",relu," << c.label << ',' << c.n << ',' << c.view
                  << ',' << metric << ',' << round << ',' << std::setprecision(6) << median << ','
                  << sorted.front() << ',' << sorted.back() << ',' << bytes / (median * 1e6) << ',';
        for (std::size_t i = 0; i < samples.size(); ++i) {
            std::cout << (i ? ";" : "") << samples[i];
        }
        std::cout << std::endl;
    }
}

} // namespace

int main(int argc, char** argv) {
    int rounds = 3;
    const bool quick = argc == 2 && std::string(argv[1]) == "--quick";
    if (quick) {
        rounds = 1;
    } else if (argc == 3 && std::string(argv[1]) == "--rounds") {
        rounds = std::stoi(argv[2]);
    } else if (argc != 1) {
        std::cerr << "usage: gpu_relu_benchmark [--quick | --rounds N]\n";
        return 1;
    }
    if (rounds < 1) {
        std::cerr << "rounds must be positive\n";
        return 1;
    }
    std::vector<Case> cases = {{"medium", 1 << 20, "plain"}};
    if (!quick) {
        cases = {{"small", 4096, "plain"},
                 {"medium", 1 << 20, "plain"},
                 {"large", 1 << 24, "plain"},
                 {"stepped", 1 << 22, "stepped"},
                 {"transposed", 1 << 24, "transposed"},
                 {"after matmul", 1 << 20, "matmul"}};
    }
    std::cout << "device,threads,op,case,n,view,metric,round,median_ms,min_ms,max_ms,gb_per_s,"
                 "samples_ms\n";
    for (const Device device : list_devices()) {
        if (device.type != DeviceType::CPU && device.type != DeviceType::CUDA) {
            continue; // no relu kernel there yet
        }
        const bool gpu = device.type == DeviceType::CUDA;
        const Execution on = gpu ? Execution::GPU : Execution::CPU;
        const std::string where = to_string(device);
        if (gpu) {
            const Tensor x = Tensor::from_vector(host_values(16, 1), {16}, device);
            const auto start = Clock::now();
            wait_for(relu(x, on));
            std::cerr << where << ": first call, kernel compilation included: " << ms_since(start)
                      << " ms\n";
        }
        const std::vector<int> caps =
            gpu ? std::vector<int>{cpu::max_threads()}
                : std::vector<int>{1, std::max(1, cpu::max_threads() / 2), cpu::max_threads()};
        for (const int threads : caps) {
            cpu::set_max_threads(threads);
            for (const Case& c : cases) {
                const auto host = host_values(c.view == "stepped" ? 2 * c.n : c.n, 1);
                const Tensor x = operand(c, host, device);
                check(c, x, on);
                measure(where, threads, c, "wall", rounds, [&] {
                    const auto start = Clock::now();
                    wait_for(call(c, x, on));
                    return ms_since(start);
                });
                if (!gpu) {
                    continue;
                }
                measure(where, threads, c, "pipelined", rounds, [&] {
                    const auto start = Clock::now();
                    Tensor last;
                    for (int i = 0; i < 20; ++i) {
                        last = call(c, x, on);
                    }
                    wait_for(last);
                    return ms_since(start) / 20;
                });
                measure(where, threads, c, "transfer", rounds, [&] {
                    const auto start = Clock::now();
                    (void)call(c, operand(c, host, device), on).to_vector<float>();
                    return ms_since(start);
                });
            }
        }
    }
}

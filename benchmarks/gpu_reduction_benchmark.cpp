// Synchronized public API wall time, including allocation. Inputs are resident.
// The scalar readback is outside the timed region.
#include "backends/cpu/threads.hpp"
#include "bench.hpp"
#include "mensurflow/mensurflow.hpp"

#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <vector>

using namespace mensurflow;

namespace {
void run(Device d, int n, int stride) {
    std::vector<float> host(n * stride);
    double total = 0;
    for (int i = 0; i < n * stride; ++i) {
        host[i] = static_cast<float>(i % 31 - 14) / 16.0f;
        if (i % stride == 0)
            total += host[i];
    }
    Tensor x = Tensor::from_vector(host, {n * stride}, d);
    if (stride > 1)
        x = x.slice(0, 0, n * stride, stride);
    const auto on = d.type == DeviceType::CPU ? Execution::CPU : Execution::GPU;
    for (bool average : {false, true}) {
        Tensor result;
        auto call = [&] {
            result = average ? mean(x, on) : sum(x, on);
            synchronize(d);
        };
        auto read = [&] { return result.item<float>(); };
        call();
        if (result.device() != d || read() != static_cast<float>(average ? total / n : total)) {
            throw std::runtime_error("reduction reference mismatch on " + to_string(d));
        }
        const auto s = bench::measure({3, 9, 0.0, 0.2, 9}, call, read);
        std::cout << to_string(d) << ',' << cpu::max_threads() << ',' << (average ? "mean" : "sum")
                  << ',' << n << ',' << stride << ',' << s.median_s * 1e3 << ',' << s.min_s * 1e3
                  << ',' << s.max_s * 1e3 << ',' << n / s.median_s << ',';
        for (std::size_t i = 0; i < s.runs_s.size(); ++i) {
            std::cout << (i ? ";" : "") << s.runs_s[i] * 1e3;
        }
        std::cout << '\n';
    }
}
} // namespace

int main() {
    std::cout
        << std::setprecision(10)
        << "device,cpu_thread_cap,op,n,stride,median_ms,min_ms,max_ms,elements_per_s,samples_ms\n";
    for (Device d : list_devices()) {
        if (d.type == DeviceType::CPU || d.type == DeviceType::CUDA) {
            for (int n : {1024, 1000003, 10000000})
                run(d, n, 1);
            run(d, 1000003, 2);
        }
    }
}

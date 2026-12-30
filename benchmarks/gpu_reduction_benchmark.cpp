// Synchronized public API wall time, including allocation. Inputs are resident.
// Readback is outside the timed region. Use --axis for axis sums/means or --extrema for full max/min.
#include "backends/cpu/threads.hpp"
#include "bench.hpp"
#include "mensurflow/mensurflow.hpp"

#include <algorithm>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

using namespace mensurflow;

namespace {
struct Case {
    int rows, cols;
    int axis; // -1 denotes the original full-vector benchmark
    int stride = 1;
    bool transpose = false;
    bool keepdim = false;
};

void run(Device d, const Case& c, bool extrema = false) {
    const bool axis = c.axis >= 0;
    const int n = c.rows * c.cols;
    const int width = axis ? (c.axis == 0 ? c.rows : c.cols) : n;
    std::vector<float> host(n * c.stride);
    std::vector<double> totals(n / width);
    float high = -std::numeric_limits<float>::infinity();
    float low = std::numeric_limits<float>::infinity();
    for (int i = 0; i < n * c.stride; ++i) {
        host[i] = static_cast<float>(i % 31 - 14) / 16.0f;
        if (i % c.stride != 0)
            continue;
        if (extrema) {
            high = std::max(high, host[i]);
            low = std::min(low, host[i]);
            continue;
        }
        const int row = c.transpose ? i % c.rows : i / c.cols;
        const int col = c.transpose ? i / c.rows : i % c.cols;
        totals[axis ? (c.axis == 0 ? col : row) : 0] += host[i];
    }
    const Shape shape =
        !axis ? Shape{n * c.stride} : (c.transpose ? Shape{c.cols, c.rows} : Shape{c.rows, c.cols});
    Tensor x = Tensor::from_vector(host, shape, d);
    if (c.stride > 1)
        x = x.slice(0, 0, n * c.stride, c.stride);
    if (c.transpose)
        x = x.transpose(0, 1);
    Shape expected;
    if (axis) {
        expected = x.shape();
        if (c.keepdim)
            expected[c.axis] = 1;
        else
            expected.erase(expected.begin() + c.axis);
    }
    const auto on = d.type == DeviceType::CPU ? Execution::CPU : Execution::GPU;
    enum class Op { Sum, Mean, Max, Min };
    for (Op op : {extrema ? Op::Max : Op::Sum, extrema ? Op::Min : Op::Mean}) {
        const bool average = op == Op::Mean;
        const char* name = extrema ? (op == Op::Max ? "max" : "min") : (average ? "mean" : "sum");
        Tensor result;
        auto call = [&] {
            if (extrema) {
                result = op == Op::Max ? max(x, on) : min(x, on);
            } else if (axis) {
                result = average ? mean(x, c.axis, c.keepdim, on) : sum(x, c.axis, c.keepdim, on);
            } else {
                result = average ? mean(x, on) : sum(x, on);
            }
            synchronize(d);
        };
        call();
        if (result.device() != d || result.shape() != expected) {
            throw std::runtime_error("reduction output mismatch on " + to_string(d));
        }
        const auto values = result.to_vector<float>();
        for (std::size_t i = 0; i < totals.size(); ++i) {
            const float want = extrema ? (op == Op::Max ? high : low)
                                       : static_cast<float>(totals[i] / (average ? width : 1));
            if (values[i] != want) {
                throw std::runtime_error("reduction reference mismatch on " + to_string(d));
            }
        }
        auto read = [&] { return result.to_vector<float>().front(); };
        const auto s = bench::measure({3, 9, 0.0, 0.2, 9}, call, read);
        std::cout << to_string(d) << ',' << cpu::max_threads() << ',' << name << ',' << n << ',';
        if (axis) {
            std::cout << c.rows << ',' << c.cols << ',' << c.axis << ',' << c.keepdim << ','
                      << (c.transpose ? "transposed" : "row_major") << ',' << x.strides()[c.axis]
                      << ',';
        } else {
            std::cout << c.stride << ',';
        }
        std::cout << s.median_s * 1e3 << ',' << s.min_s * 1e3 << ',' << s.max_s * 1e3 << ','
                  << n / s.median_s << ',';
        for (std::size_t i = 0; i < s.runs_s.size(); ++i) {
            std::cout << (i ? ";" : "") << s.runs_s[i] * 1e3;
        }
        std::cout << '\n';
    }
}
} // namespace

int main(int argc, char** argv) {
    const bool axis = argc == 2 && std::string(argv[1]) == "--axis";
    const bool extrema = argc == 2 && std::string(argv[1]) == "--extrema";
    if (argc != 1 && !axis && !extrema) {
        std::cerr << "usage: gpu_reduction_benchmark [--axis | --extrema]\n";
        return 1;
    }
    std::cout << std::setprecision(10) << "device,cpu_thread_cap,op,n,"
              << (axis ? "rows,cols,axis,keepdim,layout,axis_stride," : "stride,")
              << "median_ms,min_ms,max_ms,elements_per_s,samples_ms\n";
    for (Device d : list_devices()) {
        if (d.type != DeviceType::CPU && d.type != DeviceType::CUDA)
            continue;
        if (axis) {
            run(d, {1024, 1024, 1});
            run(d, {1024, 1024, 0});
            run(d, {4096, 32, 1});
            run(d, {32, 32768, 1});
            run(d, {1024, 1024, 0, 1, true, true});
        } else {
            for (int n : {1024, 1000003, 10000000})
                run(d, {1, n, -1}, extrema);
            run(d, {1, 1000003, -1, 2}, extrema);
        }
    }
}

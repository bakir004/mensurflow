// How long the thread pool's idle workers should spin (set_pool_spin_us) before they sleep, timed
// the way a program uses matmul: each iteration is one product followed by something else, and the
// product's time is what the spin decides. After the spin runs out the workers sleep, their cores go
// idle, and the next product runs up to 35% slower on the 5900X (docs/MATMUL_OPTIMIZATION.md section
// 33); a longer spin keeps them awake but takes cores from whatever runs in between. The library
// default is 50000 since that section.
//
// Between products, per scenario:
//   none     nothing (products back to back)
//   eltwise  relu and add over C, the elementwise ops a layer does next (OpenMP threads, not the pool)
//   busy     `gap` ms of single-threaded work on the calling thread (Python, data loading)
//   idle     `gap` ms of sleep (a program waiting for input)
// For each spin value and scenario: median ms of the product, and of what came between it.
//
//   pool_spin_benchmark [key=v1,v2,...] ...
//     spin=     microseconds (default 2000,10000,50000,200000)
//     gap=      ms of busy work / sleep between products (default 1,5,20)
//     m= n= k=  product size (default 2048,2048,2048)
//     iters=    products per measurement (default 20)
//     rounds=   passes over all spin values, alternating (default 3)
#include "backends/cpu/thread_pool.hpp"
#include "backends/cpu/threads.hpp"
#include "mensurflow/mensurflow.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace mf = mensurflow;
namespace cpu = mensurflow::cpu;

namespace {

using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point t) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
}

std::vector<std::int64_t> parse_list(const std::string& text) {
    std::vector<std::int64_t> values;
    std::stringstream stream(text);
    std::string item;
    while (std::getline(stream, item, ',')) {
        if (!item.empty()) {
            values.push_back(std::atoll(item.c_str()));
        }
    }
    return values;
}

double median_of(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    return values[values.size() / 2];
}

// Single-threaded arithmetic for `ms` milliseconds on the calling thread.
void busy_for(double ms) {
    const auto start = Clock::now();
    volatile double x = 1.0;
    while (ms_since(start) < ms) {
        for (int i = 0; i < 1000; ++i) {
            x = x * 1.0000001 + 1e-9;
        }
    }
}

struct Scenario {
    std::string name;
    std::int64_t gap; // ms, for busy and idle
};

} // namespace

int main(int argc, char** argv) {
    std::map<std::string, std::vector<std::int64_t>> options = {
        {"spin", {2000, 10000, 50000, 200000}}, {"gap", {1, 5, 20}}, {"m", {2048}},
        {"n", {2048}}, {"k", {2048}}, {"iters", {20}}, {"rounds", {3}}};
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        const auto eq = arg.find('=');
        if (eq == std::string::npos || options.find(arg.substr(0, eq)) == options.end()) {
            std::fprintf(stderr, "unknown argument '%s' (see the comment at the top of the file)\n",
                         argv[i]);
            return 2;
        }
        options[arg.substr(0, eq)] = parse_list(arg.substr(eq + 1));
    }
    const std::int64_t m = options["m"][0], n = options["n"][0], k = options["k"][0];
    const std::int64_t iters = std::max<std::int64_t>(3, options["iters"][0]);
    const std::int64_t rounds = std::max<std::int64_t>(1, options["rounds"][0]);
    const std::vector<std::int64_t>& spins = options["spin"];
    const std::int64_t original = cpu::pool_spin_us();

    std::vector<Scenario> scenarios = {{"none", 0}, {"eltwise", 0}};
    for (const std::int64_t g : options["gap"]) {
        scenarios.push_back({"busy", g});
    }
    for (const std::int64_t g : options["gap"]) {
        scenarios.push_back({"idle", g});
    }

    const mf::Tensor a = mf::uniform({m, k}, -1, 1, 1);
    const mf::Tensor b = mf::uniform({k, n}, -1, 1, 2);
    const double gflop = 2.0 * static_cast<double>(m) * static_cast<double>(n) *
                         static_cast<double>(k) / 1e9;
    std::printf("=== Pool spin before sleeping: a product, then something else, repeated ===\n");
    std::printf("product %lld x %lld x %lld, %d threads, %lld products per measurement, median of "
                "%lld alternated rounds\n",
                static_cast<long long>(m), static_cast<long long>(n), static_cast<long long>(k),
                cpu::max_threads(), static_cast<long long>(iters), static_cast<long long>(rounds));
    std::printf("each cell: product GFLOP/s / ms of what came between (eltwise: relu + add over C)\n\n");

    // results[scenario][spin] = per-round medians
    std::map<std::size_t, std::map<std::int64_t, std::vector<double>>> product_rate, between_ms;
    for (std::int64_t round = 0; round < rounds; ++round) {
        for (std::size_t s = 0; s < scenarios.size(); ++s) {
            for (const std::int64_t spin : spins) {
                cpu::set_pool_spin_us(spin);
                mf::Tensor c = mf::matmul(a, b, mf::Execution::CPU); // warm-up
                std::vector<double> product, between;
                for (std::int64_t i = 0; i < iters; ++i) {
                    auto t = Clock::now();
                    c = mf::matmul(a, b, mf::Execution::CPU);
                    product.push_back(ms_since(t));
                    t = Clock::now();
                    const Scenario& sc = scenarios[s];
                    if (sc.name == "eltwise") {
                        const mf::Tensor r = mf::relu(c, mf::Execution::CPU);
                        const mf::Tensor sum = mf::add(r, c, mf::Execution::CPU);
                        (void)sum;
                    } else if (sc.name == "busy") {
                        busy_for(static_cast<double>(sc.gap));
                    } else if (sc.name == "idle") {
                        std::this_thread::sleep_for(std::chrono::milliseconds(sc.gap));
                    }
                    between.push_back(ms_since(t));
                }
                product_rate[s][spin].push_back(gflop / (median_of(product) / 1e3));
                between_ms[s][spin].push_back(median_of(between));
            }
        }
    }
    cpu::set_pool_spin_us(original);

    std::printf("%-12s", "between");
    for (const std::int64_t spin : spins) {
        std::printf(" | spin %6lld us     ", static_cast<long long>(spin));
    }
    std::printf("\n");
    for (std::size_t s = 0; s < scenarios.size(); ++s) {
        std::string label = scenarios[s].name;
        if (scenarios[s].name == "busy" || scenarios[s].name == "idle") {
            label += " " + std::to_string(scenarios[s].gap) + " ms";
        }
        std::printf("%-12s", label.c_str());
        for (const std::int64_t spin : spins) {
            std::printf(" | %7.1f / %7.3f", median_of(product_rate[s][spin]),
                        median_of(between_ms[s][spin]));
        }
        std::printf("\n");
    }
    return 0;
}

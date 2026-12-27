// A/B tile experiments through public matmul; allocation + one-element readback included.
#include "bench.hpp"
#include "core/tuning.hpp"
#include "mensurflow/mensurflow.hpp"
#include "../../observability/trace_collector.hpp"
#ifdef MF_TUNE_VULKAN
#include "backends/vulkan/core/device.hpp"
#endif

#include <array>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <memory>

using namespace mensurflow;
namespace {

Tensor input(Shape shape, Device device, bool second) {
    std::vector<float> values(static_cast<std::size_t>(numel(shape)));
    if (second) {
        bench::fill_b(values.data(), values.size());
    } else {
        bench::fill_a(values.data(), values.size());
    }
    return Tensor::from_vector(values, shape, device);
}

void wait(const Tensor& result) {
    float value;
    result.view({result.numel()}).slice(0, 0, 1).copy_to_host(&value);
    bench::consume(value);
}

void row(const char* device, const Shape& shape, const std::array<int, 5>& tile,
         int round, const char* metric, const std::vector<double>& samples) {
    auto sorted = samples;
    std::sort(sorted.begin(), sorted.end());
    const double median = sorted[sorted.size() / 2];
    std::cout << device;
    for (auto n : shape) {
        std::cout << ',' << n;
    }
    for (auto n : tile) {
        std::cout << ',' << n;
    }
    std::cout << ',' << round << ',' << metric << ',' << median << ',' << sorted.front()
              << ',' << sorted.back() << ',' << 2.0 * shape[0] * shape[1] * shape[2] / median / 1e6
              << ',';
    for (std::size_t i = 0; i < samples.size(); ++i) {
        std::cout << (i == 0 ? "" : ";") << samples[i];
    }
    std::cout << std::endl;
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (!observe::TraceCollector::enabled()) {
            throw std::runtime_error("tracing build required");
        }
        AutotuneOptions automatic;
        automatic.mode = AutotuneMode::Off;
        configure_autotune(automatic);
        const int rounds = argc > 1 ? std::stoi(argv[1]) : 3;
        if (rounds < 1 || argc > 4 || (argc >= 3 && std::string(argv[2]) != "--require-validation")) {
            throw std::invalid_argument(
                "usage: vulkan_matmul_tune_benchmark [rounds] [--require-validation [profile]]");
        }
        const std::vector<std::array<int, 5>> tiles = {
            {64, 64, 16, 4, 4}, {32, 32, 16, 2, 2}, {32, 64, 16, 4, 4}, {64, 64, 32, 4, 4},
            {64, 128, 16, 4, 8}, {128, 64, 16, 8, 4}, {128, 128, 16, 8, 8}, {64, 64, 16, 4, 8}};
        const Device vulkan = parse_device("vulkan:0");
        const Device cuda = parse_device("cuda:0");
        (void)list_devices();
        const bool strict = argc > 2 && std::string(argv[2]) == "--require-validation";
        std::unique_ptr<Tuner> profile;
        if (argc == 4) {
            profile = std::make_unique<Tuner>(argv[3]);
            if (profile->size() != 3) {
                throw std::runtime_error("expected three profile entries for this machine");
            }
        }
#ifdef MF_TUNE_VULKAN
        if (strict && !vk::sync_validation_enabled()) {
            throw std::runtime_error("synchronization validation required");
        }
#else
        if (strict) throw std::runtime_error("Vulkan build required");
#endif
        std::cout << std::setprecision(9)
                  << "device,m,n,k,bm,bn,bk,tm,tn,round,metric,median_ms,min_ms,max_ms,gflops,samples_ms\n";
        for (const Shape& shape : {Shape{64, 64, 64}, Shape{127, 193, 65}, Shape{1024, 1024, 1024}}) {
            const auto m = shape[0], n = shape[1], k = shape[2];
            // Independent double-accumulation reference, outside all timing.
            const auto av = input({m, k}, {}, false).to_vector<float>();
            const auto bv = input({k, n}, {}, true).to_vector<float>();
            std::vector<float> expected(static_cast<std::size_t>(m * n));
            for (std::int64_t r = 0; r < m; ++r) {
                for (std::int64_t c = 0; c < n; ++c) {
                    double sum = 0;
                    for (std::int64_t q = 0; q < k; ++q) {
                        sum += static_cast<double>(av[r * k + q]) * bv[q * n + c];
                    }
                    expected[r * n + c] = static_cast<float>(sum);
                }
            }
            for (const Device device : {cuda, vulkan}) {
                const Tensor a = input({m, k}, device, false);
                const Tensor b = input({k, n}, device, true);
                if (device == vulkan && profile) {
                    const Algorithm algorithm([](const std::vector<Tensor>& inputs) {
                        return std::vector<Tensor>{matmul(inputs[0], inputs[1], Execution::GPU)};
                    });
                    const auto actual = algorithm.run({a, b}, *profile).front().to_vector<float>();
                    bench::check_close(expected.data(), actual.data(), actual.size(), 1e-4,
                                       "loaded matmul profile");
                }
                const auto tile_count = device == cuda ? 1 : tiles.size();
                for (int round = 0; round < rounds; ++round) {
                    for (std::size_t index = 0; index < tile_count; ++index) {
                        // Reverse the sweep on alternating rounds to expose clock/order effects.
                        const auto& tile = tiles[round % 2 ? tile_count - 1 - index : index];
                        detail::TuningCache cache;
                        cache.store({detail::machine_name(), "matmul", "vulkan", 1,
                            "m=" + std::to_string(m) + " n=" + std::to_string(n) + " k=" + std::to_string(k),
                            {{"bm", tile[0]}, {"bn", tile[1]}, {"bk", tile[2]}, {"tm", tile[3]}, {"tn", tile[4]}}});
                        detail::TuningScope scope({&cache, nullptr});
                        const auto call = [&] { return matmul(a, b, Execution::GPU); };
                        const auto actual = call().to_vector<float>();
                        bench::check_close(expected.data(), actual.data(), actual.size(), 1e-4, "matmul tile");
                        Tensor result;
                        bench::Config config;
                        config.warmups = 3;
                        config.repeats = 9;
                        config.min_sample_s = 0;
                        config.slow_call_s = 1e9;
                        const auto sample = bench::measure(config, [&] { result = call(); wait(result); },
                            [&] { result = Tensor{}; return 0.0; });
                        std::vector<double> wall;
                        for (auto seconds : sample.runs_s) {
                            wall.push_back(seconds * 1000);
                        }
                        row(device == cuda ? "cuda:0" : "vulkan:0", shape, tile, round, "wall", wall);
                        if (device == vulkan) {
                            std::vector<double> gpu;
                            for (int i = 0; i < config.repeats; ++i) {
                                observe::TraceCollector trace;
                                wait(call());
                                trace.stop();
                                double total = 0;
                                for (const auto& event : trace.records()) {
                                    if (event.name == "gpu:matmul") {
                                        total += static_cast<double>(event.end_ns - event.start_ns) / 1e6;
                                    }
                                }
                                if (total <= 0) {
                                    throw std::runtime_error("no GPU timestamps");
                                }
                                gpu.push_back(total);
                            }
                            row("vulkan:0", shape, tile, round, "gpu", gpu);
                        }
                    }
                }
            }
        }
#ifdef MF_TUNE_VULKAN
        if (vk::validation_errors()) {
            throw std::runtime_error("Vulkan validation errors");
        }
        if (strict) {
            std::cerr << "All tile configurations passed; Vulkan validation errors: 0\n";
        }
#endif
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

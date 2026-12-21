// A whole training step through the public API (forward, autograd backward, SGD update), timed per
// step, with the two library-wide settings of docs/MATMUL_OPTIMIZATION.md sections 33-34 switched
// on and off: the pool's spin before its workers sleep (2 ms before, 50 ms now) and the cache of
// freed large CPU buffers (off before, on now). The products, the elementwise ops, the loss and the
// optimizer all run as a user's program runs them, so this shows what the two settings give a
// program rather than one op. The PyTorch side is benchmarks/reference/train_step.py (same models,
// same batch sizes).
//
// Models:
//   mlp   784 -> 1024 -> 1024 -> 10, relu, cross-entropy (an MNIST-sized classifier)
//   ffn   768 -> 3072 -> 768, relu, mean squared error (a transformer feed-forward block)
//
//   train_step_benchmark [key=v1,v2,...] ...
//     model=    mlp,ffn                  (default both)
//     batch=    rows per step            (default 64,256 for mlp; 512 for ffn)
//     steps=    timed steps per setting  (default 30)
//     rounds=   passes over the settings, alternating (default 3)
//     gap=      ms of sleep between steps (default 0; a data loader that keeps the CPU idle)
//     threads=  thread counts            (default all hardware threads)
#include "backends/cpu/buffer_cache.hpp"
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

std::vector<std::string> split(const std::string& text) {
    std::vector<std::string> items;
    std::stringstream stream(text);
    std::string item;
    while (std::getline(stream, item, ',')) {
        if (!item.empty()) {
            items.push_back(item);
        }
    }
    return items;
}

double median_of(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    return values[values.size() / 2];
}

struct Layer {
    mf::Tensor weight; // [in, out]
    mf::Tensor bias;   // [out]
};

// One model: its layers, an input batch and a target, and how to compute the loss.
struct Model {
    std::string name;
    std::vector<Layer> layers;
    mf::Tensor input;
    mf::Tensor labels; // mlp: int64 class per row
    mf::Tensor target; // ffn: same shape as the output

    mf::Tensor loss() const {
        mf::Tensor x = input;
        for (std::size_t i = 0; i < layers.size(); ++i) {
            x = mf::bias_add(mf::matmul(x, layers[i].weight, mf::Execution::CPU), layers[i].bias,
                             mf::Execution::CPU);
            if (i + 1 < layers.size()) {
                x = mf::relu(x, mf::Execution::CPU);
            }
        }
        return name == "mlp" ? mf::cross_entropy(x, labels, mf::Reduction::Mean, mf::Execution::CPU)
                             : mf::mse_loss(x, target, mf::Reduction::Mean, mf::Execution::CPU);
    }

    void step(float learning_rate) {
        for (Layer& layer : layers) {
            layer.weight.zero_grad();
            layer.bias.zero_grad();
        }
        const mf::Tensor value = loss();
        value.backward();
        for (Layer& layer : layers) {
            mf::sgd(layer.weight, layer.weight.grad(), learning_rate, 0.0f, 0.0f, nullptr,
                    mf::Execution::CPU);
            mf::sgd(layer.bias, layer.bias.grad(), learning_rate, 0.0f, 0.0f, nullptr,
                    mf::Execution::CPU);
        }
    }
};

Model make_model(const std::string& name, std::int64_t batch) {
    Model model;
    model.name = name;
    const std::vector<std::int64_t> widths =
        name == "mlp" ? std::vector<std::int64_t>{784, 1024, 1024, 10}
                      : std::vector<std::int64_t>{768, 3072, 768};
    std::uint64_t seed = 1;
    for (std::size_t i = 0; i + 1 < widths.size(); ++i) {
        const float scale = 1.0f / static_cast<float>(widths[i]);
        Layer layer{mf::uniform({widths[i], widths[i + 1]}, -scale, scale, seed++),
                    mf::Tensor::zeros({widths[i + 1]})};
        layer.weight.set_requires_grad();
        layer.bias.set_requires_grad();
        model.layers.push_back(layer);
    }
    model.input = mf::uniform({batch, widths.front()}, -1, 1, seed++);
    if (name == "mlp") {
        std::vector<std::int64_t> labels(static_cast<std::size_t>(batch));
        for (std::size_t i = 0; i < labels.size(); ++i) {
            labels[i] = static_cast<std::int64_t>(i % 10);
        }
        model.labels = mf::Tensor::from_vector(labels, {batch});
    } else {
        model.target = mf::uniform({batch, widths.back()}, -1, 1, seed++);
    }
    return model;
}

struct Setting {
    const char* label;
    std::int64_t spin_us;
    bool cache;
};

} // namespace

int main(int argc, char** argv) {
    std::map<std::string, std::string> options = {{"model", "mlp,ffn"}, {"batch", ""},
                                                  {"steps", "30"},       {"rounds", "3"},
                                                  {"gap", "0"},          {"threads", ""}};
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        const auto eq = arg.find('=');
        if (eq == std::string::npos || options.find(arg.substr(0, eq)) == options.end()) {
            std::fprintf(stderr, "unknown argument '%s' (see the comment at the top of the file)\n",
                         argv[i]);
            return 2;
        }
        options[arg.substr(0, eq)] = arg.substr(eq + 1);
    }
    const int steps = std::max(3, std::atoi(options["steps"].c_str()));
    const int rounds = std::max(1, std::atoi(options["rounds"].c_str()));
    const int gap_ms = std::max(0, std::atoi(options["gap"].c_str()));
    const int most = cpu::max_threads();
    std::vector<int> threads;
    for (const std::string& t : split(options["threads"])) {
        threads.push_back(std::clamp(std::atoi(t.c_str()), 1, most));
    }
    if (threads.empty()) {
        threads.push_back(most);
    }

    const std::size_t cache_default = cpu::buffer_cache_limit();
    const std::int64_t spin_default = cpu::pool_spin_us();
    const Setting settings[] = {{"before (spin 2 ms, no cache)", 2000, false},
                                {"spin 50 ms only", 50000, false},
                                {"cache only", 2000, true},
                                {"now (spin 50 ms + cache)", 50000, true}};

    std::printf("=== A training step through the API: forward, backward, SGD (CPU, float32) ===\n");
    std::printf("median ms per step over %d steps, median of %d alternated rounds; gap between "
                "steps %d ms\n\n",
                steps, rounds, gap_ms);
    std::printf("%-5s %6s %4s |", "model", "batch", "thr");
    for (const Setting& s : settings) {
        std::printf(" %28s |", s.label);
    }
    std::printf(" now / before\n");

    for (const std::string& name : split(options["model"])) {
        std::vector<std::int64_t> batches;
        for (const std::string& b : split(options["batch"])) {
            batches.push_back(std::atoll(b.c_str()));
        }
        if (batches.empty()) {
            batches = name == "mlp" ? std::vector<std::int64_t>{64, 256}
                                    : std::vector<std::int64_t>{512};
        }
        for (const std::int64_t batch : batches) {
            for (const int t : threads) {
                cpu::set_max_threads(t);
                Model model = make_model(name, batch);
                std::map<int, std::vector<double>> per_setting;
                for (int round = 0; round < rounds; ++round) {
                    for (int s = 0; s < 4; ++s) {
                        cpu::set_pool_spin_us(settings[s].spin_us);
                        cpu::set_buffer_cache_limit(settings[s].cache ? cache_default : 0);
                        model.step(1e-3f); // warm-up, not timed
                        std::vector<double> times;
                        for (int i = 0; i < steps; ++i) {
                            if (gap_ms > 0) {
                                std::this_thread::sleep_for(std::chrono::milliseconds(gap_ms));
                            }
                            const auto start = Clock::now();
                            model.step(1e-3f);
                            times.push_back(
                                std::chrono::duration<double, std::milli>(Clock::now() - start)
                                    .count());
                        }
                        per_setting[s].push_back(median_of(times));
                    }
                }
                std::printf("%-5s %6lld %4d |", name.c_str(), static_cast<long long>(batch), t);
                for (int s = 0; s < 4; ++s) {
                    std::printf(" %25.3f ms |", median_of(per_setting[s]));
                }
                std::printf(" %.2fx faster\n",
                            median_of(per_setting[0]) / median_of(per_setting[3]));
                std::fflush(stdout);
            }
        }
    }
    cpu::set_pool_spin_us(spin_default);
    cpu::set_buffer_cache_limit(cache_default);
    cpu::set_max_threads(most);
    return 0;
}

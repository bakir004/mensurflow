// The auto-tuner (mf::Tuner, docs/AUTOTUNING.md) on the 25 network-shaped products of
// gemm_shapes_openblas_benchmark: for each product and thread count, the CPU matmul's settings (the
// packed kernel's team, kc, mc, nc; on a CPU without it the plain loops' tiles) are searched and the
// default and the tuned time printed. The results file it writes is what a teammate sends back
// (docs/plan/MATMUL_PORTING.md): which settings win on their CPU, and by how much, show which
// defaults are worth changing for that kind of CPU.
//
//   gemm_shapes_tune_benchmark [key=value] ...
//     threads=   thread counts, comma separated  (default: physical cores and all hardware threads)
//     file=      results file                    (default gemm_shapes_tuning.txt; results already
//                                                 in it are reused, not measured again)
//     retune=1   measure again what the file already has
//     only=      1-based numbers of the shapes to tune (default: all)
//     shape=     m,n,k: tune these products instead of the list (several: m,n,k,m,n,k,...)
//     search=    binary (default) or exhaustive (every point; much slower)
//     mintime=   milliseconds of timing per point (default 50)
//
// Each call is tuned through the normal dispatch, so the transposed layouts of the gradients are
// strided views, as in a network. Speedups under about 5% are noise on a desktop.
#include "gemm_shapes.hpp"

#include "backends/cpu/affinity.hpp"
#include "backends/cpu/threads.hpp"
#include "mensurflow/mensurflow.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iterator>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace mf = mensurflow;
namespace cpu = mensurflow::cpu;

namespace {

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

} // namespace

int main(int argc, char** argv) {
    std::map<std::string, std::string> options = {{"threads", ""},  {"file", "gemm_shapes_tuning.txt"},
                                                  {"retune", "0"},  {"only", ""}, {"shape", ""},
                                                  {"search", "binary"}, {"mintime", "50"}};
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
    const int most = cpu::max_threads();
    std::vector<std::int64_t> threads = parse_list(options["threads"]);
    if (threads.empty()) {
        const int cores = cpu::physical_core_count();
        if (cores > 0 && cores < most) {
            threads.push_back(cores);
        }
        threads.push_back(most);
    }
    threads.erase(std::remove_if(threads.begin(), threads.end(),
                                 [&](std::int64_t t) { return t < 1 || t > most; }),
                  threads.end());
    const std::vector<std::int64_t> only = parse_list(options["only"]);
    std::vector<gemm_shapes::Shape> list(std::begin(gemm_shapes::shapes), std::end(gemm_shapes::shapes));
    const std::vector<std::int64_t> custom = parse_list(options["shape"]);
    if (custom.size() >= 3) {
        list.clear();
        for (std::size_t i = 0; i + 2 < custom.size(); i += 3) {
            list.push_back({"custom", custom[i], custom[i + 1], custom[i + 2], 0});
        }
    }

    mf::TuneOptions tune_options;
    tune_options.retune = options["retune"] == "1";
    tune_options.search = options["search"] == "exhaustive" ? mf::SearchMethod::Exhaustive
                                                            : mf::SearchMethod::BinarySampling;
    tune_options.min_time_s = std::atof(options["mintime"].c_str()) / 1000.0;

    mf::Tuner tuner(options["file"]);
    std::printf("=== The auto-tuner on the network-shaped matmuls (CPU, float32) ===\n");
    std::printf("tunable settings of the CPU matmul:");
    for (const mf::TunableKernelInfo& k : mf::tunable_kernels()) {
        if (k.name == "matmul" && k.device == "cpu") {
            for (const std::string& p : k.params) {
                std::printf(" %s", p.c_str());
            }
        }
    }
    std::printf("\nresults file: %s (%zu results already stored)\n", tuner.path().c_str(),
                tuner.size());
    std::printf("GFLOP/s from the tuner's median times; speedup = default / tuned time\n\n");
    std::printf("%-34s %6s %6s %6s %4s | %8s %8s %7s | %s\n", "shape", "m", "n", "k", "thr",
                "default", "tuned", "speedup", "tuned settings (* = reused from the file)");

    std::map<std::int64_t, std::vector<double>> speedups; // per thread count
    for (const std::int64_t t : threads) {
        cpu::set_max_threads(static_cast<int>(t));
        int number = 0;
        for (const gemm_shapes::Shape& shape : list) {
            ++number;
            if (!only.empty() && std::find(only.begin(), only.end(), number) == only.end()) {
                continue;
            }
            const std::int64_t m = shape.m, n = shape.n, k = shape.k;
            const int layout = shape.layout;
            // Stored as the network stores them; the transposes are views, not copies.
            const mf::Tensor a = layout == 1 ? mf::uniform({k, m}, -1, 1, 1) : mf::uniform({m, k}, -1, 1, 1);
            const mf::Tensor b = layout == 2 ? mf::uniform({n, k}, -1, 1, 2) : mf::uniform({k, n}, -1, 1, 2);
            const mf::Algorithm product([layout](const std::vector<mf::Tensor>& in) {
                const mf::Tensor x = layout == 1 ? in[0].transpose(0, 1) : in[0];
                const mf::Tensor y = layout == 2 ? in[1].transpose(0, 1) : in[1];
                return std::vector<mf::Tensor>{mf::matmul(x, y, mf::Execution::CPU)};
            });
            const mf::TuneReport report = tuner.tune(product, {a, b}, tune_options);
            const double flops = 2.0 * static_cast<double>(m) * static_cast<double>(n) *
                                 static_cast<double>(k);
            for (const mf::TunedCall& call : report.calls) {
                if (call.op != "matmul" || call.device.rfind("cpu", 0) != 0) {
                    continue;
                }
                std::string settings;
                for (const auto& [name, value] : call.best_settings) {
                    if (value != 0 || name == "team") { // the other kernel's settings are all 0
                        settings += (settings.empty() ? "" : " ") + name + "=" + std::to_string(value);
                    }
                }
                const double speedup = call.default_ms / call.best_ms;
                speedups[t].push_back(speedup);
                std::printf("%-34s %6lld %6lld %6lld %4lld | %8.1f %8.1f %6.2fx | %s%s\n", shape.what,
                            static_cast<long long>(m), static_cast<long long>(n),
                            static_cast<long long>(k), static_cast<long long>(t),
                            flops / (call.default_ms * 1e6), flops / (call.best_ms * 1e6), speedup,
                            settings.c_str(), call.reused ? " *" : "");
                std::fflush(stdout);
            }
        }
    }
    std::printf("\n");
    for (const auto& [t, values] : speedups) {
        double log_sum = 0;
        double best = 0;
        int faster = 0;
        for (const double s : values) {
            log_sum += std::log(s);
            best = std::max(best, s);
            faster += s >= 1.05 ? 1 : 0;
        }
        std::printf("%lld threads: geometric mean speedup %.3f, largest %.2f, %d of %zu shapes at "
                    "least 5%% faster\n",
                    static_cast<long long>(t), std::exp(log_sum / static_cast<double>(values.size())),
                    best, faster, values.size());
    }
    std::printf("results saved to %s\n", tuner.path().c_str());
    return 0;
}

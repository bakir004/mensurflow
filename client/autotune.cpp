// Auto-tuning from a user program's point of view (include/mensurflow/tuning.hpp). The program is written
// normally; tuning is a flag when it runs:
//
//   make run autotune                                    reads the tuning file only (the defaults if empty)
//   make run autotune ARGS="--autotune --tune-method genetic --tune-points 100"
//                                                        the first matmul of each size searches, on every
//                                                        device, and writes mensurflow_tuning.txt
//   make run autotune                                    again: reads what the search wrote, no searching
//
// Options: --size N (default 512), plus the library's flags (--autotune, --tune-method, --tune-points,
// --tune-runs, --tune-seconds, --tuning-file, --device).
#include <mensurflow.hpp>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

namespace mf = mensurflow;
using mf::Device;
using mf::Tensor;

static double milliseconds(std::chrono::steady_clock::time_point since) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - since).count();
}

int main(int argc, char** argv) {
    // The tuning file is the program's: it says where, and --tuning-file can still move it.
    mf::TuneOptions declared = mf::tuning_options();
    declared.file = "mensurflow_tuning.txt";
    mf::configure_tuning(declared);
    mf::init(argc, argv);
    int64_t size = 512;
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::string(argv[i]) == "--size") {
            size = std::atoll(argv[i + 1]);
        }
    }
    const mf::TuneOptions options = mf::tuning_options();
    std::printf("tuning file: %s, autotune %s\n", options.file.c_str(), options.autotune ? "on" : "off");

    // 1. Where to put the data: the program asks, and moves it itself (ops never move data). Without an
    //    entry for this size the answer is best_device(); after a tuned run it is the fastest device.
    const Device device = mf::default_device().kind != mf::DeviceKind::automatic ? mf::default_device()
                                                                                  : mf::matmul_device(size, size, size);
    std::printf("matmul_device(%lld, %lld, %lld) = %s\n", (long long)size, (long long)size, (long long)size,
                mf::name(device).c_str());
    std::vector<float> values(size_t(size * size));
    for (size_t i = 0; i < values.size(); ++i) {
        values[i] = float(i % 7) * 0.25f - 0.75f;
    }
    const Tensor a = mf::to(mf::tensor(values, {size, size}), device);
    const Tensor b = mf::to(mf::tensor(values, {size, size}), device);

    // 2. The calls themselves name no kernel parameters: the library reads them from the tuning file. With
    //    --autotune and no entry yet, the first call searches (and takes as long as the search).
    auto start = std::chrono::steady_clock::now();
    Tensor c = mf::matmul(a, b);
    mf::synchronize(device);
    std::printf("first matmul:   %10.2f ms%s\n", milliseconds(start),
                options.autotune ? "  (includes the search, if this size had no entry)" : "");

    std::vector<double> times;
    for (int run = 0; run < 20; ++run) {
        start = std::chrono::steady_clock::now();
        c = mf::matmul(a, b);
        mf::synchronize(device);
        times.push_back(milliseconds(start));
    }
    std::sort(times.begin(), times.end());
    std::printf("later matmuls:  %10.3f ms  (median of 20, parameters from the file)\n", times[times.size() / 2]);
    std::printf("c[0] = %.4f\n", double(mf::to_vector(c)[0]));

    // 3. What the file holds for gemm (matmul shares gemm's entries).
    std::ifstream file(options.file);
    bool header = false;
    for (std::string line; std::getline(file, line);) {
        if (line.rfind("gemm | ", 0) == 0) {
            std::printf("%s%s\n", header ? "" : "\nentries in the tuning file:\n", line.c_str());
            header = true;
        }
    }
    if (!header) {
        std::printf("\nno gemm entries in %s yet: run with --autotune to search\n", options.file.c_str());
    }
    return 0;
}

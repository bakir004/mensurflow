// The low layer: choosing the device per call, forcing kernel parameters, tuning one call, and seeing
// what the library did on its own. Same inputs and outputs as control.py.
//
// Every call takes two optional structs after its tensors: the "what" (user parameters such as alpha,
// beta, transposes) and the "how" (kernel parameters: device, tiles, autotune). The "how" changes only
// the speed, never the result, so every variant below must print the same numbers.
#include "client.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <exception>

// The largest |a - b| over two tensors of the same shape, compared on the host.
static double max_difference(const Tensor& a, const Tensor& b) {
    std::vector<double> x = client::values(a);
    std::vector<double> y = client::values(b);
    double worst = 0;
    for (size_t i = 0; i < x.size(); ++i) {
        worst = std::max(worst, std::abs(x[i] - y[i]));
    }
    return worst;
}

int main(int argc, char** argv) {
    mf::TuneOptions tuning = mf::tuning_options(); // the program declares its tuning file (step 5 writes it)
    tuning.file = "mensurflow_tuning.txt";
    mf::configure_tuning(tuning);
    mf::init(argc, argv);

    const int64_t n = 512;
    client::Rng rng = {5};
    Tensor a = client::random_tensor(rng, {n, n});
    Tensor b = client::random_tensor(rng, {n, n});
    Tensor x = client::random_tensor(rng, {n});
    Tensor y = client::random_tensor(rng, {n});

    // 1. The library decides everything: device, tiles (from the tuning file, else defaults).
    Tensor c_auto = mf::gemm(a, b);

    // 2. The same call on every device this machine has. Ops never move their inputs, so the program
    //    moves them: to() once per device. The results agree within float tolerance.
    for (Device dev : mf::list_devices()) {
        Tensor c = mf::gemm(mf::to(a, dev), mf::to(b, dev), nullptr, {}, {.device = dev});
        std::fprintf(stderr, "gemm on %-9s max |diff| to auto: %.3g\n", mf::name(dev).c_str(),
                     max_difference(c, c_auto));
    }

    // 3. Forced tiles: a 64 x 64 block of C per workgroup, 16 deep, 4 x 4 per thread. Fields left at
    //    0 are chosen by the library. On the CPU the same fields are the packed GEMM's mc, nc, kc and
    //    the micro-kernel's mr x nr.
    //    Tiles exist only on our own kernels (CPU, Vulkan; cuBLAS and MPS choose their own), so this
    //    runs on Vulkan if the machine has it, else on the CPU, with a and b moved there.
    Device own = mf::cpu();
    for (Device dev : mf::list_devices()) {
        if (dev.kind == mf::DeviceKind::vulkan) {
            own = dev;
        }
    }
    const Tensor a_own = mf::to(a, own), b_own = mf::to(b, own);
    const GemmKernel tiled = {
        .device = own,
        .tiles = {.bm = 64, .bn = 64, .bk = 16, .tm = 4, .tn = 4},
    };
    Tensor c_tiled = mf::gemm(a_own, b_own, nullptr, {}, tiled);

    // 4. A value outside the kernel's list fails at the call and says what is allowed.
    try {
        mf::gemm(a_own, b_own, nullptr, {}, {.device = own, .tiles = {.bm = 100}});
    } catch (const std::exception& e) {
        std::fprintf(stderr, "expected error: %s\n", e.what());
    }

    // 5. Tune this one call. The best tiles are written to the tuning file under
    //    (gemm, device, 512 x 512 x 512); the next run uses them without the flag.
    Tensor c_tuned = mf::gemm(a, b, nullptr, {}, {.autotune = true});

    // 6. Each op has its own "how" (DotKernel, Nrm2Kernel, ...), with only the parameters its kernel
    //    has. A 512-element dot product is too small for a GPU, so it runs on the CPU: x and y move
    //    there first, explicitly.
    const Tensor x_cpu = mf::to(x, mf::cpu()), y_cpu = mf::to(y, mf::cpu());
    const float dot_cpu = mf::item(mf::dot(x_cpu, y_cpu, {.device = mf::cpu()}));
    const float norm_cpu = mf::item(mf::nrm2(x_cpu, {.device = mf::cpu()}));

    // 7. What the library did on each device: every transfer, allocation and barrier counted.
    for (Device dev : mf::list_devices()) {
        const mf::DeviceStats stats = mf::device_stats(dev);
        std::fprintf(stderr, "%s: uploads %lld, downloads %lld, new allocations %lld, reuses %lld, barriers %lld\n",
                     mf::name(dev).c_str(), (long long)stats.uploads, (long long)stats.downloads,
                     (long long)stats.allocations, (long long)stats.reuses, (long long)stats.barriers);
    }

    client::report("control", {
                                  {"total_auto", {client::total(c_auto)}},
                                  {"total_tiled", {client::total(c_tiled)}},
                                  {"total_tuned", {client::total(c_tuned)}},
                                  {"head_auto", client::head(c_auto, 8)},
                                  {"dot_cpu", {dot_cpu}},
                                  {"norm_cpu", {norm_cpu}},
                              });
}

// The low layer: choosing the device per call, forcing kernel parameters, tuning one call, and seeing
// what the library did on its own. Same inputs and outputs as control.py.
//
// Every call takes two optional structs after its tensors: the "what" (user parameters such as alpha,
// beta, transposes) and the "how" (kernel parameters: device, tiles, autotune). The "how" changes only
// the speed, never the result, so every variant below must print the same numbers.
#include "client.hpp"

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
    mf::init(argc, argv);

    const int64_t n = 512;
    client::Rng rng = {5};
    Tensor a = client::random_tensor(rng, {n, n});
    Tensor b = client::random_tensor(rng, {n, n});
    Tensor x = client::random_tensor(rng, {n});
    Tensor y = client::random_tensor(rng, {n});

    // 1. The library decides everything: device, tiles (from the tuning file, else defaults).
    Tensor c_auto = mf::gemm(a, b);

    // 2. The same call forced onto every device this machine has. The data moves to each device
    //    once; the results agree within float tolerance.
    for (Device dev : mf::list_devices()) {
        Tensor c = mf::gemm(a, b, nullptr, {}, {.device = dev});
        std::fprintf(stderr, "gemm on %-9s max |diff| to auto: %.3g\n", mf::name(dev).c_str(),
                     max_difference(c, c_auto));
    }

    // 3. Forced tiles: a 64 x 64 block of C per workgroup, 16 deep, 4 x 4 per thread. Fields left at
    //    0 are chosen by the library. On the CPU the same fields are the packed GEMM's mc, nc, kc and
    //    the micro-kernel's mr x nr.
    const GemmKernel tiled = {
        .device = mf::best_device(),
        .tiles = {.bm = 64, .bn = 64, .bk = 16, .tm = 4, .tn = 4},
    };
    Tensor c_tiled = mf::gemm(a, b, nullptr, {}, tiled);

    // 4. A value outside the kernel's list fails at the call and says what is allowed.
    try {
        mf::gemm(a, b, nullptr, {}, {.tiles = {.bm = 100}});
    } catch (const std::exception& e) {
        std::fprintf(stderr, "expected error: %s\n", e.what());
    }

    // 5. Tune this one call. The best tiles are written to the tuning file under
    //    (gemm, device, 512 x 512 x 512); the next run uses them without the flag.
    Tensor c_tuned = mf::gemm(a, b, nullptr, {}, {.autotune = true});

    // 6. A "how" is a plain value: name it once, use it on many calls. A 512-element dot product
    //    is too small for a GPU, so these stay on the CPU.
    const VectorKernel on_cpu = {.device = mf::cpu()};
    const float dot_cpu = mf::dot(x, y, on_cpu).item();
    const float norm_cpu = mf::nrm2(x, on_cpu).item();

    // 7. What the library did without being asked: every transfer, allocation and barrier counted.
    const Stats stats = mf::stats();
    std::fprintf(stderr, "uploads %lld, readbacks %lld, new allocations %lld, barriers %lld\n",
                 (long long)stats.uploads, (long long)stats.readbacks, (long long)stats.allocations,
                 (long long)stats.barriers);

    client::report("control", {
                                  {"total_auto", {client::total(c_auto)}},
                                  {"total_tiled", {client::total(c_tiled)}},
                                  {"total_tuned", {client::total(c_tuned)}},
                                  {"head_auto", client::head(c_auto, 8)},
                                  {"dot_cpu", {dot_cpu}},
                                  {"norm_cpu", {norm_cpu}},
                              });
}

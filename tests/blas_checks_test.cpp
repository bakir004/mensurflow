// The BLAS controllers, through the public header only: every invalid call throws std::invalid_argument
// naming the problem, and every valid call gets past the checks. A valid call on a device without a kernel
// yet ends in std::runtime_error ("not implemented"), which counts as getting past the checks. The results
// themselves are checked in blas_cpu_test.cpp.
#include <mensurflow.hpp>

#include <cstdio>
#include <stdexcept>
#include <string>

namespace mf = mensurflow;

static int failures = 0;

#define CHECK(condition)                                                                           \
    do {                                                                                           \
        if (!(condition)) {                                                                        \
            std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #condition);     \
            ++failures;                                                                            \
        }                                                                                          \
    } while (0)

// The call is rejected, and the message contains `expected`.
template <typename F> static bool rejects(F call, const std::string& expected) {
    try {
        call();
    } catch (const std::invalid_argument& e) {
        if (std::string(e.what()).find(expected) != std::string::npos) {
            return true;
        }
        std::fprintf(stderr, "  wrong message: %s\n  expected to contain: %s\n", e.what(), expected.c_str());
        return false;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "  not rejected as an argument: %s\n", e.what());
        return false;
    }
    std::fprintf(stderr, "  did not throw, expected: %s\n", expected.c_str());
    return false;
}

// The call passes every check. Any result counts, and so does "not implemented" on a device without a kernel.
template <typename F> static bool accepts(F call) {
    try {
        call();
    } catch (const std::invalid_argument& e) {
        std::fprintf(stderr, "  rejected a valid call: %s\n", e.what());
        return false;
    } catch (const std::runtime_error&) {
        // not implemented yet
    }
    return true;
}

int main() {
    const mf::Tensor v3 = mf::zeros({3});
    const mf::Tensor v4 = mf::zeros({4});
    const mf::Tensor m23 = mf::zeros({2, 3});
    const mf::Tensor m34 = mf::zeros({3, 4});
    const mf::Tensor m43 = mf::zeros({4, 3});
    const mf::Tensor m24 = mf::zeros({2, 4});
    const mf::Tensor m32 = mf::zeros({3, 2});
    const mf::Tensor empty;
    const mf::GemmKernel on_cpu = {.device = mf::cpu()};

    // ---- dot ----
    CHECK(accepts([&] { mf::dot(v3, v3); }));
    CHECK(accepts([&] { mf::dot(mf::zeros({0}), mf::zeros({0})); })); // empty vectors: the result is 0
    CHECK(rejects([&] { mf::dot(v3, v4); }, "dot: x has 3 elements but y has 4"));
    CHECK(rejects([&] { mf::dot(m23, v3); }, "dot: x must have 1 dimension, but has shape [2, 3]"));
    CHECK(rejects([&] { mf::dot(v3, mf::tensor({1}, {})); }, "y must have 1 dimension, but has shape []"));
    CHECK(rejects([&] { mf::dot(empty, v3); }, "dot: x is an empty tensor"));
    CHECK(rejects([&] { mf::dot(v3, v3, {.device = mf::cuda(1000)}); }, "device cuda:1000 is not available"));

    // ---- matmul ----
    CHECK(accepts([&] { mf::matmul(m23, m34); }));
    CHECK(accepts([&] { mf::matmul(m23, m34, on_cpu); }));
    CHECK(rejects([&] { mf::matmul(m23, m43); }, "matmul: inner sizes differ: op(A) is [2, 3] and op(B) is [4, 3]"));
    CHECK(rejects([&] { mf::matmul(v3, m34); }, "matmul: A must have 2 dimensions, but has shape [3]"));
    CHECK(rejects([&] { mf::matmul(m23, empty); }, "matmul: B is an empty tensor"));

    // ---- gemm: shapes and transposes ----
    CHECK(accepts([&] { mf::gemm(m23, m34); }));
    CHECK(accepts([&] { mf::gemm(m32, m34, nullptr, {.trans_a = true}); }));              // [3,2]ᵀ·[3,4]
    CHECK(accepts([&] { mf::gemm(m23, m43, nullptr, {.trans_b = true}); }));              // [2,3]·[4,3]ᵀ
    CHECK(accepts([&] { mf::gemm(m32, m43, nullptr, {.trans_a = true, .trans_b = true}); }));
    CHECK(rejects([&] { mf::gemm(m23, m34, nullptr, {.trans_a = true}); }, "A [2, 3] transposed"));
    CHECK(rejects([&] { mf::gemm(m23, m43); }, "gemm: inner sizes differ"));

    // ---- gemm: C ----
    CHECK(accepts([&] { mf::gemm(m23, m34, &m24, {.beta = 1}); }));
    CHECK(accepts([&] { mf::gemm(m23, m34, &v4, {.beta = 1}); }));  // one row added to every row
    CHECK(accepts([&] { mf::gemm(m23, m34, &m24); }));               // beta = 0: C is not read
    CHECK(rejects([&] { mf::gemm(m23, m34, &m23, {.beta = 1}); }, "C must be [2, 4] or [4]"));
    CHECK(rejects([&] { mf::gemm(m23, m34, &v3, {.beta = 1}); }, "but has shape [3]"));
    CHECK(rejects([&] { mf::gemm(m23, m34, &empty, {.beta = 1}); }, "C is an empty tensor"));
    CHECK(rejects([&] { mf::gemm(m23, m34, nullptr, {.beta = 0.5f}); }, "there is no C to scale"));

    // ---- gemm: the "how" ----
    const mf::GemmTiles tiles = {.bm = 64, .bn = 64, .bk = 16}; // Vulkan's; the CPU kernel has no tiles
    CHECK(accepts([&] { mf::gemm(m23, m34, nullptr, {}, {.device = mf::cpu(), .threads = 1, .simd = mf::Toggle::on}); }));
    // autotune needs a tuning file, which the program declares (include/mensurflow/tuning.hpp).
    CHECK(rejects([&] { mf::gemm(m23, m34, nullptr, {}, {.device = mf::cpu(), .autotune = true}); },
                  "none is declared"));
    CHECK(rejects([&] { mf::gemm(m23, m34, nullptr, {}, {.device = mf::cpu(), .tiles = tiles}); },
                  "bm exists on vulkan, not on cpu"));
    CHECK(rejects([&] { mf::gemm(m23, m34, nullptr, {}, {.device = mf::cpu(), .autotune = true, .threads = 1}); },
                  "cannot be combined with fixed threads"));
    CHECK(rejects([&] { mf::gemm(m23, m34, nullptr, {}, {.device = mf::cpu(), .tiles = {.tm = 4}}); },
                  "tm exists on vulkan, not on cpu"));
    for (mf::Device vendor : mf::list_devices()) {
        if (vendor.kind == mf::DeviceKind::cuda || vendor.kind == mf::DeviceKind::metal) {
            CHECK(rejects([&] { mf::gemm(m23, m34, nullptr, {}, {.device = vendor, .tiles = tiles}); },
                          "its vendor library chooses its own"));
        }
    }

    // ---- the value lists: powers of two up to 64, then steps of 32 ----
    const mf::Tensor& m23_host = m23;
    const mf::Tensor& m34_host = m34;
    for (mf::Device device : mf::list_devices()) {
        if (device.kind == mf::DeviceKind::vulkan) {
            const mf::Tensor m23 = mf::to(m23_host, device), m34 = mf::to(m34_host, device);
            CHECK(accepts([&] { mf::gemm(m23, m34, nullptr, {}, {.device = device, .tiles = {.bm = 96, .bn = 128}}); }));
            // In the lists, but past what the GPU itself allows: the backend says so.
            CHECK(rejects([&] { mf::gemm(m23, m34, nullptr, {}, {.device = device, .tiles = {.bm = 8, .tm = 16}}); },
                          "bm must be a multiple of tm"));
            CHECK(rejects([&] { mf::gemm(m23, m34, nullptr, {}, {.device = device, .tiles = {.bm = 512, .bn = 512, .tm = 1, .tn = 1}}); },
                          "threads, at most"));
            CHECK(rejects([&] { mf::gemm(m23, m34, nullptr, {}, {.device = device, .tiles = {.bm = 512, .bn = 512, .bk = 512, .tm = 16, .tn = 16}}); },
                          "bytes of shared memory"));
        }
    }
    CHECK(rejects([&] { mf::gemm(m23, m34, nullptr, {}, {.device = mf::cpu(), .tiles = {.bm = 100}}); },
                  "bm = 100 is not allowed; allowed values: 8, 16, 32, 64, 96, 128, 160, 192, 224, 256, 288, 320, "
                  "352, 384, 416, 448, 480, 512 (or 0: the library chooses)"));
    CHECK(rejects([&] { mf::gemm(m23, m34, nullptr, {}, {.device = mf::cpu(), .tiles = {.tm = 32}}); },
                  "tm = 32 is not allowed; allowed values: 1, 2, 4, 8, 16"));
    CHECK(rejects([&] { mf::matmul(m23, m34, {.device = mf::cpu(), .tiles = {.bk = 2}}); },
                  "matmul: bk = 2 is not allowed; allowed values: 4, 8"));
    CHECK(rejects([&] { mf::gemm(m23, m34, nullptr, {}, {.device = mf::cpu(), .tiles = {.bn = -8}}); },
                  "bn = -8 is not allowed"));

    // ---- dot's own parameters ----
    CHECK(accepts([&] { mf::dot(v3, v3, {.device = mf::cpu(), .threads = 1, .simd = mf::Toggle::off}); }));
    CHECK(rejects([&] { mf::dot(v3, v3, {.device = mf::cpu(), .threads = 2048}); },
                  "dot: threads = 2048 is not allowed; allowed values: 1"));
    CHECK(rejects([&] { mf::dot(v3, v3, {.device = mf::cpu(), .block = 64}); }, "block exists on metal and vulkan, not on cpu"));
    CHECK(rejects([&] { mf::dot(v3, v3, {.device = mf::cpu(), .autotune = true, .simd = mf::Toggle::off}); },
                  "cannot be combined with fixed simd"));
    for (mf::Device device : mf::list_devices()) {
        if (device.kind == mf::DeviceKind::cuda) { // cuBLAS
            CHECK(rejects([&] { mf::dot(v3, v3, {.device = device, .block = 256}); }, "chooses its own"));
        } else if (device.kind == mf::DeviceKind::vulkan || device.kind == mf::DeviceKind::metal) { // our kernel
            const mf::Tensor there = mf::to(v3, device);
            CHECK(accepts([&] { mf::dot(there, there, {.device = device, .block = 256}); }));
            CHECK(rejects([&] { mf::dot(v3, v3, {.device = device, .threads = 1}); }, "threads exists on cpu"));
        }
    }

    // ---- auto: the call runs where its inputs are; parameters never move it elsewhere ----
    CHECK(accepts([&] { mf::matmul(m23, m34, {.threads = 1}); })); // host inputs: the cpu
    CHECK(accepts([&] { mf::dot(v3, v3, {.threads = 1}); }));
    CHECK(rejects([&] { mf::gemm(m23, m34, nullptr, {}, {.tiles = tiles}); }, "bm exists on vulkan, not on cpu"));
    CHECK(rejects([&] { mf::dot(v3, v3, {.threads = 1, .block = 64}); }, "block exists on metal and vulkan, not on cpu"));
    for (mf::Device device : mf::list_devices()) {
        if (device.kind == mf::DeviceKind::vulkan) { // inputs on Vulkan: its tiles apply
            const mf::Tensor a = mf::to(m23, device), b = mf::to(m34, device);
            CHECK(accepts([&] { mf::gemm(a, b, nullptr, {}, {.tiles = tiles}); }));
        } else if (device.kind != mf::DeviceKind::cpu) {
            const mf::Tensor a = mf::to(m23, device), b = mf::to(m34, device);
            CHECK(rejects([&] { mf::gemm(a, b, nullptr, {}, {.tiles = tiles}); }, "chooses its own"));
            // Inputs on two devices: the first decides, and the other must be moved.
            CHECK(rejects([&] { mf::gemm(a, m34); }, "b is on cpu, but the call runs on " + mf::name(device)));
            CHECK(rejects([&] { mf::gemm(a, m34); }, "b = mf::to(b, mf::"));
        }
    }

    if (failures == 0) {
        std::printf("blas_checks_test: all checks passed\n");
    }
    return failures == 0 ? 0 : 1;
}

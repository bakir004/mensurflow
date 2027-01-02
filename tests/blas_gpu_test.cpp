// gemm and matmul on every GPU device with a kernel, against the CPU kernel (itself checked against a
// double-precision reference in blas_cpu_test.cpp). Devices without a gemm yet are skipped. Through the
// public header only.
#include <mensurflow.hpp>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

namespace mf = mensurflow;

static int failures = 0;

#define CHECK(condition)                                                                           \
    do {                                                                                           \
        if (!(condition)) {                                                                        \
            std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #condition);     \
            ++failures;                                                                            \
        }                                                                                          \
    } while (0)

static uint32_t rng_state = 777;
static mf::Tensor random_tensor(mf::Shape shape) {
    std::vector<float> data(size_t(mf::numel(shape)));
    for (float& v : data) {
        rng_state ^= rng_state << 13;
        rng_state ^= rng_state >> 17;
        rng_state ^= rng_state << 5;
        v = float(rng_state >> 8) / 8388608.0f - 1.0f;
    }
    return mf::tensor(data, shape);
}

static bool throws(auto f) {
    try {
        f();
    } catch (const std::invalid_argument&) {
        return true;
    }
    return false;
}

// gemm on `device`, with the inputs moved there first, matches gemm on the CPU, element by element.
static void same_as_cpu(mf::Device device, const char* what_case, const mf::Tensor& a, const mf::Tensor& b,
                        const mf::Tensor* c, mf::GemmParams what) {
    const mf::Tensor want = mf::gemm(a, b, c, what, {.device = mf::cpu()});
    const mf::Tensor c_there = c ? mf::to(*c, device) : mf::Tensor{};
    const mf::Tensor got = mf::gemm(mf::to(a, device), mf::to(b, device), c ? &c_there : nullptr, what, {.device = device});
    CHECK(got.shape == want.shape);
    const std::vector<float> w = mf::to_vector(want), g = mf::to_vector(got);
    const int64_t k = what.trans_a ? a.shape[0] : a.shape[1];
    double worst = 0;
    for (size_t i = 0; i < w.size() && i < g.size(); ++i) {
        worst = std::fmax(worst, std::fabs(double(g[i]) - double(w[i])));
    }
    const double tolerance = 2e-5 * double(k + 1);
    if (!(worst <= tolerance)) {
        std::fprintf(stderr, "  %s on %s: max |diff| %g > %g\n", what_case, mf::name(device).c_str(), worst, tolerance);
        ++failures;
    }
}

static void check_device(mf::Device device) {
    for (bool trans_a : {false, true}) {
        for (bool trans_b : {false, true}) {
            for (int64_t s : {1, 7, 64, 129}) {
                const int64_t m = s, n = s + 3, k = s + 1;
                const mf::Tensor a = trans_a ? random_tensor({k, m}) : random_tensor({m, k});
                const mf::Tensor b = trans_b ? random_tensor({n, k}) : random_tensor({k, n});
                same_as_cpu(device, "gemm", a, b, nullptr, {.trans_a = trans_a, .trans_b = trans_b});
            }
        }
    }
    // Transposed views instead of flags, and a strided view: Vulkan and our Metal kernel (Apple GPUs of the
    // M1 on) read any view; MPS (other Metal GPUs) and cuBLAS only views with contiguous rows or columns, and
    // reject the others instead of copying them through the host.
    const mf::Tensor a = random_tensor({40, 30});
    const mf::Tensor b = random_tensor({50, 40});
    same_as_cpu(device, "views", mf::transpose(a, 0, 1), mf::transpose(b, 0, 1), nullptr, {});
    mf::Tensor every_other_column = random_tensor({30, 80}); // [30, 40] with column stride 2
    every_other_column.shape = {30, 40};
    every_other_column.strides = {80, 2};
    const mf::Tensor right = random_tensor({40, 50});
    const bool read = !throws([&] { mf::gemm(mf::to(every_other_column, device), mf::to(right, device), nullptr, {}); });
    if (device.kind == mf::DeviceKind::vulkan || (device.kind == mf::DeviceKind::metal && read)) {
        same_as_cpu(device, "strided view", every_other_column, right, nullptr, {});
    } else {
        CHECK(throws([&] { same_as_cpu(device, "strided view", every_other_column, random_tensor({40, 50}), nullptr, {}); }));
    }

    // Ops do not move values: a host input to a GPU op, or a GPU input to a CPU op, is an error.
    CHECK(throws([&] { mf::gemm(a, mf::to(b, device), nullptr, {.trans_a = true, .trans_b = true}, {.device = device}); }));
    CHECK(throws([&] { mf::gemm(mf::to(a, device), b, nullptr, {.trans_a = true, .trans_b = true}); }));
    CHECK(throws([&] { mf::matmul(mf::to(b, device), a, {.device = mf::cpu()}); }));

    // C, alpha and beta.
    const mf::Tensor x = random_tensor({6, 4}), y = random_tensor({4, 9});
    const mf::Tensor c_full = random_tensor({6, 9}), c_row = random_tensor({9});
    same_as_cpu(device, "C [m, n]", x, y, &c_full, {.alpha = 0.5f, .beta = 2.0f});
    same_as_cpu(device, "C [n]", x, y, &c_row, {.alpha = 1.0f, .beta = 1.0f});
    const mf::Tensor c_transposed = mf::transpose(random_tensor({9, 6}), 0, 1); // column-major [6, 9]
    same_as_cpu(device, "C transposed", x, y, &c_transposed, {.alpha = 1.0f, .beta = 0.5f});
    mf::Tensor c_rows = random_tensor({6, 12}); // [6, 9] rows with a gap after each
    c_rows.shape = {6, 9};
    same_as_cpu(device, "C row stride", x, y, &c_rows, {.alpha = 1.0f, .beta = 1.0f});
    same_as_cpu(device, "beta = 0", x, y, &c_full, {.alpha = 1.0f, .beta = 0.0f});
    same_as_cpu(device, "alpha = 0", x, y, &c_full, {.alpha = 0.0f, .beta = 3.0f});
    same_as_cpu(device, "k = 0", random_tensor({6, 0}), random_tensor({0, 9}), &c_row, {.beta = 2.0f});
    same_as_cpu(device, "k = 0, no C", random_tensor({6, 0}), random_tensor({0, 9}), nullptr, {});
    CHECK(mf::numel(mf::gemm(mf::to(mf::zeros({0, 3}), device), mf::to(mf::zeros({3, 4}), device), nullptr, {},
                             {.device = device})) == 0);

    // dot, for any length and through strides.
    for (int64_t n : {1, 5, 1000, 100003}) {
        const mf::Tensor u = random_tensor({n}), v = random_tensor({n});
        const double want = mf::dot(u, v, {.device = mf::cpu()}).item();
        const mf::Tensor got = mf::dot(mf::to(u, device), mf::to(v, device)); // auto: where u and v are
        CHECK(mf::device_of(got) == device);
        CHECK(mf::rank(got) == 0);
        if (!(std::fabs(double(got.item()) - want) <= 1e-5 * std::sqrt(double(n)) + 1e-6 * double(n))) {
            std::fprintf(stderr, "  dot n=%lld on %s: %.9g, cpu %.9g\n", (long long)n, mf::name(device).c_str(),
                         double(got.item()), want);
            ++failures;
        }
    }
    mf::Tensor strided = random_tensor({20});
    strided.shape = {10};
    strided.strides = {2};
    const mf::Tensor strided_there = mf::to(strided, device);
    CHECK(std::fabs(mf::dot(strided_there, strided_there).item() -
                    mf::dot(strided, strided, {.device = mf::cpu()}).item()) <= 1e-5);
    CHECK(mf::dot(mf::to(mf::zeros({0}), device), mf::to(mf::zeros({0}), device)).item() == 0.0f);

    // matmul is gemm.
    const mf::Tensor xd = mf::to(x, device), yd = mf::to(y, device);
    CHECK((mf::to_vector(mf::matmul(xd, yd)) == mf::to_vector(mf::gemm(xd, yd, nullptr, {}, {.device = device}))));
}

int main() {
    int tested = 0;
    for (mf::Device device : mf::list_devices()) {
        if (device.kind == mf::DeviceKind::cpu) {
            continue;
        }
        try {
            const mf::Tensor one = mf::to(mf::zeros({1, 1}), device);
            mf::gemm(one, one, nullptr, {}, {.device = device});
        } catch (const std::runtime_error& e) {
            if (std::string(e.what()).find("not implemented") != std::string::npos) {
                std::printf("blas_gpu_test: %s has no gemm yet, skipped\n", mf::name(device).c_str());
                continue;
            }
            throw;
        }
        check_device(device);
        ++tested;
    }
    if (failures == 0) {
        std::printf("blas_gpu_test: all checks passed on %d device%s\n", tested, tested == 1 ? "" : "s");
    }
    return failures == 0 ? 0 : 1;
}

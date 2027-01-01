// Where tensors live (docs/FINAL_PLAN.md, 2.1), on every GPU device with a gemm. Only to() moves values
// to a device: an op whose input is elsewhere is rejected, a GPU op's result stays on its GPU, the next op
// reads it there, a host read downloads once, auto follows the inputs, and views with an offset read the
// right elements. Checked with device_stats(). Then the stream (2.2): ops return without waiting, a chain
// goes to the GPU as one submission, a host read waits once, and a tensor dropped while its op is still
// queued lives until the GPU has run it. Then buffer reuse (2.4). Through the public header only.
#include <mensurflow.hpp>

#include <cmath>
#include <cstdio>
#include <exception>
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

static mf::Tensor counting(mf::Shape shape, float scale) {
    std::vector<float> data(size_t(mf::numel(shape)));
    for (size_t i = 0; i < data.size(); ++i) {
        data[i] = scale * float(int(i % 7) - 3);
    }
    return mf::tensor(data, shape);
}

static bool close(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) {
        return false;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        if (std::fabs(a[i] - b[i]) > 1e-3f * (1.0f + std::fabs(b[i]))) {
            return false;
        }
    }
    return true;
}

static bool rejected(auto call) {
    try {
        call();
    } catch (const std::invalid_argument&) {
        return true;
    }
    return false;
}

static void check_device(mf::Device gpu) {
    const mf::Tensor a = counting({16, 8}, 0.5f), b = counting({8, 16}, 0.25f);
    const std::vector<float> want_c = mf::to_vector(mf::matmul(a, b, {.device = mf::cpu()}));
    const std::vector<float> want_d = mf::to_vector(mf::matmul(mf::matmul(a, b, {.device = mf::cpu()}), a,
                                                               {.device = mf::cpu()}));

    // No op moves values: host inputs to a GPU op are rejected, and nothing is uploaded.
    mf::reset_device_stats();
    CHECK(rejected([&] { mf::matmul(a, b, {.device = gpu}); }));
    CHECK(mf::device_stats(gpu).uploads == 0);

    // to() is the move: one upload each, then the op makes its output on the GPU; nothing comes back.
    const mf::Tensor ag = mf::to(a, gpu), bg = mf::to(b, gpu);
    CHECK(mf::device_of(ag) == gpu && mf::to(ag, gpu).storage == ag.storage); // already there: no copy
    mf::DeviceStats s = mf::device_stats(gpu);
    CHECK(s.uploads == 2 && s.upload_bytes == (16 * 8 + 8 * 16) * 4);
    const mf::Tensor c = mf::matmul(ag, bg); // auto: where ag and bg are
    s = mf::device_stats(gpu);
    CHECK(mf::device_of(c) == gpu);
    CHECK(s.uploads == 2);
    CHECK(s.allocations == 3);
    CHECK(s.downloads == 0);

    // The next op reads c and ag where they are.
    const mf::Tensor d = mf::matmul(c, ag);
    s = mf::device_stats(gpu);
    CHECK(mf::device_of(d) == gpu);
    CHECK(s.uploads == 2);
    CHECK(s.allocations == 4);
    CHECK(s.downloads == 0);

    // Reading on the host downloads once, then the host copy is kept.
    CHECK(close(mf::to_vector(d), want_d));
    CHECK(close(mf::to_vector(d), want_d));
    CHECK(close(mf::to_vector(c), want_c));
    s = mf::device_stats(gpu);
    CHECK(s.downloads == 2 && s.download_bytes == (16 * 8 + 16 * 16) * 4);

    // A CPU op takes a GPU result once its values are on the host too (read above), without a download;
    // one never read on the host is rejected until it is moved.
    CHECK(close(mf::to_vector(mf::matmul(c, a, {.device = mf::cpu()})), want_d));
    CHECK(mf::device_stats(gpu).downloads == 2);
    const mf::Tensor e = mf::matmul(ag, bg);
    CHECK(rejected([&] { mf::matmul(e, a, {.device = mf::cpu()}); }));
    const mf::Tensor back = mf::to(e, mf::cpu());
    CHECK(mf::device_of(back) == mf::cpu());
    CHECK(mf::device_stats(gpu).downloads == 3);
    CHECK(close(mf::to_vector(back), want_c));

    // dot keeps its sum on the GPU too; item() downloads it. (Metal has no dot kernel.)
    const mf::Tensor x = counting({1000}, 0.01f), y = counting({1000}, 0.02f);
    const bool has_dot = gpu.kind != mf::DeviceKind::metal;
    if (has_dot) {
        const float want_dot = mf::item(mf::dot(x, y, {.device = mf::cpu()}));
        const mf::Tensor xg = mf::to(x, gpu), yg = mf::to(y, gpu);
        mf::reset_device_stats();
        const mf::Tensor sum = mf::dot(xg, yg);
        CHECK(mf::device_of(sum) == gpu);
        CHECK(mf::device_stats(gpu).downloads == 0);
        CHECK(std::fabs(mf::item(sum) - want_dot) < 1e-3f * (1.0f + std::fabs(want_dot)));
        CHECK(mf::device_stats(gpu).downloads == 1);
    }

    // Views that start inside their storage: a 3 × 5 block at row 2, column 3 of a 9 × 11 matrix, and
    // every other element of a vector starting at element 5. to() keeps the view.
    const mf::Tensor big = counting({9, 11}, 0.125f);
    mf::Tensor block = big;
    block.offset = 2 * 11 + 3;
    block.shape = {3, 5};
    const mf::Tensor right = counting({5, 4}, 0.5f), small = counting({3, 2}, 1.0f);
    const mf::Tensor block_g = mf::to(block, gpu);
    CHECK(close(mf::to_vector(mf::matmul(block_g, mf::to(right, gpu))),
                mf::to_vector(mf::matmul(block, right, {.device = mf::cpu()}))));
    CHECK(close(mf::to_vector(mf::matmul(mf::transpose(block_g, 0, 1), mf::to(small, gpu))),
                mf::to_vector(mf::matmul(mf::transpose(block, 0, 1), small, {.device = mf::cpu()}))));
    mf::Tensor strided = x;
    strided.offset = 5;
    strided.shape = {400};
    strided.strides = {2};
    if (has_dot) {
        const float want_strided = mf::item(mf::dot(strided, strided, {.device = mf::cpu()}));
        const mf::Tensor strided_g = mf::to(strided, gpu);
        const float got_strided = mf::item(mf::dot(strided_g, strided_g));
        CHECK(std::fabs(got_strided - want_strided) < 1e-3f * (1.0f + std::fabs(want_strided)));
    }
}

static void check_stream(mf::Device gpu) {
    const mf::Tensor a_host = counting({32, 32}, 0.125f);
    std::vector<float> want = mf::to_vector(a_host);
    for (int i = 0; i < 10; ++i) {
        want = mf::to_vector(mf::matmul(mf::tensor(want, {32, 32}), a_host, {.device = mf::cpu()}));
    }
    const mf::Tensor a = mf::to(a_host, gpu);
    mf::Tensor x = a;

    mf::configure(gpu, {.reuse_buffers = false}); // a new buffer per op, freed once the GPU is done
    mf::synchronize(gpu);
    mf::release_unused_memory(gpu); // what earlier checks left for reuse
    mf::reset_device_stats();
    // Ten ops in a row: recorded, none waited for. Each x is dropped by the next assignment while its op
    // is still queued; its buffer lives until the GPU has run that op.
    for (int i = 0; i < 10; ++i) {
        x = mf::matmul(x, a, {.device = gpu});
    }
    mf::DeviceStats s = mf::device_stats(gpu);
    CHECK(s.commands == 10);
    CHECK(s.waits == 0);
    CHECK(s.held_bytes >= 11 * 32 * 32 * 4); // a and every x, the dropped ones too, are still held

    // The host read submits them together and waits once.
    CHECK(close(mf::to_vector(x), want));
    s = mf::device_stats(gpu);
    CHECK(s.waits == 1);
    if (gpu.kind != mf::DeviceKind::cuda) { // CUDA's stream takes each op as it comes
        CHECK(s.submissions == 1);
    }
    CHECK(s.held_bytes < 4 * 32 * 32 * 4); // the GPU is done: only a and the last x are left

    // Nothing recorded: synchronize does not wait.
    mf::synchronize(gpu);
    CHECK(mf::device_stats(gpu).waits == 1);
    mf::configure(gpu, {});
}

// Buffer reuse (2.4): the same chain takes the buffers of the xs it drops instead of allocating, also
// while their ops are still queued (on Vulkan for buffers over 256 KiB), and gets the same values.
static void check_reuse(mf::Device gpu) {
    const int64_t n = 384; // above 256 KiB, the size Vulkan reuses while its ops are queued
    const mf::Tensor a = counting({n, n}, 0.125f * 32 / n);
    std::vector<float> want = mf::to_vector(a);
    for (int i = 0; i < 10; ++i) {
        want = mf::to_vector(mf::matmul(mf::tensor(want, {n, n}), a, {.device = mf::cpu()}));
    }
    mf::configure(gpu, {.reuse_buffers = true});
    mf::synchronize(gpu);
    mf::release_unused_memory(gpu);
    const mf::Tensor on_gpu = mf::to(a, gpu);
    mf::reset_device_stats();
    mf::Tensor x = on_gpu;
    for (int i = 0; i < 10; ++i) {
        x = mf::matmul(x, on_gpu, {.device = gpu});
    }
    CHECK(close(mf::to_vector(x), want));
    mf::DeviceStats s = mf::device_stats(gpu);
    if (gpu.kind == mf::DeviceKind::cuda) { // its stream: every dropped buffer is free at once
        CHECK(s.allocations <= 2);
    } else {
        CHECK(s.allocations <= 3); // the first outputs; then each op takes a dropped x's buffer
    }
    CHECK(s.reuses >= 7);
    CHECK(s.held_bytes <= 4 * n * n * 4 + mf::device_stats(gpu).pooled_bytes);

    // A reused buffer holds old values. Fill one with NaN, drop it, and check that gemm with beta = 0
    // (which must not read its output) still writes clean values into it.
    const mf::Tensor nan = mf::tensor(std::vector<float>(size_t(n * n), std::nanf("")), {n, n});
    mf::Tensor poisoned = mf::matmul(mf::to(nan, gpu), on_gpu); // a NaN output buffer
    mf::synchronize(gpu);
    poisoned = {};
    const int64_t reuses = mf::device_stats(gpu).reuses;
    const mf::Tensor clean = mf::matmul(on_gpu, on_gpu);
    CHECK(mf::device_stats(gpu).reuses == reuses + 1);
    CHECK(close(mf::to_vector(clean), mf::to_vector(mf::matmul(a, a, {.device = mf::cpu()}))));

    // Off again: freed buffers go back to the device.
    mf::synchronize(gpu);
    mf::release_unused_memory(gpu);
    CHECK(mf::device_stats(gpu).pooled_bytes == 0);
    mf::configure(gpu, {});
}

int main() {
    int tested = 0;
    for (mf::Device device : mf::list_devices()) {
        if (device.kind == mf::DeviceKind::cpu) {
            continue;
        }
        try {
            check_device(device);
            check_stream(device);
            check_reuse(device);
            ++tested;
        } catch (const std::exception& e) {
            if (std::string(e.what()).find("not implemented") == std::string::npos) {
                std::fprintf(stderr, "%s: %s\n", mf::name(device).c_str(), e.what());
                ++failures;
            }
        }
    }
    if (failures == 0) {
        std::printf("all residency checks passed on %d device%s\n", tested, tested == 1 ? "" : "s");
    }
    return failures == 0 ? 0 : 1;
}

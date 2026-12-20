// Tests the Vulkan backend on every Vulkan device (skipped when there is none):
//   - transfers: round trips of empty, small and odd sizes, strided views, copy_from into a view
//   - matmul against a float64 reference on shapes below, at and above the tile sizes, on views
//     that start partway into their buffer, transposed views, and with several tile configurations
//     (the auto-tuner's settings reach the shader as specialization constants)
//   - long chains of dispatches (several command-buffer batches) whose intermediate tensors are
//     freed while the GPU still uses them: the results stay right and the memory is recycled
//   - invalid tile configurations are rejected
//   - the minimal API (api.hpp): upload, record, one explicit submit, Completion, readback; the
//     stream counters show that recording neither submits nor waits
//   - each synchronization direction (transfer -> compute, compute -> compute, compute -> transfer,
//     transfer -> transfer) on a chain whose results depend on every link
//   - a buffer dropped by the host while recorded work still reads it stays valid, even when its
//     memory is handed out again at once
//   - with MENSURFLOW_VULKAN_VALIDATION=1 (CTest sets it), the validation layer, including
//     synchronization validation, reports no error
//   - in tracing builds: GPU timestamps become "gpu:<shader>" spans on the GPU lane, in recorded
//     order, inside the host's submit-to-wait window
//   - CTest runs everything twice: as is, and with MENSURFLOW_VULKAN_STAGING=1, which forces the
//     discrete-GPU path (staging buffers and transfer commands) on unified-memory machines
//   - A and B produced on the GPU feed tiled matmul C; an independent D branch, three
//     cases (two rectangular, one single-row with a deep K), one explicit compute flush,
//     no intermediate host waits/readbacks.
//     --fork-join-demo isolates that handoff; --require-validation makes missing validation fail.
//   - shared-memory partial sums for full and partial workgroups (--workgroup-sum).
#include "backends/vulkan/api.hpp"
#include "backends/vulkan/core/device.hpp"
#include "core/dispatcher.hpp"
#include "core/registry.hpp"
#include "mensurflow/mensurflow.hpp"
#include "mensurflow/trace.hpp"
#include "reference/blas.hpp"
#include "test_util.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

using namespace mensurflow;

namespace {

// Multiples of 0.25 in [-4, 4]: products and partial sums are exact in float32.
std::vector<float> make_input(std::int64_t n, std::uint32_t seed) {
    std::vector<float> v(static_cast<std::size_t>(n));
    std::uint32_t state = seed;
    for (auto& x : v) {
        state = state * 1664525u + 1013904223u;
        x = static_cast<float>(static_cast<int>(state >> 12) % 33 - 16) / 4;
    }
    return v;
}

struct Shape3 {
    std::int64_t m, n, k;
};

std::string name(const Shape3& s) {
    return std::to_string(s.m) + "x" + std::to_string(s.n) + "x" + std::to_string(s.k);
}

const Shape3 shapes[] = {{1, 1, 1},      {1, 33, 7},     {33, 1, 9},      {7, 9, 5},
                         {16, 16, 16},   {63, 65, 31},   {64, 64, 64},    {65, 130, 17},
                         {129, 63, 200}, {200, 300, 50}, {256, 256, 256}, {3, 1000, 2},
                         {1000, 3, 40}};

void check(const std::vector<float>& got, const std::vector<float>& a, const std::vector<float>& b,
           const Shape3& s, const std::string& what) {
    const auto want = reference::matmul(a.data(), b.data(), s.m, s.n, s.k);
    test::require(got.size() == want.value.size(), what + ": wrong size");
    for (std::size_t i = 0; i < got.size(); ++i) {
        test::require(std::abs(static_cast<double>(got[i]) - want.value[i]) <=
                          reference::matmul_tolerance(want.magnitude[i]),
                      what + ": entry " + std::to_string(i) + " got " + std::to_string(got[i]) +
                          ", want " + std::to_string(want.value[i]));
    }
}

vk::Device& vulkan_device(Device device) {
    auto& backend = detail::Registry::instance().get(device);
    auto& stream = static_cast<vk::Stream&>(backend.stream(device.index));
    return stream.device();
}

void test_transfers(Device device) {
    for (std::int64_t n : {0, 1, 3, 1000, 65537}) {
        const auto host = make_input(n, 11);
        const Tensor t = Tensor::from_vector(host, {n}, device);
        test::require(t.device() == device, "tensor is on the vulkan device");
        test::require(t.to_vector<float>() == host, "round trip of " + std::to_string(n));
    }
    // A strided view is gathered on the host side.
    const auto host = make_input(6 * 5, 12);
    const Tensor m = Tensor::from_vector(host, {6, 5}, device);
    const auto column = m.select(1, 2).to_vector<float>();
    for (int i = 0; i < 6; ++i) {
        test::require(column[static_cast<std::size_t>(i)] ==
                          host[static_cast<std::size_t>(i * 5 + 2)],
                      "strided column read");
    }
    // copy_from writes into the middle of a buffer.
    Tensor target = Tensor::zeros({4, 5}, DType::F32, device);
    Tensor rows = target.slice(0, 1, 3);
    rows.copy_from(Tensor::from_vector(make_input(10, 13), {2, 5}, device));
    const auto got = target.to_vector<float>();
    const auto src = make_input(10, 13);
    for (int i = 0; i < 20; ++i) {
        const float want = (i >= 5 && i < 15) ? src[static_cast<std::size_t>(i - 5)] : 0.0f;
        test::require(got[static_cast<std::size_t>(i)] == want, "copy_from into a row slice");
    }
    // Moving between devices.
    const Tensor back = m.to(Device{DeviceType::CPU, 0});
    test::require(back.to_vector<float>() == host, "vulkan -> cpu");
}

void test_matmul(Device device) {
    for (const Shape3& s : shapes) {
        const auto a = make_input(s.m * s.k, 1);
        const auto b = make_input(s.k * s.n, 2);
        const Tensor c = matmul(Tensor::from_vector(a, {s.m, s.k}, device),
                                Tensor::from_vector(b, {s.k, s.n}, device), Execution::GPU);
        test::require(c.device() == device, "result stays on the device");
        check(c.to_vector<float>(), a, b, s, "matmul " + name(s));
    }
    // Inputs that start partway into their buffer.
    const Shape3 s{45, 70, 33};
    const auto a = make_input((s.m + 3) * s.k, 7);
    const auto b = make_input((s.k + 5) * s.n, 8);
    const Tensor va = Tensor::from_vector(a, {s.m + 3, s.k}, device).slice(0, 3, 3 + s.m);
    const Tensor vb = Tensor::from_vector(b, {s.k + 5, s.n}, device).slice(0, 5, 5 + s.k);
    test::require(va.offset() > 0 && va.is_contiguous(), "a contiguous view with an offset");
    check(matmul(va, vb, Execution::GPU).to_vector<float>(),
          std::vector<float>(a.begin() + 3 * s.k, a.end()),
          std::vector<float>(b.begin() + 5 * s.n, b.end()), s, "offset views");

    // A transposed input is made contiguous by the op before it reaches the kernel.
    const auto at = make_input(20 * 30, 9); // A^T stored as 20 x 30, so A is 30 x 20
    const auto bt = make_input(20 * 10, 10);
    const Tensor ta = Tensor::from_vector(at, {20, 30}, device).transpose(0, 1);
    std::vector<float> a_rows(30 * 20);
    for (int i = 0; i < 30; ++i) {
        for (int j = 0; j < 20; ++j) {
            a_rows[static_cast<std::size_t>(i * 20 + j)] = at[static_cast<std::size_t>(j * 30 + i)];
        }
    }
    check(matmul(ta, Tensor::from_vector(bt, {20, 10}, device), Execution::GPU).to_vector<float>(),
          a_rows, bt, {30, 10, 20}, "transposed input");

    // k == 0 gives zeros; m == 0 an empty result.
    const Tensor zero_k = matmul(Tensor::empty({3, 0}, DType::F32, device),
                                 Tensor::empty({0, 4}, DType::F32, device), Execution::GPU);
    test::require(zero_k.to_vector<float>() == std::vector<float>(12, 0.0f), "k == 0");
    test::require(matmul(Tensor::empty({0, 5}, DType::F32, device),
                         Tensor::from_vector(make_input(10, 3), {5, 2}, device), Execution::GPU)
                          .numel() == 0,
                  "m == 0");
}

// The kernel with explicit tile settings, as the auto-tuner calls it.
void test_configs(Device device) {
    auto& registry = detail::Registry::instance();
    const detail::KernelKey key{detail::OpId::Matmul, DeviceType::Vulkan, DType::F32};
    const detail::KernelFn kernel = registry.dispatcher().lookup(key);
    test::require(registry.dispatcher().tunable(key) != nullptr, "the Vulkan matmul is tunable");
    detail::Stream& stream = registry.get(device).stream(device.index);

    const std::int64_t configs[][5] = {
        {64, 64, 16, 4, 4},  {32, 32, 8, 2, 2},   {16, 16, 32, 1, 1}, {128, 64, 8, 8, 4},
        {64, 128, 16, 4, 8}, {128, 128, 8, 8, 8}, {32, 64, 32, 4, 2}, {16, 128, 16, 1, 8},
    };
    for (const auto& c : configs) {
        detail::OpArgs args;
        args.tuning.values = {c[0], c[1], c[2], c[3], c[4], 0, 0, 0};
        args.tuning.size = 5;
        const std::string label = "tile " + std::to_string(c[0]) + "x" + std::to_string(c[1]) +
                                  "x" + std::to_string(c[2]) + " micro " + std::to_string(c[3]) +
                                  "x" + std::to_string(c[4]);
        for (const Shape3& s : {Shape3{63, 65, 31}, Shape3{129, 200, 77}, Shape3{1, 300, 5}}) {
            const auto a = make_input(s.m * s.k, 21);
            const auto b = make_input(s.k * s.n, 22);
            args.inputs = {Tensor::from_vector(a, {s.m, s.k}, device),
                           Tensor::from_vector(b, {s.k, s.n}, device)};
            args.outputs = {Tensor::empty({s.m, s.n}, DType::F32, device)};
            kernel(args, stream);
            check(args.outputs[0].to_vector<float>(), a, b, s, label + " " + name(s));
        }
    }

    detail::OpArgs bad;
    bad.inputs = {Tensor::zeros({4, 4}, DType::F32, device),
                  Tensor::zeros({4, 4}, DType::F32, device)};
    bad.outputs = {Tensor::empty({4, 4}, DType::F32, device)};
    bad.tuning.size = 5;
    bad.tuning.values = {64, 64, 16, 3, 4, 0, 0, 0}; // 64 is not a multiple of 3
    test::require_throws<std::invalid_argument>([&] { kernel(bad, stream); }, "bm % tm != 0");
    bad.tuning.values = {128, 128, 16, 1, 1, 0, 0, 0}; // 16384 threads
    test::require_throws<std::invalid_argument>([&] { kernel(bad, stream); }, "too many threads");
}

// x <- x W, 600 times, with every intermediate freed as soon as the next one is queued. That is
// more dispatches than one batch holds, and buffers freed while the GPU still reads them.
void test_long_chain(Device device) {
    vk::Device& vulkan = vulkan_device(device);
    const auto before = vulkan.memory().stats();
    const auto dispatches_before = vulkan.stream().stats().dispatches;

    const std::int64_t n = 24;
    std::vector<float> w(static_cast<std::size_t>(n * n), 0.0f);
    for (std::int64_t i = 0; i < n; ++i) {
        w[static_cast<std::size_t>(i * n + (i + 1) % n)] = 1.0f; // a cyclic shift: exact
    }
    const Tensor weight = Tensor::from_vector(w, {n, n}, device);
    auto x0 = make_input(4 * n, 31);
    Tensor x = Tensor::from_vector(x0, {4, n}, device);
    const int steps = 600;
    for (int step = 0; step < steps; ++step) {
        x = matmul(x, weight, Execution::GPU);
    }
    // Shifting by 600 columns is shifting by 600 mod 24 = 0.
    test::require(x.to_vector<float>() == x0, "600 chained matmuls");
    const auto after_stream = vulkan.stream().stats();
    test::require(after_stream.dispatches - dispatches_before == steps, "one dispatch per matmul");
    test::require(after_stream.submits >= steps / 256, "the chain spans several batches");

    x = Tensor{};
    vulkan.stream().synchronize();
    const auto after = vulkan.memory().stats();
    // The 600 intermediates came from the pool; only a handful of real allocations were made.
    test::require(after.vk_allocations <= before.vk_allocations + 8,
                  "buffers are recycled (" +
                      std::to_string(after.vk_allocations - before.vk_allocations) +
                      " new allocations)");
    test::require(after.live_allocations <= before.live_allocations + 1, "intermediates released");
}

// The push constants of shaders/axpby.comp: d = alpha a + beta b.
struct Axpby {
    std::uint32_t n, a_offset, b_offset, d_offset;
    float alpha, beta;
};

void record_axpby(vk::Stream& stream, vk::VulkanBuffer& a, vk::VulkanBuffer& b, vk::VulkanBuffer& d,
                  std::uint32_t n, float alpha, float beta) {
    vk::record(stream, vk::shaders::axpby, vk::groups_1d(n, 256),
               {vk::in(a), vk::in(b), vk::out(d)}, Axpby{n, 0, 0, 0, alpha, beta}, {256});
}

void require_equal(const std::vector<float>& got, const std::vector<float>& want,
                   const std::string& what) {
    test::require(got.size() == want.size(), what + ": wrong size");
    for (std::size_t i = 0; i < got.size(); ++i) {
        test::require(got[i] == want[i], what + ": entry " + std::to_string(i) + " got " +
                                             std::to_string(got[i]) + ", want " +
                                             std::to_string(want[i]));
    }
}

// upload A, B -> record C = A + B, D = 2C - B -> one submit -> wait -> readback D = 2A + B.
void test_minimal_api(Device id) {
    vk::Device& gpu = vk::device(id.index);
    vk::Stream& stream = gpu.stream();
    const std::uint32_t n = 1000; // not a multiple of 256: the last workgroup is partial
    const auto host_a = make_input(n, 41), host_b = make_input(n, 42);

    vk::DeviceBuffer a = vk::upload(gpu, host_a);
    vk::DeviceBuffer b = vk::upload(gpu, host_b);
    vk::DeviceBuffer c = vk::allocate(gpu, n * sizeof(float));
    vk::DeviceBuffer d = vk::allocate(gpu, n * sizeof(float));
    const auto before = stream.stats();

    record_axpby(stream, *a, *b, *c, n, 1.0f, 1.0f);  // C = A + B
    record_axpby(stream, *c, *b, *d, n, 2.0f, -1.0f); // D = 2C - B, reads C: compute -> compute
    const auto recorded = stream.stats();
    test::require(recorded.dispatches == before.dispatches + 2, "two dispatches recorded");
    test::require(recorded.submits == before.submits, "recording does not submit");
    test::require(recorded.waits == before.waits, "recording does not wait");
    test::require(recorded.barriers == before.barriers,
                  "barriers are placed when the batch is submitted, not while recording");

    const vk::Completion done = vk::submit(stream);
    const auto submitted = stream.stats();
    test::require(submitted.compute_to_compute >= before.compute_to_compute + 1,
                  "a compute -> compute barrier between the dependent dispatches");
    test::require(submitted.submits == before.submits + 1, "one submit for the whole batch");
    test::require(submitted.waits == before.waits, "submitting does not wait");
    done.wait();
    test::require(done.ready(), "the completion is ready after wait()");
    test::require(vk::Completion{}.ready(), "an empty completion is ready");
    test::require(stream.flush().value() == done.value(), "an empty flush submits nothing");

    std::vector<float> want(n);
    for (std::size_t i = 0; i < n; ++i) {
        want[i] = 2 * host_a[i] + host_b[i]; // exact: multiples of 0.25
    }
    require_equal(vk::readback<float>(stream, *d, n), want, "D = 2A + B");
    // A readback from partway into a buffer.
    const auto tail = vk::readback<float>(stream, *c, 10, n - 10);
    for (std::size_t i = 0; i < 10; ++i) {
        test::require(tail[i] == host_a[n - 10 + i] + host_b[n - 10 + i], "C tail readback");
    }
    test::require_throws<std::out_of_range>([&] { vk::readback<float>(stream, *c, 11, n - 10); },
                                            "readback past the end");
}

// Every barrier direction, in one batch: X -copy-> Y -axpby-> Z -copy-> W -copy-> Y -axpby-> Z.
void test_sync_directions(Device id) {
    vk::Device& gpu = vk::device(id.index);
    vk::Stream& stream = gpu.stream();
    const std::uint32_t n = 4099;
    const std::size_t bytes = n * sizeof(float);
    const auto host_x = make_input(n, 51);
    vk::DeviceBuffer x = vk::upload(gpu, host_x);
    vk::DeviceBuffer y = vk::allocate(gpu, bytes), z = vk::allocate(gpu, bytes),
                     w = vk::allocate(gpu, bytes), v = vk::allocate(gpu, bytes);
    const auto before = stream.stats();

    vk::record_copy(stream, *x, *y, bytes);           // Y = X
    record_axpby(stream, *y, *y, *z, n, 1.0f, 1.0f);  // Z = 2X        transfer -> compute
    vk::record_copy(stream, *z, *w, bytes);           // W = 2X        compute -> transfer
    vk::record_copy(stream, *w, *y, bytes);           // Y = 2X        transfer -> transfer
    record_axpby(stream, *y, *x, *z, n, 1.0f, 1.0f);  // Z = 3X        transfer -> compute
    record_axpby(stream, *z, *x, *v, n, 1.0f, -1.0f); // V = 2X        compute -> compute
    const vk::Completion done = vk::submit(stream);

    const auto after = stream.stats();
    test::require(after.transfers == before.transfers + 3, "three copies recorded");
    test::require(after.transfer_to_compute >= before.transfer_to_compute + 2,
                  "transfer -> compute barriers");
    test::require(after.compute_to_transfer >= before.compute_to_transfer + 1,
                  "compute -> transfer barrier");
    test::require(after.transfer_to_transfer >= before.transfer_to_transfer + 1,
                  "transfer -> transfer barrier");
    test::require(after.compute_to_compute >= before.compute_to_compute + 1,
                  "compute -> compute barrier");
    test::require(after.submits == before.submits + 1, "the chain is one submit");
    done.wait();

    std::vector<float> two(n), three(n);
    for (std::size_t i = 0; i < n; ++i) {
        two[i] = 2 * host_x[i];
        three[i] = 3 * host_x[i];
    }
    require_equal(vk::readback<float>(stream, *w, n), two, "W = 2X");
    require_equal(vk::readback<float>(stream, *y, n), two, "Y = 2X");
    require_equal(vk::readback<float>(stream, *z, n), three, "Z = 3X");
    require_equal(vk::readback<float>(stream, *v, n), two, "V = 2X");
}

// December 15 plan: A and B are produced on the GPU and consumed directly by tiled
// matmul C. D has disjoint inputs/output. One flush submits the entire compute batch;
// upload/readback transfers are counted separately. No physical overlap is assumed.
void test_fork_join_demo(Device id) {
    auto& gpu = vk::device(id.index);
    auto& stream = gpu.stream();

    struct MatmulParams {
        std::uint32_t m, n, k, a_offset, b_offset, c_offset;
    };

    // Shape3 is {m, n, k}. Asja's two rectangular cases, then Vedad's: a single-row A (batch-1
    // inference; 63 of the 64 tile rows are empty) with a deep K, 16 full slices plus 1.
    for (const auto& shape : {Shape3{65, 130, 17}, Shape3{129, 67, 33}, Shape3{1, 65, 257}}) {
        stream.synchronize(); // isolate this case from earlier tests
        const auto errors_before = vk::validation_errors();
        const auto start = stream.stats();
        const auto x = make_input(shape.m * shape.k, 71);
        const auto y = make_input(shape.m * shape.k, 72);
        const auto u = make_input(shape.k * shape.n, 73);
        const auto v = make_input(shape.k * shape.n, 74);
        constexpr std::uint32_t d_size = 1003; // bounds-check the partial workgroup
        const auto dx = make_input(d_size, 75), dy = make_input(d_size, 76);
        auto gx = vk::upload(gpu, x), gy = vk::upload(gpu, y);
        auto gu = vk::upload(gpu, u), gv = vk::upload(gpu, v);
        auto gdx = vk::upload(gpu, dx), gdy = vk::upload(gpu, dy);
        auto a = vk::allocate(gpu, x.size() * sizeof(float));
        auto b = vk::allocate(gpu, u.size() * sizeof(float));
        auto c = vk::allocate(gpu, shape.m * shape.n * sizeof(float));
        auto d = vk::allocate(gpu, d_size * sizeof(float));
        test::require(d->handle() != a->handle() && d->handle() != b->handle() &&
                          d->handle() != c->handle(),
                      "D uses a separate output allocation");
        const auto uploaded = stream.stats();

        record_axpby(stream, *gx, *gy, *a, vk::u32(x.size()), 1.0f, 1.0f);
        record_axpby(stream, *gu, *gv, *b, vk::u32(u.size()), 1.0f, -0.5f);
        vk::record(stream, vk::shaders::matmul, vk::groups_2d(shape.m, shape.n, 64, 64),
                   {vk::in(*a), vk::in(*b), vk::out(*c)},
                   MatmulParams{vk::u32(shape.m), vk::u32(shape.n), vk::u32(shape.k), 0, 0, 0},
                   {256, 64, 64, 16, 4, 4});
        record_axpby(stream, *gdx, *gdy, *d, d_size, 2.0f, 1.0f);
        const auto recorded = stream.stats();
        test::require(recorded.dispatches - uploaded.dispatches == 4,
                      "fork/join records A, B, C and D");
        test::require(recorded.submits == uploaded.submits && recorded.waits == uploaded.waits,
                      "no submission or host wait between compute dispatches");
        test::require(recorded.transfers == uploaded.transfers,
                      "no intermediate transfers/readbacks between compute dispatches");

        const auto done = stream.flush(); // the only explicit compute submission
        const auto submitted = stream.stats();
        test::require(submitted.submits == recorded.submits + 1,
                      "one flush submits the compute batch");
        test::require(submitted.waits == recorded.waits, "flush does not block the CPU");
        // Dependency levels: {A, B, D} run together, then C, which reads A and B. With staging
        // uploads (discrete GPUs) the uploads are a level of their own in front.
        const std::uint64_t levels = submitted.levels - recorded.levels;
        const std::uint64_t barriers = submitted.barriers - recorded.barriers;
        if (!vk::serial_schedule_forced()) {
            test::require(levels == (uploaded.transfers > start.transfers ? 3u : 2u),
                          "fork/join: A, B and D share a level, C follows");
            test::require(barriers <= levels, "fork/join: one barrier per level boundary");
        }

        // Useful CPU work after submission, before either result is needed. These are
        // independent references, not GPU intermediates copied back to the host.
        std::vector<float> host_a(x.size()), host_b(u.size()), host_d(d_size);
        for (std::size_t i = 0; i < x.size(); ++i)
            host_a[i] = x[i] + y[i];
        for (std::size_t i = 0; i < u.size(); ++i)
            host_b[i] = u[i] - 0.5f * v[i];
        for (std::size_t i = 0; i < d_size; ++i)
            host_d[i] = 2.0f * dx[i] + dy[i];
        test::require(stream.stats().waits == submitted.waits,
                      "CPU reference preparation does not wait on the GPU");

        done.wait(); // first explicit host wait, when results are needed
        test::require(done.ready(), "fork/join completion is ready after wait");
        check(vk::readback<float>(stream, *c, shape.m * shape.n), host_a, host_b, shape,
              "fork/join C " + name(shape));
        require_equal(vk::readback<float>(stream, *d, d_size), host_d, "independent D");
        const auto read = stream.stats();
        test::require(vk::validation_errors() == errors_before,
                      "fork/join has no validation errors");
        std::cout << "fork_join shape=" << name(shape) << " tile=64x64x16 D=" << d_size
                  << " C=PASS D=PASS\n"
                  << "  uploads: transfers=" << uploaded.transfers - start.transfers
                  << " submits=" << uploaded.submits - start.submits
                  << " waits=" << uploaded.waits - start.waits << '\n'
                  << "  recording: dispatches=" << recorded.dispatches - uploaded.dispatches
                  << " submits=" << recorded.submits - uploaded.submits
                  << " waits=" << recorded.waits - uploaded.waits
                  << " transfers=" << recorded.transfers - uploaded.transfers << '\n'
                  << "  flush: submits=" << submitted.submits - recorded.submits
                  << " waits=" << submitted.waits - recorded.waits << " completion=" << done.value()
                  << " levels=" << levels << " barriers=" << barriers
                  << " barriers_saved=" << submitted.barriers_saved - recorded.barriers_saved
                  << " cpu_reference_after_flush=PASS\n"
                  << "  result phase: transfers=" << read.transfers - submitted.transfers
                  << " submits=" << read.submits - submitted.submits
                  << " waits=" << read.waits - submitted.waits
                  << " validation_errors=" << vk::validation_errors() - errors_before << '\n';
    }
}

void test_workgroup_sum(Device id) {
    auto& gpu = vk::device(id.index);
    auto& stream = gpu.stream();
    constexpr std::uint32_t workgroup_size = 64; // workgroup_sum.comp

    struct WorkgroupSumParams {
        std::uint32_t n;
    };

    for (const std::uint32_t n : {128u, 129u, 141u}) {
        const auto grid = vk::groups_1d(n, workgroup_size);
        // Nonzero padding makes an accidental read past logical n affect the last sum.
        std::vector<float> input(grid.x * workgroup_size, -500.0f);
        std::iota(input.begin(), input.begin() + n, -63.0f);

        // Sum each contiguous chunk on the CPU. These small integers sum exactly in float32.
        std::vector<float> expected;
        for (std::uint32_t begin = 0; begin < n; begin += workgroup_size) {
            const auto count = std::min(workgroup_size, n - begin);
            expected.push_back(
                std::accumulate(input.begin() + begin, input.begin() + begin + count, 0.0f));
        }

        const auto x = vk::upload(gpu, input);
        const auto partials = vk::upload(gpu, std::vector<float>(expected.size(), 0.0f));
        vk::record(stream, vk::shaders::workgroup_sum, grid, {vk::in(*x), vk::out(*partials)},
                   WorkgroupSumParams{n});
        vk::submit(stream);
        const auto actual = vk::readback<float>(stream, *partials, expected.size());
        const std::string label = "workgroup_sum n=" + std::to_string(n);
        require_equal(actual, expected, label);

        std::cout << label << " groups=" << actual.size() << " partials=[";
        for (std::size_t group = 0; group < actual.size(); ++group) {
            std::cout << (group == 0 ? "" : ", ") << actual[group];
        }
        std::cout << "] PASS\n";
    }
}

// The host drops a buffer right after recording a kernel that reads it, and allocates a new buffer
// of the same size, which it fills with other data before anything is submitted. The kernel must
// still see the old contents. Two ways the pool can serve the new buffer:
//   - renaming: a different allocation, so the queued kernel and the new owner never share memory;
//   - reuse, once the bucket holds MemoryPool::rename_buffers allocations: the same memory, and the
//     host write waits for the kernel that still reads it.
void test_lifetime(Device id) {
    vk::Device& gpu = vk::device(id.index);
    vk::Stream& stream = gpu.stream();
    const std::uint32_t n = 1500000; // 6 MB: a pool bucket no other test uses
    const auto host_x = make_input(n, 61);
    std::vector<float> want(n);
    for (std::size_t i = 0; i < n; ++i) {
        want[i] = 2 * host_x[i];
    }
    std::vector<vk::DeviceBuffer> filler; // holds the bucket at the renaming cap, second round
    for (const bool rename : {true, false}) {
        if (!rename) {
            while (filler.size() < vk::MemoryPool::rename_buffers) {
                filler.push_back(vk::allocate(gpu, n * sizeof(float)));
            }
        }
        vk::DeviceBuffer out = vk::allocate(gpu, n * sizeof(float));
        VkBuffer old_handle = VK_NULL_HANDLE;
        {
            vk::DeviceBuffer tmp = vk::upload(gpu, host_x);
            old_handle = tmp->handle();
            record_axpby(stream, *tmp, *tmp, *out, n, 1.0f, 1.0f); // OUT = 2X, not yet submitted
        } // tmp released here, while only recorded
        vk::DeviceBuffer reused = vk::upload(gpu, std::vector<float>(n, -7.0f));
        if (rename) {
            test::require(reused->handle() != old_handle,
                          "renaming: the queued kernel's memory is not handed out");
        } else {
            test::require(reused->handle() == old_handle,
                          "at the renaming cap the pool hands the memory out again");
        }
        vk::submit(stream).wait();
        require_equal(vk::readback<float>(stream, *out, n), want, "the kernel saw the old contents");
        require_equal(vk::readback<float>(stream, *reused, n), std::vector<float>(n, -7.0f),
                      "the new owner's data");
    }
}

#ifdef MENSURFLOW_ENABLE_TRACING
// What the hook below saw on a GPU lane. An Event's strings are only valid during the hook call,
// so the name is copied.
struct GpuSpan {
    std::string name;
    std::int64_t start_ns, end_ns;
};

std::vector<GpuSpan> gpu_events;

void on_trace_event(const trace::Event& event) {
    if (event.lane != nullptr) {
        gpu_events.push_back({event.name, event.start_ns, event.end_ns});
    }
}

std::int64_t steady_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

// Two dependent dispatches, timed on the GPU while a trace hook listens.
void test_gpu_timestamps(Device id) {
    vk::Device& gpu = vk::device(id.index);
    if (!gpu.caps().timestamps) {
        std::cout << "  no GPU timestamps on this device: skipped\n";
        return;
    }
    vk::Stream& stream = gpu.stream();
    const std::uint32_t n = 1 << 20;
    vk::DeviceBuffer a = vk::upload(gpu, make_input(n, 71));
    vk::DeviceBuffer b = vk::allocate(gpu, n * sizeof(float));
    vk::DeviceBuffer c = vk::allocate(gpu, n * sizeof(float));
    stream.synchronize();

    gpu_events.clear();
    trace::hook.store(&on_trace_event);
    const std::int64_t before = steady_ns();
    record_axpby(stream, *a, *a, *b, n, 1.0f, 1.0f); // B = 2A
    record_axpby(stream, *b, *a, *c, n, 1.0f, 1.0f); // C = B + A, after B
    vk::submit(stream).wait();
    const std::int64_t after = steady_ns();
    trace::hook.store(nullptr);

    test::require(gpu_events.size() == 2,
                  "one GPU span per dispatch (got " + std::to_string(gpu_events.size()) + ")");
    for (const GpuSpan& e : gpu_events) {
        test::require(e.name == "gpu:axpby", "GPU span named after its shader");
        test::require(e.end_ns > e.start_ns, "a GPU span has a duration");
        // Calibration error is far below a millisecond; allow that much slack.
        test::require(e.start_ns >= before - 1000000 && e.end_ns <= after + 1000000,
                      "GPU spans fall inside the host's submit-to-wait window");
    }
    test::require(gpu_events[1].start_ns >= gpu_events[0].start_ns,
                  "the dependent dispatch starts after the first");
}
#endif

} // namespace

int main(int argc, char** argv) {
    enum class Mode { All, ForkJoin, WorkgroupSum };
    Mode mode = Mode::All;
    bool require_validation = false;
    for (int i = 1; i < argc; ++i) {
        const std::string option = argv[i];
        if (option == "--fork-join-demo" && mode != Mode::WorkgroupSum)
            mode = Mode::ForkJoin;
        else if (option == "--workgroup-sum" && mode != Mode::ForkJoin)
            mode = Mode::WorkgroupSum;
        else if (option == "--require-validation")
            require_validation = true;
        else {
            std::cerr << "unknown or conflicting Vulkan test option: " << option << '\n';
            return 2;
        }
    }
    return test::run("vulkan_test", [=] {
        int tested = 0;
        for (Device device : list_devices()) {
            if (device.type != DeviceType::Vulkan) {
                continue;
            }
            std::cout << to_string(device) << ": "
                      << detail::Registry::instance().get(device).info(device.index).name
                      << (vk::sync_validation_enabled() ? " (validation + sync validation on)"
                          : vk::validation_enabled()    ? " (validation on)"
                                                        : "")
                      << (vk::device(device.index).memory().device_memory_mapped()
                              ? ", unified memory"
                              : ", staging transfers")
                      << '\n';
            if (require_validation) {
                test::require(vk::sync_validation_enabled(),
                              "synchronization validation is required for this run");
            }
            ++tested;
            if (mode == Mode::ForkJoin) {
                test_fork_join_demo(device);
                continue;
            }
            if (mode == Mode::WorkgroupSum) {
                test_workgroup_sum(device);
                continue;
            }
            test_transfers(device);
            test_matmul(device);
            test_configs(device);
            test_long_chain(device);
            test_minimal_api(device);
            test_sync_directions(device);
            test_fork_join_demo(device);
            test_workgroup_sum(device);
            test_lifetime(device);
#ifdef MENSURFLOW_ENABLE_TRACING
            test_gpu_timestamps(device);
#endif
        }
        if (tested == 0) {
            test::require(mode == Mode::All && !require_validation,
                          "a Vulkan device is required for a focused or validated run");
            std::cout << "no Vulkan device: skipped\n";
        }
        test::require(vk::validation_errors() == 0,
                      std::to_string(vk::validation_errors()) + " Vulkan validation errors");
    });
}

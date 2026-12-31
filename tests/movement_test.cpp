// The movement ops: views (shapes, strides, offsets) and the copies built on them, against hand-written
// results. The copies run on the CPU and on every GPU (where they are elementwise copies into slices of
// the output); the index-reading ones on the CPU. Through the public header only.
#include <mensurflow.hpp>

#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

namespace mf = mensurflow;
using mf::Tensor;

static int failures = 0;

#define CHECK(condition)                                                                           \
    do {                                                                                           \
        if (!(condition)) {                                                                        \
            std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #condition);     \
            ++failures;                                                                            \
        }                                                                                          \
    } while (0)

template <class F>
static bool throws(F f) {
    try {
        f();
    } catch (const std::invalid_argument&) {
        return true;
    }
    return false;
}

static std::vector<float> iota(int64_t n) {
    std::vector<float> v(static_cast<size_t>(n));
    for (size_t i = 0; i < v.size(); ++i) {
        v[i] = float(i);
    }
    return v;
}

static Tensor on(const Tensor& t, mf::Device device) { return mf::to(t, device); }
static std::vector<float> host(const Tensor& t) { return mf::to_vector(mf::to(t, mf::cpu())); }

static void check_views() {
    const Tensor x = mf::tensor(iota(24), {2, 3, 4});
    CHECK(mf::reshape(x, {4, -1}).shape == (mf::Shape{4, 6}));
    CHECK(mf::reshape(x, {4, -1}).storage == x.storage);
    CHECK(mf::flatten(x, 1).shape == (mf::Shape{2, 12}));
    const Tensor p = mf::permute(x, {2, 0, 1});
    CHECK(p.shape == (mf::Shape{4, 2, 3}));
    CHECK(mf::to_vector(mf::contiguous(p))[1] == 4); // p[0][0][1] = x[0][1][0]
    CHECK(mf::reshape(p, {4, 6}).storage == x.storage); // axes 1, 2 of p are still adjacent in memory
    CHECK(mf::reshape(p, {8, 3}).storage != x.storage); // axes 0, 1 are not: a copy
    CHECK((mf::to_vector(mf::reshape(p, {8, 3}))[3] == 12));
    CHECK(host(mf::reshape(p, {-1}))[2] == 8);
    CHECK(mf::squeeze(mf::unsqueeze(x, 1), 1).shape == x.shape);
    CHECK(mf::unsqueeze(x, -1).shape == (mf::Shape{2, 3, 4, 1}));
    CHECK(mf::squeeze(mf::tensor({1, 2}, {1, 2, 1})).shape == (mf::Shape{2}));
    const Tensor s = mf::slice(x, 2, -3, 100, 2); // last axis: 1, 3
    CHECK(s.shape == (mf::Shape{2, 3, 2}));
    CHECK((mf::to_vector(s) == std::vector<float>{1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23}));
    CHECK((mf::to_vector(mf::select(x, 1, -1)) == std::vector<float>{8, 9, 10, 11, 20, 21, 22, 23}));
    const Tensor m = mf::tensor(iota(12), {3, 4});
    CHECK((mf::to_vector(mf::diagonal(m)) == std::vector<float>{0, 5, 10}));
    CHECK((mf::to_vector(mf::diagonal(m, 1)) == std::vector<float>{1, 6, 11}));
    CHECK((mf::to_vector(mf::diagonal(m, -1)) == std::vector<float>{4, 9}));
    CHECK(mf::diagonal(m, 9).shape == (mf::Shape{0}));
    CHECK((mf::to_vector(mf::broadcast_to(mf::tensor({1, 2}, {2, 1}), {2, 3})) == std::vector<float>{1, 1, 1, 2, 2, 2}));
    const auto pieces = mf::split(m, 3, 1);
    CHECK(pieces.size() == 2 && pieces[1].shape == (mf::Shape{3, 1}));
    CHECK(mf::split(m, std::vector<int64_t>{1, 2}, 0)[1].shape == (mf::Shape{2, 4}));
    CHECK(mf::unstack(m, 1).size() == 4 && mf::unstack(m, 1)[2].shape == (mf::Shape{3}));
    CHECK(mf::to_ints(mf::bitcast(mf::tensor({1.0f}, {1}), mf::DType::i32))[0] == 0x3f800000);

    CHECK(throws([&] { mf::reshape(x, {5, -1}); }));
    CHECK(throws([&] { mf::reshape(x, {-1, -1}); }));
    CHECK(throws([&] { mf::permute(x, {0, 0, 1}); }));
    CHECK(throws([&] { mf::squeeze(x, 0); }));
    CHECK(throws([&] { mf::select(x, 0, 2); }));
    CHECK(throws([&] { mf::slice(x, 0, 0, 1, 0); }));
    CHECK(throws([&] { mf::broadcast_to(x, {3, 3, 4}); }));
    CHECK(throws([&] { mf::split(m, std::vector<int64_t>{1, 1}, 0); }));
    CHECK(throws([&] { mf::bitcast(x, mf::DType::i64); }));
}

// The copies on one device; every result is compared on the host.
static void check_copies(mf::Device device) {
    const Tensor x = on(mf::tensor(iota(6), {2, 3}), device); // 0 1 2 / 3 4 5
    const Tensor y = on(mf::tensor({6, 7}, {2, 1}), device);
    CHECK((host(mf::concat({x, y}, 1)) == std::vector<float>{0, 1, 2, 6, 3, 4, 5, 7}));
    CHECK((host(mf::concat({x, x}, 0)) == std::vector<float>{0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5}));
    CHECK((host(mf::stack({y, y}, 2)) == std::vector<float>{6, 6, 7, 7}));
    CHECK(mf::stack({x, x}, 0).shape == (mf::Shape{2, 2, 3}));
    CHECK((host(mf::contiguous(mf::transpose(x, 0, 1))) == std::vector<float>{0, 3, 1, 4, 2, 5}));

    const Tensor row = on(mf::tensor({1, 2, 3}, {3}), device);
    CHECK((host(mf::pad(row, {1, 2}, mf::PadMode::constant, 9)) == std::vector<float>{9, 1, 2, 3, 9, 9}));
    CHECK((host(mf::pad(row, {2, 2}, mf::PadMode::reflect)) == std::vector<float>{3, 2, 1, 2, 3, 2, 1}));
    CHECK((host(mf::pad(row, {2, 1}, mf::PadMode::replicate)) == std::vector<float>{1, 1, 1, 2, 3, 3}));
    CHECK((host(mf::pad(x, {0, 0, 1, 0})) == std::vector<float>{0, 0, 0, 0, 1, 2, 3, 4, 5}));
    CHECK((host(mf::pad(x, {1, 1, 1, 0}, mf::PadMode::replicate)) ==
           std::vector<float>{0, 0, 1, 2, 2, 0, 0, 1, 2, 2, 3, 3, 4, 5, 5}));

    CHECK((host(mf::repeat(row, {2})) == std::vector<float>{1, 2, 3, 1, 2, 3}));
    CHECK((host(mf::repeat(y, {1, 2})) == std::vector<float>{6, 6, 7, 7}));
    CHECK(mf::repeat(row, {2, 1, 2}).shape == (mf::Shape{2, 1, 6}));
    CHECK((host(mf::flip(x, {1})) == std::vector<float>{2, 1, 0, 5, 4, 3}));
    CHECK((host(mf::flip(x, {0, 1})) == std::vector<float>{5, 4, 3, 2, 1, 0}));
    CHECK((host(mf::roll(x, {1}, {1})) == std::vector<float>{2, 0, 1, 5, 3, 4}));
    CHECK((host(mf::roll(x, {-1}, {0})) == std::vector<float>{3, 4, 5, 0, 1, 2}));
    CHECK((host(mf::roll(x, {2})) == std::vector<float>{4, 5, 0, 1, 2, 3}));

    // depth_to_space then space_to_depth is the identity, in both modes; DCR against ONNX's example layout.
    const Tensor d = on(mf::tensor(iota(16), {1, 4, 2, 2}), device);
    for (mf::DepthToSpaceMode mode : {mf::DepthToSpaceMode::dcr, mf::DepthToSpaceMode::crd}) {
        CHECK(host(mf::space_to_depth(mf::depth_to_space(d, 2, mode), 2, mode)) == iota(16));
    }
    CHECK((host(mf::depth_to_space(d, 2)) ==
           std::vector<float>{0, 4, 1, 5, 8, 12, 9, 13, 2, 6, 3, 7, 10, 14, 11, 15}));
    const Tensor image = on(mf::tensor(iota(16), {1, 4, 4, 1}), device); // NHWC
    const Tensor batched = mf::space_to_batch(image, {2, 2});
    CHECK(batched.shape == (mf::Shape{4, 2, 2, 1}));
    CHECK((host(mf::select(batched, 0, 1)) == std::vector<float>{1, 3, 9, 11}));
    CHECK(host(mf::batch_to_space(batched, {2, 2})) == iota(16));
    CHECK(mf::space_to_batch(image, {3, 3}, {1, 1, 1, 1}).shape == (mf::Shape{9, 2, 2, 1}));
    CHECK(host(mf::batch_to_space(mf::space_to_batch(image, {3, 3}, {1, 1, 1, 1}), {3, 3}, {1, 1, 1, 1})) == iota(16));

    CHECK(throws([&] { mf::concat({x, on(mf::tensor({1, 2}, {1, 2}), device)}, 0); }));
    CHECK(throws([&] { mf::pad(row, {3, 0}, mf::PadMode::reflect); }));
    CHECK(throws([&] { mf::pad(row, {1}); }));
    CHECK(throws([&] { mf::repeat(x, {2}); }));
    CHECK(throws([&] { mf::depth_to_space(on(mf::tensor(iota(12), {1, 3, 2, 2}), device), 2); }));
}

static void check_indexing() {
    const Tensor m = mf::tensor(iota(9), {3, 3});
    CHECK((mf::to_vector(mf::tril(m)) == std::vector<float>{0, 0, 0, 3, 4, 0, 6, 7, 8}));
    CHECK((mf::to_vector(mf::triu(m, 1)) == std::vector<float>{0, 1, 2, 0, 0, 5, 0, 0, 0}));
    const Tensor idx = mf::int_tensor({2, 0, 1, 1, -1, 0}, {3, 2});
    CHECK((mf::to_vector(mf::gather(m, idx, 1)) == std::vector<float>{2, 0, 4, 4, 8, 6}));
    CHECK((mf::to_vector(mf::index_select(m, mf::int_tensor({2, 0}, {2}), 0)) ==
           std::vector<float>{6, 7, 8, 0, 1, 2}));
    CHECK((mf::to_vector(mf::index_select(mf::transpose(m, 0, 1), mf::int_tensor({1}, {1}, mf::DType::i32), 1)) ==
           std::vector<float>{3, 4, 5}));
    const Tensor seq = mf::tensor(iota(8), {4, 2}); // [time, batch]
    CHECK((mf::to_vector(mf::reverse_sequence(seq, mf::int_tensor({3, 1}, {2}), 0, 1)) ==
           std::vector<float>{4, 1, 2, 3, 0, 5, 6, 7}));
    CHECK((mf::to_ints(mf::gather(mf::int_tensor({5, 6, 7}, {3}), mf::int_tensor({2, 2}, {2}))) ==
           std::vector<int64_t>{7, 7}));

    CHECK(throws([&] { mf::gather(m, mf::int_tensor({3}, {1, 1}), 1); }));
    CHECK(throws([&] { mf::gather(m, mf::tensor({1}, {1, 1}), 1); })); // f32 indices
    CHECK(throws([&] { mf::index_select(m, mf::int_tensor({0}, {1, 1}), 0); }));
    CHECK(throws([&] { mf::reverse_sequence(seq, mf::int_tensor({5, 1}, {2}), 0, 1); }));
    CHECK(throws([&] { mf::tril(mf::tensor({1}, {1})); }));
}

int main() {
    check_views();
    check_indexing();
    check_copies(mf::cpu());
    int gpus = 0;
    for (mf::Device device : mf::list_devices()) {
        if (device.kind == mf::DeviceKind::cpu) {
            continue;
        }
        try {
            check_copies(device);
            ++gpus;
        } catch (const std::runtime_error& e) {
            std::fprintf(stderr, "skipping %s: %s\n", mf::name(device).c_str(), e.what());
        }
    }
    if (failures == 0) {
        std::printf("movement: all checks passed (cpu, %d GPU%s)\n", gpus, gpus == 1 ? "" : "s");
    }
    return failures == 0 ? 0 : 1;
}

// The tensor helpers outside the ops: eye, from_host, the _like constructors (made on x's device),
// copy_to_host, view, expand, as_strided, sum_to_shape, and the device and shape helpers. On the CPU and on
// every GPU. Through the public header only.
#include <mensurflow.hpp>

#include <cstdint>
#include <cstdio>
#include <exception>
#include <stdexcept>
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

template <class F>
static bool throws(F f) {
    try {
        f();
    } catch (const std::invalid_argument&) {
        return true;
    }
    return false;
}

static mf::Tensor counting(mf::Shape shape) {
    std::vector<float> data(size_t(mf::numel(shape)));
    for (size_t i = 0; i < data.size(); ++i) {
        data[i] = float(i);
    }
    return mf::tensor(data, shape);
}

static void on_host() {
    CHECK(mf::to_vector(mf::eye(2, 3)) == std::vector<float>({1, 0, 0, 0, 1, 0}));
    CHECK(mf::to_ints(mf::eye(2, -1, mf::DType::i64)) == std::vector<int64_t>({1, 0, 0, 1}));
    const int32_t raw[] = {7, -2, 5};
    const mf::Tensor r = mf::from_host(raw, {3}, mf::DType::i32);
    CHECK(mf::to_ints(r) == std::vector<int64_t>({7, -2, 5}));
    CHECK(mf::itemsize(r) == 4 && mf::nbytes(r) == 12);
    CHECK(mf::is_floating_point(mf::DType::f32) && !mf::is_floating_point(mf::DType::i64));

    const mf::Tensor x = counting({2, 3});
    const mf::Tensor t = mf::transpose(x, 0, 1);
    CHECK(mf::shares_storage(x, t) && !mf::shares_storage(x, counting({2, 3})));
    float back[6] = {};
    mf::copy_to_host(t, back); // row-major of the transposed view
    CHECK(back[0] == 0 && back[1] == 3 && back[2] == 1 && back[5] == 5);
    CHECK(mf::view(x, {3, -1}).shape == mf::Shape({3, 2}));
    CHECK(throws([&] { mf::view(t, {6}); })); // strides that need a copy
    CHECK(mf::expand(mf::tensor({1, 2}, {2}), {3, 2}).strides == mf::Strides({0, 1}));
    // sliding windows of 3 over 0..5, step 1: [[0,1,2],[1,2,3],[2,3,4],[3,4,5]]
    const mf::Tensor windows = mf::as_strided(mf::reshape(x, {6}), {4, 3}, {1, 1}, 0);
    CHECK(mf::to_vector(windows)[3] == 1 && mf::to_vector(windows)[11] == 5);
    CHECK(throws([&] { mf::as_strided(x, {4, 3}, {2, 1}); })); // reaches element 8 of 6

    CHECK(mf::broadcast_shapes({2, 1, 4}, {3, 1}) == mf::Shape({2, 3, 4}));
    CHECK(throws([] { mf::broadcast_shapes({2}, {3}); }));
    CHECK(mf::contiguous_strides({2, 3, 4}) == mf::Strides({12, 4, 1}));
    CHECK(mf::to_string(mf::Shape{2, 3}) == "[2, 3]");
    CHECK(mf::to_string(mf::cpu()) == "cpu" && std::string(mf::kind_name(mf::DeviceKind::vulkan)) == "vulkan");
    CHECK(mf::device_available(mf::cpu()));
}

static void on(mf::Device device) {
    const mf::Tensor x = mf::to(counting({2, 3, 4}), device);
    // [2, 3, 4] summed down to [3, 1]: over axis 0 (missing) and axis 2 (size 1)
    const mf::Tensor s = mf::sum_to_shape(x, {3, 1});
    CHECK(mf::device_of(s) == device && s.shape == mf::Shape({3, 1}));
    CHECK(mf::to_vector(s) == std::vector<float>({(0 + 1 + 2 + 3) + (12 + 13 + 14 + 15), (4 + 5 + 6 + 7) + (16 + 17 + 18 + 19),
                                                  (8 + 9 + 10 + 11) + (20 + 21 + 22 + 23)}));
    CHECK(mf::to_vector(mf::sum_to_shape(x, {2, 1, 4}))[0] == 0 + 4 + 8);
    CHECK(mf::shares_storage(mf::sum_to_shape(x, {2, 3, 4}), x));
    CHECK(throws([&] { mf::sum_to_shape(x, {3, 2}); }));
    CHECK(throws([&] { mf::sum_to_shape(x, {1, 2, 3, 4}); }));

    const mf::Tensor z = mf::zeros_like(x);
    CHECK(mf::device_of(z) == device && z.shape == x.shape && mf::to_vector(z)[23] == 0);
    CHECK(mf::to_vector(mf::ones_like(x))[5] == 1);
    CHECK(mf::to_vector(mf::full_like(x, 2.5))[7] == 2.5f);
    const mf::Tensor ints = mf::to(mf::int_tensor({1, 2, 3}, {3}), device);
    CHECK(mf::to_ints(mf::full_like(ints, 9)) == std::vector<int64_t>({9, 9, 9}));
    const mf::Tensor mask = mf::to(mf::bool_tensor({true, false}, {2}), device);
    CHECK(mf::to_ints(mf::ones_like(mask)) == std::vector<int64_t>({1, 1}));
    CHECK(mf::device_of(mf::view(x, {6, 4})) == device);
}

int main() {
    try {
        on_host();
        for (mf::Device d : mf::list_devices()) {
            on(d);
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "unexpected exception: %s\n", e.what());
        return 1;
    }
    std::printf("tensor_api_test: %s\n", failures == 0 ? "ok" : "FAILED");
    return failures == 0 ? 0 : 1;
}

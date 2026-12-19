#include "backends/cpu/ops/elementwise/parallel_cutoffs.hpp"
#include "backends/cpu/threads.hpp"
#include "mensurflow/mensurflow.hpp"
#include "reference/elementwise_extended.hpp"
#include "test_util.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace mf = mensurflow;
namespace cpu = mf::cpu;
namespace ref = reference::elementwise_extended;

namespace {

using mf::Execution;
using mf::Tensor;
using Byte = std::uint8_t;
constexpr float inf = std::numeric_limits<float>::infinity();
constexpr float nan = std::numeric_limits<float>::quiet_NaN();

struct Unary {
    const char* name;
    cpu::ElementwiseOp policy;
    Tensor (*apply)(const Tensor&, Execution);
    double (*expected)(double);
};

const Unary unary_ops[] = {
    {"erf", cpu::ElementwiseOp::erf, mf::erf, ref::erf},
    {"floor", cpu::ElementwiseOp::floor, mf::floor, ref::floor},
    {"ceil", cpu::ElementwiseOp::ceil, mf::ceil, ref::ceil},
    {"round", cpu::ElementwiseOp::round, mf::round, ref::round},
    {"trunc", cpu::ElementwiseOp::trunc, mf::trunc, ref::trunc},
    {"sign", cpu::ElementwiseOp::sign, mf::sign, ref::sign},
    {"log1p", cpu::ElementwiseOp::log1p, mf::log1p, ref::log1p},
    {"expm1", cpu::ElementwiseOp::expm1, mf::expm1, ref::expm1},
    {"log2", cpu::ElementwiseOp::log2, mf::log2, ref::log2},
    {"log10", cpu::ElementwiseOp::log10, mf::log10, ref::log10},
    {"tan", cpu::ElementwiseOp::tan, mf::tan, ref::tan},
    {"sinh", cpu::ElementwiseOp::sinh, mf::sinh, ref::sinh},
    {"cosh", cpu::ElementwiseOp::cosh, mf::cosh, ref::cosh},
    {"asin", cpu::ElementwiseOp::asin, mf::asin, ref::asin},
    {"acos", cpu::ElementwiseOp::acos, mf::acos, ref::acos},
    {"atan", cpu::ElementwiseOp::atan, mf::atan, ref::atan},
    {"asinh", cpu::ElementwiseOp::asinh, mf::asinh, ref::asinh},
    {"acosh", cpu::ElementwiseOp::acosh, mf::acosh, ref::acosh},
    {"atanh", cpu::ElementwiseOp::atanh, mf::atanh, ref::atanh},
    {"hardswish", cpu::ElementwiseOp::hardswish, mf::hardswish, ref::hardswish},
    {"hardsigmoid", cpu::ElementwiseOp::hardsigmoid, mf::hardsigmoid, ref::hardsigmoid},
    {"relu6", cpu::ElementwiseOp::relu6, mf::relu6, ref::relu6},
    {"squared_relu", cpu::ElementwiseOp::squared_relu, mf::squared_relu, ref::squared_relu},
    {"selu", cpu::ElementwiseOp::selu, mf::selu, ref::selu},
    {"celu", cpu::ElementwiseOp::celu,
     [](const Tensor& x, Execution e) { return mf::celu(x, 0.5f, e); },
     [](double x) { return ref::celu(x, 0.5); }},
    {"mish", cpu::ElementwiseOp::mish, mf::mish, ref::mish},
    {"softsign", cpu::ElementwiseOp::softsign, mf::softsign, ref::softsign},
    {"hardshrink", cpu::ElementwiseOp::hardshrink,
     [](const Tensor& x, Execution e) { return mf::hardshrink(x, 0.5f, e); },
     [](double x) { return ref::hardshrink(x, 0.5); }},
    {"softshrink", cpu::ElementwiseOp::softshrink,
     [](const Tensor& x, Execution e) { return mf::softshrink(x, 0.5f, e); },
     [](double x) { return ref::softshrink(x, 0.5); }},
    {"thresholded_relu", cpu::ElementwiseOp::thresholded_relu,
     [](const Tensor& x, Execution e) { return mf::thresholded_relu(x, 1.0f, e); },
     [](double x) { return ref::thresholded_relu(x, 1.0); }},
};

struct Binary {
    const char* name;
    Tensor (*apply)(const Tensor&, const Tensor&, Execution);
    double (*expected)(double, double);
};

const Binary binary_ops[] = {
    {"atan2", mf::atan2, ref::atan2},
    {"remainder", mf::remainder, ref::remainder},
    {"fmod", mf::fmod, ref::fmod},
    {"floor_div", mf::floor_div, ref::floor_div},
};

std::vector<Byte> mask_values(const Tensor& tensor) {
    test::require(tensor.dtype() == mf::DType::Bool, "Bool output dtype");
    std::vector<Byte> result(static_cast<std::size_t>(tensor.numel()));
    tensor.copy_to_host(result.data());
    return result;
}

void check_unary(int workers) {
    const std::vector<float> samples = {-inf, -8.0f, -3.5f, -3.0f, -2.5f, -1.0f, -0.5f,
        -1e-7f, -0.0f, 0.0f, 1e-7f, 0.5f, 1.0f, 1.5f, 2.5f, 3.0f, 6.0f, inf, nan};
    for (const Unary& op : unary_ops) {
        const auto cutoff = cpu::elementwise_parallel_cutoff(op.policy);
        for (std::int64_t n : {std::int64_t{0}, std::int64_t{1}, std::max(std::int64_t{1}, cutoff - 1),
                               cutoff, cutoff + 1, std::int64_t{65537}}) {
            std::vector<float> values(static_cast<std::size_t>(n));
            std::vector<float> expected(values.size());
            for (std::size_t i = 0; i < values.size(); ++i) {
                values[i] = samples[i % samples.size()];
                expected[i] = static_cast<float>(op.expected(values[i]));
            }
            const Tensor x = Tensor::from_vector(values, {n});
            cpu::set_max_threads(1);
            const auto serial = op.apply(x, Execution::CPU).to_vector<float>();
            test::require(test::matches_f32(serial, expected, 2e-6f), std::string(op.name) + " reference");
            for (int threads : {2, 3, workers}) {
                cpu::set_max_threads(threads);
                const auto parallel = op.apply(x, Execution::CPU).to_vector<float>();
                test::require(test::matches_f32(parallel, serial), std::string(op.name) + " thread equality");
            }
        }
    }
    const auto x = Tensor::from_vector<float>({-1, 0, 1, 2}, {2, 2}).transpose(0, 1);
    test::require(mf::floor(x).to_vector<float>() == std::vector<float>({-1, 1, 0, 2}), "unary view");
    test::require(std::signbit(mf::round(Tensor::full({}, -0.5)).item<float>()), "round signed zero");
    const Tensor bounds = Tensor::from_vector<float>({-4, -2, 0, 3, nan}, {5});
    const auto clipped = mf::hardtanh(bounds, -2.5f, 1.5f).to_vector<float>();
    test::require(test::matches_f32(clipped, {-2.5f, -2, 0, 1.5f, nan}, 1e-6f), "hardtanh bounds");
    const auto slopes = Tensor::from_vector<float>({0.5f, 0.25f}, {2});
    test::require(mf::prelu(x, slopes).to_vector<float>() == std::vector<float>({-0.5f, 1, 0, 2}),
                  "prelu channels on a view");
    test::require(mf::prelu(bounds, Tensor::full({}, 0.25)).to_vector<float>()[0] == -1.0f,
                  "prelu scalar slope");
    const auto empty_channels = Tensor::empty({2, 0, 3});
    test::require(mf::prelu(empty_channels, Tensor::empty({0})).shape() == empty_channels.shape(),
                  "prelu empty channel dimension");
}

void check_binary() {
    const std::vector<float> a{-5.0f, 5.0f, -4.0f, 4.0f};
    const std::vector<float> b{-2.0f, 2.0f};
    const auto x = Tensor::from_vector(a, {4, 1});
    const auto y = Tensor::from_vector(b, {2});
    for (const Binary& op : binary_ops) {
        std::vector<float> expected;
        for (float left : a) {
            for (float right : b) {
                expected.push_back(static_cast<float>(op.expected(left, right)));
            }
        }
        const Tensor out = op.apply(x, y, Execution::CPU);
        test::require(out.shape() == mf::Shape({4, 2}) &&
                          test::matches_f32(out.to_vector<float>(), expected, 2e-6f), op.name);
    }
    const auto nonzero = Tensor::full({}, -3);
    const auto zero = Tensor::zeros({});
    test::require(std::isnan(mf::remainder(nonzero, zero).item<float>()), "remainder by zero");
    test::require(std::isnan(mf::fmod(nonzero, zero).item<float>()), "fmod by zero");
    test::require(mf::floor_div(nonzero, zero).item<float>() == -inf, "floor_div by zero");
    const auto sum = mf::add_n({x, x.transpose(0, 1).transpose(0, 1), x});
    test::require(sum.to_vector<float>() == std::vector<float>({-15, 15, -12, 12}), "add_n");
    test::require(!mf::add_n({x}).shares_storage(x), "add_n one input produces fresh output");
}

void check_masks() {
    const auto x = Tensor::from_vector<float>({nan, inf, -inf, -0.0f, 1.0f}, {5});
    test::require(mask_values(mf::isnan(x)) == std::vector<Byte>({1, 0, 0, 0, 0}), "isnan");
    test::require(mask_values(mf::isinf(x)) == std::vector<Byte>({0, 1, 1, 0, 0}), "isinf");
    const Byte left[] = {0, 255}, right[] = {0, 2};
    const auto a = Tensor::from_host(left, {2, 1}, mf::DType::Bool);
    const auto b = Tensor::from_host(right, {2}, mf::DType::Bool);
    test::require(mask_values(mf::logical_and(a, b)) == std::vector<Byte>({0, 0, 0, 1}), "and");
    test::require(mask_values(mf::logical_or(a, b)) == std::vector<Byte>({0, 1, 1, 1}), "or");
    test::require(mask_values(mf::logical_xor(a, b)) == std::vector<Byte>({0, 1, 1, 0}), "xor");
    test::require(mask_values(mf::logical_not(b)) == std::vector<Byte>({1, 0}), "not");
    const auto ids = Tensor::from_vector<std::int64_t>({16777216, 16777217}, {2});
    const auto id = Tensor::from_vector<std::int64_t>({16777216}, {});
    test::require(mask_values(mf::eq(ids, id)) == std::vector<Byte>({1, 0}), "eq compares I64 exactly");
}

void check_search() {
    const std::vector<float> boundaries{-inf, 0, 0, inf, -2, -1, 3, 4};
    const std::vector<float> values{-inf, 0, inf, nan, -3, -1, -0.0f, 5};
    const auto rows = Tensor::from_vector(boundaries, {2, 4});
    const auto x = Tensor::from_vector(values, {2, 4});
    const auto bins = rows.slice(0, 0, 1).view({4});
    for (bool right : {false, true}) {
        std::vector<std::int64_t> expected_bucket, expected_rows;
        for (std::size_t i = 0; i < values.size(); ++i) {
            expected_bucket.push_back(ref::insertion(values[i], boundaries.data(), 4, right));
            expected_rows.push_back(ref::insertion(values[i], boundaries.data() + i / 4 * 4, 4, right));
        }
        test::require(mf::bucketize(x, bins, right).to_vector<std::int64_t>() == expected_bucket, "bucketize");
        test::require(mf::searchsorted(rows, x, right).to_vector<std::int64_t>() == expected_rows, "searchsorted rows");
    }
    test::require(mf::searchsorted(Tensor::empty({2, 0}), x).to_vector<std::int64_t>() ==
                      std::vector<std::int64_t>(values.size()), "empty boundaries");
    test::require(mf::bucketize(Tensor::zeros({}), bins).item<std::int64_t>() == 1, "scalar bucketize");
}

void check_thread_counts(int workers) {
    for (std::int64_t n : {32767, 32768, 32769, 65537}) {
        std::vector<float> values(static_cast<std::size_t>(n));
        std::vector<Byte> bytes(values.size());
        for (std::size_t i = 0; i < values.size(); ++i) {
            values[i] = static_cast<float>(static_cast<int>(i % 13) - 6) / 8.0f;
            bytes[i] = static_cast<Byte>(i % 5);
        }
        const auto x = Tensor::from_vector(values, {n});
        const auto mask = Tensor::from_host(bytes.data(), {n}, mf::DType::Bool);
        const auto slope = Tensor::full({}, 0.25);
        const auto thresholds = Tensor::from_vector<float>({-1, 0, 0.5f, 1}, {4});
        const auto outputs = [&] {
            return std::vector<Tensor>{
                mf::atan2(x, slope), mf::remainder(x, slope), mf::fmod(x, slope),
                mf::floor_div(x, slope), mf::isnan(x), mf::isinf(x), mf::logical_and(mask, mask),
                mf::logical_or(mask, mask), mf::logical_xor(mask, mask), mf::logical_not(mask),
                mf::hardtanh(x), mf::prelu(x, slope), mf::add_n({x, x, x}),
                mf::bucketize(x, thresholds), mf::searchsorted(thresholds, x)};
        };
        cpu::set_max_threads(1);
        const auto serial = outputs();
        for (int count : {2, 3, workers}) {
            cpu::set_max_threads(count);
            const auto parallel = outputs();
            for (std::size_t i = 0; i < serial.size(); ++i) {
                std::vector<Byte> left(serial[i].nbytes()), right(parallel[i].nbytes());
                serial[i].copy_to_host(left.data());
                parallel[i].copy_to_host(right.data());
                test::require(left == right, "operation must be bitwise stable across threads");
            }
        }
    }
}

template <typename T>
void check_integer_bitwise(int workers) {
    constexpr T lowest = std::numeric_limits<T>::min();
    constexpr T highest = std::numeric_limits<T>::max();
    constexpr T width = std::numeric_limits<T>::digits + 1;
    const auto a = Tensor::from_vector<T>({-1, 6, 3, lowest}, {2, 2}).transpose(0, 1);
    const auto b = Tensor::from_vector<T>({5, -2}, {2});
    test::require(mf::bitwise_and(a, b).template to_vector<T>() ==
                      std::vector<T>({5, 2, 4, lowest}), "integer and broadcast view");
    test::require(mf::bitwise_or(a, b).template to_vector<T>() ==
                      std::vector<T>({-1, -1, 7, -2}), "integer or broadcast view");
    test::require(mf::bitwise_xor(a, b).template to_vector<T>() ==
                      std::vector<T>({-6, -3, 3, highest - 1}), "integer xor broadcast view");
    test::require(mf::bitwise_not(a).template to_vector<T>() ==
                      std::vector<T>({0, -4, -7, highest}), "integer not view");

    const std::vector<T> values = {-5, -5, -5, 1, 1, 7, lowest, -1, 0, highest};
    const std::vector<T> counts = {0, 1, -1, width - 1, width, 2, 1, highest, 0, 1};
    const std::vector<T> left = {-5, -10, 0, lowest, 0, 28, 0, 0, 0, -2};
    const std::vector<T> right = {-5, -3, -1, 0, 0, 1, lowest / 2, -1, 0, highest / 2};
    constexpr std::int64_t n = 65537;
    std::vector<T> x(n), count(n), expected_left(n), expected_right(n);
    for (std::int64_t i = 0; i < n; ++i) {
        const auto j = static_cast<std::size_t>(i) % values.size();
        x[i] = values[j];
        count[i] = counts[j];
        expected_left[i] = left[j];
        expected_right[i] = right[j];
    }
    const auto input = Tensor::from_vector(x, {n});
    const auto shift = Tensor::from_vector(count, {n});
    for (int threads : {1, workers}) {
        cpu::set_max_threads(threads);
        test::require(mf::shift_left(input, shift).template to_vector<T>() == expected_left,
                      "integer left shift reference");
        test::require(mf::shift_right(input, shift).template to_vector<T>() == expected_right,
                      "integer right shift reference");
        test::require(mf::bitwise_xor(input, input).template to_vector<T>() == std::vector<T>(n),
                      "integer xor across threads");
    }
    const auto empty = Tensor::empty({0, 2}, input.dtype());
    test::require(mf::shift_right(empty, b).shape() == empty.shape(), "empty integer broadcast");
}

void check_bitwise_bool() {
    const Byte a_values[] = {0, 0, 2, 2};
    const Byte b_values[] = {0, 1, 0, 4};
    const auto a = Tensor::from_host(a_values, {4}, mf::DType::Bool);
    const auto b = Tensor::from_host(b_values, {4}, mf::DType::Bool);
    test::require(mask_values(mf::bitwise_and(a, b)) == std::vector<Byte>({0, 0, 0, 1}), "Bool and");
    test::require(mask_values(mf::bitwise_or(a, b)) == std::vector<Byte>({0, 1, 1, 1}), "Bool or");
    test::require(mask_values(mf::bitwise_xor(a, b)) == std::vector<Byte>({0, 1, 1, 0}), "Bool xor");
    test::require(mask_values(mf::bitwise_not(a)) == std::vector<Byte>({1, 1, 0, 0}), "Bool not");
    test::require_throws<std::runtime_error>([&] { mf::shift_left(a, b); }, "Bool shift");
}

void check_errors() {
    const auto x = Tensor::empty({0, 2});
    const auto y = Tensor::ones({3, 2});
    test::require(mf::atan2(x, Tensor::ones({2})).shape() == x.shape(), "empty broadcast");
    test::require_throws<std::invalid_argument>([&] { mf::atan2(x, y); }, "broadcast mismatch");
    test::require_throws<std::invalid_argument>([&] { mf::erf({}); }, "undefined unary");
    test::require_throws<std::runtime_error>([&] { mf::logical_not(x); }, "Bool input required");
    test::require_throws<std::runtime_error>([&] { mf::isinf(Tensor::empty({0}, mf::DType::I64)); },
                                            "F32 empty predicate required");
    test::require_throws<std::invalid_argument>([&] { mf::add_n({}); }, "empty add_n list");
    test::require_throws<std::invalid_argument>([&] { mf::add_n({x, y}); }, "add_n shape");
    test::require_throws<std::invalid_argument>([&] { mf::bucketize(x, y); }, "bucketize rank");
    test::require_throws<std::invalid_argument>([&] { mf::searchsorted(y, x); }, "searchsorted prefix");
    test::require_throws<std::invalid_argument>([&] { mf::hardtanh(x, 2, 1); }, "inverted bounds");
    test::require(mf::celu(Tensor::full({}, -2)).item<float>() < 0, "default CELU alpha");
    test::require_throws<std::invalid_argument>([&] { mf::celu(x, 0); }, "invalid CELU alpha");
    test::require_throws<std::invalid_argument>([&] { mf::hardshrink(x, -1); }, "negative lambda");
    test::require_throws<std::invalid_argument>([&] { mf::softshrink(x, nan); }, "NaN lambda");
    test::require_throws<std::invalid_argument>([&] { mf::thresholded_relu(x, inf); },
                                                "nonfinite threshold");
    test::require_throws<std::runtime_error>([&] { mf::bitwise_not(x); }, "F32 bitwise input");
    test::require_throws<std::invalid_argument>(
        [&] { mf::bitwise_and(x, Tensor::empty({0, 2}, mf::DType::I32)); }, "mismatched dtypes");
    test::require_throws<std::invalid_argument>([&] { mf::prelu(y, Tensor::ones({3})); }, "slope shape");
}

} // namespace

int main() {
    return test::run("elementwise_extended_test", [] {
        const int original = cpu::max_threads();
        check_unary(std::max(2, std::min(original, 8)));
        check_binary();
        check_masks();
        check_search();
        check_thread_counts(std::max(2, std::min(original, 8)));
        const int workers = std::max(2, std::min(original, 8));
        check_integer_bitwise<std::int32_t>(workers);
        check_integer_bitwise<std::int64_t>(workers);
        check_bitwise_bool();
        check_errors();
        cpu::set_max_threads(original);
    });
}

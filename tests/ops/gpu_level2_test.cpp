// matvec, gemv and ger (BLAS level 2) through the public API on every device with kernels for them
// (CPU, CUDA, Vulkan), checked against
//   - a float64 scalar reference written here, independent of every kernel, with the repository's
//     magnitude-relative tolerance (reference/blas.hpp), and
//   - PyTorch's answers for the same inputs (reference/level2_torch.hpp: torch.mv, addmv, addr).
// Covered: tile tails and odd sizes; one row, one column, long and short reductions (including the
// split-reduction path of the Vulkan gemv); both transpose flags; alpha and beta, with and without
// y; transposed, sliced (steps and offsets), broadcast (stride 0) and overlapping views of every
// operand; empty outputs and empty reductions; NaN and Inf propagation, and beta = 0 ignoring a NaN y;
// rejected arguments; inputs released before the result is read while their memory is reused;
// and a GPU-resident chain with no host transfer or wait between its ops (Vulkan stream counters).
//
//   gpu_level2_test [--require-cuda] [--require-vulkan] [--require-validation]
//
// The flags turn a missing device, or Vulkan without synchronization validation, into a failure,
// so a strict run cannot pass by skipping the GPU.
#include "core/dispatcher.hpp" // detail::NotImplemented, also in builds without Vulkan
#include "mensurflow/mensurflow.hpp"
#include "reference/blas.hpp"
#include "reference/level2_torch.hpp"
#include "test_util.hpp"

#ifdef MF_LEVEL2_VULKAN
#include "backends/vulkan/core/device.hpp"
#include "core/registry.hpp"
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

using namespace mensurflow;

namespace {

constexpr float nan_value = std::numeric_limits<float>::quiet_NaN();
constexpr float inf_value = std::numeric_limits<float>::infinity();

// Exact multiples of 1/8 in [-1.375, 1.375], different per seed.
std::vector<float> values(std::int64_t n, int seed) {
    std::vector<float> v(static_cast<std::size_t>(n));
    for (std::size_t i = 0; i < v.size(); ++i) {
        v[i] = static_cast<float>(
                   static_cast<int>((i * 13 + static_cast<std::size_t>(seed) * 7) % 23) - 11) *
               0.125f;
    }
    return v;
}

Tensor make(const Shape& shape, Device d, int seed) {
    return Tensor::from_vector(values(numel(shape), seed), shape, d);
}

// ---- views ----------------------------------------------------------------------------------------

// Every way a [rows, cols] operand can be laid out in memory.
enum class Layout { Contiguous, Transposed, Sliced, BroadcastRows, BroadcastCols, Overlapping };
const Layout all_layouts[] = {Layout::Contiguous,    Layout::Transposed,    Layout::Sliced,
                              Layout::BroadcastRows, Layout::BroadcastCols, Layout::Overlapping};

const char* name(Layout layout) {
    switch (layout) {
    case Layout::Contiguous:
        return "contiguous";
    case Layout::Transposed:
        return "transposed";
    case Layout::Sliced:
        return "sliced";
    case Layout::BroadcastRows:
        return "broadcast rows";
    case Layout::BroadcastCols:
        return "broadcast cols";
    case Layout::Overlapping:
        return "overlapping";
    }
    return "?";
}

Tensor matrix(std::int64_t rows, std::int64_t cols, Layout layout, Device d, int seed) {
    switch (layout) {
    case Layout::Contiguous:
        return make({rows, cols}, d, seed);
    case Layout::Transposed:
        return make({cols, rows}, d, seed).transpose(0, 1);
    case Layout::Sliced: // row step 2, column step 3, nonzero offset
        return make({2 * rows + 1, 3 * cols + 2}, d, seed)
            .slice(0, 1, 1 + 2 * rows, 2)
            .slice(1, 2, 2 + 3 * cols, 3);
    case Layout::BroadcastRows:
        return make({1, cols}, d, seed).expand({rows, cols});
    case Layout::BroadcastCols:
        return make({rows, 1}, d, seed).expand({rows, cols});
    case Layout::Overlapping: // a sliding window: row r is elements r .. r + cols - 1
        return make({rows + cols}, d, seed).as_strided({rows, cols}, {1, 1});
    }
    throw std::logic_error("layout");
}

// A vector of length n: contiguous (0), every third element at an offset (1), or a broadcast (2).
Tensor vector(std::int64_t n, int kind, Device d, int seed) {
    if (kind == 1) {
        return make({3 * n + 1}, d, seed).slice(0, 1, 1 + 3 * n, 3);
    }
    if (kind == 2) {
        return make({1}, d, seed).expand({n});
    }
    return make({n}, d, seed);
}

// ---- reference ------------------------------------------------------------------------------------

struct Expected {
    std::vector<double> value;
    std::vector<double> magnitude; // what float rounding error is relative to
};

// alpha * op(a) x + beta * y in float64; a is row-major [rows, cols]; y empty when absent.
Expected reference_gemv(const std::vector<float>& a, std::int64_t rows, std::int64_t cols,
                        bool transpose, const std::vector<float>& x, const std::vector<float>& y,
                        double alpha, double beta) {
    const std::int64_t outputs = transpose ? cols : rows, inputs = transpose ? rows : cols;
    Expected e;
    for (std::int64_t i = 0; i < outputs; ++i) {
        double sum = 0, magnitude = 0;
        for (std::int64_t j = 0; j < inputs; ++j) {
            const double product =
                static_cast<double>(
                    a[static_cast<std::size_t>(transpose ? j * cols + i : i * cols + j)]) *
                x[static_cast<std::size_t>(j)];
            sum += product;
            magnitude += std::abs(product);
        }
        double value = alpha * sum;
        magnitude *= std::abs(alpha);
        if (beta != 0 && !y.empty()) {
            value += beta * y[static_cast<std::size_t>(i)];
            magnitude += std::abs(beta * y[static_cast<std::size_t>(i)]);
        }
        e.value.push_back(value);
        e.magnitude.push_back(magnitude);
    }
    return e;
}

Expected reference_ger(double alpha, const std::vector<float>& x, const std::vector<float>& y,
                       const std::vector<float>& a) {
    Expected e;
    for (std::size_t i = 0; i < x.size(); ++i) {
        for (std::size_t j = 0; j < y.size(); ++j) {
            const double product = alpha * x[i] * y[j];
            const double initial = a.empty() ? 0.0 : a[i * y.size() + j];
            e.value.push_back(product + initial);
            e.magnitude.push_back(std::abs(product) + std::abs(initial));
        }
    }
    return e;
}

void require_matches(const std::vector<float>& got, const Expected& want, const std::string& what) {
    test::require(got.size() == want.value.size(), what + ": " + std::to_string(got.size()) +
                                                       " values, want " +
                                                       std::to_string(want.value.size()));
    for (std::size_t i = 0; i < got.size(); ++i) {
        const double expected = want.value[i];
        bool ok;
        if (std::isnan(expected)) {
            ok = std::isnan(got[i]);
        } else if (std::isinf(expected)) {
            ok = got[i] == expected;
        } else {
            ok = std::abs(got[i] - expected) <= reference::matmul_tolerance(want.magnitude[i]);
        }
        test::require(ok, what + ": entry " + std::to_string(i) + " is " + std::to_string(got[i]) +
                              ", want " + std::to_string(expected));
    }
}

// ---- device bookkeeping ---------------------------------------------------------------------------

#ifdef MF_LEVEL2_VULKAN
vk::Stream& vulkan_stream(Device d) {
    auto& backend = detail::Registry::instance().get(d);
    return static_cast<vk::Stream&>(backend.stream(d.index));
}
#endif

// Runs `call` and, on Vulkan, checks that it recorded GPU work: an op that ran on the CPU instead
// (or nowhere) fails. CUDA has no counters; its results are on the device and checked by value.
Tensor on_device(Device d, const std::function<Tensor()>& call, const std::string& what) {
#ifdef MF_LEVEL2_VULKAN
    if (d.type == DeviceType::Vulkan) {
        const auto before = vulkan_stream(d).stats().dispatches;
        Tensor result = call();
        test::require(vulkan_stream(d).stats().dispatches > before,
                      what + ": no Vulkan dispatch was recorded");
        test::require(result.device() == d, what + ": result on the wrong device");
        return result;
    }
#endif
    Tensor result = call();
    test::require(result.device() == d, what + ": result on the wrong device");
    return result;
}

// ---- cases ----------------------------------------------------------------------------------------

struct Scalars {
    float alpha, beta;
};

const Scalars scalar_cases[] = {{1.0f, 0.0f}, {-0.75f, 0.5f}, {2.0f, -1.25f}, {0.0f, 1.5f}};

void test_gemv(Device d) {
    const Execution on = test::execution_on(d);
    // {rows, cols}: block and lane tails, single rows and columns, deep and shallow reductions
    // (one lane per output up to 256), and shapes that take the Vulkan split reduction in both
    // thread layouts ({2, 20000}, {3000, 40} and {40000, 3} transposed, {1031, 7} views).
    const std::int64_t shapes[][2] = {{1, 1},     {1, 300},   {300, 1},   {5, 3},
                                      {65, 67},   {7, 1031},  {1031, 7},  {256, 2000},
                                      {2, 20000}, {3000, 40}, {40000, 3}, {6, 40000}};
    int variant = 0;
    for (const auto& shape : shapes) {
        const std::int64_t rows = shape[0], cols = shape[1];
        for (const bool transpose : {false, true}) {
            for (const Layout layout : all_layouts) {
                ++variant;
                const std::int64_t in_len = transpose ? rows : cols;
                const std::int64_t out_len = transpose ? cols : rows;
                const Tensor a = matrix(rows, cols, layout, d, variant);
                const Tensor x = vector(in_len, variant % 3, d, variant + 1);
                const Scalars s = scalar_cases[variant % 4];
                const bool has_y = s.beta != 0.0f || variant % 5 == 0;
                const Tensor y = vector(out_len, (variant / 3) % 3, d, variant + 2);
                const std::string what = "gemv " + std::to_string(rows) + "x" +
                                         std::to_string(cols) + (transpose ? " T " : " N ") +
                                         name(layout) + " alpha=" + std::to_string(s.alpha) +
                                         " beta=" + std::to_string(s.beta) + " on " + to_string(d);
                const Tensor got = on_device(
                    d,
                    [&] {
                        return gemv(a, x, s.alpha, has_y ? &y : nullptr, s.beta, transpose, on);
                    },
                    what);
                test::require(got.shape() == Shape{out_len} && got.is_contiguous(),
                              what + ": shape");
                require_matches(got.to_vector<float>(),
                                reference_gemv(a.to_vector<float>(), rows, cols, transpose,
                                               x.to_vector<float>(),
                                               has_y ? y.to_vector<float>() : std::vector<float>{},
                                               s.alpha, s.beta),
                                what);
            }
        }
    }
}

void test_matvec(Device d) {
    const Execution on = test::execution_on(d);
    const std::int64_t shapes[][2] = {{1, 1}, {1, 513}, {513, 1}, {9, 31}, {65, 67}, {4, 9000}};
    int variant = 0;
    for (const auto& shape : shapes) {
        for (const Layout layout : all_layouts) {
            ++variant;
            const std::int64_t m = shape[0], k = shape[1];
            const Tensor a = matrix(m, k, layout, d, variant);
            const Tensor x = vector(k, variant % 3, d, variant + 3);
            const std::string what = "matvec " + std::to_string(m) + "x" + std::to_string(k) + " " +
                                     name(layout) + " on " + to_string(d);
            const Tensor got = on_device(d, [&] { return matvec(a, x, on); }, what);
            test::require(got.shape() == Shape{m} && got.is_contiguous(), what + ": shape");
            require_matches(got.to_vector<float>(),
                            reference_gemv(a.to_vector<float>(), m, k, false, x.to_vector<float>(),
                                           {}, 1.0, 0.0),
                            what);
        }
    }
}

void test_ger(Device d) {
    const Execution on = test::execution_on(d);
    // Single rows and columns, tails of the 64 x 4 blocks and 32 x 32 tiles (a transposed a goes
    // through tiles), and a shape with many of both.
    const std::int64_t shapes[][2] = {{1, 1}, {1, 300}, {300, 1}, {5, 3}, {65, 67}, {513, 1029}};
    const float alphas[] = {1.0f, -0.5f, 1.5f};
    int variant = 0;
    for (const auto& shape : shapes) {
        const std::int64_t m = shape[0], n = shape[1];
        // Without a once, then with a in every layout.
        std::vector<const Layout*> cases{nullptr};
        for (const Layout& layout : all_layouts) {
            cases.push_back(&layout);
        }
        for (const Layout* layout : cases) {
            ++variant;
            const Tensor x = vector(m, variant % 3, d, variant);
            const Tensor y = vector(n, (variant / 3) % 3, d, variant + 1);
            const Tensor a = layout ? matrix(m, n, *layout, d, variant + 2) : Tensor{};
            const float alpha = alphas[variant % 3];
            const std::string what = "ger " + std::to_string(m) + "x" + std::to_string(n) +
                                     (layout ? std::string(" a ") + name(*layout) : " no a") +
                                     " on " + to_string(d);
            const Tensor got =
                on_device(d, [&] { return ger(alpha, x, y, layout ? &a : nullptr, on); }, what);
            test::require(got.shape() == (Shape{m, n}) && got.is_contiguous(), what + ": shape");
            require_matches(got.to_vector<float>(),
                            reference_ger(alpha, x.to_vector<float>(), y.to_vector<float>(),
                                          layout ? a.to_vector<float>() : std::vector<float>{}),
                            what);
        }
    }
    // More 32-column tiles than a grid may have workgroups in y (65535 on most devices), so the
    // tiled path's workgroups take a second tile.
    const std::int64_t m = 2, n = 2100000;
    const Tensor x = vector(m, 1, d, 91), y = vector(n, 0, d, 92);
    const Tensor a = matrix(m, n, Layout::Transposed, d, 93);
    const std::string what = "ger 2x2100000 a transposed on " + to_string(d);
    const Tensor got = on_device(d, [&] { return ger(0.5f, x, y, &a, on); }, what);
    require_matches(
        got.to_vector<float>(),
        reference_ger(0.5f, x.to_vector<float>(), y.to_vector<float>(), a.to_vector<float>()),
        what);
}

// Empty outputs and empty reductions, NaN and Inf, and beta = 0 ignoring a NaN y.
void test_edges(Device d) {
    const Execution on = test::execution_on(d);
    const std::string where = " on " + to_string(d);

    // Empty outputs: nothing to compute (the op returns before dispatching).
    test::require(matvec(make({0, 5}, d, 1), make({5}, d, 2), on).shape() == Shape{0},
                  "matvec of 0 rows" + where);
    test::require(
        gemv(make({0, 4}, d, 1), make({4}, d, 2), 1.0f, nullptr, 0.0f, false, on).shape() ==
            Shape{0},
        "gemv of 0 outputs" + where);
    test::require(
        gemv(make({4, 0}, d, 1), make({4}, d, 2), 1.0f, nullptr, 0.0f, true, on).shape() ==
            Shape{0},
        "transposed gemv of 0 outputs" + where);
    test::require(ger(1.0f, make({0}, d, 1), make({3}, d, 2), nullptr, on).shape() == (Shape{0, 3}),
                  "ger of an empty x" + where);
    test::require(ger(1.0f, make({3}, d, 1), make({0}, d, 2), nullptr, on).shape() == (Shape{3, 0}),
                  "ger of an empty y" + where);

    // Empty reductions: zeros, or beta * y. GPU kernels write them on the device.
    for (const float v : on_device(
                             d, [&] { return matvec(make({6, 0}, d, 1), make({0}, d, 2), on); },
                             "matvec k=0" + where)
                             .to_vector<float>()) {
        test::require(v == 0.0f, "matvec k=0 gives zeros" + where);
    }
    const Tensor y6 = make({6}, d, 3);
    for (const bool transpose : {false, true}) {
        const Tensor a = transpose ? make({0, 6}, d, 1) : make({6, 0}, d, 1);
        const Tensor got = on_device(
            d, [&] { return gemv(a, make({0}, d, 2), 2.0f, &y6, -0.5f, transpose, on); },
            "gemv k=0" + where);
        const auto y = y6.to_vector<float>();
        const auto g = got.to_vector<float>();
        for (std::size_t i = 0; i < g.size(); ++i) {
            test::require(g[i] == -0.5f * y[i], "gemv k=0 gives beta y" + where);
        }
        for (const float v :
             gemv(a, make({0}, d, 2), 2.0f, nullptr, 0.0f, transpose, on).to_vector<float>()) {
            test::require(v == 0.0f, "gemv k=0 without y gives zeros" + where);
        }
    }

    // beta = 0 never reads y: a NaN y does not reach the result.
    const Tensor a = make({33, 40}, d, 4), x = make({40}, d, 5);
    const Tensor nan_y = Tensor::full({33}, nan_value, DType::F32, d);
    const auto clean = gemv(a, x, 1.5f, nullptr, 0.0f, false, on).to_vector<float>();
    const auto ignored = gemv(a, x, 1.5f, &nan_y, 0.0f, false, on).to_vector<float>();
    test::require(clean == ignored, "gemv beta=0 ignores a NaN y" + where);
    // ... but beta != 0 does propagate it.
    for (const float v : gemv(a, x, 1.5f, &nan_y, 1.0f, false, on).to_vector<float>()) {
        test::require(std::isnan(v), "gemv beta=1 propagates a NaN y" + where);
    }

    // NaN in A reaches exactly the outputs that read it; +Inf gives +-Inf by the sign of alpha.
    std::vector<float> host = values(4 * 5, 6);
    for (float& v : host) {
        v = std::abs(v) + 0.5f; // positive, so an Inf cannot meet a -Inf
    }
    host[1 * 5 + 2] = nan_value;
    host[3 * 5 + 4] = inf_value;
    const Tensor special = Tensor::from_vector(host, {4, 5}, d);
    const Tensor ones5 = Tensor::ones({5}, DType::F32, d);
    const auto rows = gemv(special, ones5, -2.0f, nullptr, 0.0f, false, on).to_vector<float>();
    test::require(!std::isnan(rows[0]) && std::isnan(rows[1]) && !std::isnan(rows[2]) &&
                      rows[3] == -inf_value,
                  "gemv NaN/Inf rows" + where);
    const auto mv = matvec(special, ones5, on).to_vector<float>();
    test::require(std::isnan(mv[1]) && mv[3] == inf_value && std::isfinite(mv[0]),
                  "matvec NaN/Inf rows" + where);
    const auto cols = gemv(special, Tensor::ones({4}, DType::F32, d), 1.0f, nullptr, 0.0f, true, on)
                          .to_vector<float>();
    test::require(std::isnan(cols[2]) && cols[4] == inf_value && std::isfinite(cols[0]) &&
                      std::isfinite(cols[1]) && std::isfinite(cols[3]),
                  "transposed gemv NaN/Inf columns" + where);
    const auto outer =
        ger(1.0f, Tensor::ones({4}, DType::F32, d), ones5, &special, on).to_vector<float>();
    test::require(std::isnan(outer[1 * 5 + 2]) && outer[3 * 5 + 4] == inf_value &&
                      outer[0] == host[0] + 1.0f,
                  "ger NaN/Inf entries" + where);
}

// The same inputs as tests/reference/level2_torch.py, against torch's answers.
void test_torch(Device d) {
    namespace t = torch_level2_reference;
    const Execution on = test::execution_on(d);
    const std::string where = " (torch) on " + to_string(d);
    const auto check = [&](const Tensor& got, const std::vector<float>& want, const char* what) {
        const auto g = got.to_vector<float>();
        test::require(g.size() == want.size(), std::string(what) + where + ": size");
        for (std::size_t i = 0; i < g.size(); ++i) {
            test::require(std::abs(g[i] - want[i]) <= 1e-5f * (1.0f + std::abs(want[i])),
                          std::string(what) + where + ": entry " + std::to_string(i));
        }
    };
    const Tensor a = Tensor::from_vector(t::a, {5, 7}, d);
    const Tensor x7 = Tensor::from_vector(t::x7, {7}, d), x5 = Tensor::from_vector(t::x5, {5}, d);
    const Tensor y5 = Tensor::from_vector(t::y5, {5}, d), y7 = Tensor::from_vector(t::y7, {7}, d);
    check(matvec(a, x7, on), t::mv, "mv");
    check(gemv(a, x7, -0.75f, &y5, 0.5f, false, on), t::addmv, "addmv");
    check(gemv(a, x5, 2.0f, &y7, -1.25f, true, on), t::addmv_t, "addmv transposed");
    check(gemv(a, x7, 1.5f, nullptr, 0.0f, false, on), t::addmv_no_y, "addmv without y");
    const Tensor nan_y = Tensor::full({5}, nan_value, DType::F32, d);
    check(gemv(a, x7, 1.5f, &nan_y, 0.0f, false, on), t::addmv_beta0_nan_y, "addmv beta=0 NaN y");
    check(ger(1.5f, x5, x7, &a, on), t::addr, "addr");
    check(ger(-0.5f, x5, x7, nullptr, on), t::outer_scaled, "outer");

    const Tensor base = Tensor::from_vector(t::base, {9, 20}, d);
    const Tensor view = base.slice(0, 1, 8, 2).slice(1, 2, 20, 3); // base[1:8:2, 2:20:3]
    const Tensor xs = Tensor::from_vector(t::x_base, {12}, d).slice(0, 0, 12, 2);
    const Tensor ys = Tensor::from_vector(t::y_base, {8}, d).slice(0, 1, 8, 2);
    check(gemv(view, xs, 1.0f, &ys, 0.25f, false, on), t::addmv_strided, "addmv strided");
    check(gemv(view, ys, 0.75f, &xs, -0.5f, true, on), t::addmv_strided_t,
          "addmv strided transposed");
    check(matvec(view.transpose(0, 1), ys, on), t::mv_transposed_view, "mv of a transposed view");
    check(ger(0.75f, ys, xs, &view, on), t::addr_strided, "addr strided");
}

void test_rejected(Device d) {
    using E = std::invalid_argument;
    const Execution on = test::execution_on(d);
    const Tensor a = make({4, 3}, d, 1), x3 = make({3}, d, 2), x4 = make({4}, d, 3);
    const std::string where = " on " + to_string(d);
    test::require_throws<E>([&] { matvec(x3, x3, on); }, "matvec 1-D a" + where);
    test::require_throws<E>([&] { matvec(a, a, on); }, "matvec 2-D x" + where);
    test::require_throws<E>([&] { matvec(a, x4, on); }, "matvec length" + where);
    test::require_throws<E>([&] { gemv(a, x4, 1.0f, nullptr, 0.0f, false, on); },
                            "gemv x length" + where);
    test::require_throws<E>([&] { gemv(a, x3, 1.0f, nullptr, 0.5f, false, on); },
                            "gemv beta without y" + where);
    test::require_throws<E>([&] { gemv(a, x3, 1.0f, &x3, 0.5f, false, on); },
                            "gemv y length" + where);
    const Tensor y2d = make({4, 1}, d, 4);
    test::require_throws<E>([&] { gemv(a, x3, 1.0f, &y2d, 0.5f, false, on); },
                            "gemv 2-D y" + where);
    test::require_throws<E>([&] { ger(1.0f, a, x3, nullptr, on); }, "ger 2-D x" + where);
    const Tensor wrong = make({3, 4}, d, 5);
    test::require_throws<E>([&] { ger(1.0f, x4, x3, &wrong, on); }, "ger a shape" + where);
    const Tensor ints = Tensor::empty({3}, DType::I32, d);
    test::require_throws<E>([&] { matvec(a, ints, on); }, "matvec mixed dtypes" + where);
    test::require_throws<E>([&] { ger(1.0f, x4, ints, nullptr, on); }, "ger mixed dtypes" + where);
    if (d.type != DeviceType::CPU) {
        const Tensor host_x = make({3}, Device{}, 2);
        test::require_throws<E>([&] { matvec(a, host_x, on); }, "matvec mixed devices" + where);
        test::require_throws<E>([&] { gemv(a, host_x, 1.0f, nullptr, 0.0f, false, on); },
                                "gemv mixed devices" + where);
        test::require_throws<E>([&] { ger(1.0f, x4, host_x, nullptr, on); },
                                "ger mixed devices" + where);
    }
    // Only float32 has kernels: another dtype is NotImplemented, never a silent fallback.
    test::require_throws<detail::NotImplemented>(
        [&] { matvec(Tensor::empty({4, 3}, DType::I32, d), ints, on); }, "matvec i32" + where);
    test::require_throws<detail::NotImplemented>(
        [&] { gemv(Tensor::empty({4, 3}, DType::I32, d), ints, 1.0f, nullptr, 0.0f, false, on); },
        "gemv i32" + where);
    test::require_throws<detail::NotImplemented>(
        [&] { ger(1.0f, Tensor::empty({4}, DType::I32, d), ints, nullptr, on); },
        "ger i32" + where);
}

// The ops return before a GPU finishes. Inputs dropped right after the call, with their memory
// handed to new tensors that are overwritten at once, must not change the result.
void test_lifetimes(Device d) {
    const Execution on = test::execution_on(d);
    const std::string where = " on " + to_string(d);
    // Shapes large enough to keep the GPU busy, the second split on Vulkan.
    const std::int64_t sizes[][2] = {{700, 900}, {4, 60000}};
    for (const auto& size : sizes) {
        const std::int64_t rows = size[0], cols = size[1];
        const auto host_a = values(rows * cols, 7), host_x = values(cols, 8),
                   host_y = values(rows, 9);
        Tensor gemv_result, ger_result;
        {
            const Tensor a = Tensor::from_vector(host_a, {rows, cols}, d);
            const Tensor x = Tensor::from_vector(host_x, {cols}, d);
            const Tensor y = Tensor::from_vector(host_y, {rows}, d);
            gemv_result = gemv(a, x, 0.5f, &y, 2.0f, false, on);
            ger_result = ger(-1.0f, y, x, &a, on);
        }
        std::vector<Tensor> reuse;
        for (int i = 0; i < 3; ++i) {
            reuse.push_back(Tensor::full({rows, cols}, 1e9f, DType::F32, d));
            reuse.push_back(Tensor::full({cols}, -1e9f, DType::F32, d));
            reuse.push_back(Tensor::full({rows}, 1e9f, DType::F32, d));
        }
        require_matches(gemv_result.to_vector<float>(),
                        reference_gemv(host_a, rows, cols, false, host_x, host_y, 0.5, 2.0),
                        "gemv result after its inputs were released" + where);
        require_matches(ger_result.to_vector<float>(), reference_ger(-1.0, host_y, host_x, host_a),
                        "ger result after its inputs were released" + where);
    }
}

// A chain of level-2 ops whose intermediates live only on the GPU and are released as soon as the
// next op is queued: x <- 0.5/n op(W) x + 0.25 x; W <- W - 0.01 x x^T; v = W x. Checked against the
// same chain on the CPU. On Vulkan the stream counters show that the chain itself needs no
// transfer, submit or host wait between its ops; only reading the results does.
void test_chain(Device d) {
    if (d.type == DeviceType::CPU) {
        return;
    }
    const std::int64_t n = 96;
    const int steps = 16;
    // `ops_begin` runs after the inputs are uploaded and before the first op.
    const auto run = [&](Device device, const std::function<void()>& ops_begin) {
        const Execution on = test::execution_on(device);
        Tensor w = make({n, n}, device, 10);
        Tensor x = make({n}, device, 11);
        Tensor v;
        ops_begin();
        for (int step = 0; step < steps; ++step) {
            x = gemv(w, x, 0.5f / n, &x, 0.25f, step % 2 == 1, on);
            w = ger(-0.01f, x, x, &w, on);
            v = matvec(w, x, on);
        }
        return std::vector<Tensor>{w, x, v};
    };
    const auto cpu = run(Device{}, [] {});
    std::vector<Tensor> gpu;
#ifdef MF_LEVEL2_VULKAN
    if (d.type == DeviceType::Vulkan) {
        vk::Stream& stream = vulkan_stream(d);
        vk::Stream::Stats before;
        gpu = run(d, [&] {
            stream.synchronize(); // the uploads are submitted; the chain starts a fresh batch
            before = stream.stats();
        });
        const auto chain = stream.stats();
        for (const auto& t : gpu) {
            (void)t.to_vector<float>();
        }
        const auto read = stream.stats();
        std::cout << "  chain of " << 3 * steps << " ops: " << chain.dispatches - before.dispatches
                  << " dispatches, " << chain.submits - before.submits << " submits, "
                  << chain.waits - before.waits << " waits, " << chain.transfers - before.transfers
                  << " transfers; reading the 3 results: " << read.submits - chain.submits
                  << " submits, " << read.waits - chain.waits << " waits, "
                  << read.transfers - chain.transfers << " transfers\n";
        test::require(chain.dispatches - before.dispatches >= 3 * steps,
                      "chain: every op dispatched on the GPU");
        test::require(chain.transfers == before.transfers && chain.waits == before.waits &&
                          chain.submits == before.submits,
                      "chain: no transfer, host wait or submit between ops");
    }
#endif
    if (gpu.empty()) {
        gpu = run(d, [] {});
    }
    const char* names[] = {"W", "x", "v"};
    for (std::size_t i = 0; i < 3; ++i) {
        const auto want = cpu[i].to_vector<float>();
        const auto got = gpu[i].to_vector<float>();
        double scale = 0;
        for (const float v : want) {
            scale = std::max(scale, static_cast<double>(std::abs(v)));
        }
        for (std::size_t j = 0; j < want.size(); ++j) {
            test::require(std::abs(got[j] - want[j]) <= 1e-4 * scale,
                          std::string("chain ") + names[i] + " on " + to_string(d) + ": entry " +
                              std::to_string(j));
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    return test::run("gpu_level2_test", [&] {
        bool require_cuda = false, require_vulkan = false, require_validation = false;
        for (int i = 1; i < argc; ++i) {
            const std::string option = argv[i];
            if (option == "--require-cuda") {
                require_cuda = true;
            } else if (option == "--require-vulkan") {
                require_vulkan = true;
            } else if (option == "--require-validation") {
                require_validation = true;
            } else {
                throw std::invalid_argument("unknown option: " + option);
            }
        }
#ifdef MF_LEVEL2_VULKAN
        const std::size_t errors_before = vk::validation_errors();
#endif
        bool cuda = false, vulkan = false;
        for (const Device d : list_devices()) {
            if (d.type == DeviceType::Metal) {
                continue; // no level-2 kernels on Metal yet
            }
#ifdef MF_LEVEL2_VULKAN
            if (d.type == DeviceType::Vulkan) {
                std::cout << vulkan_stream(d).device().caps().name << ": Vulkan validation "
                          << (vk::validation_enabled() ? "on" : "off")
                          << ", synchronization validation "
                          << (vk::sync_validation_enabled() ? "on" : "off") << '\n';
                if (require_validation) {
                    test::require(vk::sync_validation_enabled(),
                                  "--require-validation: synchronization validation is off");
                }
            }
#endif
            std::cout << "level 2 on " << to_string(d) << '\n';
            test_gemv(d);
            test_matvec(d);
            test_ger(d);
            test_edges(d);
            test_torch(d);
            test_rejected(d);
            test_lifetimes(d);
            test_chain(d);
            cuda = cuda || d.type == DeviceType::CUDA;
            vulkan = vulkan || d.type == DeviceType::Vulkan;
        }
        test::require(cuda || !require_cuda, "--require-cuda: no CUDA device");
        test::require(vulkan || !(require_vulkan || require_validation),
                      "--require-vulkan/--require-validation: no Vulkan device");
#ifdef MF_LEVEL2_VULKAN
        const std::size_t errors = vk::validation_errors() - errors_before;
        std::cout << "Vulkan validation errors: " << errors << '\n';
        test::require(errors == 0, std::to_string(errors) + " Vulkan validation errors");
#endif
    });
}

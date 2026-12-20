// dot, scal, asum, nrm2 and copy (BLAS level 1) through the public API on every device with kernels
// for them (CPU, CUDA, Vulkan), checked against
//   - a float64 scalar reference written here, independent of every kernel, with the repository's
//     magnitude-relative tolerance (reference/blas.hpp), and
//   - PyTorch's answers for the same inputs (reference/level1_torch.hpp: torch.dot, alpha * x,
//     torch.linalg.vector_norm, Tensor.contiguous).
// Covered: lengths around the Vulkan workgroup (256) and single-pass (2048) limits and up to
// three million elements (the two-pass reduction); contiguous, offset, stepped and broadcast
// (stride 0) vectors; copy of transposed, sliced, broadcast, overlapping, permuted and 9-D views,
// bit for bit; cancellation and wide magnitudes; nrm2 of values whose squares overflow or
// underflow float32; NaN and Inf; empty inputs; rejected arguments; inputs released before the
// result is read while their memory is reused; and a GPU-resident chain with no host transfer or
// wait between its ops (Vulkan stream counters).
//
//   gpu_level1_test [--require-cuda] [--require-vulkan] [--require-validation]
//
// The flags turn a missing device, or Vulkan without synchronization validation, into a failure,
// so a strict run cannot pass by skipping the GPU.
#include "core/dispatcher.hpp" // detail::NotImplemented, also in builds without Vulkan
#include "mensurflow/mensurflow.hpp"
#include "reference/blas.hpp"
#include "reference/level1_torch.hpp"
#include "test_util.hpp"

#ifdef MF_LEVEL1_VULKAN
#include "backends/vulkan/core/device.hpp"
#include "core/registry.hpp"
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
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
constexpr float max_value = std::numeric_limits<float>::max();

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

// Every way a 1-D operand of length n can be laid out in memory.
enum class Kind { Contiguous, Offset, Stepped, Broadcast };
const Kind all_kinds[] = {Kind::Contiguous, Kind::Offset, Kind::Stepped, Kind::Broadcast};

const char* name(Kind kind) {
    switch (kind) {
    case Kind::Contiguous:
        return "contiguous";
    case Kind::Offset:
        return "offset";
    case Kind::Stepped:
        return "stepped";
    case Kind::Broadcast:
        return "broadcast";
    }
    return "?";
}

Tensor vector(std::int64_t n, Kind kind, Device d, int seed) {
    switch (kind) {
    case Kind::Contiguous:
        return make({n}, d, seed);
    case Kind::Offset: // contiguous, starting 5 elements into its storage
        return make({n + 9}, d, seed).slice(0, 5, 5 + n);
    case Kind::Stepped: // every third element, from the second
        return make({3 * n + 1}, d, seed).slice(0, 1, 1 + 3 * n, 3);
    case Kind::Broadcast:
        return make({1}, d, seed).expand({n});
    }
    throw std::logic_error("kind");
}

// ---- reference ------------------------------------------------------------------------------------

double asum_of(const std::vector<float>& x) {
    double sum = 0;
    for (const float v : x) {
        sum += std::abs(static_cast<double>(v));
    }
    return sum;
}

double nrm2_of(const std::vector<float>& x) {
    double sum = 0;
    for (const float v : x) {
        sum += static_cast<double>(v) * v;
    }
    return std::sqrt(sum);
}

// A float32 sum of squares has the error of any float32 sum of positive terms (2e-4 of the sum,
// reference::dot_tolerance), and the square root halves it.
double nrm2_tolerance(double norm) { return 1e-4 * norm + 1e-45; }

void require_near(float got, double want, double tolerance, const std::string& what) {
    bool ok;
    if (std::isnan(want)) {
        ok = std::isnan(got);
    } else if (std::isinf(want)) {
        ok = static_cast<double>(got) == want;
    } else {
        ok = std::abs(static_cast<double>(got) - want) <= tolerance;
    }
    test::require(ok, what + ": got " + std::to_string(got) + ", want " + std::to_string(want) +
                          " (tolerance " + std::to_string(tolerance) + ")");
}

void require_same_bits(const std::vector<float>& got, const std::vector<float>& want,
                       const std::string& what) {
    test::require(got.size() == want.size(), what + ": " + std::to_string(got.size()) +
                                                 " values, want " + std::to_string(want.size()));
    for (std::size_t i = 0; i < got.size(); ++i) {
        test::require(std::memcmp(&got[i], &want[i], sizeof(float)) == 0,
                      what + ": entry " + std::to_string(i) + " is " + std::to_string(got[i]) +
                          ", want " + std::to_string(want[i]));
    }
}

// ---- device bookkeeping ---------------------------------------------------------------------------

#ifdef MF_LEVEL1_VULKAN
vk::Stream& vulkan_stream(Device d) {
    auto& backend = detail::Registry::instance().get(d);
    return static_cast<vk::Stream&>(backend.stream(d.index));
}
#endif

// Runs `call` and, on Vulkan, checks that it recorded GPU work (a dispatch, or a transfer command
// for a contiguous copy): an op that ran on the CPU instead (or nowhere) fails. CUDA has no
// counters; its results are on the device and checked by value.
Tensor on_device(Device d, const std::function<Tensor()>& call, const std::string& what) {
#ifdef MF_LEVEL1_VULKAN
    if (d.type == DeviceType::Vulkan) {
        const auto before = vulkan_stream(d).stats();
        Tensor result = call();
        const auto after = vulkan_stream(d).stats();
        test::require(after.dispatches + after.transfers > before.dispatches + before.transfers,
                      what + ": no Vulkan command was recorded");
        test::require(result.device() == d, what + ": result on the wrong device");
        return result;
    }
#endif
    Tensor result = call();
    test::require(result.device() == d, what + ": result on the wrong device");
    return result;
}

float scalar_on(Device d, const std::function<Tensor()>& call, const std::string& what) {
    const Tensor result = on_device(d, call, what);
    test::require(result.dim() == 0 && result.dtype() == DType::F32, what + ": a 0-d f32 result");
    return result.item<float>();
}

// ---- cases ----------------------------------------------------------------------------------------

// Lengths: one element, workgroup tails (Vulkan workgroups are 256 threads), the single-pass limit
// of the Vulkan reductions (2048) and either side of it, and the two-pass path with few and with
// many elements per thread.
const std::int64_t lengths[] = {1, 2, 3, 255, 256, 257, 2047, 2048, 2049, 65537, 1048579, 3000001};

void test_reductions(Device d) {
    const Execution on = test::execution_on(d);
    int variant = 0;
    for (const std::int64_t n : lengths) {
        for (const Kind kind : all_kinds) {
            ++variant;
            const Kind other = all_kinds[variant % 4];
            const Tensor x = vector(n, kind, d, variant);
            const Tensor y = vector(n, other, d, variant + 1);
            const auto hx = x.to_vector<float>(), hy = y.to_vector<float>();
            const std::string what = std::to_string(n) + " " + name(kind) + " on " + to_string(d);

            const auto want_dot = reference::dot(hx.data(), hy.data(), n);
            require_near(scalar_on(
                             d, [&] { return dot(x, y, on); }, "dot " + what),
                         want_dot.value, reference::dot_tolerance(want_dot),
                         "dot " + what + " with " + name(other));
            const double sum = asum_of(hx);
            require_near(scalar_on(
                             d, [&] { return asum(x, on); }, "asum " + what),
                         sum, reference::dot_tolerance({sum, sum}), "asum " + what);
            const double norm = nrm2_of(hx);
            require_near(scalar_on(
                             d, [&] { return nrm2(x, on); }, "nrm2 " + what),
                         norm, nrm2_tolerance(norm), "nrm2 " + what);
        }
    }
}

void test_scal(Device d) {
    const Execution on = test::execution_on(d);
    const float alphas[] = {1.5f, -0.75f, 0.0f, 2.0f};
    int variant = 0;
    for (const std::int64_t n : lengths) {
        for (const Kind kind : all_kinds) {
            ++variant;
            const float alpha = alphas[variant % 4];
            const Tensor x = vector(n, kind, d, variant);
            const std::string what = "scal " + std::to_string(n) + " " + name(kind) +
                                     " alpha=" + std::to_string(alpha) + " on " + to_string(d);
            const Tensor got = on_device(d, [&] { return scal(alpha, x, on); }, what);
            test::require(got.shape() == Shape{n} && got.is_contiguous(), what + ": shape");
            // Multiples of 1/8 times these alphas are exact in float32, so every device agrees.
            const auto hx = x.to_vector<float>();
            const auto g = got.to_vector<float>();
            for (std::size_t i = 0; i < g.size(); ++i) {
                test::require(g[i] == alpha * hx[i], what + ": entry " + std::to_string(i));
            }
        }
    }
}

// Views to copy: every layout a kernel may be handed. Each is made from a host buffer with
// -0.0 and NaNs with distinct payloads, so a copy that goes through float arithmetic or
// canonicalizes NaNs fails the bitwise check.
std::vector<float> copy_values(std::int64_t n, int seed) {
    std::vector<float> v = values(n, seed);
    for (std::size_t i = 0; i < v.size(); i += 7) {
        std::uint32_t bits = 0x7fc00000u | static_cast<std::uint32_t>(i % 1000 + 1); // a NaN
        if (i % 14 == 0) {
            bits = 0x80000000u; // -0.0
        }
        std::memcpy(&v[i], &bits, sizeof(float));
    }
    return v;
}

void test_copy(Device d) {
    const Execution on = test::execution_on(d);
    const auto base = [&](const Shape& shape, int seed) {
        return Tensor::from_vector(copy_values(numel(shape), seed), shape, d);
    };

    struct View {
        const char* what;
        Tensor t;
    };

    const std::vector<View> views = {
        {"0-d", base({}, 1)},
        {"contiguous 1-D", base({1000}, 2)},
        {"offset 1-D", base({1000}, 3).slice(0, 7, 993)},
        {"stepped 1-D", base({3001}, 4).slice(0, 1, 3001, 3)},
        {"broadcast 1-D", base({1}, 5).expand({777})},
        {"contiguous 3-D", base({4, 5, 6}, 6)},
        {"offset rows", base({9, 40}, 7).slice(0, 2, 8)},
        {"transposed", base({37, 53}, 8).transpose(0, 1)},
        {"large transposed", base({1500, 1700}, 9).transpose(0, 1)},
        {"sliced 2-D", base({21, 32}, 10).slice(0, 1, 21, 2).slice(1, 2, 32, 3)},
        {"broadcast rows", base({1, 300}, 11).expand({70, 300})},
        {"broadcast cols", base({70, 1}, 12).expand({70, 300})},
        {"overlapping", base({100}, 13).as_strided({60, 41}, {1, 1})},
        {"permuted 3-D", base({4, 6, 5}, 14).permute({2, 0, 1})},
        {"permuted sliced 4-D",
         base({6, 5, 8, 7}, 15).permute({3, 1, 0, 2}).slice(0, 1, 7, 2).slice(3, 0, 8, 3)},
        // Nine dimensions that cannot merge (every one reversed): more than the Vulkan shader's 8.
        {"9-D", base({2, 3, 2, 3, 2, 2, 3, 2, 2}, 16).permute({8, 7, 6, 5, 4, 3, 2, 1, 0})},
        {"empty", base({0, 3}, 17)},
    };
    for (const auto& v : views) {
        const std::string what = std::string("copy ") + v.what + " on " + to_string(d);
        const Tensor got =
            v.t.numel() == 0 ? copy(v.t, on) : on_device(d, [&] { return copy(v.t, on); }, what);
        test::require(got.shape() == v.t.shape() && got.is_contiguous() &&
                          got.device() == v.t.device(),
                      what + ": shape, layout or device");
        require_same_bits(got.to_vector<float>(), v.t.to_vector<float>(), what);
    }
}

// Cancellation and values from 1e-15 to 1e15: the result is checked against the float64 sum with a
// tolerance relative to the sum of magnitudes, which is all a float32 reduction can promise.
void test_magnitudes(Device d) {
    const Execution on = test::execution_on(d);
    const std::string where = " on " + to_string(d);
    for (const std::int64_t n : {257, 100003}) {
        // Cancellation: +-2^20 pairs around small values; the float64 sum is the small values.
        std::vector<float> cancel = values(n, 3);
        for (std::size_t i = 0; i + 1 < cancel.size(); i += 2) {
            cancel[i] += 1048576.0f;
            cancel[i + 1] -= 1048576.0f;
        }
        // Wide magnitudes: 10^-15 .. 10^15.
        std::vector<float> wide = values(n, 4);
        for (std::size_t i = 0; i < wide.size(); ++i) {
            wide[i] *= std::pow(10.0f, static_cast<float>(static_cast<int>(i % 31) - 15));
        }
        const auto ones = std::vector<float>(static_cast<std::size_t>(n), 1.0f);
        const Tensor tones = Tensor::from_vector(ones, {n}, d);
        for (const auto* host : {&cancel, &wide}) {
            const std::string what =
                (host == &cancel ? " cancellation n=" : " wide magnitudes n=") + std::to_string(n) +
                where;
            const Tensor x = Tensor::from_vector(*host, {n}, d);
            const auto want_dot = reference::dot(host->data(), ones.data(), n);
            require_near(dot(x, tones, on).item<float>(), want_dot.value,
                         reference::dot_tolerance(want_dot), "dot" + what);
            const double sum = asum_of(*host);
            require_near(asum(x, on).item<float>(), sum, reference::dot_tolerance({sum, sum}),
                         "asum" + what);
            const double norm = nrm2_of(*host);
            require_near(nrm2(x, on).item<float>(), norm, nrm2_tolerance(norm), "nrm2" + what);
        }
    }
}

// nrm2 of values whose squares overflow or underflow float32: the scaled sums of squares
// (Vulkan: level1_reduce.comp; CUDA: cuBLAS; CPU: float64) give the true norm.
void test_nrm2_range(Device d) {
    const Execution on = test::execution_on(d);
    const std::string where = " on " + to_string(d);
    const auto check = [&](const std::vector<float>& host, const std::string& what) {
        const Tensor x = Tensor::from_vector(host, {static_cast<std::int64_t>(host.size())}, d);
        const double norm = nrm2_of(host);
        require_near(scalar_on(
                         d, [&] { return nrm2(x, on); }, "nrm2 " + what),
                     norm, nrm2_tolerance(norm), "nrm2 " + what + where);
    };
    check({3e30f, 4e30f}, "3e30, 4e30");
    check({3e-30f, 4e-30f}, "3e-30, 4e-30");
    check({1e30f, 1.0f, 1e-30f}, "big, medium and small");
    check({1e-19f, 2e-19f}, "small and medium both counting");
    check({-0.5f * max_value, 0.5f * max_value}, "half the largest float, twice");
    const auto filled = [](std::int64_t n, float scale, int seed) {
        std::vector<float> v = values(n, seed);
        for (float& x : v) {
            x = (x == 0.0f ? 0.25f : x) * scale;
        }
        return v;
    };
    // Long enough for the two-pass reduction, so partial sums of every kind are combined.
    check(filled(100003, 1e25f, 5), "100003 values around 1e25");
    check(filled(100003, 1e-25f, 6), "100003 values around 1e-25");
    check(filled(2049, 1e36f, 7), "2049 values around 1e36");
    std::vector<float> mixed = filled(100003, 1.0f, 8);
    for (std::size_t i = 0; i < mixed.size(); i += 3) {
        mixed[i] *= i % 2 ? 1e-30f : 1e25f;
    }
    check(mixed, "100003 values of three magnitudes");
    // The true norm exceeds the largest float: +Inf, as for any float32 result out of range.
    const Tensor huge = Tensor::from_vector(std::vector<float>{max_value, max_value}, {2}, d);
    test::require(nrm2(huge, on).item<float>() == inf_value, "nrm2 beyond the float range" + where);
}

// NaN and Inf follow IEEE arithmetic: a NaN reaches the result, an infinity gives +-Inf, and
// Inf * 0 or Inf - Inf gives NaN. Placed near the end of long vectors too, so that the second pass
// of a two-pass reduction carries them.
void test_special(Device d) {
    const Execution on = test::execution_on(d);
    const std::string where = " on " + to_string(d);
    for (const std::int64_t n : {9, 100003}) {
        const auto at = static_cast<std::size_t>(n - 3);
        const std::string len = " n=" + std::to_string(n) + where;
        const auto with = [&](std::vector<std::pair<std::size_t, float>> specials) {
            std::vector<float> v = values(n, 9);
            for (const auto& s : specials) {
                v[s.first] = s.second;
            }
            return Tensor::from_vector(v, {n}, d);
        };
        const Tensor ones = Tensor::ones({n}, DType::F32, d);
        const Tensor nan_x = with({{at, nan_value}});
        const Tensor inf_x = with({{at, inf_value}});
        const Tensor neg_inf_x = with({{at, -inf_value}});
        const Tensor nan_inf_x = with({{at, inf_value}, {1, nan_value}});
        const Tensor both_inf_x = with({{at, inf_value}, {1, -inf_value}});
        test::require(std::isnan(dot(nan_x, ones, on).item<float>()), "dot NaN" + len);
        test::require(dot(inf_x, ones, on).item<float>() == inf_value, "dot Inf" + len);
        test::require(std::isnan(dot(inf_x, Tensor::zeros({n}, DType::F32, d), on).item<float>()),
                      "dot Inf * 0" + len);
        test::require(std::isnan(dot(both_inf_x, ones, on).item<float>()), "dot Inf - Inf" + len);
        test::require(std::isnan(asum(nan_x, on).item<float>()), "asum NaN" + len);
        test::require(asum(neg_inf_x, on).item<float>() == inf_value, "asum -Inf" + len);
        test::require(std::isnan(asum(nan_inf_x, on).item<float>()), "asum NaN and Inf" + len);
        test::require(std::isnan(nrm2(nan_x, on).item<float>()), "nrm2 NaN" + len);
        test::require(nrm2(neg_inf_x, on).item<float>() == inf_value, "nrm2 -Inf" + len);
        test::require(std::isnan(nrm2(nan_inf_x, on).item<float>()), "nrm2 NaN and Inf" + len);
        const auto scaled = scal(-2.0f, nan_inf_x, on).to_vector<float>();
        test::require(std::isnan(scaled[1]) && scaled[at] == -inf_value, "scal NaN and Inf" + len);
        // alpha = 0: IEEE gives NaN for 0 * Inf. BLAS (so cuBLAS) may skip reading x then and give
        // zeros; CUDA is left out of this one, as for gemv's alpha = 0.
        if (d.type != DeviceType::CUDA) {
            const auto zeroed = scal(0.0f, nan_inf_x, on).to_vector<float>();
            test::require(std::isnan(zeroed[1]) && std::isnan(zeroed[at]) && zeroed[0] == 0.0f,
                          "scal alpha=0 of NaN and Inf" + len);
        }
    }
}

// The same inputs as tests/reference/level1_torch.py, against torch's answers.
void test_torch(Device d) {
    namespace t = torch_level1_reference;
    const Execution on = test::execution_on(d);
    const std::string where = " (torch) on " + to_string(d);
    const auto near = [&](float got, float want, const char* what) {
        test::require(test::close_f32(got, want, 1e-5f), std::string(what) + where + ": got " +
                                                             std::to_string(got) + ", want " +
                                                             std::to_string(want));
    };
    const auto same = [&](const Tensor& got, const std::vector<float>& want, const char* what) {
        test::require(test::matches_f32(got.to_vector<float>(), want, 1e-6f),
                      std::string(what) + where);
    };
    const std::int64_t n = static_cast<std::int64_t>(t::x.size());
    const Tensor x = Tensor::from_vector(t::x, {n}, d), y = Tensor::from_vector(t::y, {n}, d);
    near(dot(x, y, on).item<float>(), t::dot, "dot");
    near(asum(x, on).item<float>(), t::asum, "asum");
    near(nrm2(x, on).item<float>(), t::nrm2, "nrm2");
    same(scal(-0.75f, x, on), t::scal, "scal");

    const Tensor base = Tensor::from_vector(t::base, {61}, d);
    const Tensor base2 = Tensor::from_vector(t::base2, {40}, d);
    const Tensor xs = base.slice(0, 1, 56, 3), ys = base2.slice(0, 3, 40, 2); // [1:56:3], [3:40:2]
    near(dot(xs, ys, on).item<float>(), t::dot_strided, "dot strided");
    near(asum(xs, on).item<float>(), t::asum_strided, "asum strided");
    near(nrm2(xs, on).item<float>(), t::nrm2_strided, "nrm2 strided");
    same(scal(1.5f, xs, on), t::scal_strided, "scal strided");

    std::vector<float> big(t::x), small(t::x);
    for (std::size_t i = 0; i < big.size(); ++i) {
        big[i] *= 1e30f;
        small[i] *= 1e-30f;
    }
    // torch's own float32 norm overflows and underflows here (t::nrm2_big_torch_f32 is Inf,
    // t::nrm2_small_torch_f32 is 0); the answers are torch's float64 norms.
    near(nrm2(Tensor::from_vector(big, {n}, d), on).item<float>(), t::nrm2_big, "nrm2 1e30");
    near(nrm2(Tensor::from_vector(small, {n}, d), on).item<float>(), t::nrm2_small, "nrm2 1e-30");
    near(asum(Tensor::from_vector(big, {n}, d), on).item<float>(), t::asum_big, "asum 1e30");

    std::vector<float> special(9); // the script's values(9)
    for (std::size_t i = 0; i < special.size(); ++i) {
        special[i] = static_cast<float>(((i * 37) % 23) - 11.0) / 4.0f;
    }
    special[2] = inf_value;
    const Tensor inf_x = Tensor::from_vector(special, {9}, d);
    near(asum(inf_x, on).item<float>(), t::asum_inf, "asum Inf");
    near(nrm2(inf_x, on).item<float>(), t::nrm2_inf, "nrm2 Inf");
    near(dot(inf_x, Tensor::zeros({9}, DType::F32, d), on).item<float>(), t::dot_inf_zero,
         "dot Inf * 0");
    special[5] = nan_value;
    const Tensor nan_inf_x = Tensor::from_vector(special, {9}, d);
    near(nrm2(nan_inf_x, on).item<float>(), t::nrm2_nan_inf, "nrm2 NaN and Inf");
    near(asum(nan_inf_x, on).item<float>(), t::asum_nan_inf, "asum NaN and Inf");

    const Tensor matrix = Tensor::from_vector(t::matrix, {5, 7}, d);
    same(copy(matrix.transpose(0, 1), on), t::copy_transposed, "copy transposed");
    const Tensor cube = Tensor::from_vector(t::cube, {4, 6, 5}, d);
    same(copy(cube.permute({2, 0, 1}).slice(1, 1, 4).slice(2, 0, 6, 2), on), t::copy_permuted,
         "copy permuted and sliced");
}

void test_empty(Device d) {
    const Execution on = test::execution_on(d);
    const std::string where = " on " + to_string(d);
    const Tensor none = Tensor::empty({0}, DType::F32, d);
    for (const Tensor& r : {dot(none, none, on), asum(none, on), nrm2(none, on)}) {
        test::require(r.dim() == 0 && r.device() == d && r.item<float>() == 0.0f,
                      "empty reductions give a 0-d zero" + where);
    }
    const Tensor stepped = make({10}, d, 1).slice(0, 4, 4, 2); // empty, with a stride
    test::require(asum(stepped, on).item<float>() == 0.0f, "empty stepped asum" + where);
    test::require(scal(2.0f, none, on).shape() == Shape{0}, "empty scal" + where);
    test::require(copy(Tensor::empty({3, 0, 2}, DType::F32, d), on).shape() == (Shape{3, 0, 2}),
                  "empty copy" + where);
}

void test_rejected(Device d) {
    using E = std::invalid_argument;
    const Execution on = test::execution_on(d);
    const std::string where = " on " + to_string(d);
    const Tensor v3 = make({3}, d, 1), v4 = make({4}, d, 2), m = make({2, 2}, d, 3);
    test::require_throws<E>([&] { dot(v3, v4, on); }, "dot lengths" + where);
    test::require_throws<E>([&] { dot(m, m, on); }, "dot 2-D" + where);
    test::require_throws<E>([&] { dot(Tensor{}, v3, on); }, "dot undefined" + where);
    test::require_throws<E>([&] { scal(2.0f, m, on); }, "scal 2-D" + where);
    test::require_throws<E>([&] { asum(m, on); }, "asum 2-D" + where);
    test::require_throws<E>([&] { nrm2(Tensor{}, on); }, "nrm2 undefined" + where);
    test::require_throws<E>([&] { copy(Tensor{}, on); }, "copy undefined" + where);
    const Tensor ints = Tensor::empty({3}, DType::I32, d);
    test::require_throws<E>([&] { dot(v3, ints, on); }, "dot mixed dtypes" + where);
    if (d.type != DeviceType::CPU) {
        const Tensor host = make({3}, Device{}, 4);
        test::require_throws<E>([&] { dot(v3, host, on); }, "dot mixed devices" + where);
    }
    // Only float32 has kernels: another dtype is NotImplemented, never a silent fallback.
    using N = detail::NotImplemented;
    test::require_throws<N>([&] { dot(ints, ints, on); }, "dot i32" + where);
    test::require_throws<N>([&] { scal(2.0f, ints, on); }, "scal i32" + where);
    test::require_throws<N>([&] { asum(ints, on); }, "asum i32" + where);
    test::require_throws<N>([&] { nrm2(ints, on); }, "nrm2 i32" + where);
    test::require_throws<N>([&] { copy(ints, on); }, "copy i32" + where);
}

// The ops return before a GPU finishes. Inputs dropped right after the call, with their memory
// handed to new tensors that are overwritten at once, must not change the results.
void test_lifetimes(Device d) {
    const Execution on = test::execution_on(d);
    const std::string where = " on " + to_string(d);
    for (const std::int64_t n : {2000, 3000001}) { // one pass and two passes on Vulkan
        const auto hx = values(n, 11), hy = values(n, 12);
        Tensor d_r, a_r, n_r, s_r, c_r;
        {
            const Tensor x = Tensor::from_vector(hx, {n}, d);
            const Tensor y = Tensor::from_vector(hy, {n}, d);
            d_r = dot(x, y, on);
            a_r = asum(x, on);
            n_r = nrm2(y, on);
            s_r = scal(-0.5f, x, on);
            c_r = copy(y, on);
        }
        std::vector<Tensor> reuse;
        for (int i = 0; i < 4; ++i) {
            reuse.push_back(Tensor::full({n}, 1e9f, DType::F32, d));
            reuse.push_back(Tensor::full({1}, -1e9f, DType::F32, d));
        }
        const std::string len = " n=" + std::to_string(n) + where;
        const auto want_dot = reference::dot(hx.data(), hy.data(), n);
        require_near(d_r.item<float>(), want_dot.value, reference::dot_tolerance(want_dot),
                     "dot after its inputs were released" + len);
        const double sum = asum_of(hx);
        require_near(a_r.item<float>(), sum, reference::dot_tolerance({sum, sum}),
                     "asum after its input was released" + len);
        require_near(n_r.item<float>(), nrm2_of(hy), nrm2_tolerance(nrm2_of(hy)),
                     "nrm2 after its input was released" + len);
        const auto scaled = s_r.to_vector<float>();
        for (std::size_t i = 0; i < scaled.size(); ++i) {
            test::require(scaled[i] == -0.5f * hx[i], "scal after its input was released" + len);
        }
        require_same_bits(c_r.to_vector<float>(), hy, "copy after its input was released" + len);
    }
}

// A chain of level-1 ops whose intermediates live only on the GPU and are released as soon as the
// next op is queued: v <- copy of every second element of x (a strided gather), v <- 0.5 v, then
// dot, asum and nrm2 of v and a contiguous copy of v (a device-side transfer command). Checked
// against the same chain on the CPU. On Vulkan the stream counters show that the chain itself needs
// no submit or host wait, and no transfer beyond its contiguous copies; only reading the results
// does.
void test_chain(Device d) {
    if (d.type == DeviceType::CPU) {
        return;
    }
    const std::int64_t n = 50000;
    const int steps = 12;
    // Positive values, so the reductions have no cancellation and agree with the CPU's to a
    // relative tolerance; every scal is exact (multiples of 1/8 times 0.5, 0.625 or 0.75).
    const auto positive = [](std::int64_t count, int seed) {
        std::vector<float> v = values(count, seed);
        for (float& x : v) {
            x += 2.0f;
        }
        return v;
    };
    const auto run = [&](Device device, const std::function<void()>& ops_begin) {
        const Execution on = test::execution_on(device);
        const Tensor x = Tensor::from_vector(positive(2 * n, 13), {2 * n}, device);
        const Tensor w = Tensor::from_vector(positive(n, 14), {n}, device);
        ops_begin();
        std::vector<Tensor> results;
        Tensor v;
        for (int step = 0; step < steps; ++step) {
            v = copy(step == 0 ? x.slice(0, 0, 2 * n, 2) : v, on);
            v = scal(0.5f + 0.125f * (step % 3), v, on);
            results.push_back(dot(v, w, on));
            results.push_back(asum(v, on));
            results.push_back(nrm2(v, on));
        }
        results.push_back(v);
        return results;
    };
    const auto cpu = run(Device{}, [] {});
    std::vector<Tensor> gpu;
#ifdef MF_LEVEL1_VULKAN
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
        std::cout << "  chain of " << 5 * steps << " ops: " << chain.dispatches - before.dispatches
                  << " dispatches, " << chain.submits - before.submits << " submits, "
                  << chain.waits - before.waits << " waits, " << chain.transfers - before.transfers
                  << " transfers; reading the " << gpu.size()
                  << " results: " << read.submits - chain.submits << " submits, "
                  << read.waits - chain.waits << " waits, " << read.transfers - chain.transfers
                  << " transfers; the batch had " << read.levels - before.levels
                  << " dependency levels and " << read.barriers - before.barriers << " barriers ("
                  << read.barriers_saved - before.barriers_saved << " saved)\n";
        // Per step: a strided copy (step 0) or a contiguous one (a transfer command), scal, and
        // three reductions of 50000 elements (two dispatches each).
        test::require(chain.dispatches - before.dispatches >= 7 * steps,
                      "chain: every op dispatched on the GPU");
        test::require(chain.transfers - before.transfers == steps - 1,
                      "chain: no transfer beyond the contiguous device-side copies");
        test::require(chain.waits == before.waits && chain.submits == before.submits,
                      "chain: no host wait or submit between ops");
    }
#endif
    if (gpu.empty()) {
        gpu = run(d, [] {});
    }
    for (std::size_t i = 0; i < cpu.size(); ++i) {
        const auto want = cpu[i].to_vector<float>();
        const auto got = gpu[i].to_vector<float>();
        test::require(test::matches_f32(got, want, 1e-4f),
                      "chain result " + std::to_string(i) + " on " + to_string(d));
    }
}

} // namespace

int main(int argc, char** argv) {
    return test::run("gpu_level1_test", [&] {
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
#ifdef MF_LEVEL1_VULKAN
        const std::size_t errors_before = vk::validation_errors();
#endif
        bool cuda = false, vulkan = false;
        for (const Device d : list_devices()) {
            if (d.type == DeviceType::Metal) {
                continue; // Metal has dot only so far (dot_test covers it)
            }
#ifdef MF_LEVEL1_VULKAN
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
            std::cout << "level 1 on " << to_string(d) << '\n';
            test_reductions(d);
            test_scal(d);
            test_copy(d);
            test_magnitudes(d);
            test_nrm2_range(d);
            test_special(d);
            test_torch(d);
            test_empty(d);
            test_rejected(d);
            test_lifetimes(d);
            test_chain(d);
            cuda = cuda || d.type == DeviceType::CUDA;
            vulkan = vulkan || d.type == DeviceType::Vulkan;
        }
        test::require(cuda || !require_cuda, "--require-cuda: no CUDA device");
        test::require(vulkan || !(require_vulkan || require_validation),
                      "--require-vulkan/--require-validation: no Vulkan device");
#ifdef MF_LEVEL1_VULKAN
        const std::size_t errors = vk::validation_errors() - errors_before;
        std::cout << "Vulkan validation errors: " << errors << '\n';
        test::require(errors == 0, std::to_string(errors) + " Vulkan validation errors");
#endif
    });
}

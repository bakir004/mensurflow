// matmul on Vulkan: C = A B for row-major f32 matrices, with the tiled shader shaders/matmul.comp.
//
// The tile shape (bm x bn per workgroup, bk deep, tm x tn per thread) is a specialization constant
// of the shader, so every shape is a separate pipeline compiled on first use, and the auto-tuner
// can search the shapes like those of the Metal and CPU matmuls.
#include "backends/vulkan/kernel.hpp"
#include "backends/vulkan/ops/ops.hpp"
#include "backends/matrix_batch.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>

namespace mensurflow::vk {

namespace {

struct MatmulConfig {
    std::int64_t bm = 64, bn = 64, bk = 16, tm = 4, tn = 4;
};

// Mirrors the push-constant block of matmul.comp.
struct MatmulParams {
    std::uint32_t m, n, k;
    std::uint32_t a_offset, b_offset, c_offset;
};

DeviceCaps limits; // the smallest limits of all devices, set by register_matmul

std::int64_t threads(const MatmulConfig& c) { return (c.bm / c.tm) * (c.bn / c.tn); }

std::int64_t shared_bytes(const MatmulConfig& c) {
    return 4 * (c.bk * (c.bm + 1) + c.bk * c.bn); // matches As and Bs in the shader
}

// Empty when the configuration runs on a device with these limits, else the reason it doesn't.
std::string problem(const MatmulConfig& c, const DeviceCaps& caps) {
    if (c.bm <= 0 || c.bn <= 0 || c.bk <= 0 || c.tm <= 0 || c.tn <= 0) {
        return "tile sizes must be positive";
    }
    if (c.bm % c.tm != 0 || c.bn % c.tn != 0) {
        return "bm must be a multiple of tm and bn of tn";
    }
    const std::int64_t t = threads(c);
    if (t > caps.max_workgroup_invocations || t > caps.max_workgroup_size[0]) {
        return std::to_string(t) + " threads per workgroup is more than the device allows";
    }
    if (shared_bytes(c) > caps.max_shared_memory) {
        return std::to_string(shared_bytes(c)) +
               " bytes of shared memory is more than the device has";
    }
    return {};
}

struct GemmParams {
    std::uint32_t m, n, k, a_offset, b_offset, c_offset;
    std::uint32_t a_row, a_col, b_row, b_col;
    std::uint32_t initial_offset, initial_row, initial_col;
    float alpha, beta;
    std::uint32_t a_batch, b_batch, c_batch, initial_batch;
};

void check_address(const Tensor& t) {
    std::int64_t lo = t.offset(), hi = lo;
    for (int d = 0; d < t.dim(); ++d) {
        const auto extent = (t.size(d) - 1) * t.strides()[d];
        lo += std::min<std::int64_t>(extent, 0);
        hi += std::max<std::int64_t>(extent, 0);
    }
    if (t.numel() != 0) { u32(lo); u32(hi); }
}

void launch_gemm(const Tensor& a, const Tensor& b, const Tensor& initial, const Tensor& c,
                 const detail::OpArgs& args, detail::Stream& stream, const MatmulConfig& config,
                 std::uint32_t batches) {
    for (const Tensor* t : {&a, &b, &c}) {
        check_address(*t);
    }
    if (initial.defined()) {
        check_address(initial);
    }
    // check_address proves every final address fits the shader's 32-bit indexing.
    // A broadcast batch has stride zero and reuses the same device data.
    const auto stride = [](const Tensor& t, int d) {
        return static_cast<std::uint32_t>(t.strides()[d < 0 ? t.dim() + d : d]);
    };
    const auto batch_stride = [&](const Tensor& t) {
        return batches > 1 && t.defined() ? stride(t, 0) : 0u;
    };
    const auto m = a.size(-2), n = b.size(-1), k = a.size(-1);
    const GemmParams p{u32(m), u32(n), u32(k), offset(a), offset(b), offset(c),
        stride(a, -2), stride(a, -1), stride(b, -2), stride(b, -1),
        initial.defined() ? offset(initial) : 0, initial.defined() ? stride(initial, -2) : 0,
        initial.defined() ? stride(initial, -1) : 0, args.alpha,
        initial.defined() ? args.beta : 0.0f, batch_stride(a), batch_stride(b),
        batch_stride(c), batch_stride(initial)};
    Grid grid = groups_2d(m, n, config.bm, config.bn);
    grid.z = batches;
    // Empty K and beta=0 still need valid descriptors, though those bindings are unread.
    launch(stream, shaders::gemm, grid, {in(a.numel() ? a : c), in(b.numel() ? b : c), out(c),
        in(initial.defined() ? initial : c)}, p,
        {u32(threads(config)), u32(config.bm), u32(config.bn), u32(config.bk),
         u32(config.tm), u32(config.tn), batches > 1 ? 1u : 0u});
}

void gemm_kernel(const detail::OpArgs& args, detail::Stream& stream) {
    MatmulConfig config;
    if (args.tuning.size == 5) {
        const auto& v = args.tuning.values;
        config = {v[0], v[1], v[2], v[3], v[4]};
    }
    const auto& caps = device_of(stream).caps();
    if (const auto why = problem(config, caps); !why.empty()) {
        throw std::invalid_argument("Vulkan gemm: " + why);
    }
    const Tensor& result = args.outputs[0];
    if (result.dim() == 3 && result.size(0) > 1 && result.size(0) <= caps.max_group_count[2]) {
        // The API expands all input batch dimensions, so rank-three tensors share one
        // linear batch index even when a matrix or the initial value is broadcast.
        launch_gemm(args.inputs[0], args.inputs[1],
                    args.inputs.size() > 2 ? args.inputs[2] : Tensor{}, result,
                    args, stream, config, u32(result.size(0)));
        return;
    }
    detail::matrix_batches(args, [&](const Tensor& a, const Tensor& b,
                                     const Tensor& initial, const Tensor& c) {
        launch_gemm(a, b, initial, c, args, stream, config, 1);
    });
}

void matmul_kernel(const detail::OpArgs& args, detail::Stream& stream) {
    const Tensor& a = args.inputs[0];
    const Tensor& b = args.inputs[1];
    const Tensor& c = args.outputs[0];

    if (!a.is_contiguous() || !b.is_contiguous() || a.size(1) == 0) {
        gemm_kernel(args, stream);
        return;
    }

    MatmulConfig config;
    if (args.tuning.size ==
        5) { // chosen by the auto-tuner, in the order of matmul_tunable().params
        const auto& v = args.tuning.values;
        config = {v[0], v[1], v[2], v[3], v[4]};
    }
    if (const std::string why = problem(config, device_of(stream).caps()); !why.empty()) {
        throw std::invalid_argument("Vulkan matmul: " + why);
    }

    // The op hands GPU kernels contiguous row-major matrices; every index must fit 32 bits.
    const std::int64_t m = a.size(0), k = a.size(1), n = b.size(1);
    for (const Tensor* t : {&a, &b, &c}) {
        u32(t->offset() + t->numel(), "a matrix's last element");
    }
    const MatmulParams params{u32(m), u32(n), u32(k), offset(a), offset(b), offset(c)};

    launch(stream, shaders::matmul, groups_2d(m, n, config.bm, config.bn), {in(a), in(b), out(c)},
           params,
           {u32(threads(config)), u32(config.bm), u32(config.bn), u32(config.bk), u32(config.tm),
            u32(config.tn)});
}

detail::TuningConfig to_tuning(const MatmulConfig& c) {
    detail::TuningConfig config;
    config.values = {c.bm, c.bn, c.bk, c.tm, c.tn, 0, 0, 0};
    config.size = 5;
    return config;
}

// One region: every tile shape is a point on five ordered axes. Allowed points run on every
// device, use at least 32 threads (fewer leaves most of a SIMD unit idle), at most 64 accumulators
// per thread (more spill out of registers), and a tile at most about twice the matrix.
detail::TunableKernel matmul_tunable() {
    detail::TunableKernel t;
    t.name = "matmul";
    t.version = 1;
    t.key_names = {"m", "n", "k"};
    t.key = [](const detail::OpArgs& args) {
        return std::vector<std::int64_t>{args.inputs[0].size(0), args.inputs[1].size(1),
                                         args.inputs[0].size(1)};
    };
    t.params = {"bm", "bn", "bk", "tm", "tn"};
    t.defaults = [] { return to_tuning(MatmulConfig{}); };
    t.space = [](const detail::OpArgs&) {
        const std::vector<std::int64_t> tiles = {16, 32, 64, 128};
        const std::vector<std::int64_t> micro = {1, 2, 4, 8};
        return std::vector<detail::SearchRegion>{
            {"tiled",
             to_tuning(MatmulConfig{}),
             {{0, tiles}, {1, tiles}, {2, {8, 16, 32}}, {3, micro}, {4, micro}}}};
    };
    t.allowed = [](const detail::OpArgs& args, const detail::TuningConfig& config) {
        const auto& v = config.values;
        const MatmulConfig c{v[0], v[1], v[2], v[3], v[4]};
        if (!problem(c, limits).empty() || threads(c) < 32 || c.tm * c.tn > 64) {
            return false;
        }
        const std::int64_t m = args.inputs[0].size(0), n = args.inputs[1].size(1);
        return c.bm <= std::max<std::int64_t>(2 * m, 16) &&
               c.bn <= std::max<std::int64_t>(2 * n, 16);
    };
    return t;
}

} // namespace

void register_matmul(detail::Dispatcher& dispatcher, const DeviceCaps& device_limits) {
    limits = device_limits;
    const detail::KernelKey key{detail::OpId::Matmul, DeviceType::Vulkan, DType::F32};
    dispatcher.register_kernel(key, matmul_kernel);
    dispatcher.register_kernel({detail::OpId::GemmBatched, DeviceType::Vulkan, DType::F32},
                               gemm_kernel);
    dispatcher.register_tunable(key, matmul_tunable());
}

} // namespace mensurflow::vk

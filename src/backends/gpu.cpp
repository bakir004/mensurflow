// Each GPU op on its device's backend. A backend that is not built, or has no kernel for the op, ends in
// not_implemented.
#include "backends/gpu.hpp"

#include "ops/ops.hpp"
#include "tensor/layout.hpp"
#include "tensor/tensor.hpp"
#if MENSURFLOW_HAS_METAL
#include "backends/metal/backend.hpp"
#endif
#if MENSURFLOW_HAS_VULKAN
#include "backends/vulkan/backend.hpp"
#endif
#include "backends/cuda/backend.hpp"

#include <algorithm>
#include <stdexcept>

namespace mensurflow {

std::string gpu_map_cases() {
    struct Case {
        int code;
        OpKind kind;
        const char* expression;
    };
    static const Case cases[] = {
#define MF_UNARY(code, name, kind, expression) {code, OpKind::kind, #expression},
#define MF_BINARY(code, name, kind, expression) {code, OpKind::kind, #expression},
#include "ops/elementwise/table.def"
    };
    std::string text;
    for (const Case& c : cases) {
        if (c.kind == OpKind::F || c.kind == OpKind::N || c.kind == OpKind::A) {
            text += "    case " + std::to_string(c.code) + ": return " + c.expression + ";\n";
        }
    }
    return text;
}

// The same functions as map.comp's GLSL prelude (see there for why each one is written so).
const char* const gpu_shared_prelude = R"(
#define T float
MF_FN float mf_log10(float x) { return log2(x) * 0.30102999566398120f; }
MF_FN float mf_log1p(float x) {
    const float u = 1.0f + x;
    return u == 1.0f ? x : (isinf(u) ? u : log(u) * x / (u - 1.0f));
}
MF_FN float mf_expm1(float x) {
    if (fabs(x) < 1e-5f) {
        return x + 0.5f * x * x;
    }
    const float u = exp(x);
    return u == 1.0f ? x : (u - 1.0f == -1.0f ? -1.0f : (isinf(u) ? u : (u - 1.0f) * x / log(u)));
}
MF_FN float mf_tanh(float x) { return fabs(x) > 15.0f ? (x > 0.0f ? 1.0f : -1.0f) : tanh(x); }
MF_FN float mf_erf(float x) {
    const float ax = fabs(x);
    if (ax < 0.5f) {
        const float x2 = x * x;
        return x * (1.1283791670955126f + x2 * (-0.37612638903183754f + x2 * (0.11283791670955126f +
                    x2 * (-0.026866170645131252f + x2 * 0.005223977625442188f))));
    }
    const float t = 1.0f / (1.0f + 0.3275911f * ax);
    const float y = 1.0f - (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t +
                            0.254829592f) * t * exp(-ax * ax);
    return x < 0.0f ? -y : y;
}
MF_FN float mf_sigmoid(float x) {
    if (x >= 0.0f) {
        return 1.0f / (1.0f + exp(-x));
    }
    const float z = exp(x);
    return z / (1.0f + z);
}
MF_FN float mf_pow(float x, float y) {
    if (y == 0.0f) {
        return 1.0f;
    }
    if (x == 0.0f) {
        return y < 0.0f ? INFINITY : 0.0f;
    }
    if (x < 0.0f) {
        if (y != floor(y)) {
            return NAN;
        }
        const float r = pow(-x, y);
        return fmod(y, 2.0f) != 0.0f ? -r : r;
    }
    return pow(x, y);
}
MF_FN float mf_atan2(float y, float x) { return (x == 0.0f && y == 0.0f) ? 0.0f : atan2(y, x); }
MF_FN float mf_div(float x, float y) { return x / y; }
MF_FN float mf_finite_or_zero(float x) { return (isinf(x) || isnan(x)) ? 0.0f : x; }
MF_FN float mf_maximum(float x, float y) { return (isnan(x) || isnan(y)) ? x + y : fmax(x, y); }
MF_FN float mf_minimum(float x, float y) { return (isnan(x) || isnan(y)) ? x + y : fmin(x, y); }
MF_FN float mf_fmod(float x, float y) { return fmod(x, y); }
MF_FN float mf_remainder(float x, float y) {
    const float r = fmod(x, y);
    return (r != 0.0f && ((r < 0.0f) != (y < 0.0f))) ? r + y : r;
}
MF_FN float mf_floor_div(float x, float y) { return floor(x / y); }
MF_FN float mf_abs(float x) { return fabs(x); }
MF_FN float mf_sqrt(float x) { return sqrt(x); }
MF_FN float mf_exp(float x) { return exp(x); }
MF_FN float mf_log(float x) { return log(x); }
MF_FN float mf_log2(float x) { return log2(x); }
MF_FN float mf_sin(float x) { return sin(x); }
MF_FN float mf_cos(float x) { return cos(x); }
MF_FN float mf_tan(float x) { return tan(x); }
MF_FN float mf_asin(float x) { return asin(x); }
MF_FN float mf_acos(float x) { return acos(x); }
MF_FN float mf_atan(float x) { return atan(x); }
MF_FN float mf_sinh(float x) { return sinh(x); }
MF_FN float mf_cosh(float x) { return cosh(x); }
MF_FN float mf_asinh(float x) { return asinh(x); }
MF_FN float mf_acosh(float x) { return acosh(x); }
MF_FN float mf_atanh(float x) { return atanh(x); }
MF_FN float mf_floor(float x) { return floor(x); }
MF_FN float mf_ceil(float x) { return ceil(x); }
MF_FN float mf_trunc(float x) { return trunc(x); }
MF_FN float mf_rint(float x) { return rint(x); }

struct Params {
    unsigned int n, rank, o_off, x_off, y_off;
    float a, b;
    unsigned int shape[6], o_str[6], x_str[6], y_str[6];
};
)";

GpuLaunch map_launch(const Kernel& how) { return {uint32_t(how.block ? how.block : 256), uint32_t(how.items ? how.items : 1)}; }

GpuLaunch reduce_launch(const Kernel& how) {
    return {uint32_t(how.block ? how.block : 256), uint32_t(how.items ? how.items : 16)};
}

uint32_t map_groups(uint32_t n, GpuLaunch launch, uint32_t most) {
    const uint64_t per_group = uint64_t(launch.block) * launch.items;
    return uint32_t(std::clamp<uint64_t>((uint64_t(n) + per_group - 1) / per_group, 1, most));
}

void block_too_large(const char* op, uint32_t block, uint64_t most, Device device) {
    throw std::invalid_argument("mensurflow: " + std::string(op) + ": block = " + std::to_string(block) + " is more than " +
                                name(device) + " runs in one workgroup (" + std::to_string(most) + ")");
}

void gpu_unary(UnaryOp op, const Tensor& out, const Tensor& x, float a, float b, const Kernel& how) {
    const Device device = how.device;
    const GpuLaunch launch = map_launch(how);
    switch (device.kind) {
#if MENSURFLOW_HAS_METAL
    case DeviceKind::metal:
        return metal_unary(op, out, x, a, b, launch, device);
#endif
#if MENSURFLOW_HAS_VULKAN
    case DeviceKind::vulkan:
        return vulkan_unary(op, out, x, a, b, launch, device);
#endif
    case DeviceKind::cuda:
        return cuda_unary(op, out, x, a, b, launch, device);
    default:
        break;
    }
    not_implemented(name_of(op), device);
}

void gpu_binary(BinaryOp op, const Tensor& out, const Tensor& x, const Tensor& y, float a, float b, const Kernel& how) {
    const Device device = how.device;
    const GpuLaunch launch = map_launch(how);
    switch (device.kind) {
#if MENSURFLOW_HAS_METAL
    case DeviceKind::metal:
        return metal_binary(op, out, x, y, a, b, launch, device);
#endif
#if MENSURFLOW_HAS_VULKAN
    case DeviceKind::vulkan:
        return vulkan_binary(op, out, x, y, a, b, launch, device);
#endif
    case DeviceKind::cuda:
        return cuda_binary(op, out, x, y, a, b, launch, device);
    default:
        break;
    }
    not_implemented(name_of(op), device);
}

// ---- reductions ----

const char* const gpu_reduce_struct = R"(
struct ReduceParams {
    unsigned int outputs, rank, x_off, n, stride, per_group, groups_per_out, mode;
    float scale;
    unsigned int shape[6], x_str[6];
};
)";

// op: 0 sum, 1 prod, 2 max, 3 min, 4 sum of squares (ReduceOp). NaN wins in max and min.
const char* const gpu_reduce_body = R"(
    const float identity = OP == 1 ? 1.0f : OP == 2 ? -INFINITY : OP == 3 ? INFINITY : 0.0f;
#define MF_COMBINE(a, b) (OP == 1 ? (a) * (b) \
        : OP == 2 ? (isnan(a) ? (a) : (isnan(b) || (b) > (a)) ? (b) : (a)) \
        : OP == 3 ? (isnan(a) ? (a) : (isnan(b) || (b) < (a)) ? (b) : (a)) : (a) + (b))
#define MF_BASE(o, base) { base = p.x_off; unsigned int rest = o; \
        for (int d = int(p.rank) - 1; d >= 0; --d) { base += (rest % p.shape[d]) * p.x_str[d]; rest /= p.shape[d]; } }
    if (p.mode == 0u) { // one thread per output
        for (unsigned int o = gid; o < p.outputs; o += nthreads) {
            unsigned int at;
            MF_BASE(o, at)
            float acc = identity;
            for (unsigned int j = 0u; j < p.n; ++j, at += p.stride) {
                const float v = x_[at];
                acc = MF_COMBINE(acc, OP == 4 ? v * v : v);
            }
            out_[o] = acc * p.scale;
        }
        return;
    }
    const unsigned int total = p.outputs * p.groups_per_out;
    for (unsigned int g = wg; g < total; g += groups) { // one workgroup per output (or piece of one)
        const unsigned int o = g / p.groups_per_out, piece = g % p.groups_per_out;
        unsigned int base;
        MF_BASE(o, base)
        const unsigned int first = piece * p.per_group;
        const unsigned int last = min(p.n, first + p.per_group);
        float acc = identity;
        for (unsigned int j = first + lid; j < last; j += block) {
            const float v = x_[base + j * p.stride];
            acc = MF_COMBINE(acc, OP == 4 ? v * v : v);
        }
        partial[lid] = acc;
        BARRIER;
        for (unsigned int s = block / 2u; s > 0u; s /= 2u) {
            if (lid < s) {
                partial[lid] = MF_COMBINE(partial[lid], partial[lid + s]);
            }
            BARRIER;
        }
        if (lid == 0u) {
            out_[g] = partial[0] * p.scale;
        }
        BARRIER;
    }
)";

static void launch_reduce(ReduceOp op, const Tensor& out, const Tensor& x, const GpuReduceParams& p, GpuLaunch launch,
                          Device device) {
    switch (device.kind) {
#if MENSURFLOW_HAS_METAL
    case DeviceKind::metal:
        return metal_reduce(int(op), out, x, p, launch, device);
#endif
#if MENSURFLOW_HAS_VULKAN
    case DeviceKind::vulkan:
        return vulkan_reduce(int(op), out, x, p, launch, device);
#endif
    case DeviceKind::cuda:
        return cuda_reduce(int(op), out, x, p, launch, device);
    default:
        break;
    }
    not_implemented(name_of(op), device);
}

void gpu_reduce(ReduceOp op, const Tensor& out, const Tensor& x, const std::vector<int>& axes, float scale, const Kernel& how) {
    const Device device = how.device;
    const GpuLaunch launch = reduce_launch(how);
    int64_t n = 0, stride = 0;
    if (!reduced_run(x, axes, n, stride)) {
        throw std::logic_error("mensurflow: gpu_reduce: the reduced axes are not one run");
    }
    const Tensor kept = kept_view(x, axes);
    Tensor flat_out = out;
    flat_out.shape = kept.shape;
    flat_out.strides = contiguous_strides(kept.shape);
    GpuReduceParams p = gpu_reduce_params(name_of(op), map_loop(flat_out, {&kept}), n, stride, scale);
    if (p.outputs == 0) {
        return;
    }
    if (n <= 64) {
        p.mode = 0; // short runs: a workgroup per output would leave most of it idle
        return launch_reduce(op, out, x, p, launch, device);
    }
    // Aim for about 1024 workgroups: few outputs over long runs are cut into pieces of at least block · items
    // elements (4096 by default), so each thread adds up `items` of them before the workgroup combines.
    const int64_t piece = int64_t(launch.block) * launch.items;
    const int64_t pieces = p.outputs >= 512 ? 1 : std::clamp<int64_t>(1024 / p.outputs, 1, (n + piece - 1) / piece);
    if (pieces == 1) {
        return launch_reduce(op, out, x, p, launch, device);
    }
    Tensor partial = device_empty({int64_t(p.outputs) * pieces}, device);
    p.groups_per_out = uint32_t(pieces);
    p.per_group = uint32_t((n + pieces - 1) / pieces);
    p.scale = 1;
    launch_reduce(op, partial, x, p, launch, device);
    GpuReduceParams q = {};
    q.outputs = p.outputs;
    q.rank = 1;
    q.n = uint32_t(pieces);
    q.stride = 1;
    q.per_group = uint32_t(pieces);
    q.groups_per_out = 1;
    q.mode = pieces <= 64 ? 0 : 1;
    q.scale = scale;
    q.shape[0] = p.outputs;
    q.x_str[0] = uint32_t(pieces);
    launch_reduce(op == ReduceOp::sum_squares ? ReduceOp::sum : op, out, partial, q, launch, device); // squares are summed once
}

} // namespace mensurflow

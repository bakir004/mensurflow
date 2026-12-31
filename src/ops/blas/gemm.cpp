#include "blas.hpp"

#include "backends/cpu/backend.hpp"
#include "backends/cuda/backend.hpp"
#if MENSURFLOW_HAS_METAL
#include "backends/metal/backend.hpp"
#endif
#if MENSURFLOW_HAS_VULKAN
#include "backends/vulkan/backend.hpp"
#endif
#include "tensor/tensor.hpp"

#include <array>
#include <cstdio>
#include <string>

namespace mensurflow {

// Ranks, matching k, C's shape, and beta without C.
static void check_shapes(const char* op, const Tensor& a, const Tensor& b, const Tensor* c,
                              const GemmParams& what) {
    require_rank(op, "A", a, 2);
    require_rank(op, "B", b, 2);

    // op(A) is [m, k] and op(B) is [k, n].
    const int64_t m = what.trans_a ? a.shape[1] : a.shape[0];
    const int64_t k = what.trans_a ? a.shape[0] : a.shape[1];
    const int64_t k_of_b = what.trans_b ? b.shape[1] : b.shape[0];
    const int64_t n = what.trans_b ? b.shape[0] : b.shape[1];
    if (k != k_of_b) {
        blas_error(op, "inner sizes differ: op(A) is [" + std::to_string(m) + ", " + std::to_string(k) +
                           "] and op(B) is [" + std::to_string(k_of_b) + ", " + std::to_string(n) + "] (A " +
                           shape_text(a.shape) + (what.trans_a ? " transposed" : "") + ", B " + shape_text(b.shape) +
                           (what.trans_b ? " transposed" : "") + ")");
    }

    if (c) {
        if (!c->storage) {
            blas_error(op, "C is an empty tensor (default-constructed, never assigned)");
        }
        const bool full = c->shape == Shape{m, n};
        const bool row = c->shape == Shape{n};
        if (!full && !row) {
            blas_error(op, "C must be [" + std::to_string(m) + ", " + std::to_string(n) + "] or [" +
                               std::to_string(n) + "] (one row added to every row), but has shape " +
                               shape_text(c->shape));
        }
    } else if (what.beta != 0) {
        char beta[32];
        std::snprintf(beta, sizeof(beta), "%g", double(what.beta));
        blas_error(op, std::string("beta = ") + beta + " but there is no C to scale; pass C or set beta = 0");
    }
}

// The kernel parameters, with the values the call set and the values each may take.
static std::array<KernelParameter, 7> gemm_parameters(const GemmKernel& how) {
    static const std::vector<int> threads = range_values(1, cpu_threads()), toggle = {int(Toggle::off), int(Toggle::on)},
                                  tile = size_values(8, 512), depth = size_values(4, 512), micro = size_values(1, 16);
    const GemmTiles& t = how.tiles;
    return {{
        {"threads", how.threads, &threads, on_cpu, "cpu"},
        {"simd", int(how.simd), &toggle, on_cpu, "cpu"},
        {"bm", t.bm, &tile, on_vulkan, "vulkan"},
        {"bn", t.bn, &tile, on_vulkan, "vulkan"},
        {"bk", t.bk, &depth, on_vulkan, "vulkan"},
        {"tm", t.tm, &micro, on_vulkan, "vulkan"},
        {"tn", t.tn, &micro, on_vulkan, "vulkan"},
    }};
}

static void set_parameter(GemmKernel& how, const std::string& name, int value) {
    GemmTiles& t = how.tiles;
    if (name == "threads") {
        how.threads = value;
    } else if (name == "simd") {
        how.simd = Toggle(value);
    } else if (name == "bm") {
        t.bm = value;
    } else if (name == "bn") {
        t.bn = value;
    } else if (name == "bk") {
        t.bk = value;
    } else if (name == "tm") {
        t.tm = value;
    } else if (name == "tn") {
        t.tn = value;
    }
}

// The user parameters: the sizes, the transposes, and C (0: none, or not read because beta = 0; 1: [m, n];
// 2: one [n] row added to every row). gemm and matmul share their entries: the same kernel runs both.
static UserParams gemm_user(int64_t m, int64_t n, int64_t k, const GemmParams& what, int c) {
    return {{"m", m, true},           {"n", n, true}, {"k", k, true}, {"ta", what.trans_a ? 1 : 0, false},
            {"tb", what.trans_b ? 1 : 0, false}, {"c", c, false}};
}

Device gemm_device(int64_t m, int64_t n, int64_t k, GemmParams what) {
    return tuned_device("gemm", gemm_user(m, n, k, what, what.beta != 0 ? 1 : 0));
}

Device matmul_device(int64_t m, int64_t n, int64_t k) { return gemm_device(m, n, k, {}); }

Tensor gemm_call(const char* op, const Tensor& a, const Tensor& b, const Tensor* c, const GemmParams& what,
                 GemmKernel how) {
    check_shapes(op, a, b, c, what);

    const auto parameters = gemm_parameters(how);
    const Device device = choose_device(op, how.device, {{"a", &a}, {"b", &b}, {"c", c}});
    check_kernel_parameters(op, device, how.autotune, parameters);
    require_inputs_on(op, device, {{"a", &a}, {"b", &b}, {"c", c}});

    // Unset parameters come from the tuning file, searched first if this call tunes. A point is measured by
    // calling gemm itself with that point fixed, on copies of the inputs the tuner moved to the device.
    if (!any_set(parameters)) {
        const int64_t m = what.trans_a ? a.shape[1] : a.shape[0];
        const int64_t k = what.trans_a ? a.shape[0] : a.shape[1];
        const int64_t n = what.trans_b ? b.shape[0] : b.shape[1];
        const int c_kind = !c || what.beta == 0 ? 0 : c->shape.size() == 2 ? 1 : 2;
        const Tunable call = {
            "gemm",
            gemm_user(m, n, k, what, c_kind),
            [](Device d) { return axes_on(d, gemm_parameters({})); },
            [&a, &b, c, &what](Device d) -> Runner {
                const Tensor ad = to(a, d), bd = to(b, d), cd = c ? to(*c, d) : Tensor{};
                const bool has_c = c != nullptr;
                const GemmParams params = what;
                return [ad, bd, cd, has_c, params, d](const KernelValues& values) {
                    GemmKernel point = {.device = d};
                    for (const auto& [name, value] : values) {
                        set_parameter(point, name, value);
                    }
                    gemm(ad, bd, has_c ? &cd : nullptr, params, point);
                    synchronize(d);
                };
            },
        };
        const bool all_devices = how.device.kind == DeviceKind::automatic;
        for (const auto& [name, value] : tuned_values(call, device, wants_tuning(how.autotune, parameters), all_devices)) {
            set_parameter(how, name, value);
        }
    }
    how.device = device; // the backends run on how.device

    switch (device.kind) {
    case DeviceKind::cpu:
        return cpu_gemm(a, b, c, what, how);
    case DeviceKind::metal:
#if MENSURFLOW_HAS_METAL
        return metal_gemm(a, b, c, what, how);
#endif
    case DeviceKind::vulkan:
#if MENSURFLOW_HAS_VULKAN
        return vulkan_gemm(a, b, c, what, how);
#endif
    case DeviceKind::cuda:
        return cuda_gemm(a, b, c, what, how);
    case DeviceKind::automatic: // choose_device never returns auto
        break;
    }
    not_implemented(op, device);
}

Tensor gemm(const Tensor& a, const Tensor& b, const Tensor* c, GemmParams what, GemmKernel how) {
    return gemm_call("gemm", a, b, c, what, how);
}

} // namespace mensurflow

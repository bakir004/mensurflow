// gemm on Vulkan: out = alpha·op(A)·op(B) + beta·C, with our tiled shader (gemm.comp).
#include "backends/gpu.hpp"
#include "backends/vulkan/backend.hpp"
#include "backends/vulkan/context.hpp"
#include "runtime/memory.hpp"
#include "tensor/tensor.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <utility>

namespace mensurflow {

static const uint32_t gemm_spirv[] = {
#include "backends/vulkan/blas/gemm.spv.inc"
};
static const VulkanShader gemm_shader = {"gemm", gemm_spirv, sizeof(gemm_spirv), 4, 17 * sizeof(uint32_t)};

struct GemmPush { // gemm.comp's push constants
    uint32_t m, n, k;
    uint32_t a_off, a_row, a_col;
    uint32_t b_off, b_row, b_col;
    uint32_t c_off, c_row, c_col;
    float alpha, beta;
    uint32_t a_batch, b_batch;
    uint32_t k_split;
};

// The tiles a call runs with: its own, else the defaults. 64 × 64 tiles of 8 × 4 per thread are 128
// threads and 17 KB of shared memory (two copies of each slice), which every Vulkan GPU has. 8 × 4 beat 4 × 4
// by 15–25% from 1024³ up on an M3 Pro; 8 × 8 is 7× slower there (64 accumulators spill out of registers).
static GemmTiles tiles_for(const GemmTiles& set) {
    return {set.bm ? set.bm : 64, set.bn ? set.bn : 64, set.bk ? set.bk : 16, set.tm ? set.tm : 8,
            set.tn ? set.tn : 4};
}

[[noreturn]] static void tile_error(const VulkanContext& ctx, const std::string& why) {
    throw std::invalid_argument("mensurflow: gemm: these tiles do not fit " + ctx.name + ": " + why);
}

// What only this GPU knows: its workgroup and shared-memory limits.
static void check_tiles(const VulkanContext& ctx, const GemmTiles& t) {
    if (t.bk % 4 != 0 || t.bn % 4 != 0) { // the shader loads groups of 4 (every allowed value is)
        tile_error(ctx, "bk and bn must be multiples of 4");
    }
    if (t.bm % t.tm != 0 || t.bn % t.tn != 0) {
        tile_error(ctx, "bm must be a multiple of tm and bn of tn (bm = " + std::to_string(t.bm) + ", tm = " +
                            std::to_string(t.tm) + ", bn = " + std::to_string(t.bn) + ", tn = " + std::to_string(t.tn) + ")");
    }
    const VkPhysicalDeviceLimits& limits = ctx.properties.limits;
    const uint32_t threads = uint32_t((t.bm / t.tm) * (t.bn / t.tn));
    if (threads > limits.maxComputeWorkGroupInvocations || threads > limits.maxComputeWorkGroupSize[0]) {
        tile_error(ctx, "(bm/tm)·(bn/tn) = " + std::to_string(threads) + " threads, at most " +
                            std::to_string(limits.maxComputeWorkGroupInvocations));
    }
    const uint32_t shared = uint32_t(2 * t.bk * (t.bm + 4 + t.bn) * int(sizeof(float))); // two copies
    if (shared > limits.maxComputeSharedMemorySize) {
        tile_error(ctx, "2·bk·(bm + 4 + bn)·4 = " + std::to_string(shared) + " bytes of shared memory, at most " +
                            std::to_string(limits.maxComputeSharedMemorySize));
    }
}

Tensor vulkan_gemm(const Tensor& a, const Tensor& b, const Tensor* c, const GemmParams& what, const GemmKernel& how) {
    const size_t r = a.shape.size(); // 2, or 3 for a batch (vulkan_gemm_batched)
    const int64_t batch = r == 3 ? a.shape[0] : 1;
    const int64_t m = what.trans_a ? a.shape[r - 1] : a.shape[r - 2];
    const int64_t k = what.trans_a ? a.shape[r - 2] : a.shape[r - 1];
    const int64_t n = what.trans_b ? b.shape[r - 2] : b.shape[r - 1];
    VulkanContext& ctx = vulkan_context(how.device.index);
    const GemmTiles t = tiles_for(how.tiles);
    check_tiles(ctx, t);

    // stays on this GPU until something reads it
    Tensor out = device_empty(r == 3 ? Shape{batch, m, n} : Shape{m, n}, how.device);
    if (m == 0 || n == 0 || batch == 0) {
        return out;
    }
    const uint32_t groups_x = uint32_t((n + t.bn - 1) / t.bn), groups_y = uint32_t((m + t.bm - 1) / t.bm);
    if (groups_x > ctx.properties.limits.maxComputeWorkGroupCount[0] ||
        groups_y > ctx.properties.limits.maxComputeWorkGroupCount[1] ||
        uint64_t(batch) > ctx.properties.limits.maxComputeWorkGroupCount[2]) {
        throw std::invalid_argument("mensurflow: gemm: a " + std::to_string(m) + " × " + std::to_string(n) +
                                    " result needs more workgroups than " + ctx.name + " has; use larger bm and bn");
    }

    const bool use_c = c && what.beta != 0; // with beta = 0, C is not read (BLAS: even NaNs do not matter)
    const int64_t k_split = gemm_k_split(int64_t(groups_x) * groups_y * batch, k, t.bk, use_c);
    const int64_t slices = k_split ? (k + k_split - 1) / k_split : 1;
    // With split k the workgroups write their slices' products here, summed into out below.
    const Tensor partial = k_split ? device_empty({batch * slices, m, n}, how.device) : out;
    { // encoding holds the device's lock, which the slices' sum below takes again
        std::lock_guard<std::mutex> guard(ctx.lock);
        const VulkanView va = vulkan_view(ctx, a, "gemm", "A");
        const VulkanView vb = vulkan_view(ctx, b, "gemm", "B");
        const VulkanView vc = use_c ? vulkan_view(ctx, *c, "gemm", "C") : va; // any buffer binds when unread
        const VulkanBuffer& result = vulkan_output(ctx, partial);

        GemmPush push = {};
        push.m = uint32_t(m), push.n = uint32_t(n), push.k = uint32_t(k);
        push.a_off = va.offset, push.b_off = vb.offset, push.c_off = use_c ? vc.offset : 0;
        // op(X)[i][j] is X[j][i] when transposed: swap the strides.
        push.a_row = what.trans_a ? va.strides[r - 1] : va.strides[r - 2];
        push.a_col = what.trans_a ? va.strides[r - 2] : va.strides[r - 1];
        push.b_row = what.trans_b ? vb.strides[r - 1] : vb.strides[r - 2];
        push.b_col = what.trans_b ? vb.strides[r - 2] : vb.strides[r - 1];
        push.a_batch = r == 3 ? va.strides[0] : 0;
        push.b_batch = r == 3 ? vb.strides[0] : 0;
        if (use_c) { // a [n] C is one row, repeated for every row of out
            push.c_row = rank(*c) == 2 ? vc.strides[0] : 0;
            push.c_col = rank(*c) == 2 ? vc.strides[1] : vc.strides[0];
        }
        push.alpha = k_split ? 1.0f : what.alpha;
        push.beta = use_c ? what.beta : 0.0f;
        push.k_split = uint32_t(k_split);

        // vec4 loads where a row of the slice is 4 aligned, contiguous floats: rows contiguous, and the offset,
        // the row stride and the row length all multiples of 4.
        const bool vec_a = push.a_col == 1 && push.a_off % 4 == 0 && push.a_row % 4 == 0 && push.a_batch % 4 == 0 && k % 4 == 0;
        const bool vec_b = push.b_col == 1 && push.b_off % 4 == 0 && push.b_row % 4 == 0 && push.b_batch % 4 == 0 && n % 4 == 0;
        // No tile crosses an edge (with split k, the slices' ends are multiples of bk too).
        const bool aligned = m % t.bm == 0 && n % t.bn == 0 && k % t.bk == 0 && k > 0;
        const std::vector<uint32_t> constants = {uint32_t((t.bm / t.tm) * (t.bn / t.tn)), uint32_t(t.bm), uint32_t(t.bn),
                                                 uint32_t(t.bk), uint32_t(t.tm), uint32_t(t.tn), vec_a, vec_b, aligned};
        const VulkanPipeline& pipeline = vulkan_pipeline(ctx, gemm_shader, constants);
        mark_used(how.device, {&a, &b, &partial, use_c ? c : nullptr});
        vulkan_enqueue(ctx, {&pipeline,
                             {va.buffer, vb.buffer, &result, vc.buffer},
                             1u << 2, // writes out
                             push_bytes(push),
                             {groups_x, groups_y, uint32_t(batch * slices)}});
    }
    if (k_split) {
        gpu_sum_slices(out, partial, slices, what.alpha, how.device);
    }
    return out; // the GPU has not run it yet: reading out on the host waits for it
}

} // namespace mensurflow

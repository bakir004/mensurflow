// BLAS level 2 on Vulkan: matvec and gemv (shaders/gemv.comp) and ger (shaders/ger.comp).
//
// The ops hand these kernels their tensors as they are, so transposed, sliced and broadcast views
// are read in place through strides and offsets: no packing and no trip through the host. Outputs
// are new contiguous tensors. Each call records one dispatch, or two for a split gemv (see
// gemv.comp), into the stream's open batch and returns.
#include "backends/vulkan/kernel.hpp"
#include "backends/vulkan/ops/ops.hpp"

#include <algorithm>
#include <cstdint>

namespace mensurflow::vk {

namespace {

// Every element a view reaches must have a 32-bit index, since the shaders index with uint.
void require_indexable(const Tensor& t) {
    std::int64_t last = t.offset();
    for (int d = 0; d < t.dim(); ++d) {
        last += (t.size(d) - 1) * t.strides()[d];
    }
    if (t.numel() > 0) {
        u32(last, "a view's last element");
    }
}

// A binding must name a real buffer, even one the shader will not read; an empty tensor has none.
const Tensor& bindable(const Tensor& t, const Tensor& fallback) {
    return t.defined() && t.numel() > 0 ? t : fallback;
}

// ---- gemv -----------------------------------------------------------------------------------------

// Mirrors the push-constant block of gemv.comp.
struct GemvParams {
    std::uint32_t m, k;
    std::uint32_t a_offset, a_out, a_red;
    std::uint32_t x_offset, x_stride;
    std::uint32_t y_offset, y_stride;
    std::uint32_t out_offset;
    std::uint32_t k_chunk;
    std::uint32_t unit_x;
    float alpha, beta;
};

// How the threads of a workgroup share the outputs (gemv.comp): `outputs` per workgroup, `lanes`
// threads per output (outputs * lanes = 256), and whether the lanes of one output are neighbouring
// threads (reduce_inner) or the outputs are.
struct GemvLayout {
    std::int64_t outputs;
    std::int64_t lanes;
    bool reduce_inner;
};

constexpr std::int64_t group_threads = 256;
// Threads that keep a desktop GPU's memory system busy (the RX 5700 has 36 compute units, the
// RTX 3060 28 SMs, each running about a thousand threads). Fewer, and the reduction is split.
constexpr std::int64_t busy_threads = 32768;
// A split never leaves a lane fewer products than this per chunk: the second pass would cost more
// than the extra parallelism gains.
constexpr std::int64_t min_products_per_lane = 32;

std::int64_t floor_pow2(std::int64_t v) {
    std::int64_t p = 1;
    while (p * 2 <= v) {
        p *= 2;
    }
    return p;
}

// The rules, measured with GPU timestamps on an RX 5700 over square, tall, wide and single-row
// shapes (docs/benchmarks/vgastan-rx5700-level2-2026-12-20.md):
//   - The lanes of one output walk the operand's contiguous dimension: the reduction when A's
//     rows are contiguous (matvec, gemv), the outputs when its columns are (gemv with transpose).
//   - Reduction-contiguous: about four products per lane (k / 4 lanes, at most 256), so that a
//     long row is shared by many threads and a short one does not idle them.
//   - Output-contiguous: enough lanes that m * lanes approaches busy_threads, at most 32 (at least 8
//     neighbouring outputs per workgroup keep the loads coalesced) and at most k / 4.
//   - Never more outputs per workgroup than there are outputs: those threads would only idle.
GemvLayout choose_layout(std::int64_t m, std::int64_t k, std::int64_t out_stride,
                         std::int64_t red_stride) {
    // A size-1 dimension is never stepped along, so its stride says nothing.
    const bool reduce_inner = m == 1 || (k != 1 && red_stride <= out_stride);
    std::int64_t lanes;
    if (reduce_inner) {
        lanes = floor_pow2(std::clamp<std::int64_t>(k / 4, 1, group_threads));
    } else {
        lanes = floor_pow2(std::clamp<std::int64_t>(busy_threads / m, 1, 32));
        lanes = std::min(lanes, floor_pow2(std::max<std::int64_t>(k / 4, 1)));
    }
    while (group_threads / lanes > 1 && group_threads / lanes / 2 >= m) {
        lanes *= 2; // more outputs per workgroup than outputs
    }
    return {group_threads / lanes, lanes, reduce_inner};
}

void dispatch_gemv(detail::Stream& stream, const GemvParams& p, const GemvLayout& layout,
                   std::int64_t chunks, const Tensor& a, const Tensor& x, const Tensor& y,
                   const Tensor& result) {
    const DeviceCaps& caps = device_of(stream).caps();
    const std::int64_t blocks = ceil_div(p.m, layout.outputs);
    const std::int64_t groups = std::min<std::int64_t>(blocks, caps.max_group_count[0]);
    // The shader's output index runs to just below a whole number of blocks.
    u32(blocks * layout.outputs, "a gemv output count rounded up to whole workgroups");
    launch(stream, shaders::gemv, Grid{u32(groups), u32(chunks), 1},
           {in(a), in(x), in(y), out(result)}, p,
           {u32(layout.outputs * layout.lanes), u32(layout.outputs), u32(layout.lanes),
            layout.reduce_inner ? 1u : 0u});
}

// out = alpha * op(a) x + beta * y. y is undefined when beta is 0 (the op does not pass it).
void gemv(detail::Stream& stream, const Tensor& a, bool transpose, const Tensor& x, const Tensor& y,
          float alpha, float beta, const Tensor& result) {
    const std::int64_t m = result.size(0), k = x.size(0);
    for (const Tensor* t : {&a, &x, &y, &result}) {
        if (t->defined()) {
            require_indexable(*t);
        }
    }
    const std::int64_t out_stride = a.strides()[transpose ? 1 : 0];
    const std::int64_t red_stride = a.strides()[transpose ? 0 : 1];
    const GemvLayout layout = choose_layout(m, k, out_stride, red_stride);
    const bool has_y = beta != 0.0f;
    // Unused bindings name a tensor the call already binds: x, A, or for k == 0 the output.
    const Tensor& a_binding = bindable(a, result);
    const Tensor& x_binding = bindable(x, result);
    const Tensor& y_binding = has_y ? y : x_binding;

    const std::int64_t blocks = ceil_div(m, layout.outputs);
    std::int64_t chunks = 1;
    if (blocks * group_threads < busy_threads) {
        chunks = std::min<std::int64_t>(ceil_div(busy_threads, blocks * group_threads),
                                        k / (layout.lanes * min_products_per_lane));
        chunks = std::clamp<std::int64_t>(chunks, 1, device_of(stream).caps().max_group_count[1]);
    }
    const std::int64_t k_chunk = chunks > 1 ? ceil_div(k, chunks) : k;
    chunks = chunks > 1 ? ceil_div(k, k_chunk) : 1; // no empty chunk

    GemvParams p{u32(m),
                 u32(k),
                 a.numel() > 0 ? offset(a) : 0,
                 u32(out_stride, "a matrix stride"),
                 u32(red_stride, "a matrix stride"),
                 x.numel() > 0 ? offset(x) : 0,
                 u32(x.strides()[0], "a vector stride"),
                 has_y ? offset(y) : 0,
                 has_y ? u32(y.strides()[0], "a vector stride") : 0,
                 offset(result),
                 u32(k_chunk),
                 0,
                 alpha,
                 has_y ? beta : 0.0f};
    if (chunks == 1) {
        dispatch_gemv(stream, p, layout, 1, a_binding, x_binding, y_binding, result);
        return;
    }

    // First pass: chunk s of every output's reduction into row s of the scratch, unscaled.
    u32(chunks * m, "a split gemv's scratch size");
    const Tensor partial = Tensor::empty({chunks, m}, DType::F32, result.device());
    GemvParams first = p;
    first.out_offset = offset(partial);
    first.alpha = 1.0f;
    first.beta = 0.0f;
    dispatch_gemv(stream, first, layout, chunks, a_binding, x_binding, x_binding, partial);

    // Second pass: out = alpha * partial^T 1 + beta * y. Column i of the scratch is output i.
    GemvParams second = p;
    second.k = u32(chunks);
    second.a_offset = offset(partial);
    second.a_out = 1;
    second.a_red = u32(m);
    second.x_offset = 0;
    second.x_stride = 0;
    second.k_chunk = u32(chunks);
    second.unit_x = 1;
    dispatch_gemv(stream, second, choose_layout(m, chunks, 1, m), 1, partial, partial, y_binding,
                  result);
}

void matvec_kernel(const detail::OpArgs& args, detail::Stream& stream) {
    gemv(stream, args.inputs[0], false, args.inputs[1], Tensor{}, 1.0f, 0.0f, args.outputs[0]);
}

void gemv_kernel(const detail::OpArgs& args, detail::Stream& stream) {
    // The op passes y only when beta != 0.
    const bool has_y = args.inputs.size() > 2;
    gemv(stream, args.inputs[0], args.transpose, args.inputs[1], has_y ? args.inputs[2] : Tensor{},
         args.alpha, has_y ? args.beta : 0.0f, args.outputs[0]);
}

// ---- ger ------------------------------------------------------------------------------------------

// Mirrors the push-constant block of ger.comp.
struct GerParams {
    std::uint32_t m, n;
    std::uint32_t x_offset, x_stride;
    std::uint32_t y_offset, y_stride;
    std::uint32_t a_offset, a_row, a_col;
    std::uint32_t out_offset;
    std::uint32_t has_a;
    float alpha;
};

// ger.comp's workgroups: 64 x 4 invocations, one per element, the grid's x along columns; or, for
// an a with contiguous columns, 32 x 8 invocations moving 32 x 32 tiles, the grid's x along tile
// rows and its y along diagonals of tiles.
constexpr std::int64_t ger_group_cols = 64, ger_group_rows = 4;
constexpr std::int64_t ger_tile = 32, ger_tile_rows = 8;

void ger_kernel(const detail::OpArgs& args, detail::Stream& stream) {
    const Tensor& x = args.inputs[0];
    const Tensor& y = args.inputs[1];
    const Tensor& result = args.outputs[0];
    const bool has_a = args.inputs.size() > 2;
    const Tensor& a = has_a ? args.inputs[2] : x; // unread without a
    for (const Tensor* t : {&x, &y, &a, &result}) {
        require_indexable(*t);
    }
    const std::int64_t m = result.size(0), n = result.size(1);
    // Reading a along its rows is fine for a contiguous a and for broadcasts (stride 0 reads one
    // word per wave); a transposed a (row stride below column stride) goes through tiles.
    const bool tiles =
        has_a && m > 1 && n > 1 && a.strides()[1] > 1 && a.strides()[0] < a.strides()[1];
    const DeviceCaps& caps = device_of(stream).caps();
    const std::int64_t grid_x = std::min<std::int64_t>(
        tiles ? ceil_div(m, ger_tile) : ceil_div(n, ger_group_cols), caps.max_group_count[0]);
    const std::int64_t grid_y = std::min<std::int64_t>(
        tiles ? ceil_div(n, ger_tile) : ceil_div(m, ger_group_rows), caps.max_group_count[1]);
    // The shader's loop indices step past the last row and column by up to one grid.
    u32(m + (tiles ? grid_x * ger_tile : grid_y * ger_group_rows), "a ger row count");
    u32(n + (tiles ? grid_y * ger_tile : grid_x * ger_group_cols), "a ger column count");
    const GerParams p{u32(m),
                      u32(n),
                      offset(x),
                      u32(x.strides()[0], "a vector stride"),
                      offset(y),
                      u32(y.strides()[0], "a vector stride"),
                      has_a ? offset(a) : 0,
                      has_a ? u32(a.strides()[0], "a matrix stride") : 0,
                      has_a ? u32(a.strides()[1], "a matrix stride") : 0,
                      offset(result),
                      has_a ? 1u : 0u,
                      args.alpha};
    launch(stream, shaders::ger, Grid{u32(grid_x), u32(grid_y), 1},
           {in(x), in(y), in(a), out(result)}, p,
           {u32(tiles ? ger_tile : ger_group_cols), u32(tiles ? ger_tile_rows : ger_group_rows),
            tiles ? 1u : 0u});
}

} // namespace

void register_level2(detail::Dispatcher& dispatcher) {
    dispatcher.register_kernel({detail::OpId::Matvec, DeviceType::Vulkan, DType::F32},
                               matvec_kernel);
    dispatcher.register_kernel({detail::OpId::Gemv, DeviceType::Vulkan, DType::F32}, gemv_kernel);
    dispatcher.register_kernel({detail::OpId::Ger, DeviceType::Vulkan, DType::F32}, ger_kernel);
}

} // namespace mensurflow::vk

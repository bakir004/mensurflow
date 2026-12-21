// BLAS level 1 on Vulkan: dot, asum and nrm2 (shaders/level1_reduce.comp), scal (shaders/scal.comp)
// and copy (a transfer command, or shaders/strided_copy.comp for a view that is not contiguous).
//
// The ops hand these kernels their tensors as they are, so slices with a step, offsets and
// broadcasts (stride 0) are read in place: no packing and no trip through the host. Outputs are
// new contiguous tensors. Each call records one or two commands into the stream's open batch and
// returns; a reduction's scalar result stays on the device until someone reads it.
#include "backends/vulkan/kernel.hpp"
#include "backends/vulkan/ops/ops.hpp"

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <vector>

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

// ---- dot, asum, nrm2 ------------------------------------------------------------------------------

// Mirrors level1_reduce.comp's OP constant.
enum class Reduction : std::uint32_t { Dot = 0, Asum = 1, Nrm2 = 2 };

// Mirrors the push-constant block of level1_reduce.comp.
struct ReduceParams {
    std::uint32_t n;
    std::uint32_t x_offset, x_stride;
    std::uint32_t y_offset, y_stride;
    std::uint32_t out_offset;
    std::uint32_t finish;
};

constexpr std::int64_t reduce_threads = 256;
// The first pass writes one set of partial sums per workgroup, and the second pass is a single
// workgroup that adds them up, so their number stays small: 256 workgroups of 256 threads are
// 64K threads, enough to keep a desktop GPU's memory system busy (the RX 5700 and the RTX 3060 run
// about 30K threads at once). Below that, each thread gets at least this many elements, and a
// vector short enough for one workgroup is reduced in a single pass.
constexpr std::int64_t max_reduce_groups = 256;
constexpr std::int64_t min_items_per_thread = 8;

// The result of `op` over x (and y, for dot; x again otherwise) into the 0-d `result`.
void reduce(detail::Stream& stream, Reduction op, const Tensor& x, const Tensor& y,
            const Tensor& result) {
    const std::int64_t n = x.size(0);
    require_indexable(x);
    require_indexable(y);
    const std::int64_t width = op == Reduction::Nrm2 ? 3 : 1;
    const std::int64_t groups = std::clamp<std::int64_t>(
        ceil_div(n, reduce_threads * min_items_per_thread), 1, max_reduce_groups);
    // The grid-stride loop's index steps past n by up to one grid.
    u32(n + groups * reduce_threads, "a reduction length rounded up to a whole grid");
    const auto op_id = static_cast<std::uint32_t>(op);
    const std::uint32_t threads = u32(reduce_threads);

    ReduceParams first{u32(n),
                       offset(x),
                       u32(x.strides()[0], "a vector stride"),
                       offset(y),
                       u32(y.strides()[0], "a vector stride"),
                       0,
                       0};
    if (groups == 1) {
        first.out_offset = offset(result);
        first.finish = 1;
        launch(stream, shaders::level1_reduce, Grid{1, 1, 1}, {in(x), in(y), out(result)}, first,
               {threads, threads, op_id, 0u});
        return;
    }
    // First pass: each workgroup's sums into the scratch. Second pass: one workgroup adds them
    // and writes the result. The scratch is released here; the stream keeps it until the GPU is done.
    const Tensor partial = Tensor::empty({groups * width}, DType::F32, result.device());
    first.out_offset = offset(partial);
    launch(stream, shaders::level1_reduce, Grid{u32(groups), 1, 1}, {in(x), in(y), out(partial)},
           first, {threads, threads, op_id, 0u});
    const ReduceParams second{u32(groups), offset(partial), 1, 0, 0, offset(result), 1};
    launch(stream, shaders::level1_reduce, Grid{1, 1, 1}, {in(partial), in(partial), out(result)},
           second, {threads, threads, op_id, 1u});
}

void dot_kernel(const detail::OpArgs& args, detail::Stream& stream) {
    reduce(stream, Reduction::Dot, args.inputs[0], args.inputs[1], args.outputs[0]);
}

void asum_kernel(const detail::OpArgs& args, detail::Stream& stream) {
    reduce(stream, Reduction::Asum, args.inputs[0], args.inputs[0], args.outputs[0]);
}

void nrm2_kernel(const detail::OpArgs& args, detail::Stream& stream) {
    reduce(stream, Reduction::Nrm2, args.inputs[0], args.inputs[0], args.outputs[0]);
}

// ---- scal and copy --------------------------------------------------------------------------------

// Workgroup size of the elementwise shaders (scal.comp, strided_copy.comp).
constexpr std::int64_t elementwise_threads = 256;

// Enough workgroups for one element per thread, at most the device's limit; the shaders' grid-stride
// loops take the rest.
std::int64_t elementwise_groups(detail::Stream& stream, std::int64_t n) {
    const std::int64_t groups = std::min<std::int64_t>(ceil_div(n, elementwise_threads),
                                                       device_of(stream).caps().max_group_count[0]);
    // The grid-stride loop's index steps past n by up to one grid.
    u32(n + groups * elementwise_threads, "an element count rounded up to a whole grid");
    return groups;
}

// Mirrors the push-constant block of scal.comp.
struct ScalParams {
    std::uint32_t n;
    std::uint32_t x_offset, x_stride;
    std::uint32_t out_offset;
    float alpha;
};

void scal_kernel(const detail::OpArgs& args, detail::Stream& stream) {
    const Tensor& x = args.inputs[0];
    const Tensor& result = args.outputs[0];
    const std::int64_t n = result.numel();
    require_indexable(x);
    const std::int64_t groups = elementwise_groups(stream, n);
    const ScalParams p{u32(n), offset(x), u32(x.strides()[0], "a vector stride"), offset(result),
                       args.alpha};
    launch(stream, shaders::scal, Grid{u32(groups), 1, 1}, {in(x), out(result)}, p,
           {u32(elementwise_threads)});
}

constexpr std::size_t max_copy_dims = 8; // mirrors MAX_DIMS in strided_copy.comp

// Mirrors the push-constant block of strided_copy.comp.
struct CopyParams {
    std::uint32_t n;
    std::uint32_t src_offset, dst_offset;
    std::uint32_t dims;
    std::uint32_t sizes[max_copy_dims];
    std::uint32_t strides[max_copy_dims];
};

// A view's dimensions with the size-1 ones dropped and neighbours merged where the outer one steps
// exactly over the inner one, outermost first. A contiguous view becomes one dimension of stride 1,
// a transposed matrix stays two dimensions.
struct Dims {
    std::vector<std::int64_t> sizes, strides;
};

Dims merged_dims(const Tensor& t) {
    Dims out;
    for (int d = 0; d < t.dim(); ++d) {
        const std::int64_t size = t.size(d), stride = t.strides()[d];
        if (size == 1) {
            continue;
        }
        if (!out.sizes.empty() && out.strides.back() == stride * size) {
            out.sizes.back() *= size;
            out.strides.back() = stride;
        } else {
            out.sizes.push_back(size);
            out.strides.push_back(stride);
        }
    }
    if (out.sizes.empty()) { // a single element
        out.sizes.push_back(1);
        out.strides.push_back(1);
    }
    return out;
}

// One dispatch of strided_copy.comp for the innermost dims of `dims`, from src_offset and dst_offset.
void copy_strided(detail::Stream& stream, const Tensor& x, const Tensor& result, const Dims& dims,
                  std::size_t first_dim, std::int64_t src_offset, std::int64_t dst_offset) {
    CopyParams p{};
    std::int64_t n = 1;
    for (std::size_t d = first_dim; d < dims.sizes.size(); ++d) {
        p.sizes[p.dims] = u32(dims.sizes[d], "a dimension");
        p.strides[p.dims] = u32(dims.strides[d], "a stride");
        ++p.dims;
        n *= dims.sizes[d];
    }
    p.n = u32(n);
    p.src_offset = u32(src_offset, "a tensor offset");
    p.dst_offset = u32(dst_offset, "a tensor offset");
    launch(stream, shaders::strided_copy, Grid{u32(elementwise_groups(stream, n)), 1, 1},
           {in(x), out(result)}, p, {u32(elementwise_threads)});
}

void copy_kernel(const detail::OpArgs& args, detail::Stream& stream) {
    const Tensor& x = args.inputs[0];
    const Tensor& result = args.outputs[0];
    const std::size_t word = result.nbytes() / static_cast<std::size_t>(result.numel());
    if (word != 4) {
        throw std::invalid_argument("Vulkan copy: only 4-byte elements are supported");
    }
    const Dims dims = merged_dims(x);
    if (dims.sizes.size() == 1 && dims.strides[0] == 1) {
        // Contiguous: one transfer command.
        stream_of(stream).copy(buffer_of(x), static_cast<std::size_t>(x.offset()) * word,
                               buffer_of(result), static_cast<std::size_t>(result.offset()) * word,
                               result.nbytes());
        return;
    }
    require_indexable(x);
    require_indexable(result);
    if (dims.sizes.size() <= max_copy_dims) {
        copy_strided(stream, x, result, dims, 0, x.offset(), result.offset());
        return;
    }
    // More dimensions than the shader takes: one dispatch per index of the outer ones.
    const std::size_t outer = dims.sizes.size() - max_copy_dims;
    std::int64_t block = 1;
    for (std::size_t d = outer; d < dims.sizes.size(); ++d) {
        block *= dims.sizes[d];
    }
    std::vector<std::int64_t> index(outer, 0);
    for (std::int64_t done = 0; done < result.numel(); done += block) {
        std::int64_t src = x.offset();
        for (std::size_t d = 0; d < outer; ++d) {
            src += index[d] * dims.strides[d];
        }
        copy_strided(stream, x, result, dims, outer, src, result.offset() + done);
        for (std::size_t d = outer; d-- > 0;) { // next index, innermost of the outer dims first
            if (++index[d] < dims.sizes[d]) {
                break;
            }
            index[d] = 0;
        }
    }
}

} // namespace

void register_level1(detail::Dispatcher& dispatcher) {
    const auto add = [&dispatcher](detail::OpId op, detail::KernelFn kernel) {
        dispatcher.register_kernel({op, DeviceType::Vulkan, DType::F32}, kernel);
    };
    add(detail::OpId::Dot, dot_kernel);
    add(detail::OpId::Scal, scal_kernel);
    add(detail::OpId::Asum, asum_kernel);
    add(detail::OpId::Nrm2, nrm2_kernel);
    add(detail::OpId::Copy, copy_kernel);
}

} // namespace mensurflow::vk

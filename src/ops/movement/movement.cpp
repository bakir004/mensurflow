// The movement ops that copy. Almost all are views plus elementwise copies into slices of the output, so
// they run wherever the copy kernel runs (every backend) and need no kernels of their own: concat is one
// copy per input, repeat a single copy from a broadcast view, flip a copy from a view with negative strides.
// The ones that read index tensors call CPU kernels (src/backends/cpu/movement/) or the GPU's gather kernel.
#include <mensurflow/elementwise.hpp>
#include <mensurflow/indexing.hpp>
#include <mensurflow/movement.hpp>

#include "backends/cpu/backend.hpp"
#include "backends/gpu.hpp"
#include "ops/elementwise/elementwise.hpp"
#include "ops/ops.hpp"
#include "ops/tuned.hpp"
#include "tensor/tensor.hpp"

#include <algorithm>
#include <string>

namespace mensurflow {

static Kernel on_device(const char* op, const Kernel& how, std::initializer_list<NamedInput> inputs) {
    Kernel k = how;
    k.device = op_device(op, how.device, inputs);
    return k;
}

static void copy_into(const Tensor& out, const Tensor& x, const Kernel& how) {
    if (numel(out) > 0) {
        unary_into(UnaryOp::copy, out, x, how);
    }
}

// x read backwards along axis: a view.
static Tensor reversed(const Tensor& x, int axis) {
    Tensor v = x;
    const int64_t size = x.shape[size_t(axis)];
    if (size > 0) {
        v.offset += (size - 1) * x.strides[size_t(axis)];
        v.strides[size_t(axis)] = -x.strides[size_t(axis)];
    }
    return v;
}

// x with axis resized to `size` by repeating its single element: a view with stride 0.
static Tensor stretched(const Tensor& x, int axis, int64_t size) {
    Tensor v = x;
    v.shape[size_t(axis)] = size;
    v.strides[size_t(axis)] = 0;
    return v;
}

Tensor concat(const std::vector<Tensor>& tensors, int axis, Kernel how) {
    const TunedScope tuned("concat", gpu_use, how, tensors, {{"axis", axis, false}},
                           [=](const std::vector<Tensor>& in, const Kernel& k) { concat(in, axis, k); });
    how = tuned.how;
    if (tensors.empty()) {
        op_error("concat", "needs at least one tensor");
    }
    const Tensor& first = tensors[0];
    require_rank_at_least("concat", "tensors[0]", first, 1);
    const int d = normalize_axis("concat", axis, rank(first));
    Shape shape = first.shape;
    shape[size_t(d)] = 0;
    for (size_t i = 0; i < tensors.size(); ++i) {
        const Tensor& t = tensors[i];
        const std::string name = "tensors[" + std::to_string(i) + "]";
        require_defined("concat", name.c_str(), t);
        require_same_dtype("concat", "tensors[0]", first, name.c_str(), t);
        bool same = rank(t) == rank(first);
        for (int k = 0; same && k < rank(first); ++k) {
            same = k == d || t.shape[size_t(k)] == first.shape[size_t(k)];
        }
        if (!same) {
            op_error("concat", name + " has shape " + shape_text(t.shape) + ", which does not fit " +
                                   shape_text(first.shape) + " outside axis " + std::to_string(d));
        }
        shape[size_t(d)] += t.shape[size_t(d)];
    }
    Kernel k = on_device("concat", how, {{"tensors[0]", &first}});
    for (const Tensor& t : tensors) {
        require_inputs_on("concat", k.device, {{"tensors[i]", &t}});
    }
    Tensor out = output_on(shape, first.dtype, k.device);
    int64_t start = 0;
    for (const Tensor& t : tensors) {
        const int64_t size = t.shape[size_t(d)];
        copy_into(slice(out, d, start, start + size), t, k);
        start += size;
    }
    return out;
}

Tensor stack(const std::vector<Tensor>& tensors, int axis, Kernel how) {
    const TunedScope tuned("stack", gpu_use, how, tensors, {{"axis", axis, false}},
                           [=](const std::vector<Tensor>& in, const Kernel& k) { stack(in, axis, k); });
    how = tuned.how;
    if (tensors.empty()) {
        op_error("stack", "needs at least one tensor");
    }
    std::vector<Tensor> lifted;
    for (size_t i = 0; i < tensors.size(); ++i) {
        require_defined("stack", "tensors[i]", tensors[i]);
        if (tensors[i].shape != tensors[0].shape) {
            op_error("stack", "tensors[" + std::to_string(i) + "] has shape " + shape_text(tensors[i].shape) +
                                  ", tensors[0] has " + shape_text(tensors[0].shape));
        }
        lifted.push_back(unsqueeze(tensors[i], normalize_axis("stack", axis, rank(tensors[0]) + 1)));
    }
    return concat(lifted, normalize_axis("stack", axis, rank(tensors[0]) + 1), how);
}

// The (before, after) padding of each axis, from torch's last-axis-first list.
static std::vector<std::pair<int64_t, int64_t>> pad_amounts(const Tensor& x, const std::vector<int64_t>& padding) {
    if (padding.size() % 2 != 0 || int(padding.size()) > 2 * rank(x)) {
        op_error("pad", "padding needs (before, after) pairs for at most " + std::to_string(rank(x)) +
                            " axes, got " + std::to_string(padding.size()) + " values");
    }
    std::vector<std::pair<int64_t, int64_t>> amounts(size_t(rank(x)), {0, 0});
    for (size_t i = 0; i < padding.size(); i += 2) {
        if (padding[i] < 0 || padding[i + 1] < 0) {
            op_error("pad", "padding must not be negative (cropping is slice)");
        }
        amounts[size_t(rank(x)) - 1 - i / 2] = {padding[i], padding[i + 1]};
    }
    return amounts;
}

// One axis of reflect or replicate padding: the middle is x, the edges views of x.
static Tensor pad_axis(const Tensor& x, int d, int64_t before, int64_t after, PadMode mode, const Kernel& k) {
    const int64_t size = x.shape[size_t(d)];
    if (mode == PadMode::reflect && (before >= size || after >= size)) {
        op_error("pad", "reflect padding of " + std::to_string(std::max(before, after)) + " needs more than that many " +
                            "elements along axis " + std::to_string(d) + ", which has " + std::to_string(size));
    }
    if (mode == PadMode::replicate && size == 0) {
        op_error("pad", "replicate padding needs a non-empty axis " + std::to_string(d));
    }
    Shape shape = x.shape;
    shape[size_t(d)] += before + after;
    Tensor out = output_on(shape, x.dtype, k.device);
    copy_into(slice(out, d, before, before + size), x, k);
    if (mode == PadMode::reflect) { // [1, 2, 3] by 2: 3 2 | 1 2 3 | 2 1
        copy_into(slice(out, d, 0, before), reversed(slice(x, d, 1, before + 1), d), k);
        copy_into(slice(out, d, before + size, before + size + after), reversed(slice(x, d, size - 1 - after, size - 1), d), k);
    } else {
        copy_into(slice(out, d, 0, before), stretched(slice(x, d, 0, 1), d, before), k);
        copy_into(slice(out, d, before + size, before + size + after), stretched(slice(x, d, size - 1, size), d, after), k);
    }
    return out;
}

Tensor pad(const Tensor& x, const std::vector<int64_t>& padding, PadMode mode, float value, Kernel how) {
    const TunedScope tuned("pad", gpu_use, how, {x}, {{"mode", int64_t(mode), false}},
                           [=](const std::vector<Tensor>& in, const Kernel& k) { pad(in[0], padding, mode, value, k); });
    how = tuned.how;
    require_defined("pad", "x", x);
    const auto amounts = pad_amounts(x, padding);
    const Kernel k = on_device("pad", how, {{"x", &x}});
    if (mode != PadMode::constant) {
        Tensor current = x;
        for (int d = 0; d < rank(x); ++d) {
            if (amounts[size_t(d)].first + amounts[size_t(d)].second > 0) {
                current = pad_axis(current, d, amounts[size_t(d)].first, amounts[size_t(d)].second, mode, k);
            }
        }
        return contiguous(current, k);
    }
    Shape shape = x.shape;
    Tensor inner;
    for (int d = 0; d < rank(x); ++d) {
        shape[size_t(d)] += amounts[size_t(d)].first + amounts[size_t(d)].second;
    }
    Tensor out = output_on(shape, x.dtype, k.device);
    if (numel(out) > 0) {
        unary_into(UnaryOp::fill, out, out, k, value);
    }
    inner = out;
    for (int d = 0; d < rank(x); ++d) {
        inner = slice(inner, d, amounts[size_t(d)].first, amounts[size_t(d)].first + x.shape[size_t(d)]);
    }
    copy_into(inner, x, k);
    return out;
}

Tensor repeat(const Tensor& x, const std::vector<int64_t>& repeats, Kernel how) {
    const TunedScope tuned("repeat", gpu_use, how, {x}, {},
                           [=](const std::vector<Tensor>& in, const Kernel& k) { repeat(in[0], repeats, k); });
    how = tuned.how;
    require_defined("repeat", "x", x);
    if (int(repeats.size()) < rank(x)) {
        op_error("repeat", "needs a repeat for each of x's " + std::to_string(rank(x)) + " axes, got " +
                               std::to_string(repeats.size()));
    }
    const Kernel k = on_device("repeat", how, {{"x", &x}});
    Tensor lifted = x;
    while (rank(lifted) < int(repeats.size())) {
        lifted = unsqueeze(lifted, 0);
    }
    // The output read as [r0, s0, r1, s1, ...] is x broadcast along every r axis: one copy.
    Shape shape, pairs;
    Strides source;
    for (size_t d = 0; d < repeats.size(); ++d) {
        if (repeats[d] < 0) {
            op_error("repeat", "repeats must not be negative");
        }
        shape.push_back(repeats[d] * lifted.shape[d]);
        pairs.push_back(repeats[d]);
        pairs.push_back(lifted.shape[d]);
        source.push_back(0);
        source.push_back(lifted.strides[d]);
    }
    Tensor out = output_on(shape, x.dtype, k.device);
    Tensor from = lifted;
    from.shape = pairs;
    from.strides = source;
    copy_into(reshape(out, pairs), from, k);
    return out;
}

Tensor flip(const Tensor& x, const std::vector<int>& axes, Kernel how) {
    const TunedScope tuned("flip", gpu_use, how, {x}, {},
                           [=](const std::vector<Tensor>& in, const Kernel& k) { flip(in[0], axes, k); });
    how = tuned.how;
    require_defined("flip", "x", x);
    const Kernel k = on_device("flip", how, {{"x", &x}});
    Tensor view = x;
    std::vector<bool> seen(size_t(std::max(rank(x), 1)));
    for (int axis : axes) {
        const int d = normalize_axis("flip", axis, rank(x));
        if (seen[size_t(d)]) {
            op_error("flip", "axis " + std::to_string(d) + " appears twice");
        }
        seen[size_t(d)] = true;
        if (rank(x) > 0) {
            view = reversed(view, d);
        }
    }
    Tensor out = output_on(x.shape, x.dtype, k.device);
    copy_into(out, view, k);
    return out;
}

Tensor roll(const Tensor& x, const std::vector<int64_t>& shifts, const std::vector<int>& axes, Kernel how) {
    const TunedScope tuned("roll", gpu_use, how, {x}, {},
                           [=](const std::vector<Tensor>& in, const Kernel& k) { roll(in[0], shifts, axes, k); });
    how = tuned.how;
    require_defined("roll", "x", x);
    const Kernel k = on_device("roll", how, {{"x", &x}});
    if (axes.empty()) {
        if (shifts.size() != 1) {
            op_error("roll", "without axes, takes one shift (x is rolled as if flat)");
        }
        return reshape(roll(reshape(contiguous(x, k), {-1}), shifts, {0}, k), x.shape);
    }
    if (shifts.size() != axes.size()) {
        op_error("roll", "needs one shift per axis");
    }
    Tensor current = x;
    for (size_t i = 0; i < axes.size(); ++i) {
        const int d = normalize_axis("roll", axes[i], rank(x));
        const int64_t size = x.shape[size_t(d)];
        const int64_t s = size == 0 ? 0 : ((shifts[i] % size) + size) % size;
        Tensor out = output_on(x.shape, x.dtype, k.device);
        copy_into(slice(out, d, s, size), slice(current, d, 0, size - s), k);
        copy_into(slice(out, d, 0, s), slice(current, d, size - s, size), k);
        current = out;
    }
    return contiguous(current, k);
}

// ---- by index: the CPU primitives, or the GPU's gather kernel (backends/gpu.hpp) ----

static bool on_gpu(const Kernel& k) { return k.device.kind != DeviceKind::cpu; }

static void require_indices(const char* op, const char* name, const Tensor& t) {
    require_dtype(op, name, t, {DType::i32, DType::i64});
}

// The lower (upper) triangle of the last two axes: on a GPU, x where column - row <= (>=) diagonal, else 0.
static Tensor triangle(const Tensor& x, int64_t diagonal, bool upper, const Kernel& k) {
    if (!on_gpu(k)) {
        Tensor out = empty(x.shape, x.dtype);
        cpu_triangle(out, x, diagonal, upper, k);
        return out;
    }
    if (x.dtype == DType::f32) {
        return gpu_triangle(contiguous(x, k), diagonal, upper, k.device);
    }
    const int64_t rows = x.shape[x.shape.size() - 2], columns = x.shape.back();
    const Tensor row = reshape(arange(0, double(rows), 1, DType::i64, k.device), {rows, 1});
    const Tensor column = reshape(arange(0, double(columns), 1, DType::i64, k.device), {1, columns});
    const Tensor offset = sub(column, row, k);
    const Tensor limit = scalar_on(double(diagonal), DType::i64, k.device);
    const Tensor keep = upper ? ge(offset, limit, k) : le(offset, limit, k);
    return where(keep, x, scalar_on(0, x.dtype, k.device), k);
}

Tensor tril(const Tensor& x, int64_t diagonal, Kernel how) {
    const TunedScope tuned("tril", threads_use, how, {x}, {},
                           [=](const std::vector<Tensor>& in, const Kernel& k) { tril(in[0], diagonal, k); });
    require_rank_at_least("tril", "x", x, 2);
    return triangle(x, diagonal, false, on_device("tril", tuned.how, {{"x", &x}}));
}

Tensor triu(const Tensor& x, int64_t diagonal, Kernel how) {
    const TunedScope tuned("triu", threads_use, how, {x}, {},
                           [=](const std::vector<Tensor>& in, const Kernel& k) { triu(in[0], diagonal, k); });
    require_rank_at_least("triu", "x", x, 2);
    return triangle(x, diagonal, true, on_device("triu", tuned.how, {{"x", &x}}));
}

Tensor gather(const Tensor& x, const Tensor& indices, int axis, Kernel how) {
    const TunedScope tuned("gather", gpu_use, how, {x, indices}, {{"axis", axis, false}},
                           [=](const std::vector<Tensor>& in, const Kernel& k) { gather(in[0], in[1], axis, k); });
    how = tuned.how;
    require_rank_at_least("gather", "x", x, 1);
    require_indices("gather", "indices", indices);
    const int d = normalize_axis("gather", axis, rank(x));
    if (rank(indices) != rank(x)) {
        op_error("gather", "indices needs x's rank " + std::to_string(rank(x)) + ", has " + std::to_string(rank(indices)));
    }
    for (int a = 0; a < rank(x); ++a) {
        if (a != d && indices.shape[size_t(a)] > x.shape[size_t(a)]) {
            op_error("gather", "indices " + shape_text(indices.shape) + " is larger than x " + shape_text(x.shape) +
                                   " along axis " + std::to_string(a));
        }
    }
    const Kernel k = on_device("gather", how, {{"x", &x}, {"indices", &indices}});
    Tensor out = output_on(indices.shape, x.dtype, k.device);
    if (on_gpu(k)) {
        gpu_gather(out, x, indices, along_axis("gather", x, d, indices, true), k);
    } else {
        cpu_gather(out, x, indices, d, k);
    }
    return out;
}

Tensor index_select(const Tensor& x, const Tensor& indices, int axis, Kernel how) {
    const TunedScope tuned("index_select", gpu_use, how, {x, indices}, {{"axis", axis, false}},
                           [=](const std::vector<Tensor>& in, const Kernel& k) { index_select(in[0], in[1], axis, k); });
    how = tuned.how;
    require_rank_at_least("index_select", "x", x, 1);
    require_indices("index_select", "indices", indices);
    if (rank(indices) != 1) {
        op_error("index_select", "indices must be 1-d, has shape " + shape_text(indices.shape));
    }
    const int d = normalize_axis("index_select", axis, rank(x));
    const Kernel k = on_device("index_select", how, {{"x", &x}, {"indices", &indices}});
    Shape shape = x.shape;
    shape[size_t(d)] = indices.shape[0];
    Tensor out = output_on(shape, x.dtype, k.device);
    if (on_gpu(k)) { // a gather along axis by the indices repeated over every other axis
        Shape lifted(shape.size(), 1);
        lifted[size_t(d)] = indices.shape[0];
        const Tensor spread = broadcast_to(reshape(indices, lifted), shape);
        gpu_gather(out, x, spread, along_axis("index_select", x, d, spread, true), k);
    } else {
        cpu_index_select(out, x, indices, d, k);
    }
    return out;
}

Tensor reverse_sequence(const Tensor& x, const Tensor& lengths, int seq_axis, int batch_axis, Kernel how) {
    const TunedScope tuned("reverse_sequence", gpu_use, how, {x, lengths}, {{"seq_axis", seq_axis, false}},
                           [=](const std::vector<Tensor>& in, const Kernel& k) { reverse_sequence(in[0], in[1], seq_axis, batch_axis, k); });
    how = tuned.how;
    require_rank_at_least("reverse_sequence", "x", x, 2);
    require_indices("reverse_sequence", "lengths", lengths);
    const int s = normalize_axis("reverse_sequence", seq_axis, rank(x));
    const int b = normalize_axis("reverse_sequence", batch_axis, rank(x));
    if (s == b) {
        op_error("reverse_sequence", "seq_axis and batch_axis must differ");
    }
    require_shape("reverse_sequence", "lengths", lengths, {x.shape[size_t(b)]});
    const Kernel k = on_device("reverse_sequence", how, {{"x", &x}, {"lengths", &lengths}});
    if (on_gpu(k)) { // a gather along seq_axis at i < length ? length - 1 - i : i, for each batch entry's length
        Shape along_seq(x.shape.size(), 1), along_batch(x.shape.size(), 1);
        along_seq[size_t(s)] = x.shape[size_t(s)];
        along_batch[size_t(b)] = x.shape[size_t(b)];
        const Tensor i = reshape(arange(0, double(x.shape[size_t(s)]), 1, DType::i64, k.device), along_seq);
        const Tensor length = reshape(cast(lengths, DType::i64, k), along_batch);
        const Tensor reversed = sub(sub(length, scalar_on(1, DType::i64, k.device), k), i, k);
        const Tensor source = broadcast_to(where(lt(i, length, k), reversed, broadcast_to(i, reversed.shape), k), x.shape);
        Tensor out = output_on(x.shape, x.dtype, k.device);
        gpu_gather(out, x, source, along_axis("reverse_sequence", x, s, source, false), k);
        return out;
    }
    Tensor out = empty(x.shape, x.dtype);
    cpu_reverse_sequence(out, x, lengths, s, b, k);
    return out;
}

// ---- blocks: reshape, permute, one copy ----

static void require_nchw(const char* op, const Tensor& x, int64_t block) {
    if (rank(x) != 4) {
        op_error(op, "takes NCHW, a 4-d x; got shape " + shape_text(x.shape));
    }
    if (block < 1) {
        op_error(op, "block must be at least 1, got " + std::to_string(block));
    }
}

Tensor depth_to_space(const Tensor& x, int64_t block, DepthToSpaceMode mode, Kernel how) {
    const TunedScope tuned("depth_to_space", gpu_use, how, {x}, {{"block", block, false}},
                           [=](const std::vector<Tensor>& in, const Kernel& k) { depth_to_space(in[0], block, mode, k); });
    how = tuned.how;
    require_nchw("depth_to_space", x, block);
    const int64_t n = x.shape[0], c = x.shape[1], h = x.shape[2], w = x.shape[3];
    if (c % (block * block) != 0) {
        op_error("depth_to_space", std::to_string(c) + " channels do not split into blocks of " +
                                       std::to_string(block) + " x " + std::to_string(block));
    }
    const int64_t oc = c / (block * block);
    const Kernel k = on_device("depth_to_space", how, {{"x", &x}});
    Tensor split_view = mode == DepthToSpaceMode::dcr ? permute(reshape(x, {n, block, block, oc, h, w}), {0, 3, 4, 1, 5, 2})
                                                      : permute(reshape(x, {n, oc, block, block, h, w}), {0, 1, 4, 2, 5, 3});
    return reshape(contiguous(split_view, k), {n, oc, h * block, w * block});
}

Tensor space_to_depth(const Tensor& x, int64_t block, DepthToSpaceMode mode, Kernel how) {
    const TunedScope tuned("space_to_depth", gpu_use, how, {x}, {{"block", block, false}},
                           [=](const std::vector<Tensor>& in, const Kernel& k) { space_to_depth(in[0], block, mode, k); });
    how = tuned.how;
    require_nchw("space_to_depth", x, block);
    const int64_t n = x.shape[0], c = x.shape[1], h = x.shape[2], w = x.shape[3];
    if (h % block != 0 || w % block != 0) {
        op_error("space_to_depth", "height " + std::to_string(h) + " and width " + std::to_string(w) +
                                       " must be multiples of the block " + std::to_string(block));
    }
    const Kernel k = on_device("space_to_depth", how, {{"x", &x}});
    const Tensor blocks = reshape(x, {n, c, h / block, block, w / block, block});
    const Tensor moved = mode == DepthToSpaceMode::dcr ? permute(blocks, {0, 3, 5, 1, 2, 4}) : permute(blocks, {0, 1, 3, 5, 2, 4});
    return reshape(contiguous(moved, k), {n, c * block * block, h / block, w / block});
}

// The block axes of space_to_batch / batch_to_space, checked.
static void require_blocks(const char* op, const Tensor& x, const std::vector<int64_t>& block_shape,
                           const std::vector<int64_t>& amounts, int spatial_axis) {
    if (block_shape.empty()) {
        op_error(op, "needs at least one block size");
    }
    if (spatial_axis < 1 || spatial_axis + int(block_shape.size()) > rank(x)) {
        op_error(op, "the " + std::to_string(block_shape.size()) + " block axes from spatial_axis " +
                         std::to_string(spatial_axis) + " must lie in x's axes 1.." + std::to_string(rank(x) - 1));
    }
    if (!amounts.empty() && amounts.size() != 2 * block_shape.size()) {
        op_error(op, "needs a (before, after) pair per block axis");
    }
    for (int64_t b : block_shape) {
        if (b < 1) {
            op_error(op, "block sizes must be at least 1");
        }
    }
    for (int64_t a : amounts) {
        if (a < 0) {
            op_error(op, "paddings and crops must not be negative");
        }
    }
}

Tensor space_to_batch(const Tensor& x, const std::vector<int64_t>& block_shape, const std::vector<int64_t>& paddings,
                      int spatial_axis, Kernel how) {
    const TunedScope tuned("space_to_batch", gpu_use, how, {x}, {},
                           [=](const std::vector<Tensor>& in, const Kernel& k) { space_to_batch(in[0], block_shape, paddings, spatial_axis, k); });
    how = tuned.how;
    require_defined("space_to_batch", "x", x);
    require_blocks("space_to_batch", x, block_shape, paddings, spatial_axis);
    const Kernel k = on_device("space_to_batch", how, {{"x", &x}});
    const int m = int(block_shape.size());
    std::vector<int64_t> torch_padding; // pad() takes the last axis first
    for (int d = rank(x) - 1; d >= 1; --d) {
        const int i = d - spatial_axis;
        const bool block_axis = i >= 0 && i < m && !paddings.empty();
        torch_padding.push_back(block_axis ? paddings[size_t(2 * i)] : 0);
        torch_padding.push_back(block_axis ? paddings[size_t(2 * i + 1)] : 0);
    }
    const Tensor padded = pad(x, torch_padding, PadMode::constant, 0, k);
    // [B, S1/b1, b1, ..., rest] -> [b1, ..., bm, B, S1/b1, ..., rest]
    Shape split = {padded.shape[0]};
    for (int d = 1; d < spatial_axis; ++d) {
        split.push_back(padded.shape[size_t(d)]);
    }
    for (int i = 0; i < m; ++i) {
        const int64_t size = padded.shape[size_t(spatial_axis + i)];
        if (size % block_shape[size_t(i)] != 0) {
            op_error("space_to_batch", "padded axis " + std::to_string(spatial_axis + i) + " has " + std::to_string(size) +
                                           " elements, not a multiple of its block " + std::to_string(block_shape[size_t(i)]));
        }
        split.push_back(size / block_shape[size_t(i)]);
        split.push_back(block_shape[size_t(i)]);
    }
    for (int d = spatial_axis + m; d < rank(x); ++d) {
        split.push_back(padded.shape[size_t(d)]);
    }
    std::vector<int> order;
    for (int i = 0; i < m; ++i) {
        order.push_back(spatial_axis + 2 * i + 1);
    }
    for (int d = 0; d < spatial_axis; ++d) {
        order.push_back(d);
    }
    for (int i = 0; i < m; ++i) {
        order.push_back(spatial_axis + 2 * i);
    }
    for (int d = spatial_axis + 2 * m; d < int(split.size()); ++d) {
        order.push_back(d);
    }
    Shape result = {padded.shape[0]};
    for (int64_t b : block_shape) {
        result[0] *= b;
    }
    for (int d = 1; d < spatial_axis; ++d) {
        result.push_back(padded.shape[size_t(d)]);
    }
    for (int i = 0; i < m; ++i) {
        result.push_back(split[size_t(spatial_axis + 2 * i)]);
    }
    for (int d = spatial_axis + m; d < rank(x); ++d) {
        result.push_back(padded.shape[size_t(d)]);
    }
    return reshape(contiguous(permute(reshape(padded, split), order), k), result);
}

Tensor batch_to_space(const Tensor& x, const std::vector<int64_t>& block_shape, const std::vector<int64_t>& crops,
                      int spatial_axis, Kernel how) {
    const TunedScope tuned("batch_to_space", gpu_use, how, {x}, {},
                           [=](const std::vector<Tensor>& in, const Kernel& k) { batch_to_space(in[0], block_shape, crops, spatial_axis, k); });
    how = tuned.how;
    require_defined("batch_to_space", "x", x);
    require_blocks("batch_to_space", x, block_shape, crops, spatial_axis);
    const Kernel k = on_device("batch_to_space", how, {{"x", &x}});
    const int m = int(block_shape.size());
    int64_t blocks = 1;
    for (int64_t b : block_shape) {
        blocks *= b;
    }
    if (x.shape[0] % blocks != 0) {
        op_error("batch_to_space", "batch " + std::to_string(x.shape[0]) + " is not a multiple of the " +
                                       std::to_string(blocks) + " blocks");
    }
    // [b1, ..., bm, B, S1, ..., rest] -> [B, S1, b1, S2, b2, ..., rest]
    Shape split(block_shape.begin(), block_shape.end());
    for (int d = 0; d < rank(x); ++d) {
        split.push_back(d == 0 ? x.shape[0] / blocks : x.shape[size_t(d)]);
    }
    std::vector<int> order = {m};
    for (int d = 1; d < spatial_axis; ++d) {
        order.push_back(m + d);
    }
    Shape result = {x.shape[0] / blocks};
    for (int d = 1; d < spatial_axis; ++d) {
        result.push_back(x.shape[size_t(d)]);
    }
    for (int i = 0; i < m; ++i) {
        order.push_back(m + spatial_axis + i);
        order.push_back(i);
        result.push_back(x.shape[size_t(spatial_axis + i)] * block_shape[size_t(i)]);
    }
    for (int d = spatial_axis + m; d < rank(x); ++d) {
        order.push_back(m + d);
        result.push_back(x.shape[size_t(d)]);
    }
    Tensor joined = reshape(permute(reshape(x, split), order), result);
    for (int i = 0; i < m && !crops.empty(); ++i) {
        const int d = spatial_axis + i;
        const int64_t before = crops[size_t(2 * i)], after = crops[size_t(2 * i + 1)];
        if (before + after > joined.shape[size_t(d)]) {
            op_error("batch_to_space", "crops of axis " + std::to_string(d) + " are larger than it");
        }
        joined = slice(joined, d, before, joined.shape[size_t(d)] - after);
    }
    return contiguous(joined, k);
}

} // namespace mensurflow

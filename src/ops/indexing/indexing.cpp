// The indexing controllers. On the CPU they read and check the index tensors, turn them into element
// offsets and call the CPU primitives (cpu_scatter, cpu_take, cpu_put, cpu_unique). On a GPU nothing is
// read back: the offsets kernel turns index rows into element offsets, and the gather and scatter kernels
// move elements by them, checking ranges as they go (backends/gpu.hpp, index errors). Ops whose result
// size depends on the values (masked_select, nonzero, unique) read that count back, then compact.
#include "ops/indexing/indexing.hpp"

#include <mensurflow/elementwise.hpp>
#include <mensurflow/indexing.hpp>
#include <mensurflow/movement.hpp>
#include <mensurflow/reduction.hpp>
#include <mensurflow/sort.hpp>

#include "backends/gpu.hpp"
#include "ops/elementwise/elementwise.hpp"
#include "ops/ops.hpp"
#include "ops/tuned.hpp"
#include "tensor/tensor.hpp"

#include <algorithm>
#include <cmath>
#include <string>

namespace mensurflow {

static Kernel on_device(const char* op, const Kernel& how, std::initializer_list<NamedInput> inputs) {
    Kernel k = how;
    k.device = op_device(op, how.device, inputs);
    return k;
}

static bool on_gpu(const Kernel& k) { return k.device.kind != DeviceKind::cpu; }

static void require_index(const char* op, const char* name, const Tensor& t) {
    require_dtype(op, name, t, {DType::i32, DType::i64});
}

// The values of an index tensor on the host, each in [-size, size) (negative: from the end) or, when !wrap,
// [0, size).
static std::vector<int64_t> checked(const char* op, const char* name, const Tensor& t, int64_t size, bool wrap = true) {
    require_index(op, name, t);
    std::vector<int64_t> values = to_ints(t);
    for (int64_t& v : values) {
        if (v >= size || v < (wrap ? -size : 0)) {
            op_error(op, std::string(name) + " has " + std::to_string(v) + ", out of range for size " + std::to_string(size));
        }
        v = v < 0 ? v + size : v;
    }
    return values;
}

// A new copy of x on how.device, to place values into.
static Tensor fresh_copy(const Tensor& x, const Kernel& how) {
    Tensor out = output_on(x.shape, x.dtype, how.device);
    if (numel(out) > 0) {
        unary_into(UnaryOp::copy, out, x, how);
    }
    return out;
}

static int64_t product(const Shape& shape, size_t from, size_t to) {
    int64_t p = 1;
    for (size_t d = from; d < to; ++d) {
        p *= shape[d];
    }
    return p;
}

// The running count of a bool mask on a GPU (inclusive) and its total, read back from the device: where
// each selected element goes, and how many there are. i64, or i32 with `narrow` when it fits: for the
// callers that only hand it to gpu_compact, half the bytes to write and read again.
static Tensor running_count(const Tensor& mask, int64_t& total, const Kernel& k, bool narrow = false) {
    const bool i32 = narrow && numel(mask) < (int64_t(1) << 31);
    Tensor count = output_on(mask.shape, i32 ? DType::i32 : DType::i64, k.device);
    if (numel(mask) > 0) {
        gpu_scan(false, count, mask, 0, false, k);
    }
    total = numel(mask) == 0 ? 0 : read_ints(select(count, 0, -1))[0];
    return count;
}

Tensor arange(double start, double end, double step, DType dtype, Device device) {
    if (step == 0 || !std::isfinite(start) || !std::isfinite(end) || !std::isfinite(step)) {
        op_error("arange", "needs finite start and end and a nonzero step");
    }
    if (dtype == DType::boolean) {
        op_error("arange", "makes f32, i32 or i64 values");
    }
    const int64_t count = std::max<int64_t>(0, int64_t(std::ceil((end - start) / step)));
    Kernel k;
    k.device = op_device("arange", device, {});
    if (on_gpu(k)) {
        Tensor out = output_on({count}, dtype, k.device);
        if (count > 0) {
            gpu_arange(out, start, step, k);
        }
        return out;
    }
    if (dtype == DType::f32) { // f32 arithmetic, as the GPU's
        std::vector<float> v(static_cast<size_t>(count));
        for (int64_t i = 0; i < count; ++i) {
            v[size_t(i)] = float(start) + float(i) * float(step);
        }
        return tensor(v, {count});
    }
    std::vector<int64_t> v(static_cast<size_t>(count));
    for (int64_t i = 0; i < count; ++i) {
        v[size_t(i)] = int64_t(start) + i * int64_t(step);
    }
    return int_tensor(v, {count}, dtype);
}

Tensor arange(double end, DType dtype, Device device) { return arange(0, end, 1, dtype, device); }

// ---- scatter along an axis ----

Tensor gpu_scatter_along(const char* op, const Tensor& out, int axis, const Tensor& index, const Tensor& src, ScatterMode mode,
                         bool include_self, bool wrap, const Kernel& k) {
    GpuIndexing at = along_axis(op, out, axis, index, wrap);
    at.source_strides = src.strides;
    at.source_offset = src.offset;
    if (mode != ScatterMode::assign && !include_self) {
        gpu_scatter(out, nullptr, index, at, mode, 2, 0, k); // the targets start from the combination's identity
    }
    gpu_scatter(out, &src, index, at, mode, 0, 0, k);
    if (mode != ScatterMode::mean) {
        return out;
    }
    // The average where something arrived: the sum over (x's own value and) every value sent.
    const Tensor hits = full_on(out.shape, 0, DType::i32, k.device);
    const Tensor one = scalar_on(1, DType::i32, k.device);
    GpuIndexing ones = along_axis(op, hits, axis, index, wrap);
    ones.source_strides.assign(index.shape.size(), 0);
    gpu_scatter(hits, &one, index, ones, ScatterMode::sum, 0, 0, k);
    const Tensor n = include_self ? add(hits, one, k) : hits;
    const Tensor average = div(out, cast(n, out.dtype, k), k);
    return where(gt(hits, scalar_on(0, DType::i32, k.device), k), average, out, k);
}

static ScatterMode mode_of(ScatterReduction r) {
    switch (r) {
    case ScatterReduction::sum: return ScatterMode::sum;
    case ScatterReduction::prod: return ScatterMode::prod;
    case ScatterReduction::mean: return ScatterMode::mean;
    case ScatterReduction::amax: return ScatterMode::amax;
    case ScatterReduction::amin: return ScatterMode::amin;
    }
    return ScatterMode::sum;
}

static Tensor scatter_along(const char* op, const Tensor& x, int axis, const Tensor& index, const Tensor& src,
                            ScatterMode mode, bool include_self, const Kernel& how) {
    require_rank_at_least(op, "x", x, 1);
    const Kernel k = on_device(op, how, {{"x", &x}, {"index", &index}, {"src", &src}});
    require_same_dtype(op, "x", x, "src", src);
    require_index(op, "index", index);
    const int d = normalize_axis(op, axis, rank(x));
    if (rank(index) != rank(x) || rank(src) != rank(x)) {
        op_error(op, "x, index and src need one rank");
    }
    for (int a = 0; a < rank(x); ++a) {
        if (index.shape[size_t(a)] > src.shape[size_t(a)] || (a != d && index.shape[size_t(a)] > x.shape[size_t(a)])) {
            op_error(op, "index " + shape_text(index.shape) + " must be no larger than src " + shape_text(src.shape) +
                             ", nor than x " + shape_text(x.shape) + " outside axis " + std::to_string(d));
        }
    }
    Tensor out = fresh_copy(x, k);
    if (on_gpu(k)) {
        return gpu_scatter_along(op, out, d, index, src, mode, include_self, true, k);
    }
    cpu_scatter(out, d, checked(op, "index", index, x.shape[size_t(d)]), index.shape, src, mode, include_self);
    return out;
}

Tensor scatter(const Tensor& x, int axis, const Tensor& index, const Tensor& src, Kernel how) {
    const TunedScope tuned("scatter", block_use, how, {x, index, src}, {{"axis", axis, false}},
                           [=](const std::vector<Tensor>& in, const Kernel& k) { scatter(in[0], axis, in[1], in[2], k); });
    how = tuned.how;
    return scatter_along("scatter", x, axis, index, src, ScatterMode::assign, true, how);
}

Tensor scatter(const Tensor& x, int axis, const Tensor& index, float value, Kernel how) {
    const TunedScope tuned("scatter_value", block_use, how, {x, index}, {{"axis", axis, false}},
                           [=](const std::vector<Tensor>& in, const Kernel& k) { scatter(in[0], axis, in[1], value, k); });
    how = tuned.how;
    require_defined("scatter", "x", x);
    const Kernel k = on_device("scatter", how, {{"x", &x}, {"index", &index}});
    const Tensor values = broadcast_to(scalar_on(value, x.dtype, k.device), index.shape);
    return scatter_along("scatter", x, axis, index, values, ScatterMode::assign, true, k);
}

Tensor scatter_reduce(const Tensor& x, int axis, const Tensor& index, const Tensor& src, ScatterReduction reduce,
                      bool include_self, Kernel how) {
    const TunedScope tuned("scatter_reduce", block_use, how, {x, index, src}, {{"axis", axis, false}, {"reduce", int64_t(reduce), false}},
                           [=](const std::vector<Tensor>& in, const Kernel& k) { scatter_reduce(in[0], axis, in[1], in[2], reduce, include_self, k); });
    how = tuned.how;
    return scatter_along("scatter_reduce", x, axis, index, src, mode_of(reduce), include_self, how);
}

// ---- picking by index ----

Tensor one_hot(const Tensor& indices, int64_t classes, Kernel how) {
    const TunedScope tuned("one_hot", block_use, how, {indices}, {{"classes", classes, false}},
                           [=](const std::vector<Tensor>& in, const Kernel& k) { one_hot(in[0], classes, k); });
    how = tuned.how;
    const Kernel k = on_device("one_hot", how, {{"indices", &indices}});
    require_index("one_hot", "indices", indices);
    if (classes < 1) {
        op_error("one_hot", "needs at least one class");
    }
    Shape shape = indices.shape;
    shape.push_back(classes);
    Tensor out = full_on(shape, 0, DType::i64, k.device);
    if (on_gpu(k)) { // rows of classes, a 1 written at each index along them
        const Tensor rows = reshape(out, {-1, classes});
        const Tensor at_index = reshape(contiguous(indices, k), {-1, 1});
        GpuIndexing at = along_axis("one_hot", rows, 1, at_index, false);
        at.source_strides = {0, 0};
        const Tensor one = scalar_on(1, DType::i64, k.device);
        gpu_scatter(rows, &one, at_index, at, ScatterMode::assign, 0, 0, k);
        return out;
    }
    const std::vector<int64_t> index = checked("one_hot", "indices", indices, classes, false);
    std::vector<int64_t> offsets(index.size());
    for (size_t i = 0; i < index.size(); ++i) {
        offsets[i] = int64_t(i) * classes + index[i];
    }
    cpu_put(out, offsets, full({int64_t(index.size())}, 1, DType::i64), 1, false, k);
    return out;
}

Tensor embedding(const Tensor& weight, const Tensor& indices, Kernel how) {
    const TunedScope tuned("embedding", gpu_use, how, {weight, indices}, {},
                           [=](const std::vector<Tensor>& in, const Kernel& k) { embedding(in[0], in[1], k); });
    how = tuned.how;
    const Kernel k = on_device("embedding", how, {{"weight", &weight}, {"indices", &indices}});
    if (rank(weight) != 2) {
        op_error("embedding", "weight must be [V, D], got " + shape_text(weight.shape));
    }
    require_index("embedding", "indices", indices);
    const int64_t width = weight.shape[1];
    Shape shape = indices.shape;
    shape.push_back(width);
    if (on_gpu(k)) { // a gather along weight's rows, each index repeated across the row
        const int64_t rows = numel(indices);
        const Tensor at_index = broadcast_to(reshape(contiguous(indices, k), {rows, 1}), {rows, width});
        Tensor out = output_on({rows, width}, weight.dtype, k.device);
        gpu_gather(out, weight, at_index, along_axis("embedding", weight, 0, at_index, false), k);
        return reshape(out, shape);
    }
    const std::vector<int64_t> index = checked("embedding", "indices", indices, weight.shape[0], false);
    std::vector<int64_t> offsets(index.size());
    for (size_t i = 0; i < index.size(); ++i) {
        offsets[i] = index[i] * width;
    }
    Tensor out = empty(shape, weight.dtype);
    cpu_take(out, weight, offsets, width, k);
    return out;
}

// The position along the axis equal to argmax's: the same on every device.
Tensor hardmax(const Tensor& x, int axis, Kernel how) {
    const TunedScope tuned("hardmax", gpu_use, how, {x}, {{"axis", axis, false}},
                           [=](const std::vector<Tensor>& in, const Kernel& k) { hardmax(in[0], axis, k); });
    how = tuned.how;
    require_rank_at_least("hardmax", "x", x, 1);
    const Kernel k = on_device("hardmax", how, {{"x", &x}});
    const int d = normalize_axis("hardmax", axis, rank(x));
    Shape lifted(x.shape.size(), 1);
    lifted[size_t(d)] = x.shape[size_t(d)];
    const Tensor positions = reshape(arange(0, double(x.shape[size_t(d)]), 1, DType::i64, k.device), lifted);
    return cast(eq(positions, argmax(x, d, true, k), k), x.dtype, k);
}

// ---- placing by rows of indices ----

// Checks indices [..., k] against a tensor of `shape` with batch_dims shared leading axes.
static void require_nd_indices(const char* op, const Shape& shape, const Tensor& indices, int batch_dims) {
    require_rank_at_least(op, "indices", indices, 1);
    require_index(op, "indices", indices);
    const int64_t k = indices.shape.back();
    if (batch_dims < 0 || batch_dims >= rank(indices) || batch_dims + k > int64_t(shape.size())) {
        op_error(op, "indices [..., " + std::to_string(k) + "] with " + std::to_string(batch_dims) +
                         " batch axes do not fit a tensor of shape " + shape_text(shape));
    }
    for (int d = 0; d < batch_dims; ++d) {
        if (indices.shape[size_t(d)] != shape[size_t(d)]) {
            op_error(op, "the batch axes of indices and the tensor differ");
        }
    }
}

// The element offsets into a packed tensor of `shape` of the rows indices [..., k] point at, after the first
// batch_dims axes: read and checked on the host here, computed by the offsets kernel on a GPU (below).
static std::vector<int64_t> nd_offsets(const char* op, const Shape& shape, const Tensor& indices, int batch_dims) {
    const int64_t k = indices.shape.back();
    const std::vector<int64_t> raw = to_ints(indices);
    const Strides strides = contiguous_strides(shape);
    const int64_t rows = k == 0 ? numel(indices.shape) : int64_t(raw.size()) / k;
    const int64_t per_batch = product(indices.shape, size_t(batch_dims), indices.shape.size() - 1);
    std::vector<int64_t> offsets(static_cast<size_t>(rows));
    for (int64_t r = 0; r < rows; ++r) {
        int64_t offset = batch_dims > 0 ? (r / per_batch) * strides[size_t(batch_dims - 1)] : 0;
        for (int64_t j = 0; j < k; ++j) {
            const int64_t size = shape[size_t(batch_dims + j)];
            int64_t v = raw[size_t(r * k + j)];
            if (v >= size || v < -size) {
                op_error(op, "index " + std::to_string(v) + " is out of range for size " + std::to_string(size));
            }
            offset += (v < 0 ? v + size : v) * strides[size_t(batch_dims + j)];
        }
        offsets[size_t(r)] = offset;
    }
    return offsets;
}

static Tensor nd_offsets_gpu(const char* op, const Shape& shape, const Tensor& indices, int batch_dims, const Kernel& k) {
    const size_t first = size_t(batch_dims), count = size_t(indices.shape.back());
    const Strides strides = contiguous_strides(shape);
    const std::vector<int64_t> sizes(shape.begin() + int64_t(first), shape.begin() + int64_t(first + count));
    const std::vector<int64_t> steps(strides.begin() + int64_t(first), strides.begin() + int64_t(first + count));
    const int64_t per_batch = batch_dims > 0 ? product(indices.shape, first, indices.shape.size() - 1) : 0;
    const int64_t batch_stride = batch_dims > 0 ? strides[first - 1] : 0;
    return gpu_offsets(op, contiguous(indices, k), sizes, steps, per_batch, batch_stride, true, k);
}

// values (rows × inner of them) placed at the element offsets into out, a contiguous tensor on the GPU.
static void put_rows_gpu(const char* op, const Tensor& out, const Tensor& offsets, const Tensor& values, int64_t inner,
                         bool accumulate, const Kernel& k) {
    const Tensor rows = reshape(contiguous(values, k), {numel(offsets), inner});
    GpuIndexing at = by_offsets(op, out, offsets, inner);
    at.source_strides = rows.strides;
    at.source_offset = rows.offset;
    gpu_scatter(out, &rows, offsets, at, accumulate ? ScatterMode::sum : ScatterMode::assign, 0, 0, k);
}

Tensor index_put(const Tensor& x, const std::vector<Tensor>& indices, const Tensor& values, bool accumulate, Kernel how) {
    const TunedScope tuned("index_put", block_use, how, {x, values}, {{"indices", int64_t(indices.size()), false}},
                           [=](const std::vector<Tensor>& in, const Kernel& k) { index_put(in[0], indices, in[1], accumulate, k); });
    how = tuned.how;
    require_defined("index_put", "x", x);
    const Kernel k = on_device("index_put", how, {{"x", &x}, {"values", &values}});
    require_same_dtype("index_put", "x", x, "values", values);
    if (indices.empty() || int(indices.size()) > rank(x)) {
        op_error("index_put", "needs one to " + std::to_string(rank(x)) + " index tensors");
    }
    Shape picked;
    for (const Tensor& t : indices) {
        require_index("index_put", "indices", t);
        require_inputs_on("index_put", k.device, {{"indices", &t}});
        picked = broadcast_shapes("index_put", picked, t.shape);
    }
    Shape value_shape = picked;
    value_shape.insert(value_shape.end(), x.shape.begin() + int64_t(indices.size()), x.shape.end());
    const Tensor placed = broadcast_to(values, value_shape);
    const int64_t inner = product(x.shape, indices.size(), x.shape.size());
    const Strides strides = contiguous_strides(x.shape);
    Tensor out = fresh_copy(x, k);
    if (on_gpu(k)) { // the index tensors as the columns of rows of indices, turned into offsets
        std::vector<Tensor> columns;
        for (const Tensor& t : indices) {
            columns.push_back(reshape(contiguous(broadcast_to(cast(t, DType::i64, k), picked), k), {-1, 1}));
        }
        const auto count = int64_t(indices.size());
        const Tensor offsets = gpu_offsets("index_put", concat(columns, 1, k), {x.shape.begin(), x.shape.begin() + count},
                                           {strides.begin(), strides.begin() + count}, 0, 0, true, k);
        put_rows_gpu("index_put", out, offsets, placed, inner, accumulate, k);
        return out;
    }
    std::vector<int64_t> offsets(size_t(numel(picked)), 0);
    for (size_t j = 0; j < indices.size(); ++j) {
        const std::vector<int64_t> at = checked("index_put", "indices", broadcast_to(indices[j], picked), x.shape[j]);
        for (size_t r = 0; r < offsets.size(); ++r) {
            offsets[r] += at[r] * strides[j];
        }
    }
    cpu_put(out, offsets, placed, inner, accumulate, k);
    return out;
}

Tensor gather_nd(const Tensor& x, const Tensor& indices, int batch_dims, Kernel how) {
    const TunedScope tuned("gather_nd", gpu_use, how, {x, indices}, {{"batch_dims", batch_dims, false}},
                           [=](const std::vector<Tensor>& in, const Kernel& k) { gather_nd(in[0], in[1], batch_dims, k); });
    how = tuned.how;
    require_defined("gather_nd", "x", x);
    const Kernel k = on_device("gather_nd", how, {{"x", &x}, {"indices", &indices}});
    require_nd_indices("gather_nd", x.shape, indices, batch_dims);
    const size_t picked = size_t(batch_dims) + size_t(indices.shape.back());
    const int64_t inner = product(x.shape, picked, x.shape.size());
    Shape shape(indices.shape.begin(), indices.shape.end() - 1);
    shape.insert(shape.end(), x.shape.begin() + int64_t(picked), x.shape.end());
    if (on_gpu(k)) {
        const Tensor offsets = nd_offsets_gpu("gather_nd", x.shape, indices, batch_dims, k);
        const Tensor packed = contiguous(x, k);
        Tensor out = output_on({numel(offsets), inner}, x.dtype, k.device);
        gpu_gather(out, packed, offsets, by_offsets("gather_nd", packed, offsets, inner), k);
        return reshape(out, shape);
    }
    Tensor out = empty(shape, x.dtype);
    cpu_take(out, x, nd_offsets("gather_nd", x.shape, indices, batch_dims), inner, k);
    return out;
}

Tensor scatter_nd(const Tensor& x, const Tensor& indices, const Tensor& updates, bool accumulate, Kernel how) {
    const TunedScope tuned("scatter_nd", block_use, how, {x, indices, updates}, {},
                           [=](const std::vector<Tensor>& in, const Kernel& k) { scatter_nd(in[0], in[1], in[2], accumulate, k); });
    how = tuned.how;
    require_defined("scatter_nd", "x", x);
    const Kernel k = on_device("scatter_nd", how, {{"x", &x}, {"indices", &indices}, {"updates", &updates}});
    require_same_dtype("scatter_nd", "x", x, "updates", updates);
    require_nd_indices("scatter_nd", x.shape, indices, 0);
    const size_t picked = size_t(indices.shape.back());
    Shape expected(indices.shape.begin(), indices.shape.end() - 1);
    expected.insert(expected.end(), x.shape.begin() + int64_t(picked), x.shape.end());
    require_shape("scatter_nd", "updates", updates, expected);
    const int64_t inner = product(x.shape, picked, x.shape.size());
    Tensor out = fresh_copy(x, k);
    if (on_gpu(k)) {
        put_rows_gpu("scatter_nd", out, nd_offsets_gpu("scatter_nd", x.shape, indices, 0, k), updates, inner, accumulate, k);
        return out;
    }
    cpu_put(out, nd_offsets("scatter_nd", x.shape, indices, 0), updates, inner, accumulate, k);
    return out;
}

Tensor scatter_nd(const Tensor& indices, const Tensor& updates, const Shape& shape, Kernel how) {
    const TunedScope tuned("scatter_nd_new", block_use, how, {indices, updates}, {},
                           [=](const std::vector<Tensor>& in, const Kernel& k) { scatter_nd(in[0], in[1], shape, k); });
    how = tuned.how;
    require_defined("scatter_nd", "updates", updates);
    const Kernel k = on_device("scatter_nd", how, {{"indices", &indices}, {"updates", &updates}});
    return scatter_nd(full_on(shape, 0, updates.dtype, k.device), indices, updates, true, k);
}

// ---- scatters into views: copies, so every device runs them ----

// x with src copied over view(out) of a fresh copy: the scatters of the views in movement.hpp.
template <class View>
static Tensor scatter_into_view(const char* op, const Tensor& x, const Tensor& src, const Kernel& how, View view) {
    require_defined(op, "x", x);
    require_same_dtype(op, "x", x, "src", src);
    const Kernel k = on_device(op, how, {{"x", &x}, {"src", &src}});
    Tensor out = fresh_copy(x, k);
    const Tensor target = view(out);
    if (target.shape != src.shape) {
        op_error(op, "src " + shape_text(src.shape) + " must have the shape of the part it replaces, " +
                         shape_text(target.shape));
    }
    if (numel(target) > 0) {
        unary_into(UnaryOp::copy, target, src, k);
    }
    return out;
}

Tensor slice_scatter(const Tensor& x, const Tensor& src, int axis, int64_t start, int64_t end, int64_t step, Kernel how) {
    const TunedScope tuned("slice_scatter", gpu_use, how, {x, src}, {{"axis", axis, false}},
                           [=](const std::vector<Tensor>& in, const Kernel& k) { slice_scatter(in[0], in[1], axis, start, end, step, k); });
    how = tuned.how;
    return scatter_into_view("slice_scatter", x, src, how, [&](const Tensor& o) { return slice(o, axis, start, end, step); });
}

Tensor select_scatter(const Tensor& x, const Tensor& src, int axis, int64_t index, Kernel how) {
    const TunedScope tuned("select_scatter", gpu_use, how, {x, src}, {{"axis", axis, false}},
                           [=](const std::vector<Tensor>& in, const Kernel& k) { select_scatter(in[0], in[1], axis, index, k); });
    how = tuned.how;
    return scatter_into_view("select_scatter", x, src, how, [&](const Tensor& o) { return select(o, axis, index); });
}

Tensor diagonal_scatter(const Tensor& x, const Tensor& src, int64_t offset, int axis0, int axis1, Kernel how) {
    const TunedScope tuned("diagonal_scatter", gpu_use, how, {x, src}, {},
                           [=](const std::vector<Tensor>& in, const Kernel& k) { diagonal_scatter(in[0], in[1], offset, axis0, axis1, k); });
    how = tuned.how;
    return scatter_into_view("diagonal_scatter", x, src, how,
                             [&](const Tensor& o) { return diagonal(o, offset, axis0, axis1); });
}

// ---- masks: results whose size depends on the values ----

// The row-major positions where mask, broadcast to shape, is true (the CPU path).
static std::vector<int64_t> true_positions(const Tensor& mask, const Shape& shape) {
    std::vector<int64_t> positions;
    const std::vector<int64_t> flags = to_ints(broadcast_to(mask, shape));
    for (size_t i = 0; i < flags.size(); ++i) {
        if (flags[i] != 0) {
            positions.push_back(int64_t(i));
        }
    }
    return positions;
}

Tensor masked_select(const Tensor& x, const Tensor& mask, Kernel how) {
    const TunedScope tuned("masked_select", threads_use, how, {x, mask}, {},
                           [=](const std::vector<Tensor>& in, const Kernel& k) { masked_select(in[0], in[1], k); });
    how = tuned.how;
    require_defined("masked_select", "x", x);
    require_dtype("masked_select", "mask", mask, {DType::boolean});
    const Kernel k = on_device("masked_select", how, {{"x", &x}, {"mask", &mask}});
    const Shape shape = broadcast_shapes("masked_select", x.shape, mask.shape);
    if (on_gpu(k)) {
        const Tensor flags = reshape(contiguous(broadcast_to(mask, shape), k), {-1});
        int64_t count = 0;
        const Tensor place = running_count(flags, count, k, true);
        Tensor out = output_on({count}, x.dtype, k.device);
        gpu_compact(0, out, flags, place, reshape(contiguous(broadcast_to(x, shape), k), {-1}), shape, k);
        return out;
    }
    const std::vector<int64_t> positions = true_positions(mask, shape);
    Tensor out = empty({int64_t(positions.size())}, x.dtype);
    cpu_take(out, broadcast_to(x, shape), positions, 1, k);
    return out;
}

Tensor masked_scatter(const Tensor& x, const Tensor& mask, const Tensor& source, Kernel how) {
    const TunedScope tuned("masked_scatter", block_use, how, {x, mask, source}, {},
                           [=](const std::vector<Tensor>& in, const Kernel& k) { masked_scatter(in[0], in[1], in[2], k); });
    how = tuned.how;
    require_defined("masked_scatter", "x", x);
    require_dtype("masked_scatter", "mask", mask, {DType::boolean});
    const Kernel k = on_device("masked_scatter", how, {{"x", &x}, {"mask", &mask}, {"source", &source}});
    require_same_dtype("masked_scatter", "x", x, "source", source);
    if (broadcast_shapes("masked_scatter", x.shape, mask.shape) != x.shape) {
        op_error("masked_scatter", "mask " + shape_text(mask.shape) + " must broadcast to x " + shape_text(x.shape));
    }
    const auto require_enough = [&](int64_t selected) {
        if (selected > numel(source)) {
            op_error("masked_scatter", "the mask selects " + std::to_string(selected) + " elements, source has only " +
                                           std::to_string(numel(source)));
        }
    };
    if (on_gpu(k)) { // element i takes source[(true flags up to and including i) - 1] where its flag is true
        const Tensor flags = reshape(contiguous(broadcast_to(mask, x.shape), k), {-1});
        int64_t count = 0;
        const Tensor place = running_count(flags, count, k);
        require_enough(count);
        if (count == 0) {
            return fresh_copy(x, k);
        }
        const Tensor from = maximum(sub(place, scalar_on(1, DType::i64, k.device), k), scalar_on(0, DType::i64, k.device), k);
        const Tensor values = reshape(contiguous(source, k), {-1});
        Tensor picked = output_on({numel(x)}, x.dtype, k.device);
        gpu_gather(picked, values, from, along_axis("masked_scatter", values, 0, from, false), k);
        return where(reshape(flags, x.shape), reshape(picked, x.shape), x, k);
    }
    const std::vector<int64_t> positions = true_positions(mask, x.shape);
    require_enough(int64_t(positions.size()));
    Tensor out = fresh_copy(x, k);
    cpu_put(out, positions, slice(reshape(source, {-1}), 0, 0, int64_t(positions.size())), 1, false, k);
    return out;
}

Tensor nonzero(const Tensor& x, Kernel how) {
    const TunedScope tuned("nonzero", gpu_use, how, {x}, {},
                           [=](const std::vector<Tensor>& in, const Kernel& k) { nonzero(in[0], k); });
    how = tuned.how;
    require_defined("nonzero", "x", x);
    const Kernel k = on_device("nonzero", how, {{"x", &x}});
    // A bool x is already the mask: no cast, no copy when it is contiguous.
    const Tensor flags = reshape(contiguous(x.dtype == DType::boolean ? x : cast(x, DType::boolean, k), k), {-1});
    if (on_gpu(k)) {
        int64_t count = 0;
        const Tensor place = running_count(flags, count, k, true);
        Tensor out = output_on({count, int64_t(rank(x))}, DType::i64, k.device);
        gpu_compact(2, out, flags, place, place, x.shape, k); // each selected element's coordinates
        return out;
    }
    std::vector<int64_t> coordinates;
    int64_t count = 0;
    const std::vector<int64_t> values = to_ints(flags);
    for (size_t i = 0; i < values.size(); ++i) {
        if (values[i] == 0) {
            continue;
        }
        ++count;
        const size_t first = coordinates.size();
        coordinates.resize(first + x.shape.size());
        int64_t rest = int64_t(i);
        for (int d = rank(x) - 1; d >= 0; --d) {
            coordinates[first + size_t(d)] = rest % x.shape[size_t(d)];
            rest /= x.shape[size_t(d)];
        }
    }
    return int_tensor(coordinates, {count, int64_t(rank(x))});
}

// Sorted (NaN last, each NaN its own value, as cpu_unique), then: a flag where a new value starts, their
// running count (each sorted element's group), the starts compacted (values, and counts from their
// positions), and the groups scattered back to the original order (inverse).
static UniqueResult unique_gpu(const Tensor& x, const Kernel& k) {
    const int64_t n = numel(x);
    UniqueResult r;
    if (n == 0) {
        r.values = output_on({0}, x.dtype, k.device);
        r.inverse = output_on(x.shape, DType::i64, k.device);
        r.counts = output_on({0}, DType::i64, k.device);
        return r;
    }
    const SortResult sorted = sort(reshape(contiguous(x, k), {-1}), 0, false, k);
    const Tensor starts_here = concat({full_on({1}, 1, DType::boolean, k.device),
                                       ne(slice(sorted.values, 0, 1, n), slice(sorted.values, 0, 0, n - 1), k)},
                                      0, k);
    int64_t count = 0;
    const Tensor group = running_count(starts_here, count, k);
    r.values = output_on({count}, x.dtype, k.device);
    gpu_compact(0, r.values, starts_here, group, sorted.values, {n}, k);
    Tensor first = output_on({count}, DType::i64, k.device);
    gpu_compact(1, first, starts_here, group, group, {n}, k);
    const Tensor next = concat({slice(first, 0, 1, count), full_on({1}, double(n), DType::i64, k.device)}, 0, k);
    r.counts = sub(next, first, k);
    const Tensor inverse = output_on({n}, DType::i64, k.device);
    const Tensor ids = sub(group, scalar_on(1, DType::i64, k.device), k);
    GpuIndexing at = along_axis("unique", inverse, 0, sorted.indices, false);
    at.source_strides = ids.strides;
    gpu_scatter(inverse, &ids, sorted.indices, at, ScatterMode::assign, 0, 0, k);
    r.inverse = reshape(inverse, x.shape);
    return r;
}

UniqueResult unique(const Tensor& x, Kernel how) {
    const TunedScope tuned("unique", block_use, how, {x}, {},
                           [=](const std::vector<Tensor>& in, const Kernel& k) { unique(in[0], k); });
    how = tuned.how;
    require_defined("unique", "x", x);
    const Kernel k = on_device("unique", how, {{"x", &x}});
    if (on_gpu(k)) {
        return unique_gpu(x, k);
    }
    UniqueResult r;
    cpu_unique(x, r.values, r.inverse, r.counts);
    return r;
}

} // namespace mensurflow

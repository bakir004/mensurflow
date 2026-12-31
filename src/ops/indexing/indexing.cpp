// The indexing controllers: they read and check the index tensors, turn them into element offsets, and call
// the CPU primitives (cpu_scatter, cpu_take, cpu_put, cpu_unique). The three view scatters are copies into
// views and run on every device.
#include <mensurflow/elementwise.hpp>
#include <mensurflow/indexing.hpp>
#include <mensurflow/movement.hpp>
#include <mensurflow/reduction.hpp>

#include "backends/cpu/backend.hpp"
#include "ops/elementwise/elementwise.hpp"
#include "ops/ops.hpp"
#include "ops/tuned.hpp"
#include "tensor/tensor.hpp"

#include <cmath>
#include <string>

namespace mensurflow {

static Kernel cpu_only(const char* op, const Kernel& how, std::initializer_list<NamedInput> inputs) {
    Kernel k = how;
    k.device = op_device(op, how.device, inputs);
    if (k.device.kind != DeviceKind::cpu) {
        not_implemented(op, k.device);
    }
    return k;
}

// The values of an index tensor, each in [-size, size) (negative: from the end) or, when !wrap, [0, size).
static std::vector<int64_t> checked(const char* op, const char* name, const Tensor& t, int64_t size, bool wrap = true) {
    require_dtype(op, name, t, {DType::i32, DType::i64});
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

Tensor arange(double start, double end, double step, DType dtype) {
    if (step == 0 || !std::isfinite(start) || !std::isfinite(end) || !std::isfinite(step)) {
        op_error("arange", "needs finite start and end and a nonzero step");
    }
    const int64_t count = std::max<int64_t>(0, int64_t(std::ceil((end - start) / step)));
    if (dtype == DType::f32) {
        std::vector<float> v(static_cast<size_t>(count));
        for (int64_t i = 0; i < count; ++i) {
            v[size_t(i)] = float(start + double(i) * step);
        }
        return tensor(v, {count});
    }
    if (dtype == DType::boolean) {
        op_error("arange", "makes f32, i32 or i64 values");
    }
    std::vector<int64_t> v(static_cast<size_t>(count));
    for (int64_t i = 0; i < count; ++i) {
        v[size_t(i)] = int64_t(start + double(i) * step);
    }
    return int_tensor(v, {count}, dtype);
}

Tensor arange(double end, DType dtype) { return arange(0, end, 1, dtype); }

Tensor one_hot(const Tensor& indices, int64_t classes, Kernel how) {
    const TunedScope tuned("one_hot", no_use, how, {indices}, {{"classes", classes, false}},
                           [=](const std::vector<Tensor>& in, const Kernel& k) { one_hot(in[0], classes, k); });
    how = tuned.how;
    cpu_only("one_hot", how, {{"indices", &indices}});
    if (classes < 1) {
        op_error("one_hot", "needs at least one class");
    }
    const std::vector<int64_t> index = checked("one_hot", "indices", indices, classes, false);
    Shape shape = indices.shape;
    shape.push_back(classes);
    Tensor out = zeros(shape, DType::i64);
    std::vector<int64_t> offsets(index.size());
    for (size_t i = 0; i < index.size(); ++i) {
        offsets[i] = int64_t(i) * classes + index[i];
    }
    cpu_put(out, offsets, full({int64_t(index.size())}, 1, DType::i64), 1, false, how);
    return out;
}

Tensor embedding(const Tensor& weight, const Tensor& indices, Kernel how) {
    const TunedScope tuned("embedding", gpu_use, how, {weight, indices}, {},
                           [=](const std::vector<Tensor>& in, const Kernel& k) { embedding(in[0], in[1], k); });
    how = tuned.how;
    cpu_only("embedding", how, {{"weight", &weight}, {"indices", &indices}});
    if (rank(weight) != 2) {
        op_error("embedding", "weight must be [V, D], got " + shape_text(weight.shape));
    }
    const std::vector<int64_t> index = checked("embedding", "indices", indices, weight.shape[0], false);
    const int64_t width = weight.shape[1];
    std::vector<int64_t> offsets(index.size());
    for (size_t i = 0; i < index.size(); ++i) {
        offsets[i] = index[i] * width;
    }
    Shape shape = indices.shape;
    shape.push_back(width);
    Tensor out = empty(shape, weight.dtype);
    cpu_take(out, weight, offsets, width, how);
    return out;
}

Tensor hardmax(const Tensor& x, int axis, Kernel how) {
    const TunedScope tuned("hardmax", cpu_simd_use, how, {x}, {{"axis", axis, false}},
                           [=](const std::vector<Tensor>& in, const Kernel& k) { hardmax(in[0], axis, k); });
    how = tuned.how;
    require_rank_at_least("hardmax", "x", x, 1);
    const Kernel k = cpu_only("hardmax", how, {{"x", &x}});
    const int d = normalize_axis("hardmax", axis, rank(x));
    const std::vector<int64_t> best = to_ints(argmax(x, d, false, k));
    const int64_t size = x.shape[size_t(d)], inner = product(x.shape, size_t(d) + 1, x.shape.size());
    Tensor out = zeros(x.shape, x.dtype);
    std::vector<int64_t> offsets(best.size());
    for (size_t i = 0; i < best.size(); ++i) {
        const int64_t outer = int64_t(i) / inner, within = int64_t(i) % inner;
        offsets[i] = (outer * size + best[i]) * inner + within;
    }
    cpu_put(out, offsets, full({int64_t(best.size())}, 1, x.dtype), 1, false, how);
    return out;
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
    const Kernel k = cpu_only(op, how, {{"x", &x}, {"index", &index}, {"src", &src}});
    require_same_dtype(op, "x", x, "src", src);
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
    const std::vector<int64_t> where = checked(op, "index", index, x.shape[size_t(d)]);
    Tensor out = fresh_copy(x, k);
    cpu_scatter(out, d, where, index.shape, src, mode, include_self);
    return out;
}

Tensor scatter(const Tensor& x, int axis, const Tensor& index, const Tensor& src, Kernel how) {
    const TunedScope tuned("scatter", no_use, how, {x, index, src}, {{"axis", axis, false}},
                           [=](const std::vector<Tensor>& in, const Kernel& k) { scatter(in[0], axis, in[1], in[2], k); });
    how = tuned.how;
    return scatter_along("scatter", x, axis, index, src, ScatterMode::assign, true, how);
}

Tensor scatter(const Tensor& x, int axis, const Tensor& index, float value, Kernel how) {
    const TunedScope tuned("scatter_value", no_use, how, {x, index}, {{"axis", axis, false}},
                           [=](const std::vector<Tensor>& in, const Kernel& k) { scatter(in[0], axis, in[1], value, k); });
    how = tuned.how;
    require_defined("scatter", "x", x);
    return scatter_along("scatter", x, axis, index, full(index.shape, value, x.dtype), ScatterMode::assign, true, how);
}

Tensor scatter_reduce(const Tensor& x, int axis, const Tensor& index, const Tensor& src, ScatterReduction reduce,
                      bool include_self, Kernel how) {
    const TunedScope tuned("scatter_reduce", no_use, how, {x, index, src}, {{"axis", axis, false}, {"reduce", int64_t(reduce), false}},
                           [=](const std::vector<Tensor>& in, const Kernel& k) { scatter_reduce(in[0], axis, in[1], in[2], reduce, include_self, k); });
    how = tuned.how;
    return scatter_along("scatter_reduce", x, axis, index, src, mode_of(reduce), include_self, how);
}

Tensor index_put(const Tensor& x, const std::vector<Tensor>& indices, const Tensor& values, bool accumulate, Kernel how) {
    const TunedScope tuned("index_put", no_use, how, {x, values}, {{"indices", int64_t(indices.size()), false}},
                           [=](const std::vector<Tensor>& in, const Kernel& k) { index_put(in[0], indices, in[1], accumulate, k); });
    how = tuned.how;
    require_defined("index_put", "x", x);
    const Kernel k = cpu_only("index_put", how, {{"x", &x}, {"values", &values}});
    require_same_dtype("index_put", "x", x, "values", values);
    if (indices.empty() || int(indices.size()) > rank(x)) {
        op_error("index_put", "needs one to " + std::to_string(rank(x)) + " index tensors");
    }
    Shape picked;
    for (const Tensor& t : indices) {
        picked = broadcast_shapes("index_put", picked, t.shape);
    }
    const Strides strides = contiguous_strides(x.shape);
    std::vector<int64_t> offsets(size_t(numel(picked)), 0);
    for (size_t j = 0; j < indices.size(); ++j) {
        const std::vector<int64_t> where = checked("index_put", "indices", broadcast_to(indices[j], picked), x.shape[j]);
        for (size_t r = 0; r < offsets.size(); ++r) {
            offsets[r] += where[r] * strides[j];
        }
    }
    Shape value_shape = picked;
    value_shape.insert(value_shape.end(), x.shape.begin() + int64_t(indices.size()), x.shape.end());
    Tensor out = fresh_copy(x, k);
    cpu_put(out, offsets, broadcast_to(values, value_shape), product(x.shape, indices.size(), x.shape.size()), accumulate, how);
    return out;
}

// x with src copied over view(out) of a fresh copy: the scatters of the views in movement.hpp.
template <class View>
static Tensor scatter_into_view(const char* op, const Tensor& x, const Tensor& src, const Kernel& how, View view) {
    require_defined(op, "x", x);
    require_same_dtype(op, "x", x, "src", src);
    Kernel k = how;
    k.device = op_device(op, how.device, {{"x", &x}, {"src", &src}});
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

// The row-major positions where mask, broadcast to shape, is true.
static std::vector<int64_t> true_positions(const char* op, const Tensor& mask, const Shape& shape) {
    require_dtype(op, "mask", mask, {DType::boolean});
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
    const TunedScope tuned("masked_select", cpu_use, how, {x, mask}, {},
                           [=](const std::vector<Tensor>& in, const Kernel& k) { masked_select(in[0], in[1], k); });
    how = tuned.how;
    require_defined("masked_select", "x", x);
    cpu_only("masked_select", how, {{"x", &x}, {"mask", &mask}});
    const Shape shape = broadcast_shapes("masked_select", x.shape, mask.shape);
    const std::vector<int64_t> positions = true_positions("masked_select", mask, shape);
    Tensor out = empty({int64_t(positions.size())}, x.dtype);
    cpu_take(out, broadcast_to(x, shape), positions, 1, how);
    return out;
}

Tensor masked_scatter(const Tensor& x, const Tensor& mask, const Tensor& source, Kernel how) {
    const TunedScope tuned("masked_scatter", no_use, how, {x, mask, source}, {},
                           [=](const std::vector<Tensor>& in, const Kernel& k) { masked_scatter(in[0], in[1], in[2], k); });
    how = tuned.how;
    require_defined("masked_scatter", "x", x);
    const Kernel k = cpu_only("masked_scatter", how, {{"x", &x}, {"mask", &mask}, {"source", &source}});
    require_same_dtype("masked_scatter", "x", x, "source", source);
    if (broadcast_shapes("masked_scatter", x.shape, mask.shape) != x.shape) {
        op_error("masked_scatter", "mask " + shape_text(mask.shape) + " must broadcast to x " + shape_text(x.shape));
    }
    const std::vector<int64_t> positions = true_positions("masked_scatter", mask, x.shape);
    if (int64_t(positions.size()) > numel(source)) {
        op_error("masked_scatter", "the mask selects " + std::to_string(positions.size()) + " elements, source has only " +
                                       std::to_string(numel(source)));
    }
    Tensor out = fresh_copy(x, k);
    cpu_put(out, positions, slice(reshape(source, {-1}), 0, 0, int64_t(positions.size())), 1, false, how);
    return out;
}

Tensor nonzero(const Tensor& x, Kernel how) {
    const TunedScope tuned("nonzero", cpu_simd_use, how, {x}, {},
                           [=](const std::vector<Tensor>& in, const Kernel& k) { nonzero(in[0], k); });
    how = tuned.how;
    require_defined("nonzero", "x", x);
    const Kernel k = cpu_only("nonzero", how, {{"x", &x}});
    const std::vector<int64_t> flags = to_ints(cast(x, DType::boolean, k));
    std::vector<int64_t> coordinates;
    int64_t count = 0;
    for (size_t i = 0; i < flags.size(); ++i) {
        if (flags[i] == 0) {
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

// The element offsets into a packed tensor of `shape` of the rows indices [..., k] point at, after the first
// batch_dims axes (shared by indices and the tensor).
static std::vector<int64_t> nd_offsets(const char* op, const Shape& shape, const Tensor& indices, int batch_dims) {
    require_rank_at_least(op, "indices", indices, 1);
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
    require_dtype(op, "indices", indices, {DType::i32, DType::i64});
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

Tensor gather_nd(const Tensor& x, const Tensor& indices, int batch_dims, Kernel how) {
    const TunedScope tuned("gather_nd", cpu_use, how, {x, indices}, {{"batch_dims", batch_dims, false}},
                           [=](const std::vector<Tensor>& in, const Kernel& k) { gather_nd(in[0], in[1], batch_dims, k); });
    how = tuned.how;
    require_defined("gather_nd", "x", x);
    cpu_only("gather_nd", how, {{"x", &x}, {"indices", &indices}});
    const std::vector<int64_t> offsets = nd_offsets("gather_nd", x.shape, indices, batch_dims);
    const size_t picked = size_t(batch_dims) + size_t(indices.shape.back());
    Shape shape(indices.shape.begin(), indices.shape.end() - 1);
    shape.insert(shape.end(), x.shape.begin() + int64_t(picked), x.shape.end());
    Tensor out = empty(shape, x.dtype);
    cpu_take(out, x, offsets, product(x.shape, picked, x.shape.size()), how);
    return out;
}

Tensor scatter_nd(const Tensor& x, const Tensor& indices, const Tensor& updates, bool accumulate, Kernel how) {
    const TunedScope tuned("scatter_nd", no_use, how, {x, indices, updates}, {},
                           [=](const std::vector<Tensor>& in, const Kernel& k) { scatter_nd(in[0], in[1], in[2], accumulate, k); });
    how = tuned.how;
    require_defined("scatter_nd", "x", x);
    const Kernel k = cpu_only("scatter_nd", how, {{"x", &x}, {"indices", &indices}, {"updates", &updates}});
    require_same_dtype("scatter_nd", "x", x, "updates", updates);
    const std::vector<int64_t> offsets = nd_offsets("scatter_nd", x.shape, indices, 0);
    const size_t picked = size_t(indices.shape.back());
    Shape expected(indices.shape.begin(), indices.shape.end() - 1);
    expected.insert(expected.end(), x.shape.begin() + int64_t(picked), x.shape.end());
    require_shape("scatter_nd", "updates", updates, expected);
    Tensor out = fresh_copy(x, k);
    cpu_put(out, offsets, updates, product(x.shape, picked, x.shape.size()), accumulate, how);
    return out;
}

Tensor scatter_nd(const Tensor& indices, const Tensor& updates, const Shape& shape, Kernel how) {
    const TunedScope tuned("scatter_nd_new", no_use, how, {indices, updates}, {},
                           [=](const std::vector<Tensor>& in, const Kernel& k) { scatter_nd(in[0], in[1], shape, k); });
    how = tuned.how;
    require_defined("scatter_nd", "updates", updates);
    return scatter_nd(zeros(shape, updates.dtype), indices, updates, true, how);
}

UniqueResult unique(const Tensor& x, Kernel how) {
    const TunedScope tuned("unique", no_use, how, {x}, {},
                           [=](const std::vector<Tensor>& in, const Kernel& k) { unique(in[0], k); });
    how = tuned.how;
    require_defined("unique", "x", x);
    cpu_only("unique", how, {{"x", &x}});
    UniqueResult r;
    cpu_unique(x, r.values, r.inverse, r.counts);
    return r;
}

} // namespace mensurflow

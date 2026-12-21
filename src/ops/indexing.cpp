// Validation, dispatch and autograd for one-hot labels, embedding lookup/scatter-add, arange, the
// scatter family, index_put, the *_scatter ops, boolean masks, nonzero and hardmax; and from the
// 2026-12-01 plan gather_nd, scatter_nd and unique.
#include "mensurflow/ops/indexing.hpp"

#include "backends/cpu/ops/indexing/scatter.hpp"
#include "core/autograd.hpp"
#include "core/dispatcher.hpp"
#include "mensurflow/ops/elementwise.hpp"
#include "mensurflow/ops/movement.hpp"
#include "mensurflow/ops/sort.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

namespace mensurflow {

namespace {

void require_indices(const Tensor& indices, const char* op) {
    if (!indices.defined()) {
        throw std::invalid_argument(std::string(op) + ": undefined indices");
    }
    if (indices.dtype() != DType::I64) {
        throw std::invalid_argument(std::string(op) + ": indices must have I64 dtype");
    }
}

void require_float(const Tensor& values, const Tensor& indices, const char* op) {
    if (!values.defined()) {
        throw std::invalid_argument(std::string(op) + ": undefined input");
    }
    if (values.dtype() != DType::F32) {
        throw std::invalid_argument(std::string(op) + ": only F32 values are supported");
    }
    if (values.device() != indices.device()) {
        throw std::invalid_argument(std::string(op) + ": tensors must be on the same device");
    }
}

void validate_indices(const Tensor& indices, std::int64_t limit, const char* op) {
    // Validate outside the kernel: throwing from inside an OpenMP loop is not supported.
    for (const std::int64_t index : indices.to_vector<std::int64_t>()) {
        if (index < 0 || index >= limit) {
            throw std::invalid_argument(std::string(op) + ": index " + std::to_string(index) +
                                        " is out of range [0, " + std::to_string(limit) + ")");
        }
    }
}

} // namespace

Tensor one_hot(const Tensor& indices, std::int64_t num_classes, Execution execution) {
    require_indices(indices, "one_hot");
    if (num_classes <= 0) {
        throw std::invalid_argument("one_hot: num_classes must be positive");
    }
    validate_indices(indices, num_classes, "one_hot");
    Shape shape = indices.shape();
    shape.push_back(num_classes);
    Tensor out = Tensor::empty(shape, DType::I64, indices.device());
    // Dispatch even an empty tensor so unsupported execution requests still fail.
    detail::dispatch(detail::OpId::OneHot, {{indices.contiguous()}, {out}}, execution);
    return out;
}

Tensor embedding(const Tensor& weight, const Tensor& indices, Execution execution) {
    require_indices(indices, "embedding");
    require_float(weight, indices, "embedding");
    if (weight.dim() != 2) {
        throw std::invalid_argument("embedding: weight must be a two-dimensional table");
    }
    validate_indices(indices, weight.size(0), "embedding");
    Shape shape = indices.shape();
    shape.push_back(weight.size(1));
    Tensor out = Tensor::empty(shape, weight.dtype(), weight.device());
    detail::dispatch(detail::OpId::Embedding, {{weight.contiguous(), indices.contiguous()}, {out}},
                     execution);
    if (weight.requires_grad() && detail::autograd::enabled()) {
        // Tensor copies share storage. Save independent IDs so edits after forward cannot move
        // gradients into different rows when backward eventually runs.
        const Tensor saved_indices = Tensor::from_vector(indices.to_vector<std::int64_t>(),
                                                         indices.shape(), indices.device());
        detail::AutogradAccess::record(
            out, {weight}, [weight, saved_indices, execution](const Tensor& gradient) {
                detail::autograd::NoGradGuard guard;
                detail::autograd::propagate(
                    weight, embedding_backward(gradient, saved_indices, weight.size(0), execution));
            });
    }
    return out;
}

Tensor embedding_backward(const Tensor& gradient, const Tensor& indices,
                          std::int64_t num_embeddings, Execution execution) {
    require_indices(indices, "embedding_backward");
    require_float(gradient, indices, "embedding_backward");
    if (num_embeddings < 0) {
        throw std::invalid_argument("embedding_backward: num_embeddings must be non-negative");
    }
    if (gradient.dim() != indices.dim() + 1) {
        throw std::invalid_argument("embedding_backward: gradient rank must be indices rank + 1");
    }
    for (int d = 0; d < indices.dim(); ++d) {
        if (gradient.size(d) != indices.size(d)) {
            throw std::invalid_argument(
                "embedding_backward: gradient shape does not match indices");
        }
    }
    validate_indices(indices, num_embeddings, "embedding_backward");
    Tensor out = Tensor::empty({num_embeddings, gradient.size(-1)}, DType::F32, gradient.device());
    detail::dispatch(detail::OpId::EmbeddingBackward,
                     {{gradient.contiguous(), indices.contiguous()}, {out}}, execution);
    return out;
}

// ---- arange ----------------------------------------------------------------------------------

Tensor arange(double start, double end, double step, DType dtype, Execution execution) {
    if (!std::isfinite(start) || !std::isfinite(end) || !std::isfinite(step)) {
        throw std::invalid_argument("arange: start, end and step must be finite");
    }
    if (step == 0.0) {
        throw std::invalid_argument("arange: step must be nonzero");
    }
    if ((end - start) * step < 0.0) {
        throw std::invalid_argument("arange: step " + std::to_string(step) +
                                    " does not lead from " + std::to_string(start) + " to " +
                                    std::to_string(end));
    }
    if (dtype != DType::F32 && dtype != DType::I64) {
        throw std::invalid_argument(std::string("arange: dtype must be f32 or i64, got ") +
                                    dtype_name(dtype));
    }
    if (dtype == DType::I64 &&
        (std::trunc(start) != start || std::trunc(end) != end || std::trunc(step) != step)) {
        throw std::invalid_argument("arange: i64 needs integral start, end and step");
    }
    const double count = std::ceil((end - start) / step);
    if (count > 9.0e15) {
        throw std::invalid_argument("arange: too many elements");
    }
    Tensor out = Tensor::empty({static_cast<std::int64_t>(count)}, dtype);
    detail::OpArgs args{{}, {out}};
    args.range_start = start;
    args.range_step = step;
    detail::dispatch(detail::OpId::Arange, args, execution);
    return out;
}

Tensor arange(double end, DType dtype, Execution execution) {
    return arange(0.0, end, 1.0, dtype, execution);
}

// ---- scatter family --------------------------------------------------------------------------

namespace {

void require_values(const Tensor& t, const Tensor& like, const char* op, const char* what) {
    if (!t.defined()) {
        throw std::invalid_argument(std::string(op) + ": undefined " + what);
    }
    if (t.dtype() != DType::F32) {
        throw std::invalid_argument(std::string(op) + ": " + what + " must be F32, got " +
                                    dtype_name(t.dtype()));
    }
    if (t.device() != like.device()) {
        throw std::invalid_argument(std::string(op) + ": tensors must be on the same device");
    }
}

int checked_axis(int axis, int ndim, const char* op) {
    const int out = axis < 0 ? axis + ndim : axis;
    if (ndim == 0 || out < 0 || out >= ndim) {
        throw std::invalid_argument(std::string(op) + ": axis " + std::to_string(axis) +
                                    " is out of range for a " + std::to_string(ndim) + "-d tensor");
    }
    return out;
}

Tensor copy_of(const Tensor& t) {
    Tensor copy = Tensor::empty(t.shape(), t.dtype(), t.device());
    copy.copy_from(t);
    return copy;
}

// A float32 0/1 tensor of a Bool mask.
Tensor as_float(const Tensor& mask) {
    const Tensor one = Tensor::ones({}, DType::F32, mask.device());
    const Tensor zero = Tensor::zeros({}, DType::F32, mask.device());
    return where(mask, one, zero);
}

// The gradient of src for a scatter whose index covers only the leading part of src: the gathered
// gradient, padded with zeros to src's shape.
Tensor src_gradient(const Tensor& gathered, const Shape& src_shape) {
    if (gathered.shape() == src_shape) {
        return gathered;
    }
    std::vector<std::int64_t> padding;
    for (std::size_t d = src_shape.size(); d-- > 0;) {
        padding.insert(padding.end(), {0, src_shape[d] - gathered.size(static_cast<int>(d))});
    }
    return pad(gathered, padding);
}

// Validates a scatter (index rank and sizes, index values) and returns the normalized axis.
int check_scatter(const Tensor& x, int axis, const Tensor& index, const Tensor& src,
                  const char* op) {
    require_values(x, x, op, "input");
    require_indices(index, op);
    require_values(src, x, op, "src");
    if (index.device() != x.device()) {
        throw std::invalid_argument(std::string(op) + ": tensors must be on the same device");
    }
    const int dim = checked_axis(axis, x.dim(), op);
    if (index.dim() != x.dim() || src.dim() != x.dim()) {
        throw std::invalid_argument(std::string(op) + ": input " + to_string(x.shape()) +
                                    ", index " + to_string(index.shape()) + " and src " +
                                    to_string(src.shape()) + " must have the same rank");
    }
    for (int d = 0; d < x.dim(); ++d) {
        if (index.size(d) > src.size(d) || (d != dim && index.size(d) > x.size(d))) {
            throw std::invalid_argument(std::string(op) + ": index " + to_string(index.shape()) +
                                        " is larger than src " + to_string(src.shape()) +
                                        " or input " + to_string(x.shape()) + " in dimension " +
                                        std::to_string(d));
        }
    }
    validate_indices(index, x.size(dim), op);
    return dim;
}

Tensor run_scatter(detail::OpId op, const Tensor& x, int dim, const Tensor& index,
                   const Tensor& src, cpu::ScatterReduce reduce, bool include_self,
                   Execution execution) {
    Tensor out = Tensor::empty(x.shape(), x.dtype(), x.device());
    if (out.numel() == 0) {
        return out;
    }
    detail::OpArgs args{{x.contiguous(), index.contiguous(), src.contiguous()}, {out}};
    args.axis = dim;
    args.reduction = static_cast<int>(reduce);
    args.include_self = include_self;
    detail::dispatch(op, args, execution);
    return out;
}

} // namespace

Tensor scatter(const Tensor& x, int axis, const Tensor& index, const Tensor& src,
               Execution execution) {
    const int dim = check_scatter(x, axis, index, src, "scatter");
    Tensor out = run_scatter(detail::OpId::Scatter, x, dim, index, src, cpu::ScatterReduce::Assign,
                             true, execution);
    if (detail::autograd::enabled() && (x.requires_grad() || src.requires_grad())) {
        const Tensor saved = copy_of(index);
        detail::AutogradAccess::record(
            out, {x, src}, [x, src, saved, dim, execution](const Tensor& g) {
                detail::autograd::NoGradGuard guard;
                if (x.requires_grad()) { // the written elements no longer depend on x
                    detail::autograd::propagate(x, scatter(g, dim, saved, 0.0f, execution));
                }
                if (src.requires_grad()) {
                    detail::autograd::propagate(src,
                                                src_gradient(gather(g, saved, dim), src.shape()));
                }
            });
    }
    return out;
}

Tensor scatter(const Tensor& x, int axis, const Tensor& index, float value, Execution execution) {
    require_values(x, x, "scatter", "input");
    require_indices(index, "scatter");
    return scatter(x, axis, index, Tensor::full(index.shape(), value, DType::F32, x.device()),
                   execution);
}

Tensor scatter_reduce(const Tensor& x, int axis, const Tensor& index, const Tensor& src,
                      ScatterReduction reduce, bool include_self, Execution execution) {
    const int dim = check_scatter(x, axis, index, src, "scatter_reduce");
    const cpu::ScatterReduce kernel_reduce = [reduce] {
        switch (reduce) {
        case ScatterReduction::Sum:
            return cpu::ScatterReduce::Sum;
        case ScatterReduction::Prod:
            return cpu::ScatterReduce::Prod;
        case ScatterReduction::Mean:
            return cpu::ScatterReduce::Mean;
        case ScatterReduction::Amax:
            return cpu::ScatterReduce::Amax;
        case ScatterReduction::Amin:
            return cpu::ScatterReduce::Amin;
        }
        throw std::invalid_argument("scatter_reduce: invalid reduction");
    }();
    const bool needs_grad =
        detail::autograd::enabled() && (x.requires_grad() || src.requires_grad());
    if (needs_grad && reduce == ScatterReduction::Prod) {
        throw std::invalid_argument("scatter_reduce: prod is not differentiable");
    }
    Tensor out = run_scatter(detail::OpId::ScatterReduce, x, dim, index, src, kernel_reduce,
                             include_self, execution);
    if (!needs_grad) {
        return out;
    }
    const Tensor saved = copy_of(index);
    // The result read by the Amax / Amin gradient: a view of the output with its own autograd
    // state, so the node does not hold the output it belongs to (a reference cycle).
    const Tensor result = out.view(out.shape());
    detail::AutogradAccess::record(
        out, {x, src},
        [x, src, saved, result, dim, reduce, include_self, execution](const Tensor& g) {
            detail::autograd::NoGradGuard guard;
            const Device device = g.device();
            const Tensor zero = Tensor::zeros({}, DType::F32, device);
            const Tensor index_ones = Tensor::ones(saved.shape(), DType::F32, device);
            // How many contributions each element of the result combines (x counts with
            // include_self).
            auto contributions = [&](const Tensor& self_weight, const Tensor& src_weight) {
                return scatter_reduce(self_weight, dim, saved, src_weight, ScatterReduction::Sum,
                                      true, execution);
            };
            const Tensor touched =
                ne(contributions(Tensor::zeros(x.shape(), DType::F32, device), index_ones), zero);
            Tensor grad_x, grad_src_dense; // grad_src_dense has the index's shape
            if (reduce == ScatterReduction::Sum) {
                grad_x = include_self ? g : where(touched, zero, g);
                grad_src_dense = gather(g, saved, dim);
            } else if (reduce == ScatterReduction::Mean) {
                const Tensor self =
                    Tensor::full(x.shape(), include_self ? 1.0 : 0.0, DType::F32, device);
                const Tensor count =
                    maximum(contributions(self, index_ones), Tensor::ones({}, DType::F32, device));
                const Tensor share = div(g, count);
                grad_x = include_self ? share : where(touched, zero, g);
                grad_src_dense = gather(share, saved, dim);
            } else { // Amax, Amin: split evenly between the contributions equal to the result
                Tensor src_part = src; // the src elements the index reads, in the index's shape
                for (int d = 0; d < src.dim(); ++d) {
                    src_part = src_part.slice(d, 0, saved.size(d));
                }
                const Tensor src_equal = as_float(eq(src_part, gather(result, saved, dim)));
                const Tensor self_equal = include_self
                                              ? as_float(eq(x, result))
                                              : Tensor::zeros(x.shape(), DType::F32, device);
                const Tensor count = maximum(contributions(self_equal, src_equal),
                                             Tensor::ones({}, DType::F32, device));
                const Tensor share = div(g, count);
                grad_x = include_self ? mul(share, self_equal) : where(touched, zero, g);
                grad_src_dense = mul(gather(share, saved, dim), src_equal);
            }
            if (x.requires_grad()) {
                detail::autograd::propagate(x, grad_x);
            }
            if (src.requires_grad()) {
                detail::autograd::propagate(src, src_gradient(grad_src_dense, src.shape()));
            }
        });
    return out;
}

} // namespace mensurflow

namespace mensurflow {

// ---- index_put -------------------------------------------------------------------------------

Tensor index_put(const Tensor& x, const std::vector<Tensor>& indices, const Tensor& values,
                 bool accumulate, Execution execution) {
    const char* op = "index_put";
    require_values(x, x, op, "input");
    require_values(values, x, op, "values");
    if (indices.empty() || indices.size() > static_cast<std::size_t>(x.dim())) {
        throw std::invalid_argument("index_put: needs 1 to " + std::to_string(x.dim()) +
                                    " index tensors, got " + std::to_string(indices.size()));
    }
    Shape batch;
    for (std::size_t i = 0; i < indices.size(); ++i) {
        require_indices(indices[i], op);
        if (indices[i].device() != x.device()) {
            throw std::invalid_argument("index_put: tensors must be on the same device");
        }
        try {
            batch = i == 0 ? indices[i].shape() : broadcast_shapes(batch, indices[i].shape());
        } catch (const std::invalid_argument& e) {
            throw std::invalid_argument(std::string("index_put: indices do not broadcast: ") +
                                        e.what());
        }
    }
    const std::size_t k = indices.size();
    const std::int64_t count = numel(batch);
    // The target row of each position of the batch in x seen as [prod of the first k sizes, rest].
    std::vector<std::int64_t> rows(static_cast<std::size_t>(count), 0);
    std::int64_t row_count = 1;
    for (std::size_t d = 0; d < k; ++d) {
        const std::int64_t size = x.size(static_cast<int>(d));
        row_count *= size;
        const auto values_d = indices[d].expand(batch).contiguous().to_vector<std::int64_t>();
        for (std::size_t b = 0; b < values_d.size(); ++b) {
            if (values_d[b] < 0 || values_d[b] >= size) {
                throw std::invalid_argument("index_put: index " + std::to_string(values_d[b]) +
                                            " is out of range [0, " + std::to_string(size) +
                                            ") for dimension " + std::to_string(d));
            }
            rows[b] = rows[b] * size + values_d[b];
        }
    }
    Shape rest(x.shape().begin() + static_cast<std::ptrdiff_t>(k), x.shape().end());
    const std::int64_t inner = numel(rest);
    Shape value_shape = batch;
    value_shape.insert(value_shape.end(), rest.begin(), rest.end());
    try {
        if (broadcast_shapes(values.shape(), value_shape) != value_shape) {
            throw std::invalid_argument("too large");
        }
    } catch (const std::invalid_argument&) {
        throw std::invalid_argument("index_put: values " + to_string(values.shape()) +
                                    " do not broadcast to " + to_string(value_shape));
    }
    const Tensor row_tensor = Tensor::from_vector(rows, {count}, x.device());
    Tensor out = Tensor::empty(x.shape(), x.dtype(), x.device());
    if (out.numel() > 0) {
        const detail::autograd::NoGradGuard guard;
        detail::OpArgs args{{x.contiguous().view({row_count, inner}), row_tensor,
                             values.expand(value_shape).contiguous().view({count, inner})},
                            {out.view({row_count, inner})}};
        args.accumulate = accumulate;
        detail::dispatch(detail::OpId::IndexPut, args, execution);
    }
    if (detail::autograd::enabled() && (x.requires_grad() || values.requires_grad())) {
        std::vector<Tensor> saved;
        for (const Tensor& index : indices) {
            saved.push_back(copy_of(index));
        }
        detail::AutogradAccess::record(
            out, {x, values},
            [x, values, saved, row_tensor, row_count, inner, value_shape, accumulate,
             execution](const Tensor& g) {
                detail::autograd::NoGradGuard guard;
                if (x.requires_grad()) { // overwritten elements no longer depend on x
                    detail::autograd::propagate(
                        x, accumulate
                               ? g
                               : index_put(g, saved, Tensor::zeros({}, DType::F32, g.device()),
                                           false, execution));
                }
                if (values.requires_grad()) {
                    const Tensor rows_of_g = index_select(g.contiguous().view({row_count, inner}),
                                                          row_tensor, 0, execution);
                    detail::autograd::propagate(values, sum_to_shape(rows_of_g.view(value_shape),
                                                                     values.shape(), execution));
                }
            });
    }
    return out;
}

// ---- index tuples: gather_nd, scatter_nd -----------------------------------------------------

namespace {

// What the index tuples address: x seen as [row_count, inner] (row_count the product of the batch
// and indexed dimensions), the row of every tuple, and the shape of the gathered slices
// (indices.shape()[:-1] + the dimensions of x after the indexed ones). The indices are validated
// on the host while the rows are computed.
struct TupleRows {
    Tensor rows; // I64 [count]
    std::int64_t count = 0;
    std::int64_t row_count = 1;
    std::int64_t inner = 1;
    Shape slices;
};

TupleRows tuple_rows(const Shape& x_shape, const Tensor& indices, int batch_dims, const char* op) {
    require_indices(indices, op);
    if (indices.dim() < 1) {
        throw std::invalid_argument(std::string(op) +
                                    ": indices need a last dimension that holds the tuples");
    }
    const int ndim = static_cast<int>(x_shape.size());
    const std::int64_t k = indices.size(-1);
    if (batch_dims < 0 || batch_dims >= indices.dim()) {
        throw std::invalid_argument(std::string(op) + ": batch_dims " + std::to_string(batch_dims) +
                                    " is out of range for indices " + to_string(indices.shape()));
    }
    if (batch_dims + k > ndim) {
        throw std::invalid_argument(std::string(op) + ": tuples of " + std::to_string(k) +
                                    " indices after " + std::to_string(batch_dims) +
                                    " batch dimensions do not fit an input of shape " +
                                    to_string(x_shape));
    }
    for (int d = 0; d < batch_dims; ++d) {
        if (indices.size(d) != x_shape[static_cast<std::size_t>(d)]) {
            throw std::invalid_argument(std::string(op) + ": batch dimension " + std::to_string(d) +
                                        " of indices " + to_string(indices.shape()) +
                                        " and input " + to_string(x_shape) + " differ");
        }
    }
    const int indexed_end = batch_dims + static_cast<int>(k);
    TupleRows t;
    t.slices.assign(indices.shape().begin(), indices.shape().end() - 1);
    t.slices.insert(t.slices.end(), x_shape.begin() + indexed_end, x_shape.end());
    for (int d = 0; d < ndim; ++d) {
        if (d < indexed_end) {
            t.row_count *= x_shape[static_cast<std::size_t>(d)];
        } else {
            t.inner *= x_shape[static_cast<std::size_t>(d)];
        }
    }
    std::int64_t per_batch = 1; // tuples per batch entry
    for (int d = batch_dims; d < indices.dim() - 1; ++d) {
        per_batch *= indices.size(d);
    }
    t.count = numel(Shape(indices.shape().begin(), indices.shape().end() - 1));
    const std::vector<std::int64_t> values = indices.contiguous().to_vector<std::int64_t>();
    std::vector<std::int64_t> rows(static_cast<std::size_t>(t.count));
    for (std::int64_t j = 0; j < t.count; ++j) {
        std::int64_t row = per_batch > 0 ? j / per_batch : 0; // the batch entry, then the tuple
        for (std::int64_t e = 0; e < k; ++e) {
            const std::int64_t size = x_shape[static_cast<std::size_t>(batch_dims + e)];
            const std::int64_t v = values[static_cast<std::size_t>(j * k + e)];
            if (v < 0 || v >= size) {
                throw std::invalid_argument(std::string(op) + ": index " + std::to_string(v) +
                                            " is out of range [0, " + std::to_string(size) +
                                            ") for dimension " + std::to_string(batch_dims + e));
            }
            row = row * size + v;
        }
        rows[static_cast<std::size_t>(j)] = row;
    }
    t.rows = Tensor::from_vector(rows, {t.count}, indices.device());
    return t;
}

// x with row rows[j] of x [row_count, inner] set to (accumulate: increased by) row j of values.
Tensor scatter_rows(const Tensor& x, const Tensor& rows, const Tensor& values,
                    std::int64_t row_count, std::int64_t inner, bool accumulate,
                    Execution execution) {
    Tensor out = Tensor::empty(x.shape(), DType::F32, x.device());
    if (out.numel() > 0) {
        const detail::autograd::NoGradGuard guard;
        detail::OpArgs args{{x.contiguous().view({row_count, inner}), rows,
                             values.contiguous().view({rows.numel(), inner})},
                            {out.view({row_count, inner})}};
        args.accumulate = accumulate;
        detail::dispatch(detail::OpId::ScatterNd, args, execution);
    }
    return out;
}

} // namespace

Tensor gather_nd(const Tensor& x, const Tensor& indices, int batch_dims, Execution execution) {
    require_values(x, x, "gather_nd", "input");
    if (indices.defined() && indices.device() != x.device()) {
        throw std::invalid_argument("gather_nd: tensors must be on the same device");
    }
    const TupleRows t = tuple_rows(x.shape(), indices, batch_dims, "gather_nd");
    Tensor out = Tensor::empty(t.slices, x.dtype(), x.device());
    if (out.numel() > 0) {
        const detail::autograd::NoGradGuard guard;
        detail::dispatch(
            detail::OpId::GatherNd,
            {{x.contiguous().view({t.row_count, t.inner}), t.rows}, {out.view({t.count, t.inner})}},
            execution);
    }
    if (detail::autograd::enabled() && x.requires_grad()) {
        detail::AutogradAccess::record(
            out, {x},
            [x, rows = t.rows, row_count = t.row_count, inner = t.inner,
             execution](const Tensor& g) {
                detail::autograd::NoGradGuard guard;
                detail::autograd::propagate(
                    x, scatter_rows(Tensor::zeros(x.shape(), DType::F32, g.device()), rows, g,
                                    row_count, inner, true, execution));
            });
    }
    return out;
}

Tensor scatter_nd(const Tensor& x, const Tensor& indices, const Tensor& updates, bool accumulate,
                  Execution execution) {
    require_values(x, x, "scatter_nd", "input");
    require_values(updates, x, "scatter_nd", "updates");
    if (indices.defined() && indices.device() != x.device()) {
        throw std::invalid_argument("scatter_nd: tensors must be on the same device");
    }
    const TupleRows t = tuple_rows(x.shape(), indices, 0, "scatter_nd");
    if (updates.shape() != t.slices) {
        throw std::invalid_argument("scatter_nd: updates " + to_string(updates.shape()) +
                                    " must have shape " + to_string(t.slices));
    }
    Tensor out = scatter_rows(x, t.rows, updates, t.row_count, t.inner, accumulate, execution);
    if (detail::autograd::enabled() && (x.requires_grad() || updates.requires_grad())) {
        const Tensor saved = copy_of(indices);
        detail::AutogradAccess::record(
            out, {x, updates},
            [x, updates, saved, rows = t.rows, row_count = t.row_count, inner = t.inner, accumulate,
             execution](const Tensor& g) {
                detail::autograd::NoGradGuard guard;
                if (x.requires_grad()) { // overwritten slices no longer depend on x
                    detail::autograd::propagate(
                        x, accumulate ? g
                                      : scatter_rows(
                                            g, rows,
                                            Tensor::zeros(updates.shape(), DType::F32, g.device()),
                                            row_count, inner, false, execution));
                }
                if (updates.requires_grad()) {
                    detail::autograd::propagate(updates, gather_nd(g, saved, 0, execution));
                }
            });
    }
    return out;
}

Tensor scatter_nd(const Tensor& indices, const Tensor& updates, const Shape& shape,
                  Execution execution) {
    require_values(updates, updates, "scatter_nd", "updates");
    validate_shape(shape);
    return scatter_nd(Tensor::zeros(shape, DType::F32, updates.device()), indices, updates, true,
                      execution);
}

// ---- writes into a view: slice_scatter, select_scatter, diagonal_scatter --------------------

namespace {

// out = x with src written into `view` of x, where view is the same view of x.contiguous() (so its
// offset and strides place it in a contiguous tensor of x's shape).
Tensor scatter_into_view(detail::OpId op, const Tensor& xc, const Tensor& view, const Tensor& src,
                         Execution execution) {
    const char* name = detail::op_name(op);
    require_values(src, xc, name, "src");
    if (src.shape() != view.shape()) {
        throw std::invalid_argument(std::string(name) + ": src " + to_string(src.shape()) +
                                    " must have the shape of the view " + to_string(view.shape()));
    }
    Tensor out = Tensor::empty(xc.shape(), xc.dtype(), xc.device());
    if (out.numel() == 0) {
        return out;
    }
    detail::OpArgs args{{xc, src.contiguous()}, {out}};
    args.view_offset = view.offset() - xc.offset();
    args.view_strides = view.strides();
    detail::dispatch(op, args, execution);
    return out;
}

// Records the gradients of a view write: x gets the gradient with the view zeroed, src the
// gradient read through the view. `view_of` makes the same view of any tensor of x's shape.
template <class ViewOf>
void record_view_write(Tensor& out, const Tensor& x, const Tensor& src, ViewOf view_of,
                       detail::OpId op, Execution execution) {
    if (!detail::autograd::enabled() || !(x.requires_grad() || src.requires_grad())) {
        return;
    }
    detail::AutogradAccess::record(
        out, {x, src}, [x, src, view_of, op, execution](const Tensor& g) {
            detail::autograd::NoGradGuard guard;
            const Tensor gc = g.contiguous();
            const Tensor view = view_of(gc);
            if (x.requires_grad()) {
                detail::autograd::propagate(
                    x, scatter_into_view(op, gc, view,
                                         Tensor::zeros(view.shape(), DType::F32, g.device()),
                                         execution));
            }
            if (src.requires_grad()) {
                detail::autograd::propagate(src, view.contiguous());
            }
        });
}

} // namespace

Tensor slice_scatter(const Tensor& x, const Tensor& src, int axis, std::int64_t start,
                     std::int64_t end, std::int64_t step, Execution execution) {
    require_values(x, x, "slice_scatter", "input");
    const int dim = checked_axis(axis, x.dim(), "slice_scatter");
    if (step < 1) {
        throw std::invalid_argument("slice_scatter: step must be >= 1");
    }
    const auto view_of = [dim, start, end, step](const Tensor& t) {
        return t.slice(dim, start, end, step);
    };
    Tensor out;
    {
        const detail::autograd::NoGradGuard guard;
        const Tensor xc = x.contiguous();
        out = scatter_into_view(detail::OpId::SliceScatter, xc, view_of(xc), src, execution);
    }
    record_view_write(out, x, src, view_of, detail::OpId::SliceScatter, execution);
    return out;
}

Tensor select_scatter(const Tensor& x, const Tensor& src, int axis, std::int64_t index,
                      Execution execution) {
    require_values(x, x, "select_scatter", "input");
    const int dim = checked_axis(axis, x.dim(), "select_scatter");
    const auto view_of = [dim, index](const Tensor& t) { return t.select(dim, index); };
    Tensor out;
    {
        const detail::autograd::NoGradGuard guard;
        const Tensor xc = x.contiguous();
        out = scatter_into_view(detail::OpId::SelectScatter, xc, view_of(xc), src, execution);
    }
    record_view_write(out, x, src, view_of, detail::OpId::SelectScatter, execution);
    return out;
}

Tensor diagonal_scatter(const Tensor& x, const Tensor& src, std::int64_t offset, int d0, int d1,
                        Execution execution) {
    require_values(x, x, "diagonal_scatter", "input");
    if (x.dim() < 2) {
        throw std::invalid_argument("diagonal_scatter: needs a tensor of rank 2 or more");
    }
    const auto view_of = [offset, d0, d1](const Tensor& t) { return t.diagonal(offset, d0, d1); };
    Tensor out;
    {
        const detail::autograd::NoGradGuard guard;
        const Tensor xc = x.contiguous();
        out = scatter_into_view(detail::OpId::DiagonalScatter, xc, view_of(xc), src, execution);
    }
    record_view_write(out, x, src, view_of, detail::OpId::DiagonalScatter, execution);
    return out;
}

// ---- boolean masks and nonzero ---------------------------------------------------------------

namespace {

void require_mask(const Tensor& mask, const Tensor& like, const char* op) {
    if (!mask.defined()) {
        throw std::invalid_argument(std::string(op) + ": undefined mask");
    }
    if (mask.dtype() != DType::Bool) {
        throw std::invalid_argument(std::string(op) + ": mask must have Bool dtype");
    }
    if (mask.device() != like.device()) {
        throw std::invalid_argument(std::string(op) + ": tensors must be on the same device");
    }
}

Tensor packed_to(const Tensor& t, const Shape& shape) {
    return t.shape() == shape && t.is_contiguous() ? t : t.expand(shape).contiguous();
}

// The first pass of the dynamic-size ops: the I64 block offsets of the selected elements of the
// contiguous `selection` (Bool, or float32 for nonzero), whose last entry is the total.
Tensor selected_offsets(const Tensor& selection, Execution execution) {
    Tensor offsets =
        Tensor::empty({cpu::mask_blocks(selection.numel()) + 1}, DType::I64, selection.device());
    detail::dispatch(detail::OpId::CountSelected, {{selection}, {offsets}}, execution);
    return offsets;
}

std::int64_t total_of(const Tensor& offsets) {
    return offsets.slice(0, offsets.numel() - 1, offsets.numel()).item<std::int64_t>();
}

} // namespace

Tensor masked_select(const Tensor& x, const Tensor& mask, Execution execution) {
    require_values(x, x, "masked_select", "input");
    require_mask(mask, x, "masked_select");
    Shape shape;
    try {
        shape = broadcast_shapes(x.shape(), mask.shape());
    } catch (const std::invalid_argument& e) {
        throw std::invalid_argument(std::string("masked_select: ") + e.what());
    }
    const Tensor packed_mask = packed_to(mask, shape);
    Tensor out;
    if (numel(shape) == 0) {
        out = Tensor::empty({0}, x.dtype(), x.device());
    } else {
        const detail::autograd::NoGradGuard guard;
        const Tensor offsets = selected_offsets(packed_mask, execution);
        out = Tensor::empty({total_of(offsets)}, x.dtype(), x.device());
        detail::dispatch(detail::OpId::MaskedSelect,
                         {{packed_to(x, shape), packed_mask, offsets}, {out}}, execution);
    }
    if (detail::autograd::enabled() && x.requires_grad()) {
        const Tensor saved_mask = copy_of(packed_mask);
        detail::AutogradAccess::record(out, {x}, [x, saved_mask, execution](const Tensor& g) {
            detail::autograd::NoGradGuard guard;
            const Tensor dense =
                masked_scatter(Tensor::zeros(saved_mask.shape(), DType::F32, g.device()),
                               saved_mask, g, execution);
            detail::autograd::propagate(x, detail::autograd::reduce_gradient(dense, x.shape()));
        });
    }
    return out;
}

Tensor masked_scatter(const Tensor& x, const Tensor& mask, const Tensor& source,
                      Execution execution) {
    require_values(x, x, "masked_scatter", "input");
    require_mask(mask, x, "masked_scatter");
    require_values(source, x, "masked_scatter", "source");
    try {
        if (broadcast_shapes(mask.shape(), x.shape()) != x.shape()) {
            throw std::invalid_argument("too large");
        }
    } catch (const std::invalid_argument&) {
        throw std::invalid_argument("masked_scatter: mask " + to_string(mask.shape()) +
                                    " does not broadcast to the input " + to_string(x.shape()));
    }
    const Tensor packed_mask = packed_to(mask, x.shape());
    Tensor out = Tensor::empty(x.shape(), x.dtype(), x.device());
    std::int64_t selected = 0;
    if (out.numel() > 0) {
        const detail::autograd::NoGradGuard guard;
        const Tensor offsets = selected_offsets(packed_mask, execution);
        selected = total_of(offsets);
        if (source.numel() < selected) {
            throw std::invalid_argument("masked_scatter: the mask selects " +
                                        std::to_string(selected) + " elements, but source has " +
                                        std::to_string(source.numel()));
        }
        detail::dispatch(detail::OpId::MaskedScatter,
                         {{x.contiguous(), packed_mask, source.contiguous(), offsets}, {out}},
                         execution);
    }
    if (detail::autograd::enabled() && (x.requires_grad() || source.requires_grad())) {
        const Tensor saved_mask = copy_of(packed_mask);
        detail::AutogradAccess::record(
            out, {x, source}, [x, source, saved_mask, selected, execution](const Tensor& g) {
                detail::autograd::NoGradGuard guard;
                if (x.requires_grad()) {
                    detail::autograd::propagate(
                        x,
                        where(saved_mask, Tensor::zeros({}, DType::F32, g.device()), g, execution));
                }
                if (source.requires_grad()) {
                    const Tensor used = masked_select(g, saved_mask, execution);
                    const Tensor flat = pad(used, {0, source.numel() - selected});
                    detail::autograd::propagate(source, flat.view(source.shape()));
                }
            });
    }
    return out;
}

Tensor nonzero(const Tensor& x, Execution execution) {
    if (!x.defined()) {
        throw std::invalid_argument("nonzero: undefined tensor");
    }
    if (x.dtype() != DType::F32 && x.dtype() != DType::Bool) {
        throw std::invalid_argument(std::string("nonzero: input must be F32 or Bool, got ") +
                                    dtype_name(x.dtype()));
    }
    if (x.numel() == 0) {
        return Tensor::empty({0, x.dim()}, DType::I64, x.device());
    }
    const Tensor packed = x.contiguous();
    const Tensor offsets = selected_offsets(packed, execution);
    Tensor out = Tensor::empty({total_of(offsets), x.dim()}, DType::I64, x.device());
    if (out.numel() > 0) {
        detail::dispatch(detail::OpId::Nonzero, {{packed, offsets}, {out}}, execution);
    }
    return out;
}

UniqueResult unique(const Tensor& x, Execution execution) {
    if (!x.defined()) {
        throw std::invalid_argument("unique: undefined tensor");
    }
    if (x.dtype() != DType::F32) {
        throw std::invalid_argument(std::string("unique: input must be F32, got ") +
                                    dtype_name(x.dtype()));
    }
    const std::int64_t n = x.numel();
    UniqueResult result;
    if (n == 0) {
        result.values = Tensor::empty({0}, DType::F32, x.device());
        result.inverse = Tensor::empty(x.shape(), DType::I64, x.device());
        result.counts = Tensor::empty({0}, DType::I64, x.device());
        return result;
    }
    const detail::autograd::NoGradGuard guard;
    // Sorted (stable, NaN last), then the two passes of the dynamic-size rule over the sorted values.
    const SortResult sorted = sort(x.contiguous().view({n}), 0, false, execution);
    Tensor offsets = Tensor::empty({cpu::mask_blocks(n) + 1}, DType::I64, x.device());
    detail::dispatch(detail::OpId::CountUnique, {{sorted.values}, {offsets}}, execution);
    const std::int64_t total = total_of(offsets);
    result.values = Tensor::empty({total}, DType::F32, x.device());
    result.inverse = Tensor::empty(x.shape(), DType::I64, x.device());
    result.counts = Tensor::empty({total}, DType::I64, x.device());
    detail::dispatch(
        detail::OpId::Unique,
        {{sorted.values, sorted.indices, offsets}, {result.values, result.inverse, result.counts}},
        execution);
    return result;
}

Tensor hardmax(const Tensor& x, int axis, Execution execution) {
    require_values(x, x, "hardmax", "input");
    const int dim = checked_axis(axis, x.dim(), "hardmax");
    if (x.size(dim) == 0) {
        throw std::invalid_argument("hardmax: axis " + std::to_string(axis) + " is empty");
    }
    Tensor out = Tensor::empty(x.shape(), x.dtype(), x.device());
    if (out.numel() > 0) {
        detail::OpArgs args{{x.contiguous()}, {out}};
        args.axis = dim;
        detail::dispatch(detail::OpId::Hardmax, args, execution);
    }
    return out;
}

} // namespace mensurflow

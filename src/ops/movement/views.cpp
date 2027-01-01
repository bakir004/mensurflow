// Views: new shapes, strides and offsets over the same storage. Nothing here touches values, so every view
// works for every dtype on every device; contiguous() is the one copy, through the elementwise copy op.
#include <mensurflow/movement.hpp>

#include "ops/elementwise/elementwise.hpp"
#include "ops/ops.hpp"
#include "ops/tuned.hpp"
#include "tensor/tensor.hpp"

#include <algorithm>
#include <numeric>
#include <optional>
#include <string>

namespace mensurflow {

static Tensor view_of(const Tensor& x, Shape shape, Strides strides, int64_t offset) {
    Tensor v = x;
    v.shape = std::move(shape);
    v.strides = std::move(strides);
    v.offset = offset;
    return v;
}

// The strides that read `shape` from a tensor with (old_shape, old_strides) without a copy, if there are any:
// each run of old axes that is contiguous in memory may be cut into new axes freely (PyTorch's rule).
static std::optional<Strides> view_strides(const Shape& old_shape, const Strides& old_strides, const Shape& shape) {
    Strides strides(shape.size());
    if (numel(old_shape) == 0 || old_shape.empty()) {
        return contiguous_strides(shape);
    }
    int view_d = int(shape.size()) - 1;
    int64_t chunk_stride = old_strides.back(), tensor_numel = 1, view_numel = 1;
    for (int d = int(old_shape.size()) - 1; d >= 0; --d) {
        tensor_numel *= old_shape[size_t(d)];
        const bool chunk_ends = d == 0 || (old_shape[size_t(d - 1)] != 1 &&
                                           old_strides[size_t(d - 1)] != tensor_numel * chunk_stride);
        if (!chunk_ends) {
            continue;
        }
        while (view_d >= 0 && (view_numel < tensor_numel || shape[size_t(view_d)] == 1)) {
            strides[size_t(view_d)] = view_numel * chunk_stride;
            view_numel *= shape[size_t(view_d)];
            --view_d;
        }
        if (view_numel != tensor_numel) {
            return std::nullopt;
        }
        if (d > 0) {
            chunk_stride = old_strides[size_t(d - 1)];
            tensor_numel = 1;
            view_numel = 1;
        }
    }
    if (view_d != -1) {
        return std::nullopt;
    }
    return strides;
}

Tensor contiguous(const Tensor& x, Kernel how) {
    const TunedScope tuned("contiguous", gpu_use, how, {x}, {},
                           [=](const std::vector<Tensor>& in, const Kernel& k) { contiguous(in[0], k); });
    how = tuned.how;
    require_defined("contiguous", "x", x);
    if (is_contiguous(x)) {
        return x;
    }
    Kernel k = how;
    k.device = op_device("contiguous", how.device, {{"x", &x}});
    Tensor out = output_on(x.shape, x.dtype, k.device);
    unary_into(UnaryOp::copy, out, x, k);
    return out;
}

// shape with its -1 inferred, checked to hold x's elements.
static Shape resolved_shape(const char* op, const Tensor& x, Shape shape) {
    require_defined(op, "x", x);
    int infer = -1;
    int64_t known = 1;
    for (size_t d = 0; d < shape.size(); ++d) {
        if (shape[d] == -1) {
            if (infer >= 0) {
                op_error(op, "only one size may be -1 in " + shape_text(shape));
            }
            infer = int(d);
        } else if (shape[d] < 0) {
            op_error(op, "negative size in " + shape_text(shape));
        } else {
            known *= shape[d];
        }
    }
    const int64_t count = numel(x);
    if (infer >= 0) {
        if (known == 0 || count % known != 0) {
            op_error(op, "cannot infer the -1 in " + shape_text(shape) + " for " + std::to_string(count) + " elements");
        }
        shape[size_t(infer)] = count / known;
    }
    if (numel(shape) != count) {
        op_error(op, shape_text(x.shape) + " has " + std::to_string(count) + " elements, " + shape_text(shape) +
                         " has " + std::to_string(numel(shape)));
    }
    return shape;
}

Tensor reshape(const Tensor& x, Shape shape) {
    shape = resolved_shape("reshape", x, std::move(shape));
    if (std::optional<Strides> strides = view_strides(x.shape, x.strides, shape)) {
        return view_of(x, std::move(shape), std::move(*strides), x.offset);
    }
    const Tensor packed = contiguous(x);
    return view_of(packed, shape, contiguous_strides(shape), packed.offset);
}

Tensor view(const Tensor& x, Shape shape) {
    shape = resolved_shape("view", x, std::move(shape));
    std::optional<Strides> strides = view_strides(x.shape, x.strides, shape);
    if (!strides) {
        op_error("view", "the strides of " + shape_text(x.shape) + " cannot read it as " + shape_text(shape) +
                             " without a copy; call reshape(), or contiguous() first");
    }
    return view_of(x, std::move(shape), std::move(*strides), x.offset);
}

Tensor expand(const Tensor& x, const Shape& shape) { return broadcast_to(x, shape); }

Tensor as_strided(const Tensor& x, Shape shape, Strides strides, int64_t offset) {
    require_defined("as_strided", "x", x);
    if (shape.size() != strides.size()) {
        op_error("as_strided", shape_text(shape) + " and strides " + shape_text(strides) + " differ in rank");
    }
    if (offset < 0) {
        offset = x.offset;
    }
    const int64_t elements = x.storage->bytes / int64_t(dtype_size(x.dtype));
    int64_t last = offset;
    for (size_t d = 0; d < shape.size(); ++d) {
        if (shape[d] < 0 || strides[d] < 0) {
            op_error("as_strided", "negative size or stride in " + shape_text(shape) + ", " + shape_text(strides));
        }
        if (shape[d] == 0) {
            last = -1;
            break;
        }
        last += (shape[d] - 1) * strides[d];
    }
    if (last >= elements) {
        op_error("as_strided", "the view reaches element " + std::to_string(last) + " of a storage of " +
                                   std::to_string(elements));
    }
    return view_of(x, std::move(shape), std::move(strides), offset);
}

Tensor flatten(const Tensor& x, int start_axis, int end_axis) {
    require_defined("flatten", "x", x);
    if (rank(x) == 0) {
        return reshape(x, {1});
    }
    const int start = normalize_axis("flatten", start_axis, rank(x)), end = normalize_axis("flatten", end_axis, rank(x));
    if (start > end) {
        op_error("flatten", "start_axis " + std::to_string(start_axis) + " comes after end_axis " + std::to_string(end_axis));
    }
    Shape shape(x.shape.begin(), x.shape.begin() + start);
    shape.push_back(std::accumulate(x.shape.begin() + start, x.shape.begin() + end + 1, int64_t(1), std::multiplies<>()));
    shape.insert(shape.end(), x.shape.begin() + end + 1, x.shape.end());
    return reshape(x, shape);
}

Tensor permute(const Tensor& x, const std::vector<int>& order) {
    require_defined("permute", "x", x);
    if (int(order.size()) != rank(x)) {
        op_error("permute", "order has " + std::to_string(order.size()) + " axes, x has " + std::to_string(rank(x)));
    }
    Shape shape(order.size());
    Strides strides(order.size());
    std::vector<bool> seen(order.size());
    for (size_t i = 0; i < order.size(); ++i) {
        const int d = normalize_axis("permute", order[i], rank(x));
        if (seen[size_t(d)]) {
            op_error("permute", "axis " + std::to_string(d) + " appears twice in the order");
        }
        seen[size_t(d)] = true;
        shape[i] = x.shape[size_t(d)];
        strides[i] = x.strides[size_t(d)];
    }
    return view_of(x, std::move(shape), std::move(strides), x.offset);
}

Tensor squeeze(const Tensor& x, int axis) {
    require_defined("squeeze", "x", x);
    const int d = normalize_axis("squeeze", axis, rank(x));
    if (rank(x) == 0) {
        return x;
    }
    if (x.shape[size_t(d)] != 1) {
        op_error("squeeze", "axis " + std::to_string(axis) + " has size " + std::to_string(x.shape[size_t(d)]) + ", not 1");
    }
    Tensor v = x;
    v.shape.erase(v.shape.begin() + d);
    v.strides.erase(v.strides.begin() + d);
    return v;
}

Tensor squeeze(const Tensor& x) {
    require_defined("squeeze", "x", x);
    Tensor v = x;
    v.shape.clear();
    v.strides.clear();
    for (size_t d = 0; d < x.shape.size(); ++d) {
        if (x.shape[d] != 1) {
            v.shape.push_back(x.shape[d]);
            v.strides.push_back(x.strides[d]);
        }
    }
    return v;
}

Tensor unsqueeze(const Tensor& x, int axis) {
    require_defined("unsqueeze", "x", x);
    const int d = normalize_axis("unsqueeze", axis, rank(x) + 1);
    Tensor v = x;
    // The stride of a size-1 axis is never used; this one keeps the view contiguous where x is.
    const int64_t stride = size_t(d) < x.shape.size() ? x.shape[size_t(d)] * x.strides[size_t(d)] : 1;
    v.shape.insert(v.shape.begin() + d, 1);
    v.strides.insert(v.strides.begin() + d, stride);
    return v;
}

Tensor broadcast_to(const Tensor& x, const Shape& shape) {
    require_defined("broadcast_to", "x", x);
    if (broadcast_shapes("broadcast_to", x.shape, shape) != shape) {
        op_error("broadcast_to", shape_text(x.shape) + " does not broadcast to " + shape_text(shape));
    }
    Strides strides(shape.size(), 0);
    const size_t skip = shape.size() - x.shape.size();
    for (size_t d = 0; d < x.shape.size(); ++d) {
        strides[skip + d] = x.shape[d] == 1 ? 0 : x.strides[d];
    }
    return view_of(x, shape, std::move(strides), x.offset);
}

Tensor slice(const Tensor& x, int axis, int64_t start, int64_t end, int64_t step) {
    require_rank_at_least("slice", "x", x, 1);
    const int d = normalize_axis("slice", axis, rank(x));
    if (step < 1) {
        op_error("slice", "step must be at least 1, got " + std::to_string(step));
    }
    const int64_t size = x.shape[size_t(d)];
    const auto clamp_index = [size](int64_t i) { return std::clamp<int64_t>(i < 0 ? i + size : i, 0, size); };
    start = clamp_index(start);
    end = std::max(start, clamp_index(end));
    Tensor v = x;
    v.offset = x.offset + start * x.strides[size_t(d)];
    v.shape[size_t(d)] = (end - start + step - 1) / step;
    v.strides[size_t(d)] = x.strides[size_t(d)] * step;
    return v;
}

Tensor select(const Tensor& x, int axis, int64_t index) {
    require_rank_at_least("select", "x", x, 1);
    const int d = normalize_axis("select", axis, rank(x));
    const int64_t size = x.shape[size_t(d)];
    if (index < -size || index >= size) {
        op_error("select", "index " + std::to_string(index) + " is out of range for size " + std::to_string(size));
    }
    Tensor v = x;
    v.offset = x.offset + (index < 0 ? index + size : index) * x.strides[size_t(d)];
    v.shape.erase(v.shape.begin() + d);
    v.strides.erase(v.strides.begin() + d);
    return v;
}

Tensor diagonal(const Tensor& x, int64_t offset, int axis0, int axis1) {
    require_rank_at_least("diagonal", "x", x, 2);
    const int d0 = normalize_axis("diagonal", axis0, rank(x)), d1 = normalize_axis("diagonal", axis1, rank(x));
    if (d0 == d1) {
        op_error("diagonal", "axis0 and axis1 must differ");
    }
    // Element k is (k, k + offset) for offset >= 0, (k - offset, k) below the main diagonal.
    const int64_t rows = x.shape[size_t(d0)], cols = x.shape[size_t(d1)];
    const int64_t first_row = offset < 0 ? -offset : 0, first_col = offset > 0 ? offset : 0;
    const int64_t length = std::max<int64_t>(0, std::min(rows - first_row, cols - first_col));
    Tensor v = x;
    v.offset = x.offset + (length > 0 ? first_row * x.strides[size_t(d0)] + first_col * x.strides[size_t(d1)] : 0);
    v.shape.clear();
    v.strides.clear();
    for (int d = 0; d < rank(x); ++d) {
        if (d != d0 && d != d1) {
            v.shape.push_back(x.shape[size_t(d)]);
            v.strides.push_back(x.strides[size_t(d)]);
        }
    }
    v.shape.push_back(length);
    v.strides.push_back(x.strides[size_t(d0)] + x.strides[size_t(d1)]);
    return v;
}

std::vector<Tensor> split(const Tensor& x, int64_t size, int axis) {
    require_rank_at_least("split", "x", x, 1);
    if (size < 1) {
        op_error("split", "size must be at least 1, got " + std::to_string(size));
    }
    const int d = normalize_axis("split", axis, rank(x));
    std::vector<Tensor> pieces;
    for (int64_t start = 0; start < x.shape[size_t(d)]; start += size) {
        pieces.push_back(slice(x, d, start, start + size));
    }
    return pieces;
}

std::vector<Tensor> split(const Tensor& x, const std::vector<int64_t>& sizes, int axis) {
    require_rank_at_least("split", "x", x, 1);
    const int d = normalize_axis("split", axis, rank(x));
    int64_t total = 0;
    for (int64_t s : sizes) {
        if (s < 0) {
            op_error("split", "sizes must not be negative");
        }
        total += s;
    }
    if (total != x.shape[size_t(d)]) {
        op_error("split", "sizes add up to " + std::to_string(total) + ", the axis has " + std::to_string(x.shape[size_t(d)]));
    }
    std::vector<Tensor> pieces;
    int64_t start = 0;
    for (int64_t s : sizes) {
        pieces.push_back(slice(x, d, start, start + s));
        start += s;
    }
    return pieces;
}

std::vector<Tensor> unstack(const Tensor& x, int axis) {
    require_rank_at_least("unstack", "x", x, 1);
    const int d = normalize_axis("unstack", axis, rank(x));
    std::vector<Tensor> pieces;
    for (int64_t i = 0; i < x.shape[size_t(d)]; ++i) {
        pieces.push_back(select(x, d, i));
    }
    return pieces;
}

Tensor bitcast(const Tensor& x, DType dtype) {
    require_defined("bitcast", "x", x);
    if (dtype_size(dtype) != dtype_size(x.dtype)) {
        op_error("bitcast", std::string("reads the same bytes, so ") + dtype_name(x.dtype) + " and " + dtype_name(dtype) +
                                " must have the same size");
    }
    Tensor v = x;
    v.dtype = dtype;
    return v;
}

} // namespace mensurflow

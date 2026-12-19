// Validation, dispatch and autograd for data movement. The kernels get contiguous inputs; split and
// unstack only make views. flip, roll, repeat and reflect/replicate padding are one kernel (a copy
// through per-dimension index maps, see cpu::Remap); the maps are built here.
#include "mensurflow/ops/movement.hpp"

#include "core/autograd.hpp"
#include "core/dispatcher.hpp"
#include "mensurflow/ops/blas.hpp"

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

namespace mensurflow {

namespace {

// normalize_dim throws out_of_range; these ops document invalid_argument for a bad axis.
int checked_axis(int axis, int ndim, const char* op) {
    if (ndim == 0) {
        throw std::invalid_argument(std::string(op) + ": a 0-d tensor has no axis");
    }

    const int out = axis < 0 ? axis + ndim : axis;
    if (out < 0 || out >= ndim) {
        throw std::invalid_argument(std::string(op) + ": axis " + std::to_string(axis) +
                                    " is out of range for a " + std::to_string(ndim) + "-d tensor");
    }
    return out;
}

void require_indices(const Tensor& indices, const Tensor& x, const char* op) {
    if (!indices.defined()) {
        throw std::invalid_argument(std::string(op) + ": undefined indices");
    }
    if (indices.dtype() != DType::I64) {
        throw std::invalid_argument(std::string(op) + ": indices must have I64 dtype");
    }
    if (indices.device() != x.device()) {
        throw std::invalid_argument(std::string(op) + ": tensors must be on the same device");
    }
}

void validate_indices(const Tensor& indices, std::int64_t limit, const char* op) {
    for (std::int64_t value : indices.to_vector<std::int64_t>()) {
        if (value < 0 || value >= limit) {
            throw std::invalid_argument(std::string(op) + ": index " + std::to_string(value) +
                                        " is out of range");
        }
    }
}

// A private copy, so that changing the caller's tensor after the forward pass cannot change what
// backward reads.
Tensor saved_copy(const Tensor& t) {
    Tensor copy = Tensor::empty(t.shape(), t.dtype(), t.device());
    copy.copy_from(t);
    return copy;
}

void require_defined(const Tensor& x, const char* op) {
    if (!x.defined()) {
        throw std::invalid_argument(std::string(op) + ": undefined tensor");
    }
}

// The index maps of one remapping copy: out.size(d) == maps[d].size(), and an empty map with an
// unchanged size is the identity (it costs nothing: trailing identity dimensions are copied as
// whole blocks).
using Maps = std::vector<std::vector<std::int64_t>>;

Tensor remap(detail::OpId op, const Tensor& x, const Shape& out_shape, const Maps& maps,
             Execution execution) {
    Tensor out = Tensor::empty(out_shape, x.dtype(), x.device());
    if (out.numel() == 0) {
        return out;
    }
    const detail::autograd::NoGradGuard guard; // the views below are internal
    int mapped = x.dim();
    std::int64_t inner = 1;
    while (mapped > 0 && maps[static_cast<std::size_t>(mapped) - 1].empty()) {
        inner *= x.size(mapped - 1);
        --mapped;
    }
    if (mapped == 0) {
        return copy(x, execution);
    }
    Shape in_view(x.shape().begin(), x.shape().begin() + mapped);
    Shape out_view(out_shape.begin(), out_shape.begin() + mapped);
    in_view.push_back(inner);
    out_view.push_back(inner);
    std::vector<std::int64_t> flat;
    for (int d = 0; d < mapped; ++d) {
        const auto& map = maps[static_cast<std::size_t>(d)];
        if (map.empty()) {
            for (std::int64_t c = 0; c < x.size(d); ++c) {
                flat.push_back(c);
            }
        } else {
            flat.insert(flat.end(), map.begin(), map.end());
        }
    }
    const Tensor map_tensor =
        Tensor::from_vector(flat, {static_cast<std::int64_t>(flat.size())}, x.device());
    detail::dispatch(op, {{x.contiguous().view(in_view), map_tensor}, {out.view(out_view)}},
                     execution);
    return out;
}

// Records `backward` (gradient of out -> gradient of x) when x needs a gradient.
template <class Backward> void record_unary(Tensor& out, const Tensor& x, Backward backward) {
    if (!x.requires_grad()) {
        return;
    }
    detail::AutogradAccess::record(out, {x}, [x, backward](const Tensor& gradient) {
        detail::autograd::NoGradGuard guard;
        detail::autograd::propagate(x, backward(gradient));
    });
}

// The (before, after) amounts of `padding` (listed from the last dimension) per dimension, in
// dimension order; validates the list.
std::vector<std::int64_t> padding_per_dim(const Tensor& x,
                                          const std::vector<std::int64_t>& padding) {
    if (padding.size() % 2 != 0) {
        throw std::invalid_argument("pad: padding needs (before, after) pairs, got " +
                                    std::to_string(padding.size()) + " values");
    }
    const int ndim = x.dim();
    if (padding.size() / 2 > static_cast<std::size_t>(ndim)) {
        throw std::invalid_argument("pad: " + std::to_string(padding.size() / 2) +
                                    " padded dimensions for a " + std::to_string(ndim) +
                                    "-d tensor");
    }
    for (std::int64_t amount : padding) {
        if (amount < 0) {
            throw std::invalid_argument("pad: negative padding (cropping) is not supported, got " +
                                        std::to_string(amount));
        }
    }
    std::vector<std::int64_t> per_dim(static_cast<std::size_t>(2 * ndim), 0);
    for (std::size_t pair = 0; pair < padding.size() / 2; ++pair) {
        const std::size_t d = static_cast<std::size_t>(ndim) - 1 - pair;
        per_dim[2 * d] = padding[2 * pair];
        per_dim[2 * d + 1] = padding[2 * pair + 1];
    }
    return per_dim;
}

} // namespace

Tensor concat(const std::vector<Tensor>& tensors, int axis, Execution execution) {
    if (tensors.empty()) {
        throw std::invalid_argument("concat: no tensors");
    }
    for (const Tensor& t : tensors) {
        if (!t.defined()) {
            throw std::invalid_argument("concat: undefined tensor");
        }
    }
    const Tensor& first = tensors[0];
    const int dim = checked_axis(axis, first.dim(), "concat");
    Shape out_shape = first.shape();
    out_shape[static_cast<std::size_t>(dim)] = 0;
    for (std::size_t i = 0; i < tensors.size(); ++i) {
        const Tensor& t = tensors[i];
        if (t.dtype() != first.dtype()) {
            throw std::invalid_argument(std::string("concat: dtypes differ (") +
                                        dtype_name(first.dtype()) + " and " +
                                        dtype_name(t.dtype()) + ")");
        }
        if (t.device() != first.device()) {
            throw std::invalid_argument("concat: tensors are on " + to_string(first.device()) +
                                        " and " + to_string(t.device()) +
                                        "; move one with Tensor::to()");
        }
        bool same = t.dim() == first.dim();
        for (int d = 0; same && d < t.dim(); ++d) {
            same = d == dim || t.size(d) == first.size(d);
        }
        if (!same) {
            throw std::invalid_argument("concat: tensor " + std::to_string(i) + " has shape " +
                                        to_string(t.shape()) + ", which does not match " +
                                        to_string(first.shape()) + " outside axis " +
                                        std::to_string(dim));
        }
        out_shape[static_cast<std::size_t>(dim)] += t.size(dim);
    }

    Tensor out = Tensor::empty(out_shape, first.dtype(), first.device());
    if (out.numel() == 0) {
        return out;
    }
    detail::OpArgs args{{}, {out}};
    for (const Tensor& t : tensors) {
        args.inputs.push_back(t.contiguous());
    }
    args.axis = dim;
    detail::dispatch(detail::OpId::Concat, args, execution);
    return out;
}

std::vector<Tensor> split(const Tensor& x, const std::vector<std::int64_t>& sizes, int axis) {
    if (!x.defined()) {
        throw std::invalid_argument("split: undefined tensor");
    }
    const int dim = checked_axis(axis, x.dim(), "split");
    std::int64_t total = 0;
    for (std::int64_t size : sizes) {
        if (size < 0) {
            throw std::invalid_argument("split: sizes must be non-negative, got " +
                                        std::to_string(size));
        }
        total += size;
    }
    if (total != x.size(dim)) {
        throw std::invalid_argument("split: sizes add up to " + std::to_string(total) +
                                    ", but axis " + std::to_string(dim) + " has " +
                                    std::to_string(x.size(dim)) + " elements");
    }
    std::vector<Tensor> pieces;
    pieces.reserve(sizes.size());
    std::int64_t start = 0;
    for (std::int64_t size : sizes) {
        pieces.push_back(x.slice(dim, start, start + size));
        start += size;
    }
    return pieces;
}

std::vector<Tensor> split(const Tensor& x, std::int64_t size, int axis) {
    if (!x.defined()) {
        throw std::invalid_argument("split: undefined tensor");
    }
    const int dim = checked_axis(axis, x.dim(), "split");
    if (size < 1) {
        throw std::invalid_argument("split: size must be at least 1, got " + std::to_string(size));
    }
    std::vector<std::int64_t> sizes;
    for (std::int64_t left = x.size(dim); left > 0; left -= size) {
        sizes.push_back(left < size ? left : size);
    }
    if (sizes.empty()) {
        sizes.push_back(0); // an empty axis gives one empty piece, like torch.split
    }
    return split(x, sizes, dim);
}

Tensor pad(const Tensor& x, const std::vector<std::int64_t>& padding, float value,
           Execution execution) {
    return pad(x, padding, PadMode::Constant, value, execution);
}

Tensor pad(const Tensor& x, const std::vector<std::int64_t>& padding, PadMode mode, float value,
           Execution execution) {
    require_defined(x, "pad");
    // padding starts at the last dimension; per_dim holds (before, after) in dimension order.
    const std::vector<std::int64_t> per_dim = padding_per_dim(x, padding);
    const int ndim = x.dim();
    Shape out_shape = x.shape();
    for (int d = 0; d < ndim; ++d) {
        out_shape[static_cast<std::size_t>(d)] += per_dim[2 * d] + per_dim[2 * d + 1];
    }

    Tensor out;
    Maps maps(static_cast<std::size_t>(ndim)); // reflect / replicate: the source of each element
    if (padding.empty()) {
        out = copy(x, execution); // nothing to add, but the result is still a new tensor
    } else if (mode == PadMode::Constant) {
        out = Tensor::empty(out_shape, x.dtype(), x.device());
        if (out.numel() > 0) {
            detail::OpArgs args{{x.contiguous()}, {out}};
            args.alpha = value;
            args.padding = per_dim;
            detail::dispatch(detail::OpId::Pad, args, execution);
        }
    } else {
        const bool reflect = mode == PadMode::Reflect;
        for (int d = 0; d < ndim; ++d) {
            const std::int64_t before = per_dim[2 * d], after = per_dim[2 * d + 1];
            const std::int64_t size = x.size(d);
            if (before == 0 && after == 0) {
                continue;
            }
            if (reflect && (before >= size || after >= size)) {
                throw std::invalid_argument("pad: reflect padding (" + std::to_string(before) +
                                            ", " + std::to_string(after) +
                                            ") must be smaller than dimension " +
                                            std::to_string(d) + " of size " + std::to_string(size));
            }
            if (size == 0) {
                throw std::invalid_argument("pad: cannot replicate the edge of empty dimension " +
                                            std::to_string(d));
            }
            auto& map = maps[static_cast<std::size_t>(d)];
            for (std::int64_t c = 0; c < before + size + after; ++c) {
                const std::int64_t i = c - before;
                if (reflect) {
                    map.push_back(i < 0 ? -i : (i >= size ? 2 * (size - 1) - i : i));
                } else {
                    map.push_back(std::clamp<std::int64_t>(i, 0, size - 1));
                }
            }
        }
        out = remap(reflect ? detail::OpId::PadReflect : detail::OpId::PadReplicate, x, out_shape,
                    maps, execution);
    }

    record_unary(out, x, [per_dim, maps, mode, shape = x.shape(), execution](const Tensor& g) {
        if (mode == PadMode::Constant || maps.empty()) {
            Tensor inside = g;
            for (int d = 0; d < static_cast<int>(shape.size()); ++d) {
                inside = inside.slice(d, per_dim[2 * d], per_dim[2 * d] + shape[d]);
            }
            return inside.contiguous();
        }
        // Each padded dimension folds back through its map: the copies of an element add up.
        Tensor folded = g;
        Shape current = g.shape();
        for (int d = 0; d < static_cast<int>(shape.size()); ++d) {
            const auto& map = maps[static_cast<std::size_t>(d)];
            if (map.empty()) {
                continue;
            }
            current[static_cast<std::size_t>(d)] = shape[static_cast<std::size_t>(d)];
            const Tensor indices =
                Tensor::from_vector(map, {static_cast<std::int64_t>(map.size())}, g.device());
            folded = index_select_backward(folded, indices, current, d, execution);
        }
        return folded;
    });
    return out;
}

Tensor gather(const Tensor& x, const Tensor& indices, int axis, Execution execution) {
    if (!x.defined()) {
        throw std::invalid_argument("gather: undefined input");
    }
    require_indices(indices, x, "gather");
    const int dim = checked_axis(axis, x.dim(), "gather");
    if (indices.dim() != x.dim()) {
        throw std::invalid_argument("gather: indices must have the same rank as input");
    }
    for (int d = 0; d < x.dim(); ++d) {
        if (d != dim && indices.size(d) > x.size(d)) {
            throw std::invalid_argument("gather: indices exceed input size on dimension " +
                                        std::to_string(d));
        }
    }
    validate_indices(indices, x.size(dim), "gather");
    Tensor out = Tensor::empty(indices.shape(), x.dtype(), x.device());
    detail::OpArgs args{{x.contiguous(), indices.contiguous()}, {out}};
    args.axis = dim;
    detail::dispatch(detail::OpId::Gather, args, execution);
    if (x.requires_grad() && detail::autograd::enabled()) {
        record_unary(
            out, x,
            [saved = saved_copy(indices), shape = x.shape(), dim, execution](const Tensor& g) {
                return gather_backward(g, saved, shape, dim, execution);
            });
    }
    return out;
}

Tensor index_select(const Tensor& x, const Tensor& indices, int axis, Execution execution) {
    if (!x.defined()) {
        throw std::invalid_argument("index_select: undefined input");
    }
    require_indices(indices, x, "index_select");
    const int dim = checked_axis(axis, x.dim(), "index_select");
    if (indices.dim() != 1) {
        throw std::invalid_argument("index_select: indices must be one-dimensional");
    }
    validate_indices(indices, x.size(dim), "index_select");
    Shape output_shape = x.shape();
    output_shape[static_cast<std::size_t>(dim)] = indices.size(0);
    Tensor out = Tensor::empty(output_shape, x.dtype(), x.device());
    detail::OpArgs args{{x.contiguous(), indices.contiguous()}, {out}};
    args.axis = dim;
    detail::dispatch(detail::OpId::IndexSelect, args, execution);
    if (x.requires_grad() && detail::autograd::enabled()) {
        record_unary(
            out, x,
            [saved = saved_copy(indices), shape = x.shape(), dim, execution](const Tensor& g) {
                return index_select_backward(g, saved, shape, dim, execution);
            });
    }
    return out;
}

Tensor gather_backward(const Tensor& gradient, const Tensor& indices, const Shape& input_shape,
                       int axis, Execution execution) {
    require_defined(gradient, "gather_backward");
    require_indices(indices, gradient, "gather_backward");
    validate_shape(input_shape);
    const int ndim = static_cast<int>(input_shape.size());
    const int dim = checked_axis(axis, ndim, "gather_backward");
    if (gradient.shape() != indices.shape()) {
        throw std::invalid_argument("gather_backward: gradient " + to_string(gradient.shape()) +
                                    " must have the shape of indices " +
                                    to_string(indices.shape()));
    }
    if (indices.dim() != ndim) {
        throw std::invalid_argument("gather_backward: indices must have the rank of the input");
    }
    for (int d = 0; d < ndim; ++d) {
        if (d != dim && indices.size(d) > input_shape[static_cast<std::size_t>(d)]) {
            throw std::invalid_argument("gather_backward: indices exceed input size on dimension " +
                                        std::to_string(d));
        }
    }
    validate_indices(indices, input_shape[static_cast<std::size_t>(dim)], "gather_backward");
    Tensor out = Tensor::empty(input_shape, gradient.dtype(), gradient.device());
    if (out.numel() == 0) {
        return out;
    }
    detail::OpArgs args{{gradient.contiguous(), indices.contiguous()}, {out}};
    args.axis = dim;
    detail::dispatch(detail::OpId::GatherBackward, args, execution);
    return out;
}

Tensor index_select_backward(const Tensor& gradient, const Tensor& indices,
                             const Shape& input_shape, int axis, Execution execution) {
    require_defined(gradient, "index_select_backward");
    require_indices(indices, gradient, "index_select_backward");
    validate_shape(input_shape);
    const int dim =
        checked_axis(axis, static_cast<int>(input_shape.size()), "index_select_backward");
    if (indices.dim() != 1) {
        throw std::invalid_argument("index_select_backward: indices must be one-dimensional");
    }
    Shape expected = input_shape;
    expected[static_cast<std::size_t>(dim)] = indices.size(0);
    if (gradient.shape() != expected) {
        throw std::invalid_argument("index_select_backward: gradient " +
                                    to_string(gradient.shape()) + " must have shape " +
                                    to_string(expected));
    }
    validate_indices(indices, input_shape[static_cast<std::size_t>(dim)], "index_select_backward");
    Tensor out = Tensor::empty(input_shape, gradient.dtype(), gradient.device());
    if (out.numel() == 0) {
        return out;
    }
    detail::OpArgs args{{gradient.contiguous(), indices.contiguous()}, {out}};
    args.axis = dim;
    detail::dispatch(detail::OpId::IndexSelectBackward, args, execution);
    return out;
}

Tensor sum_to_shape(const Tensor& x, const Shape& shape, Execution execution) {
    require_defined(x, "sum_to_shape");
    validate_shape(shape);
    const int lead = x.dim() - static_cast<int>(shape.size());
    bool valid = lead >= 0;
    for (int d = 0; valid && d < static_cast<int>(shape.size()); ++d) {
        const std::int64_t target = shape[static_cast<std::size_t>(d)];
        valid = target == x.size(d + lead) || target == 1;
    }
    if (!valid) {
        throw std::invalid_argument("sum_to_shape: " + to_string(x.shape()) +
                                    " cannot be summed to " + to_string(shape) +
                                    " (each target size must match or be 1, aligned from the "
                                    "right)");
    }
    Tensor out;
    if (x.shape() == shape) {
        out = copy(x, execution);
    } else {
        out = Tensor::empty(shape, x.dtype(), x.device());
        if (out.numel() > 0) {
            const detail::autograd::NoGradGuard guard;
            Shape padded(static_cast<std::size_t>(lead), 1);
            padded.insert(padded.end(), shape.begin(), shape.end());
            detail::dispatch(detail::OpId::SumToShape, {{x.contiguous()}, {out.view(padded)}},
                             execution);
        }
    }
    record_unary(out, x,
                 [shape = x.shape()](const Tensor& g) { return g.expand(shape).contiguous(); });
    return out;
}

Tensor stack(const std::vector<Tensor>& tensors, int axis, Execution execution) {
    if (tensors.empty()) {
        throw std::invalid_argument("stack: no tensors");
    }
    for (const Tensor& t : tensors) {
        require_defined(t, "stack");
        if (t.shape() != tensors[0].shape()) {
            throw std::invalid_argument("stack: shapes differ (" + to_string(tensors[0].shape()) +
                                        " and " + to_string(t.shape()) + ")");
        }
    }
    const int dim = checked_axis(axis, tensors[0].dim() + 1, "stack");
    Tensor out;
    {
        const detail::autograd::NoGradGuard guard;
        std::vector<Tensor> pieces;
        pieces.reserve(tensors.size());
        for (const Tensor& t : tensors) {
            pieces.push_back(t.unsqueeze(dim));
        }
        out = concat(pieces, dim, execution);
    }
    const bool needs_grad = std::any_of(tensors.begin(), tensors.end(),
                                        [](const Tensor& t) { return t.requires_grad(); });
    if (needs_grad) {
        detail::AutogradAccess::record(out, tensors, [tensors, dim](const Tensor& gradient) {
            detail::autograd::NoGradGuard guard;
            for (std::size_t i = 0; i < tensors.size(); ++i) {
                if (tensors[i].requires_grad()) {
                    detail::autograd::propagate(
                        tensors[i],
                        gradient.select(dim, static_cast<std::int64_t>(i)).contiguous());
                }
            }
        });
    }
    return out;
}

std::vector<Tensor> unstack(const Tensor& x, int axis) {
    require_defined(x, "unstack");
    const int dim = checked_axis(axis, x.dim(), "unstack");
    std::vector<Tensor> pieces;
    pieces.reserve(static_cast<std::size_t>(x.size(dim)));
    for (std::int64_t i = 0; i < x.size(dim); ++i) {
        pieces.push_back(x.select(dim, i));
    }
    return pieces;
}

Tensor repeat(const Tensor& x, const std::vector<std::int64_t>& repeats, Execution execution) {
    require_defined(x, "repeat");
    if (repeats.size() < static_cast<std::size_t>(x.dim())) {
        throw std::invalid_argument("repeat: " + std::to_string(repeats.size()) +
                                    " repeats for a " + std::to_string(x.dim()) +
                                    "-d tensor (need at least one per dimension)");
    }
    for (std::int64_t r : repeats) {
        if (r < 0) {
            throw std::invalid_argument("repeat: repeats must be non-negative, got " +
                                        std::to_string(r));
        }
    }
    // x seen with leading dimensions of size 1, so that it has one dimension per repeat.
    Shape in_shape(repeats.size() - static_cast<std::size_t>(x.dim()), 1);
    in_shape.insert(in_shape.end(), x.shape().begin(), x.shape().end());
    Shape out_shape(repeats.size());
    Maps maps(repeats.size());
    for (std::size_t d = 0; d < repeats.size(); ++d) {
        out_shape[d] = in_shape[d] * repeats[d];
        if (repeats[d] != 1) {
            for (std::int64_t c = 0; c < out_shape[d]; ++c) {
                maps[d].push_back(c % in_shape[d]);
            }
        }
    }
    Tensor out;
    {
        const detail::autograd::NoGradGuard guard;
        out =
            remap(detail::OpId::Repeat, x.contiguous().view(in_shape), out_shape, maps, execution);
    }
    // Output dimension d is [repeats[d], in_shape[d]] in row-major order; the gradient sums over
    // the copies.
    record_unary(out, x, [in_shape, repeats, shape = x.shape(), execution](const Tensor& g) {
        Shape split, kept;
        for (std::size_t d = 0; d < in_shape.size(); ++d) {
            split.insert(split.end(), {repeats[d], in_shape[d]});
            kept.insert(kept.end(), {1, in_shape[d]});
        }
        return sum_to_shape(g.contiguous().view(split), kept, execution).view(shape);
    });
    return out;
}

Tensor flip(const Tensor& x, const std::vector<int>& dims, Execution execution) {
    require_defined(x, "flip");
    Maps maps(static_cast<std::size_t>(x.dim()));
    std::vector<bool> seen(static_cast<std::size_t>(x.dim()), false);
    for (int d : dims) {
        const int axis = checked_axis(d, x.dim(), "flip");
        if (seen[static_cast<std::size_t>(axis)]) {
            throw std::invalid_argument("flip: dimension " + std::to_string(d) +
                                        " appears more than once");
        }
        seen[static_cast<std::size_t>(axis)] = true;
        for (std::int64_t c = x.size(axis) - 1; c >= 0; --c) {
            maps[static_cast<std::size_t>(axis)].push_back(c);
        }
    }
    Tensor out = remap(detail::OpId::Flip, x, x.shape(), maps, execution);
    record_unary(out, x, [dims, execution](const Tensor& g) { return flip(g, dims, execution); });
    return out;
}

Tensor roll(const Tensor& x, const std::vector<std::int64_t>& shifts, const std::vector<int>& dims,
            Execution execution) {
    require_defined(x, "roll");
    Tensor out;
    if (dims.empty()) {
        if (shifts.size() != 1) {
            throw std::invalid_argument("roll: without dims, roll takes one shift, got " +
                                        std::to_string(shifts.size()));
        }
        const detail::autograd::NoGradGuard guard;
        const Tensor flat = x.contiguous().view({x.numel()});
        out = roll(flat, shifts, {0}, execution).view(x.shape());
    } else {
        if (shifts.size() != dims.size()) {
            throw std::invalid_argument("roll: " + std::to_string(shifts.size()) + " shifts for " +
                                        std::to_string(dims.size()) + " dimensions");
        }
        std::vector<std::int64_t> total(static_cast<std::size_t>(x.dim()), 0);
        for (std::size_t i = 0; i < dims.size(); ++i) {
            const int axis = checked_axis(dims[i], x.dim(), "roll");
            const std::int64_t size = x.size(axis);
            if (size > 0) {
                total[static_cast<std::size_t>(axis)] =
                    ((total[static_cast<std::size_t>(axis)] + shifts[i]) % size + size) % size;
            }
        }
        Maps maps(static_cast<std::size_t>(x.dim()));
        for (int d = 0; d < x.dim(); ++d) {
            const std::int64_t shift = total[static_cast<std::size_t>(d)];
            const std::int64_t size = x.size(d);
            for (std::int64_t c = 0; shift != 0 && c < size; ++c) {
                maps[static_cast<std::size_t>(d)].push_back((c - shift + size) % size);
            }
        }
        out = remap(detail::OpId::Roll, x, x.shape(), maps, execution);
    }
    record_unary(out, x, [shifts, dims, execution](const Tensor& g) {
        std::vector<std::int64_t> back(shifts.size());
        std::transform(shifts.begin(), shifts.end(), back.begin(),
                       [](std::int64_t s) { return -s; });
        return roll(g, back, dims, execution);
    });
    return out;
}

namespace {

Tensor triangle(detail::OpId op, const Tensor& x, std::int64_t diagonal, Execution execution) {
    require_defined(x, detail::op_name(op));
    if (x.dim() < 2) {
        throw std::invalid_argument(std::string(detail::op_name(op)) +
                                    ": needs a tensor of rank 2 or more, got " +
                                    to_string(x.shape()));
    }
    Tensor out = Tensor::empty(x.shape(), x.dtype(), x.device());
    if (out.numel() > 0) {
        detail::OpArgs args{{x.contiguous()}, {out}};
        args.diagonal = diagonal;
        detail::dispatch(op, args, execution);
    }
    record_unary(out, x, [op, diagonal, execution](const Tensor& g) {
        return triangle(op, g, diagonal, execution);
    });
    return out;
}

} // namespace

Tensor tril(const Tensor& x, std::int64_t diagonal, Execution execution) {
    return triangle(detail::OpId::Tril, x, diagonal, execution);
}

Tensor triu(const Tensor& x, std::int64_t diagonal, Execution execution) {
    return triangle(detail::OpId::Triu, x, diagonal, execution);
}

// ---- depth_to_space / space_to_depth ---------------------------------------------------------

namespace {

Tensor depth_space(detail::OpId op, const Tensor& x, std::int64_t block, DepthToSpaceMode mode,
                   Execution execution) {
    const char* name = detail::op_name(op);
    require_defined(x, name);
    if (x.dim() != 4) {
        throw std::invalid_argument(std::string(name) + ": needs an NCHW tensor of rank 4, got " +
                                    to_string(x.shape()));
    }
    if (block < 1) {
        throw std::invalid_argument(std::string(name) + ": block_size must be at least 1, got " +
                                    std::to_string(block));
    }
    const bool to_space = op == detail::OpId::DepthToSpace;
    Shape out_shape = x.shape();
    if (to_space) {
        if (x.size(1) % (block * block) != 0) {
            throw std::invalid_argument(
                std::string(name) + ": " + std::to_string(x.size(1)) +
                " channels are not a multiple of block_size^2 = " + std::to_string(block * block));
        }
        out_shape = {x.size(0), x.size(1) / (block * block), x.size(2) * block, x.size(3) * block};
    } else {
        if (x.size(2) % block != 0 || x.size(3) % block != 0) {
            throw std::invalid_argument(std::string(name) + ": height and width of " +
                                        to_string(x.shape()) + " must be multiples of " +
                                        std::to_string(block));
        }
        out_shape = {x.size(0), x.size(1) * block * block, x.size(2) / block, x.size(3) / block};
    }
    Tensor out = Tensor::empty(out_shape, x.dtype(), x.device());
    if (out.numel() > 0) {
        detail::OpArgs args{{x.contiguous()}, {out}};
        args.block_shape = {block};
        args.crd = mode == DepthToSpaceMode::CRD;
        detail::dispatch(op, args, execution);
    }
    record_unary(out, x, [to_space, block, mode, execution](const Tensor& g) {
        return to_space ? space_to_depth(g, block, mode, execution)
                        : depth_to_space(g, block, mode, execution);
    });
    return out;
}

} // namespace

Tensor depth_to_space(const Tensor& x, std::int64_t block_size, DepthToSpaceMode mode,
                      Execution execution) {
    return depth_space(detail::OpId::DepthToSpace, x, block_size, mode, execution);
}

Tensor space_to_depth(const Tensor& x, std::int64_t block_size, DepthToSpaceMode mode,
                      Execution execution) {
    return depth_space(detail::OpId::SpaceToDepth, x, block_size, mode, execution);
}

// ---- space_to_batch / batch_to_space ---------------------------------------------------------

namespace {

// Validates the blocks and the (before, after) amounts of space_to_batch / batch_to_space and runs
// the op. The unblocked tensor is seen as [batch, middle, space..., inner] and the blocked one as
// [blocks * batch, middle, blocked..., inner].
Tensor space_batch(detail::OpId op, const Tensor& x, const std::vector<std::int64_t>& block,
                   const std::vector<std::int64_t>& amounts, int spatial_axis,
                   Execution execution) {
    const char* name = detail::op_name(op);
    require_defined(x, name);
    const bool to_batch = op == detail::OpId::SpaceToBatch;
    const int m = static_cast<int>(block.size());
    if (m == 0) {
        throw std::invalid_argument(std::string(name) + ": block_shape is empty");
    }
    if (spatial_axis < 1 || spatial_axis + m > x.dim()) {
        throw std::invalid_argument(std::string(name) + ": " + std::to_string(m) +
                                    " blocked dimensions from axis " +
                                    std::to_string(spatial_axis) +
                                    " do not fit after the batch "
                                    "dimension of " +
                                    to_string(x.shape()));
    }
    std::vector<std::int64_t> pairs = amounts;
    if (pairs.empty()) {
        pairs.assign(static_cast<std::size_t>(2 * m), 0);
    }
    if (pairs.size() != static_cast<std::size_t>(2 * m)) {
        throw std::invalid_argument(std::string(name) + ": needs " + std::to_string(2 * m) +
                                    " (before, after) amounts, got " +
                                    std::to_string(pairs.size()));
    }
    std::int64_t blocks = 1;
    for (int d = 0; d < m; ++d) {
        const auto du = static_cast<std::size_t>(d);
        if (block[du] < 1) {
            throw std::invalid_argument(std::string(name) +
                                        ": block sizes must be at least 1, got " +
                                        std::to_string(block[du]));
        }
        if (pairs[2 * du] < 0 || pairs[2 * du + 1] < 0) {
            throw std::invalid_argument(std::string(name) + ": " +
                                        (to_batch ? "paddings" : "crops") +
                                        " must be non-negative");
        }
        blocks *= block[du];
    }
    Shape out_shape = x.shape();
    Shape space(static_cast<std::size_t>(m)), blocked(static_cast<std::size_t>(m));
    for (int d = 0; d < m; ++d) {
        const auto du = static_cast<std::size_t>(d);
        const std::int64_t size = x.size(spatial_axis + d);
        const std::int64_t span = pairs[2 * du] + pairs[2 * du + 1];
        if (to_batch) {
            if ((size + span) % block[du] != 0) {
                throw std::invalid_argument(
                    std::string(name) + ": dimension " + std::to_string(spatial_axis + d) +
                    " of size " + std::to_string(size) + " plus padding " + std::to_string(span) +
                    " is not a multiple of block " + std::to_string(block[du]));
            }
            space[du] = size;
            blocked[du] = (size + span) / block[du];
        } else {
            if (span > size * block[du]) {
                throw std::invalid_argument(std::string(name) + ": crops of " +
                                            std::to_string(span) + " exceed dimension " +
                                            std::to_string(spatial_axis + d) + " of size " +
                                            std::to_string(size * block[du]));
            }
            blocked[du] = size;
            space[du] = size * block[du] - span;
        }
        out_shape[static_cast<std::size_t>(spatial_axis + d)] = to_batch ? blocked[du] : space[du];
    }
    if (to_batch) {
        out_shape[0] = x.size(0) * blocks;
    } else {
        if (x.size(0) % blocks != 0) {
            throw std::invalid_argument(std::string(name) + ": batch " + std::to_string(x.size(0)) +
                                        " is not a multiple of the " + std::to_string(blocks) +
                                        " blocks");
        }
        out_shape[0] = x.size(0) / blocks;
    }
    Tensor out = Tensor::empty(out_shape, x.dtype(), x.device());
    if (out.numel() > 0 && x.numel() > 0) {
        const detail::autograd::NoGradGuard guard; // the views below are internal
        std::int64_t middle = 1, inner = 1;
        for (int d = 1; d < spatial_axis; ++d) {
            middle *= x.size(d);
        }
        for (int d = spatial_axis + m; d < x.dim(); ++d) {
            inner *= x.size(d);
        }
        const std::int64_t batch = to_batch ? x.size(0) : out_shape[0];
        Shape unblocked_view{batch, middle}, blocked_view{batch * blocks, middle};
        unblocked_view.insert(unblocked_view.end(), space.begin(), space.end());
        blocked_view.insert(blocked_view.end(), blocked.begin(), blocked.end());
        unblocked_view.push_back(inner);
        blocked_view.push_back(inner);
        detail::OpArgs args{{x.contiguous().view(to_batch ? unblocked_view : blocked_view)},
                            {out.view(to_batch ? blocked_view : unblocked_view)}};
        args.block_shape = block;
        args.padding = pairs;
        detail::dispatch(op, args, execution);
    } else if (out.numel() > 0) {
        out = Tensor::zeros(out_shape, x.dtype(), x.device()); // only padding
    }
    record_unary(out, x, [to_batch, block, pairs, spatial_axis, execution](const Tensor& g) {
        return to_batch ? batch_to_space(g, block, pairs, spatial_axis, execution)
                        : space_to_batch(g, block, pairs, spatial_axis, execution);
    });
    return out;
}

} // namespace

Tensor space_to_batch(const Tensor& x, const std::vector<std::int64_t>& block_shape,
                      const std::vector<std::int64_t>& paddings, int spatial_axis,
                      Execution execution) {
    return space_batch(detail::OpId::SpaceToBatch, x, block_shape, paddings, spatial_axis,
                       execution);
}

Tensor batch_to_space(const Tensor& x, const std::vector<std::int64_t>& block_shape,
                      const std::vector<std::int64_t>& crops, int spatial_axis,
                      Execution execution) {
    return space_batch(detail::OpId::BatchToSpace, x, block_shape, crops, spatial_axis, execution);
}

// ---- reverse_sequence ------------------------------------------------------------------------

Tensor reverse_sequence(const Tensor& x, const Tensor& lengths, int seq_axis, int batch_axis,
                        Execution execution) {
    require_defined(x, "reverse_sequence");
    require_indices(lengths, x, "reverse_sequence");
    const int seq = checked_axis(seq_axis, x.dim(), "reverse_sequence");
    const int batch = checked_axis(batch_axis, x.dim(), "reverse_sequence");
    if (seq == batch) {
        throw std::invalid_argument("reverse_sequence: seq_axis and batch_axis are both " +
                                    std::to_string(seq));
    }
    if (lengths.dim() != 1 || lengths.size(0) != x.size(batch)) {
        throw std::invalid_argument("reverse_sequence: lengths " + to_string(lengths.shape()) +
                                    " must be one-dimensional with one entry per batch entry (" +
                                    std::to_string(x.size(batch)) + ")");
    }
    const std::int64_t limit = x.size(seq);
    for (const std::int64_t length : lengths.to_vector<std::int64_t>()) {
        if (length < 0 || length > limit) {
            throw std::invalid_argument("reverse_sequence: length " + std::to_string(length) +
                                        " is outside [0, " + std::to_string(limit) + "]");
        }
    }
    Tensor out = Tensor::empty(x.shape(), x.dtype(), x.device());
    const Tensor saved = saved_copy(lengths);
    if (out.numel() > 0) {
        const detail::autograd::NoGradGuard guard;
        // x as [outer, a, middle, b, inner] with a, b the two axes in order.
        const int first = std::min(seq, batch);
        const int second = std::max(seq, batch);
        std::int64_t outer = 1, middle = 1, inner = 1;
        for (int d = 0; d < first; ++d) {
            outer *= x.size(d);
        }
        for (int d = first + 1; d < second; ++d) {
            middle *= x.size(d);
        }
        for (int d = second + 1; d < x.dim(); ++d) {
            inner *= x.size(d);
        }
        const Shape view{outer, x.size(first), middle, x.size(second), inner};
        detail::OpArgs args{{x.contiguous().view(view), saved}, {out.view(view)}};
        args.axis = seq == first ? 1 : 3;
        detail::dispatch(detail::OpId::ReverseSequence, args, execution);
    }
    record_unary(out, x, [saved, seq, batch, execution](const Tensor& g) {
        return reverse_sequence(g, saved, seq, batch, execution);
    });
    return out;
}

// ---- bitcast ---------------------------------------------------------------------------------

Tensor bitcast(const Tensor& x, DType dtype, Execution execution) {
    require_defined(x, "bitcast");
    if (dtype_size(dtype) != dtype_size(x.dtype())) {
        throw std::invalid_argument(std::string("bitcast: ") + dtype_name(x.dtype()) + " (" +
                                    std::to_string(dtype_size(x.dtype())) + " bytes) and " +
                                    dtype_name(dtype) + " (" + std::to_string(dtype_size(dtype)) +
                                    " bytes) differ in size");
    }
    if (dtype == DType::Bool && x.dtype() != DType::Bool) {
        throw std::invalid_argument(std::string("bitcast: ") + dtype_name(x.dtype()) +
                                    " bytes are not valid Bool values (0 or 1); compare instead");
    }
    Tensor out = Tensor::empty(x.shape(), dtype, x.device());
    if (out.numel() > 0) {
        detail::dispatch(detail::OpId::Bitcast, {{x.contiguous()}, {out}}, execution);
    }
    return out;
}

} // namespace mensurflow

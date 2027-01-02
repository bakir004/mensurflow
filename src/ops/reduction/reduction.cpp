// The reduction controllers. Six ops have kernels (cpu_reduce, gpu_reduce); var, std, logsumexp, norm,
// normalize, softmax and log_softmax are built from them and elementwise ops, so they run wherever those do.
#include <mensurflow/elementwise.hpp>
#include <mensurflow/movement.hpp>
#include <mensurflow/reduction.hpp>

#include "backends/cpu/backend.hpp"
#include "backends/gpu.hpp"
#include "ops/elementwise/elementwise.hpp"
#include "ops/ops.hpp"
#include "ops/tuned.hpp"
#include "ops/reduction/reduction.hpp"
#include "tensor/layout.hpp"
#include "tensor/tensor.hpp"

#include <algorithm>
#include <cmath>
#include <optional>
#include <string>

namespace mensurflow {

const char* name_of(ReduceOp op) {
    switch (op) {
    case ReduceOp::sum: return "sum";
    case ReduceOp::prod: return "prod";
    case ReduceOp::max: return "max";
    case ReduceOp::min: return "min";
    case ReduceOp::sum_squares: return "sum_of_squares";
    case ReduceOp::any: return "any";
    case ReduceOp::all: return "all";
    case ReduceOp::argmax: return "argmax";
    case ReduceOp::argmin: return "argmin";
    case ReduceOp::sum_abs: return "sum_of_abs";
    }
    return "reduce";
}

// The reduced axes, normalized and distinct; none given means every axis.
static std::vector<int> reduce_axes(const char* op, const Tensor& x, const Axes& axes) {
    std::vector<int> out;
    if (axes.list.empty()) {
        for (int d = 0; d < rank(x); ++d) {
            out.push_back(d);
        }
        return out;
    }
    for (int axis : axes.list) {
        const int d = normalize_axis(op, axis, rank(x));
        if (rank(x) == 0) {
            continue; // axis 0 or -1 of a 0-d tensor: the tensor itself
        }
        if (std::find(out.begin(), out.end(), d) != out.end()) {
            op_error(op, "axis " + std::to_string(d) + " appears twice");
        }
        out.push_back(d);
    }
    return out;
}

static int64_t reduced_count(const Tensor& x, const std::vector<int>& axes) {
    int64_t n = 1;
    for (int d : axes) {
        n *= x.shape[size_t(d)];
    }
    return n;
}

// The result's shape: the kept axes, and the reduced ones as 1 when keepdim.
static Shape result_shape(const Tensor& x, const std::vector<int>& axes, bool keepdim) {
    Shape s;
    for (int d = 0; d < rank(x); ++d) {
        const bool reduced = std::find(axes.begin(), axes.end(), d) != axes.end();
        if (!reduced || keepdim) {
            s.push_back(reduced ? 1 : x.shape[size_t(d)]);
        }
    }
    return s;
}

static DType reduce_dtype(ReduceOp op, DType input) {
    switch (op) {
    case ReduceOp::any:
    case ReduceOp::all:
        return DType::boolean;
    case ReduceOp::argmax:
    case ReduceOp::argmin:
        return DType::i64;
    case ReduceOp::sum:
    case ReduceOp::prod:
        return input == DType::f32 ? DType::f32 : DType::i64;
    default:
        return input;
    }
}

static void require_reduce_dtype(ReduceOp op, const Tensor& x) {
    switch (op) {
    case ReduceOp::any:
    case ReduceOp::all:
    case ReduceOp::sum:
    case ReduceOp::prod:
        return require_defined(name_of(op), "x", x);
    case ReduceOp::sum_squares:
    case ReduceOp::sum_abs:
        return require_dtype(name_of(op), "x", x, {DType::f32});
    default:
        return require_dtype(name_of(op), "x", x, {DType::f32, DType::i32, DType::i64});
    }
}

// The reduced axes as a key option: bit d set for each reduced axis d.
static UserParam axes_option(const char* op, const Tensor& x, const Axes& axes) {
    int64_t mask = 0;
    for (int d : reduce_axes(op, x, axes)) {
        mask |= int64_t(1) << d;
    }
    return {"axes", mask, false};
}

// The one reduction path: checks, the output, then the CPU or GPU kernel. scale multiplies f32 sums (mean).
static Tensor reduce(ReduceOp op, const Tensor& x, const Axes& axes_in, bool keepdim, double scale, const Kernel& how) {
    const char* name = name_of(op);
    require_reduce_dtype(op, x);
    const std::vector<int> axes = reduce_axes(name, x, axes_in);
    const bool needs_element = op == ReduceOp::max || op == ReduceOp::min || op == ReduceOp::argmax || op == ReduceOp::argmin;
    const Shape shape = result_shape(x, axes, keepdim);
    if (needs_element && reduced_count(x, axes) == 0 && numel(shape) > 0) {
        op_error(name, "reduces over no elements, which have no " + std::string(name));
    }
    const TunedScope tuned(name, gpu_use, how, {x}, {axes_option(name, x, axes_in)},
                           [=](const std::vector<Tensor>& in, const Kernel& k) { reduce(op, in[0], axes_in, keepdim, scale, k); });
    Kernel k = tuned.how;
    k.device = op_device(name, k.device, {{"x", &x}});
    const bool gpu = k.device.kind != DeviceKind::cpu;
    Tensor out = output_on(shape, reduce_dtype(op, x.dtype), k.device);
    if (numel(out) == 0) {
        return out;
    }
    if (!gpu) {
        cpu_reduce(op, out, x, axes, scale, k);
        return out;
    }
    int64_t n = 0, stride = 0;
    if (reduced_run(x, axes, n, stride)) {
        gpu_reduce(op, out, x, axes, float(scale), k);
        return out;
    }
    // Several runs (batch_norm's N and H·W): the last axes first while they form one run, then the rest over
    // that smaller result, which the same reduction combines (the squares and |x| taken in the first step
    // only), so x is never copied. The arg ops take one axis, so never come here.
    std::vector<int> tail = {axes.back()};
    while (tail.size() < axes.size() && axes[axes.size() - tail.size() - 1] == tail.front() - 1 &&
           reduced_run(x, {axes[axes.size() - tail.size() - 1], tail.front()}, n, stride)) {
        tail.insert(tail.begin(), tail.front() - 1);
    }
    if (reduced_run(x, tail, n, stride)) {
        Tensor first = output_on(result_shape(x, tail, true), out.dtype, k.device);
        gpu_reduce(op, first, x, tail, 1, k);
        const std::vector<int> rest(axes.begin(), axes.end() - std::ptrdiff_t(tail.size()));
        const bool summed = op == ReduceOp::sum_squares || op == ReduceOp::sum_abs;
        Tensor folded = reduce(summed ? ReduceOp::sum : op, first, Axes(rest), true, scale, k);
        return reshape(folded, shape);
    }
    // Otherwise the reduced axes last, copied on the GPU into one contiguous run.
    std::vector<int> order, last;
    for (int d = 0; d < rank(x); ++d) {
        if (std::find(axes.begin(), axes.end(), d) == axes.end()) {
            order.push_back(d);
        }
    }
    for (size_t i = 0; i < axes.size(); ++i) {
        last.push_back(int(order.size() + i));
    }
    order.insert(order.end(), axes.begin(), axes.end());
    gpu_reduce(op, out, contiguous(permute(x, order), k), last, float(scale), k);
    return out;
}

Tensor sum(const Tensor& x, Axes axes, bool keepdim, Kernel how) { return reduce(ReduceOp::sum, x, axes, keepdim, 1, how); }
Tensor prod(const Tensor& x, Axes axes, bool keepdim, Kernel how) { return reduce(ReduceOp::prod, x, axes, keepdim, 1, how); }
Tensor max(const Tensor& x, Axes axes, bool keepdim, Kernel how) { return reduce(ReduceOp::max, x, axes, keepdim, 1, how); }
Tensor min(const Tensor& x, Axes axes, bool keepdim, Kernel how) { return reduce(ReduceOp::min, x, axes, keepdim, 1, how); }
Tensor any(const Tensor& x, Axes axes, bool keepdim, Kernel how) { return reduce(ReduceOp::any, x, axes, keepdim, 1, how); }
Tensor all(const Tensor& x, Axes axes, bool keepdim, Kernel how) { return reduce(ReduceOp::all, x, axes, keepdim, 1, how); }

Tensor sum_of_squares(const Tensor& x, Axes axes, bool keepdim, Kernel how) {
    return reduce(ReduceOp::sum_squares, x, axes, keepdim, 1, how);
}

Tensor sum_of_abs(const Tensor& x, Axes axes, bool keepdim, const Kernel& how) {
    return reduce(ReduceOp::sum_abs, x, axes, keepdim, 1, how);
}

Tensor sum_to_shape(const Tensor& x, const Shape& shape, Kernel how) {
    require_defined("sum_to_shape", "x", x);
    if (shape.size() > x.shape.size()) {
        op_error("sum_to_shape", shape_text(x.shape) + " has fewer axes than " + shape_text(shape));
    }
    const size_t skip = x.shape.size() - shape.size();
    std::vector<int> axes;
    for (size_t d = 0; d < x.shape.size(); ++d) {
        const int64_t want = d < skip ? 1 : shape[d - skip];
        if (d >= skip && want == x.shape[d]) {
            continue;
        }
        if (want != 1) {
            op_error("sum_to_shape", shape_text(x.shape) + " does not sum to " + shape_text(shape) + ": axis " +
                                         std::to_string(d) + " is " + std::to_string(x.shape[d]) + ", not 1");
        }
        axes.push_back(int(d));
    }
    if (axes.empty()) {
        return x;
    }
    const TunedScope tuned("sum_to_shape", gpu_use, how, {x}, {axes_option("sum_to_shape", x, Axes(axes))},
                           [=](const std::vector<Tensor>& in, const Kernel& k) { sum_to_shape(in[0], shape, k); });
    return reshape(sum(x, Axes(axes), true, tuned.how), shape);
}

Tensor mean(const Tensor& x, Axes axes, bool keepdim, Kernel how) {
    const TunedScope tuned("mean", gpu_use, how, {x}, {axes_option("mean", x, axes)},
                           [=](const std::vector<Tensor>& in, const Kernel& k) { mean(in[0], axes, keepdim, k); });
    how = tuned.how;
    require_dtype("mean", "x", x, {DType::f32});
    const int64_t n = reduced_count(x, reduce_axes("mean", x, axes));
    return reduce(ReduceOp::sum, x, axes, keepdim, n == 0 ? NAN : 1.0 / double(n), how);
}

// var or std of x over only its last axis, on a GPU with the rows kernel: x contiguous and enough rows to
// fill the GPU (a workgroup per row). Else none.
static std::optional<Tensor> rows_variance(RowsOp op, const Tensor& x, const std::vector<int>& reduced, double scale,
                                           bool keepdim, const Kernel& how) {
    Kernel k = how;
    k.device = op_device(op == RowsOp::var ? "var" : "std", how.device, {{"x", &x}});
    const int64_t n = rank(x) == 0 ? 0 : x.shape.back();
    if (k.device.kind == DeviceKind::cpu || reduced.size() != 1 || reduced[0] != rank(x) - 1 || !is_contiguous(x) ||
        n == 0 || (numel(x) / n < 64 && n > 65536)) {
        return std::nullopt;
    }
    Shape shape = x.shape;
    if (keepdim) {
        shape.back() = 1;
    } else {
        shape.pop_back();
    }
    return reshape(gpu_rows(op, x, n, {}, float(scale), k), shape);
}

Tensor var(const Tensor& x, Axes axes, double correction, bool keepdim, Kernel how) {
    const TunedScope tuned("var", gpu_use, how, {x}, {axes_option("var", x, axes)},
                           [=](const std::vector<Tensor>& in, const Kernel& k) { var(in[0], axes, correction, keepdim, k); });
    how = tuned.how;
    require_dtype("var", "x", x, {DType::f32});
    if (correction < 0) {
        op_error("var", "correction must not be negative");
    }
    const std::vector<int> reduced = reduce_axes("var", x, axes);
    const int64_t n = reduced_count(x, reduced);
    const double scale = 1.0 / std::max(double(n) - correction, 0.0);
    if (const std::optional<Tensor> v = rows_variance(RowsOp::var, x, reduced, scale, keepdim, how)) {
        return *v;
    }
    const Tensor deviation = sub(x, mean(x, axes, true, how), how);
    return reduce(ReduceOp::sum_squares, deviation, axes, keepdim, scale, how);
}

Tensor std(const Tensor& x, Axes axes, double correction, bool keepdim, Kernel how) {
    const TunedScope tuned("std", gpu_use, how, {x}, {axes_option("std", x, axes)},
                           [=](const std::vector<Tensor>& in, const Kernel& k) { std(in[0], axes, correction, keepdim, k); });
    how = tuned.how;
    require_dtype("std", "x", x, {DType::f32});
    const std::vector<int> reduced = reduce_axes("std", x, axes);
    const double scale = 1.0 / std::max(double(reduced_count(x, reduced)) - correction, 0.0);
    if (correction >= 0) {
        if (const std::optional<Tensor> v = rows_variance(RowsOp::std, x, reduced, scale, keepdim, how)) {
            return *v;
        }
    }
    return sqrt(var(x, axes, correction, keepdim, how), how);
}

// max(x) along axes with keepdim, as 0 where it is not finite, so x - m is never inf - inf.
static Tensor finite_max(const Tensor& x, const Axes& axes, const Kernel& how) {
    return unary(UnaryOp::finite_or_zero, max(x, axes, true, how), how);
}

Tensor logsumexp(const Tensor& x, Axes axes, bool keepdim, Kernel how) {
    const TunedScope tuned("logsumexp", gpu_use, how, {x}, {axes_option("logsumexp", x, axes)},
                           [=](const std::vector<Tensor>& in, const Kernel& k) { logsumexp(in[0], axes, keepdim, k); });
    how = tuned.how;
    require_dtype("logsumexp", "x", x, {DType::f32});
    const std::vector<int> reduced = reduce_axes("logsumexp", x, axes);
    if (reduced_count(x, reduced) == 0) { // the log of an empty sum
        Kernel k = how;
        k.device = op_device("logsumexp", how.device, {{"x", &x}});
        Tensor out = output_on(result_shape(x, reduced, keepdim), DType::f32, k.device);
        if (numel(out) > 0) {
            unary_into(UnaryOp::fill, out, out, k, -INFINITY);
        }
        return out;
    }
    const Tensor m = finite_max(x, axes, how);
    const Tensor r = add(log(sum(exp(sub(x, m, how), how), axes, true, how), how), m, how);
    return keepdim ? r : reshape(r, result_shape(x, reduced, false));
}

Tensor norm(const Tensor& x, double p, Axes axes, bool keepdim, Kernel how) {
    const TunedScope tuned("norm", gpu_use, how, {x}, {axes_option("norm", x, axes)},
                           [=](const std::vector<Tensor>& in, const Kernel& k) { norm(in[0], p, axes, keepdim, k); });
    how = tuned.how;
    require_dtype("norm", "x", x, {DType::f32});
    if (!(p > 0) && p != -INFINITY) {
        op_error("norm", "p must be positive or +-infinity, got " + std::to_string(p));
    }
    if (p == 2) {
        return sqrt(sum_of_squares(x, axes, keepdim, how), how);
    }
    if (p == 1) {
        return sum_of_abs(x, axes, keepdim, how);
    }
    const Tensor a = abs(x, how);
    if (p == INFINITY) {
        return max(a, axes, keepdim, how);
    }
    if (p == -INFINITY) {
        return min(a, axes, keepdim, how);
    }
    const Tensor powered = sum(unary(UnaryOp::pow_scalar, a, how, float(p)), axes, keepdim, how);
    return unary(UnaryOp::pow_scalar, powered, how, float(1.0 / p));
}

Tensor normalize(const Tensor& x, double p, int axis, double eps, Kernel how) {
    const TunedScope tuned("normalize", gpu_use, how, {x}, {axes_option("normalize", x, axis)},
                           [=](const std::vector<Tensor>& in, const Kernel& k) { normalize(in[0], p, axis, eps, k); });
    how = tuned.how;
    require_rank_at_least("normalize", "x", x, 1);
    if (!(eps >= 0)) {
        op_error("normalize", "eps must not be negative");
    }
    const Tensor n = norm(x, p, axis, true, how);
    return div(x, unary(UnaryOp::clamp, n, how, float(eps), INFINITY), how);
}

static Tensor arg(ReduceOp op, const Tensor& x, const Axes& axes, bool keepdim, const Kernel& how) {
    return reduce(op, x, axes, keepdim, 1, how);
}

Tensor argmax(const Tensor& x, Kernel how) { return arg(ReduceOp::argmax, reshape(x, {-1}), 0, false, how); }
Tensor argmin(const Tensor& x, Kernel how) { return arg(ReduceOp::argmin, reshape(x, {-1}), 0, false, how); }
Tensor argmax(const Tensor& x, int axis, bool keepdim, Kernel how) { return arg(ReduceOp::argmax, x, axis, keepdim, how); }
Tensor argmin(const Tensor& x, int axis, bool keepdim, Kernel how) { return arg(ReduceOp::argmin, x, axis, keepdim, how); }

static Tensor scan(const char* op, bool product, const Tensor& x, int axis, bool reverse, const Kernel& how) {
    require_defined(op, "x", x);
    const int d = normalize_axis(op, axis, rank(x));
    const TunedScope tuned(op, threads_use, how, {x}, {{"axis", d, false}, {"reverse", reverse, false}},
                           [=](const std::vector<Tensor>& in, const Kernel& k) { scan(op, product, in[0], axis, reverse, k); });
    Kernel k = tuned.how;
    k.device = op_device(op, k.device, {{"x", &x}});
    Tensor out = output_on(x.shape, x.dtype == DType::f32 ? DType::f32 : DType::i64, k.device);
    if (numel(out) == 0) {
        return out;
    }
    const Tensor line = rank(x) == 0 ? reshape(x, {1}) : x;
    if (k.device.kind == DeviceKind::cpu) {
        cpu_scan(product, out, line, rank(x) == 0 ? 0 : d, reverse, k);
    } else {
        gpu_scan(product, out, contiguous(line, k), rank(x) == 0 ? 0 : d, reverse, k); // scan.h reads lines in order
    }
    return out;
}

Tensor cumsum(const Tensor& x, int axis, bool reverse, Kernel how) { return scan("cumsum", false, x, axis, reverse, how); }
Tensor cumprod(const Tensor& x, int axis, bool reverse, Kernel how) { return scan("cumprod", true, x, axis, reverse, how); }

// The Kernel to run softmax over axis with the rows kernel: on a GPU, along x's last axis, x contiguous.
// softmax and log_softmax along any axis of a contiguous x on a GPU: the rows kernel, with the rows across
// memory when the axis is not the last.
static std::optional<Tensor> softmax_rows(const char* name, RowsOp op, const Tensor& x, int axis, const Kernel& how) {
    Kernel k = how;
    k.device = op_device(name, how.device, {{"x", &x}});
    if (k.device.kind == DeviceKind::cpu || rank(x) == 0 || !is_contiguous(x)) {
        return std::nullopt;
    }
    const int a = normalize_axis(name, axis, rank(x));
    int64_t step = 1;
    for (int d = a + 1; d < rank(x); ++d) {
        step *= x.shape[size_t(d)];
    }
    return gpu_rows(op, x, x.shape[size_t(a)], {}, 0, k, step);
}

Tensor softmax(const Tensor& x, int axis, Kernel how) {
    const TunedScope tuned("softmax", gpu_use, how, {x}, {axes_option("softmax", x, axis)},
                           [=](const std::vector<Tensor>& in, const Kernel& k) { softmax(in[0], axis, k); });
    how = tuned.how;
    require_dtype("softmax", "x", x, {DType::f32});
    if (const std::optional<Tensor> y = softmax_rows("softmax", RowsOp::softmax, x, axis, how)) {
        return *y;
    }
    const Tensor e = exp(sub(x, finite_max(x, axis, how), how), how);
    return div(e, sum(e, axis, true, how), how);
}

Tensor log_softmax(const Tensor& x, int axis, Kernel how) {
    const TunedScope tuned("log_softmax", gpu_use, how, {x}, {axes_option("log_softmax", x, axis)},
                           [=](const std::vector<Tensor>& in, const Kernel& k) { log_softmax(in[0], axis, k); });
    how = tuned.how;
    require_dtype("log_softmax", "x", x, {DType::f32});
    if (const std::optional<Tensor> y = softmax_rows("log_softmax", RowsOp::log_softmax, x, axis, how)) {
        return *y;
    }
    const Tensor shifted = sub(x, finite_max(x, axis, how), how);
    return sub(shifted, log(sum(exp(shifted, how), axis, true, how), how), how);
}

} // namespace mensurflow

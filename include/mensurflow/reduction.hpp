// Reductions, scans, softmax. The controllers are src/ops/reduction/.
//
// `axes` takes one axis (1), several ({0, 2}) or none ({}, the default: every axis); negative axes count
// from the end. The result drops the reduced axes, or keeps them with size 1 when keepdim.
//
// Dtypes: sum and prod of integers or bools give i64, of f32 f32 (accumulated in double on the CPU); max,
// min keep the dtype; any and all take any dtype (nonzero is true) and give bool; argmax and argmin give
// i64 indices; the rest take and give f32. NaN wins in max and min, and argmax/argmin point at the first
// NaN, as in PyTorch.
//
// Devices: every reduction, of every dtype it takes, runs on every GPU with one kernel (reduce), and the
// ops built from them too (var, std, logsumexp, norm, normalize, softmax, log_softmax); cumsum and cumprod
// with another (scan).
#pragma once

#include <mensurflow/device.hpp>
#include <mensurflow/kernel.hpp>
#include <mensurflow/tensor.hpp>

#include <initializer_list>
#include <vector>

namespace mensurflow {

struct Axes {
    std::vector<int> list; // empty: every axis
    Axes() = default;
    Axes(int axis) : list{axis} {}
    Axes(std::initializer_list<int> axes) : list(axes) {}
    Axes(std::vector<int> axes) : list(std::move(axes)) {}
};

Tensor sum(const Tensor& x, Axes axes = {}, bool keepdim = false, Kernel how = {});
Tensor mean(const Tensor& x, Axes axes = {}, bool keepdim = false, Kernel how = {}); // of no elements: NaN
Tensor prod(const Tensor& x, Axes axes = {}, bool keepdim = false, Kernel how = {});
Tensor max(const Tensor& x, Axes axes = {}, bool keepdim = false, Kernel how = {}); // throws for no elements
Tensor min(const Tensor& x, Axes axes = {}, bool keepdim = false, Kernel how = {});
Tensor sum_of_squares(const Tensor& x, Axes axes = {}, bool keepdim = false, Kernel how = {});
// The sum of x over the axes broadcast_to(y, x.shape) would repeat, down to `shape`: the reverse of
// broadcast_to, which brings a gradient back to the shape of a broadcast input. `shape` lines up with x's
// last axes (missing leading axes are summed away); each of its sizes is x's size or 1 (summed over).
// x itself when the shapes are equal. Same dtypes as sum.
Tensor sum_to_shape(const Tensor& x, const Shape& shape, Kernel how = {});
Tensor any(const Tensor& x, Axes axes = {}, bool keepdim = false, Kernel how = {});
Tensor all(const Tensor& x, Axes axes = {}, bool keepdim = false, Kernel how = {});

// The variance sum((x - mean)^2) / (n - correction): correction 1 is the unbiased estimate (PyTorch's
// default), 0 the population variance. Two passes (the mean first), so it is exact on data far from 0.
Tensor var(const Tensor& x, Axes axes = {}, double correction = 1, bool keepdim = false, Kernel how = {});
Tensor std(const Tensor& x, Axes axes = {}, double correction = 1, bool keepdim = false, Kernel how = {});

// log(sum(exp(x))) without overflow: the max is taken out first. All -inf gives -inf.
Tensor logsumexp(const Tensor& x, Axes axes = {}, bool keepdim = false, Kernel how = {});

// The p-norm (sum |x|^p)^(1/p); p may be 1, 2, any positive value, or +-INFINITY (max or min of |x|).
Tensor norm(const Tensor& x, double p = 2, Axes axes = {}, bool keepdim = false, Kernel how = {});
// x / max(norm(x, p, axis), eps) (torch.nn.functional.normalize).
Tensor normalize(const Tensor& x, double p = 2, int axis = 1, double eps = 1e-12, Kernel how = {});

// The index of the largest (smallest) element along axis, the first of equal ones; without an axis, of the
// flattened x, as a 0-d tensor.
Tensor argmax(const Tensor& x, Kernel how = {});
Tensor argmax(const Tensor& x, int axis, bool keepdim = false, Kernel how = {});
Tensor argmin(const Tensor& x, Kernel how = {});
Tensor argmin(const Tensor& x, int axis, bool keepdim = false, Kernel how = {});

// Running sums (products) along axis: out[i] = x[0] + ... + x[i], or x[i] + ... + x[n-1] when reverse.
// f32, i32, i64 (bool gives i64).
Tensor cumsum(const Tensor& x, int axis, bool reverse = false, Kernel how = {});
Tensor cumprod(const Tensor& x, int axis, bool reverse = false, Kernel how = {});

// exp(x) / sum(exp(x)) along axis, and its log, computed as x - logsumexp(x) (never log of a rounded 0).
Tensor softmax(const Tensor& x, int axis = -1, Kernel how = {});
Tensor log_softmax(const Tensor& x, int axis = -1, Kernel how = {});

} // namespace mensurflow

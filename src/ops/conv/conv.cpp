// Convolutions as im2col + gemm, pooling as reductions over the same patch view, upsampling as views or
// index_select. Nothing here has a kernel of its own (see include/mensurflow/conv.hpp).
#include <mensurflow/blas/gemm.hpp>
#include <mensurflow/blas/level2.hpp>
#include <mensurflow/conv.hpp>
#include <mensurflow/indexing.hpp>
#include <mensurflow/elementwise.hpp>
#include <mensurflow/movement.hpp>
#include <mensurflow/reduction.hpp>

#include "ops/elementwise/elementwise.hpp"
#include "backends/gpu.hpp"
#include "ops/ops.hpp"
#include "ops/tuned.hpp"
#include "tensor/tensor.hpp"

#include <algorithm>
#include <cmath>
#include <optional>
#include <string>

namespace mensurflow {

static void require_nchw(const char* op, const Tensor& x) {
    require_dtype(op, "x", x, {DType::f32});
    if (rank(x) != 4) {
        op_error(op, "takes NCHW, a 4-d x; got shape " + shape_text(x.shape));
    }
}

static void require_positive(const char* op, const char* name, Size2d s, int64_t low = 1) {
    if (s.h < low || s.w < low) {
        op_error(op, std::string(name) + " must be at least " + std::to_string(low) + ", got {" + std::to_string(s.h) +
                         ", " + std::to_string(s.w) + "}");
    }
}

// The output size of a window of `extent` (dilated kernel) moved by `stride` over `size` elements.
static int64_t windows(const char* op, int64_t size, int64_t extent, int64_t stride) {
    if (size < extent) {
        op_error(op, "the window (" + std::to_string(extent) + ") is larger than the padded input (" + std::to_string(size) + ")");
    }
    return (size - extent) / stride + 1;
}

// Every window of x [N, C, H, W] as one view [N, C, Ho, Wo, kh, kw] (windows overlap: no values copied).
static Tensor window_view(const Tensor& x, Size2d kernel, Size2d stride, Size2d dilation, int64_t ho, int64_t wo) {
    Tensor v = x;
    v.shape = {x.shape[0], x.shape[1], ho, wo, kernel.h, kernel.w};
    v.strides = {x.strides[0], x.strides[1], stride.h * x.strides[2], stride.w * x.strides[3], dilation.h * x.strides[2],
                 dilation.w * x.strides[3]};
    return v;
}

static Tensor padded(const Tensor& x, Size2d padding, float value, const Kernel& how) {
    if (padding.h == 0 && padding.w == 0) {
        return x;
    }
    return pad(x, {padding.w, padding.w, padding.h, padding.h}, PadMode::constant, value, how);
}

static Kernel plain(const GemmKernel& how) {
    Kernel k;
    k.device = how.device;
    return k;
}

Tensor conv2d(const Tensor& x, const Tensor& weight, const Tensor* bias, Size2d stride, Size2d padding, Size2d dilation,
              int64_t groups, GemmKernel how) {
    require_nchw("conv2d", x);
    require_dtype("conv2d", "weight", weight, {DType::f32});
    require_positive("conv2d", "stride", stride);
    require_positive("conv2d", "dilation", dilation);
    require_positive("conv2d", "padding", padding, 0);
    const int64_t n = x.shape[0], c = x.shape[1];
    if (rank(weight) != 4 || groups < 1 || c % groups != 0 || weight.shape[0] % groups != 0 || weight.shape[1] != c / groups) {
        op_error("conv2d", "weight " + shape_text(weight.shape) + " does not fit x " + shape_text(x.shape) + " in " +
                               std::to_string(groups) + " groups (it must be [O, C / groups, kh, kw])");
    }
    const int64_t out_channels = weight.shape[0], kh = weight.shape[2], kw = weight.shape[3];
    if (bias) {
        require_shape("conv2d", "bias", *bias, {out_channels});
    }
    Kernel k = plain(how);
    k.device = op_device("conv2d", how.device, {{"x", &x}, {"weight", &weight}, {"bias", bias}});
    how.device = k.device;
    if (k.device.kind != DeviceKind::cpu && x.dtype == DType::f32) {
        // One kernel on the GPU: no padding copy, no patch matrix (im2col) and no gemm per group.
        const int64_t ho = windows("conv2d", x.shape[2] + 2 * padding.h, dilation.h * (kh - 1) + 1, stride.h);
        const int64_t wo = windows("conv2d", x.shape[3] + 2 * padding.w, dilation.w * (kw - 1) + 1, stride.w);
        const Tensor xc = contiguous(x, k), wc = contiguous(weight, k), bc = bias ? contiguous(*bias, k) : Tensor{};
        const ConvShape s = {kh, kw, stride.h, stride.w, padding.h, padding.w, dilation.h, dilation.w, groups, ho, wo};
        if (out_channels / groups < 16) { // depthwise and the like: a gemm's 64-channel tiles would be mostly empty
            return gpu_conv2d(xc, wc, bias ? &bc : nullptr, s, k.device);
        }
        // Many taps: an implicit gemm, W[g] [og, K] times the patches of x, the patches read into shared memory
        // tile by tile and never written out.
        return gpu_conv2d_tiled(xc, wc, bias ? &bc : nullptr, s, k.device);
    }
    const Tensor xp = padded(x, padding, 0, k);
    const int64_t ho = windows("conv2d", xp.shape[2], dilation.h * (kh - 1) + 1, stride.h);
    const int64_t wo = windows("conv2d", xp.shape[3], dilation.w * (kw - 1) + 1, stride.w);
    // [N, C, Ho, Wo, kh, kw] -> [N, Ho, Wo, C, kh, kw]: one row of the patch matrix per output pixel.
    const Tensor patches = permute(window_view(xp, {kh, kw}, stride, dilation, ho, wo), {0, 2, 3, 1, 4, 5});
    const int64_t cg = c / groups, og = out_channels / groups;
    std::vector<Tensor> outputs;
    for (int64_t g = 0; g < groups; ++g) {
        const Tensor cols = reshape(contiguous(slice(patches, 3, g * cg, (g + 1) * cg), k), {n * ho * wo, cg * kh * kw});
        const Tensor w = reshape(contiguous(slice(weight, 0, g * og, (g + 1) * og), k), {og, cg * kh * kw});
        const Tensor b = bias ? contiguous(slice(*bias, 0, g * og, (g + 1) * og), k) : Tensor{};
        outputs.push_back(gemm(cols, w, bias ? &b : nullptr, {.beta = bias ? 1.0f : 0.0f, .trans_b = true}, how));
    }
    const Tensor rows = groups == 1 ? outputs[0] : concat(outputs, 1, k); // [N Ho Wo, O]
    return contiguous(permute(reshape(rows, {n, ho, wo, out_channels}), {0, 3, 1, 2}), k);
}

Tensor conv1d(const Tensor& x, const Tensor& weight, const Tensor* bias, int64_t stride, int64_t padding, int64_t dilation,
              int64_t groups, GemmKernel how) {
    if (rank(x) != 3 || rank(weight) != 3) {
        op_error("conv1d", "takes x [N, C, L] and weight [O, C / groups, k], got " + shape_text(x.shape) + " and " +
                               shape_text(weight.shape));
    }
    const Tensor y = conv2d(unsqueeze(x, 2), unsqueeze(weight, 2), bias, {1, stride}, {0, padding}, {1, dilation}, groups, how);
    return squeeze(y, 2);
}

Tensor conv_transpose2d(const Tensor& x, const Tensor& weight, const Tensor* bias, Size2d stride, Size2d padding,
                        Size2d output_padding, Size2d dilation, int64_t groups, GemmKernel how) {
    require_nchw("conv_transpose2d", x);
    require_dtype("conv_transpose2d", "weight", weight, {DType::f32});
    require_positive("conv_transpose2d", "stride", stride);
    require_positive("conv_transpose2d", "dilation", dilation);
    require_positive("conv_transpose2d", "padding", padding, 0);
    require_positive("conv_transpose2d", "output_padding", output_padding, 0);
    if (output_padding.h >= std::max(stride.h, dilation.h) || output_padding.w >= std::max(stride.w, dilation.w)) {
        op_error("conv_transpose2d", "output_padding must be smaller than stride or dilation");
    }
    const int64_t c = x.shape[1];
    if (rank(weight) != 4 || groups < 1 || c % groups != 0 || weight.shape[0] != c) {
        op_error("conv_transpose2d", "weight " + shape_text(weight.shape) + " must be [C, O / groups, kh, kw] for x " +
                                         shape_text(x.shape));
    }
    const int64_t og = weight.shape[1], kh = weight.shape[2], kw = weight.shape[3];
    if (bias) {
        require_shape("conv_transpose2d", "bias", *bias, {groups * og});
    }
    Kernel k = plain(how);
    k.device = op_device("conv_transpose2d", how.device, {{"x", &x}, {"weight", &weight}, {"bias", bias}});
    how.device = k.device;
    if (k.device.kind != DeviceKind::cpu && x.dtype == DType::f32) {
        // One kernel on the GPU, per stride phase: x is never spread with zeros, padded or copied.
        const int64_t ho = (x.shape[2] - 1) * stride.h - 2 * padding.h + dilation.h * (kh - 1) + output_padding.h + 1;
        const int64_t wo = (x.shape[3] - 1) * stride.w - 2 * padding.w + dilation.w * (kw - 1) + output_padding.w + 1;
        if (ho <= 0 || wo <= 0) {
            op_error("conv_transpose2d", "the padding leaves no output for x " + shape_text(x.shape));
        }
        const Tensor xc = contiguous(x, k), wc = contiguous(weight, k), bc = bias ? contiguous(*bias, k) : Tensor{};
        const ConvShape s = {kh, kw, stride.h, stride.w, padding.h, padding.w, dilation.h, dilation.w, groups, ho, wo};
        return gpu_conv_transpose2d(xc, wc, bias ? &bc : nullptr, s, k.device);
    }
    // x spread out by the stride (zeros between), then padded so a plain convolution gives the transpose.
    const int64_t hd = (x.shape[2] - 1) * stride.h + 1, wd = (x.shape[3] - 1) * stride.w + 1;
    Tensor spread = output_on({x.shape[0], c, hd, wd}, DType::f32, k.device);
    unary_into(UnaryOp::fill, spread, spread, k, 0);
    unary_into(UnaryOp::copy, slice(slice(spread, 2, 0, hd, stride.h), 3, 0, wd, stride.w), x, k);
    const int64_t top = dilation.h * (kh - 1) - padding.h, left = dilation.w * (kw - 1) - padding.w;
    const int64_t bottom = top + output_padding.h, right = left + output_padding.w;
    Tensor framed = pad(spread, {std::max<int64_t>(left, 0), std::max<int64_t>(right, 0), std::max<int64_t>(top, 0),
                                 std::max<int64_t>(bottom, 0)}, PadMode::constant, 0, k);
    framed = slice(slice(framed, 2, std::max<int64_t>(-top, 0), framed.shape[2] - std::max<int64_t>(-bottom, 0)), 3,
                   std::max<int64_t>(-left, 0), framed.shape[3] - std::max<int64_t>(-right, 0));
    // [C, O/g, kh, kw] -> per group swap in and out channels, and flip the kernel: [O, C/g, kh, kw]
    const Tensor swapped = permute(reshape(weight, {groups, c / groups, og, kh, kw}), {0, 2, 1, 3, 4});
    const Tensor w = flip(reshape(contiguous(swapped, k), {groups * og, c / groups, kh, kw}), {2, 3}, k);
    return conv2d(framed, w, bias, {1, 1}, {0, 0}, dilation, groups, how);
}

Tensor conv_transpose1d(const Tensor& x, const Tensor& weight, const Tensor* bias, int64_t stride, int64_t padding,
                        int64_t output_padding, int64_t dilation, int64_t groups, GemmKernel how) {
    if (rank(x) != 3 || rank(weight) != 3) {
        op_error("conv_transpose1d", "takes x [N, C, L] and weight [C, O / groups, k]");
    }
    return squeeze(conv_transpose2d(unsqueeze(x, 2), unsqueeze(weight, 2), bias, {1, stride}, {0, padding},
                                    {0, output_padding}, {1, dilation}, groups, how),
                   2);
}

// ---- pooling ----

struct Pooling {
    Size2d kernel, stride;
    int64_t ho, wo;
};

static Pooling pooling(const char* op, const Tensor& x, Size2d kernel, Size2d stride, Size2d padding) {
    require_nchw(op, x);
    require_positive(op, "kernel", kernel);
    stride = stride.h == 0 && stride.w == 0 ? kernel : stride;
    require_positive(op, "stride", stride);
    require_positive(op, "padding", padding, 0);
    if (2 * padding.h > kernel.h || 2 * padding.w > kernel.w) {
        op_error(op, "padding must be at most half the kernel");
    }
    return {kernel, stride, windows(op, x.shape[2] + 2 * padding.h, kernel.h, stride.h),
            windows(op, x.shape[3] + 2 * padding.w, kernel.w, stride.w)};
}

// The device to run x's pooling or resizing kernel on (kernels/pool.h): a GPU for f32, else none.
static std::optional<Device> pool_device(const char* op, const Tensor& x, const Kernel& how) {
    const Device device = op_device(op, how.device, {{"x", &x}});
    if (device.kind == DeviceKind::cpu || x.dtype != DType::f32) {
        return std::nullopt;
    }
    return device;
}

static PoolShape pool_shape(const Pooling& p, Size2d padding, bool include_pad) {
    return {p.kernel.h, p.kernel.w, p.stride.h, p.stride.w, padding.h, padding.w, p.ho, p.wo, include_pad};
}

Tensor max_pool2d(const Tensor& x, Size2d kernel, Size2d stride, Size2d padding, Kernel how) {
    const TunedScope tuned("max_pool2d", gpu_use, how, {x}, {{"kh", kernel.h, false}, {"kw", kernel.w, false}, {"sh", stride.h, false}, {"sw", stride.w, false}},
                           [=](const std::vector<Tensor>& in, const Kernel& k) { max_pool2d(in[0], kernel, stride, padding, k); });
    how = tuned.how;
    const Pooling p = pooling("max_pool2d", x, kernel, stride, padding);
    if (const std::optional<Device> d = pool_device("max_pool2d", x, how)) {
        return gpu_pool(0, contiguous(x, how), pool_shape(p, padding, false), *d);
    }
    const Tensor xp = padded(x, padding, -INFINITY, how);
    return max(window_view(xp, p.kernel, p.stride, {1, 1}, p.ho, p.wo), {4, 5}, false, how);
}

MaxPool2dResult max_pool2d_with_indices(const Tensor& x, Size2d kernel, Size2d stride, Size2d padding, Kernel how) {
    const Pooling p = pooling("max_pool2d_with_indices", x, kernel, stride, padding);
    if (const std::optional<Device> d = pool_device("max_pool2d_with_indices", x, how)) {
        MaxPool2dResult r;
        r.output = gpu_pool(2, contiguous(x, how), pool_shape(p, padding, false), *d, &r.indices);
        return r;
    }
    const Tensor xp = padded(x, padding, -INFINITY, how);
    const Tensor windows_flat = reshape(window_view(xp, p.kernel, p.stride, {1, 1}, p.ho, p.wo),
                                        {x.shape[0], x.shape[1], p.ho, p.wo, p.kernel.h * p.kernel.w});
    MaxPool2dResult r;
    r.output = max(windows_flat, 4, false, how);
    // The window's argmax as the input element's index in its H × W plane, ih * W + iw, in integer ops where
    // x is: ih = oh * stride.h - padding.h + argmax / kernel.w, iw likewise with argmax % kernel.w.
    Kernel k = how;
    k.device = device_of(xp);
    const auto constant = [&](int64_t v) { return scalar_on(double(v), DType::i64, k.device); };
    const Tensor within = argmax(windows_flat, 4, false, k);
    const Tensor oh = reshape(arange(0, double(p.ho), 1, DType::i64, k.device), {p.ho, 1});
    const Tensor ow = reshape(arange(0, double(p.wo), 1, DType::i64, k.device), {1, p.wo});
    const Tensor ih = add(add(mul(oh, constant(p.stride.h), k), constant(-padding.h), k), floor_div(within, constant(p.kernel.w), k), k);
    const Tensor iw = add(add(mul(ow, constant(p.stride.w), k), constant(-padding.w), k), remainder(within, constant(p.kernel.w), k), k);
    r.indices = add(mul(ih, constant(x.shape[3]), k), iw, k);
    return r;
}

Tensor avg_pool2d(const Tensor& x, Size2d kernel, Size2d stride, Size2d padding, bool count_include_pad, Kernel how) {
    const TunedScope tuned("avg_pool2d", gpu_use, how, {x}, {{"kh", kernel.h, false}, {"kw", kernel.w, false}, {"sh", stride.h, false}, {"sw", stride.w, false}},
                           [=](const std::vector<Tensor>& in, const Kernel& k) { avg_pool2d(in[0], kernel, stride, padding, count_include_pad, k); });
    how = tuned.how;
    const Pooling p = pooling("avg_pool2d", x, kernel, stride, padding);
    if (const std::optional<Device> d = pool_device("avg_pool2d", x, how)) {
        return gpu_pool(1, contiguous(x, how), pool_shape(p, padding, count_include_pad), *d);
    }
    const auto average = [&](const Tensor& t) {
        return mean(window_view(padded(t, padding, 0, how), p.kernel, p.stride, {1, 1}, p.ho, p.wo), {4, 5}, false, how);
    };
    const Tensor sums = average(x);
    if (count_include_pad || (padding.h == 0 && padding.w == 0)) {
        return sums;
    }
    // The fraction of each window inside x: the average of ones, padded with zeros like x.
    Kernel k = how;
    k.device = op_device("avg_pool2d", how.device, {{"x", &x}});
    Tensor one = output_on({1, 1, x.shape[2], x.shape[3]}, DType::f32, k.device);
    unary_into(UnaryOp::fill, one, one, k, 1);
    return div(sums, average(one), how);
}

// x averaged into `size` cells along axis: cell i covers [floor(i n / size), ceil((i + 1) n / size)).
static Tensor adaptive_axis(const Tensor& x, int axis, int64_t size, const Kernel& how) {
    const int64_t n = x.shape[size_t(axis)];
    if (n == size) {
        return x;
    }
    std::vector<Tensor> cells;
    for (int64_t i = 0; i < size; ++i) {
        const int64_t start = (i * n) / size, end = ((i + 1) * n + size - 1) / size;
        cells.push_back(mean(slice(x, axis, start, end), axis, true, how));
    }
    return concat(cells, axis, how);
}

Tensor adaptive_avg_pool2d(const Tensor& x, Size2d output_size, Kernel how) {
    const TunedScope tuned("adaptive_avg_pool2d", gpu_use, how, {x}, {{"oh", output_size.h, true}, {"ow", output_size.w, true}},
                           [=](const std::vector<Tensor>& in, const Kernel& k) { adaptive_avg_pool2d(in[0], output_size, k); });
    how = tuned.how;
    require_nchw("adaptive_avg_pool2d", x);
    require_positive("adaptive_avg_pool2d", "output_size", output_size);
    const int64_t h = x.shape[2], w = x.shape[3];
    if (const std::optional<Device> d = pool_device("adaptive_avg_pool2d", x, how)) {
        if (h % output_size.h == 0 && w % output_size.w == 0) { // equal cells: an average pool of h / oh
            const int64_t kh = h / output_size.h, kw = w / output_size.w;
            return gpu_pool(1, contiguous(x, how), {kh, kw, kh, kw, 0, 0, output_size.h, output_size.w, true}, *d);
        }
    }
    return contiguous(adaptive_axis(adaptive_axis(x, 2, output_size.h, how), 3, output_size.w, how), how);
}

Tensor global_avg_pool2d(const Tensor& x, Kernel how) {
    const TunedScope tuned("global_avg_pool2d", gpu_use, how, {x}, {},
                           [=](const std::vector<Tensor>& in, const Kernel& k) { global_avg_pool2d(in[0], k); });
    how = tuned.how;
    require_nchw("global_avg_pool2d", x);
    return mean(x, {2, 3}, true, how);
}

Tensor global_max_pool2d(const Tensor& x, Kernel how) {
    const TunedScope tuned("global_max_pool2d", gpu_use, how, {x}, {},
                           [=](const std::vector<Tensor>& in, const Kernel& k) { global_max_pool2d(in[0], k); });
    how = tuned.how;
    require_nchw("global_max_pool2d", x);
    return max(x, {2, 3}, true, how);
}

// ---- upsampling ----

Tensor upsample_nearest2d(const Tensor& x, Size2d output_size, Kernel how) {
    const TunedScope tuned("upsample_nearest2d", gpu_use, how, {x}, {{"oh", output_size.h, true}, {"ow", output_size.w, true}},
                           [=](const std::vector<Tensor>& in, const Kernel& k) { upsample_nearest2d(in[0], output_size, k); });
    how = tuned.how;
    require_nchw("upsample_nearest2d", x);
    require_positive("upsample_nearest2d", "output_size", output_size);
    const int64_t h = x.shape[2], w = x.shape[3];
    if (const std::optional<Device> d = pool_device("upsample_nearest2d", x, how)) {
        return gpu_pool(3, contiguous(x, how), {.ho = output_size.h, .wo = output_size.w}, *d);
    }
    if (output_size.h % h == 0 && output_size.w % w == 0) { // whole multiples: a broadcast view, one copy
        const int64_t sh = output_size.h / h, sw = output_size.w / w;
        const Tensor spread = broadcast_to(reshape(x, {x.shape[0], x.shape[1], h, 1, w, 1}), {x.shape[0], x.shape[1], h, sh, w, sw});
        return reshape(contiguous(spread, how), {x.shape[0], x.shape[1], output_size.h, output_size.w});
    }
    const Device device = device_of(x);
    const auto sources = [device](int64_t in, int64_t out) { // a table from the sizes, put where x is
        std::vector<int64_t> v;
        for (int64_t i = 0; i < out; ++i) {
            v.push_back(std::min(in - 1, (i * in) / out));
        }
        return to(int_tensor(v, {out}), device);
    };
    const Tensor rows = index_select(x, sources(h, output_size.h), 2, how);
    return index_select(rows, sources(w, output_size.w), 3, how);
}

// x resampled linearly along axis to `size`: two index_selects and a blend, by tables computed from the
// sizes on the host and put where x is.
static Tensor linear_axis(const Tensor& x, int axis, int64_t size, bool align_corners, const Kernel& how) {
    const int64_t n = x.shape[size_t(axis)];
    std::vector<int64_t> low(static_cast<size_t>(size)), high(static_cast<size_t>(size));
    std::vector<float> weight(static_cast<size_t>(size));
    for (int64_t i = 0; i < size; ++i) {
        double s = align_corners ? (size > 1 ? double(i) * double(n - 1) / double(size - 1) : 0)
                                 : std::max(0.0, (double(i) + 0.5) * double(n) / double(size) - 0.5);
        s = std::min(s, double(n - 1));
        low[size_t(i)] = int64_t(std::floor(s));
        high[size_t(i)] = std::min(n - 1, low[size_t(i)] + 1);
        weight[size_t(i)] = float(s - double(low[size_t(i)]));
    }
    Shape weight_shape(size_t(rank(x)), 1);
    weight_shape[size_t(axis)] = size;
    const Device device = device_of(x);
    const Tensor l = to(tensor(weight, weight_shape), device);
    const Tensor a = index_select(x, to(int_tensor(low, {size}), device), axis, how);
    const Tensor b = index_select(x, to(int_tensor(high, {size}), device), axis, how);
    return add(a, mul(sub(b, a, how), l, how), how);
}

Tensor upsample_bilinear2d(const Tensor& x, Size2d output_size, bool align_corners, Kernel how) {
    const TunedScope tuned("upsample_bilinear2d", gpu_use, how, {x}, {{"oh", output_size.h, true}, {"ow", output_size.w, true}},
                           [=](const std::vector<Tensor>& in, const Kernel& k) { upsample_bilinear2d(in[0], output_size, align_corners, k); });
    how = tuned.how;
    require_nchw("upsample_bilinear2d", x);
    require_positive("upsample_bilinear2d", "output_size", output_size);
    if (const std::optional<Device> d = pool_device("upsample_bilinear2d", x, how)) {
        return gpu_pool(4, contiguous(x, how), {.ho = output_size.h, .wo = output_size.w, .include_pad = align_corners}, *d);
    }
    return linear_axis(linear_axis(x, 2, output_size.h, align_corners, how), 3, output_size.w, align_corners, how);
}

} // namespace mensurflow

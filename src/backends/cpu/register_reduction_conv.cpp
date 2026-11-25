// CPU adapters for the reductions, sorting, pooling, convolution, upsampling and segment kernels
// of the 2026-11-20 plan, kept out of backend.cpp so the files the whole team edits change by one
// line. Each op runs its *_parallel kernel when the build has OpenMP (the parallel kernels run on
// our thread pool) and its *_sequential kernel otherwise.
#include "backends/cpu/register_reduction_conv.hpp"

#include "backends/cpu/ops/conv/adaptive_pool.hpp"
#include "backends/cpu/ops/conv/conv2d_grouped.hpp"
#include "backends/cpu/ops/conv/upsample.hpp"
#include "backends/cpu/ops/gemm/pairwise_distance.hpp"
#include "backends/cpu/ops/reduction/axis_reductions.hpp"
#include "backends/cpu/ops/reduction/segment.hpp"
#include "backends/cpu/ops/reduction/sort.hpp"
#include "backends/cpu/threads.hpp"
#include "core/tensor_access.hpp"

#include <cstdint>

namespace mensurflow::detail {

namespace {

constexpr bool use_parallel = cpu::has_openmp();

template <typename T> T* data(const Tensor& t) { return TensorAccess::data<T>(t); }

// x seen as [outer, width, inner] around args.axis (normalized by the op).
cpu::AxisDims axis_dims(const Tensor& x, int axis) {
    cpu::AxisDims d;
    d.width = x.size(axis);
    for (int k = 0; k < axis; ++k) {
        d.outer *= x.size(k);
    }
    for (int k = axis + 1; k < x.dim(); ++k) {
        d.inner *= x.size(k);
    }
    return d;
}

template <typename F> F pick(F parallel, F sequential) {
    return use_parallel ? parallel : sequential;
}

// ---- Reductions and scans ------------------------------------------------------------------

void sum_of_squares_kernel(const OpArgs& args, Stream&) {
    const Tensor& x = args.inputs[0];
    pick(cpu::sum_of_squares_f32_parallel, cpu::sum_of_squares_f32_sequential)(
        data<float>(x), data<float>(args.outputs[0]), axis_dims(x, args.axis));
}

template <bool Any> void truth_f32_kernel(const OpArgs& args, Stream&) {
    const Tensor& x = args.inputs[0];
    const auto kernel = Any ? pick(cpu::any_f32_parallel, cpu::any_f32_sequential)
                            : pick(cpu::all_f32_parallel, cpu::all_f32_sequential);
    kernel(data<float>(x), data<std::uint8_t>(args.outputs[0]), axis_dims(x, args.axis));
}

template <bool Any> void truth_u8_kernel(const OpArgs& args, Stream&) {
    const Tensor& x = args.inputs[0];
    const auto kernel = Any ? pick(cpu::any_u8_parallel, cpu::any_u8_sequential)
                            : pick(cpu::all_u8_parallel, cpu::all_u8_sequential);
    kernel(data<std::uint8_t>(x), data<std::uint8_t>(args.outputs[0]), axis_dims(x, args.axis));
}

void logsumexp_kernel(const OpArgs& args, Stream&) {
    const Tensor& x = args.inputs[0];
    pick(cpu::logsumexp_f32_parallel, cpu::logsumexp_f32_sequential)(
        data<float>(x), data<float>(args.outputs[0]), axis_dims(x, args.axis));
}

// Inputs x, lse, grad (the last two of the reduced shape).
void logsumexp_backward_kernel(const OpArgs& args, Stream&) {
    const Tensor& x = args.inputs[0];
    pick(cpu::logsumexp_backward_f32_parallel, cpu::logsumexp_backward_f32_sequential)(
        data<float>(x), data<float>(args.inputs[1]), data<float>(args.inputs[2]),
        data<float>(args.outputs[0]), axis_dims(x, args.axis));
}

void cumsum_kernel(const OpArgs& args, Stream&) {
    const Tensor& x = args.inputs[0];
    pick(cpu::cumsum_f32_parallel, cpu::cumsum_f32_sequential)(
        data<float>(x), data<float>(args.outputs[0]), axis_dims(x, args.axis), args.reverse);
}

void norm_kernel(const OpArgs& args, Stream&) {
    const Tensor& x = args.inputs[0];
    pick(cpu::norm_f32_parallel, cpu::norm_f32_sequential)(
        data<float>(x), data<float>(args.outputs[0]), axis_dims(x, args.axis), args.order);
}

// Inputs x, norm, grad.
void norm_backward_kernel(const OpArgs& args, Stream&) {
    const Tensor& x = args.inputs[0];
    pick(cpu::norm_backward_f32_parallel, cpu::norm_backward_f32_sequential)(
        data<float>(x), data<float>(args.inputs[1]), data<float>(args.inputs[2]),
        data<float>(args.outputs[0]), axis_dims(x, args.axis), args.order);
}

void normalize_kernel(const OpArgs& args, Stream&) {
    const Tensor& x = args.inputs[0];
    pick(cpu::normalize_f32_parallel, cpu::normalize_f32_sequential)(
        data<float>(x), data<float>(args.outputs[0]), axis_dims(x, args.axis), args.order,
        static_cast<double>(args.epsilon));
}

// Inputs x, grad (x's shape).
void normalize_backward_kernel(const OpArgs& args, Stream&) {
    const Tensor& x = args.inputs[0];
    pick(cpu::normalize_backward_f32_parallel, cpu::normalize_backward_f32_sequential)(
        data<float>(x), data<float>(args.inputs[1]), data<float>(args.outputs[0]),
        axis_dims(x, args.axis), args.order, static_cast<double>(args.epsilon));
}

// Outputs values (F32) and indices (I64).
void sort_kernel(const OpArgs& args, Stream&) {
    const Tensor& x = args.inputs[0];
    pick(cpu::sort_f32_parallel, cpu::sort_f32_sequential)(
        data<float>(x), data<float>(args.outputs[0]), data<std::int64_t>(args.outputs[1]),
        axis_dims(x, args.axis), args.descending);
}

// Inputs grad, indices.
void sort_backward_kernel(const OpArgs& args, Stream&) {
    const Tensor& grad = args.inputs[0];
    pick(cpu::sort_backward_f32_parallel, cpu::sort_backward_f32_sequential)(
        data<float>(grad), data<std::int64_t>(args.inputs[1]), data<float>(args.outputs[0]),
        axis_dims(grad, args.axis));
}

// ---- Pooling -------------------------------------------------------------------------------

cpu::AdaptivePoolShape adaptive_shape(const Shape& input, const Shape& output) {
    cpu::AdaptivePoolShape s;
    s.n = input[0];
    s.c = input[1];
    s.h = input[2];
    s.w = input[3];
    s.h_out = output[2];
    s.w_out = output[3];
    return s;
}

void adaptive_avg_pool2d_kernel(const OpArgs& args, Stream&) {
    const Tensor& x = args.inputs[0];
    const Tensor& y = args.outputs[0];
    pick(cpu::adaptive_avg_pool2d_f32_parallel, cpu::adaptive_avg_pool2d_f32_sequential)(
        data<float>(x), data<float>(y), adaptive_shape(x.shape(), y.shape()));
}

void adaptive_avg_pool2d_backward_kernel(const OpArgs& args, Stream&) {
    const Tensor& grad_y = args.inputs[0];
    const Tensor& grad_x = args.outputs[0];
    pick(cpu::adaptive_avg_pool2d_backward_f32_parallel,
         cpu::adaptive_avg_pool2d_backward_f32_sequential)(
        data<float>(grad_y), data<float>(grad_x), adaptive_shape(grad_x.shape(), grad_y.shape()));
}

// Outputs y [n, c, 1, 1] and indices (I64, the same shape).
void global_max_pool2d_kernel(const OpArgs& args, Stream&) {
    const Tensor& x = args.inputs[0];
    pick(cpu::global_max_pool2d_f32_parallel, cpu::global_max_pool2d_f32_sequential)(
        data<float>(x), data<float>(args.outputs[0]), data<std::int64_t>(args.outputs[1]),
        adaptive_shape(x.shape(), args.outputs[0].shape()));
}

// Inputs grad_y, indices.
void global_max_pool2d_backward_kernel(const OpArgs& args, Stream&) {
    const Tensor& grad_y = args.inputs[0];
    const Tensor& grad_x = args.outputs[0];
    pick(cpu::global_max_pool2d_backward_f32_parallel,
         cpu::global_max_pool2d_backward_f32_sequential)(
        data<float>(grad_y), data<std::int64_t>(args.inputs[1]), data<float>(grad_x),
        adaptive_shape(grad_x.shape(), grad_y.shape()));
}

// ---- Convolution with dilation and groups --------------------------------------------------

// From x [n, c_in, h, w] and weight [c_out, c_in / groups, kh, kw].
cpu::GroupedConvShape grouped_shape(const Shape& input, const Shape& weight, const OpArgs& args) {
    cpu::GroupedConvShape s;
    s.n = input[0];
    s.c_in = input[1];
    s.h = input[2];
    s.w = input[3];
    s.c_out = weight[0];
    s.kh = weight[2];
    s.kw = weight[3];
    s.stride_h = args.stride[0];
    s.stride_w = args.stride[1];
    s.pad_h = args.padding[0];
    s.pad_w = args.padding[1];
    s.dilation_h = args.dilation[0];
    s.dilation_w = args.dilation[1];
    s.groups = args.groups;
    s.h_out = (s.h + 2 * s.pad_h - s.dilation_h * (s.kh - 1) - 1) / s.stride_h + 1;
    s.w_out = (s.w + 2 * s.pad_w - s.dilation_w * (s.kw - 1) - 1) / s.stride_w + 1;
    return s;
}

// Inputs x, weight and optionally bias.
void conv2d_grouped_kernel(const OpArgs& args, Stream&) {
    const Tensor& x = args.inputs[0];
    const Tensor& weight = args.inputs[1];
    const float* bias = args.inputs.size() > 2 ? data<float>(args.inputs[2]) : nullptr;
    pick(cpu::conv2d_grouped_f32_parallel, cpu::conv2d_grouped_f32_sequential)(
        data<float>(x), data<float>(weight), bias, data<float>(args.outputs[0]),
        grouped_shape(x.shape(), weight.shape(), args));
}

// Inputs grad_y and weight; the output has x's shape.
void conv2d_grouped_backward_data_kernel(const OpArgs& args, Stream&) {
    const Tensor& weight = args.inputs[1];
    const Tensor& grad_x = args.outputs[0];
    pick(cpu::conv2d_grouped_backward_data_f32_parallel,
         cpu::conv2d_grouped_backward_data_f32_sequential)(
        data<float>(args.inputs[0]), data<float>(weight), data<float>(grad_x),
        grouped_shape(grad_x.shape(), weight.shape(), args));
}

// Inputs grad_y and x; the output has the weight's shape.
void conv2d_grouped_backward_weight_kernel(const OpArgs& args, Stream&) {
    const Tensor& x = args.inputs[1];
    const Tensor& grad_weight = args.outputs[0];
    pick(cpu::conv2d_grouped_backward_weight_f32_parallel,
         cpu::conv2d_grouped_backward_weight_f32_sequential)(
        data<float>(args.inputs[0]), data<float>(x), data<float>(grad_weight),
        grouped_shape(x.shape(), grad_weight.shape(), args));
}

// ---- Upsampling ----------------------------------------------------------------------------

cpu::UpsampleShape upsample_shape(const Shape& input, const Shape& output, const OpArgs& args) {
    cpu::UpsampleShape s;
    s.n = input[0];
    s.c = input[1];
    s.h = input[2];
    s.w = input[3];
    s.h_out = output[2];
    s.w_out = output[3];
    s.align_corners = args.align_corners;
    return s;
}

void upsample_nearest2d_kernel(const OpArgs& args, Stream&) {
    const Tensor& x = args.inputs[0];
    const Tensor& y = args.outputs[0];
    pick(cpu::upsample_nearest2d_f32_parallel, cpu::upsample_nearest2d_f32_sequential)(
        data<float>(x), data<float>(y), upsample_shape(x.shape(), y.shape(), args));
}

void upsample_nearest2d_backward_kernel(const OpArgs& args, Stream&) {
    const Tensor& grad_y = args.inputs[0];
    const Tensor& grad_x = args.outputs[0];
    pick(cpu::upsample_nearest2d_backward_f32_parallel,
         cpu::upsample_nearest2d_backward_f32_sequential)(
        data<float>(grad_y), data<float>(grad_x),
        upsample_shape(grad_x.shape(), grad_y.shape(), args));
}

void upsample_bilinear2d_kernel(const OpArgs& args, Stream&) {
    const Tensor& x = args.inputs[0];
    const Tensor& y = args.outputs[0];
    pick(cpu::upsample_bilinear2d_f32_parallel, cpu::upsample_bilinear2d_f32_sequential)(
        data<float>(x), data<float>(y), upsample_shape(x.shape(), y.shape(), args));
}

void upsample_bilinear2d_backward_kernel(const OpArgs& args, Stream&) {
    const Tensor& grad_y = args.inputs[0];
    const Tensor& grad_x = args.outputs[0];
    pick(cpu::upsample_bilinear2d_backward_f32_parallel,
         cpu::upsample_bilinear2d_backward_f32_sequential)(
        data<float>(grad_y), data<float>(grad_x),
        upsample_shape(grad_x.shape(), grad_y.shape(), args));
}

// ---- Segment reductions --------------------------------------------------------------------

// data [rows, ...] seen as [rows, inner]; segment ids [rows] (I64); output [segments, inner].
cpu::SegmentShape segment_shape(const Tensor& data_tensor, const Tensor& out) {
    cpu::SegmentShape s;
    s.rows = data_tensor.dim() == 0 ? 1 : data_tensor.size(0);
    s.inner = s.rows == 0 ? 0 : data_tensor.numel() / s.rows;
    if (s.rows == 0) {
        s.inner = out.size(0) == 0 ? 0 : out.numel() / out.size(0);
    }
    s.segments = out.size(0);
    return s;
}

// Inputs data and segment ids; output [segments, ...].
void segment_reduce_kernel(const OpArgs& args, Stream&) {
    const Tensor& values = args.inputs[0];
    const Tensor& out = args.outputs[0];
    pick(cpu::segment_reduce_f32_parallel, cpu::segment_reduce_f32_sequential)(
        data<float>(values), data<std::int64_t>(args.inputs[1]), data<float>(out),
        segment_shape(values, out), static_cast<cpu::SegmentOp>(args.segment_op));
}

// Inputs data, segment ids, the forward output and its gradient; output data's shape.
void segment_reduce_backward_kernel(const OpArgs& args, Stream&) {
    const Tensor& values = args.inputs[0];
    pick(cpu::segment_reduce_backward_f32_parallel, cpu::segment_reduce_backward_f32_sequential)(
        data<float>(values), data<std::int64_t>(args.inputs[1]), data<float>(args.inputs[2]),
        data<float>(args.inputs[3]), data<float>(args.outputs[0]),
        segment_shape(values, args.inputs[2]), static_cast<cpu::SegmentOp>(args.segment_op));
}

// Inputs xx [batch * n] and yy [batch * m]; the output d [batch, n, m] (or [n, m]) holds -2 x.y
// and is finished in place.
void pairwise_distance_finish_kernel(const OpArgs& args, Stream&) {
    const Tensor& d = args.outputs[0];
    const std::int64_t m = d.size(-1);
    const std::int64_t n = d.size(-2);
    const std::int64_t batch = n * m == 0 ? 0 : d.numel() / (n * m);
    pick(cpu::pairwise_distance_finish_f32_parallel, cpu::pairwise_distance_finish_f32_sequential)(
        data<float>(d), data<float>(args.inputs[0]), data<float>(args.inputs[1]), batch, n, m);
}

} // namespace

void register_reduction_conv_kernels(Dispatcher& dispatcher) {
    auto add = [&dispatcher](OpId op, KernelFn kernel, DType dtype = DType::F32) {
        dispatcher.register_kernel({op, DeviceType::CPU, dtype}, kernel);
    };
    add(OpId::SumOfSquares, sum_of_squares_kernel);
    add(OpId::Any, truth_f32_kernel<true>);
    add(OpId::All, truth_f32_kernel<false>);
    add(OpId::Any, truth_u8_kernel<true>, DType::Bool);
    add(OpId::All, truth_u8_kernel<false>, DType::Bool);
    add(OpId::LogSumExp, logsumexp_kernel);
    add(OpId::LogSumExpBackward, logsumexp_backward_kernel);
    add(OpId::Cumsum, cumsum_kernel);
    add(OpId::Norm, norm_kernel);
    add(OpId::NormBackward, norm_backward_kernel);
    add(OpId::Normalize, normalize_kernel);
    add(OpId::NormalizeBackward, normalize_backward_kernel);
    add(OpId::Sort, sort_kernel);
    add(OpId::SortBackward, sort_backward_kernel);
    add(OpId::AdaptiveAvgPool2d, adaptive_avg_pool2d_kernel);
    add(OpId::AdaptiveAvgPool2dBackward, adaptive_avg_pool2d_backward_kernel);
    add(OpId::GlobalMaxPool2d, global_max_pool2d_kernel);
    add(OpId::GlobalMaxPool2dBackward, global_max_pool2d_backward_kernel);
    add(OpId::Conv2dGrouped, conv2d_grouped_kernel);
    add(OpId::Conv2dGroupedBackwardData, conv2d_grouped_backward_data_kernel);
    add(OpId::Conv2dGroupedBackwardWeight, conv2d_grouped_backward_weight_kernel);
    add(OpId::UpsampleNearest2d, upsample_nearest2d_kernel);
    add(OpId::UpsampleNearest2dBackward, upsample_nearest2d_backward_kernel);
    add(OpId::UpsampleBilinear2d, upsample_bilinear2d_kernel);
    add(OpId::UpsampleBilinear2dBackward, upsample_bilinear2d_backward_kernel);
    add(OpId::SegmentReduce, segment_reduce_kernel);
    add(OpId::SegmentReduceBackward, segment_reduce_backward_kernel);
    add(OpId::PairwiseDistanceFinish, pairwise_distance_finish_kernel);
}

} // namespace mensurflow::detail

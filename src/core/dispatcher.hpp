// Dispatcher: maps (op, device type, dtype) to the kernel that runs it. Each backend registers
// the kernels it has; ops never mention a backend. A missing kernel is an error, never a silent
// switch to another device, because the data lives in that device's memory.
#pragma once

#include "backends/backend.hpp"
#include "mensurflow/dtype.hpp"
#include "mensurflow/execution.hpp"
#include "mensurflow/tensor.hpp"

#include <array>
#include <cstdint>
#include <map>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace mensurflow::detail {

enum class OpId {
    Dot,
    Scal,
    Asum,
    Nrm2,
    Copy,
    Add,
    Sub,
    Mul,
    Div,
    Pow,
    Matvec,
    Gemv,
    Matmul,
    Neg,
    Abs,
    Square,
    Relu,
    LeakyRelu,
    Gelu,
    Silu,
    Elu,
    Softplus,
    ReluBackward,
    SigmoidBackward,
    TanhBackward,
    GeluBackward,
    SiluBackward,
    Sqrt,
    Exp,
    Sigmoid,
    Log,
    Rsqrt,
    Tanh,
    Sin,
    Cos,
    Reciprocal,
    Axpy,
    Minimum,
    Maximum,
    Clamp,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    Where,
    Cast,
    BiasAdd,
    Sum,
    Mean,
    Max,
    Min,
    Prod,
    AxisSum,
    AxisMean,
    AxisMax,
    AxisMin,
    AxisProd,
    Argmax,
    GemmBatched,
    Ger,
    Concat,
    Pad,
    Gather,
    IndexSelect,
    Uniform,
    Normal,
    Bernoulli,
    Dropout,
    DropoutBackward,
    OneHot,
    Embedding,
    EmbeddingBackward,
    Conv2d,
    Conv2dBackwardData,
    Conv2dBackwardWeight,
    Conv2dBackwardBias,
    MaxPool2d,
    MaxPool2dBackward,
    AvgPool2d,
    AvgPool2dBackward,
    Argmin,
    Var,
    VarBackward,
    Std,
    StdBackward,
    Softmax,
    LogSoftmax,
    SoftmaxBackward,
    LogSoftmaxBackward,
    CrossEntropy,
    CrossEntropyBackward,
    MseLoss,
    MseLossBackward,
    BceWithLogits,
    BceWithLogitsBackward,
    Sgd,
    Adam,
    AdamW,
    LayerNorm,
    LayerNormBackward,
    RmsNorm,
    RmsNormBackward,
    BatchNorm,
    BatchNormBackward,
    // Reductions, sorting, pooling, convolution and segments of the 2026-11-20 plan (Asja); the
    // CPU kernels are registered in src/backends/cpu/register_reduction_conv.cpp.
    SumOfSquares,
    Any,
    All,
    LogSumExp,
    LogSumExpBackward,
    Cumsum,
    Norm,
    NormBackward,
    Normalize,
    NormalizeBackward,
    Sort,
    SortBackward,
    AdaptiveAvgPool2d,
    AdaptiveAvgPool2dBackward,
    GlobalMaxPool2d,
    GlobalMaxPool2dBackward,
    Conv2dGrouped,
    Conv2dGroupedBackwardData,
    Conv2dGroupedBackwardWeight,
    UpsampleNearest2d,
    UpsampleNearest2dBackward,
    UpsampleBilinear2d,
    UpsampleBilinear2dBackward,
    SegmentReduce,
    SegmentReduceBackward,
    PairwiseDistanceFinish,
    SumToShape,
    GatherBackward,
    IndexSelectBackward,
    Flip,
    Roll,
    Repeat,
    PadReflect,
    PadReplicate,
    Tril,
    Triu,
    SelectScatter,
    SliceScatter,
    DiagonalScatter,
    Arange,
    Scatter,
    ScatterReduce,
    IndexPut,
    CountSelected,
    MaskedSelect,
    MaskedScatter,
    Nonzero,
    Hardmax,
    Randperm,
    GradientNorm,
    GradientScale,
    GroupNorm,
    GroupNormBackward,
    Erf,
    Floor,
    Ceil,
    Round,
    Trunc,
    Sign,
    Log1p,
    Expm1,
    Log2,
    Log10,
    Tan,
    Sinh,
    Cosh,
    Asin,
    Acos,
    Atan,
    Asinh,
    Acosh,
    Atanh,
    Atan2,
    Remainder,
    Fmod,
    FloorDiv,
    Isnan,
    Isinf,
    LogicalAnd,
    LogicalOr,
    LogicalXor,
    LogicalNot,
    Hardswish,
    Hardsigmoid,
    Relu6,
    SquaredRelu,
    AddN,
    Bucketize,
    Searchsorted,
    Hardtanh,
    Prelu,
    NllLoss,
    HuberLoss,
    SmoothL1Loss,
    KlDiv,
    Accuracy,
    Selu,
    Celu,
    Mish,
    Softsign,
    Hardshrink,
    Softshrink,
    ThresholdedRelu,
    BitwiseAnd,
    BitwiseOr,
    BitwiseXor,
    BitwiseNot,
    ShiftLeft,
    ShiftRight,
    // Shape, indexing and activation-backward ops of the 2026-12-01 plan (Vedad).
    LeakyReluBackward,
    EluBackward,
    SoftplusBackward,
    GatherNd,
    ScatterNd,
    AsStridedBackward,
    Bitcast,
    DepthToSpace,
    SpaceToDepth,
    SpaceToBatch,
    BatchToSpace,
    ReverseSequence,
    CountUnique,
    Unique,
};

const char* op_name(OpId op);

struct KernelKey {
    OpId op;
    DeviceType device;
    DType dtype;
};

inline bool operator<(const KernelKey& a, const KernelKey& b) {
    return std::tie(a.op, a.device, a.dtype) < std::tie(b.op, b.device, b.dtype);
}

// The settings the auto-tuner chose for one call of a tunable kernel (see core/tuning.hpp): the
// values of the parameters the kernel registered, in that order. size == 0 means none were chosen
// and the kernel uses its own defaults.
struct TuningConfig {
    static constexpr int capacity = 8;
    std::array<std::int64_t, capacity> values{};
    int size = 0;
};

// Ordered, so a point of the search can be a map key (each point is measured once).
inline bool operator<(const TuningConfig& a, const TuningConfig& b) {
    return std::tie(a.size, a.values) < std::tie(b.size, b.values);
}

inline bool operator==(const TuningConfig& a, const TuningConfig& b) {
    return a.size == b.size && a.values == b.values;
}

inline bool operator!=(const TuningConfig& a, const TuningConfig& b) { return !(a == b); }

// Everything a kernel needs. Ops validate shapes and dtypes before building this, so kernels
// may assume the inputs agree. All tensors are on the same device.
struct OpArgs {
    std::vector<Tensor> inputs;
    std::vector<Tensor> outputs;
    // Op-specific scalar: multiplier, clamp lower bound, activation slope/alpha, or softplus beta.
    float alpha = 1.0f;
    float beta = 1.0f; // gemv beta, clamp upper bound, or softplus threshold.
    // Optimizers (alpha is the learning rate) and normalization (epsilon, momentum).
    float beta1 = 0.9f;
    float beta2 = 0.999f;
    float momentum = 0.0f; // SGD momentum, or the batch-norm running-statistics momentum.
    float epsilon = 1e-5f;
    float weight_decay = 0.0f;
    std::int64_t step = 1; // Adam / AdamW: the 1-based step count, for bias correction.
    int axis = -1;         // Reduction axis; unused by other operations.
    bool keepdim = false;
    bool transpose = false;
    bool approximate = false; // GELU: tanh approximation instead of the Gaussian CDF.
    // pad: elements added before and after each dimension, as (before, after) pairs in dimension
    // order. conv2d and pooling: the zero padding {pad_h, pad_w} on each side. Unused by other
    // operations.
    std::vector<std::int64_t> padding{};
    // conv2d and pooling: the window step {stride_h, stride_w}.
    std::vector<std::int64_t> stride{};
    // Pooling: the window size {kernel_h, kernel_w} (conv2d takes it from the weight's shape).
    std::vector<std::int64_t> kernel_size{};
    // var and std: the divisor is (count - correction); 0 is the population variance.
    std::int64_t correction = 1;
    // Counter-based random generation: offset counts output elements, not threads.
    std::uint64_t seed = 0;
    std::uint64_t offset = 0;
    // Convolution with dilation or groups: {dilation_h, dilation_w} and the group count (also
    // group_norm's number of channel groups).
    std::vector<std::int64_t> dilation{};
    std::int64_t groups = 1;
    double order = 2.0;         // norm / normalize: p (infinity for the max norm)
    bool descending = false;    // sort
    bool reverse = false;       // cumsum: suffix sums (the backward pass)
    bool align_corners = false; // bilinear upsampling
    int segment_op = 0;         // segment reductions: 0 sum, 1 max, 2 min, 3 prod
    bool training = true; // Dropout: eval mode is the identity.
    // Losses: 0 none, 1 sum, 2 mean (the order of mensurflow::Reduction). scatter_reduce: the
    // cpu::ScatterReduce value.
    int reduction = 0;
    bool include_self = true; // scatter_reduce: whether x takes part in the reduction.
    bool accumulate = false;  // index_put: add the values instead of overwriting.
    // tril / triu: the diagonal that bounds the kept triangle (0 the main one, > 0 above it).
    std::int64_t diagonal = 0;
    // select_scatter, slice_scatter, diagonal_scatter: where src goes in the output, as a strided
    // view of it (first element and strides, in elements; the view has src's shape).
    std::int64_t view_offset = 0;
    std::vector<std::int64_t> view_strides{};
    double range_start = 0.0; // arange: the first value and the step, in double.
    double range_step = 1.0;
    double norm_type = 2.0;  // clip_grad_norm: the p of the p-norm (infinity allowed).
    float label_smoothing = 0.0f;
    bool log_target = false; // KL divergence: the target is in log space.
    bool right = false; // Bucketize/searchsorted: insert after equal boundaries.
    // depth_to_space / space_to_depth: {block}; space_to_batch / batch_to_space: one block size per
    // blocked dimension (their paddings or crops are in `padding`, (before, after) per dimension).
    std::vector<std::int64_t> block_shape{};
    bool crd = false;      // depth_to_space / space_to_depth: CRD channel order instead of DCR.
    int spatial_axis = 1;  // space_to_batch / batch_to_space: the first blocked dimension.
    int batch_axis = 1;    // reverse_sequence: the batch axis (`axis` is the sequence axis).
    TuningConfig tuning{}; // Set by dispatch() from the active tuner; only tunable kernels read it.
};

using KernelFn = void (*)(const OpArgs& args, Stream& stream);

// One argument of the function the auto-tuner minimizes: a parameter of the kernel and the values
// it may take, in order along the axis. Binary sampling picks its samples by position on the axis
// (the ends, the middle, the quarters), so neighbours should be neighbours in effect.
struct SearchAxis {
    int param = 0; // index into TunableKernel::params
    std::vector<std::int64_t> values;
};

// A region of a kernel's settings where the time is a function of a few ordered arguments. The
// parameters not on an axis keep their value from `start`. A kernel with several variants has one
// region per variant (the Metal matmul: tiled, simdgroup, MPS), since a variant is a category, not a
// point on an axis.
struct SearchRegion {
    std::string name; // e.g. "simdgroup"
    TuningConfig
        start; // where a local search starts; also the value of every parameter not on an axis
    std::vector<SearchAxis> axes;
};

// What a backend registers for a kernel whose parameters (tile sizes and the like) the auto-tuner
// may choose. A kernel without a TunableKernel always runs with its own settings.
//
// For one call, tuning is the minimization of a function of discrete arguments:
//   time(arguments; key)   with the key (m, n, k, ...) fixed by the call,
// over the points of `space(args)` that `allowed` accepts.
struct TunableKernel {
    std::string name; // the name in the results file, e.g. "matmul"
    int version = 1;  // raise it when the kernel changes, so results measured before are ignored
    std::vector<std::string> key_names; // what a call is keyed on, e.g. {"m", "n", "k"}
    std::vector<std::int64_t> (*key)(const OpArgs& args) = nullptr; // values of key_names
    std::vector<std::string> params;      // the names of TuningConfig's values, in order
    TuningConfig (*defaults)() = nullptr; // what the kernel uses when no tuning is given
    // The search space for this call; empty when there is nothing to tune for it (for example a
    // kernel variant the call will not use).
    std::vector<SearchRegion> (*space)(const OpArgs& args) = nullptr;
    // Whether a point of the space is worth running for this call: valid for the kernel, and not
    // known to be useless (for example a tile far larger than the matrix).
    bool (*allowed)(const OpArgs& args, const TuningConfig& config) = nullptr;
};

// Thrown when no backend registered a kernel for the requested op, device, and dtype.
class NotImplemented : public std::runtime_error {
  public:
    using std::runtime_error::runtime_error;
};

class Dispatcher {
  public:
    void register_kernel(KernelKey key, KernelFn kernel);

    // nullptr when nothing is registered for the key.
    KernelFn find(KernelKey key) const;

    // Like find, but throws NotImplemented naming the op, device type, and dtype.
    KernelFn lookup(KernelKey key) const;

    // Declares the kernel registered under `key` tunable. Throws logic_error if it already is, or
    // invalid_argument if a function is missing or it has more parameters than TuningConfig holds.
    void register_tunable(KernelKey key, TunableKernel tunable);

    // nullptr when the kernel under `key` is not tunable.
    const TunableKernel* tunable(KernelKey key) const;

    const std::map<KernelKey, TunableKernel>& tunables() const { return tunables_; }

  private:
    std::map<KernelKey, KernelFn> kernels_;
    std::map<KernelKey, TunableKernel> tunables_;
};

// The device an op runs on, given the caller's choice and the device its inputs live on:
// CPU -> cpu:0; GPU -> data_device if it is a GPU, else the first available CUDA, Metal or
// Vulkan device (runtime_error if there is none); Auto -> cpu:0. Inside a tuned algorithm,
// dispatch() first replaces Auto with the device the tuner stored for the call, if any
// (core/tuning.hpp).
Device execution_device(Execution execution, Device data_device);

// Runs `op` where `execution` says (see execution_device). The inputs must all be on one device;
// the outputs must be allocated on that same device. If the op runs elsewhere, the inputs are
// copied there, the kernel writes temporary outputs, and those are copied back into `outputs`.
// The kernel is looked up for the execution device and the first input's dtype (the first
// output's dtype for random factories, which have no inputs). On a GPU it may
// return before the device finishes; reading an output through Tensor blocks until it is ready.
// Throws invalid_argument if the tensors are on different devices, runtime_error if the
// execution device is unavailable, and NotImplemented if it has no kernel for the op and dtype.
void dispatch(OpId op, const OpArgs& args, Execution execution);

} // namespace mensurflow::detail

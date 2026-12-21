// Kernel table and the entry point every op uses to reach a backend.
#include "core/dispatcher.hpp"
#include "mensurflow/transfer.hpp"

#include "core/online_tuning.hpp"
#include "core/registry.hpp"
#include "core/tuning.hpp"
#include "mensurflow/trace.hpp"

namespace mensurflow::detail {

const char* op_name(OpId op) {
    switch (op) {
    case OpId::Erf:
        return "erf";
    case OpId::Floor:
        return "floor";
    case OpId::Ceil:
        return "ceil";
    case OpId::Round:
        return "round";
    case OpId::Trunc:
        return "trunc";
    case OpId::Sign:
        return "sign";
    case OpId::Log1p:
        return "log1p";
    case OpId::Expm1:
        return "expm1";
    case OpId::Log2:
        return "log2";
    case OpId::Log10:
        return "log10";
    case OpId::Tan:
        return "tan";
    case OpId::Sinh:
        return "sinh";
    case OpId::Cosh:
        return "cosh";
    case OpId::Asin:
        return "asin";
    case OpId::Acos:
        return "acos";
    case OpId::Atan:
        return "atan";
    case OpId::Asinh:
        return "asinh";
    case OpId::Acosh:
        return "acosh";
    case OpId::Atanh:
        return "atanh";
    case OpId::Atan2:
        return "atan2";
    case OpId::Remainder:
        return "remainder";
    case OpId::Fmod:
        return "fmod";
    case OpId::FloorDiv:
        return "floor_div";
    case OpId::Isnan:
        return "isnan";
    case OpId::Isinf:
        return "isinf";
    case OpId::LogicalAnd:
        return "logical_and";
    case OpId::LogicalOr:
        return "logical_or";
    case OpId::LogicalXor:
        return "logical_xor";
    case OpId::LogicalNot:
        return "logical_not";
    case OpId::Hardswish:
        return "hardswish";
    case OpId::Hardsigmoid:
        return "hardsigmoid";
    case OpId::Relu6:
        return "relu6";
    case OpId::SquaredRelu:
        return "squared_relu";
    case OpId::AddN:
        return "add_n";
    case OpId::Bucketize:
        return "bucketize";
    case OpId::Searchsorted:
        return "searchsorted";
    case OpId::Hardtanh:
        return "hardtanh";
    case OpId::Prelu:
        return "prelu";
    case OpId::NllLoss:
        return "nll_loss";
    case OpId::HuberLoss:
        return "huber_loss";
    case OpId::SmoothL1Loss:
        return "smooth_l1_loss";
    case OpId::KlDiv:
        return "kl_div";
    case OpId::Selu:
        return "selu";
    case OpId::Celu:
        return "celu";
    case OpId::Mish:
        return "mish";
    case OpId::Softsign:
        return "softsign";
    case OpId::Hardshrink:
        return "hardshrink";
    case OpId::Softshrink:
        return "softshrink";
    case OpId::ThresholdedRelu:
        return "thresholded_relu";
    case OpId::BitwiseAnd:
        return "bitwise_and";
    case OpId::BitwiseOr:
        return "bitwise_or";
    case OpId::BitwiseXor:
        return "bitwise_xor";
    case OpId::BitwiseNot:
        return "bitwise_not";
    case OpId::ShiftLeft:
        return "shift_left";
    case OpId::ShiftRight:
        return "shift_right";
    case OpId::Accuracy:
        return "accuracy";
    case OpId::Dot:
        return "dot";
    case OpId::Scal:
        return "scal";
    case OpId::Asum:
        return "asum";
    case OpId::Nrm2:
        return "nrm2";
    case OpId::Copy:
        return "copy";
    case OpId::Add:
        return "add";
    case OpId::Sub:
        return "sub";
    case OpId::Mul:
        return "mul";
    case OpId::Div:
        return "div";
    case OpId::Pow:
        return "pow";
    case OpId::Matvec:
        return "matvec";
    case OpId::Gemv:
        return "gemv";
    case OpId::Matmul:
        return "matmul";
    case OpId::Neg:
        return "neg";
    case OpId::Abs:
        return "abs";
    case OpId::Square:
        return "square";
    case OpId::Relu:
        return "relu";
    case OpId::LeakyRelu:
        return "leaky_relu";
    case OpId::Gelu:
        return "gelu";
    case OpId::Silu:
        return "silu";
    case OpId::Elu:
        return "elu";
    case OpId::Softplus:
        return "softplus";
    case OpId::ReluBackward:
        return "relu_backward";
    case OpId::SigmoidBackward:
        return "sigmoid_backward";
    case OpId::TanhBackward:
        return "tanh_backward";
    case OpId::GeluBackward:
        return "gelu_backward";
    case OpId::SiluBackward:
        return "silu_backward";
    case OpId::Sqrt:
        return "sqrt";
    case OpId::Exp:
        return "exp";
    case OpId::Sigmoid:
        return "sigmoid";
    case OpId::Log:
        return "log";
    case OpId::Rsqrt:
        return "rsqrt";
    case OpId::Tanh:
        return "tanh";
    case OpId::Sin:
        return "sin";
    case OpId::Cos:
        return "cos";
    case OpId::Reciprocal:
        return "reciprocal";
    case OpId::Axpy:
        return "axpy";
    case OpId::Minimum:
        return "minimum";
    case OpId::Maximum:
        return "maximum";
    case OpId::Clamp:
        return "clamp";
    case OpId::Eq:
        return "eq";
    case OpId::Ne:
        return "ne";
    case OpId::Lt:
        return "lt";
    case OpId::Le:
        return "le";
    case OpId::Gt:
        return "gt";
    case OpId::Ge:
        return "ge";
    case OpId::Where:
        return "where";
    case OpId::Cast:
        return "cast";
    case OpId::BiasAdd:
        return "bias_add";
    case OpId::Sum:
        return "sum";
    case OpId::Mean:
        return "mean";
    case OpId::Max:
        return "max";
    case OpId::Min:
        return "min";
    case OpId::Prod:
        return "prod";
    case OpId::AxisSum:
        return "sum_axis";
    case OpId::AxisMean:
        return "mean_axis";
    case OpId::AxisMax:
        return "max_axis";
    case OpId::AxisMin:
        return "min_axis";
    case OpId::AxisProd:
        return "prod_axis";
    case OpId::Argmax:
        return "argmax";
    case OpId::GemmBatched:
        return "gemm_strided_batched";
    case OpId::Ger:
        return "ger";
    case OpId::Concat:
        return "concat";
    case OpId::Pad:
        return "pad";
    case OpId::Gather:
        return "gather";
    case OpId::IndexSelect:
        return "index_select";
    case OpId::Uniform:
        return "uniform";
    case OpId::Normal:
        return "normal";
    case OpId::Bernoulli:
        return "bernoulli";
    case OpId::Dropout:
        return "dropout";
    case OpId::DropoutBackward:
        return "dropout_backward";
    case OpId::OneHot:
        return "one_hot";
    case OpId::Embedding:
        return "embedding";
    case OpId::EmbeddingBackward:
        return "embedding_backward";
    case OpId::Conv2d:
        return "conv2d";
    case OpId::Conv2dBackwardData:
        return "conv2d_backward_data";
    case OpId::Conv2dBackwardWeight:
        return "conv2d_backward_weight";
    case OpId::Conv2dBackwardBias:
        return "conv2d_backward_bias";
    case OpId::MaxPool2d:
        return "max_pool2d";
    case OpId::MaxPool2dBackward:
        return "max_pool2d_backward";
    case OpId::AvgPool2d:
        return "avg_pool2d";
    case OpId::AvgPool2dBackward:
        return "avg_pool2d_backward";
    case OpId::Argmin:
        return "argmin";
    case OpId::Var:
        return "var";
    case OpId::VarBackward:
        return "var_backward";
    case OpId::Std:
        return "std";
    case OpId::StdBackward:
        return "std_backward";
    case OpId::Softmax:
        return "softmax";
    case OpId::LogSoftmax:
        return "log_softmax";
    case OpId::SoftmaxBackward:
        return "softmax_backward";
    case OpId::LogSoftmaxBackward:
        return "log_softmax_backward";
    case OpId::CrossEntropy:
        return "cross_entropy";
    case OpId::CrossEntropyBackward:
        return "cross_entropy_backward";
    case OpId::MseLoss:
        return "mse_loss";
    case OpId::MseLossBackward:
        return "mse_loss_backward";
    case OpId::BceWithLogits:
        return "binary_cross_entropy_with_logits";
    case OpId::BceWithLogitsBackward:
        return "binary_cross_entropy_with_logits_backward";
    case OpId::Sgd:
        return "sgd";
    case OpId::Adam:
        return "adam";
    case OpId::AdamW:
        return "adamw";
    case OpId::LayerNorm:
        return "layer_norm";
    case OpId::LayerNormBackward:
        return "layer_norm_backward";
    case OpId::RmsNorm:
        return "rms_norm";
    case OpId::RmsNormBackward:
        return "rms_norm_backward";
    case OpId::BatchNorm:
        return "batch_norm";
    case OpId::BatchNormBackward:
        return "batch_norm_backward";
    case OpId::SumOfSquares:
        return "sum_of_squares";
    case OpId::Any:
        return "any";
    case OpId::All:
        return "all";
    case OpId::LogSumExp:
        return "logsumexp";
    case OpId::LogSumExpBackward:
        return "logsumexp_backward";
    case OpId::Cumsum:
        return "cumsum";
    case OpId::Norm:
        return "norm";
    case OpId::NormBackward:
        return "norm_backward";
    case OpId::Normalize:
        return "normalize";
    case OpId::NormalizeBackward:
        return "normalize_backward";
    case OpId::Sort:
        return "sort";
    case OpId::SortBackward:
        return "sort_backward";
    case OpId::AdaptiveAvgPool2d:
        return "adaptive_avg_pool2d";
    case OpId::AdaptiveAvgPool2dBackward:
        return "adaptive_avg_pool2d_backward";
    case OpId::GlobalMaxPool2d:
        return "global_max_pool2d";
    case OpId::GlobalMaxPool2dBackward:
        return "global_max_pool2d_backward";
    case OpId::Conv2dGrouped:
        return "conv2d_grouped";
    case OpId::Conv2dGroupedBackwardData:
        return "conv2d_grouped_backward_data";
    case OpId::Conv2dGroupedBackwardWeight:
        return "conv2d_grouped_backward_weight";
    case OpId::UpsampleNearest2d:
        return "upsample_nearest2d";
    case OpId::UpsampleNearest2dBackward:
        return "upsample_nearest2d_backward";
    case OpId::UpsampleBilinear2d:
        return "upsample_bilinear2d";
    case OpId::UpsampleBilinear2dBackward:
        return "upsample_bilinear2d_backward";
    case OpId::SegmentReduce:
        return "segment_reduce";
    case OpId::SegmentReduceBackward:
        return "segment_reduce_backward";
    case OpId::PairwiseDistanceFinish:
        return "pairwise_distance_finish";
    case OpId::SumToShape:
        return "sum_to_shape";
    case OpId::GatherBackward:
        return "gather_backward";
    case OpId::IndexSelectBackward:
        return "index_select_backward";
    case OpId::Flip:
        return "flip";
    case OpId::Roll:
        return "roll";
    case OpId::Repeat:
        return "repeat";
    case OpId::PadReflect:
        return "pad_reflect";
    case OpId::PadReplicate:
        return "pad_replicate";
    case OpId::Tril:
        return "tril";
    case OpId::Triu:
        return "triu";
    case OpId::SelectScatter:
        return "select_scatter";
    case OpId::SliceScatter:
        return "slice_scatter";
    case OpId::DiagonalScatter:
        return "diagonal_scatter";
    case OpId::Arange:
        return "arange";
    case OpId::Scatter:
        return "scatter";
    case OpId::ScatterReduce:
        return "scatter_reduce";
    case OpId::IndexPut:
        return "index_put";
    case OpId::CountSelected:
        return "count_selected";
    case OpId::MaskedSelect:
        return "masked_select";
    case OpId::MaskedScatter:
        return "masked_scatter";
    case OpId::Nonzero:
        return "nonzero";
    case OpId::Hardmax:
        return "hardmax";
    case OpId::Randperm:
        return "randperm";
    case OpId::GradientNorm:
        return "gradient_norm";
    case OpId::GradientScale:
        return "gradient_scale";
    case OpId::GroupNorm:
        return "group_norm";
    case OpId::GroupNormBackward:
        return "group_norm_backward";
    case OpId::LeakyReluBackward:
        return "leaky_relu_backward";
    case OpId::EluBackward:
        return "elu_backward";
    case OpId::SoftplusBackward:
        return "softplus_backward";
    case OpId::GatherNd:
        return "gather_nd";
    case OpId::ScatterNd:
        return "scatter_nd";
    case OpId::AsStridedBackward:
        return "as_strided_backward";
    case OpId::Bitcast:
        return "bitcast";
    case OpId::DepthToSpace:
        return "depth_to_space";
    case OpId::SpaceToDepth:
        return "space_to_depth";
    case OpId::SpaceToBatch:
        return "space_to_batch";
    case OpId::BatchToSpace:
        return "batch_to_space";
    case OpId::ReverseSequence:
        return "reverse_sequence";
    case OpId::CountUnique:
        return "count_unique";
    case OpId::Unique:
        return "unique";
    }
    throw std::invalid_argument("invalid OpId");
}

void Dispatcher::register_kernel(KernelKey key, KernelFn kernel) {
    if (kernel == nullptr) {
        throw std::invalid_argument("register_kernel: null kernel");
    }
    if (!kernels_.emplace(key, kernel).second) {
        throw std::logic_error(std::string("kernel registered twice: ") + op_name(key.op) + " on " +
                               device_type_name(key.device) + " for " + dtype_name(key.dtype));
    }
}

KernelFn Dispatcher::find(KernelKey key) const {
    const auto it = kernels_.find(key);
    return it == kernels_.end() ? nullptr : it->second;
}

void Dispatcher::register_tunable(KernelKey key, TunableKernel tunable) {
    if (tunable.key == nullptr || tunable.defaults == nullptr || tunable.space == nullptr ||
        tunable.allowed == nullptr) {
        throw std::invalid_argument("register_tunable: " + tunable.name + " is missing a function");
    }
    if (tunable.params.size() > static_cast<std::size_t>(TuningConfig::capacity)) {
        throw std::invalid_argument("register_tunable: " + tunable.name + " has more than " +
                                    std::to_string(TuningConfig::capacity) + " parameters");
    }
    const std::string name = tunable.name;
    if (!tunables_.emplace(key, std::move(tunable)).second) {
        throw std::logic_error("tunable kernel registered twice: " + name);
    }
}

const TunableKernel* Dispatcher::tunable(KernelKey key) const {
    const auto it = tunables_.find(key);
    return it == tunables_.end() ? nullptr : &it->second;
}

KernelFn Dispatcher::lookup(KernelKey key) const {
    if (KernelFn kernel = find(key)) {
        return kernel;
    }
    throw NotImplemented(std::string(op_name(key.op)) + " is not implemented on " +
                         device_type_name(key.device) + " for " + dtype_name(key.dtype));
}

Device execution_device(Execution execution, Device data_device) {
    switch (execution) {
    case Execution::Auto:
        // Explicit transfers: where the data is. Implicit (the older rule): the CPU.
        if (transfers() == Transfers::Explicit) {
            return data_device;
        }
        return {DeviceType::CPU, 0};
    case Execution::CPU:
        return {DeviceType::CPU, 0};
    case Execution::GPU:
        if (data_device.type != DeviceType::CPU) {
            return data_device;
        }
        for (DeviceType type : {DeviceType::CUDA, DeviceType::Metal, DeviceType::Vulkan}) {
            if (Registry::instance().find(type) != nullptr) {
                return {type, 0};
            }
        }
        throw std::runtime_error("Execution::GPU requested, but no GPU is available");
    }
    throw std::invalid_argument("invalid Execution value");
}

namespace {

// Runs the kernel for `op` on `target`, copying the inputs there and the outputs back when the data
// lives elsewhere.
void run_on(OpId op, const OpArgs& args, Device target, Device data_device) {
    const Tensor& source = args.inputs.empty() ? args.outputs[0] : args.inputs[0];
    MENSURFLOW_TRACE(op_name(op), target, args.inputs, args.outputs);
    Registry& registry = Registry::instance();
    Backend& backend = registry.get(target);
    const KernelFn kernel = registry.dispatcher().lookup({op, target.type, source.dtype()});
    if (target == data_device) {
        MENSURFLOW_TRACE("kernel", target, args.inputs, args.outputs);
        kernel(args, backend.stream(target.index));
        return;
    }

    // Run on another device: copy the inputs over, compute into fresh outputs there, copy back.
    // Only with implicit transfers (or a tuner's device choice); counted and traced as implicit.
    if (transfers() == Transfers::Explicit && !tuning_active()) {
        const char* hint = target.type == DeviceType::CPU ? "Execution::CPU" : "Execution::GPU";
        throw TransferRequired(std::string(op_name(op)) + ": " + hint + " runs on " +
                               to_string(target) + ", but the inputs are on " +
                               to_string(data_device) + ". Move them first with .to(" +
                               to_string(target) + ") (or run with Execution::Auto where they are; "
                               "set_transfers(Transfers::Implicit) restores automatic copies)");
    }
    detail::ImplicitMove implicit;
    OpArgs moved = args;
    for (Tensor& input : moved.inputs) {
        input = input.to(target);
    }
    for (Tensor& output : moved.outputs) {
        output = Tensor::empty(output.shape(), output.dtype(), target);
    }
    {
        MENSURFLOW_TRACE("kernel", target, moved.inputs, moved.outputs);
        kernel(moved, backend.stream(target.index));
    }
    for (std::size_t i = 0; i < args.outputs.size(); ++i) {
        Tensor destination = args.outputs[i]; // shares storage with the caller's output
        destination.copy_from(moved.outputs[i].to(data_device));
    }
}

} // namespace

void dispatch(OpId op, const OpArgs& args, Execution execution) {
    const bool factory = op == OpId::Uniform || op == OpId::Normal || op == OpId::Bernoulli ||
                         op == OpId::Arange || op == OpId::Randperm;
    if (args.inputs.empty() && (!factory || args.outputs.empty())) {
        throw std::invalid_argument(std::string(op_name(op)) + ": no input tensors");
    }
    const Tensor& source = args.inputs.empty() ? args.outputs[0] : args.inputs[0];
    const Device data_device = source.device();
    for (const auto* group : {&args.inputs, &args.outputs}) {
        for (const Tensor& t : *group) {
            if (t.device() != data_device) {
                throw std::invalid_argument(std::string(op_name(op)) + ": tensors are on " +
                                            to_string(data_device) + " and " +
                                            to_string(t.device()) + "; move one with Tensor::to()");
            }
        }
    }
    // Inside a tuned algorithm the tuner may choose the device (for Execution::Auto) and the
    // kernel's settings (see core/tuning.hpp).
    if (tuning_active()) {
        OpArgs tuned = args;
        const Device target = apply_tuning(op, execution, data_device, tuned);
        run_on(op, tuned, target, data_device);
        return;
    }
    const Device target = execution_device(execution, data_device);
    // Online auto-tuning (mensurflow/autotune.hpp): a tunable kernel gets stored or candidate
    // settings, and a candidate's call is timed with the device synchronized around it.
    if (online_tuning_enabled()) {
        const TunableKernel* tunable =
            Registry::instance().dispatcher().tunable({op, target.type, source.dtype()});
        if (tunable != nullptr) {
            OpArgs tuned = args;
            const OnlineTicket ticket = OnlineTuner::instance().before(*tunable, tuned, target);
            if (!ticket.time) {
                run_on(op, tuned, target, data_device);
                return;
            }
            Stream& stream = Registry::instance().get(target).stream(target.index);
            stream.synchronize();
            const auto start = std::chrono::steady_clock::now();
            run_on(op, tuned, target, data_device);
            stream.synchronize();
            OnlineTuner::instance().after(
                ticket, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() -
                                                                  start)
                            .count());
            return;
        }
    }
    run_on(op, args, target, data_device);
}

} // namespace mensurflow::detail

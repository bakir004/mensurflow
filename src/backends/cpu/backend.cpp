// The CPU backend: host memory, synchronous "streams", and the adapters that connect the
// dispatcher to the kernels in src/backends/cpu/ops. Always built and always available.
//
// Kernels run on multiple threads when the library is built with OpenMP (see threads.hpp).
#include "backends/backend.hpp"

#include "backends/cpu/affinity.hpp"
#include "backends/cpu/buffer_cache.hpp"
#include "backends/memory_counters.hpp"
#include "backends/cpu/ops/blas/blas.hpp"
#include "backends/cpu/ops/conv/conv2d.hpp"
#include "backends/cpu/ops/conv/pooling.hpp"
#include "backends/cpu/ops/elementwise/cast.hpp"
#include "backends/cpu/ops/elementwise/elementwise.hpp"
#include "backends/cpu/ops/gemm/gemm_batched.hpp"
#include "backends/cpu/ops/gemm/gemm_packed.hpp"
#include "backends/cpu/ops/indexing/indexing.hpp"
#include "backends/cpu/ops/indexing/scatter.hpp"
#include "backends/cpu/ops/loss/loss.hpp"
#include "backends/cpu/ops/movement/movement.hpp"
#include "backends/cpu/ops/movement/shape.hpp"
#include "backends/cpu/ops/normalization.hpp"
#include "backends/cpu/ops/optimizer.hpp"
#include "backends/cpu/ops/random/random.hpp"
#include "backends/cpu/ops/reduction/reduction.hpp"
#include "backends/cpu/ops/softmax/softmax.hpp"
#include "backends/cpu/register_reduction_conv.hpp"
#include "backends/cpu/threads.hpp"
#include "core/dispatcher.hpp"
#include "core/registry.hpp"
#include "core/tensor_access.hpp"

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <new>
#include <stdexcept>
#include <vector>

namespace mensurflow::detail {

namespace {

// matmul, max and min have a separate sequential and parallel kernel: run the parallel one when the
// build has OpenMP (matmul prefers the packed AVX2 kernel when the CPU has it). Every other kernel is a single function that parallelizes itself.
constexpr bool use_parallel = cpu::has_openmp();

MemoryCounters& cpu_memory() {
    static MemoryCounters counters;
    return counters;
}

class CpuBuffer final : public Buffer {
  public:
    explicit CpuBuffer(std::size_t bytes) : size_(bytes) {
        if (bytes > 0) {
            bool reused = false;
            data_ = cpu::allocate_buffer(bytes, &reused); // large blocks are reused (buffer_cache.hpp)
            cpu_memory().acquired(bytes, reused);
        }
    }

    ~CpuBuffer() override {
        if (data_ != nullptr) {
            cpu::free_buffer(data_, size_);
            cpu_memory().released(size_);
        }
    }

    CpuBuffer(const CpuBuffer&) = delete;
    CpuBuffer& operator=(const CpuBuffer&) = delete;

    std::size_t size() const override { return size_; }

    void* native() const override { return data_; }

    void* host_ptr() const override { return data_; }

  private:
    std::size_t size_;
    void* data_ = nullptr; // nullptr when size_ == 0
};

// Work on the CPU runs inline, so there is never anything to wait for.
class CpuStream final : public Stream {
  public:
    void copy_h2d(Buffer& dst, std::size_t offset, const void* src, std::size_t bytes) override {
        std::memcpy(static_cast<std::byte*>(dst.native()) + offset, src, bytes);
    }

    void copy_d2h(void* dst, const Buffer& src, std::size_t offset, std::size_t bytes) override {
        std::memcpy(dst, static_cast<const std::byte*>(src.native()) + offset, bytes);
    }

    void synchronize() override {}
};

template <typename T> T* data(const Tensor& t) { return TensorAccess::data<T>(t); }

// ---- BLAS ----------------------------------------------------------------------------------

void dot_kernel(const OpArgs& args, Stream&) {
    const Tensor& x = args.inputs[0];
    *data<float>(args.outputs[0]) =
        cpu::dot_f32(data<float>(x), data<float>(args.inputs[1]), x.numel());
}

void scal_kernel(const OpArgs& args, Stream&) {
    const Tensor& out = args.outputs[0];
    cpu::scal_f32(args.alpha, data<float>(args.inputs[0]), data<float>(out), out.numel());
}

void asum_kernel(const OpArgs& args, Stream&) {
    const Tensor& x = args.inputs[0];
    *data<float>(args.outputs[0]) = cpu::asum_f32(data<float>(x), x.numel());
}

void nrm2_kernel(const OpArgs& args, Stream&) {
    const Tensor& x = args.inputs[0];
    *data<float>(args.outputs[0]) = cpu::nrm2_f32(data<float>(x), x.numel());
}

void copy_kernel(const OpArgs& args, Stream&) {
    const Tensor& out = args.outputs[0];
    cpu::copy_f32(data<float>(args.inputs[0]), data<float>(out), out.numel());
}

void matvec_kernel(const OpArgs& args, Stream&) {
    const Tensor& a = args.inputs[0];
    cpu::matvec_f32(data<float>(a), data<float>(args.inputs[1]), data<float>(args.outputs[0]),
                    a.size(0), a.size(1));
}

void gemv_kernel(const OpArgs& args, Stream&) {
    const Tensor& a = args.inputs[0];
    const float* initial = args.inputs.size() > 2 ? data<float>(args.inputs[2]) : nullptr;
    cpu::gemv_f32(data<float>(a), data<float>(args.inputs[1]), data<float>(args.outputs[0]),
                  a.size(0), a.size(1), args.alpha, args.beta, initial, args.transpose);
}

// The CPU matmul's tunable settings (see matmul_tunable): the plain loops' rows, depth and cols,
// then the packed kernel's team, kc, mc and nc. Each machine uses one kernel; the other's are 0.
constexpr int matmul_params = 7;

// Ops hand matmul [m,k] and [k,n] inputs with any strides (a transposed or sliced view is not copied)
// and a contiguous [m,n] output. The packed kernel reads them in place; the plain kernels need
// contiguous memory, so where there is no packed kernel (x86 without AVX2, CPUs other than x86-64
// and 64-bit ARM) the operands are made contiguous here.
void matmul_kernel(const OpArgs& args, Stream&) {
    const Tensor& a = args.inputs[0];
    const Tensor& b = args.inputs[1];
    float* c = data<float>(args.outputs[0]);
    const std::int64_t m = a.size(0), k = a.size(1), n = b.size(1);
    const bool tuned = args.tuning.size == matmul_params;
    if (cpu::packed_gemm_supported()) {
        // The packed kernel (AVX2 or AVX-512 on x86-64, NEON on 64-bit ARM); it runs on one thread
        // when the build has no OpenMP and for products too small to split. The auto-tuner's team
        // size and block sizes, when it chose some (0: the kernel's own choice).
        cpu::PackedGemmCall call;
        if (tuned) {
            call = {args.tuning.values[3], args.tuning.values[4], args.tuning.values[5],
                    args.tuning.values[6]};
            if (call.threads < 0 || call.kc < 0 || call.mc < 0 || call.nc < 0) {
                // Only possible with a hand-edited results file.
                throw std::invalid_argument(
                    "matmul tuning: team, kc, mc and nc must not be negative");
            }
        }
        const Strides& sa = a.strides();
        const Strides& sb = b.strides();
        const auto kernel = use_parallel ? cpu::matmul_f32_packed_parallel_strided_tuned
                                         : cpu::matmul_f32_packed_strided_tuned;
        kernel(data<float>(a), sa[0], sa[1], data<float>(b), sb[0], sb[1], c, n, m, n, k, call);
        return;
    }
    const Tensor x = a.is_contiguous() ? a : a.contiguous();
    const Tensor y = b.is_contiguous() ? b : b.contiguous();
    if (use_parallel) {
        // Tile sizes from the auto-tuner when it chose some (see matmul_tunable below).
        const cpu::MatmulBlocking blocking =
            tuned
                ? cpu::MatmulBlocking{args.tuning.values[0], args.tuning.values[1],
                                      args.tuning.values[2]}
                : cpu::matmul_blocking();
        if (blocking.rows < 0 || blocking.depth <= 0 || blocking.cols <= 0) {
            // Only possible with a hand-edited results file.
            throw std::invalid_argument("matmul tuning: rows must not be negative and depth and "
                                        "cols must be positive");
        }
        cpu::matmul_f32_parallel(data<float>(x), data<float>(y), c, m, n, k, blocking);
    } else {
        cpu::matmul_f32_sequential(data<float>(x), data<float>(y), c, m, n, k);
    }
}

// The CPU matmul is tunable with whichever kernel this machine runs (one region each):
//   tiles   the portable loops (no packed kernel): rows, depth, cols of MatmulBlocking;
//   packed  the packed kernel: team (threads; 0 = the built-in rules), kc, mc, nc (PackedGemmCall).
// The parameters of the kernel not in use are 0. Version 2: version 1 had only the tiles, and on
// 64-bit ARM, which used them, the packed kernel now runs instead.
TuningConfig matmul_defaults() {
    TuningConfig config;
    config.size = matmul_params;
    if (cpu::packed_gemm_supported()) {
        const cpu::PackedGemmBlocking p = cpu::packed_gemm_blocking();
        config.values = {0, 0, 0, 0, p.kc, p.mc, p.nc};
    } else {
        const cpu::MatmulBlocking b = cpu::matmul_blocking();
        config.values = {b.rows, b.depth, b.cols, 0, 0, 0, 0};
    }
    return config;
}

// The candidates of an axis, from small to large: `sizes`, plus `current` (the default) when it is
// not among them, cut after the first value at or above `limit` (a block at least as large as the
// matrix behaves like the matrix's own size).
std::vector<std::int64_t> axis_values(std::vector<std::int64_t> sizes, std::int64_t current,
                                      std::int64_t limit) {
    if (current > 0 && std::find(sizes.begin(), sizes.end(), current) == sizes.end()) {
        sizes.push_back(current);
    }
    std::sort(sizes.begin(), sizes.end());
    std::vector<std::int64_t> kept;
    for (const std::int64_t size : sizes) {
        kept.push_back(size);
        if (size >= limit) {
            break;
        }
    }
    return kept;
}

TunableKernel matmul_tunable() {
    TunableKernel t;
    t.name = "matmul";
    t.version = 2;
    t.key_names = {"m", "n", "k"};
    t.key = [](const OpArgs& args) {
        return std::vector<std::int64_t>{args.inputs[0].size(0), args.inputs[1].size(1),
                                         args.inputs[0].size(1)};
    };
    t.params = {"rows", "depth", "cols", "team", "kc", "mc", "nc"};
    t.defaults = matmul_defaults;
    t.space = [](const OpArgs& args) {
        std::vector<SearchRegion> regions;
        const std::int64_t m = args.inputs[0].size(0), k = args.inputs[0].size(1),
                           n = args.inputs[1].size(1);
        SearchRegion region;
        region.start = matmul_defaults();
        if (cpu::packed_gemm_supported()) {
            // Team sizes: 0 (the built-in rules, which already scale with the product) first, then
            // powers of two and the core and thread counts, up to all hardware threads.
            const std::int64_t most = cpu::max_threads();
            std::vector<std::int64_t> team = {0};
            if (use_parallel && most > 1) {
                std::vector<std::int64_t> counts = {1, 2, 4, 8, 16, 32, 64, most};
                const int cores = cpu::physical_core_count();
                if (cores > 0) {
                    counts.push_back(cores);
                    counts.push_back(cores / 2);
                }
                std::sort(counts.begin(), counts.end());
                counts.erase(std::unique(counts.begin(), counts.end()), counts.end());
                for (const std::int64_t count : counts) {
                    if (count >= 1 && count <= most) {
                        team.push_back(count);
                    }
                }
            }
            const TuningConfig& d = region.start;
            region.name = "packed";
            region.axes = {{3, team},
                           {4, axis_values({128, 256, 384, 512, 768, 1024, 1536}, d.values[4], k)},
                           {5, axis_values({48, 96, 144, 240, 360, 480, 720, 960}, d.values[5], m)},
                           {6, axis_values({512, 1024, 2048, 4096, 8192}, d.values[6], n)}};
            regions.push_back(region);
            return regions;
        }
        if (!use_parallel) {
            return regions; // the sequential plain loop has no tiles
        }
        const std::int64_t band = (m + cpu::max_threads() - 1) / cpu::max_threads();
        region.name = "tiles";
        // rows: 0 is the thread's whole band, the largest tile, so it goes last on the axis.
        std::vector<std::int64_t> rows = axis_values({4, 16, 64}, 0, band);
        rows.push_back(0);
        region.axes = {{0, rows},
                       {1, axis_values({32, 64, 128, 256, 512}, 0, k)},
                       {2, axis_values({64, 128, 256, 512, 1024, 2048}, 0, n)}};
        regions.push_back(region);
        return regions;
    };
    t.allowed = [](const OpArgs&, const TuningConfig& c) {
        if (cpu::packed_gemm_supported()) {
            return c.values[3] >= 0 && c.values[4] >= 0 && c.values[5] >= 0 && c.values[6] >= 0;
        }
        return c.values[0] >= 0 && c.values[1] > 0 && c.values[2] > 0;
    };
    return t;
}

void ger_kernel(const OpArgs& args, Stream&) {
    const Tensor& out = args.outputs[0];
    const float* initial = args.inputs.size() > 2 ? data<float>(args.inputs[2]) : nullptr;
    cpu::ger_f32(args.alpha, data<float>(args.inputs[0]), data<float>(args.inputs[1]), initial,
                 data<float>(out), out.size(0), out.size(1));
}

// Ops hand gemm_strided_batched two views with the full batch shape, [batch..., m, k] and
// [batch..., k, n] (broadcast batch dimensions have stride 0, matrices any strides), a contiguous
// [batch..., m, n] output and, when beta != 0, a contiguous c of the output's shape. Each matrix's
// starting offset is found by walking the batch index through both views' batch strides.
template <void (*Kernel)(const cpu::BatchedGemm&)>
void gemm_batched_kernel(const OpArgs& args, Stream&) {
    const Tensor& a = args.inputs[0];
    const Tensor& b = args.inputs[1];
    const Tensor& out = args.outputs[0];
    const int batch_dims = out.dim() - 2;
    std::int64_t batch = 1;
    for (int d = 0; d < batch_dims; ++d) {
        batch *= out.size(d);
    }
    std::vector<std::int64_t> a_offsets(static_cast<std::size_t>(batch));
    std::vector<std::int64_t> b_offsets(static_cast<std::size_t>(batch));
    std::vector<std::int64_t> index(static_cast<std::size_t>(batch_dims), 0);
    std::int64_t a_offset = 0, b_offset = 0;
    for (std::int64_t i = 0; i < batch; ++i) {
        a_offsets[static_cast<std::size_t>(i)] = a_offset;
        b_offsets[static_cast<std::size_t>(i)] = b_offset;
        // Advance the batch index like an odometer, last batch dimension fastest.
        for (int d = batch_dims - 1; d >= 0; --d) {
            const auto du = static_cast<std::size_t>(d);
            if (++index[du] < out.size(d)) {
                a_offset += a.strides()[du];
                b_offset += b.strides()[du];
                break;
            }
            a_offset -= (index[du] - 1) * a.strides()[du];
            b_offset -= (index[du] - 1) * b.strides()[du];
            index[du] = 0;
        }
    }
    cpu::BatchedGemm g;
    g.a = data<float>(a);
    g.a_offsets = a_offsets.data();
    g.rsa = a.strides()[static_cast<std::size_t>(batch_dims)];
    g.csa = a.strides()[static_cast<std::size_t>(batch_dims) + 1];
    g.b = data<float>(b);
    g.b_offsets = b_offsets.data();
    g.rsb = b.strides()[static_cast<std::size_t>(batch_dims)];
    g.csb = b.strides()[static_cast<std::size_t>(batch_dims) + 1];
    g.c = data<float>(out);
    g.c0 = args.inputs.size() > 2 ? data<float>(args.inputs[2]) : nullptr;
    g.batch = batch;
    g.m = out.size(-2);
    g.n = out.size(-1);
    g.k = a.size(-1);
    g.alpha = args.alpha;
    g.beta = args.beta;
    Kernel(g);
}

// The default: the parallel version (which picks over-batch or within-matrix from the shapes) when
// the build has OpenMP, the sequential one otherwise.
constexpr void (*gemm_batched_default)(const cpu::BatchedGemm&) =
    use_parallel ? cpu::gemm_batched_f32_parallel : cpu::gemm_batched_f32_sequential;

// ---- Convolution ---------------------------------------------------------------------------

// The convolution's sizes from the input's [n, c_in, h, w] and the weight's [c_out, c_in, kh, kw]
// shapes, args.stride and args.padding. Ops have checked that the output is at least 1 x 1.
cpu::Conv2dShape conv2d_shape(const Shape& input, const Shape& weight, const OpArgs& args) {
    cpu::Conv2dShape s;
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
    s.h_out = (s.h + 2 * s.pad_h - s.kh) / s.stride_h + 1;
    s.w_out = (s.w + 2 * s.pad_w - s.kw) / s.stride_w + 1;
    return s;
}

// Ops hand conv2d contiguous x, weight and (optionally, as a third input) bias.
void conv2d_kernel(const OpArgs& args, Stream&) {
    const Tensor& x = args.inputs[0];
    const Tensor& weight = args.inputs[1];
    const float* bias = args.inputs.size() > 2 ? data<float>(args.inputs[2]) : nullptr;
    const auto s = conv2d_shape(x.shape(), weight.shape(), args);
    if (use_parallel) {
        cpu::conv2d_f32_parallel(data<float>(x), data<float>(weight), bias,
                                 data<float>(args.outputs[0]), s);
    } else {
        cpu::conv2d_f32_sequential(data<float>(x), data<float>(weight), bias,
                                   data<float>(args.outputs[0]), s);
    }
}

// Inputs: grad_y and weight; the output has the input's shape.
void conv2d_backward_data_kernel(const OpArgs& args, Stream&) {
    const Tensor& weight = args.inputs[1];
    const Tensor& grad_x = args.outputs[0];
    const auto kernel = use_parallel ? cpu::conv2d_backward_data_f32_parallel
                                     : cpu::conv2d_backward_data_f32_sequential;
    kernel(data<float>(args.inputs[0]), data<float>(weight), data<float>(grad_x),
           conv2d_shape(grad_x.shape(), weight.shape(), args));
}

// Inputs: grad_y and x; the output has the weight's shape.
void conv2d_backward_weight_kernel(const OpArgs& args, Stream&) {
    const Tensor& x = args.inputs[1];
    const Tensor& grad_weight = args.outputs[0];
    const auto kernel = use_parallel ? cpu::conv2d_backward_weight_f32_parallel
                                     : cpu::conv2d_backward_weight_f32_sequential;
    kernel(data<float>(args.inputs[0]), data<float>(x), data<float>(grad_weight),
           conv2d_shape(x.shape(), grad_weight.shape(), args));
}

// Input: grad_y [n, c_out, h_out, w_out]; output [c_out].
void conv2d_backward_bias_kernel(const OpArgs& args, Stream&) {
    const Tensor& grad_y = args.inputs[0];
    cpu::Conv2dShape s;
    s.n = grad_y.size(0);
    s.c_out = grad_y.size(1);
    s.h_out = grad_y.size(2);
    s.w_out = grad_y.size(3);
    const auto kernel = use_parallel ? cpu::conv2d_backward_bias_f32_parallel
                                     : cpu::conv2d_backward_bias_f32_sequential;
    kernel(data<float>(grad_y), data<float>(args.outputs[0]), s);
}

// The pooling's sizes from the input's [n, c, h, w] shape, args.kernel_size, args.stride and
// args.padding. Ops have checked that the output is at least 1 x 1.
cpu::Pool2dShape pool2d_shape(const Shape& input, const OpArgs& args) {
    cpu::Pool2dShape s;
    s.n = input[0];
    s.c = input[1];
    s.h = input[2];
    s.w = input[3];
    s.kh = args.kernel_size[0];
    s.kw = args.kernel_size[1];
    s.stride_h = args.stride[0];
    s.stride_w = args.stride[1];
    s.pad_h = args.padding[0];
    s.pad_w = args.padding[1];
    s.h_out = (s.h + 2 * s.pad_h - s.kh) / s.stride_h + 1;
    s.w_out = (s.w + 2 * s.pad_w - s.kw) / s.stride_w + 1;
    return s;
}

// Input x; outputs y (F32) and indices (I64).
void max_pool2d_kernel(const OpArgs& args, Stream&) {
    const Tensor& x = args.inputs[0];
    const auto kernel =
        use_parallel ? cpu::max_pool2d_f32_parallel : cpu::max_pool2d_f32_sequential;
    kernel(data<float>(x), data<float>(args.outputs[0]), data<std::int64_t>(args.outputs[1]),
           pool2d_shape(x.shape(), args));
}

// Inputs grad_y and indices (both of the output's shape); the output has the input's shape. The
// indices hold the windows, so only the output size is needed.
void max_pool2d_backward_kernel(const OpArgs& args, Stream&) {
    const Tensor& grad_y = args.inputs[0];
    const Tensor& grad_x = args.outputs[0];
    cpu::Pool2dShape s;
    s.n = grad_x.size(0);
    s.c = grad_x.size(1);
    s.h = grad_x.size(2);
    s.w = grad_x.size(3);
    s.h_out = grad_y.size(2);
    s.w_out = grad_y.size(3);
    const auto kernel = use_parallel ? cpu::max_pool2d_backward_f32_parallel
                                     : cpu::max_pool2d_backward_f32_sequential;
    kernel(data<float>(grad_y), data<std::int64_t>(args.inputs[1]), data<float>(grad_x), s);
}

void avg_pool2d_kernel(const OpArgs& args, Stream&) {
    const Tensor& x = args.inputs[0];
    const auto kernel =
        use_parallel ? cpu::avg_pool2d_f32_parallel : cpu::avg_pool2d_f32_sequential;
    kernel(data<float>(x), data<float>(args.outputs[0]), pool2d_shape(x.shape(), args));
}

// Input grad_y; the output has the forward input's shape, from which the window sizes follow.
void avg_pool2d_backward_kernel(const OpArgs& args, Stream&) {
    const Tensor& grad_x = args.outputs[0];
    const auto kernel = use_parallel ? cpu::avg_pool2d_backward_f32_parallel
                                     : cpu::avg_pool2d_backward_f32_sequential;
    kernel(data<float>(args.inputs[0]), data<float>(grad_x), pool2d_shape(grad_x.shape(), args));
}

// ---- Data movement -------------------------------------------------------------------------

// Ops hand concat contiguous inputs, all of the output's shape except along args.axis.
void concat_kernel(const OpArgs& args, Stream&) {
    const Tensor& out = args.outputs[0];
    const int axis = args.axis;
    std::int64_t outer = 1;
    for (int d = 0; d < axis; ++d) {
        outer *= out.size(d);
    }
    std::int64_t inner = 1;
    for (int d = axis + 1; d < out.dim(); ++d) {
        inner *= out.size(d);
    }
    std::vector<const float*> inputs;
    std::vector<std::int64_t> widths;
    for (const Tensor& t : args.inputs) {
        inputs.push_back(data<float>(t));
        widths.push_back(t.size(axis) * inner);
    }
    cpu::concat_f32(inputs.data(), widths.data(), static_cast<std::int64_t>(inputs.size()),
                    data<float>(out), outer);
}

// Ops hand pad a contiguous input and args.padding as (before, after) per dimension, in order.
void pad_kernel(const OpArgs& args, Stream&) {
    const Tensor& x = args.inputs[0];
    const int ndim = x.dim();
    std::vector<std::int64_t> before(static_cast<std::size_t>(ndim));
    std::vector<std::int64_t> after(static_cast<std::size_t>(ndim));
    for (std::size_t d = 0; d < static_cast<std::size_t>(ndim); ++d) {
        before[d] = args.padding[2 * d];
        after[d] = args.padding[2 * d + 1];
    }

    cpu::pad_f32(data<float>(x), data<float>(args.outputs[0]), x.shape().data(), before.data(),
                 after.data(), ndim, args.alpha);
}

void gather_kernel(const OpArgs& args, Stream&) {
    const Tensor& x = args.inputs[0];
    const Tensor& indices = args.inputs[1];
    const Tensor& out = args.outputs[0];
    cpu::gather_f32(data<float>(x), data<std::int64_t>(indices), data<float>(out), x.shape().data(),
                    x.strides().data(), out.shape().data(), x.dim(), args.axis);
}

void index_select_kernel(const OpArgs& args, Stream&) {
    const Tensor& x = args.inputs[0];
    const Tensor& indices = args.inputs[1];
    const Tensor& out = args.outputs[0];
    cpu::index_select_f32(data<float>(x), data<std::int64_t>(indices), data<float>(out),
                          x.shape().data(), x.strides().data(), x.dim(), args.axis,
                          indices.numel());
}

// ---- Random generation and indexing --------------------------------------------------------

void uniform_kernel(const OpArgs& args, Stream&) {
    const Tensor& out = args.outputs[0];
    cpu::uniform_f32(data<float>(out), out.numel(), args.alpha, args.beta, args.seed, args.offset);
}

void normal_kernel(const OpArgs& args, Stream&) {
    const Tensor& out = args.outputs[0];
    cpu::normal_f32(data<float>(out), out.numel(), args.alpha, args.beta, args.seed, args.offset);
}

void bernoulli_kernel(const OpArgs& args, Stream&) {
    const Tensor& out = args.outputs[0];
    cpu::bernoulli_f32(data<float>(out), out.numel(), args.alpha, args.seed, args.offset);
}

void dropout_kernel(const OpArgs& args, Stream&) {
    const Tensor& out = args.outputs[0];
    cpu::dropout_f32(data<float>(args.inputs[0]), data<float>(out),
                     data<std::uint8_t>(args.outputs[1]), out.numel(), args.alpha, args.training,
                     args.seed, args.offset);
}

void dropout_backward_kernel(const OpArgs& args, Stream&) {
    const Tensor& out = args.outputs[0];
    cpu::dropout_backward_f32(data<float>(args.inputs[0]), data<std::uint8_t>(args.inputs[1]),
                              data<float>(out), out.numel(), args.alpha, args.training);
}

void one_hot_kernel(const OpArgs& args, Stream&) {
    const Tensor& out = args.outputs[0];
    cpu::one_hot_i64(data<std::int64_t>(args.inputs[0]), data<std::int64_t>(out),
                     args.inputs[0].numel(), out.size(-1));
}

void embedding_kernel(const OpArgs& args, Stream&) {
    const Tensor& weight = args.inputs[0];
    cpu::embedding_f32(data<float>(weight), data<std::int64_t>(args.inputs[1]),
                       data<float>(args.outputs[0]), args.inputs[1].numel(), weight.size(1));
}

void embedding_backward_kernel(const OpArgs& args, Stream&) {
    const Tensor& out = args.outputs[0];
    cpu::embedding_backward_f32(data<float>(args.inputs[0]), data<std::int64_t>(args.inputs[1]),
                                data<float>(out), args.inputs[1].numel(), out.size(0), out.size(1));
}

// ---- Softmax and losses ----------------------------------------------------------------------

// Softmax views its input as [outer, length, inner] around args.axis (already normalized by the op).
struct Lines {
    std::int64_t outer = 1, length = 1, inner = 1;
};

Lines lines_around(const Tensor& t, int axis) {
    Lines lines;
    for (int d = 0; d < t.dim(); ++d) {
        if (d < axis) {
            lines.outer *= t.size(d);
        } else if (d == axis) {
            lines.length = t.size(d);
        } else {
            lines.inner *= t.size(d);
        }
    }
    return lines;
}

template <void (*Kernel)(const float*, float*, std::int64_t, std::int64_t, std::int64_t)>
void softmax_kernel(const OpArgs& args, Stream&) {
    const Lines l = lines_around(args.inputs[0], args.axis);
    Kernel(data<float>(args.inputs[0]), data<float>(args.outputs[0]), l.outer, l.length, l.inner);
}

template <void (*Kernel)(const float*, const float*, float*, std::int64_t, std::int64_t,
                         std::int64_t)>
void softmax_backward_kernel(const OpArgs& args, Stream&) {
    const Lines l = lines_around(args.inputs[0], args.axis);
    Kernel(data<float>(args.inputs[0]), data<float>(args.inputs[1]), data<float>(args.outputs[0]),
           l.outer, l.length, l.inner);
}

// Inputs: logits [rows, classes], labels [rows] (I64), and for backward the upstream gradient.
void cross_entropy_kernel(const OpArgs& args, Stream&) {
    const Tensor& logits = args.inputs[0];
    cpu::cross_entropy_f32(data<float>(logits), data<std::int64_t>(args.inputs[1]),
                           data<float>(args.outputs[0]), logits.size(0), logits.size(1),
                           args.reduction, args.label_smoothing);
}

void cross_entropy_backward_kernel(const OpArgs& args, Stream&) {
    const Tensor& logits = args.inputs[0];
    cpu::cross_entropy_backward_f32(data<float>(logits), data<std::int64_t>(args.inputs[1]),
                                    data<float>(args.inputs[2]), data<float>(args.outputs[0]),
                                    logits.size(0), logits.size(1), args.reduction,
                                    args.label_smoothing);
}

void nll_loss_kernel(const OpArgs& args, Stream&) {
    const Tensor& input = args.inputs[0];
    cpu::nll_loss_f32(data<float>(input), data<std::int64_t>(args.inputs[1]),
                      data<float>(args.outputs[0]), input.size(0), input.size(1),
                      args.reduction);
}

template <void (*Kernel)(const float*, const float*, float*, std::int64_t, int, float)>
void parameterized_loss_kernel(const OpArgs& args, Stream&) {
    Kernel(data<float>(args.inputs[0]), data<float>(args.inputs[1]), data<float>(args.outputs[0]),
           args.inputs[0].numel(), args.reduction, args.alpha);
}

void kl_div_kernel(const OpArgs& args, Stream&) {
    cpu::kl_div_f32(data<float>(args.inputs[0]), data<float>(args.inputs[1]),
                    data<float>(args.outputs[0]), args.inputs[0].numel(), args.reduction,
                    args.log_target);
}

void accuracy_kernel(const OpArgs& args, Stream&) {
    const Tensor& matches = args.inputs[0];
    data<float>(args.outputs[0])[0] = cpu::accuracy_bool(data<std::uint8_t>(matches),
                                                        matches.numel());
}

// Inputs: x and target of the same shape.
template <void (*Kernel)(const float*, const float*, float*, std::int64_t, int)>
void loss_kernel(const OpArgs& args, Stream&) {
    Kernel(data<float>(args.inputs[0]), data<float>(args.inputs[1]), data<float>(args.outputs[0]),
           args.inputs[0].numel(), args.reduction);
}

// Inputs: x, target and the upstream gradient.
template <void (*Kernel)(const float*, const float*, const float*, float*, std::int64_t, int)>
void loss_backward_kernel(const OpArgs& args, Stream&) {
    Kernel(data<float>(args.inputs[0]), data<float>(args.inputs[1]), data<float>(args.inputs[2]),
           data<float>(args.outputs[0]), args.inputs[0].numel(), args.reduction);
}

// ---- Elementwise ---------------------------------------------------------------------------

// Ops hand elementwise kernels contiguous tensors of the output's shape, so n is its size.
template <void (*Kernel)(const float*, const float*, float*, std::int64_t)>
void binary_kernel(const OpArgs& args, Stream&) {
    const Tensor& out = args.outputs[0];
    Kernel(data<float>(args.inputs[0]), data<float>(args.inputs[1]), data<float>(out), out.numel());
}

template <typename T, void (*Kernel)(const T*, T*, std::int64_t)>
void typed_unary_kernel(const OpArgs& args, Stream&) {
    const Tensor& out = args.outputs[0];
    Kernel(data<T>(args.inputs[0]), data<T>(out), out.numel());
}

template <void (*Kernel)(const float*, float*, std::int64_t)>
void unary_kernel(const OpArgs& args, Stream& stream) {
    typed_unary_kernel<float, Kernel>(args, stream);
}

template <typename T, void (*Kernel)(const T*, const T*, T*, std::int64_t)>
void typed_binary_kernel(const OpArgs& args, Stream&) {
    const Tensor& out = args.outputs[0];
    Kernel(data<T>(args.inputs[0]), data<T>(args.inputs[1]), data<T>(out), out.numel());
}

template <void (*Kernel)(const float*, float*, std::int64_t, float)>
void parameterized_activation_kernel(const OpArgs& args, Stream&) {
    const Tensor& out = args.outputs[0];
    Kernel(data<float>(args.inputs[0]), data<float>(out), out.numel(), args.alpha);
}

template <void (*Kernel)(const float*, const float*, float*, std::int64_t)>
void backward_kernel(const OpArgs& args, Stream&) {
    const Tensor& out = args.outputs[0];
    Kernel(data<float>(args.inputs[0]), data<float>(args.inputs[1]), data<float>(out), out.numel());
}

void gelu_backward_kernel(const OpArgs& args, Stream&) {
    const Tensor& out = args.outputs[0];
    cpu::gelu_backward_f32(data<float>(args.inputs[0]), data<float>(args.inputs[1]),
                           data<float>(out), out.numel(), args.approximate);
}

// Inputs x and the upstream gradient; args.alpha is the slope or alpha (softplus: beta, with the
// threshold in args.beta), as in the forward kernels.
void leaky_relu_backward_kernel(const OpArgs& args, Stream&) {
    const Tensor& out = args.outputs[0];
    cpu::leaky_relu_backward_f32(data<float>(args.inputs[0]), data<float>(args.inputs[1]),
                                 data<float>(out), out.numel(), args.alpha);
}

void elu_backward_kernel(const OpArgs& args, Stream&) {
    const Tensor& out = args.outputs[0];
    cpu::elu_backward_f32(data<float>(args.inputs[0]), data<float>(args.inputs[1]),
                          data<float>(out), out.numel(), args.alpha);
}

void softplus_backward_kernel(const OpArgs& args, Stream&) {
    const Tensor& out = args.outputs[0];
    cpu::softplus_backward_f32(data<float>(args.inputs[0]), data<float>(args.inputs[1]),
                               data<float>(out), out.numel(), args.alpha, args.beta);
}

template <typename Input, void (*Kernel)(const Input*, std::uint8_t*, std::int64_t)>
void predicate_kernel(const OpArgs& args, Stream&) {
    const Tensor& out = args.outputs[0];
    Kernel(data<Input>(args.inputs[0]), data<std::uint8_t>(out), out.numel());
}

template <typename Input, void (*Kernel)(const Input*, const Input*, std::uint8_t*, std::int64_t)>
void mask_binary_kernel(const OpArgs& args, Stream&) {
    const Tensor& out = args.outputs[0];
    Kernel(data<Input>(args.inputs[0]), data<Input>(args.inputs[1]), data<std::uint8_t>(out),
           out.numel());
}

void hardtanh_kernel(const OpArgs& args, Stream&) {
    const Tensor& out = args.outputs[0];
    cpu::hardtanh_f32(data<float>(args.inputs[0]), data<float>(out), out.numel(), args.alpha,
                      args.beta);
}

void prelu_kernel(const OpArgs& args, Stream&) {
    const Tensor& x = args.inputs[0];
    const Tensor& weight = args.inputs[1];
    const std::int64_t channels = weight.numel();
    const std::int64_t inner = channels > 1 && x.numel() > 0
                                   ? x.numel() / x.size(0) / channels
                                   : 1;
    cpu::prelu_f32(data<float>(x), data<float>(weight), data<float>(args.outputs[0]), x.numel(),
                   channels, inner);
}

void add_n_kernel(const OpArgs& args, Stream&) {
    std::vector<const float*> inputs;
    inputs.reserve(args.inputs.size());
    for (const Tensor& input : args.inputs) {
        inputs.push_back(data<float>(input));
    }
    const Tensor& out = args.outputs[0];
    cpu::add_n_f32(inputs.data(), inputs.size(), data<float>(out), out.numel());
}

void bucketize_kernel(const OpArgs& args, Stream&) {
    const Tensor& values = args.inputs[0];
    const Tensor& boundaries = args.inputs[1];
    cpu::bucketize_f32(data<float>(values), data<float>(boundaries),
                       data<std::int64_t>(args.outputs[0]), values.numel(), boundaries.size(0),
                       args.right);
}

void searchsorted_kernel(const OpArgs& args, Stream&) {
    const Tensor& values = args.inputs[0];
    const Tensor& boundaries = args.inputs[1];
    const std::int64_t width = boundaries.dim() == 1 ? 0 : values.size(-1);
    cpu::searchsorted_f32(data<float>(values), data<float>(boundaries),
                          data<std::int64_t>(args.outputs[0]), values.numel(),
                          boundaries.size(-1), width, args.right);
}

void where_kernel(const OpArgs& args, Stream&) {
    const Tensor& out = args.outputs[0];
    // Value inputs come first so the existing dispatcher selects their F32 kernel key.
    cpu::where_f32(data<std::uint8_t>(args.inputs[2]), data<float>(args.inputs[0]),
                   data<float>(args.inputs[1]), data<float>(out), out.numel());
}

void* cast_data(const Tensor& tensor) {
    switch (tensor.dtype()) {
    case DType::F32:
        return data<float>(tensor);
    case DType::I32:
        return data<std::int32_t>(tensor);
    case DType::F16:
    case DType::BF16:
        return data<std::uint16_t>(tensor);
    default:
        throw NotImplemented("cast: unsupported dtype");
    }
}

void cast_kernel(const OpArgs& args, Stream&) {
    const Tensor& x = args.inputs[0];
    const Tensor& out = args.outputs[0];
    cpu::cast_buffer(cast_data(x), x.dtype(), cast_data(out), out.dtype(), out.numel());
}

void leaky_relu_kernel(const OpArgs& args, Stream&) {
    const Tensor& x = args.inputs[0];
    const Tensor& out = args.outputs[0];
    cpu::leaky_relu_f32(data<float>(x), data<float>(out), out.numel(), args.alpha);
}

void gelu_kernel(const OpArgs& args, Stream&) {
    const Tensor& out = args.outputs[0];
    cpu::gelu_f32(data<float>(args.inputs[0]), data<float>(out), out.numel(), args.approximate);
}

void elu_kernel(const OpArgs& args, Stream&) {
    const Tensor& out = args.outputs[0];
    cpu::elu_f32(data<float>(args.inputs[0]), data<float>(out), out.numel(), args.alpha);
}

void softplus_kernel(const OpArgs& args, Stream&) {
    const Tensor& out = args.outputs[0];
    cpu::softplus_f32(data<float>(args.inputs[0]), data<float>(out), out.numel(), args.alpha,
                      args.beta);
}

void axpy_kernel(const OpArgs& args, Stream&) {
    const Tensor& out = args.outputs[0];
    cpu::axpy_f32(args.alpha, data<float>(args.inputs[0]), data<float>(args.inputs[1]),
                  data<float>(out), out.numel());
}

void clamp_kernel(const OpArgs& args, Stream&) {
    const Tensor& out = args.outputs[0];
    cpu::clamp_f32(data<float>(args.inputs[0]), data<float>(out), out.numel(), args.alpha,
                   args.beta);
}

// Optimizers update their tensors in place: outputs are the tensors that change (parameter, then
// the state), inputs hold the gradient.
void sgd_kernel(const OpArgs& args, Stream&) {
    const Tensor& p = args.outputs[0];
    float* velocity = args.outputs.size() > 1 ? data<float>(args.outputs[1]) : nullptr;
    cpu::sgd_f32(data<float>(p), data<float>(args.inputs[0]), velocity, p.numel(), args.alpha,
                 args.momentum, args.weight_decay);
}

template <bool Decoupled> void adam_kernel(const OpArgs& args, Stream&) {
    const Tensor& p = args.outputs[0];
    cpu::adam_f32(data<float>(p), data<float>(args.inputs[0]), data<float>(args.outputs[1]),
                  data<float>(args.outputs[2]), p.numel(), args.alpha, args.beta1, args.beta2,
                  args.epsilon, args.weight_decay, args.step, Decoupled);
}

// Layer and RMS norm: inputs hold x, then the scale (and bias); axis is how many trailing
// dimensions are normalized, so the line width is the scale's element count.
void layer_norm_kernel(const OpArgs& args, Stream&) {
    const Tensor& x = args.inputs[0];
    const std::int64_t width = args.inputs[1].numel();
    cpu::layer_norm_f32(data<float>(x), data<float>(args.inputs[1]), data<float>(args.inputs[2]),
                        data<float>(args.outputs[0]), width == 0 ? 0 : x.numel() / width, width,
                        args.epsilon);
}

void layer_norm_backward_kernel(const OpArgs& args, Stream&) {
    const Tensor& x = args.inputs[0];
    const std::int64_t width = args.inputs[2].numel();
    cpu::layer_norm_backward_f32(data<float>(x), data<float>(args.inputs[1]),
                                 data<float>(args.inputs[2]), data<float>(args.outputs[0]),
                                 data<float>(args.outputs[1]), data<float>(args.outputs[2]),
                                 x.numel() / width, width, args.epsilon);
}

void rms_norm_kernel(const OpArgs& args, Stream&) {
    const Tensor& x = args.inputs[0];
    const std::int64_t width = args.inputs[1].numel();
    cpu::rms_norm_f32(data<float>(x), data<float>(args.inputs[1]), data<float>(args.outputs[0]),
                      x.numel() / width, width, args.epsilon);
}

void rms_norm_backward_kernel(const OpArgs& args, Stream&) {
    const Tensor& x = args.inputs[0];
    const std::int64_t width = args.inputs[2].numel();
    cpu::rms_norm_backward_f32(data<float>(x), data<float>(args.inputs[1]),
                               data<float>(args.inputs[2]), data<float>(args.outputs[0]),
                               data<float>(args.outputs[1]), x.numel() / width, width,
                               args.epsilon);
}

// Batch norm sees x as [n, c, spatial]. Inputs: x, scale, bias; outputs: y, running mean, running
// variance (the last two are updated in place in training mode).
void batch_norm_kernel(const OpArgs& args, Stream&) {
    const Tensor& x = args.inputs[0];
    const std::int64_t c = x.size(1);
    const std::int64_t spatial = x.numel() / (x.size(0) * c);
    cpu::batch_norm_f32(data<float>(x), data<float>(args.inputs[1]), data<float>(args.inputs[2]),
                        data<float>(args.outputs[1]), data<float>(args.outputs[2]),
                        data<float>(args.outputs[0]), x.size(0), c, spatial, args.training,
                        args.momentum, args.epsilon);
}

// Inputs: x, dy, scale, running mean, running variance; outputs: dx, dscale, dbias.
void batch_norm_backward_kernel(const OpArgs& args, Stream&) {
    const Tensor& x = args.inputs[0];
    const std::int64_t c = x.size(1);
    const std::int64_t spatial = x.numel() / (x.size(0) * c);
    cpu::batch_norm_backward_f32(data<float>(x), data<float>(args.inputs[1]),
                                 data<float>(args.inputs[2]), data<float>(args.inputs[3]),
                                 data<float>(args.inputs[4]), data<float>(args.outputs[0]),
                                 data<float>(args.outputs[1]), data<float>(args.outputs[2]),
                                 x.size(0), c, spatial, args.training, args.epsilon);
}

// Ops hand bias_add a contiguous [batch, features] matrix and a contiguous [features] bias.
void bias_add_kernel(const OpArgs& args, Stream&) {
    const Tensor& out = args.outputs[0];
    cpu::bias_add_f32(data<float>(args.inputs[0]), data<float>(args.inputs[1]), data<float>(out),
                      out.numel(), out.size(1));
}

// ---- Reductions ----------------------------------------------------------------------------

template <float (*Kernel)(const float*, std::int64_t)>
void reduce_kernel(const OpArgs& args, Stream&) {
    const Tensor& x = args.inputs[0];
    *data<float>(args.outputs[0]) = Kernel(data<float>(x), x.numel());
}

void max_kernel(const OpArgs& args, Stream&) {
    const Tensor& x = args.inputs[0];
    *data<float>(args.outputs[0]) = use_parallel
                                        ? cpu::max_f32_parallel(data<float>(x), x.numel())
                                        : cpu::max_f32_sequential(data<float>(x), x.numel());
}

void min_kernel(const OpArgs& args, Stream&) {
    const Tensor& x = args.inputs[0];
    *data<float>(args.outputs[0]) = use_parallel
                                        ? cpu::min_f32_parallel(data<float>(x), x.numel())
                                        : cpu::min_f32_sequential(data<float>(x), x.numel());
}

template <void (*Kernel)(const float*, float*, const std::int64_t*, std::int64_t, std::int64_t)>
void axis_reduce_kernel(const OpArgs& args, Stream&) {
    const Tensor& x = args.inputs[0];
    if (args.outputs[0].numel() == 0) {
        return;
    }
    Kernel(data<float>(x), data<float>(args.outputs[0]), x.shape().data(), x.dim(), args.axis);
}

void argmax_kernel(const OpArgs& args, Stream&) {
    const Tensor& x = args.inputs[0];
    const std::int64_t width = x.size(x.dim() - 1);
    cpu::argmax_f32(data<float>(x), data<std::int64_t>(args.outputs[0]), x.numel() / width, width);
}

void argmin_kernel(const OpArgs& args, Stream&) {
    const Tensor& x = args.inputs[0];
    const std::int64_t width = x.size(x.dim() - 1);
    const auto kernel = use_parallel ? cpu::argmin_f32_parallel : cpu::argmin_f32_sequential;
    kernel(data<float>(x), data<std::int64_t>(args.outputs[0]), x.numel() / width, width);
}

// Ops hand var and std a contiguous x, args.axis (normalized) and args.correction.
template <void (*Kernel)(const float*, float*, const std::int64_t*, std::int64_t, std::int64_t,
                         std::int64_t)>
void moment_kernel(const OpArgs& args, Stream&) {
    const Tensor& x = args.inputs[0];
    if (args.outputs[0].numel() == 0) {
        return;
    }
    Kernel(data<float>(x), data<float>(args.outputs[0]), x.shape().data(), x.dim(), args.axis,
           args.correction);
}

// Inputs x and the output gradient (contiguous); the output has x's shape.
template <void (*Kernel)(const float*, const float*, float*, const std::int64_t*, std::int64_t,
                         std::int64_t, std::int64_t)>
void moment_backward_kernel(const OpArgs& args, Stream&) {
    const Tensor& x = args.inputs[0];
    Kernel(data<float>(x), data<float>(args.inputs[1]), data<float>(args.outputs[0]),
           x.shape().data(), x.dim(), args.axis, args.correction);
}

// ---- Shape, indexing and scatter (2026-11-20 plan) ----------------------------------------
// Each of these kernels has a sequential and a parallel version; the build picks one, like conv2d.

template <typename Fn> Fn pick(Fn sequential, Fn parallel) {
    return use_parallel ? parallel : sequential;
}

// Ops hand sum_to_shape a contiguous input and an output viewed with the input's rank.
void sum_to_shape_kernel(const OpArgs& args, Stream&) {
    const Tensor& x = args.inputs[0];
    const Tensor& out = args.outputs[0];
    pick(cpu::sum_to_shape_f32_sequential, cpu::sum_to_shape_f32_parallel)(
        data<float>(x), data<float>(out), x.shape().data(), out.shape().data(), x.dim());
}

// flip, roll, repeat and reflect/replicate pad: x and out are viewed by the op as
// [mapped dimensions..., inner] and the second input holds the maps of the mapped dimensions one
// after another (out.size(d) entries for dimension d).
void remap_kernel(const OpArgs& args, Stream&) {
    const Tensor& x = args.inputs[0];
    const Tensor& out = args.outputs[0];
    const int ndim = x.dim() - 1;
    std::vector<const std::int64_t*> maps(static_cast<std::size_t>(ndim));
    const std::int64_t* next = data<std::int64_t>(args.inputs[1]);
    for (int d = 0; d < ndim; ++d) {
        maps[static_cast<std::size_t>(d)] = next;
        next += out.size(d);
    }
    cpu::Remap remap;
    remap.ndim = ndim;
    remap.in_shape = x.shape().data();
    remap.out_shape = out.shape().data();
    remap.maps = maps.data();
    remap.inner = x.size(ndim);
    pick(cpu::remap_f32_sequential, cpu::remap_f32_parallel)(data<float>(x), data<float>(out),
                                                             remap);
}

template <bool Upper> void triangle_kernel(const OpArgs& args, Stream&) {
    const Tensor& x = args.inputs[0];
    const std::int64_t rows = x.size(-2);
    const std::int64_t cols = x.size(-1);
    const std::int64_t batch = rows * cols == 0 ? 0 : x.numel() / (rows * cols);
    pick(cpu::triangle_f32_sequential, cpu::triangle_f32_parallel)(
        data<float>(x), data<float>(args.outputs[0]), batch, rows, cols, args.diagonal, Upper);
}

// Inputs x and src (contiguous), or src alone for an output that starts as zeros (the gradient of
// a view); src goes into the view of the output at args.view_offset with args.view_strides.
void scatter_view_kernel(const OpArgs& args, Stream&) {
    const Tensor& src = args.inputs.back();
    const Tensor& out = args.outputs[0];
    const float* x = args.inputs.size() > 1 ? data<float>(args.inputs[0]) : nullptr;
    pick(cpu::scatter_view_f32_sequential, cpu::scatter_view_f32_parallel)(
        x, data<float>(src), data<float>(out), out.numel(), args.view_offset, src.shape().data(),
        args.view_strides.data(), src.dim());
}

void arange_kernel(const OpArgs& args, Stream&) {
    const Tensor& out = args.outputs[0];
    if (out.dtype() == DType::I64) {
        pick(cpu::arange_i64_sequential, cpu::arange_i64_parallel)(
            data<std::int64_t>(out), out.numel(), static_cast<std::int64_t>(args.range_start),
            static_cast<std::int64_t>(args.range_step));
    } else {
        pick(cpu::arange_f32_sequential, cpu::arange_f32_parallel)(
            data<float>(out), out.numel(), args.range_start, args.range_step);
    }
}

// Inputs: the gradient [outer, count, inner] and the 1-D indices; the output is x-shaped.
void index_select_backward_kernel(const OpArgs& args, Stream&) {
    const Tensor& out = args.outputs[0];
    const Lines l = lines_around(out, args.axis);
    pick(cpu::index_add_f32_sequential, cpu::index_add_f32_parallel)(
        data<float>(args.inputs[0]), data<std::int64_t>(args.inputs[1]), data<float>(out), l.outer,
        l.length, args.inputs[1].numel(), l.inner);
}

// gather backward: inputs gradient (the index's shape) and index; the output is x-shaped zeros
// with the gradient added at the gathered positions.
void gather_backward_kernel(const OpArgs& args, Stream&) {
    const Tensor& index = args.inputs[1];
    const Tensor& out = args.outputs[0];
    cpu::ScatterShape s;
    s.ndim = out.dim();
    s.axis = args.axis;
    s.index_shape = index.shape().data();
    s.out_shape = out.shape().data();
    s.src_shape = index.shape().data();
    pick(cpu::scatter_f32_sequential,
         cpu::scatter_f32_parallel)(nullptr, data<std::int64_t>(index), data<float>(args.inputs[0]),
                                    data<float>(out), s, cpu::ScatterReduce::Sum, true);
}

// Inputs x, index and src (contiguous); args.reduction is a cpu::ScatterReduce.
void scatter_kernel(const OpArgs& args, Stream&) {
    const Tensor& index = args.inputs[1];
    const Tensor& src = args.inputs[2];
    const Tensor& out = args.outputs[0];
    cpu::ScatterShape s;
    s.ndim = out.dim();
    s.axis = args.axis;
    s.index_shape = index.shape().data();
    s.out_shape = out.shape().data();
    s.src_shape = src.shape().data();
    pick(cpu::scatter_f32_sequential, cpu::scatter_f32_parallel)(
        data<float>(args.inputs[0]), data<std::int64_t>(index), data<float>(src), data<float>(out),
        s, static_cast<cpu::ScatterReduce>(args.reduction), args.include_self);
}

// Inputs: x viewed as [rows, inner], the target row of each value row, values [count, inner].
void index_put_kernel(const OpArgs& args, Stream&) {
    const Tensor& x = args.inputs[0];
    const Tensor& rows_of = args.inputs[1];
    pick(cpu::index_put_f32_sequential, cpu::index_put_f32_parallel)(
        data<float>(x), data<std::int64_t>(rows_of), data<float>(args.inputs[2]),
        data<float>(args.outputs[0]), x.size(0), rows_of.numel(), x.size(1), args.accumulate);
}

// Registered for Bool masks and for float32 (nonzero's selection); the output is the I64 block
// offsets (see cpu::count_selected_*).
void count_selected_kernel(const OpArgs& args, Stream&) {
    const Tensor& mask = args.inputs[0];
    std::int64_t* offsets = data<std::int64_t>(args.outputs[0]);
    if (mask.dtype() == DType::F32) {
        pick(cpu::count_selected_f32_sequential,
             cpu::count_selected_f32_parallel)(data<float>(mask), mask.numel(), offsets);
    } else {
        pick(cpu::count_selected_u8_sequential,
             cpu::count_selected_u8_parallel)(data<std::uint8_t>(mask), mask.numel(), offsets);
    }
}

// Inputs x, mask (same shape) and the block offsets.
void masked_select_kernel(const OpArgs& args, Stream&) {
    const Tensor& x = args.inputs[0];
    pick(cpu::masked_select_f32_sequential, cpu::masked_select_f32_parallel)(
        data<float>(x), data<std::uint8_t>(args.inputs[1]), data<std::int64_t>(args.inputs[2]),
        data<float>(args.outputs[0]), x.numel());
}

// Inputs x, mask (same shape), source and the block offsets.
void masked_scatter_kernel(const OpArgs& args, Stream&) {
    const Tensor& x = args.inputs[0];
    pick(cpu::masked_scatter_f32_sequential, cpu::masked_scatter_f32_parallel)(
        data<float>(x), data<std::uint8_t>(args.inputs[1]), data<float>(args.inputs[2]),
        data<std::int64_t>(args.inputs[3]), data<float>(args.outputs[0]), x.numel());
}

// Inputs x (Bool or float32) and its block offsets; the output is [count, x.dim()] I64.
void nonzero_kernel(const OpArgs& args, Stream&) {
    const Tensor& x = args.inputs[0];
    const std::int64_t* offsets = data<std::int64_t>(args.inputs[1]);
    std::int64_t* out = data<std::int64_t>(args.outputs[0]);
    if (x.dtype() == DType::F32) {
        pick(cpu::nonzero_f32_sequential,
             cpu::nonzero_f32_parallel)(data<float>(x), x.shape().data(), x.dim(), offsets, out);
    } else {
        pick(cpu::nonzero_u8_sequential, cpu::nonzero_u8_parallel)(
            data<std::uint8_t>(x), x.shape().data(), x.dim(), offsets, out);
    }
}

void hardmax_kernel(const OpArgs& args, Stream&) {
    const Tensor& x = args.inputs[0];
    const Lines l = lines_around(x, args.axis);
    pick(cpu::hardmax_f32_sequential, cpu::hardmax_f32_parallel)(
        data<float>(x), data<float>(args.outputs[0]), l.outer, l.length, l.inner);
}

void randperm_kernel(const OpArgs& args, Stream&) {
    const Tensor& out = args.outputs[0];
    pick(cpu::randperm_i64_sequential, cpu::randperm_i64_parallel)(data<std::int64_t>(out),
                                                                   out.numel(), args.seed);
}

// Output: a float32 scalar, the p-norm of the input (p = args.norm_type).
void gradient_norm_kernel(const OpArgs& args, Stream&) {
    const Tensor& g = args.inputs[0];
    *data<float>(args.outputs[0]) =
        pick(cpu::gradient_norm_f32_sequential,
             cpu::gradient_norm_f32_parallel)(data<float>(g), g.numel(), args.norm_type);
}

void gradient_scale_kernel(const OpArgs& args, Stream&) {
    const Tensor& g = args.inputs[0];
    pick(cpu::gradient_scale_f32_sequential, cpu::gradient_scale_f32_parallel)(
        data<float>(g), data<float>(args.outputs[0]), g.numel(), args.alpha);
}

// Group norm sees x as [n, c, s]. Optional weight and bias come as the second and third inputs
// when the op has them; an empty (0-element) tensor stands for "none".
const float* optional_data(const OpArgs& args, std::size_t i) {
    return args.inputs.size() > i && args.inputs[i].numel() > 0 ? data<float>(args.inputs[i])
                                                                : nullptr;
}

void group_norm_kernel(const OpArgs& args, Stream&) {
    const Tensor& x = args.inputs[0];
    const std::int64_t n = x.size(0);
    const std::int64_t c = x.size(1);
    const std::int64_t s = n * c == 0 ? 0 : x.numel() / (n * c);
    pick(cpu::group_norm_f32_sequential, cpu::group_norm_f32_parallel)(
        data<float>(x), optional_data(args, 1), optional_data(args, 2),
        data<float>(args.outputs[0]), n, c, s, args.groups, args.epsilon);
}

// Inputs x, the output gradient and the (optional) weight; outputs dx, dw and db (each of dw and
// db may be empty when not wanted).
void group_norm_backward_kernel(const OpArgs& args, Stream&) {
    const Tensor& x = args.inputs[0];
    const std::int64_t n = x.size(0);
    const std::int64_t c = x.size(1);
    const std::int64_t s = n * c == 0 ? 0 : x.numel() / (n * c);
    auto output = [&](std::size_t i) {
        return args.outputs[i].numel() > 0 ? data<float>(args.outputs[i]) : nullptr;
    };
    pick(cpu::group_norm_backward_f32_sequential, cpu::group_norm_backward_f32_parallel)(
        data<float>(x), data<float>(args.inputs[1]), optional_data(args, 2),
        data<float>(args.outputs[0]), output(1), output(2), n, c, s, args.groups, args.epsilon);
}

// ---- Shape, indexing and scatter (2026-12-01 plan) ----------------------------------------

// gather_nd: x viewed by the op as [rows, inner], the row number of each index tuple, and the
// output [count, inner].
void gather_nd_kernel(const OpArgs& args, Stream&) {
    const Tensor& x = args.inputs[0];
    const Tensor& rows_of = args.inputs[1];
    pick(cpu::gather_rows_f32_sequential,
         cpu::gather_rows_f32_parallel)(data<float>(x), data<std::int64_t>(rows_of),
                                        data<float>(args.outputs[0]), rows_of.numel(), x.size(1));
}

// as_strided backward: the gradient of the view (contiguous, the view's shape) added into a zeroed
// output of n elements at args.view_offset with args.view_strides.
void as_strided_backward_kernel(const OpArgs& args, Stream&) {
    const Tensor& g = args.inputs[0];
    const Tensor& out = args.outputs[0];
    pick(cpu::strided_add_f32_sequential, cpu::strided_add_f32_parallel)(
        data<float>(g), data<float>(out), out.numel(), args.view_offset, g.shape().data(),
        args.view_strides.data(), g.dim());
}

// The first byte of a tensor of any dtype (data<T> scales the offset by sizeof(T)).
std::byte* first_byte(const Tensor& t) {
    return static_cast<std::byte*>(TensorAccess::buffer(t).native()) +
           static_cast<std::size_t>(t.offset()) * t.itemsize();
}

// bitcast: contiguous input and output of the same byte size; registered for every dtype.
void bitcast_kernel(const OpArgs& args, Stream&) {
    const Tensor& x = args.inputs[0];
    pick(cpu::copy_bytes_sequential, cpu::copy_bytes_parallel)(
        first_byte(x), first_byte(args.outputs[0]), static_cast<std::int64_t>(x.nbytes()));
}

// depth_to_space: x [n, c * b * b, h, w] and out [n, c, h * b, w * b]; args.block_shape = {b}.
void depth_to_space_kernel(const OpArgs& args, Stream&) {
    const Tensor& x = args.inputs[0];
    const Tensor& out = args.outputs[0];
    pick(cpu::depth_to_space_f32_sequential,
         cpu::depth_to_space_f32_parallel)(data<float>(x), data<float>(out), x.size(0), out.size(1),
                                           x.size(2), x.size(3), args.block_shape[0], args.crd);
}

// space_to_depth: x [n, c, h * b, w * b] and out [n, c * b * b, h, w].
void space_to_depth_kernel(const OpArgs& args, Stream&) {
    const Tensor& x = args.inputs[0];
    const Tensor& out = args.outputs[0];
    pick(cpu::space_to_depth_f32_sequential,
         cpu::space_to_depth_f32_parallel)(data<float>(x), data<float>(out), x.size(0), x.size(1),
                                           out.size(2), out.size(3), args.block_shape[0], args.crd);
}

// space_to_batch / batch_to_space: the op views the unblocked tensor as
// [batch, middle, space..., inner] and the blocked one as [blocks * batch, middle, blocked...,
// inner]; args.block_shape has the m block sizes and args.padding the (before, after) pairs.
template <bool ToBatch> void space_batch_kernel(const OpArgs& args, Stream&) {
    const Tensor& x = args.inputs[0];
    const Tensor& out = args.outputs[0];
    const Tensor& unblocked = ToBatch ? x : out;
    const Tensor& blocked = ToBatch ? out : x;
    const int m = static_cast<int>(args.block_shape.size());
    std::vector<std::int64_t> before(static_cast<std::size_t>(m));
    for (std::size_t d = 0; d < before.size(); ++d) {
        before[d] = args.padding[2 * d];
    }
    cpu::SpaceBatch g;
    g.m = m;
    g.batch = unblocked.size(0);
    g.middle = unblocked.size(1);
    g.inner = unblocked.size(-1);
    g.space = unblocked.shape().data() + 2;
    g.blocked = blocked.shape().data() + 2;
    g.block = args.block_shape.data();
    g.before = before.data();
    if (ToBatch) {
        pick(cpu::space_to_batch_f32_sequential,
             cpu::space_to_batch_f32_parallel)(data<float>(x), data<float>(out), g);
    } else {
        pick(cpu::batch_to_space_f32_sequential,
             cpu::batch_to_space_f32_parallel)(data<float>(x), data<float>(out), g);
    }
}

// reverse_sequence: x viewed as [outer, a, middle, b, inner] with the lengths as the second input;
// args.axis is 1 when a is the sequence axis and 3 when b is.
void reverse_sequence_kernel(const OpArgs& args, Stream&) {
    const Tensor& x = args.inputs[0];
    pick(cpu::reverse_sequence_f32_sequential, cpu::reverse_sequence_f32_parallel)(
        data<float>(x), data<std::int64_t>(args.inputs[1]), data<float>(args.outputs[0]), x.size(0),
        x.size(1), x.size(2), x.size(3), x.size(4), args.axis == 1);
}

// unique, first pass: the sorted values in, the I64 block offsets of the run starts out.
void count_unique_kernel(const OpArgs& args, Stream&) {
    const Tensor& sorted = args.inputs[0];
    pick(cpu::count_unique_f32_sequential, cpu::count_unique_f32_parallel)(
        data<float>(sorted), sorted.numel(), data<std::int64_t>(args.outputs[0]));
}

// unique, second pass: inputs the sorted values, their input positions and the block offsets;
// outputs the unique values, the inverse indices and the counts.
void unique_kernel(const OpArgs& args, Stream&) {
    const Tensor& sorted = args.inputs[0];
    pick(cpu::unique_f32_sequential, cpu::unique_f32_parallel)(
        data<float>(sorted), data<std::int64_t>(args.inputs[1]), data<std::int64_t>(args.inputs[2]),
        sorted.numel(), data<float>(args.outputs[0]), data<std::int64_t>(args.outputs[1]),
        data<std::int64_t>(args.outputs[2]));
}

class CpuBackend final : public Backend {
  public:
    DeviceType type() const override { return DeviceType::CPU; }

    int device_count() const override { return 1; }

    DeviceInfo info(int) const override {
        return {"CPU (" + std::to_string(cpu::max_threads()) + " threads)", 0};
    }

    std::shared_ptr<Buffer> allocate(int, std::size_t bytes) override {
        return std::make_shared<CpuBuffer>(bytes);
    }

    MemoryStats memory_stats(int) const override {
        return cpu_memory().snapshot(cpu::buffer_cache_stats().cached_bytes);
    }

    void reset_memory_stats(int) override { cpu_memory().reset(); }

    Stream& stream(int) override { return stream_; }

    void register_kernels(Dispatcher& dispatcher) override {
        using namespace cpu;
        auto add = [&dispatcher](OpId op, KernelFn kernel) {
            dispatcher.register_kernel({op, DeviceType::CPU, DType::F32}, kernel);
        };

        add(OpId::Dot, dot_kernel);
        add(OpId::Scal, scal_kernel);
        add(OpId::Asum, asum_kernel);
        add(OpId::Nrm2, nrm2_kernel);
        add(OpId::Copy, copy_kernel);
        add(OpId::Matvec, matvec_kernel);
        add(OpId::Gemv, gemv_kernel);
        add(OpId::Matmul, matmul_kernel);
        dispatcher.register_tunable({OpId::Matmul, DeviceType::CPU, DType::F32}, matmul_tunable());

        add(OpId::Add, binary_kernel<add_f32>);
        add(OpId::Sub, binary_kernel<sub_f32>);
        add(OpId::Mul, binary_kernel<mul_f32>);
        add(OpId::Div, binary_kernel<div_f32>);
        add(OpId::Pow, binary_kernel<pow_f32>);
        add(OpId::Minimum, binary_kernel<minimum_f32>);
        add(OpId::Maximum, binary_kernel<maximum_f32>);
        add(OpId::Eq, mask_binary_kernel<float, eq_f32>);
        add(OpId::Ne, mask_binary_kernel<float, ne_f32>);
        add(OpId::Lt, mask_binary_kernel<float, lt_f32>);
        add(OpId::Le, mask_binary_kernel<float, le_f32>);
        add(OpId::Gt, mask_binary_kernel<float, gt_f32>);
        add(OpId::Ge, mask_binary_kernel<float, ge_f32>);
        add(OpId::Where, where_kernel);
        for (DType type : {DType::F32, DType::I32, DType::F16, DType::BF16}) {
            dispatcher.register_kernel({OpId::Cast, DeviceType::CPU, type}, cast_kernel);
        }
        add(OpId::Axpy, axpy_kernel);
        add(OpId::BiasAdd, bias_add_kernel);
        add(OpId::Neg, unary_kernel<neg_f32>);
        add(OpId::Abs, unary_kernel<abs_f32>);
        add(OpId::Square, unary_kernel<square_f32>);
        add(OpId::Relu, unary_kernel<relu_f32>);
        add(OpId::LeakyRelu, leaky_relu_kernel);
        add(OpId::Gelu, gelu_kernel);
        add(OpId::Silu, unary_kernel<silu_f32>);
        add(OpId::Elu, elu_kernel);
        add(OpId::Softplus, softplus_kernel);
        add(OpId::ReluBackward, backward_kernel<relu_backward_f32>);
        add(OpId::SigmoidBackward, backward_kernel<sigmoid_backward_f32>);
        add(OpId::TanhBackward, backward_kernel<tanh_backward_f32>);
        add(OpId::GeluBackward, gelu_backward_kernel);
        add(OpId::SiluBackward, backward_kernel<silu_backward_f32>);
        add(OpId::LeakyReluBackward, leaky_relu_backward_kernel);
        add(OpId::EluBackward, elu_backward_kernel);
        add(OpId::SoftplusBackward, softplus_backward_kernel);
        add(OpId::Sqrt, unary_kernel<sqrt_f32>);
        add(OpId::Exp, unary_kernel<exp_f32>);
        add(OpId::Sigmoid, unary_kernel<sigmoid_f32>);
        add(OpId::Log, unary_kernel<log_f32>);
        add(OpId::Rsqrt, unary_kernel<rsqrt_f32>);
        add(OpId::Tanh, unary_kernel<tanh_f32>);
        add(OpId::Sin, unary_kernel<sin_f32>);
        add(OpId::Cos, unary_kernel<cos_f32>);
        add(OpId::Reciprocal, unary_kernel<reciprocal_f32>);
        add(OpId::Clamp, clamp_kernel);
        add(OpId::Erf, unary_kernel<erf_f32>);
        add(OpId::Floor, unary_kernel<floor_f32>);
        add(OpId::Ceil, unary_kernel<ceil_f32>);
        add(OpId::Round, unary_kernel<round_f32>);
        add(OpId::Trunc, unary_kernel<trunc_f32>);
        add(OpId::Sign, unary_kernel<sign_f32>);
        add(OpId::Log1p, unary_kernel<log1p_f32>);
        add(OpId::Expm1, unary_kernel<expm1_f32>);
        add(OpId::Log2, unary_kernel<log2_f32>);
        add(OpId::Log10, unary_kernel<log10_f32>);
        add(OpId::Tan, unary_kernel<tan_f32>);
        add(OpId::Sinh, unary_kernel<sinh_f32>);
        add(OpId::Cosh, unary_kernel<cosh_f32>);
        add(OpId::Asin, unary_kernel<asin_f32>);
        add(OpId::Acos, unary_kernel<acos_f32>);
        add(OpId::Atan, unary_kernel<atan_f32>);
        add(OpId::Asinh, unary_kernel<asinh_f32>);
        add(OpId::Acosh, unary_kernel<acosh_f32>);
        add(OpId::Atanh, unary_kernel<atanh_f32>);
        add(OpId::Hardswish, unary_kernel<hardswish_f32>);
        add(OpId::Hardsigmoid, unary_kernel<hardsigmoid_f32>);
        add(OpId::Relu6, unary_kernel<relu6_f32>);
        add(OpId::SquaredRelu, unary_kernel<squared_relu_f32>);
        add(OpId::Selu, unary_kernel<selu_f32>);
        add(OpId::Celu, parameterized_activation_kernel<celu_f32>);
        add(OpId::Mish, unary_kernel<mish_f32>);
        add(OpId::Softsign, unary_kernel<softsign_f32>);
        add(OpId::Hardshrink, parameterized_activation_kernel<hardshrink_f32>);
        add(OpId::Softshrink, parameterized_activation_kernel<softshrink_f32>);
        add(OpId::ThresholdedRelu, parameterized_activation_kernel<thresholded_relu_f32>);
        dispatcher.register_kernel({OpId::BitwiseAnd, DeviceType::CPU, DType::I32},
                                   typed_binary_kernel<std::int32_t, bitwise_and_i32>);
        dispatcher.register_kernel({OpId::BitwiseOr, DeviceType::CPU, DType::I32},
                                   typed_binary_kernel<std::int32_t, bitwise_or_i32>);
        dispatcher.register_kernel({OpId::BitwiseXor, DeviceType::CPU, DType::I32},
                                   typed_binary_kernel<std::int32_t, bitwise_xor_i32>);
        dispatcher.register_kernel({OpId::BitwiseNot, DeviceType::CPU, DType::I32},
                                   typed_unary_kernel<std::int32_t, bitwise_not_i32>);
        dispatcher.register_kernel({OpId::ShiftLeft, DeviceType::CPU, DType::I32},
                                   typed_binary_kernel<std::int32_t, shift_left_i32>);
        dispatcher.register_kernel({OpId::ShiftRight, DeviceType::CPU, DType::I32},
                                   typed_binary_kernel<std::int32_t, shift_right_i32>);
        dispatcher.register_kernel({OpId::BitwiseAnd, DeviceType::CPU, DType::I64},
                                   typed_binary_kernel<std::int64_t, bitwise_and_i64>);
        dispatcher.register_kernel({OpId::BitwiseOr, DeviceType::CPU, DType::I64},
                                   typed_binary_kernel<std::int64_t, bitwise_or_i64>);
        dispatcher.register_kernel({OpId::BitwiseXor, DeviceType::CPU, DType::I64},
                                   typed_binary_kernel<std::int64_t, bitwise_xor_i64>);
        dispatcher.register_kernel({OpId::BitwiseNot, DeviceType::CPU, DType::I64},
                                   typed_unary_kernel<std::int64_t, bitwise_not_i64>);
        dispatcher.register_kernel({OpId::ShiftLeft, DeviceType::CPU, DType::I64},
                                   typed_binary_kernel<std::int64_t, shift_left_i64>);
        dispatcher.register_kernel({OpId::ShiftRight, DeviceType::CPU, DType::I64},
                                   typed_binary_kernel<std::int64_t, shift_right_i64>);
        dispatcher.register_kernel({OpId::BitwiseAnd, DeviceType::CPU, DType::Bool},
                                   typed_binary_kernel<std::uint8_t, bitwise_and_bool>);
        dispatcher.register_kernel({OpId::BitwiseOr, DeviceType::CPU, DType::Bool},
                                   typed_binary_kernel<std::uint8_t, bitwise_or_bool>);
        dispatcher.register_kernel({OpId::BitwiseXor, DeviceType::CPU, DType::Bool},
                                   typed_binary_kernel<std::uint8_t, bitwise_xor_bool>);
        dispatcher.register_kernel({OpId::BitwiseNot, DeviceType::CPU, DType::Bool},
                                   typed_unary_kernel<std::uint8_t, bitwise_not_bool>);
        add(OpId::Atan2, binary_kernel<atan2_f32>);
        add(OpId::Remainder, binary_kernel<remainder_f32>);
        add(OpId::Fmod, binary_kernel<fmod_f32>);
        add(OpId::FloorDiv, binary_kernel<floor_div_f32>);
        add(OpId::Isnan, predicate_kernel<float, isnan_f32>);
        add(OpId::Isinf, predicate_kernel<float, isinf_f32>);
        add(OpId::AddN, add_n_kernel);
        add(OpId::Bucketize, bucketize_kernel);
        add(OpId::Searchsorted, searchsorted_kernel);
        add(OpId::Hardtanh, hardtanh_kernel);
        add(OpId::Prelu, prelu_kernel);
        dispatcher.register_kernel({OpId::Eq, DeviceType::CPU, DType::I64},
                                   mask_binary_kernel<std::int64_t, eq_i64>);
        dispatcher.register_kernel({OpId::LogicalAnd, DeviceType::CPU, DType::Bool},
                                   mask_binary_kernel<std::uint8_t, logical_and_bool>);
        dispatcher.register_kernel({OpId::LogicalOr, DeviceType::CPU, DType::Bool},
                                   mask_binary_kernel<std::uint8_t, logical_or_bool>);
        dispatcher.register_kernel({OpId::LogicalXor, DeviceType::CPU, DType::Bool},
                                   mask_binary_kernel<std::uint8_t, logical_xor_bool>);
        dispatcher.register_kernel({OpId::LogicalNot, DeviceType::CPU, DType::Bool},
                                   predicate_kernel<std::uint8_t, logical_not_bool>);

        add(OpId::Sum, reduce_kernel<sum_f32>);
        add(OpId::Mean, reduce_kernel<mean_f32>);
        add(OpId::Max, max_kernel);
        add(OpId::Min, min_kernel);
        add(OpId::Prod, reduce_kernel<prod_f32>);
        add(OpId::AxisSum, axis_reduce_kernel<sum_axis_f32>);
        add(OpId::AxisMean, axis_reduce_kernel<mean_axis_f32>);
        add(OpId::AxisMax, axis_reduce_kernel<max_axis_f32>);
        add(OpId::AxisMin, axis_reduce_kernel<min_axis_f32>);
        add(OpId::AxisProd, axis_reduce_kernel<prod_axis_f32>);
        add(OpId::Argmax, argmax_kernel);
        add(OpId::Argmin, argmin_kernel);
        if (use_parallel) {
            add(OpId::Var, moment_kernel<var_axis_f32_parallel>);
            add(OpId::VarBackward, moment_backward_kernel<var_backward_f32_parallel>);
            add(OpId::Std, moment_kernel<std_axis_f32_parallel>);
            add(OpId::StdBackward, moment_backward_kernel<std_backward_f32_parallel>);
        } else {
            add(OpId::Var, moment_kernel<var_axis_f32_sequential>);
            add(OpId::VarBackward, moment_backward_kernel<var_backward_f32_sequential>);
            add(OpId::Std, moment_kernel<std_axis_f32_sequential>);
            add(OpId::StdBackward, moment_backward_kernel<std_backward_f32_sequential>);
        }

        add(OpId::Ger, ger_kernel);
        add(OpId::GemmBatched, gemm_batched_kernel<gemm_batched_default>);
        add(OpId::Concat, concat_kernel);
        add(OpId::Pad, pad_kernel);
        add(OpId::Gather, gather_kernel);
        add(OpId::IndexSelect, index_select_kernel);
        add(OpId::Uniform, uniform_kernel);
        add(OpId::Normal, normal_kernel);
        add(OpId::Bernoulli, bernoulli_kernel);
        add(OpId::Dropout, dropout_kernel);
        add(OpId::DropoutBackward, dropout_backward_kernel);
        dispatcher.register_kernel({OpId::OneHot, DeviceType::CPU, DType::I64}, one_hot_kernel);
        add(OpId::Embedding, embedding_kernel);
        add(OpId::EmbeddingBackward, embedding_backward_kernel);
        add(OpId::Conv2d, conv2d_kernel);
        add(OpId::Conv2dBackwardData, conv2d_backward_data_kernel);
        add(OpId::Conv2dBackwardWeight, conv2d_backward_weight_kernel);
        add(OpId::Conv2dBackwardBias, conv2d_backward_bias_kernel);
        add(OpId::MaxPool2d, max_pool2d_kernel);
        add(OpId::MaxPool2dBackward, max_pool2d_backward_kernel);
        add(OpId::AvgPool2d, avg_pool2d_kernel);
        add(OpId::AvgPool2dBackward, avg_pool2d_backward_kernel);
        add(OpId::Softmax, softmax_kernel<softmax_f32>);
        add(OpId::LogSoftmax, softmax_kernel<log_softmax_f32>);
        add(OpId::SoftmaxBackward, softmax_backward_kernel<softmax_backward_f32>);
        add(OpId::LogSoftmaxBackward, softmax_backward_kernel<log_softmax_backward_f32>);
        add(OpId::CrossEntropy, cross_entropy_kernel);
        add(OpId::CrossEntropyBackward, cross_entropy_backward_kernel);
        add(OpId::NllLoss, nll_loss_kernel);
        add(OpId::HuberLoss, parameterized_loss_kernel<huber_loss_f32>);
        add(OpId::SmoothL1Loss, parameterized_loss_kernel<smooth_l1_loss_f32>);
        add(OpId::KlDiv, kl_div_kernel);
        dispatcher.register_kernel({OpId::Accuracy, DeviceType::CPU, DType::Bool},
                                   accuracy_kernel);
        add(OpId::MseLoss, loss_kernel<mse_loss_f32>);
        add(OpId::MseLossBackward, loss_backward_kernel<mse_loss_backward_f32>);
        add(OpId::BceWithLogits, loss_kernel<bce_with_logits_f32>);
        add(OpId::BceWithLogitsBackward, loss_backward_kernel<bce_with_logits_backward_f32>);
        add(OpId::Sgd, sgd_kernel);
        add(OpId::Adam, adam_kernel<false>);
        add(OpId::AdamW, adam_kernel<true>);
        add(OpId::LayerNorm, layer_norm_kernel);
        add(OpId::LayerNormBackward, layer_norm_backward_kernel);
        add(OpId::RmsNorm, rms_norm_kernel);
        add(OpId::RmsNormBackward, rms_norm_backward_kernel);
        add(OpId::BatchNorm, batch_norm_kernel);
        add(OpId::BatchNormBackward, batch_norm_backward_kernel);
        register_reduction_conv_kernels(dispatcher);

        add(OpId::SumToShape, sum_to_shape_kernel);
        add(OpId::GatherBackward, gather_backward_kernel);
        add(OpId::IndexSelectBackward, index_select_backward_kernel);
        for (OpId op :
             {OpId::Flip, OpId::Roll, OpId::Repeat, OpId::PadReflect, OpId::PadReplicate}) {
            add(op, remap_kernel);
        }
        add(OpId::Tril, triangle_kernel<false>);
        add(OpId::Triu, triangle_kernel<true>);
        for (OpId op : {OpId::SelectScatter, OpId::SliceScatter, OpId::DiagonalScatter}) {
            add(op, scatter_view_kernel);
        }
        add(OpId::Arange, arange_kernel);
        dispatcher.register_kernel({OpId::Arange, DeviceType::CPU, DType::I64}, arange_kernel);
        add(OpId::Scatter, scatter_kernel);
        add(OpId::ScatterReduce, scatter_kernel);
        add(OpId::IndexPut, index_put_kernel);
        add(OpId::CountSelected, count_selected_kernel);
        dispatcher.register_kernel({OpId::CountSelected, DeviceType::CPU, DType::Bool},
                                   count_selected_kernel);
        add(OpId::MaskedSelect, masked_select_kernel);
        add(OpId::MaskedScatter, masked_scatter_kernel);
        add(OpId::Nonzero, nonzero_kernel);
        dispatcher.register_kernel({OpId::Nonzero, DeviceType::CPU, DType::Bool}, nonzero_kernel);
        add(OpId::Hardmax, hardmax_kernel);
        dispatcher.register_kernel({OpId::Randperm, DeviceType::CPU, DType::I64}, randperm_kernel);
        add(OpId::GradientNorm, gradient_norm_kernel);
        add(OpId::GradientScale, gradient_scale_kernel);
        add(OpId::GroupNorm, group_norm_kernel);
        add(OpId::GroupNormBackward, group_norm_backward_kernel);

        add(OpId::GatherNd, gather_nd_kernel);
        add(OpId::ScatterNd, index_put_kernel); // tuples turned into rows, as index_put does
        add(OpId::AsStridedBackward, as_strided_backward_kernel);
        for (DType type : {DType::F32, DType::F16, DType::BF16, DType::I32, DType::I64, DType::U8,
                           DType::Bool}) {
            dispatcher.register_kernel({OpId::Bitcast, DeviceType::CPU, type}, bitcast_kernel);
        }
        add(OpId::DepthToSpace, depth_to_space_kernel);
        add(OpId::SpaceToDepth, space_to_depth_kernel);
        add(OpId::SpaceToBatch, space_batch_kernel<true>);
        add(OpId::BatchToSpace, space_batch_kernel<false>);
        add(OpId::ReverseSequence, reverse_sequence_kernel);
        add(OpId::CountUnique, count_unique_kernel);
        add(OpId::Unique, unique_kernel);
    }

  private:
    CpuStream stream_;
};

} // namespace

void register_cpu_backend(Registry& registry) { registry.add(std::make_unique<CpuBackend>()); }

} // namespace mensurflow::detail

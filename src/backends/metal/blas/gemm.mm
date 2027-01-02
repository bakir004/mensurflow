// gemm on Metal: out = alpha·op(A)·op(B) + beta·C, by MPSMatrixMultiplication or, on Apple GPUs with
// SIMD-group matrices (M1 and A14 on), by our kernel (kernels/gemm.h), whichever is faster for the call.
#include "backends/gpu.hpp"
#include "backends/metal/backend.hpp"
#include "backends/metal/context.hpp"
#include "runtime/memory.hpp"
#include "tensor/tensor.hpp"

#import <MetalPerformanceShaders/MetalPerformanceShaders.h>

#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>

namespace mensurflow {

// A matrix as MPS reads it: the tensor whose storage holds it, `rows` × `cols`, row-major from element
// `first` of that storage, `row_stride` elements from one row to the next, and whether the kernel should
// transpose it.
struct MpsOperand {
    const Tensor* source;
    int64_t first;
    int64_t rows, cols, row_stride;
    bool transposed;
};

// MPS reads a matrix whose rows (or columns) are contiguous. Any other view would have to be gathered
// first, which on the host would mean moving it: so it is rejected, with the fix.
[[noreturn]] static void odd_view(const char* name, const Tensor& x, Device device) {
    std::string strides;
    for (int64_t s : x.strides) {
        strides += (strides.empty() ? "" : ", ") + std::to_string(s);
    }
    throw std::invalid_argument(std::string("mensurflow: gemm on ") + mensurflow::name(device) + ": " + name +
                                " is a view with strides (" + strides +
                                "), and MPS reads a matrix only with contiguous rows or columns. Make it contiguous "
                                "first, x = mf::contiguous(x) (a copy on the same GPU), or run on vulkan");
}

// op(X) for a 2-d view X. A row-major view is read as it is; a transposed view (contiguous columns) is read
// as the row-major matrix it came from, with the transpose flag flipped.
static MpsOperand operand(const char* name, const Tensor& x, bool trans, Device device) {
    const int64_t r = x.shape[0], c = x.shape[1];
    const int64_t s0 = r == 1 ? c : x.strides[0]; // the stride of a size-1 dimension never matters
    const int64_t s1 = c == 1 ? 1 : x.strides[1];
    if (s1 == 1 && s0 >= c) {
        return {&x, x.offset, r, c, s0, trans};
    }
    const int64_t t1 = c == 1 ? r : x.strides[1];
    if (s0 == 1 && t1 >= r) { // column-major: the transpose of a row-major [c, r]
        return {&x, x.offset, c, r, t1, !trans};
    }
    odd_view(name, x, device);
}

// The operand read from its storage's buffer on this device.
static MPSMatrix* mps_matrix(Device device, const MpsOperand& m) {
    id<MTLBuffer> buffer = metal_buffer(device_buffer(*m.source, device));
    MPSMatrixDescriptor* descriptor = [MPSMatrixDescriptor matrixDescriptorWithRows:NSUInteger(m.rows)
                                                                            columns:NSUInteger(m.cols)
                                                                           rowBytes:NSUInteger(m.row_stride) * sizeof(float)
                                                                           dataType:MPSDataTypeFloat32];
    return [[MPSMatrix alloc] initWithBuffer:buffer
                                      offset:NSUInteger(m.first) * sizeof(float)
                                  descriptor:descriptor];
}

static id<MTLBuffer> buffer_of(const Tensor& t, Device device) { return metal_buffer(device_buffer(t, device)); }

// Encodes out = C (a [n] row repeated for every row, or an [m, n] view) on the GPU, so MPS can then compute
// out = alpha·op(A)·op(B) + beta·out in place.
static void encode_start(MetalContext& metal, Device device, const Tensor& c, const Tensor& out, int64_t m, int64_t n) {
    const NSUInteger row_bytes = NSUInteger(n) * sizeof(float);
    MpsOperand from = {&c, c.offset, m, n, 0, false}; // row_stride 0: the [n] row for every row
    if (rank(c) == 1) {
        if (n > 1 && c.strides[0] != 1) {
            odd_view("c", c, device);
        }
    } else {
        from = operand("c", c, false, device);
    }
    if (from.transposed) { // column-major C: MPS copies it into row-major out
        MPSMatrixCopy* copy = [[MPSMatrixCopy alloc] initWithDevice:metal.device
                                                           copyRows:NSUInteger(m)
                                                        copyColumns:NSUInteger(n)
                                               sourcesAreTransposed:YES
                                          destinationsAreTransposed:NO];
        MPSMatrixCopyDescriptor* what =
            [MPSMatrixCopyDescriptor descriptorWithSourceMatrix:mps_matrix(device, from)
                                              destinationMatrix:mps_matrix(device, {&out, 0, m, n, n, false})
                                                        offsets:MPSMatrixCopyOffsets{0, 0, 0, 0}];
        [copy encodeToCommandBuffer:metal_commands(metal) copyDescriptor:what];
        return;
    }
    id<MTLBuffer> source = buffer_of(c, device), target = buffer_of(out, device);
    id<MTLBlitCommandEncoder> blit = [metal_commands(metal) blitCommandEncoder];
    if (from.row_stride == n) { // contiguous: one copy
        [blit copyFromBuffer:source sourceOffset:NSUInteger(from.first) * sizeof(float) toBuffer:target
             destinationOffset:0 size:NSUInteger(m) * row_bytes];
    } else if (from.row_stride == 0) {
        // The [n] row in every row: copy it once, then double the filled rows of out (1, 2, 4, ...), so
        // 1 + log2(m) copies instead of m. Each doubling reads what the one before wrote, and copies within
        // one encoder are not ordered, so each gets its own encoder (encoders run in order).
        [blit copyFromBuffer:source sourceOffset:NSUInteger(from.first) * sizeof(float) toBuffer:target
             destinationOffset:0 size:row_bytes];
        for (int64_t done = 1; done < m; done *= 2) {
            [blit endEncoding];
            blit = [metal_commands(metal) blitCommandEncoder];
            const int64_t rows = std::min(done, m - done);
            [blit copyFromBuffer:target sourceOffset:0 toBuffer:target destinationOffset:NSUInteger(done) * row_bytes
                            size:NSUInteger(rows) * row_bytes];
        }
    } else { // rows with gaps between them: a copy per row
        for (int64_t i = 0; i < m; ++i) {
            [blit copyFromBuffer:source
                     sourceOffset:NSUInteger(from.first + i * from.row_stride) * sizeof(float)
                         toBuffer:target
                destinationOffset:NSUInteger(i) * row_bytes
                             size:row_bytes];
        }
    }
    [blit endEncoding];
}

// Zeros into the contiguous t, on the GPU.
static void clear_on_gpu(MetalContext& metal, Device device, const Tensor& t) {
    id<MTLBlitCommandEncoder> blit = [metal_commands(metal) blitCommandEncoder];
    [blit fillBuffer:buffer_of(t, device)
               range:NSMakeRange(NSUInteger(t.offset) * sizeof(float), NSUInteger(numel(t)) * sizeof(float))
               value:0];
    [blit endEncoding];
}

// A GPU tensor of zeros, filled on the GPU.
static Tensor gpu_zeros(MetalContext& metal, Device device, Shape shape) {
    Tensor z = device_empty(std::move(shape), device);
    clear_on_gpu(metal, device, z);
    return z;
}

// Whether our kernel runs the call. Measured on an M3 Pro (20 calls queued): ours is 1.2–2.4× faster than
// MPS with a transposed operand or a C to add (a linear layer's xWᵀ + b: 2048 × 256 → 1024 in 443 µs
// against 1009) and on products below 2^30 multiply-adds; MPS is 12–18% faster on large plain products
// (1024³: 615 µs against 699). Our kernel also reads views MPS cannot (rows neither contiguous nor
// transposed).
static bool our_gemm(Device device, int64_t m, int64_t n, int64_t k, const GemmParams& what, bool use_c) {
    if (!metal_context(device.index).simdgroup_matrix) {
        return false;
    }
    const bool plain = !what.trans_a && !what.trans_b && !use_c;
    return !(plain && double(m) * double(n) * double(k) >= double(1 << 30));
}

// Whether MPS can read the 2-d view x (contiguous rows, or contiguous columns).
static bool mps_reads(const Tensor& x) {
    const int64_t r = x.shape[0], c = x.shape[1];
    const int64_t s0 = r == 1 ? c : x.strides[0], s1 = c == 1 ? 1 : x.strides[1], t1 = c == 1 ? r : x.strides[1];
    return (s1 == 1 && s0 >= c) || (s0 == 1 && t1 >= r);
}

Tensor metal_gemm(const Tensor& a, const Tensor& b, const Tensor* c, const GemmParams& what, const GemmKernel& how) {
    const int64_t m = what.trans_a ? a.shape[1] : a.shape[0];
    const int64_t k = what.trans_a ? a.shape[0] : a.shape[1];
    const int64_t n = what.trans_b ? b.shape[0] : b.shape[1];
    const Device device = how.device;
    const bool use_c = c && what.beta != 0; // with beta = 0, C is not read (BLAS: even NaNs do not matter)
    if (metal_context(device.index).simdgroup_matrix &&
        (our_gemm(device, m, n, k, what, use_c) || !mps_reads(a) || !mps_reads(b))) {
        return gpu_gemm(a, b, c, what, device);
    }
    Tensor out = device_empty({m, n}, device); // stays on this GPU until something reads it
    if (m == 0 || n == 0) {
        return out;
    }

    @autoreleasepool {
        MetalContext& metal = metal_context(device.index);
        std::lock_guard<std::mutex> guard(metal.lock);
        // k = 0 has no product, and MPS takes no empty inner dimension: multiply [m, 1] by [1, n] zeros
        // instead, which adds exactly 0 to beta·C.
        Tensor zeros_a, zeros_b;
        MpsOperand op_a, op_b;
        if (k == 0) {
            zeros_a = gpu_zeros(metal, device, {m, 1});
            zeros_b = gpu_zeros(metal, device, {1, n});
            op_a = {&zeros_a, 0, m, 1, 1, false};
            op_b = {&zeros_b, 0, 1, n, n, false};
        } else {
            op_a = operand("a", a, what.trans_a, device);
            op_b = operand("b", b, what.trans_b, device);
        }
        // MPS computes alpha·A·B + beta·out and may read out even with beta = 0 (some GPUs' MPS does): out, a
        // recycled buffer, holds whatever it held last, and 0 · inf or 0 · NaN would be NaN. So out starts as
        // C, or as zeros.
        if (use_c) {
            encode_start(metal, device, *c, out, m, n);
        } else {
            clear_on_gpu(metal, device, out);
        }
        MPSMatrix* left = mps_matrix(device, op_a);
        MPSMatrix* right = mps_matrix(device, op_b);
        MPSMatrix* result = mps_matrix(device, {&out, 0, m, n, n, false});

        MPSMatrixMultiplication* kernel =
            [[MPSMatrixMultiplication alloc] initWithDevice:metal.device
                                              transposeLeft:op_a.transposed ? YES : NO
                                             transposeRight:op_b.transposed ? YES : NO
                                                 resultRows:NSUInteger(m)
                                              resultColumns:NSUInteger(n)
                                            interiorColumns:NSUInteger(std::max<int64_t>(k, 1))
                                                      alpha:double(what.alpha)
                                                       beta:use_c ? double(what.beta) : 0.0];
        [kernel encodeToCommandBuffer:metal_commands(metal) leftMatrix:left rightMatrix:right resultMatrix:result];
        mark_used(device, {op_a.source, op_b.source, &out, use_c ? c : nullptr});
        metal_encoded(metal);
    }
    return out; // the GPU has not run it yet: reading out on the host waits for it
}

Tensor metal_gemm_batched(const Tensor& a, const Tensor& b, const GemmParams& what, const GemmKernel& how) {
    const int64_t batch = a.shape[0], ra = a.shape[1], ca = a.shape[2], rb = b.shape[1], cb = b.shape[2];
    const int64_t m = what.trans_a ? ca : ra, k = what.trans_a ? ra : ca, n = what.trans_b ? rb : cb;
    const Device device = how.device;
    if (our_gemm(device, m, n, k, what, false)) {
        return gpu_gemm(a, b, nullptr, what, device);
    }
    @autoreleasepool {
        MetalContext& metal = metal_context(device.index);
        std::lock_guard<std::mutex> guard(metal.lock);
        Tensor out = device_empty({batch, m, n}, device);
        if (batch == 0 || m == 0 || n == 0) {
            return out;
        }
        if (k == 0) { // no product: alpha·0 (MPS takes no empty dimension)
            Tensor zeros = gpu_zeros(metal, device, {batch, m, n});
            mark_used(device, {&zeros});
            metal_encoded(metal);
            return zeros;
        }
        // `batch` row-major rows × cols matrices, one after the other from t's first element.
        const auto matrices = [&](const Tensor& t, int64_t rows, int64_t cols) {
            MPSMatrixDescriptor* d = [MPSMatrixDescriptor matrixDescriptorWithRows:NSUInteger(rows)
                                                                           columns:NSUInteger(cols)
                                                                          matrices:NSUInteger(batch)
                                                                          rowBytes:NSUInteger(cols) * sizeof(float)
                                                                       matrixBytes:NSUInteger(rows * cols) * sizeof(float)
                                                                          dataType:MPSDataTypeFloat32];
            return [[MPSMatrix alloc] initWithBuffer:buffer_of(t, device)
                                              offset:NSUInteger(t.offset) * sizeof(float)
                                          descriptor:d];
        };
        MPSMatrixMultiplication* kernel = [[MPSMatrixMultiplication alloc] initWithDevice:metal.device
                                                                            transposeLeft:what.trans_a ? YES : NO
                                                                           transposeRight:what.trans_b ? YES : NO
                                                                               resultRows:NSUInteger(m)
                                                                            resultColumns:NSUInteger(n)
                                                                          interiorColumns:NSUInteger(k)
                                                                                    alpha:double(what.alpha)
                                                                                     beta:0.0];
        kernel.batchStart = 0;
        kernel.batchSize = NSUInteger(batch);
        clear_on_gpu(metal, device, out); // MPS may read out even with beta = 0 (as in metal_gemm)
        [kernel encodeToCommandBuffer:metal_commands(metal)
                           leftMatrix:matrices(a, ra, ca)
                          rightMatrix:matrices(b, rb, cb)
                         resultMatrix:matrices(out, m, n)];
        mark_used(device, {&a, &b, &out});
        metal_encoded(metal);
        return out;
    }
}

} // namespace mensurflow

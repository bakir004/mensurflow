// gemm: alpha·op(A)·op(B) + beta·C. Its controller is src/ops/blas/gemm.cpp; its kernels are
// src/backends/<backend>/blas/gemm.*.
//
// Like every op, it takes its tensors, then its "what" (user parameters, which decide the result), then its
// "how" (kernel parameters, which decide only the speed). The rules for the "how" are in blas/dot.hpp.
#pragma once

#include <mensurflow/device.hpp>
#include <mensurflow/kernel.hpp>
#include <mensurflow/tensor.hpp>

namespace mensurflow {

// C = alpha·op(A)·op(B) + beta·C, where op(X) is X or Xᵀ.
struct GemmParams {
    float alpha = 1;
    float beta = 0;
    bool trans_a = false;
    bool trans_b = false;
};

// The tiles of our Vulkan GEMM kernel. The CPU kernel has none; the vendor libraries (cuBLAS, MPS) choose
// their own.
struct GemmTiles {
    int bm = 0; // rows of C per workgroup.     8, 16, 32, 64, 96, 128, ..., 512
    int bn = 0; // columns of C per workgroup.  8, 16, 32, 64, 96, 128, ..., 512
    int bk = 0; // depth step.                  4, 8, 16, 32, 64, 96, 128, ..., 512
    int tm = 0; // rows of C per thread.        1, 2, 4, 8, 16
    int tn = 0; // columns of C per thread.     1, 2, 4, 8, 16
};

struct GemmKernel {
    Device device = {};
    bool autotune = false; // search for the best parameters for this call and store them in the tuning file
    // CPU. Both unset: the system BLAS (Accelerate, OpenBLAS) when the build has one. Setting either runs our
    // kernel in one of its four modes: threads = 1 (single-threaded) or more, each with simd off or on.
    int threads = 0;             // worker threads: 1 to the hardware threads; unset: more for more work
    Toggle simd = Toggle::unset; // vector instructions (NEON, SSE)
    GemmTiles tiles = {};
};

// alpha·op(A)·op(B) + beta·C, as a new [m, n] tensor; C is not changed. op(A) is [m, k], op(B) is [k, n].
// C is optional: [m, n], or [n] to add the same row to every row (like torch.addmm with a bias).
Tensor gemm(const Tensor& a, const Tensor& b, const Tensor* c = nullptr, GemmParams what = {},
            GemmKernel how = {});

// The device the tuning file found fastest for this gemm (op(A) [m, k], op(B) [k, n], a full C when beta is
// not 0), like dot_device() in blas/dot.hpp.
Device gemm_device(int64_t m, int64_t n, int64_t k, GemmParams what = {});

} // namespace mensurflow

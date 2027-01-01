// What every CUDA op needs: the CUDA runtime and cuBLAS, loaded at run time (so building needs no CUDA SDK,
// and no nvcc: every kernel is cuBLAS's), one cuBLAS handle per device, and device memory for one call.
// Synchronous for now: each call copies its inputs in, runs, and copies the result out. Streams and
// device-resident tensors come later (docs/FINAL_PLAN.md, layer 2).
#pragma once

#include <mensurflow/tensor.hpp>

#include <cstddef>
#include <initializer_list>
#include <map>
#include <mutex>
#include <string>
#include <vector>

namespace mensurflow {

// The few runtime and cuBLAS functions we call, declared by hand: every cudaError_t, cublasStatus_t and
// enum is an int (0 = success), a cublasHandle_t an opaque pointer.
struct CudaFunctions {
    int (*cudaSetDevice)(int device) = nullptr;
    int (*cudaMalloc)(void** pointer, size_t bytes) = nullptr;
    int (*cudaFree)(void* pointer) = nullptr;
    int (*cudaMemcpy)(void* to, const void* from, size_t bytes, int kind) = nullptr;
    int (*cudaMemcpy2D)(void* to, size_t to_pitch, const void* from, size_t from_pitch, size_t width, size_t height,
                        int kind) = nullptr;
    int (*cudaMemset)(void* to, int value, size_t bytes) = nullptr;
    const char* (*cudaGetErrorString)(int error) = nullptr;
    int (*cudaDeviceSynchronize)() = nullptr;
    int (*cublasCreate)(void** handle) = nullptr;
    int (*cublasSgemm)(void* handle, int trans_a, int trans_b, int m, int n, int k, const float* alpha, const float* a,
                       int lda, const float* b, int ldb, const float* beta, float* c, int ldc) = nullptr;
    int (*cublasSgemmStridedBatched)(void* handle, int trans_a, int trans_b, int m, int n, int k, const float* alpha,
                                     const float* a, int lda, long long stride_a, const float* b, int ldb,
                                     long long stride_b, const float* beta, float* c, int ldc, long long stride_c,
                                     int batch) = nullptr;
    int (*cublasSgemv)(void* handle, int trans, int m, int n, const float* alpha, const float* a, int lda,
                       const float* x, int incx, const float* beta, float* y, int incy) = nullptr;
    int (*cublasSgeam)(void* handle, int trans_a, int trans_b, int m, int n, const float* alpha, const float* a,
                       int lda, const float* beta, const float* b, int ldb, float* c, int ldc) = nullptr;
};
constexpr int cuda_host_to_device = 1; // cudaMemcpyKind
constexpr int cuda_device_to_host = 2;
constexpr int cuda_device_to_device = 3;
constexpr int cublas_op_n = 0; // cublasOperation_t
constexpr int cublas_op_t = 1;

// Loaded once. Null when the CUDA runtime or cuBLAS is not installed (a driver alone is not enough).
const CudaFunctions* cuda_functions();

struct CudaContext {
    const CudaFunctions* cuda = nullptr;
    int index = 0;
    std::string name;     // "cuda:0", for error messages
    void* blas = nullptr; // the cuBLAS handle
    std::mutex lock;      // one call at a time per device
    std::map<std::string, void*> kernels; // our own kernels (kernels.cpp) by module and function name
};

// Our own kernels: NVRTC compiles CUDA C++ to PTX at run time and the driver API loads and launches it, so
// building still needs no CUDA SDK. Null when NVRTC or the driver library is missing.
struct CudaKernelFunctions {
    int (*nvrtcCreateProgram)(void** program, const char* source, const char* name, int headers,
                              const char* const* header_sources, const char* const* header_names) = nullptr;
    int (*nvrtcCompileProgram)(void* program, int options, const char* const* option_values) = nullptr;
    int (*nvrtcGetPTXSize)(void* program, size_t* size) = nullptr;
    int (*nvrtcGetPTX)(void* program, char* ptx) = nullptr;
    int (*nvrtcGetProgramLogSize)(void* program, size_t* size) = nullptr;
    int (*nvrtcGetProgramLog)(void* program, char* log) = nullptr;
    int (*nvrtcDestroyProgram)(void** program) = nullptr;
    int (*cuModuleLoadData)(void** module, const void* image) = nullptr;
    int (*cuModuleGetFunction)(void** function, void* module, const char* name) = nullptr;
    int (*cuLaunchKernel)(void* function, unsigned gx, unsigned gy, unsigned gz, unsigned bx, unsigned by, unsigned bz,
                          unsigned shared_bytes, void* stream, void** arguments, void** extra) = nullptr;
};
const CudaKernelFunctions* cuda_kernel_functions();

// The context of cuda:index, created on first use. Throws std::runtime_error without the runtime or cuBLAS.
CudaContext& cuda_context(int index);

// Throws std::runtime_error naming the call when a runtime (cuda) or cuBLAS (blas) function failed.
void cuda_check(const CudaContext& ctx, int error, const char* what);
void cublas_check(const CudaContext& ctx, int status, const char* what);

// The first element of a view on this device: its storage's copy there (uploaded on first use, then
// kept) plus the view's offset. Element (i, j, ...) is at first[i*strides[0] + j*strides[1] + ...].
float* cuda_first(const CudaContext& ctx, const Tensor& t);

// The function `function` of the module `module`, compiled from `source` with NVRTC on first use (not with
// fast math, so NaN and infinity behave as on the CPU) and cached. Throws std::runtime_error with the
// compiler's log. Call with ctx.lock held.
void* cuda_kernel(CudaContext& ctx, const char* module, const std::string& source, const char* function);

// Launches `kernel` on the default stream (the one cuBLAS runs on, so everything stays in program order):
// `groups` blocks of `threads` threads, with pointers to its arguments.
void cuda_launch(const CudaContext& ctx, void* kernel, unsigned groups, unsigned threads, std::vector<void*> arguments,
                 unsigned shared_bytes = 0);

} // namespace mensurflow

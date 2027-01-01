// The CUDA runtime, cuBLAS and device memory. See context.hpp.
#include "backends/cuda/context.hpp"

#include "backends/cuda/backend.hpp"
#include "runtime/memory.hpp"
#include "runtime/stream.hpp"

#include "device/device.hpp"
#include "tensor/tensor.hpp"

#include <map>
#include <memory>
#include <stdexcept>
#include <type_traits>

namespace mensurflow {

static CudaFunctions load_functions(bool& ok) {
    CudaFunctions f;
    void* runtime = open_library({"libcudart.so.13", "libcudart.so.12", "libcudart.so.11.0", "libcudart.so",
                                  "cudart64_13.dll", "cudart64_12.dll", "cudart64_110.dll"});
    void* blas = open_library({"libcublas.so.13", "libcublas.so.12", "libcublas.so.11", "libcublas.so",
                               "cublas64_13.dll", "cublas64_12.dll", "cublas64_11.dll"});
    ok = runtime && blas;
    if (!ok) {
        return f;
    }
    auto load = [&ok](auto& function, void* library, const char* name) {
        function = reinterpret_cast<std::remove_reference_t<decltype(function)>>(find_symbol(library, name));
        ok = ok && function;
    };
    load(f.cudaSetDevice, runtime, "cudaSetDevice");
    load(f.cudaMalloc, runtime, "cudaMalloc");
    load(f.cudaFree, runtime, "cudaFree");
    load(f.cudaMemcpy, runtime, "cudaMemcpy");
    load(f.cudaMemcpy2D, runtime, "cudaMemcpy2D");
    load(f.cudaMemset, runtime, "cudaMemset");
    load(f.cudaDeviceSynchronize, runtime, "cudaDeviceSynchronize");
    load(f.cudaGetErrorString, runtime, "cudaGetErrorString");
    load(f.cublasCreate, blas, "cublasCreate_v2");
    load(f.cublasSgemm, blas, "cublasSgemm_v2");
    load(f.cublasSgeam, blas, "cublasSgeam");
    load(f.cublasSgemmStridedBatched, blas, "cublasSgemmStridedBatched");
    load(f.cublasSgemv, blas, "cublasSgemv_v2");
    return f;
}

const CudaFunctions* cuda_functions() {
    static bool ok = false;
    static const CudaFunctions functions = load_functions(ok); // libraries stay loaded until exit
    return ok ? &functions : nullptr;
}

bool cuda_blas_available() {
    return cuda_functions() != nullptr;
}

void cuda_check(const CudaContext& ctx, int error, const char* what) {
    if (error != 0) {
        throw std::runtime_error("mensurflow: " + ctx.name + ": " + what + " failed: " +
                                 ctx.cuda->cudaGetErrorString(error));
    }
}

void cublas_check(const CudaContext& ctx, int status, const char* what) {
    if (status != 0) {
        throw std::runtime_error("mensurflow: " + ctx.name + ": " + what + " failed (cublasStatus_t " +
                                 std::to_string(status) + ")");
    }
}

CudaContext& cuda_context(int index) {
    // Never destroyed (allocated once, never freed), like the libraries: storages freed while the
    // program exits still release their buffers through their context.
    static std::mutex& creating = *new std::mutex;
    static std::map<int, std::unique_ptr<CudaContext>>& contexts = *new std::map<int, std::unique_ptr<CudaContext>>;
    std::lock_guard<std::mutex> guard(creating);
    std::unique_ptr<CudaContext>& ctx = contexts[index];
    if (!ctx) {
        auto opened = std::make_unique<CudaContext>();
        opened->index = index;
        opened->name = "cuda:" + std::to_string(index);
        opened->cuda = cuda_functions();
        if (!opened->cuda) {
            throw std::runtime_error("mensurflow: " + opened->name +
                                     " needs the CUDA runtime and cuBLAS (libcudart, libcublas): install the CUDA "
                                     "toolkit or its runtime libraries");
        }
        cuda_check(*opened, opened->cuda->cudaSetDevice(index), "cudaSetDevice");
        cublas_check(*opened, opened->cuda->cublasCreate(&opened->blas), "cublasCreate");
        ctx = std::move(opened);
    }
    return *ctx;
}

// ---- device memory for src/runtime/memory.cpp: a storage's copy is a device pointer ----

void* cuda_allocate(int index, size_t bytes) {
    CudaContext& ctx = cuda_context(index);
    cuda_check(ctx, ctx.cuda->cudaSetDevice(index), "cudaSetDevice");
    void* p = nullptr;
    cuda_check(ctx, ctx.cuda->cudaMalloc(&p, bytes == 0 ? 4 : bytes), "cudaMalloc");
    return p;
}

void cuda_release(int index, void* buffer) {
    CudaContext& ctx = cuda_context(index);
    ctx.cuda->cudaSetDevice(index);
    ctx.cuda->cudaFree(buffer); // no throw: called from a destructor
}

void cuda_upload(int index, void* buffer, const void* values, size_t bytes) {
    CudaContext& ctx = cuda_context(index);
    cuda_check(ctx, ctx.cuda->cudaSetDevice(index), "cudaSetDevice");
    cuda_check(ctx, ctx.cuda->cudaMemcpy(buffer, values, bytes, cuda_host_to_device), "cudaMemcpy");
}

void cuda_download(int index, const void* buffer, void* values, size_t bytes) {
    CudaContext& ctx = cuda_context(index);
    cuda_check(ctx, ctx.cuda->cudaSetDevice(index), "cudaSetDevice");
    cuda_check(ctx, ctx.cuda->cudaMemcpy(values, buffer, bytes, cuda_device_to_host), "cudaMemcpy");
}

// cuBLAS calls go on the default stream, which runs them in order without the host waiting, so CUDA
// needs no queue of its own. A download (cudaMemcpy to the host) waits for the work before it, and
// cudaFree waits for the GPU too, so a buffer is never freed while a kernel still reads it.
void cuda_flush(int index) {
    if (!cuda_functions()) {
        return; // nothing can have run
    }
    CudaContext& ctx = cuda_context(index);
    std::lock_guard<std::mutex> guard(ctx.lock);
    cuda_check(ctx, ctx.cuda->cudaSetDevice(index), "cudaSetDevice");
    cuda_check(ctx, ctx.cuda->cudaDeviceSynchronize(), "cudaDeviceSynchronize");
    count_work(cuda(index), 0, 0, 1);
}

float* cuda_first(const CudaContext& ctx, const Tensor& t) {
    return static_cast<float*>(device_buffer(t, cuda(ctx.index))) + t.offset;
}

} // namespace mensurflow

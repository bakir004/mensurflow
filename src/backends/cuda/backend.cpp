// The CUDA backend: device memory from the CUDA runtime, and add, sub, mul, BLAS level 1
// (level1.cpp), the matrix family (matrix.cpp) and BLAS level 2 (level2.cpp) through cuBLAS, and
// relu and reductions through kernels of our own that NVRTC compiles at run time (jit.cpp).
// Plain C++ that calls the CUDA runtime, cuBLAS and NVRTC APIs, so it builds without nvcc.
// Registered only when CMake found the CUDA Toolkit (MENSURFLOW_HAS_CUDA).
#include "backends/backend.hpp"
#include "backends/memory_counters.hpp"
#include "backends/cuda/elementwise.hpp"
#include "backends/cuda/level1.hpp"
#include "backends/cuda/level2.hpp"
#include "backends/cuda/matrix.hpp"
#include "backends/cuda/reduction.hpp"

#include "core/dispatcher.hpp"
#include "core/registry.hpp"
#include "core/tensor_access.hpp"

#include <atomic>
#include <climits>
#include <cstdint>
#include <cstdlib>
#include <deque>
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace mensurflow::detail {

namespace {

void check(cudaError_t status, const char* what) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string("CUDA ") + what +
                                 " failed: " + cudaGetErrorString(status));
    }
}

void check(cublasStatus_t status, const char* what) {
    if (status != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(std::string("cuBLAS ") + what + " failed with status " +
                                 std::to_string(static_cast<int>(status)));
    }
}

// Device memory of one GPU (docs/plan/MEMORY_REUSE.md). cudaMalloc costs microseconds and cudaFree
// synchronizes the whole device, stalling every queued kernel each time a tensor dies. So memory
// comes from CUDA's stream-ordered allocator instead: cudaMallocAsync / cudaFreeAsync on the
// device's stream, from the default memory pool with its release threshold raised to "never", so
// freed memory stays in the pool and serves the next allocation, ordered after the old owner's
// kernels by the stream. Needs CUDA 11.2 and a device with memory pools; otherwise, or with
// MENSURFLOW_CUDA_POOL=0, cudaMalloc / cudaFree as before.
class CudaMemory {
  public:
    explicit CudaMemory(int device) : device_(device) {
        int supported = 0;
        const char* setting = std::getenv("MENSURFLOW_CUDA_POOL");
        const bool wanted = setting == nullptr || std::string(setting) != "0";
        if (wanted &&
            cudaDeviceGetAttribute(&supported, cudaDevAttrMemoryPoolsSupported, device) ==
                cudaSuccess &&
            supported != 0 && cudaDeviceGetDefaultMemPool(&pool_, device) == cudaSuccess) {
            std::uint64_t keep_everything = UINT64_MAX;
            pooled_ = cudaMemPoolSetAttribute(pool_, cudaMemPoolAttrReleaseThreshold,
                                              &keep_everything) == cudaSuccess;
        }
    }

    // `stream` orders the allocation; `reused` tells whether the pool had the memory already.
    void* allocate(std::size_t bytes, bool& reused) {
        check(cudaSetDevice(device_), "cudaSetDevice");
        void* data = nullptr;
        const cudaStream_t stream = stream_.load();
        if (pooled_ && stream != nullptr) {
            const std::uint64_t before = reserved();
            check(cudaMallocAsync(&data, bytes, stream), "cudaMallocAsync");
            reused = reserved() == before;
        } else {
            check(cudaMalloc(&data, bytes), "cudaMalloc");
            reused = false;
        }
        return data;
    }

    // Errors in a destructor cannot be reported; ignore them.
    void free(void* data) {
        cudaSetDevice(device_);
        const cudaStream_t stream = stream_.load();
        if (pooled_ && stream != nullptr) {
            cudaFreeAsync(data, stream); // after every kernel queued so far: no device-wide stall
        } else {
            cudaFree(data); // also frees cudaMallocAsync memory once the stream is gone
        }
    }

    // Bytes the pool holds that no tensor uses.
    std::uint64_t cached_bytes() const {
        if (!pooled_) {
            return 0;
        }
        std::uint64_t used = 0;
        cudaMemPoolGetAttribute(pool_, cudaMemPoolAttrUsedMemCurrent, &used);
        const std::uint64_t held = reserved();
        return held > used ? held - used : 0;
    }

    // The device's stream, once it exists; null again when it is destroyed.
    void set_stream(cudaStream_t stream) { stream_.store(stream); }

    MemoryCounters& counters() { return counters_; }

  private:
    std::uint64_t reserved() const {
        std::uint64_t bytes = 0;
        cudaMemPoolGetAttribute(pool_, cudaMemPoolAttrReservedMemCurrent, &bytes);
        return bytes;
    }

    int device_;
    bool pooled_ = false;
    cudaMemPool_t pool_ = nullptr;
    std::atomic<cudaStream_t> stream_{nullptr};
    MemoryCounters counters_;
};

class CudaBuffer final : public Buffer {
  public:
    CudaBuffer(std::shared_ptr<CudaMemory> memory, std::size_t bytes)
        : memory_(std::move(memory)), size_(bytes) {
        if (bytes > 0) {
            bool reused = false;
            data_ = memory_->allocate(bytes, reused);
            memory_->counters().acquired(bytes, reused);
        }
    }

    ~CudaBuffer() override {
        if (data_ != nullptr) {
            memory_->counters().released(size_);
            memory_->free(data_);
        }
    }

    CudaBuffer(const CudaBuffer&) = delete;
    CudaBuffer& operator=(const CudaBuffer&) = delete;

    std::size_t size() const override { return size_; }

    void* native() const override { return data_; }

  private:
    std::shared_ptr<CudaMemory> memory_;
    std::size_t size_;
    void* data_ = nullptr; // nullptr when size_ == 0
};

// One CUDA stream plus the cuBLAS handle bound to it, for one device.
class CudaStream final : public Stream {
  public:
    explicit CudaStream(int device) : device_(device) {
        activate();
        check(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking), "cudaStreamCreate");
        check(cublasCreate(&cublas_), "cublasCreate");
        check(cublasSetStream(cublas_, stream_), "cublasSetStream");
        // Results are written to device memory, so dot(), asum() and nrm2() never wait for the host.
        check(cublasSetPointerMode(cublas_, CUBLAS_POINTER_MODE_DEVICE), "cublasSetPointerMode");
    }

    ~CudaStream() override {
        cudaSetDevice(device_);
        cudaStreamSynchronize(stream_);
        for (auto& p : pending_) cudaEventDestroy(p.event);
        pending_.clear();
        cublasDestroy(cublas_);
        cudaStreamDestroy(stream_);
    }

    CudaStream(const CudaStream&) = delete;
    CudaStream& operator=(const CudaStream&) = delete;

    // Makes this stream's device current for the calling thread. Kernels call it first.
    void activate() const { check(cudaSetDevice(device_), "cudaSetDevice"); }

    cublasHandle_t cublas() const { return cublas_; }

    cudaStream_t raw() const { return stream_; }

    void count_dispatch() { ++dispatches_; }

    // Kernels queued, host <-> device copies, and times the host blocked on the stream. The stream
    // has no batches, levels or barriers; copies within the device are part of their kernel.
    StreamStats counters() const override {
        StreamStats stats;
        stats.dispatches = dispatches_;
        stats.transfers = transfers_;
        stats.waits = waits_;
        return stats;
    }

    void retain(std::vector<Tensor> tensors) {
        while (!pending_.empty()) {
            const auto status = cudaEventQuery(pending_.front().event);
            if (status == cudaErrorNotReady) break;
            check(status, "cudaEventQuery");
            check(cudaEventDestroy(pending_.front().event), "cudaEventDestroy");
            pending_.pop_front();
        }
        cudaEvent_t event = nullptr;
        try {
            check(cudaEventCreateWithFlags(&event, cudaEventDisableTiming), "cudaEventCreate");
            check(cudaEventRecord(event, stream_), "cudaEventRecord");
            pending_.push_back({event, std::move(tensors)});
        } catch (...) {
            cudaStreamSynchronize(stream_);
            if (event) cudaEventDestroy(event);
            throw;
        }
    }

    void copy_h2d(Buffer& dst, std::size_t offset, const void* src, std::size_t bytes) override {
        activate();
        check(cudaMemcpyAsync(static_cast<std::byte*>(dst.native()) + offset, src, bytes,
                              cudaMemcpyHostToDevice, stream_),
              "cudaMemcpyAsync (host to device)");
        ++transfers_;
        synchronize(); // src is pageable host memory the caller may reuse as soon as we return
    }

    void copy_d2h(void* dst, const Buffer& src, std::size_t offset, std::size_t bytes) override {
        activate();
        check(cudaMemcpyAsync(dst, static_cast<const std::byte*>(src.native()) + offset, bytes,
                              cudaMemcpyDeviceToHost, stream_),
              "cudaMemcpyAsync (device to host)");
        ++transfers_;
        synchronize(); // also waits for the kernels queued before this copy
    }

    void synchronize() override {
        activate();
        ++waits_;
        check(cudaStreamSynchronize(stream_), "cudaStreamSynchronize");
        for (auto& p : pending_) check(cudaEventDestroy(p.event), "cudaEventDestroy");
        pending_.clear();
    }

  private:
    int device_;
    cudaStream_t stream_ = nullptr;
    cublasHandle_t cublas_ = nullptr;
    struct Pending { cudaEvent_t event; std::vector<Tensor> tensors; };
    std::deque<Pending> pending_;
    std::atomic<std::uint64_t> dispatches_{0}, transfers_{0}, waits_{0};
};

// Ops hand elementwise kernels contiguous tensors of equal shape, so n is the output's size.
int elementwise_length(const char* op, const Tensor& out) {
    if (out.numel() > INT_MAX) {
        throw std::invalid_argument(std::string(op) + ": cuBLAS handles at most 2^31-1 elements");
    }
    return static_cast<int>(out.numel());
}

// Calls that take a host-side scalar need the handle in host-pointer mode; the reductions leave
// it in device-pointer mode, so switch for one call and always switch back.
class HostPointerMode {
  public:
    explicit HostPointerMode(cublasHandle_t handle) : handle_(handle) {
        check(cublasSetPointerMode(handle_, CUBLAS_POINTER_MODE_HOST), "cublasSetPointerMode");
    }

    ~HostPointerMode() { cublasSetPointerMode(handle_, CUBLAS_POINTER_MODE_DEVICE); }

    HostPointerMode(const HostPointerMode&) = delete;
    HostPointerMode& operator=(const HostPointerMode&) = delete;

  private:
    cublasHandle_t handle_;
};

// cuBLAS has no elementwise add, so out = base + alpha * scaled is a device-to-device copy of
// `base` followed by an axpy of `scaled`. Costs three memory passes instead of one; a dedicated
// kernel would be faster, and is needed anyway for ops cuBLAS cannot express (div, relu, ...).
void copy_then_axpy(Stream& stream, const Tensor& base, const Tensor& scaled, float alpha,
                    const Tensor& out, const char* op) {
    auto& s = static_cast<CudaStream&>(stream);
    const int n = elementwise_length(op, out);
    s.activate();
    check(cudaMemcpyAsync(TensorAccess::data<float>(out), TensorAccess::data<float>(base),
                          static_cast<std::size_t>(n) * sizeof(float), cudaMemcpyDeviceToDevice,
                          s.raw()),
          "cudaMemcpyAsync (device to device)");
    HostPointerMode mode(s.cublas());
    check(cublasSaxpy(s.cublas(), n, &alpha, TensorAccess::data<float>(scaled), 1,
                      TensorAccess::data<float>(out), 1),
          "cublasSaxpy");
    s.count_dispatch();
}

void add_kernel(const OpArgs& args, Stream& stream) {
    copy_then_axpy(stream, args.inputs[1], args.inputs[0], 1.0f, args.outputs[0], "add");
}

void sub_kernel(const OpArgs& args, Stream& stream) {
    copy_then_axpy(stream, args.inputs[0], args.inputs[1], -1.0f, args.outputs[0], "sub");
}

// Elementwise product as a diagonal-matrix multiply: an n x 1 matrix A times diag(y) is A * y.
void mul_kernel(const OpArgs& args, Stream& stream) {
    auto& s = static_cast<CudaStream&>(stream);
    const Tensor& out = args.outputs[0];
    const int n = elementwise_length("mul", out);
    s.activate();
    check(cublasSdgmm(s.cublas(), CUBLAS_SIDE_LEFT, n, 1, TensorAccess::data<float>(args.inputs[0]),
                      n, TensorAccess::data<float>(args.inputs[1]), 1,
                      TensorAccess::data<float>(out), n),
          "cublasSdgmm");
    s.count_dispatch();
}

// Family kernels queue their work and return
// the device workspace they allocated. Their inputs, outputs and workspace stay alive until the
// stream passes this point, so a caller may drop any of them as soon as the op returns.
using FamilyKernel = std::vector<Tensor> (*)(const OpArgs&, cublasHandle_t, cudaStream_t);

template <FamilyKernel run> void retaining_kernel(const OpArgs& args, Stream& stream) {
    auto& s = static_cast<CudaStream&>(stream);
    s.activate();
    auto keep = run(args, s.cublas(), s.raw());
    s.count_dispatch();
    try {
        keep.insert(keep.end(), args.inputs.begin(), args.inputs.end());
        keep.insert(keep.end(), args.outputs.begin(), args.outputs.end());
        s.retain(std::move(keep));
    } catch (...) {
        cudaStreamSynchronize(s.raw());
        throw;
    }
}

class CudaBackend final : public Backend {
  public:
    CudaBackend() {
        int count = 0;
        // No driver or no GPU makes this fail; that just means zero devices.
        count_ = cudaGetDeviceCount(&count) == cudaSuccess ? count : 0;
        streams_.resize(static_cast<std::size_t>(count_));
        for (int i = 0; i < count_; ++i) {
            memory_.push_back(std::make_shared<CudaMemory>(i));
        }
    }

    ~CudaBackend() override {
        // Tensors that outlive the backend (statics) free with cudaFree, not on a dead stream.
        for (auto& memory : memory_) {
            memory->set_stream(nullptr);
        }
    }

    DeviceType type() const override { return DeviceType::CUDA; }

    int device_count() const override { return count_; }

    DeviceInfo info(int index) const override {
        cudaDeviceProp props;
        check(cudaGetDeviceProperties(&props, index), "cudaGetDeviceProperties");
        return {props.name, props.totalGlobalMem};
    }

    std::shared_ptr<Buffer> allocate(int index, std::size_t bytes) override {
        stream(index); // the pool allocates on the device's stream, so make sure it exists
        return std::make_shared<CudaBuffer>(memory_.at(static_cast<std::size_t>(index)), bytes);
    }

    Stream& stream(int index) override {
        std::lock_guard<std::mutex> lock(mutex_);
        auto& slot = streams_[static_cast<std::size_t>(index)];
        if (!slot) {
            slot = std::make_unique<CudaStream>(index);
            memory_.at(static_cast<std::size_t>(index))->set_stream(slot->raw());
        }
        return *slot;
    }

    MemoryStats memory_stats(int index) const override {
        const auto& memory = memory_.at(static_cast<std::size_t>(index));
        return memory->counters().snapshot(memory->cached_bytes());
    }

    void reset_memory_stats(int index) override {
        memory_.at(static_cast<std::size_t>(index))->counters().reset();
    }

    void register_kernels(Dispatcher& dispatcher) override {
        dispatcher.register_kernel({OpId::Dot, DeviceType::CUDA, DType::F32},
                                   retaining_kernel<cuda_dot>);
        dispatcher.register_kernel({OpId::Scal, DeviceType::CUDA, DType::F32},
                                   retaining_kernel<cuda_scal>);
        dispatcher.register_kernel({OpId::Asum, DeviceType::CUDA, DType::F32},
                                   retaining_kernel<cuda_asum>);
        dispatcher.register_kernel({OpId::Nrm2, DeviceType::CUDA, DType::F32},
                                   retaining_kernel<cuda_nrm2>);
        dispatcher.register_kernel({OpId::Copy, DeviceType::CUDA, DType::F32},
                                   retaining_kernel<cuda_copy>);
        dispatcher.register_kernel({OpId::Add, DeviceType::CUDA, DType::F32}, add_kernel);
        dispatcher.register_kernel({OpId::Sub, DeviceType::CUDA, DType::F32}, sub_kernel);
        dispatcher.register_kernel({OpId::Mul, DeviceType::CUDA, DType::F32}, mul_kernel);
        dispatcher.register_kernel({OpId::Matmul, DeviceType::CUDA, DType::F32},
                                   retaining_kernel<cuda_matrix>);
        dispatcher.register_kernel({OpId::GemmBatched, DeviceType::CUDA, DType::F32},
                                   retaining_kernel<cuda_matrix>);
        dispatcher.register_kernel({OpId::Matvec, DeviceType::CUDA, DType::F32},
                                   retaining_kernel<cuda_matvec>);
        dispatcher.register_kernel({OpId::Gemv, DeviceType::CUDA, DType::F32},
                                   retaining_kernel<cuda_gemv>);
        dispatcher.register_kernel({OpId::Ger, DeviceType::CUDA, DType::F32},
                                   retaining_kernel<cuda_ger>);
        dispatcher.register_kernel({OpId::Relu, DeviceType::CUDA, DType::F32},
                                   retaining_kernel<cuda_relu>);
        dispatcher.register_kernel({OpId::Sum, DeviceType::CUDA, DType::F32},
                                   retaining_kernel<cuda_sum>);
        dispatcher.register_kernel({OpId::Mean, DeviceType::CUDA, DType::F32},
                                   retaining_kernel<cuda_mean>);
        dispatcher.register_kernel({OpId::Max, DeviceType::CUDA, DType::F32},
                                   retaining_kernel<cuda_max>);
        dispatcher.register_kernel({OpId::Min, DeviceType::CUDA, DType::F32},
                                   retaining_kernel<cuda_min>);
        dispatcher.register_kernel({OpId::AxisSum, DeviceType::CUDA, DType::F32},
                                   retaining_kernel<cuda_axis_sum>);
        dispatcher.register_kernel({OpId::AxisMean, DeviceType::CUDA, DType::F32},
                                   retaining_kernel<cuda_axis_mean>);
        // No Div: cuBLAS cannot divide elementwise. A call reports NotImplemented until a
        // dedicated CUDA kernel exists.
    }

  private:
    int count_ = 0;
    std::mutex mutex_;
    std::vector<std::shared_ptr<CudaMemory>> memory_; // one per device; buffers share it
    std::vector<std::unique_ptr<CudaStream>> streams_; // created on first use
};

} // namespace

void register_cuda_backend(Registry& registry) { registry.add(std::make_unique<CudaBackend>()); }

} // namespace mensurflow::detail

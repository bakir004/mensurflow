// The Metal backend: shared-memory MTLBuffers, with dot() and elementwise add/sub/mul/div
// through MPSGraph, and matmul through our own shaders (gemm.mm). Objective-C++ compiled with ARC. Registered only on macOS
// (MENSURFLOW_HAS_METAL).
#include "backends/backend.hpp"
#include "backends/memory_counters.hpp"
#include "backends/metal/gemm.hpp"

#include "core/dispatcher.hpp"
#include "core/registry.hpp"
#include "core/tensor_access.hpp"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <memory>
#include <new>
#include <stdexcept>
#include <utility>
#include <vector>

namespace mensurflow::detail {

namespace {

// Freed MTLBuffers, kept per size class and handed out again (docs/plan/MEMORY_REUSE.md). A new
// MTLBuffer costs 5-10 us, and its pages are faulted in and zeroed on first use (about 25 us per
// MiB); a reused one costs neither.
//
// Safe without tracking GPU completion because every Metal kernel commits its command buffer and
// waits (gemm.mm run(), MPSGraph runWithMTLCommandQueue): when a tensor dies, no GPU work still
// uses its buffer. If Metal kernels become asynchronous, buffers need a last_use like the Vulkan
// pool's (src/backends/vulkan/core/memory.hpp).
//
// Size classes as in the CPU cache: rounded up to 1/8 of the highest power of two, at least 4 KiB,
// so a class wastes at most 12.5%. The cache keeps at most MENSURFLOW_METAL_CACHE_MB (0 turns reuse
// off: every tensor gets a new MTLBuffer, the older behaviour), by default the smaller of 1 GiB and
// a quarter of the device's recommended working set; a buffer freed past that goes back to Metal.
class MetalPool {
  public:
    explicit MetalPool(id<MTLDevice> device) : device_(device) {
        const std::size_t working_set = static_cast<std::size_t>([device recommendedMaxWorkingSetSize]);
        limit_ = std::min<std::size_t>(std::size_t{1} << 30, working_set / 4);
        if (const char* mb = std::getenv("MENSURFLOW_METAL_CACHE_MB")) {
            limit_ = static_cast<std::size_t>(std::strtoull(mb, nullptr, 10)) << 20;
        }
    }

    static std::size_t size_class(std::size_t bytes) {
        std::size_t top = 1;
        while (top <= bytes / 2) {
            top *= 2;
        }
        const std::size_t step = std::max<std::size_t>(4096, top / 8);
        return (bytes + step - 1) / step * step;
    }

    id<MTLBuffer> acquire(std::size_t bytes, bool& reused) {
        const std::size_t size = limit_ > 0 ? size_class(bytes) : bytes;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            const auto found = free_.find(size);
            if (found != free_.end() && !found->second.empty()) {
                id<MTLBuffer> buffer = found->second.back(); // most recently freed: warmest pages
                found->second.pop_back();
                cached_ -= size;
                reused = true;
                return buffer;
            }
        }
        reused = false;
        id<MTLBuffer> buffer = [device_ newBufferWithLength:size
                                                    options:MTLResourceStorageModeShared];
        if (buffer == nil) {
            trim(); // give the cache back to Metal and try once more
            buffer = [device_ newBufferWithLength:size options:MTLResourceStorageModeShared];
            if (buffer == nil) {
                throw std::bad_alloc();
            }
        }
        return buffer;
    }

    void release(id<MTLBuffer> buffer) {
        const std::size_t size = static_cast<std::size_t>([buffer length]);
        std::lock_guard<std::mutex> lock(mutex_);
        if (cached_ + size <= limit_) {
            free_[size].push_back(buffer);
            cached_ += size;
        } // else ARC frees it when `buffer` goes out of scope
    }

    void trim() {
        std::lock_guard<std::mutex> lock(mutex_);
        free_.clear();
        cached_ = 0;
    }

    std::size_t cached_bytes() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return cached_;
    }

    MemoryCounters& counters() { return counters_; }

  private:
    id<MTLDevice> device_;
    std::size_t limit_ = 0;
    mutable std::mutex mutex_;
    std::map<std::size_t, std::vector<id<MTLBuffer>>> free_;
    std::size_t cached_ = 0;
    MemoryCounters counters_;
};

// Shared storage mode: the CPU and GPU see the same bytes (Apple silicon is unified memory),
// so host copies are plain memcpy and Tensor can read the buffer directly. The MTLBuffer may be
// larger than size() (a pool size class).
class MetalBuffer final : public Buffer {
  public:
    MetalBuffer(std::shared_ptr<MetalPool> pool, std::size_t bytes)
        : pool_(std::move(pool)), size_(bytes) {
        if (bytes > 0) {
            bool reused = false;
            buffer_ = pool_->acquire(bytes, reused);
            pool_->counters().acquired(bytes, reused);
        }
    }

    ~MetalBuffer() override {
        if (buffer_ != nil) {
            pool_->counters().released(size_);
            pool_->release(buffer_);
        }
    }

    MetalBuffer(const MetalBuffer&) = delete;
    MetalBuffer& operator=(const MetalBuffer&) = delete;

    std::size_t size() const override { return size_; }

    // The MTLBuffer itself, not an address: Metal kernels bridge it back to id<MTLBuffer>.
    void* native() const override { return (__bridge void*)buffer_; }

    void* host_ptr() const override { return buffer_ == nil ? nullptr : [buffer_ contents]; }

  private:
    std::shared_ptr<MetalPool> pool_;
    std::size_t size_;
    id<MTLBuffer> buffer_ = nil; // nil when size_ == 0
};

enum class GraphKind { Dot, Add, Sub, Mul, Div };

// A compiled graph for one op and vector length: two float inputs, one float result.
struct CompiledGraph {
    MPSGraph* graph = nil;
    MPSGraphTensor* x = nil;
    MPSGraphTensor* y = nil;
    MPSGraphTensor* result = nil;
};

class MetalStream final : public Stream {
  public:
    explicit MetalStream(id<MTLDevice> device) : device_(device) {
        queue_ = [device newCommandQueue];
        if (queue_ == nil) {
            throw std::runtime_error("Metal: could not create a command queue");
        }
    }

    id<MTLDevice> device() const { return device_; }

    id<MTLCommandQueue> queue() const { return queue_; }

    void copy_h2d(Buffer& dst, std::size_t offset, const void* src, std::size_t bytes) override {
        std::memcpy(static_cast<std::byte*>(dst.host_ptr()) + offset, src, bytes);
    }

    void copy_d2h(void* dst, const Buffer& src, std::size_t offset, std::size_t bytes) override {
        synchronize(); // the graph that produced this data may still be running
        std::memcpy(dst, static_cast<const std::byte*>(src.host_ptr()) + offset, bytes);
    }

    void synchronize() override {
        // Command buffers on one queue run in order, so an empty one finishing means all
        // earlier work has finished.
        id<MTLCommandBuffer> fence = [queue_ commandBuffer];
        [fence commit];
        [fence waitUntilCompleted];
    }

    // Building a graph is slow, so keep one per (op, length). Bounded so varied lengths cannot
    // grow it without limit.
    const CompiledGraph& graph(GraphKind kind, std::int64_t n) {
        const auto key = std::make_pair(static_cast<int>(kind), n);
        const auto found = graphs_.find(key);
        if (found != graphs_.end()) {
            return found->second;
        }
        if (graphs_.size() >= 64) {
            graphs_.clear();
        }
        CompiledGraph g;
        g.graph = [MPSGraph new];
        NSArray<NSNumber*>* shape = @[ @(n) ];
        g.x = [g.graph placeholderWithShape:shape dataType:MPSDataTypeFloat32 name:nil];
        g.y = [g.graph placeholderWithShape:shape dataType:MPSDataTypeFloat32 name:nil];
        switch (kind) {
        case GraphKind::Dot: {
            MPSGraphTensor* product = [g.graph multiplicationWithPrimaryTensor:g.x
                                                               secondaryTensor:g.y
                                                                          name:nil];
            g.result = [g.graph reductionSumWithTensor:product axes:@[ @0 ] name:nil];
            break;
        }
        case GraphKind::Add:
            g.result = [g.graph additionWithPrimaryTensor:g.x secondaryTensor:g.y name:nil];
            break;
        case GraphKind::Sub:
            g.result = [g.graph subtractionWithPrimaryTensor:g.x secondaryTensor:g.y name:nil];
            break;
        case GraphKind::Mul:
            g.result = [g.graph multiplicationWithPrimaryTensor:g.x secondaryTensor:g.y name:nil];
            break;
        case GraphKind::Div:
            g.result = [g.graph divisionWithPrimaryTensor:g.x secondaryTensor:g.y name:nil];
            break;
        }
        return graphs_.emplace(key, g).first->second;
    }

  private:
    id<MTLDevice> device_;
    id<MTLCommandQueue> queue_;
    std::map<std::pair<int, std::int64_t>, CompiledGraph> graphs_;
};

// The tensor's data as an MTLBuffer starting at byte 0, which is what MPSGraph accepts. A view
// that starts partway into its allocation is copied out first (shared memory, so a memcpy).
id<MTLBuffer> buffer_at_origin(MetalStream& stream, const Tensor& t) {
    id<MTLBuffer> buffer = (__bridge id<MTLBuffer>)TensorAccess::buffer(t).native();
    if (t.offset() == 0) {
        return buffer;
    }
    const std::size_t bytes = static_cast<std::size_t>(t.numel()) * sizeof(float);
    id<MTLBuffer> copy = [stream.device() newBufferWithLength:bytes
                                                      options:MTLResourceStorageModeShared];
    if (copy == nil) {
        throw std::bad_alloc();
    }
    std::memcpy([copy contents],
                static_cast<const std::byte*>([buffer contents]) +
                    static_cast<std::size_t>(t.offset()) * sizeof(float),
                bytes);
    return copy;
}

// Runs one op on two length-n vectors, writing `result_length` floats (1 for dot, n otherwise)
// straight into the output tensor's buffer.
void run_graph(Stream& base, GraphKind kind, const Tensor& x, const Tensor& y, const Tensor& out,
               std::int64_t n, std::int64_t result_length) {
    auto& stream = static_cast<MetalStream&>(base);
    @autoreleasepool {
        const CompiledGraph& g = stream.graph(kind, n);
        NSArray<NSNumber*>* shape = @[ @(n) ];
        MPSGraphTensorData* xd =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:buffer_at_origin(stream, x)
                                                    shape:shape
                                                 dataType:MPSDataTypeFloat32];
        MPSGraphTensorData* yd =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:buffer_at_origin(stream, y)
                                                    shape:shape
                                                 dataType:MPSDataTypeFloat32];
        MPSGraphTensorData* od = [[MPSGraphTensorData alloc]
            initWithMTLBuffer:(__bridge id<MTLBuffer>)TensorAccess::buffer(out).native()
                        shape:@[ @(result_length) ]
                     dataType:MPSDataTypeFloat32];
        [g.graph runWithMTLCommandQueue:stream.queue()
                                  feeds:@{g.x : xd, g.y : yd}
                       targetOperations:nil
                      resultsDictionary:@{g.result : od}];
    }
}

void dot_kernel(const OpArgs& args, Stream& stream) {
    const Tensor& x = args.inputs[0];
    run_graph(stream, GraphKind::Dot, x, args.inputs[1], args.outputs[0], x.size(0), 1);
}

// Ops hand elementwise kernels contiguous tensors of equal shape, so n is the output's size.
template <GraphKind Kind> void binary_kernel(const OpArgs& args, Stream& stream) {
    const Tensor& out = args.outputs[0];
    run_graph(stream, Kind, args.inputs[0], args.inputs[1], out, out.numel(), out.numel());
}

// The op hands Metal kernels contiguous inputs; a view may still start partway into its buffer,
// which the encoder takes as a byte offset.
void matmul_kernel(const OpArgs& args, Stream& base) {
    auto& stream = static_cast<MetalStream&>(base);
    const Tensor& a = args.inputs[0];
    const Tensor& b = args.inputs[1];
    const Tensor& c = args.outputs[0];
    auto buffer = [](const Tensor& t) {
        return (__bridge id<MTLBuffer>)TensorAccess::buffer(t).native();
    };
    auto bytes = [](const Tensor& t) {
        return static_cast<std::size_t>(t.offset()) * sizeof(float);
    };
    metal::MetalGemmConfig config = metal::metal_gemm_config();
    if (args.tuning.size == 8) { // chosen by the auto-tuner, in matmul_tunable's order
        const auto& v = args.tuning.values;
        config = {v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7]};
    }
    metal::gemm_f32(stream.device(), stream.queue(), buffer(a), bytes(a), buffer(b), bytes(b),
                    buffer(c), bytes(c), a.size(0), b.size(1), a.size(1), config);
}

// Parameters the chosen kernel does not use are 0, so the results file and the dashboard show
// only what matters (MPS uses none; tiled ignores the simdgroups; simdgroup ignores tm and tn).
TuningConfig to_tuning(const metal::MetalGemmConfig& c) {
    TuningConfig config;
    if (c.kernel == 2) {
        config.values = {2, 0, 0, 0, 0, 0, 0, 0};
    } else if (c.kernel == 0) {
        config.values = {0, c.bm, c.bn, c.bk, c.tm, c.tn, 0, 0};
    } else {
        config.values = {c.kernel, c.bm, c.bn, c.bk, 0, 0, c.sg_m, c.sg_n};
    }
    config.size = 8;
    return config;
}

// The kernel, tile sizes and simdgroup layout of the Metal matmul (gemm.hpp) are tunable. The
// kernel variant is a category, so the space has one region per variant:
//   tiled:     bm, bn, bk, tm, tn
//   simdgroup: bm, bn, bk, sg_m, sg_n
//   MPS:       nothing (one point)
// Allowed points are valid configurations (metal::validate) whose tile is at most about twice the
// matrix (more leaves most threads idle), and for simdgroup at most 8 accumulator blocks per
// simdgroup (16 ran at a third of the speed on an M3 Pro) and 64 to 512 threads.
TunableKernel matmul_tunable() {
    TunableKernel t;
    t.name = "matmul";
    t.version = 1;
    t.key_names = {"m", "n", "k"};
    t.key = [](const OpArgs& args) {
        return std::vector<std::int64_t>{args.inputs[0].size(0), args.inputs[1].size(1),
                                         args.inputs[0].size(1)};
    };
    t.params = {"kernel", "bm", "bn", "bk", "tm", "tn", "sg_m", "sg_n"};
    t.defaults = [] { return to_tuning(metal::metal_gemm_config()); };
    t.space = [](const OpArgs&) {
        const metal::MetalGemmConfig d = metal::metal_gemm_config();
        // Not only powers of two: 48 and 96 tiles fit some shapes better (fewer partial tiles).
        const std::vector<std::int64_t> tiles = {8, 16, 32, 48, 64, 96, 128};
        const std::vector<std::int64_t> depths = {8, 16, 32};
        SearchRegion tiled{
            "tiled",
            to_tuning(d.kernel == 0 ? d : metal::MetalGemmConfig{0, 64, 64, 16, 4, 4, 0, 0}),
            {{1, tiles}, {2, tiles}, {3, depths}, {4, {1, 2, 4, 8}}, {5, {1, 2, 4, 8}}}};
        SearchRegion simdgroup{
            "simdgroup",
            to_tuning(d.kernel == 1 ? d : metal::MetalGemmConfig{1, 32, 64, 16, 0, 0, 2, 2}),
            {{1, tiles}, {2, tiles}, {3, depths}, {6, {1, 2, 4}}, {7, {1, 2, 4}}}};
        SearchRegion mps{"MPS", to_tuning(metal::MetalGemmConfig{2, 0, 0, 0, 0, 0, 0, 0}), {}};
        return std::vector<SearchRegion>{simdgroup, tiled, mps};
    };
    t.allowed = [](const OpArgs& args, const TuningConfig& config) {
        const auto& v = config.values;
        const metal::MetalGemmConfig c{v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7]};
        try {
            metal::validate(c);
        } catch (const std::invalid_argument&) {
            return false;
        }
        if (c.kernel == 2) {
            return true;
        }
        const std::int64_t m = args.inputs[0].size(0), n = args.inputs[1].size(1);
        if (c.bm > std::max<std::int64_t>(2 * m, 16) || c.bn > std::max<std::int64_t>(2 * n, 16)) {
            return false;
        }
        if (c.kernel == 1) {
            const std::int64_t blocks = (c.bm / c.sg_m / 8) * (c.bn / c.sg_n / 8);
            const std::int64_t threads = c.sg_m * c.sg_n * 32;
            return blocks >= 1 && blocks <= 8 && threads >= 64 && threads <= 512;
        }
        const std::int64_t threads = (c.bm / c.tm) * (c.bn / c.tn);
        return threads >= 32;
    };
    return t;
}

class MetalBackend final : public Backend {
  public:
    MetalBackend() {
        device_ = MTLCreateSystemDefaultDevice();
        if (device_ != nil) {
            stream_ = std::make_unique<MetalStream>(device_);
            pool_ = std::make_shared<MetalPool>(device_);
        }
    }

    DeviceType type() const override { return DeviceType::Metal; }

    int device_count() const override { return device_ == nil ? 0 : 1; }

    DeviceInfo info(int) const override {
        return {std::string([[device_ name] UTF8String]),
                static_cast<std::size_t>([device_ recommendedMaxWorkingSetSize])};
    }

    std::shared_ptr<Buffer> allocate(int, std::size_t bytes) override {
        return std::make_shared<MetalBuffer>(pool_, bytes);
    }

    MemoryStats memory_stats(int) const override {
        return pool_->counters().snapshot(pool_->cached_bytes());
    }

    void reset_memory_stats(int) override { pool_->counters().reset(); }

    Stream& stream(int) override { return *stream_; }

    void register_kernels(Dispatcher& dispatcher) override {
        constexpr DeviceType metal = DeviceType::Metal;
        dispatcher.register_kernel({OpId::Dot, metal, DType::F32}, dot_kernel);
        dispatcher.register_kernel({OpId::Add, metal, DType::F32}, binary_kernel<GraphKind::Add>);
        dispatcher.register_kernel({OpId::Sub, metal, DType::F32}, binary_kernel<GraphKind::Sub>);
        dispatcher.register_kernel({OpId::Mul, metal, DType::F32}, binary_kernel<GraphKind::Mul>);
        dispatcher.register_kernel({OpId::Div, metal, DType::F32}, binary_kernel<GraphKind::Div>);
        dispatcher.register_kernel({OpId::Matmul, metal, DType::F32}, matmul_kernel);
        dispatcher.register_tunable({OpId::Matmul, metal, DType::F32}, matmul_tunable());
    }

  private:
    id<MTLDevice> device_ = nil;
    std::unique_ptr<MetalStream> stream_;
    std::shared_ptr<MetalPool> pool_;
};

} // namespace

void register_metal_backend(Registry& registry) { registry.add(std::make_unique<MetalBackend>()); }

} // namespace mensurflow::detail

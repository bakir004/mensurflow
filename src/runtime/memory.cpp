// Device copies of storages and the transfer counters. See memory.hpp.
#include "runtime/memory.hpp"

#include "backends/gpu.hpp"

#include "runtime/stream.hpp"

#include "backends/cuda/backend.hpp"
#if MENSURFLOW_HAS_METAL
#include "backends/metal/backend.hpp"
#endif
#if MENSURFLOW_HAS_VULKAN
#include "backends/vulkan/backend.hpp"
#endif

#include <algorithm>
#include <map>
#include <mutex>
#include <stdexcept>
#include <utility>

namespace mensurflow {

// ---- counters and pools ----

// One lock for both, held only for bookkeeping, never while calling into a backend (a backend may call
// back here, e.g. batch_finished from inside its flush).
//
// Never destroyed: a storage freed while the program exits (a global tensor, say) still finds them.
static std::mutex& memory_lock = *new std::mutex;

struct FreeBuffer {
    void* buffer;
    uint64_t last_use;
};

struct DevicePool {
    DeviceStats stats;
    uint64_t next = 1;     // the batch being recorded; batches before it have been submitted
    uint64_t finished = 0; // the GPU has finished every batch up to this one
    std::map<std::pair<size_t, bool>, std::vector<FreeBuffer>> free; // by bytes and read_back (reuse on)
    std::vector<DeviceCopy> dying; // freed, destroyed once the GPU has finished with them (reuse off)
};

static std::map<std::pair<int, int>, DevicePool>& pools = *new std::map<std::pair<int, int>, DevicePool>;

static DevicePool& pool_of(Device device) { return pools[{int(device.kind), device.index}]; }

DeviceStats device_stats(Device device) {
    std::lock_guard<std::mutex> guard(memory_lock);
    return pool_of(device).stats;
}

void reset_device_stats() {
    std::lock_guard<std::mutex> guard(memory_lock);
    for (auto& [device, p] : pools) {
        DeviceStats& s = p.stats;
        const int64_t held = s.held_bytes, pooled = s.pooled_bytes; // what the device holds does not reset
        s = {};
        s.held_bytes = held;
        s.pooled_bytes = pooled;
        s.peak_bytes = held;
    }
}

void count_work(Device device, int64_t commands, int64_t submissions, int64_t waits, int64_t barriers,
                int64_t gpu_ns) {
    std::lock_guard<std::mutex> guard(memory_lock);
    DeviceStats& s = pool_of(device).stats;
    s.commands += commands;
    s.submissions += submissions;
    s.waits += waits;
    s.barriers += barriers;
    s.gpu_ns += gpu_ns;
}

// ---- the backends' memory functions ----

[[noreturn]] static void no_memory(Device device) {
    throw std::logic_error("mensurflow: " + name(device) + " has no device memory in this build");
}

// `read_back`: the values will likely be read by the host (op outputs), which on Vulkan picks host-cached
// memory; inputs prefer device-local memory.
static void* backend_allocate(Device device, size_t bytes, bool read_back) {
    switch (device.kind) {
    case DeviceKind::vulkan:
#if MENSURFLOW_HAS_VULKAN
        return vulkan_allocate(device.index, bytes, read_back);
#endif
    case DeviceKind::metal:
#if MENSURFLOW_HAS_METAL
        return metal_allocate(device.index, bytes);
#endif
    case DeviceKind::cuda:
        return cuda_allocate(device.index, bytes);
    case DeviceKind::cpu:
    case DeviceKind::automatic:
        break;
    }
    (void)read_back;
    no_memory(device);
}

static void backend_release(Device device, void* buffer) {
    switch (device.kind) {
    case DeviceKind::vulkan:
#if MENSURFLOW_HAS_VULKAN
        return vulkan_release(device.index, buffer);
#endif
    case DeviceKind::metal:
#if MENSURFLOW_HAS_METAL
        return metal_release(buffer);
#endif
    case DeviceKind::cuda:
        return cuda_release(device.index, buffer);
    case DeviceKind::cpu:
    case DeviceKind::automatic:
        break;
    }
    no_memory(device);
}

static void backend_upload(Device device, void* buffer, const void* values, size_t bytes) {
    switch (device.kind) {
    case DeviceKind::vulkan:
#if MENSURFLOW_HAS_VULKAN
        return vulkan_upload(buffer, values, bytes);
#endif
    case DeviceKind::metal:
#if MENSURFLOW_HAS_METAL
        return metal_upload(buffer, values, bytes);
#endif
    case DeviceKind::cuda:
        return cuda_upload(device.index, buffer, values, bytes);
    case DeviceKind::cpu:
    case DeviceKind::automatic:
        break;
    }
    no_memory(device);
}

static void backend_download(Device device, const void* buffer, void* values, size_t bytes) {
    switch (device.kind) {
    case DeviceKind::vulkan:
#if MENSURFLOW_HAS_VULKAN
        return vulkan_download(buffer, values, bytes);
#endif
    case DeviceKind::metal:
#if MENSURFLOW_HAS_METAL
        return metal_download(buffer, values, bytes);
#endif
    case DeviceKind::cuda:
        return cuda_download(device.index, buffer, values, bytes);
    case DeviceKind::cpu:
    case DeviceKind::automatic:
        break;
    }
    no_memory(device);
}

// ---- storages ----

static void count_upload(Device device, size_t bytes) {
    std::lock_guard<std::mutex> guard(memory_lock);
    DeviceStats& s = pool_of(device).stats;
    s.uploads += 1;
    s.upload_bytes += int64_t(bytes);
}

static void upload(Device device, void* buffer, const void* values, size_t bytes) {
    if (bytes > 0) {
        backend_upload(device, buffer, values, bytes);
    }
    count_upload(device, bytes);
}

// Destroys buffers for good and stops counting them.
static void destroy(const std::vector<DeviceCopy>& copies) {
    for (const DeviceCopy& c : copies) {
        backend_release(c.device, c.buffer);
    }
    std::lock_guard<std::mutex> guard(memory_lock);
    for (const DeviceCopy& c : copies) {
        pool_of(c.device).stats.held_bytes -= int64_t(c.bytes);
    }
}

// May a free buffer of `bytes` last used in batch `last_use` be written again now? See memory.hpp.
static bool reusable(Device device, const DevicePool& p, size_t bytes, uint64_t last_use, Writer writer) {
    if (last_use <= p.finished) {
        return true; // the GPU is done with it
    }
    if (writer == Writer::host) {
        return false; // a memcpy is not ordered after the GPU's reads
    }
    switch (device.kind) {
    case DeviceKind::vulkan:
        // A barrier orders the write after every earlier use. It costs about 10 µs of GPU time through
        // MoltenVK, more than a small op's kernel, and would chain independent small ops one after another: a
        // buffer of up to 256 KiB gets a new one instead, which the pool keeps, so a loop soon rotates through
        // enough (at most a submission's worth, about 125 ops).
        return bytes > (size_t(256) << 10);
    case DeviceKind::metal:
        return last_use == p.next; // the open command buffer: Metal's hazard tracking orders it
    case DeviceKind::cuda:       // never marked: one stream orders everything
    case DeviceKind::cpu:
    case DeviceKind::automatic:
        break;
    }
    return false;
}

DeviceCopy take_buffer(Device device, size_t bytes, Writer writer) {
    const bool read_back = writer == Writer::gpu;
    {
        std::lock_guard<std::mutex> guard(memory_lock);
        DevicePool& p = pool_of(device);
        auto found = p.free.find({bytes, read_back});
        if (found != p.free.end()) {
            // Prefer a buffer the GPU has finished with: one still read by recorded commands would make this
            // output depend on them (a WAR barrier), tying together ops that were independent. Then any
            // reusable one; the most recently freed first in both, warmest in the caches.
            std::vector<FreeBuffer>& list = found->second;
            size_t pick = list.size();
            for (size_t i = list.size(); i-- > 0;) {
                if (list[i].last_use <= p.finished) {
                    pick = i;
                    break;
                }
                if (pick == list.size() && reusable(device, p, bytes, list[i].last_use, writer)) {
                    pick = i;
                }
            }
            if (pick < list.size()) {
                const FreeBuffer taken = list[pick];
                list.erase(list.begin() + std::ptrdiff_t(pick));
                p.stats.reuses += 1;
                p.stats.pooled_bytes -= int64_t(bytes);
                return {device, taken.buffer, bytes, read_back, taken.last_use};
            }
        }
    }
    void* buffer = backend_allocate(device, bytes, read_back);
    std::lock_guard<std::mutex> guard(memory_lock);
    DeviceStats& s = pool_of(device).stats;
    s.allocations += 1;
    s.allocated_bytes += int64_t(bytes);
    s.held_bytes += int64_t(bytes);
    s.peak_bytes = std::max(s.peak_bytes, s.held_bytes);
    return {device, buffer, bytes, read_back, 0};
}

void mark_used(Device device, std::initializer_list<const Tensor*> tensors) {
    if (device.kind == DeviceKind::cuda) {
        return; // one stream orders everything, and cudaFree waits for the GPU
    }
    std::lock_guard<std::mutex> guard(memory_lock);
    const uint64_t batch = pool_of(device).next;
    for (const Tensor* t : tensors) {
        if (!t) {
            continue;
        }
        for (DeviceCopy& c : t->storage->copies) {
            if (c.device == device) {
                c.last_use = batch;
            }
        }
    }
}

uint64_t batch_submitted(Device device) {
    std::lock_guard<std::mutex> guard(memory_lock);
    return pool_of(device).next++;
}

void batch_finished(Device device, uint64_t batch) {
    std::vector<DeviceCopy> done;
    {
        std::lock_guard<std::mutex> guard(memory_lock);
        DevicePool& p = pool_of(device);
        p.finished = std::max(p.finished, batch);
        std::vector<DeviceCopy> still;
        for (const DeviceCopy& c : p.dying) {
            (c.last_use <= p.finished ? done : still).push_back(c);
        }
        p.dying = std::move(still);
    }
    destroy(done);
}

void release_copies(Storage& s) {
    std::vector<DeviceCopy> now;
    for (const DeviceCopy& c : s.copies) {
        const bool reuse = device_options(c.device).reuse_buffers;
        std::lock_guard<std::mutex> guard(memory_lock);
        DevicePool& p = pool_of(c.device);
        if (reuse) {
            p.free[{c.bytes, c.read_back}].push_back({c.buffer, c.last_use});
            p.stats.pooled_bytes += int64_t(c.bytes);
        } else if (c.last_use <= p.finished) {
            now.push_back(c);
        } else {
            p.dying.push_back(c); // a recorded command may still use it
        }
    }
    s.copies.clear();
    destroy(now);
}

void release_unused_memory(Device device) {
    std::vector<DeviceCopy> unused;
    {
        std::lock_guard<std::mutex> guard(memory_lock);
        for (auto& [key, p] : pools) {
            const Device d = {.kind = DeviceKind(key.first), .index = key.second};
            if (device.kind != DeviceKind::automatic && !(d == device)) {
                continue;
            }
            for (auto& [size, list] : p.free) {
                std::vector<FreeBuffer> busy;
                for (const FreeBuffer& f : list) {
                    if (f.last_use <= p.finished) {
                        unused.push_back({d, f.buffer, size.first, size.second, f.last_use});
                        p.stats.pooled_bytes -= int64_t(size.first);
                    } else {
                        busy.push_back(f);
                    }
                }
                list = std::move(busy);
            }
        }
    }
    destroy(unused);
}

static void* find_copy(const Storage& s, Device device) {
    for (const DeviceCopy& c : s.copies) {
        if (c.device == device) {
            return c.buffer;
        }
    }
    return nullptr;
}

std::byte* host_values(Storage& s) {
    if (!s.host_valid) {
        // Without a host copy the values are on their home device, which made them: wait until it has.
        flush(s.home);
        void* buffer = find_copy(s, s.home);
        if (!buffer) {
            throw std::logic_error("mensurflow: a storage has neither a host copy nor one on " + name(s.home));
        }
        s.host.resize(size_t(s.bytes));
        const size_t bytes = size_t(s.bytes);
        if (bytes > 0) {
            backend_download(s.home, buffer, s.host.data(), bytes);
        }
        s.host_valid = true;
        std::lock_guard<std::mutex> guard(memory_lock);
        DeviceStats& st = pool_of(s.home).stats;
        st.downloads += 1;
        st.download_bytes += int64_t(bytes);
    }
    if (s.home.kind != DeviceKind::cpu) {
        gpu_check_errors(s.home); // an index error in a kernel that made these values
    }
    return s.host.data();
}

bool has_values_on(const Storage& s, Device device) {
    return device.kind == DeviceKind::cpu ? s.host_valid : find_copy(s, device) != nullptr;
}

void* device_buffer(const Tensor& t, Device device) {
    if (void* buffer = find_copy(*t.storage, device)) {
        return buffer;
    }
    throw std::logic_error("mensurflow: internal: a GPU op on " + name(device) +
                           " got an input that is not there; choose_device should have rejected it");
}

void upload_into(const Tensor& t, Device device, const void* values, size_t bytes) {
    upload(device, device_buffer(t, device), values, bytes);
}

void write_device(const Tensor& t, Device device, const void* values, size_t bytes) {
    flush(device); // a pending kernel may still read the old values
    backend_upload(device, device_buffer(t, device), values, bytes);
}

void read_device(const Tensor& t, Device device, void* values, size_t bytes) {
    flush(device);
    backend_download(device, device_buffer(t, device), values, bytes);
}

} // namespace mensurflow

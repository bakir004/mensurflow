// Device identifies where a Tensor's memory lives and where its ops run.
// Naming and parsing are in device.cpp; detection (list_devices, default_device) is in
// device_selection.cpp because it needs the backend registry.
#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace mensurflow {

enum class DeviceType { CPU, CUDA, Metal, Vulkan };

// Value type, cheap to copy. index selects one GPU among several of the same type.
struct Device {
    DeviceType type = DeviceType::CPU;
    int index = 0;
};

inline bool operator==(Device a, Device b) { return a.type == b.type && a.index == b.index; }

inline bool operator!=(Device a, Device b) { return !(a == b); }

// Stable lowercase name ("cpu", "cuda", ...); an invalid value throws invalid_argument.
const char* device_type_name(DeviceType type);

// "cuda:1" style string; index is always printed.
std::string to_string(Device device);

// Parse "cpu", "vulkan", "cuda:1" (case-insensitive). Missing index means 0.
// Used for the MENSURFLOW_DEVICE override. Malformed text throws invalid_argument.
Device parse_device(std::string_view text);

// Devices this build can use right now: a backend compiled in and hardware found. CPU is always
// first. A GPU backend whose driver or library is missing simply does not appear.
std::vector<Device> list_devices();

bool device_available(Device device);

// The device to use when the caller does not choose one. MENSURFLOW_DEVICE ("cuda:0", "cpu")
// overrides everything and throws if it names an unavailable device. Otherwise the first of
// CUDA, Metal, Vulkan, then CPU that is available. Explicit choices never fall back.
Device default_device();

// Counters of a device's command stream since the program started. Vulkan fills all of them. CUDA
// has no batches or barriers and fills dispatches, transfers (copies between host and device) and
// waits. Elsewhere they stay zero.
struct StreamStats {
    std::uint64_t dispatches = 0; // kernels recorded
    std::uint64_t transfers = 0;  // copies, fills, uploads and readbacks recorded
    std::uint64_t submits = 0;    // batches handed to the GPU
    std::uint64_t waits = 0;      // times the host blocked on the GPU
    std::uint64_t barriers = 0;   // barriers between commands
    std::uint64_t barriers_saved = 0; // barriers a barrier-per-command stream would have added
    std::uint64_t levels = 0;     // dependency levels: commands in one level may run together
};

StreamStats stream_stats(Device device);

// Tensor memory of a device (docs/plan/MEMORY_REUSE.md). Counts start at program start or the last
// reset_memory_stats; bytes are what tensors asked for (pools may round them up).
struct MemoryStats {
    std::uint64_t allocations = 0; // tensor buffers handed out
    std::uint64_t reused = 0;      // of those, served from the backend's pool instead of the driver
    std::uint64_t live_bytes = 0;  // held by tensors now
    std::uint64_t peak_bytes = 0;  // the most live_bytes reached
    std::uint64_t cached_bytes = 0; // freed and kept by the pool for reuse (rounded sizes)
};

MemoryStats memory_stats(Device device);
// Zeroes allocations and reused, and sets peak_bytes to live_bytes.
void reset_memory_stats(Device device);

// Blocks until everything queued on the device has finished.
void synchronize(Device device);

// How a GPU stream places barriers between the commands of a batch (docs/plan/SCHEDULING.md):
//   Levels  commands get dependency levels; a barrier only between levels, so commands of one
//           level may run at the same time (default).
//   Serial  a barrier before every command: the older behaviour, kept as the baseline.
// Starts as MENSURFLOW_VULKAN_SCHEDULE ("serial") when set. May change at any time; the change
// applies to commands queued after it. Vulkan only so far.
enum class GpuSchedule { Levels, Serial };
void set_gpu_schedule(GpuSchedule schedule);
GpuSchedule gpu_schedule();
const char* gpu_schedule_name(GpuSchedule schedule); // "levels", "serial"

} // namespace mensurflow

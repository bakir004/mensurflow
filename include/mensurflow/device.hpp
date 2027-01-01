// Public part of the device package: which devices exist, which one runs an op by default, and how
// they are named. The internal part is src/device/device.hpp.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace mensurflow {

// Listed in the order best_device() prefers them, after automatic.
enum class DeviceKind {
    automatic, // "auto": the library picks, per call (see choosing below)
    cuda,
    metal,
    vulkan,
    cpu,
};

struct Device {
    DeviceKind kind = DeviceKind::automatic; // Device{} is auto
    int index = 0;

    bool operator==(const Device&) const = default;
};

Device auto_device(); // the same as Device{}
Device cpu();
// The index-th GPU device, in list_devices() order: the vendor's own API first (CUDA, then Metal), then
// Vulkan as the fallback, at higher indices. On a Mac gpu(0) is metal:0 and gpu(1) vulkan:0, the same
// chip through MoltenVK; with an NVIDIA card gpu(0) is cuda:0. Returns the concrete device; throws,
// listing the GPUs, if there is no such one.
Device gpu(int index = 0);
// One GPU through one API, for when the API matters.
Device cuda(int index = 0);
Device metal(int index = 0);
Device vulkan(int index = 0);

std::string name(Device device);              // "auto", "cpu", "cuda:0", "metal:0", "vulkan:0"
std::string to_string(Device device);         // the same as name()
const char* kind_name(DeviceKind kind);       // "auto", "cuda", "metal", "vulkan", "cpu"
Device parse_device(const std::string& text); // the inverse of name(); "cuda" means "cuda:0", "gpu:1" gpu(1)

std::vector<Device> list_devices(); // every device this machine and build can run on, best first
bool is_available(Device device);
bool device_available(Device device); // the same as is_available()
std::string description(Device device); // the hardware's name, e.g. "Apple M3 Pro"; throws if not available
Device best_device(); // the first of list_devices(): cuda, then metal, then vulkan, then cpu

// The device of a call: the call's own device (e.g. gemm(..., {.device = mf::cpu()})), else (auto) the
// device its inputs are on. Ops never move values, so every input must be on that device already
// (include/mensurflow/tensor.hpp: only to() moves them); an input elsewhere is an error naming the fix.
//
// The default device does not change where an op runs: it is where a program chooses to move its data,
// to(x, mf::default_device()), set by set_default_device() or --device. auto when unset.
Device default_device();
void set_default_device(Device device); // auto resets it; throws if the device is not available

// How a GPU runs the ops recorded on it. Set it when the program starts, before the device's first op
// (configure() or init()'s flags); a change applies from the device's next submission.
struct DeviceOptions {
    // The scheduler: put a barrier only where a command reads or overwrites what an earlier one writes or
    // reads, so independent commands run together. Off: a barrier before every command, so they run one
    // at a time, in order. Used on Vulkan; Metal's driver tracks hazards itself, and CUDA runs one stream.
    bool schedule = true;
    // Reusing buffers: a buffer freed when its last tensor dies goes to a free list, by size, and the next
    // tensor of that size on the device takes it instead of allocating; a GPU op may take it even while
    // earlier commands still read it, ordered by a barrier (on Vulkan only a buffer over 256 KiB: for a
    // small op the barrier costs more than a new buffer, which the pool then keeps). Off: every tensor gets
    // a new buffer, and a freed one is destroyed once the GPU has finished with it. Used on Vulkan, Metal
    // and CUDA.
    bool reuse_buffers = true;
};
void configure(Device device, DeviceOptions options); // auto: every device
DeviceOptions device_options(Device device);

// What one device did, counted since the program started or since reset_device_stats().
//   - Transfers: an upload is host -> device, a download device -> host. A loop whose tensors stay on the
//     GPU uploads its inputs once and downloads only what the host reads.
//   - Work: an op records commands and returns without waiting; a submission sends the recorded commands
//     to the GPU; a wait is the host stopping until the GPU has finished (a host read or synchronize());
//     a barrier makes the commands after it wait for those before it (DeviceOptions::schedule).
//   - Memory: an allocation is a new device buffer; a reuse is a buffer taken from the free list instead
//     (DeviceOptions::reuse_buffers). held_bytes is every buffer the device holds now, pooled_bytes the part
//     of it that is free for reuse (neither resets); peak_bytes is the most it held at once since the reset.
struct DeviceStats {
    int64_t uploads = 0, upload_bytes = 0;
    int64_t downloads = 0, download_bytes = 0;
    int64_t commands = 0, submissions = 0, waits = 0, barriers = 0;
    int64_t gpu_ns = 0; // time the GPU spent on finished submissions, first command's start to last one's end
                        // (Vulkan and Metal; 0 where the GPU has no timestamps)
    int64_t allocations = 0, allocated_bytes = 0, reuses = 0;
    int64_t held_bytes = 0, pooled_bytes = 0, peak_bytes = 0;
};
DeviceStats device_stats(Device device);
void reset_device_stats(); // every device

// Waits until `device` has finished every op recorded so far; auto waits for every device. Ops on a GPU
// return before the GPU has run them, so time GPU work up to a synchronize() or a host read.
void synchronize(Device device = {});

// Destroys the buffers the device keeps for reuse that the GPU no longer needs, giving the memory back;
// auto: every device. Like torch.cuda.empty_cache().
void release_unused_memory(Device device = {});

// Reads the library's own command-line flags and ignores the rest, so a program can pass its argv
// straight through. Today: --device <name> (or --device=<name>), which sets the default device;
// --no-schedule and --no-reuse, which turn the scheduler and buffer reuse off on every device; and the
// tuning flags in mensurflow/tuning.hpp (--autotune, --tune-method, --tune-points, --tune-seconds,
// --tuning-file).
void init(int argc, char** argv);

} // namespace mensurflow

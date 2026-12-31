// Public part of the device package: which devices exist, which one runs an op by default, and how
// they are named. The internal part is src/device/device.hpp.
#pragma once

#include <string>
#include <vector>

namespace mensurflow {

// Listed in the order best_device() prefers them, after none.
enum class DeviceKind {
    none, // not set: the library decides
    cuda,
    metal,
    vulkan,
    cpu,
};

struct Device {
    DeviceKind kind = DeviceKind::none;
    int index = 0;

    bool operator==(const Device&) const = default;
};

Device cpu();
Device cuda(int index = 0);
Device metal(int index = 0);
Device vulkan(int index = 0);

std::string name(Device device);         // "cpu", "cuda:0", "metal:0", "vulkan:0"; "none" when not set
Device parse_device(const std::string& text); // the inverse of name(); "cuda" means "cuda:0"

std::vector<Device> list_devices(); // every device this machine and build can run on, best first
bool is_available(Device device);
std::string description(Device device); // the hardware's name, e.g. "Apple M3 Pro"; throws if not available
Device best_device(); // the first of list_devices(): cuda, then metal, then vulkan, then cpu

// The device ops run on when neither the call nor the data decides: best_device() until it is set.
Device default_device();
void set_default_device(Device device); // throws if the device is not available

// Reads the library's own command-line flags and ignores the rest, so a program can pass its argv
// straight through. Today: --device <name> (or --device=<name>), which sets the default device.
void init(int argc, char** argv);

} // namespace mensurflow

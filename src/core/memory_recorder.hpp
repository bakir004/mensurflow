// Hooks Storage calls so begin_memory_recording sees every tensor allocation (memory_plan.hpp).
#pragma once

#include "mensurflow/device.hpp"

#include <cstdint>

namespace mensurflow::detail {

// The tensor's number in the recording, or 0 when nothing records this device.
std::uint64_t record_allocation(Device device, std::uint64_t bytes);
void record_free(std::uint64_t tensor, std::uint64_t bytes);

} // namespace mensurflow::detail

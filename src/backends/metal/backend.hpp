// The Metal package (macOS only). Today only detection; the backend comes later (docs/FINAL_PLAN.md).
#pragma once

#include <string>
#include <vector>

namespace mensurflow {

// The name of every Metal device, in MTLCopyAllDevices() order, so metal:i is entry i.
std::vector<std::string> metal_detect();

} // namespace mensurflow

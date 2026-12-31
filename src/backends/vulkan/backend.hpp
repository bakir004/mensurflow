// The Vulkan package. Today only detection; the backend comes later (docs/FINAL_PLAN.md).
#pragma once

#include <string>
#include <vector>

namespace mensurflow {

// The name of every Vulkan GPU, in vkEnumeratePhysicalDevices() order, so vulkan:i is GPU i. Devices of
// type CPU (llvmpipe, SwiftShader) are skipped: the cpu device already runs on that hardware, faster.
// Empty without a Vulkan loader.
std::vector<std::string> vulkan_detect();

} // namespace mensurflow

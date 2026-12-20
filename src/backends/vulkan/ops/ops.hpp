// Registration of the Vulkan kernels, one function per op file in this directory.
#pragma once

#include "backends/vulkan/core/device.hpp"
#include "core/dispatcher.hpp"

namespace mensurflow::vk {

// `limits` holds the smallest limits of all Vulkan devices, so a tuned setting is valid on each.
void register_matmul(detail::Dispatcher& dispatcher, const DeviceCaps& limits);

// dot, scal, asum, nrm2 and copy (ops/level1.cpp).
void register_level1(detail::Dispatcher& dispatcher);

// matvec, gemv and ger (ops/level2.cpp).
void register_level2(detail::Dispatcher& dispatcher);

} // namespace mensurflow::vk

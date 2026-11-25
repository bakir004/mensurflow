// Registers the CPU kernels of register_reduction_conv.cpp; called from the CPU backend.
#pragma once

#include "core/dispatcher.hpp"

namespace mensurflow::detail {

void register_reduction_conv_kernels(Dispatcher& dispatcher);

} // namespace mensurflow::detail

#include "backend.hpp"
#include "context.hpp"

#include <vector>

namespace mensurflow {

std::vector<std::string> metal_detect() {
    std::vector<std::string> names;
    @autoreleasepool {
        NSArray<id<MTLDevice>>* devices = MTLCopyAllDevices(); // released by ARC
        for (id<MTLDevice> device in devices) {
            names.push_back(device.name.UTF8String);
        }
    }
    return names;
}

MetalContext& metal_context(int index) {
    // Created on first use, for every device at once; a function-local static is initialized only once,
    // even with several threads. A deque, since a context (with its mutex) cannot move. Never destroyed:
    // storages freed while the program exits still release their buffers.
    static std::deque<MetalContext>& contexts = *[] {
        auto* all = new std::deque<MetalContext>;
        for (id<MTLDevice> device in MTLCopyAllDevices()) {
            MetalContext& ctx = all->emplace_back();
            ctx.index = int(all->size()) - 1;
            ctx.device = device;
            ctx.queue = [device newCommandQueue];
            ctx.simdgroup_matrix = [device supportsFamily:MTLGPUFamilyApple7];
        }
        return all;
    }();
    return contexts[size_t(index)];
}

} // namespace mensurflow

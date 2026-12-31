#include "backend.hpp"

#import <Metal/Metal.h>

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

} // namespace mensurflow

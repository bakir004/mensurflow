// Device memory for src/runtime/memory.cpp. A storage's copy is an MTLBuffer in shared storage mode (CPU and
// GPU see the same memory on Apple silicon), held as a retained void*.
#include "backends/metal/backend.hpp"
#include "backends/metal/context.hpp"

#include <cstring>
#include <stdexcept>
#include <string>

namespace mensurflow {

void* metal_allocate(int index, size_t bytes) {
    id<MTLBuffer> buffer = [metal_context(index).device newBufferWithLength:(bytes == 0 ? 4 : bytes)
                                                                     options:MTLResourceStorageModeShared];
    if (!buffer) {
        throw std::runtime_error("mensurflow: metal:" + std::to_string(index) + ": could not allocate " +
                                 std::to_string(bytes) + " bytes");
    }
    return (__bridge_retained void*)buffer;
}

void metal_release(void* buffer) {
    id<MTLBuffer> released = (__bridge_transfer id<MTLBuffer>)buffer; // ARC releases it at the end of scope
    (void)released;
}

void metal_upload(void* buffer, const void* values, size_t bytes) {
    std::memcpy([(__bridge id<MTLBuffer>)buffer contents], values, bytes);
}

void metal_download(const void* buffer, void* values, size_t bytes) {
    std::memcpy(values, [(__bridge id<MTLBuffer>)buffer contents], bytes);
}

id<MTLBuffer> metal_buffer(void* buffer) { return (__bridge id<MTLBuffer>)buffer; }

} // namespace mensurflow

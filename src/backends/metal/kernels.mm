// Our own Metal kernels: compiling MSL, caching pipelines, encoding a dispatch. See context.hpp.
#include "backends/metal/context.hpp"

#include <stdexcept>
#include <string>

namespace mensurflow {

static id<MTLLibrary> library_of(MetalContext& ctx, const char* name, const std::string& source) {
    auto found = ctx.libraries.find(name);
    if (found != ctx.libraries.end()) {
        return found->second;
    }
    MTLCompileOptions* options = [MTLCompileOptions new];
    if (@available(macOS 15.0, *)) {
        options.mathMode = MTLMathModeSafe;
    } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        options.fastMathEnabled = NO;
#pragma clang diagnostic pop
    }
    NSError* error = nil;
    id<MTLLibrary> library = [ctx.device newLibraryWithSource:[NSString stringWithUTF8String:source.c_str()]
                                                      options:options
                                                        error:&error];
    if (!library) {
        throw std::runtime_error(std::string("mensurflow: metal:") + std::to_string(ctx.index) + ": compiling " + name +
                                 " failed: " + (error ? error.localizedDescription.UTF8String : "no message"));
    }
    ctx.libraries[name] = library;
    return library;
}

id<MTLComputePipelineState> metal_pipeline(MetalContext& ctx, const char* library, const std::string& source,
                                           const char* function, const std::vector<uint32_t>& constants) {
    std::string key = std::string(library) + "/" + function;
    for (uint32_t c : constants) {
        key += "/" + std::to_string(c);
    }
    auto found = ctx.pipelines.find(key);
    if (found != ctx.pipelines.end()) {
        return found->second;
    }
    MTLFunctionConstantValues* values = [MTLFunctionConstantValues new];
    for (size_t i = 0; i < constants.size(); ++i) {
        const uint32_t value = constants[i];
        [values setConstantValue:&value type:MTLDataTypeUInt atIndex:i];
    }
    NSError* error = nil;
    id<MTLFunction> f = [library_of(ctx, library, source) newFunctionWithName:[NSString stringWithUTF8String:function]
                                                               constantValues:values
                                                                        error:&error];
    id<MTLComputePipelineState> pipeline = f ? [ctx.device newComputePipelineStateWithFunction:f error:&error] : nil;
    if (!pipeline) {
        throw std::runtime_error(std::string("mensurflow: metal:") + std::to_string(ctx.index) + ": " + function +
                                 ": " + (error ? error.localizedDescription.UTF8String : "no such function"));
    }
    ctx.pipelines[key] = pipeline;
    return pipeline;
}

void metal_dispatch(MetalContext& ctx, id<MTLComputePipelineState> pipeline, std::initializer_list<id<MTLBuffer>> buffers,
                    const void* bytes, size_t size, MTLSize groups, MTLSize threads) {
    id<MTLComputeCommandEncoder> encoder = [metal_commands(ctx) computeCommandEncoder];
    [encoder setComputePipelineState:pipeline];
    NSUInteger index = 0;
    for (id<MTLBuffer> b : buffers) {
        [encoder setBuffer:b offset:0 atIndex:index++];
    }
    if (size > 0) {
        [encoder setBytes:bytes length:size atIndex:index];
    }
    [encoder dispatchThreadgroups:groups threadsPerThreadgroup:threads];
    [encoder endEncoding];
}

} // namespace mensurflow

// Our own CUDA kernels: NVRTC, the driver API, compiling and launching. See context.hpp.
#include "backends/cuda/context.hpp"

#include "device/device.hpp"

#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace mensurflow {

static CudaKernelFunctions load_kernel_functions(bool& ok) {
    CudaKernelFunctions f;
    void* nvrtc = open_library({"libnvrtc.so.13", "libnvrtc.so.12", "libnvrtc.so.11.2", "libnvrtc.so",
                                "nvrtc64_130_0.dll", "nvrtc64_120_0.dll", "nvrtc64_112_0.dll"});
    void* driver = open_library({"libcuda.so.1", "libcuda.so", "nvcuda.dll"});
    ok = nvrtc && driver;
    if (!ok) {
        return f;
    }
    auto load = [&ok](auto& function, void* library, const char* name) {
        function = reinterpret_cast<std::remove_reference_t<decltype(function)>>(find_symbol(library, name));
        ok = ok && function;
    };
    load(f.nvrtcCreateProgram, nvrtc, "nvrtcCreateProgram");
    load(f.nvrtcCompileProgram, nvrtc, "nvrtcCompileProgram");
    load(f.nvrtcGetPTXSize, nvrtc, "nvrtcGetPTXSize");
    load(f.nvrtcGetPTX, nvrtc, "nvrtcGetPTX");
    load(f.nvrtcGetProgramLogSize, nvrtc, "nvrtcGetProgramLogSize");
    load(f.nvrtcGetProgramLog, nvrtc, "nvrtcGetProgramLog");
    load(f.nvrtcDestroyProgram, nvrtc, "nvrtcDestroyProgram");
    load(f.cuModuleLoadData, driver, "cuModuleLoadData");
    load(f.cuModuleGetFunction, driver, "cuModuleGetFunction");
    load(f.cuLaunchKernel, driver, "cuLaunchKernel");
    return f;
}

const CudaKernelFunctions* cuda_kernel_functions() {
    static bool ok = false;
    static const CudaKernelFunctions functions = load_kernel_functions(ok);
    return ok ? &functions : nullptr;
}

static const CudaKernelFunctions& kernel_functions(const CudaContext& ctx) {
    const CudaKernelFunctions* k = cuda_kernel_functions();
    if (!k) {
        throw std::runtime_error("mensurflow: " + ctx.name +
                                 ": our CUDA kernels need NVRTC and the driver library (libnvrtc, libcuda); "
                                 "install the CUDA toolkit's runtime libraries");
    }
    return *k;
}

// PTX for `source`, or a runtime_error with NVRTC's log.
static std::string compile(const CudaContext& ctx, const CudaKernelFunctions& k, const char* module,
                           const std::string& source) {
    void* program = nullptr;
    if (k.nvrtcCreateProgram(&program, source.c_str(), module, 0, nullptr, nullptr) != 0) {
        throw std::runtime_error("mensurflow: " + ctx.name + ": nvrtcCreateProgram failed for " + module);
    }
    const char* options[] = {"--std=c++14"};
    const int status = k.nvrtcCompileProgram(program, 1, options);
    size_t size = 0;
    std::string text;
    if (status != 0) {
        k.nvrtcGetProgramLogSize(program, &size);
        text.resize(size);
        k.nvrtcGetProgramLog(program, text.data());
        k.nvrtcDestroyProgram(&program);
        throw std::runtime_error("mensurflow: " + ctx.name + ": compiling " + module + " failed:\n" + text);
    }
    k.nvrtcGetPTXSize(program, &size);
    text.resize(size);
    k.nvrtcGetPTX(program, text.data());
    k.nvrtcDestroyProgram(&program);
    return text;
}

void* cuda_kernel(CudaContext& ctx, const char* module, const std::string& source, const char* function) {
    const std::string key = std::string(module) + "/" + function;
    auto found = ctx.kernels.find(key);
    if (found != ctx.kernels.end()) {
        return found->second;
    }
    const CudaKernelFunctions& k = kernel_functions(ctx);
    void* loaded = nullptr;
    const std::string module_key = std::string(module) + "/";
    auto existing = ctx.kernels.find(module_key); // the module itself, under "<module>/"
    if (existing != ctx.kernels.end()) {
        loaded = existing->second;
    } else {
        cuda_check(ctx, ctx.cuda->cudaSetDevice(ctx.index), "cudaSetDevice");
        const std::string ptx = compile(ctx, k, module, source);
        if (k.cuModuleLoadData(&loaded, ptx.c_str()) != 0) {
            throw std::runtime_error("mensurflow: " + ctx.name + ": cuModuleLoadData failed for " + module);
        }
        ctx.kernels[module_key] = loaded;
    }
    void* f = nullptr;
    if (k.cuModuleGetFunction(&f, loaded, function) != 0) {
        throw std::runtime_error("mensurflow: " + ctx.name + ": no kernel " + function + " in " + module);
    }
    ctx.kernels[key] = f;
    return f;
}

void cuda_launch(const CudaContext& ctx, void* kernel, unsigned groups, unsigned threads, std::initializer_list<void*> arguments,
                 unsigned shared_bytes) {
    std::vector<void*> pointers(arguments);
    const int status = kernel_functions(ctx).cuLaunchKernel(kernel, groups, 1, 1, threads, 1, 1, shared_bytes, nullptr,
                                                            pointers.data(), nullptr);
    if (status != 0) {
        throw std::runtime_error("mensurflow: " + ctx.name + ": cuLaunchKernel failed (CUresult " + std::to_string(status) +
                                 ")");
    }
}

} // namespace mensurflow

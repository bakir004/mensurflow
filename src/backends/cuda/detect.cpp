// Detection through the CUDA driver API (libcuda), loaded at run time, so building needs no CUDA SDK.
#include "backend.hpp"

#include "device/device.hpp"

namespace mensurflow {

std::vector<std::string> cuda_detect() {
    void* library = open_library({"libcuda.so.1", "libcuda.so", "nvcuda.dll"});
    if (!library) {
        return {};
    }
    // The few driver functions we need. CUresult is an int (0 = success), CUdevice an int.
    using Init = int (*)(unsigned flags);
    using GetCount = int (*)(int* count);
    using Get = int (*)(int* device, int ordinal);
    using GetName = int (*)(char* name, int length, int device);
    auto init = reinterpret_cast<Init>(find_symbol(library, "cuInit"));
    auto get_count = reinterpret_cast<GetCount>(find_symbol(library, "cuDeviceGetCount"));
    auto get = reinterpret_cast<Get>(find_symbol(library, "cuDeviceGet"));
    auto get_name = reinterpret_cast<GetName>(find_symbol(library, "cuDeviceGetName"));
    if (!init || !get_count || !get || !get_name || init(0) != 0) {
        return {}; // a driver without a usable GPU fails cuInit
    }
    int count = 0;
    if (get_count(&count) != 0) {
        return {};
    }
    std::vector<std::string> names;
    for (int i = 0; i < count; ++i) {
        char name[256] = {};
        int device = 0;
        if (get(&device, i) != 0 || get_name(name, int(sizeof(name)), device) != 0) {
            return names; // keep cuda:i equal to CUDA device i: stop at the first failure
        }
        names.push_back(name);
    }
    return names;
}

} // namespace mensurflow

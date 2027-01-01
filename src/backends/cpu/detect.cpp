#include "backend.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <thread>

#if defined(__APPLE__)
#include <sys/sysctl.h>
#elif defined(__linux__)
#include <fstream>
#elif defined(_WIN32)
#include <windows.h> // NOMINMAX and WIN32_LEAN_AND_MEAN come from the build
#endif

namespace mensurflow {

static std::string read_cpu_name() {
#if defined(__APPLE__)
    char text[256] = {};
    size_t size = sizeof(text);
    if (sysctlbyname("machdep.cpu.brand_string", text, &size, nullptr, 0) == 0 && text[0] != '\0') {
        return text;
    }
#elif defined(__linux__)
    // x86 has "model name"; many ARM kernels have no name line at all.
    std::ifstream cpuinfo("/proc/cpuinfo");
    for (std::string line; std::getline(cpuinfo, line);) {
        if (line.rfind("model name", 0) == 0) {
            const size_t colon = line.find(':');
            if (colon != std::string::npos && colon + 2 <= line.size()) {
                return line.substr(colon + 2);
            }
        }
    }
#elif defined(_WIN32)
    char text[256] = {};
    DWORD size = sizeof(text);
    if (RegGetValueA(HKEY_LOCAL_MACHINE, "HARDWARE\\DESCRIPTION\\System\\CentralProcessor\\0",
                     "ProcessorNameString", RRF_RT_REG_SZ, nullptr, text, &size) == ERROR_SUCCESS) {
        return text;
    }
#endif
    return "CPU";
}

// Both are asked on every op (the parameter lists, the tuning file's machine name), and both ask the OS
// (a sysctl each on macOS), so they are read once: the hardware does not change while the program runs.
std::string cpu_name() {
    static const std::string name = read_cpu_name();
    return name;
}

int cpu_threads() {
    static const int threads = [] {
        const unsigned found = std::thread::hardware_concurrency(); // 0 when unknown
        return found == 0 ? 1 : int(found);
    }();
    return threads;
}

int cpu_default_threads(int64_t work, int64_t per_thread) {
    return int(std::clamp<int64_t>(work / per_thread, 1, cpu_threads()));
}

int threads_for(const Kernel& how, int64_t work, int64_t per_thread) {
    if (how.threads < 0 || how.threads > cpu_threads()) {
        throw std::invalid_argument("mensurflow: threads = " + std::to_string(how.threads) +
                                    " is not allowed; allowed values: 1 to " + std::to_string(cpu_threads()) +
                                    " (or 0: the library chooses)");
    }
    return how.threads > 0 ? how.threads : cpu_default_threads(work, per_thread);
}

bool simd_for(const Kernel& how) { return how.simd != Toggle::off; }

} // namespace mensurflow

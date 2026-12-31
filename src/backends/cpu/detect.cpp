#include "backend.hpp"

#include <string>
#include <thread>

#if defined(__APPLE__)
#include <sys/sysctl.h>
#elif defined(__linux__)
#include <fstream>
#elif defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif

namespace mensurflow {

std::string cpu_name() {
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

int cpu_threads() {
    const unsigned threads = std::thread::hardware_concurrency(); // 0 when unknown
    return threads == 0 ? 1 : int(threads);
}

} // namespace mensurflow

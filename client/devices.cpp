// Lists every device mensurflow can run on, best first, and which one ops use by default.
// Try: devices --device cpu
#include <mensurflow.hpp>

#include <cstdio>

namespace mf = mensurflow;

int main(int argc, char** argv) {
    mf::init(argc, argv);

    std::printf("devices, best first:\n");
    for (mf::Device device : mf::list_devices()) {
        std::printf("  %-10s %s\n", mf::name(device).c_str(), mf::description(device).c_str());
    }
    std::printf("best:    %s\n", mf::name(mf::best_device()).c_str());
    std::printf("default: %s\n", mf::name(mf::default_device()).c_str());
}

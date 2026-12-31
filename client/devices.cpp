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
    const mf::Device fallback = mf::default_device();
    std::printf("default: %s%s\n", mf::name(fallback).c_str(),
                fallback == mf::auto_device() ? " (each call: the tuning file's device, else the best)" : "");
}

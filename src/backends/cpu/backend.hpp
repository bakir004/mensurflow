// The CPU package. Today only detection; the kernels come next.
#pragma once

#include <string>

namespace mensurflow {

std::string cpu_name(); // e.g. "Apple M3 Pro", "AMD Ryzen 9 5900X 12-Core Processor"; "CPU" if unknown
int cpu_threads();      // hardware threads

} // namespace mensurflow

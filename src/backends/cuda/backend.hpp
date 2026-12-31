// The CUDA package. Today only detection; the backend comes later (docs/FINAL_PLAN.md).
#pragma once

#include <string>
#include <vector>

namespace mensurflow {

// The name of every CUDA device, in CUDA's order, so cuda:i is CUDA device i. Empty without a driver.
std::vector<std::string> cuda_detect();

} // namespace mensurflow

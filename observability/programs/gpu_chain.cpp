// C = A B, then E = C D, with C staying on the device: only A, B and D go up and only E comes
// back. On a Vulkan device the trace shows every allocation, upload, recorded dispatch, barrier,
// submit, wait and readback.
#include "registry.hpp"

#include <algorithm>
#include <cmath>

using namespace mensurflow;
using observe::random_tensor;

MF_PROGRAM_ON(gpu_chain, "C = A B, then E = C D; C never leaves the GPU", "vulkan") {
    const Device cpu{DeviceType::CPU, 0};
    const Execution e = ctx.execution;
    // A, B and D start on the host. Their shapes are not multiples of the GPU's 64 x 64 tiles, so
    // every product has partial tiles.
    const Tensor A_host = random_tensor({512, 300}, 11, cpu);
    const Tensor B_host = random_tensor({300, 384}, 12, cpu);
    const Tensor D_host = random_tensor({384, 200}, 13, cpu);
    std::vector<float> result;
    ctx.begin();
    for (int i = 0; i < ctx.iterations; ++i) {
        Tensor A = A_host.to(ctx.device); // host -> GPU: the only uploads
        Tensor B = B_host.to(ctx.device);
        Tensor D = D_host.to(ctx.device);
        Tensor C = matmul(A, B, e);    // C = A B: recorded, stays on the GPU
        Tensor E = matmul(C, D, e);    // E = C D: reads C in place, no copy
        result = E.to_vector<float>(); // GPU -> host: the only readback
    }
    ctx.end();
    // Outside the measured part: the same chain on the CPU.
    const std::vector<float> want = matmul(matmul(A_host, B_host), D_host).to_vector<float>();
    double max_error = 0, max_value = 0;
    for (std::size_t i = 0; i < want.size(); ++i) {
        max_error = std::max(max_error, std::abs(static_cast<double>(result[i]) - want[i]));
        max_value = std::max(max_value, std::abs(static_cast<double>(want[i])));
    }
    ctx.check(max_error, max_value, want.size());
}

// Explicit data movement and parallel GPU work, in one small program.
//
// Moves: every transfer is a line of this file. The inputs go up with .to(device), the results come
// back with to_vector, and nothing else moves: the ops run with Execution::Auto, which runs them
// where their inputs live (mensurflow/transfer.hpp). `.to()` to the device a tensor is already on is
// free (the same memory comes back). The page's stat cards count the moves.
//
// Parallel work: four heads, each two products, written head after head:
//     h0 = x W0,  y0 = h0 V0,   h1 = x W1,  y1 = h1 V1,   ...
// Each y depends on its own h only. On Vulkan the stream gives every command a dependency level and
// puts a barrier only between levels (src/backends/vulkan/core/stream.hpp), so the GPU runs
//     level 0: h0 h1 h2 h3      | barrier |      level 1: y0 y1 y2 y3
// one barrier instead of seven. The GPU row of the trace shows the four heads overlapping, and the
// cards show the levels and the barriers saved. MENSURFLOW_VULKAN_SCHEDULE=serial puts the barrier
// back before every command, to compare.
#include "registry.hpp"

#include <algorithm>
#include <cmath>

using namespace mensurflow;
using observe::random_tensor;

MF_PROGRAM_ON(explicit_branches,
              "Four independent heads: explicit .to() moves, GPU runs the heads side by side",
              "vulkan") {
    constexpr int heads = 4;
    const Device cpu{DeviceType::CPU, 0};
    const Device gpu = ctx.device;

    // Host data, prepared outside the measured part.
    const Tensor x_host = random_tensor({256, 192}, 21, cpu);
    std::vector<Tensor> w_host, v_host;
    for (int i = 0; i < heads; ++i) {
        w_host.push_back(random_tensor({192, 160}, 30 + i, cpu));
        v_host.push_back(random_tensor({160, 128}, 40 + i, cpu));
    }

    // Weights go up once, before the loop: an explicit, visible upload.
    std::vector<Tensor> w, v;
    for (int i = 0; i < heads; ++i) {
        w.push_back(w_host[i].to(gpu));
        v.push_back(v_host[i].to(gpu));
    }
    synchronize(gpu);
    const StreamStats before = stream_stats(gpu);

    std::vector<std::vector<float>> results(heads);
    ctx.begin();
    for (int it = 0; it < ctx.iterations; ++it) {
        const Tensor x = x_host.to(gpu); // host -> GPU: the one upload per iteration
        const Tensor same = x.to(gpu);   // already there: no copy, same memory
        std::vector<Tensor> y;
        for (int i = 0; i < heads; ++i) {
            const Tensor h = matmul(same, w[i]); // Auto: runs on the GPU, where x and w are
            y.push_back(matmul(h, v[i]));        // depends on this head's h only
        }
        for (int i = 0; i < heads; ++i) {
            results[i] = y[i].to_vector<float>(); // GPU -> host: the readbacks
        }
    }
    ctx.end();

    const StreamStats after = stream_stats(gpu);
    ctx.metric("GPU submits", double(after.submits - before.submits));
    ctx.metric("dependency levels", double(after.levels - before.levels));
    ctx.metric("barriers", double(after.barriers - before.barriers));
    ctx.metric("barriers saved", double(after.barriers_saved - before.barriers_saved));

    // Outside the measured part: the same heads on the CPU.
    double max_error = 0, max_value = 0;
    std::size_t elements = 0;
    for (int i = 0; i < heads; ++i) {
        const std::vector<float> want =
            matmul(matmul(x_host, w_host[i]), v_host[i]).to_vector<float>();
        for (std::size_t j = 0; j < want.size(); ++j) {
            max_error = std::max(max_error, std::abs(double(results[i][j]) - want[j]));
            max_value = std::max(max_value, std::abs(double(want[j])));
        }
        elements += want.size();
    }
    ctx.check(max_error, max_value, elements);
}

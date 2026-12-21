// Online auto-tuning in a plain program: no Algorithm, no lambda, no tune() call.
//
//   ./online_autotune --mf-autotune      first run: searches while it runs (slow at first), saves
//   ./online_autotune                    later runs: read the results, nothing is measured
//   ./online_autotune --device vulkan    the same on a GPU (default: the CPU)
//
// Prints the time of each epoch and what the tuner did; with --mf-autotune the first epochs are
// slower (every call of an unfinished search is synchronized and timed) and the later ones match or
// beat a run without tuning once the searches have finished.
#include "mensurflow/mensurflow.hpp"

#include <chrono>
#include <cstring>
#include <iostream>
#include <vector>

namespace mf = mensurflow;

namespace {

mf::Tensor random_tensor(mf::Shape shape, std::uint32_t seed, mf::Device device) {
    std::vector<float> v(static_cast<std::size_t>(mf::numel(shape)));
    for (float& x : v) {
        seed = seed * 1664525u + 1013904223u;
        x = (static_cast<float>(seed >> 8) / 16777216.0f - 0.5f) * 0.1f;
    }
    return mf::Tensor::from_vector(v, shape).to(device); // the one explicit upload per tensor
}

} // namespace

int main(int argc, char** argv) {
    mf::init(argc, argv); // takes --mf-autotune / --mf-tuning-file out of argv

    mf::Device device{mf::DeviceType::CPU, 0};
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::strcmp(argv[i], "--device") == 0) {
            device = mf::parse_device(argv[i + 1]);
        }
    }
    std::cout << "device " << mf::to_string(device) << ", autotune "
              << mf::autotune_mode_name(mf::autotune_options().mode) << ", results in "
              << mf::autotune_options().file << "\n";

    // The matmuls of a three-layer network's forward pass on a batch, the shapes a training loop
    // repeats (activations left out: not every GPU backend has them yet, and Auto never moves data).
    const mf::Tensor x = random_tensor({512, 784}, 1, device);
    const mf::Tensor w1 = random_tensor({784, 512}, 2, device);
    const mf::Tensor w2 = random_tensor({512, 256}, 3, device);
    const mf::Tensor w3 = random_tensor({256, 10}, 4, device);

    for (int epoch = 0; epoch < 8; ++epoch) {
        const auto start = std::chrono::steady_clock::now();
        for (int step = 0; step < 50; ++step) {
            const mf::Tensor h1 = mf::matmul(x, w1);
            const mf::Tensor h2 = mf::matmul(h1, w2);
            const mf::Tensor out = mf::matmul(h2, w3);
            if (step == 49) {
                out.to_vector<float>(); // read the last result: waits for the device
            }
        }
        const double ms = std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - start)
                              .count();
        const mf::AutotuneStats s = mf::autotune_stats();
        std::cout << "epoch " << epoch << ": " << ms << " ms   (tuned calls applied " << s.applied
                  << ", candidates run " << s.candidates << ", searches finished " << s.finished
                  << "/" << s.searches << ", candidates measured " << s.points_measured << "/"
                  << s.points_planned << ", results loaded " << s.loaded << ")\n";
    }
    return 0;
}

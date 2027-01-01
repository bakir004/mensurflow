// Moving data between the host and a GPU, explicitly. Only mf::to() moves values to a device; an op
// never does. The program sees every move it makes, and device_stats() counts them.
//
//   1. a and w are made on the host
//   2. a GPU op with host inputs is rejected, and the error says which to() call moves them
//   3. to() moves a and w to the GPU: two uploads, the only ones in the program
//   4. a loop, a = a + a·w (a gemm with C = a, beta = 1), printing a's first values each step: each
//      result stays on the GPU and feeds the next step; printing downloads it, nothing goes back up
//   5. to(a, cpu()) brings the result home, and a CPU op uses it there
//
// The same program in PyTorch is data_movement.py, with the same inputs and the same printed values. The
// steps go to stderr; stdout gets one JSON line, which compare.py checks against the Python version.
//
// Try:  make run data_movement   (or with ARGS="--device vulkan:0")
#include <mensurflow.hpp>

#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

namespace mf = mensurflow;
using mf::Device;
using mf::Tensor;

// xorshift32, the same values as client/common/client.py: (top 24 bits) / 2^23 - 1, times a power of two.
static uint32_t state = 7;
static Tensor random_tensor(mf::Shape shape, float scale) {
    std::vector<float> data(size_t(mf::numel(shape)));
    for (float& v : data) {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        v = (float(state >> 8) * (1.0f / 8388608.0f) - 1.0f) * scale;
    }
    return mf::tensor(data, shape);
}

// What moved on `device` since the last call: "+1 up, +0 down".
static std::string moved(Device device) {
    static mf::DeviceStats last;
    const mf::DeviceStats now = mf::device_stats(device);
    char text[64];
    std::snprintf(text, sizeof(text), "+%lld up, +%lld down", (long long)(now.uploads - last.uploads),
                  (long long)(now.downloads - last.downloads));
    last = now;
    return text;
}

static void print_head(const char* label, const std::vector<float>& values) {
    std::fprintf(stderr, "  %-8s", label);
    for (size_t i = 0; i < 4 && i < values.size(); ++i) {
        std::fprintf(stderr, " %10.6f", double(values[i]));
    }
}

int main(int argc, char** argv) {
    mf::init(argc, argv); // --device picks the GPU
    Device gpu = mf::default_device();
    if (gpu.kind == mf::DeviceKind::automatic) {
        gpu = mf::cpu();
        for (Device d : mf::list_devices()) {
            if (d.kind != mf::DeviceKind::cpu) {
                gpu = d;
                break;
            }
        }
    }
    std::fprintf(stderr, "device: %s\n\n", mf::name(gpu).c_str());
    (void)moved(gpu);

    // 1. On the host.
    const int64_t n = 64;
    Tensor a = random_tensor({n, n}, 1.0f);
    Tensor w = random_tensor({n, n}, 1.0f / 64); // small, so a + a·w stays near a
    std::fprintf(stderr, "1. a, w made on the host: a on %s, w on %s\n", mf::name(mf::device_of(a)).c_str(),
                mf::name(mf::device_of(w)).c_str());

    // 2. An op does not move its inputs: asking for the GPU with host inputs is an error that names the fix.
    if (gpu.kind != mf::DeviceKind::cpu) {
        try {
            (void)mf::matmul(a, w, {.device = gpu});
        } catch (const std::invalid_argument& e) {
            std::fprintf(stderr, "2. matmul(a, w) on %s, inputs on the host: rejected\n   %s\n", mf::name(gpu).c_str(), e.what());
        }
    }

    // 3. The move, on purpose.
    a = mf::to(a, gpu);
    w = mf::to(w, gpu);
    std::fprintf(stderr, "3. a = to(a, %s), w = to(w, %s): %s\n", mf::name(gpu).c_str(), mf::name(gpu).c_str(),
                moved(gpu).c_str());

    // 4. The loop. gemm runs where a and w are; its result is a new GPU tensor, so the next step reads it
    //    in place. to_vector() is a read on the host: one download, and the values never go back up.
    std::fprintf(stderr, "4. a = a + a·w, printing a each step:\n");
    std::vector<float> heads;
    for (int step = 1; step <= 4; ++step) {
        a = mf::gemm(a, w, &a, {.alpha = 1, .beta = 1});
        const std::vector<float> values = mf::to_vector(a); // print(a)
        heads.insert(heads.end(), values.begin(), values.begin() + 4);
        print_head(("step " + std::to_string(step)).c_str(), values);
        std::fprintf(stderr, "   on %s, %s\n", mf::name(mf::device_of(a)).c_str(), moved(gpu).c_str());
    }

    // 5. Home again, explicitly; then a CPU op on it. (A GPU tensor never read on the host would be rejected
    //    by a CPU op, like in step 2; a was read in the loop, so its values are already on the host and to()
    //    copies them without a download.)
    const Tensor home = mf::to(a, mf::cpu());
    std::fprintf(stderr, "5. home = to(a, cpu()): on %s, %s\n", mf::name(mf::device_of(home)).c_str(), moved(gpu).c_str());
    Tensor row = home; // a view of the first row
    row.shape = {n};
    row.strides = {1};
    const float row_norm2 = mf::item(mf::dot(row, row)); // auto: on the host, where row is
    std::fprintf(stderr, "   dot(row 0, row 0) on the CPU: %.6f\n\n", double(row_norm2));

    // One JSON line on stdout, like the other clients, so compare.py can check it against data_movement.py.
    std::printf("{\"program\": \"data_movement\", \"device\": \"%s\", \"results\": {\"heads\": [", mf::name(gpu).c_str());
    for (size_t i = 0; i < heads.size(); ++i) {
        std::printf("%s%.9g", i ? ", " : "", double(heads[i]));
    }
    std::printf("], \"row_norm2\": %.9g}}\n", double(row_norm2));
    return 0;
}

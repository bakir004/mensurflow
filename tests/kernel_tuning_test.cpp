// The kernel parameters of the ops outside BLAS (Kernel: threads, simd, block, items): their checks, that
// every allowed launch gives the same result on every GPU, and their tuning through the tuning file.
// Public header only.
#include <mensurflow.hpp>

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace mf = mensurflow;
using mf::Tensor;

static int failures = 0;

#define CHECK(condition)                                                                           \
    do {                                                                                           \
        if (!(condition)) {                                                                        \
            std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #condition);     \
            ++failures;                                                                            \
        }                                                                                          \
    } while (0)

// The message of the std::invalid_argument f throws, or "" if it throws none.
template <class F>
static std::string error_of(F f) {
    try {
        f();
    } catch (const std::invalid_argument& e) {
        return e.what();
    }
    return "";
}

static bool contains(const std::string& text, const std::string& part) { return text.find(part) != std::string::npos; }

static bool close(const std::vector<float>& got, const std::vector<float>& want, double tolerance = 1e-5) {
    if (got.size() != want.size()) {
        return false;
    }
    for (size_t i = 0; i < got.size(); ++i) {
        if (!(std::abs(got[i] - want[i]) <= tolerance * (1 + std::abs(want[i])))) {
            std::fprintf(stderr, "  [%zu] = %.8g, want %.8g\n", i, got[i], want[i]);
            return false;
        }
    }
    return true;
}

static void check_errors() {
    const Tensor x = mf::uniform({64}, -1, 1, 1);
    CHECK(contains(error_of([&] { mf::relu(x, {.block = 100}); }), "allowed values: 32, 64, 128, 256, 512, 1024"));
    CHECK(contains(error_of([&] { mf::relu(x, {.items = 3}); }), "items = 3 is not allowed"));
    CHECK(contains(error_of([&] { mf::sum(x, {}, false, {.device = mf::cpu(), .block = 64}); }),
                   "block exists on metal, vulkan, cuda, not on cpu"));
    CHECK(contains(error_of([&] { mf::softmax(x, -1, {.autotune = true, .threads = 2}); }),
                   "cannot be combined with fixed threads"));
    CHECK(contains(error_of([&] { mf::unique(x, {.threads = 2}); }), "unique: has no threads parameter"));
    CHECK(contains(error_of([&] { mf::sort(x, -1, false, {.simd = mf::Toggle::on}); }), "sort: has no simd parameter"));
    // sort has GPU kernels: block is its parameter there, not on the CPU this call runs on.
    CHECK(contains(error_of([&] { mf::sort(x, -1, false, {.device = mf::cpu(), .block = 64}); }),
                   "block exists on metal, vulkan, cuda, not on cpu"));
    // An op inside another takes the outer op's parameters as they are, even ones its own kernels lack.
    CHECK(error_of([&] { mf::cross_entropy(mf::uniform({4, 5}, 0, 1, 2), mf::int_tensor({0, 1, 2, 3}, {4}),
                                           mf::Reduction::mean, 0, {.threads = 2, .simd = mf::Toggle::off}); })
              .empty());
}

// Every block at both ends of the list and the extremes of items give the defaults' result on `device`.
static void check_launches(mf::Device device) {
    const std::vector<std::pair<int, int>> launches = {{32, 1}, {32, 64}, {256, 16}, {1024, 1}, {1024, 64}};
    const Tensor a = mf::to(mf::uniform({300, 517}, -1, 1, 3), device);
    const Tensor b = mf::to(mf::uniform({517}, -1, 1, 4), device);
    const Tensor at = mf::transpose(a, 0, 1); // a strided view
    const Tensor long_rows = mf::to(mf::uniform({3, 200000}, -1, 1, 5), device);
    const auto host = [](const Tensor& t) { return mf::to_vector(mf::to(t, mf::cpu())); };
    const std::vector<float> add_want = host(mf::add(a, b)), exp_want = host(mf::exp(at));
    const std::vector<float> rows_want = host(mf::sum(a, 1)), cols_want = host(mf::sum(a, 0));
    const std::vector<float> all_want = host(mf::max(long_rows)), long_want = host(mf::sum(long_rows, 1));
    const std::vector<float> softmax_want = host(mf::softmax(a, -1));
    for (const auto& [block, items] : launches) {
        mf::Kernel how = {.device = device, .block = block, .items = items};
        try {
            CHECK(close(host(mf::add(a, b, how)), add_want));
            CHECK(close(host(mf::exp(at, how)), exp_want));
            CHECK(close(host(mf::sum(a, 1, false, how)), rows_want, 1e-4));
            CHECK(close(host(mf::sum(a, 0, false, how)), cols_want, 1e-4));
            CHECK(close(host(mf::max(long_rows, {}, false, how)), all_want));
            CHECK(close(host(mf::sum(long_rows, 1, false, how)), long_want, 1e-3)); // split into pieces
            CHECK(close(host(mf::softmax(a, -1, how)), softmax_want, 1e-4));
        } catch (const std::invalid_argument& e) {
            // A block the device cannot run: allowed by the list, rejected by the device, named in the message.
            CHECK(contains(e.what(), "runs in one workgroup"));
        }
    }
}

static std::string read_file(const std::string& path) {
    std::ifstream in(path);
    std::stringstream text;
    text << in.rdbuf();
    return text.str();
}

static void check_tuning(const std::string& file) {
    std::filesystem::remove(file);
    mf::configure_tuning({.runs_per_point = 1, .max_points = 6, .max_seconds = 5, .file = file, .progress = false});
    const Tensor x = mf::uniform({512, 1024}, -1, 1, 6);

    // A composed op is tuned as a whole: one softmax entry, none for the max, exp, sum and div inside it.
    mf::softmax(x, -1, {.device = mf::cpu(), .autotune = true});
    std::string text = read_file(file);
    CHECK(contains(text, "softmax | cpu"));
    CHECK(contains(text, "a0=512 a1=1024 axes=2"));
    CHECK(!contains(text, "\nexp |") && !contains(text, "\nsum |") && !contains(text, "\nmax |"));

    // Another axis is another call.
    mf::softmax(x, 0, {.device = mf::cpu(), .autotune = true});
    CHECK(contains(read_file(file), "a0=512 a1=1024 axes=1"));

    // On auto, every device with a kernel is searched and the fastest is recorded; best_device_for reads it.
    mf::relu(x, {.autotune = true});
    text = read_file(file);
    CHECK(contains(text, "relu | auto"));
    const mf::Device best = mf::best_device_for("relu", {{512, 1024}});
    CHECK(mf::is_available(best));
    CHECK(contains(text, "device=" + mf::name(best)));
    // sort, which has GPU kernels now, likewise: searched on every device.
    mf::sort(x, -1, false, {.autotune = true});
    text = read_file(file);
    CHECK(contains(text, "sort | auto"));

    // The next call with these shapes reads the entry without searching; nearby shapes (within 2x) use it too.
    const Tensor again = mf::softmax(mf::uniform({600, 1000}, -1, 1, 7), -1, {.device = mf::cpu()});
    CHECK(mf::numel(again) == 600000);
    mf::configure_tuning({});
    std::filesystem::remove(file);
}

int main() {
    check_errors();
    int gpus = 0;
    for (mf::Device device : mf::list_devices()) {
        if (device.kind != mf::DeviceKind::cpu) {
            try {
                check_launches(device);
                ++gpus;
            } catch (const std::runtime_error& e) {
                std::fprintf(stderr, "skipping %s: %s\n", mf::name(device).c_str(), e.what());
            }
        }
    }
    check_tuning((std::filesystem::temp_directory_path() / "mensurflow_kernel_tuning_test.txt").string());
    if (failures == 0) {
        std::printf("kernel tuning: all checks passed (%d GPUs)\n", gpus);
    }
    return failures == 0 ? 0 : 1;
}

// Tests online auto-tuning (mensurflow/autotune.hpp): size classes, the step-by-step grid search on a
// synthetic function, the command-line flags, and a whole tune -> save -> reload -> use cycle on a
// real tunable kernel (matmul on the first device that declares one).
#include "core/online_tuning.hpp"
#include "core/registry.hpp"
#include "mensurflow/mensurflow.hpp"
#include "test_util.hpp"

#include <cstdio>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

using namespace mensurflow;
using namespace mensurflow::detail;

namespace {

Tensor random_tensor(Shape shape, std::uint32_t seed) {
    std::vector<float> v(static_cast<std::size_t>(numel(shape)));
    for (float& x : v) {
        seed = seed * 1664525u + 1013904223u;
        x = static_cast<float>(seed >> 8) / 16777216.0f - 0.5f;
    }
    return Tensor::from_vector(v, shape);
}

void test_size_classes() {
    const std::vector<std::pair<std::int64_t, std::int64_t>> cases = {
        {0, 0},     {1, 1},     {2, 2},     {3, 3},       {5, 6},       {7, 8},
        {64, 64},   {65, 96},   {96, 96},   {100, 128},   {129, 192},   {1000, 1024},
        {1025, 1536}, {1537, 2048}};
    for (const auto& [value, want] : cases) {
        test::require(size_class(value) == want, "size_class(" + std::to_string(value) + ") = " +
                                                     std::to_string(size_class(value)));
    }
    test::require(class_key({"m", "n"}, {1000, 900}) == "m=1024,n=1024", "class key");
}

TuningConfig point(std::int64_t a, std::int64_t b) {
    TuningConfig c;
    c.size = 2;
    c.values[0] = a;
    c.values[1] = b;
    return c;
}

// The search is asked one point at a time and told its time, as a running program would.
void test_grid_search() {
    std::vector<TuningConfig> points;
    for (std::int64_t a : {16, 32, 48, 64, 96}) {
        for (std::int64_t b : {1, 2, 4}) {
            points.push_back(point(a, b));
        }
    }
    const auto time = [](const TuningConfig& p) { // minimum at a = 48, b = 2
        const double da = double(p.values[0] - 48), db = double(p.values[1] - 2);
        return 1.0 + da * da / 100 + db * db;
    };
    GridStepSearch search(points);
    test::require(search.planned() == 15 && !search.done(), "planned points");
    search.report(point(96, 4), 0.0); // not the point asked for: ignored
    test::require(search.measured() == 0, "a stale report is ignored");
    while (auto next = search.next()) {
        search.report(*next, time(*next));
    }
    test::require(search.done() && search.measured() == 15, "every point measured");
    test::require(search.best() == point(48, 2), "the minimum is found");
    test::require(search.default_ms() == time(points[0]), "the first point is the default");
}

void test_flags() {
    const AutotuneOptions saved = autotune_options();
    std::vector<std::string> words = {"train", "--epochs", "3", "--mf-autotune",
                                      "--mf-tuning-file=/tmp/x.txt", "data.bin"};
    std::vector<char*> argv;
    for (auto& w : words) {
        argv.push_back(w.data());
    }
    argv.push_back(nullptr);
    int argc = static_cast<int>(words.size());
    init(argc, argv.data());
    test::require(argc == 4, "the library's flags are removed");
    test::require(std::string(argv[1]) == "--epochs" && std::string(argv[3]) == "data.bin",
                  "the program's own arguments stay, in order");
    test::require(autotune_options().mode == AutotuneMode::Tune, "--mf-autotune means tune");
    test::require(autotune_options().file == "/tmp/x.txt", "--mf-tuning-file");
    test::require(parse_autotune_mode("use") == AutotuneMode::Use, "use");
    test::require_throws<std::invalid_argument>([] { parse_autotune_mode("fast"); }, "bad mode");
    configure_autotune(saved);
}

// A program that calls matmul in a loop, run once with tuning and once without.
void test_cycle() {
    Device device{};
    const TunableKernel* tunable = nullptr;
    for (Device d : list_devices()) {
        tunable = Registry::instance().dispatcher().tunable({OpId::Matmul, d.type, DType::F32});
        if (tunable != nullptr) {
            device = d;
            break;
        }
    }
    if (tunable == nullptr) {
        std::cout << "  no tunable matmul on this machine: cycle skipped\n";
        return;
    }
    std::cout << "  tuning matmul on " << to_string(device) << '\n';
    const std::string file = "online_tuning_test_results.txt";
    std::remove(file.c_str());
    const Tensor a = random_tensor({48, 40}, 1).to(device);
    const Tensor b = random_tensor({40, 56}, 2).to(device);
    const std::vector<float> want = matmul(a, b).to_vector<float>();

    OnlineTuner::instance().reset();
    AutotuneOptions options;
    options.mode = AutotuneMode::Tune;
    options.file = file;
    options.warmup = 0;
    options.samples = 1;
    configure_autotune(options);
    const AutotuneStats start = autotune_stats();
    int calls = 0;
    while (autotune_stats().finished == start.finished && calls < 5000) {
        test::require(test::matches_f32(matmul(a, b).to_vector<float>(), want),
                      "every candidate computes the right product");
        ++calls;
    }
    const AutotuneStats tuned = autotune_stats();
    test::require(tuned.finished == start.finished + 1, "the search finishes in the program");
    test::require(tuned.searches == start.searches + 1, "one size class, one search");
    test::require(tuned.timed >= 2, "candidates were timed");
    std::cout << "  " << calls << " calls to finish the search\n";

    // Same size class (40 -> 48, 56 -> 64): the result applies without searching again.
    const Tensor c = random_tensor({47, 33}, 3).to(device);
    const Tensor d = random_tensor({33, 60}, 4).to(device);
    matmul(c, d);
    test::require(autotune_stats().searches == tuned.searches, "a nearby size reuses the result");
    save_autotune();

    // Next run, without the flag: the file is read and the result applied; nothing is timed.
    OnlineTuner::instance().reset();
    options.mode = AutotuneMode::Use;
    configure_autotune(options);
    const AutotuneStats before = autotune_stats();
    test::require(test::matches_f32(matmul(a, b).to_vector<float>(), want), "tuned result");
    const AutotuneStats used = autotune_stats();
    test::require(used.loaded > before.loaded, "the file was read");
    test::require(used.applied == before.applied + 1, "the stored settings were applied");
    test::require(used.timed == before.timed && used.searches == before.searches,
                  "use mode never measures");
    std::ifstream in(file);
    std::string all((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    test::require(all.find("\tmatmul\t") != std::string::npos, "the file holds the result");
    std::remove(file.c_str());
    OnlineTuner::instance().reset();
    configure_autotune(AutotuneOptions{});
}

} // namespace

int main() {
    return test::run("online_tuning_test", [] {
        test_size_classes();
        test_grid_search();
        test_flags();
        test_cycle();
    });
}

// The tuner (src/tuning/): the space and the search on a made-up cost, then real searches of dot and gemm
// written to a scratch tuning file, read back, matched approximately, and used by later calls.
#include <mensurflow.hpp>

#include "tuning/tuning.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace mf = mensurflow;

// The made-up kernels' cost: a busy-wait, not a sleep, since a loaded macOS runner coalesces timers and
// can wake a sleep 10+ ms late, which reorders the points being compared.
static void spin(std::chrono::microseconds time) {
    const auto until = std::chrono::steady_clock::now() + time;
    while (std::chrono::steady_clock::now() < until) {
    }
}

static int failures = 0;

#define CHECK(condition)                                                                           \
    do {                                                                                           \
        if (!(condition)) {                                                                        \
            std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #condition);     \
            ++failures;                                                                            \
        }                                                                                          \
    } while (0)

static int value_of(const mf::KernelValues& values, const std::string& name) {
    for (const auto& [n, v] : values) {
        if (n == name) {
            return v;
        }
    }
    return 0;
}

static void check_space() {
    const std::vector<mf::Axis> axes = {{"a", {1, 2, 3}}, {"b", {10, 20}}};
    CHECK(mf::space_size(axes) == 6);
    CHECK(mf::space_size({}) == 1); // one point: the defaults
    // Mixed radix: the first axis changes fastest.
    CHECK(mf::space_point(axes, 0) == mf::KernelValues({{"a", 1}, {"b", 10}}));
    CHECK(mf::space_point(axes, 4) == mf::KernelValues({{"a", 2}, {"b", 20}}));
    CHECK(mf::values_text({{"a", 2}, {"b", 20}}) == "a=2 b=20");
    CHECK(mf::values_text({}) == "defaults");
}

// A made-up cost: sleeps longer the further a point is from a=3, b=20; b=10 with a=1 is "invalid".
static void check_search() {
    const std::vector<mf::Axis> axes = {{"a", {1, 2, 3}}, {"b", {10, 20}}};
    const mf::Runner run = [](const mf::KernelValues& v) {
        const int a = value_of(v, "a"), b = value_of(v, "b");
        if (a == 1 && b == 10) {
            throw std::invalid_argument("rejected");
        }
        const int distance = v.empty() ? 6 : std::abs(a - 3) + (b == 20 ? 0 : 1);
        spin(std::chrono::microseconds(200 * (1 + distance)));
    };
    mf::TuneOptions options;
    options.runs_per_point = 3;
    options.progress = false;
    int runs = 0;
    const mf::Runner counted = [&](const mf::KernelValues& v) {
        ++runs;
        run(v);
    };
    const mf::TuneResult systematic = mf::optimize(axes, counted, options, "made-up");
    CHECK(systematic.measured == 5 && systematic.invalid == 1);
    CHECK(systematic.best == mf::KernelValues({{"a", 3}, {"b", 20}}));
    CHECK(systematic.best_ns < systematic.default_ns);
    // Each valid point: a warm-up and exactly runs_per_point runs; the invalid one: one rejected run; then
    // the winner and the defaults twice each, with 3 · runs_per_point runs.
    CHECK(runs == 5 * (1 + 3) + 1 + 4 * (1 + 9));

    options.method = mf::TuneMethod::random;
    options.max_points = 2;
    const mf::TuneResult random = mf::optimize(axes, run, options, "made-up");
    CHECK(random.measured == 2); // stops at the budget
}

// Genetic and annealing on a space too large for their budget: 8 · 8 · 8 = 512 points, 80 measured. The
// cost grows with the distance from a=5, b=2, c=6, and a = 0 is invalid. Both should land at or next to the
// optimum (timing noise can hide a one-step difference).
static void check_heuristics() {
    std::vector<int> eight = {0, 1, 2, 3, 4, 5, 6, 7};
    const std::vector<mf::Axis> axes = {{"a", eight}, {"b", eight}, {"c", eight}};
    auto distance = [](const mf::KernelValues& v) {
        return v.empty() ? 12 : std::abs(value_of(v, "a") - 5) + std::abs(value_of(v, "b") - 2) + std::abs(value_of(v, "c") - 6);
    };
    const mf::Runner run = [&](const mf::KernelValues& v) {
        if (!v.empty() && value_of(v, "a") == 0) {
            throw std::invalid_argument("rejected");
        }
        spin(std::chrono::microseconds(300 * (1 + distance(v))));
    };
    for (mf::TuneMethod method : {mf::TuneMethod::genetic, mf::TuneMethod::annealing}) {
        mf::TuneOptions options;
        options.method = method;
        options.runs_per_point = 1;
        options.max_points = 80;
        options.progress = false;
        const mf::TuneResult result = mf::optimize(axes, run, options, "made-up");
        const char* name = method == mf::TuneMethod::genetic ? "genetic" : "annealing";
        if (result.measured != 80 || distance(result.best) > 2) {
            std::fprintf(stderr, "%s: %lld measured, best %s\n", name, (long long)result.measured,
                         mf::values_text(result.best).c_str());
        }
        CHECK(result.measured == 80);
        CHECK(distance(result.best) <= 2);
    }
}

// Real searches through the ops, into a scratch file.
static void check_ops(const std::string& file) {
    std::remove(file.c_str());
    mf::TuneOptions options;
    options.file = file;
    options.runs_per_point = 2;
    options.max_points = 6; // a few points per device keep the test short
    options.method = mf::TuneMethod::random;
    options.progress = false;
    mf::configure_tuning(options);

    const int64_t n = 4096;
    const mf::Tensor x = mf::tensor(std::vector<float>(size_t(n), 1.0f), {n});
    const mf::Tensor y = mf::tensor(std::vector<float>(size_t(n), 2.0f), {n});

    // A tuned call on the CPU: one entry, and the result is still right.
    CHECK(std::fabs(mf::dot(x, y, {.device = mf::cpu(), .autotune = true}).item() - 2.0f * float(n)) < 1e-3f);
    std::ifstream first(file);
    int lines = 0;
    for (std::string line; std::getline(first, line);) {
        lines += line.rfind("dot | cpu ", 0) == 0;
    }
    CHECK(lines == 1);

    // A tuned call on auto: every device gets an entry, and so does the fastest device.
    CHECK(std::fabs(mf::dot(x, y, {.autotune = true}).item() - 2.0f * float(n)) < 1e-3f);
    std::ifstream second(file);
    int devices = 0, fastest = 0;
    for (std::string line; std::getline(second, line);) {
        devices += line.rfind("dot | ", 0) == 0 && line.find(" | auto ") == std::string::npos;
        fastest += line.find("dot | auto ") == 0;
    }
    CHECK(devices == int(mf::list_devices().size())); // Metal, which has no dot, as "no kernel"
    CHECK(fastest == 1);
    CHECK(mf::is_available(mf::dot_device(n)));
    CHECK(mf::is_available(mf::dot_device(n + 1000))); // within 2x: the same answer, approximately matched

    // The same call again does not search: the file does not grow.
    auto count_lines = [&file] {
        std::ifstream in(file);
        int count = 0;
        for (std::string line; std::getline(in, line);) {
            ++count;
        }
        return count;
    };
    const int before = count_lines();
    mf::dot(x, y, {.autotune = true});
    CHECK(count_lines() == before);

    // The global switch tunes a call without .autotune, here a small gemm on the CPU.
    options.autotune = true;
    mf::configure_tuning(options);
    const mf::Tensor a = mf::tensor(std::vector<float>(64 * 32, 1.0f), {64, 32});
    const mf::Tensor b = mf::tensor(std::vector<float>(32 * 16, 1.0f), {32, 16});
    const std::vector<float> c = mf::to_vector(mf::matmul(a, b, {.device = mf::cpu()}));
    CHECK(c.size() == 64 * 16 && c[0] == 32.0f);
    CHECK(count_lines() == before + 1); // matmul is stored as gemm
    // ... but fixed parameters win over the global switch: no search.
    mf::matmul(a, b, {.device = mf::cpu(), .threads = 1});
    CHECK(count_lines() == before + 1);

    // A file from another configure_tuning() is loaded again: entries written by hand are read.
    {
        std::ofstream out(file + ".2");
        out << "gemm | auto " << mf::description(mf::cpu()) << " | m=8 n=8 k=8 ta=0 tb=0 c=0 | device=cpu | "
            << "best 1.0 us, default 2.0 us\n";
    }
    options.file = file + ".2";
    mf::configure_tuning(options);
    CHECK(mf::matmul_device(8, 8, 8) == mf::cpu());
    CHECK(mf::matmul_device(12, 8, 8) == mf::cpu());  // within 2x
    CHECK(mf::matmul_device(64, 8, 8) == mf::best_device()); // too far: no entry, the fallback
    std::remove((file + ".2").c_str());
    std::remove(file.c_str());

    // No file declared (the default): calls run with the defaults, and tuning is an error that says how
    // to declare one.
    mf::configure_tuning({});
    CHECK(mf::tuning_options().file.empty());
    CHECK(mf::dot(x, y, {.device = mf::cpu()}).item() == 2.0f * float(n));
    bool said = false;
    try {
        mf::dot(x, y, {.device = mf::cpu(), .autotune = true});
    } catch (const std::invalid_argument& e) {
        said = std::string(e.what()).find("--tuning-file PATH") != std::string::npos;
    }
    CHECK(said);
}

int main() {
    check_space();
    check_search();
    check_heuristics();
    check_ops("tuning_test_file.txt");
    if (failures == 0) {
        std::printf("all tuning checks passed (%zu devices)\n", mf::list_devices().size());
    }
    return failures == 0 ? 0 : 1;
}

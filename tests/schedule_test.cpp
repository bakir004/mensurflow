// The scheduler (src/runtime/schedule.cpp) on hand-made commands, then on every Vulkan GPU with the
// scheduler on and off: the same results, and barriers only between dependent ops when it is on.
#include <mensurflow.hpp>

#include "runtime/schedule.hpp"

#include <cmath>
#include <cstdio>
#include <vector>

namespace mf = mensurflow;

static int failures = 0;

#define CHECK(condition)                                                                           \
    do {                                                                                           \
        if (!(condition)) {                                                                        \
            std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #condition);     \
            ++failures;                                                                            \
        }                                                                                          \
    } while (0)

static void check_levels() {
    int a, b, c, d, e; // buffers, by address
    using Levels = std::vector<int>;
    // Independent commands share level 0.
    CHECK(mf::schedule_levels({{{&a}, {&b}}, {{&a}, {&c}}, {{&d}, {&e}}}) == Levels({0, 0, 0}));
    // RAW: reading what an earlier command wrote waits for it, and so on down a chain.
    CHECK(mf::schedule_levels({{{&a}, {&b}}, {{&b}, {&c}}, {{&c}, {&d}}}) == Levels({0, 1, 2}));
    // WAR: overwriting what an earlier command reads waits for that read.
    CHECK(mf::schedule_levels({{{&a}, {&b}}, {{}, {&a}}}) == Levels({0, 1}));
    // WAW: writing what an earlier command writes waits for that write.
    CHECK(mf::schedule_levels({{{}, {&a}}, {{}, {&a}}}) == Levels({0, 1}));
    // Two chains, interleaved in recording order: each keeps its own depth.
    CHECK(mf::schedule_levels({{{&a}, {&b}}, {{&c}, {&d}}, {{&b}, {&e}}, {{&d}, {&a}}}) == Levels({0, 0, 1, 1}));
    // A join waits for the deeper of its inputs.
    CHECK(mf::schedule_levels({{{&a}, {&b}}, {{&b}, {&c}}, {{&a}, {&d}}, {{&c, &d}, {&e}}}) == Levels({0, 1, 0, 2}));
    // A later write after reads at several levels waits for the last of them.
    CHECK(mf::schedule_levels({{{&a}, {&b}}, {{&b, &c}, {&d}}, {{}, {&c}}}) == Levels({0, 1, 2}));
}

static bool close(const std::vector<float>& x, const std::vector<float>& y) {
    if (x.size() != y.size()) {
        return false;
    }
    for (size_t i = 0; i < x.size(); ++i) {
        if (std::fabs(x[i] - y[i]) > 1e-3f * (1.0f + std::fabs(y[i]))) {
            return false;
        }
    }
    return true;
}

static mf::Tensor counting(mf::Shape shape, float scale) {
    std::vector<float> data(size_t(mf::numel(shape)));
    for (size_t i = 0; i < data.size(); ++i) {
        data[i] = scale * float(int(i % 5) - 2);
    }
    return mf::tensor(data, shape);
}

// Four independent matmuls, then two that each join two of them: 3 levels when scheduled.
static void check_device(mf::Device gpu, bool schedule) {
    mf::configure(gpu, {.schedule = schedule});
    const mf::Tensor w = counting({16, 16}, 0.25f);
    std::vector<mf::Tensor> inputs;
    for (int i = 0; i < 4; ++i) {
        inputs.push_back(counting({16, 16}, 0.5f + float(i)));
    }
    mf::synchronize(gpu);
    std::vector<mf::Tensor> inputs_there;
    for (const mf::Tensor& x : inputs) {
        inputs_there.push_back(mf::to(x, gpu)); // the uploads, before the counting starts
    }
    const mf::Tensor w_there = mf::to(w, gpu);
    mf::synchronize(gpu);
    mf::reset_device_stats();

    std::vector<mf::Tensor> first;
    for (const mf::Tensor& x : inputs_there) {
        first.push_back(mf::matmul(x, w_there)); // auto: where the inputs are
    }
    const mf::Tensor left = mf::matmul(first[0], first[1]);
    const mf::Tensor right = mf::matmul(first[2], first[3]);
    const mf::Tensor joined = mf::matmul(left, right);
    const std::vector<float> got = mf::to_vector(joined);

    const auto on_cpu = [](const mf::Tensor& x, const mf::Tensor& y) { return mf::matmul(x, y, {.device = mf::cpu()}); };
    std::vector<mf::Tensor> want_first;
    for (const mf::Tensor& x : inputs) {
        want_first.push_back(on_cpu(x, w));
    }
    const mf::Tensor want = on_cpu(on_cpu(want_first[0], want_first[1]), on_cpu(want_first[2], want_first[3]));
    CHECK(close(got, mf::to_vector(want)));
    const mf::DeviceStats s = mf::device_stats(gpu);
    CHECK(s.commands == 7);
    CHECK(s.barriers == (schedule ? 3 : 7));
}

int main() {
    check_levels();
    int tested = 0;
    for (mf::Device device : mf::list_devices()) {
        if (device.kind == mf::DeviceKind::vulkan) {
            check_device(device, true);
            check_device(device, false);
            mf::configure(device, {});
            ++tested;
        }
    }
    if (failures == 0) {
        std::printf("all schedule checks passed (%d Vulkan device%s)\n", tested, tested == 1 ? "" : "s");
    }
    return failures == 0 ? 0 : 1;
}

// The scheduler before and after (docs/FINAL_PLAN.md, 2.3), measured like the original library's
// scheduling_benchmark: five programs of matmuls, each run with the scheduler off (a barrier before every
// command) and on (a barrier only between dependency levels), alternating round by round so drift in the
// GPU's clocks falls on both. Per iteration the program is recorded, submitted and waited for.
//
//   wall   host time per iteration (record + submit + wait)
//   GPU    the GPU's own time per iteration, first command's start to last one's end (GPU timestamps)
//
// Prints one Markdown table per program; --markdown <file> also writes them to a file.
//
// Try:  schedule_bench
//       schedule_bench --sizes 64,128 --rounds 7 --iterations 50
//       schedule_bench --device vulkan:0 --markdown <name>-<gpu>-scheduler-<date>.md
#include <mensurflow.hpp>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <functional>
#include <string>
#include <vector>

namespace mf = mensurflow;
using mf::Device;
using mf::Tensor;

struct Options {
    std::vector<int64_t> sizes = {64, 128, 256, 512};
    int rounds = 5;
    int iterations = 30;
    std::string markdown; // a file to write the tables to, or empty
};

static std::vector<int64_t> parse_list(const char* text) {
    std::vector<int64_t> values;
    for (const char* p = text; *p;) {
        char* end = nullptr;
        values.push_back(std::strtoll(p, &end, 10));
        if (end == p) {
            break;
        }
        p = *end == ',' ? end + 1 : end;
    }
    return values;
}

static Options parse(int argc, char** argv) {
    Options o;
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::strcmp(argv[i], "--sizes") == 0) {
            o.sizes = parse_list(argv[++i]);
        } else if (std::strcmp(argv[i], "--rounds") == 0) {
            o.rounds = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--iterations") == 0) {
            o.iterations = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--markdown") == 0) {
            o.markdown = argv[++i];
        }
    }
    return o;
}

// An n × n tensor of values in [-1, 1), different per seed, already on `device`.
static Tensor random_tensor(int64_t n, uint32_t seed, Device device) {
    uint32_t state = 2463534242u ^ (seed * 2654435761u);
    std::vector<float> data(size_t(n * n));
    for (float& v : data) {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        v = (float(state >> 8) / 8388608.0f - 1.0f) / float(n); // keeps products near 1
    }
    return mf::to(mf::tensor(data, {n, n}), device);
}

struct Program {
    std::string name, shape; // e.g. "wide", "1 level, 8 independent"
    std::function<std::vector<Tensor>()> run;
};

static std::vector<Program> programs(int64_t n, Device d) {
    const auto mm = [d](const Tensor& a, const Tensor& b) { return mf::matmul(a, b, {.device = d}); };
    std::vector<Program> list;
    {
        const Tensor x = random_tensor(n, 1, d), w = random_tensor(n, 2, d);
        list.push_back({"chain", "8 levels, no parallelism", [=] {
                            Tensor y = x;
                            for (int i = 0; i < 8; ++i) {
                                y = mm(y, w);
                            }
                            return std::vector<Tensor>{y};
                        }});
    }
    {
        const Tensor x = random_tensor(n, 1, d);
        std::vector<Tensor> w;
        for (int i = 0; i < 8; ++i) {
            w.push_back(random_tensor(n, 10 + uint32_t(i), d));
        }
        list.push_back({"wide", "1 level, 8 independent", [=] {
                            std::vector<Tensor> y;
                            for (const Tensor& wi : w) {
                                y.push_back(mm(x, wi));
                            }
                            return y;
                        }});
    }
    {
        const Tensor x = random_tensor(n, 1, d);
        std::vector<Tensor> w, v;
        for (int i = 0; i < 4; ++i) {
            w.push_back(random_tensor(n, 20 + uint32_t(i), d));
            v.push_back(random_tensor(n, 30 + uint32_t(i), d));
        }
        list.push_back({"heads", "2 levels, 4 heads x 2", [=] {
                            std::vector<Tensor> y;
                            for (int i = 0; i < 4; ++i) {
                                const Tensor h = mm(x, w[size_t(i)]);
                                y.push_back(mm(h, v[size_t(i)]));
                            }
                            return y;
                        }});
    }
    {
        const Tensor x = random_tensor(n, 1, d), wq = random_tensor(n, 2, d), wk = random_tensor(n, 3, d),
                     wv = random_tensor(n, 4, d), wo = random_tensor(n, 5, d);
        list.push_back({"attention", "4 levels, a diamond", [=] {
                            const Tensor q = mm(x, wq), k = mm(x, wk), v = mm(x, wv);
                            const Tensor s = mf::gemm(q, k, nullptr, {.trans_b = true}, {.device = d}); // Q K^T
                            const Tensor o = mm(s, v);
                            return std::vector<Tensor>{mf::gemm(o, wo, &x, {.beta = 1}, {.device = d})}; // O Wo + x
                        }});
    }
    {
        std::vector<Tensor> a, b;
        for (int i = 0; i < 8; ++i) {
            a.push_back(random_tensor(n, 40 + uint32_t(i), d));
            b.push_back(random_tensor(n, 50 + uint32_t(i), d));
        }
        const Tensor w = random_tensor(n, 60, d);
        list.push_back({"tree", "4 levels, a reduction tree", [=] {
                            std::vector<Tensor> level;
                            for (int i = 0; i < 8; ++i) {
                                level.push_back(mm(a[size_t(i)], b[size_t(i)]));
                            }
                            while (level.size() > 1) {
                                std::vector<Tensor> next;
                                for (size_t i = 0; i + 1 < level.size(); i += 2) {
                                    next.push_back(mf::gemm(level[i], w, &level[i + 1], {.beta = 1}, {.device = d}));
                                }
                                level = next;
                            }
                            return level;
                        }});
    }
    return list;
}

// One round of one schedule: per-iteration averages.
struct Round {
    double wall_us = 0, gpu_us = 0;
    double barriers = 0;
};

static Round run_round(const Program& p, Device d, bool schedule, int iterations) {
    mf::configure(d, {.schedule = schedule});
    mf::synchronize(d);
    mf::reset_device_stats();
    const auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < iterations; ++i) {
        (void)p.run();
        mf::synchronize(d);
    }
    const double wall = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
    const mf::DeviceStats s = mf::device_stats(d);
    return {wall / iterations, double(s.gpu_ns) / 1e3 / iterations, double(s.barriers) / iterations};
}

static double median(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    return values[values.size() / 2];
}

// Every output of the program, in order, read on the host.
static std::vector<float> outputs(const Program& p, Device d, bool schedule) {
    mf::configure(d, {.schedule = schedule});
    std::vector<float> all;
    for (const Tensor& t : p.run()) {
        const std::vector<float> v = mf::to_vector(t);
        all.insert(all.end(), v.begin(), v.end());
    }
    return all;
}

struct Row {
    int64_t n;
    double wall_off, wall_on, gpu_off, gpu_on, barriers_off, barriers_on;
    bool same;
};

static std::string table(const Program& p, const std::vector<Row>& rows) {
    std::string text = "## " + p.name + " (" + p.shape + ")\n\n";
    text += "| n | wall off | wall on | wall speedup | GPU off | GPU on | GPU speedup | barriers off → on | same result |\n";
    text += "|---:|---:|---:|---:|---:|---:|---:|---:|:---:|\n";
    char line[512];
    for (const Row& r : rows) {
        const double gpu_speedup = r.gpu_on > 0 ? r.gpu_off / r.gpu_on : 0;
        std::snprintf(line, sizeof(line),
                      "| %lld | %.1f µs | %.1f µs | **%.2fx** | %.1f µs | %.1f µs | **%.2fx** | %.0f → %.0f | %s |\n",
                      (long long)r.n, r.wall_off, r.wall_on, r.wall_off / r.wall_on, r.gpu_off, r.gpu_on, gpu_speedup,
                      r.barriers_off, r.barriers_on, r.same ? "yes" : "NO");
        text += line;
    }
    return text + "\n";
}

int main(int argc, char** argv) {
    try {
        mf::init(argc, argv);
        const Options o = parse(argc, argv);
        Device d = mf::default_device();
        if (d.kind == mf::DeviceKind::automatic) {
            for (Device candidate : mf::list_devices()) {
                if (candidate.kind == mf::DeviceKind::vulkan) {
                    d = candidate;
                    break;
                }
            }
        }
        if (d.kind != mf::DeviceKind::vulkan) {
            std::fprintf(stderr, "schedule_bench: no Vulkan device (the scheduler is used on Vulkan only)\n");
            return 1;
        }

        char head[512];
        std::snprintf(head, sizeof(head),
                      "# The scheduler: off and on\n\nDevice `%s` (%s). Median of %d rounds × %d iterations per "
                      "schedule, alternating round by round.\n\n- **Off**: a barrier before every GPU command. **On**: "
                      "a barrier only between dependency levels (RAW/WAR/WAW).\n- **Wall**: host time per iteration "
                      "(record + submit + wait). **GPU**: first command's start to last one's end, from GPU "
                      "timestamps.\n- Barriers are per iteration and include the one at the start of each "
                      "submission.\n\n",
                      mf::name(d).c_str(), mf::description(d).c_str(), o.rounds, o.iterations);
        std::string report = head;
        std::fputs(head, stdout);

        // Warm up for about a second, so the GPU's clocks are up before the first program is timed.
        {
            const std::vector<Program> list = programs(o.sizes.front(), d);
            const auto start = std::chrono::steady_clock::now();
            while (std::chrono::steady_clock::now() - start < std::chrono::seconds(1)) {
                for (const Program& p : list) {
                    (void)p.run();
                }
                mf::synchronize(d);
            }
        }

        std::vector<std::vector<Row>> rows; // per program, per size
        std::vector<Program> names;
        for (int64_t n : o.sizes) {
            const std::vector<Program> list = programs(n, d);
            rows.resize(list.size());
            names = list;
            for (size_t i = 0; i < list.size(); ++i) {
                const Program& p = list[i];
                const bool same = outputs(p, d, false) == outputs(p, d, true); // also the warm-up
                std::vector<double> wall[2], gpu[2], barriers[2];
                for (int r = 0; r < o.rounds; ++r) {
                    for (int k = 0; k < 2; ++k) {
                        const bool on = (r + k) % 2 == 1; // off first in even rounds, on first in odd ones
                        const Round result = run_round(p, d, on, o.iterations);
                        wall[on].push_back(result.wall_us);
                        gpu[on].push_back(result.gpu_us);
                        barriers[on].push_back(result.barriers);
                    }
                }
                rows[i].push_back({n, median(wall[0]), median(wall[1]), median(gpu[0]), median(gpu[1]),
                                   median(barriers[0]), median(barriers[1]), same});
                std::fprintf(stderr, "  %s n=%lld done\n", p.name.c_str(), (long long)n);
            }
        }
        mf::configure(d, {});
        for (size_t i = 0; i < names.size(); ++i) {
            const std::string t = table(names[i], rows[i]);
            std::fputs(t.c_str(), stdout);
            report += t;
        }
        if (!o.markdown.empty()) {
            FILE* file = std::fopen(o.markdown.c_str(), "w");
            if (!file) {
                std::fprintf(stderr, "schedule_bench: cannot write %s\n", o.markdown.c_str());
                return 1;
            }
            std::fputs(report.c_str(), file);
            std::fclose(file);
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "schedule_bench: %s\n", e.what());
        return 1;
    }
    return 0;
}

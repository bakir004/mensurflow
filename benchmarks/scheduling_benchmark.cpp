// Does the dependency scheduler (docs/plan/SCHEDULING.md) make GPU programs faster?
//
// Five programs with different dependency shapes, each run with both GPU schedules in the same
// process, taking turns round by round (so pipelines, memory and clocks are the same for both):
//   serial  a barrier before every command (the older stream)
//   levels  a barrier only between dependency levels (the default)
//
//   chain     x = x W, 8 times                       8 levels   no parallelism: the control
//   wide      y_i = x W_i, i < 8                       1 level   8 independent products
//   heads     h_i = x W_i, y_i = h_i V_i, i < 4        2 levels  written head by head
//   attention Q, K, V = x Wq, x Wk, x Wv; S = Q K^T;   4 levels  a diamond: fork, join, residual
//             O = S V; out = O Wo + x
//   tree      L_i = A_i B_i (8); pairs joined as       4 levels  a reduction tree
//             L_a W + L_b until one is left
//
// One iteration records the program and waits for it (one batch, one submit). For every program,
// size and schedule the benchmark reports
//   wall     median host time per iteration: recording, submit and the wait;
//   gpu      median GPU span per batch, first command start to last command end (timestamps;
//            needs a tracing build), i.e. the GPU time without the host;
//   overlap  the commands' summed GPU time over that span: 1.0x one at a time, above 1.0x some ran
//            together (the only way levels can win on the GPU itself);
//   barriers per iteration, and whether both schedules gave bit-identical results.
//
//   scheduling_benchmark [--device vulkan:0] [--sizes 64,128,256,512] [--iters 30] [--rounds 5]
//                        [--csv out.csv] [--markdown report.md]
//
// --markdown writes a before/after report: for every program its code (read from this file
// between the "// code: <name>" and "// end code" markers, so it is always the code that ran)
// and a table of the serial (before) and levels (after) times.
#include "mensurflow/mensurflow.hpp"
#include "mensurflow/trace.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <iostream>
#include <map>
#include <ctime>
#include <sstream>
#include <string>
#include <vector>

using namespace mensurflow;

namespace {

Tensor random_tensor(Shape shape, std::uint32_t seed, Device device) {
    std::vector<float> v(static_cast<std::size_t>(numel(shape)));
    for (float& x : v) {
        seed = seed * 1664525u + 1013904223u;
        x = (static_cast<float>(seed >> 8) / 16777216.0f - 0.5f) * 0.25f;
    }
    return Tensor::from_vector(v, shape).to(device);
}

// A program: its weights, made once per size, and one iteration's work returning its outputs.
struct Program {
    std::string name;
    std::string shape;
    std::function<std::function<std::vector<Tensor>()>(std::int64_t n, Device d)> make;
};

std::vector<Program> programs() {
    std::vector<Program> all;
    all.push_back({"chain", "8 levels, no parallelism", [](std::int64_t n, Device d) {
                       // code: chain
                       Tensor x = random_tensor({n, n}, 1, d), w = random_tensor({n, n}, 2, d);
                       return std::function<std::vector<Tensor>()>([=] {
                           Tensor y = x;
                           for (int i = 0; i < 8; ++i) {
                               y = matmul(y, w);
                           }
                           return std::vector<Tensor>{y};
                       });
                       // end code
                   }});
    all.push_back({"wide", "1 level, 8 independent", [](std::int64_t n, Device d) {
                       // code: wide
                       Tensor x = random_tensor({n, n}, 1, d);
                       std::vector<Tensor> w;
                       for (int i = 0; i < 8; ++i) {
                           w.push_back(random_tensor({n, n}, 10 + i, d));
                       }
                       return std::function<std::vector<Tensor>()>([=] {
                           std::vector<Tensor> y;
                           for (const Tensor& wi : w) {
                               y.push_back(matmul(x, wi));
                           }
                           return y;
                       });
                       // end code
                   }});
    all.push_back({"heads", "2 levels, 4 heads x 2", [](std::int64_t n, Device d) {
                       // code: heads
                       Tensor x = random_tensor({n, n}, 1, d);
                       std::vector<Tensor> w, v;
                       for (int i = 0; i < 4; ++i) {
                           w.push_back(random_tensor({n, n}, 20 + i, d));
                           v.push_back(random_tensor({n, n}, 30 + i, d));
                       }
                       return std::function<std::vector<Tensor>()>([=] {
                           std::vector<Tensor> y;
                           for (int i = 0; i < 4; ++i) {
                               const Tensor h = matmul(x, w[i]); // freed each head: renaming
                               y.push_back(matmul(h, v[i]));
                           }
                           return y;
                       });
                       // end code
                   }});
    all.push_back({"attention", "4 levels, a diamond", [](std::int64_t n, Device d) {
                       // code: attention
                       Tensor x = random_tensor({n, n}, 1, d), wq = random_tensor({n, n}, 2, d),
                              wk = random_tensor({n, n}, 3, d), wv = random_tensor({n, n}, 4, d),
                              wo = random_tensor({n, n}, 5, d);
                       return std::function<std::vector<Tensor>()>([=] {
                           const Tensor q = matmul(x, wq), k = matmul(x, wk), v = matmul(x, wv);
                           const Tensor s = gemm(q, k, 1.0f, nullptr, 0.0f, false, true); // Q K^T
                           const Tensor o = matmul(s, v);
                           return std::vector<Tensor>{gemm(o, wo, 1.0f, &x, 1.0f)}; // O Wo + x
                       });
                       // end code
                   }});
    all.push_back({"tree", "4 levels, a reduction tree", [](std::int64_t n, Device d) {
                       // code: tree
                       std::vector<Tensor> a, b;
                       for (int i = 0; i < 8; ++i) {
                           a.push_back(random_tensor({n, n}, 40 + i, d));
                           b.push_back(random_tensor({n, n}, 50 + i, d));
                       }
                       Tensor w = random_tensor({n, n}, 60, d);
                       return std::function<std::vector<Tensor>()>([=] {
                           std::vector<Tensor> level;
                           for (int i = 0; i < 8; ++i) {
                               level.push_back(matmul(a[i], b[i]));
                           }
                           while (level.size() > 1) {
                               std::vector<Tensor> next;
                               for (std::size_t i = 0; i + 1 < level.size(); i += 2) {
                                   next.push_back(gemm(level[i], w, 1.0f, &level[i + 1], 1.0f));
                               }
                               level = next;
                           }
                           return level;
                       });
                       // end code
                   }});
    return all;
}

// GPU timestamps of the commands, by batch, from the trace hook.
struct Span {
    std::int64_t start = 0, end = 0, busy = 0;
};
std::map<long, Span> g_batches;

#ifdef MENSURFLOW_ENABLE_TRACING
void on_event(const trace::Event& e) {
    if (e.lane == nullptr || std::strncmp(e.name, "gpu:", 4) != 0) {
        return;
    }
    const auto at = e.detail.rfind("batch ");
    if (at == std::string::npos) {
        return;
    }
    Span& s = g_batches[std::stol(e.detail.substr(at + 6))];
    s.start = s.start == 0 ? e.start_ns : std::min(s.start, e.start_ns);
    s.end = std::max(s.end, e.end_ns);
    s.busy += e.end_ns - e.start_ns;
}
#endif

double median(std::vector<double> v) {
    if (v.empty()) {
        return 0;
    }
    std::sort(v.begin(), v.end());
    return v.size() % 2 ? v[v.size() / 2] : (v[v.size() / 2 - 1] + v[v.size() / 2]) / 2;
}

struct Result {
    std::vector<double> wall_us, gpu_us, overlap;
    double barriers = 0, levels = 0;
};

std::vector<std::int64_t> parse_list(const std::string& text) {
    std::vector<std::int64_t> out;
    std::stringstream in(text);
    for (std::string item; std::getline(in, item, ',');) {
        out.push_back(std::stoll(item));
    }
    return out;
}


// The code of one program, from this source file between its markers, dedented.
std::string program_code(const std::string& name) {
    std::ifstream file(__FILE__);
    std::vector<std::string> lines;
    bool inside = false;
    for (std::string line; std::getline(file, line);) {
        const auto marker = line.find("// ");
        const std::string text = marker == std::string::npos ? "" : line.substr(marker + 3);
        if (!inside && text == "code: " + name) {
            inside = true;
        } else if (inside && text == "end code") {
            break;
        } else if (inside) {
            lines.push_back(line);
        }
    }
    std::size_t indent = std::string::npos;
    for (const std::string& line : lines) {
        const auto first = line.find_first_not_of(' ');
        if (first != std::string::npos) {
            indent = std::min(indent, first);
        }
    }
    std::string code;
    for (const std::string& line : lines) {
        code += (line.size() > indent ? line.substr(indent) : std::string()) + "\n";
    }
    return code.empty() ? "(source not found: " + std::string(__FILE__) + ")\n" : code;
}

// One row of the report: a program at one size, both schedules.
struct Row {
    std::int64_t n;
    double wall[2], gpu[2], overlap[2], barriers[2], levels[2];
    bool same;
};

std::string fmt(const char* format, double value) {
    char text[32];
    std::snprintf(text, sizeof text, format, value);
    return text;
}

void write_markdown(const std::string& path, Device device, int rounds, int iters,
                    const std::vector<Program>& all,
                    const std::map<std::string, std::vector<Row>>& rows) {
    std::ofstream md(path);
    char date[16];
    const std::time_t now = std::time(nullptr);
    std::strftime(date, sizeof date, "%Y-%m-%d", std::localtime(&now));
    md << "# Dependency scheduling: before and after\n\n"
       << "Device `" << to_string(device) << "`, " << date << ". Generated by `scheduling_benchmark "
       << "--markdown`; median of " << rounds << " rounds x " << iters
       << " iterations per schedule, schedules alternating round by round.\n\n"
       << "- **Before** (`serial`): a barrier before every GPU command, the old stream.\n"
       << "- **After** (`levels`): commands grouped into dependency levels (RAW/WAR/WAW on buffer "
          "ranges), a barrier only between levels, buffers renamed by the memory pool.\n"
       << "- **Wall**: host time per iteration (record + submit + wait). **GPU**: first command "
          "start to last command end, from GPU timestamps. **Overlap**: summed command time / GPU "
          "span; above 1.0x means kernels really ran at the same time.\n"
       << "- **Barriers / levels** are per iteration; barriers include the one at the start of "
          "each batch.\n\n";
    for (const Program& program : all) {
        const auto found = rows.find(program.name);
        if (found == rows.end()) {
            continue;
        }
        md << "## " << program.name << " (" << program.shape << ")\n\n```cpp\n"
           << program_code(program.name) << "```\n\n"
           << "| n | wall before | wall after | wall speedup | GPU before | GPU after | GPU speedup "
              "| barriers before → after | levels | overlap before / after | same result |\n"
           << "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|\n";
        for (const Row& r : found->second) {
            const bool gpu = r.gpu[0] > 0 && r.gpu[1] > 0;
            md << "| " << r.n << " | " << fmt("%.1f µs", r.wall[0]) << " | "
               << fmt("%.1f µs", r.wall[1]) << " | **" << fmt("%.2fx", r.wall[0] / r.wall[1])
               << "** | " << (gpu ? fmt("%.1f µs", r.gpu[0]) : "-") << " | "
               << (gpu ? fmt("%.1f µs", r.gpu[1]) : "-") << " | **"
               << (gpu ? fmt("%.2fx", r.gpu[0] / r.gpu[1]) : "-") << "** | "
               << fmt("%.0f", r.barriers[0]) << " → " << fmt("%.0f", r.barriers[1]) << " | "
               << fmt("%.0f", r.levels[1]) << " | " << fmt("%.2f", r.overlap[0]) << " / "
               << fmt("%.2f", r.overlap[1]) << " | " << (r.same ? "yes" : "**NO**") << " |\n";
        }
        md << "\n";
    }
}

} // namespace

int main(int argc, char** argv) {
    Device device{DeviceType::Vulkan, 0};
    std::vector<std::int64_t> sizes = {64, 128, 256, 512};
    int iters = 30, rounds = 5;
    std::string csv, markdown;
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string flag = argv[i], value = argv[i + 1];
        if (flag == "--device") {
            device = parse_device(value);
        } else if (flag == "--sizes") {
            sizes = parse_list(value);
        } else if (flag == "--iters") {
            iters = std::stoi(value);
        } else if (flag == "--rounds") {
            rounds = std::stoi(value);
        } else if (flag == "--csv") {
            csv = value;
        } else if (flag == "--markdown") {
            markdown = value;
        }
    }
    if (!device_available(device)) {
        std::cerr << to_string(device) << " is not available\n";
        return 1;
    }
    std::printf("scheduling benchmark on %s: median of %d rounds x %d iterations per schedule\n",
                to_string(device).c_str(), rounds, iters);
    std::printf("%-10s %5s | %10s %10s %7s | %10s %10s %7s | %8s %8s | %s\n", "program", "n",
                "wall ser", "wall lev", "speedup", "gpu ser", "gpu lev", "speedup", "overlap",
                "barriers", "same result");
    std::ofstream out;
    if (!csv.empty()) {
        out.open(csv);
        out << "device,program,n,schedule,wall_us,gpu_us,overlap,barriers_per_iter,"
               "levels_per_iter\n";
    }

    const GpuSchedule schedules[] = {GpuSchedule::Serial, GpuSchedule::Levels};
    const std::vector<Program> all = programs();
    std::map<std::string, std::vector<Row>> rows;
    for (const Program& program : all) {
        for (const std::int64_t n : sizes) {
            const auto run = program.make(n, device);
            synchronize(device);

            // Correctness: both schedules give the same bits.
            std::vector<std::vector<float>> answer[2];
            for (int m = 0; m < 2; ++m) {
                set_gpu_schedule(schedules[m]);
                for (const Tensor& t : run()) {
                    answer[m].push_back(t.to_vector<float>());
                }
            }
            const bool same = answer[0] == answer[1];

            Result result[2];
            for (int round = 0; round < rounds; ++round) {
                for (int m = 0; m < 2; ++m) {
                    set_gpu_schedule(schedules[m]);
                    run(); // warm-up, so this schedule starts from its own steady state
                    synchronize(device);
                    // Wall time: nothing listening, so no tracing work on the host.
                    const StreamStats before = stream_stats(device);
                    for (int i = 0; i < iters; ++i) {
                        const auto start = std::chrono::steady_clock::now();
                        run();
                        synchronize(device);
                        result[m].wall_us.push_back(std::chrono::duration<double, std::micro>(
                                                        std::chrono::steady_clock::now() - start)
                                                        .count());
                    }
                    const StreamStats after = stream_stats(device);
                    result[m].barriers = double(after.barriers - before.barriers) / iters;
                    result[m].levels = double(after.levels - before.levels) / iters;
                    // GPU time: the same iterations with the trace hook on, for timestamps.
                    // Without tracing there are none, and the GPU columns stay empty.
                    g_batches.clear();
#ifdef MENSURFLOW_ENABLE_TRACING
                    trace::hook.store(&on_event);
                    for (int i = 0; i < iters; ++i) {
                        run();
                        synchronize(device);
                    }
                    synchronize(device);
                    trace::hook.store(nullptr);
#endif
                    for (const auto& [batch, span] : g_batches) {
                        if (span.end > span.start) {
                            result[m].gpu_us.push_back((span.end - span.start) / 1000.0);
                            result[m].overlap.push_back(double(span.busy) /
                                                        double(span.end - span.start));
                        }
                    }
                }
            }
            set_gpu_schedule(GpuSchedule::Levels);

            const double ws = median(result[0].wall_us), wl = median(result[1].wall_us);
            const double gs = median(result[0].gpu_us), gl = median(result[1].gpu_us);
            const auto gpu_text = [](double v) {
                char b[32];
                std::snprintf(b, sizeof b, v > 0 ? "%.1f" : "-", v);
                return std::string(b);
            };
            char gpu_speedup[16] = "-";
            if (gs > 0 && gl > 0) {
                std::snprintf(gpu_speedup, sizeof gpu_speedup, "%.2fx", gs / gl);
            }
            std::printf("%-10s %5lld | %10.1f %10.1f %6.2fx | %10s %10s %7s | %3.2f/%3.2f %3.0f/%-3.0f "
                        "| %s\n",
                        program.name.c_str(), static_cast<long long>(n), ws, wl, ws / wl,
                        gpu_text(gs).c_str(), gpu_text(gl).c_str(), gpu_speedup,
                        median(result[0].overlap), median(result[1].overlap), result[0].barriers,
                        result[1].barriers, same ? "yes" : "NO");
            for (int m = 0; m < 2; ++m) {
                if (out) {
                    out << to_string(device) << ',' << program.name << ',' << n << ','
                        << gpu_schedule_name(schedules[m]) << ',' << median(result[m].wall_us)
                        << ',' << median(result[m].gpu_us) << ',' << median(result[m].overlap)
                        << ',' << result[m].barriers << ',' << result[m].levels << '\n';
                }
            }
            Row row{n, {ws, wl}, {gs, gl}, {}, {}, {}, same};
            for (int m = 0; m < 2; ++m) {
                row.overlap[m] = median(result[m].overlap);
                row.barriers[m] = result[m].barriers;
                row.levels[m] = result[m].levels;
            }
            rows[program.name].push_back(row);
            std::fflush(stdout);
        }
    }
    if (!markdown.empty()) {
        write_markdown(markdown, device, rounds, iters, all, rows);
        std::printf("report written to %s\n", markdown.c_str());
    }
    std::printf("\nwall: host time per iteration (record + submit + wait), microseconds. gpu: GPU "
                "span per batch from timestamps. overlap: serial/levels. barriers per iteration: "
                "serial/levels (each includes the batch-start barrier).\n");
    return 0;
}

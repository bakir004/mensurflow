// sum_of_squares, any, logsumexp, cumsum, norm, normalize, sort and the segment reductions:
// sequential versus parallel kernels on shapes from real models; einsum and pairwise distances at
// the op level against the GEMM they lower to.
//
//   axis_ops_benchmark [--threads=1,6,12,24] [--only=name]
//
// Rate is GB/s of the input read once (plus the output written, for the ops whose output has the
// input's size); compare with bandwidth_benchmark (about 36 GB/s copy on the Ryzen 9 5900X). einsum
// and pairwise rows are GFLOP/s. The PyTorch side is benchmarks/reference/axis_ops.py.
#include "bench.hpp"

#include "backends/cpu/ops/reduction/axis_reductions.hpp"
#include "backends/cpu/ops/reduction/segment.hpp"
#include "backends/cpu/ops/reduction/sort.hpp"
#include "backends/cpu/threads.hpp"
#include "mensurflow/mensurflow.hpp"

#include <chrono>
#include <cstdint>
#include <functional>
#include <limits>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace cpu = mensurflow::cpu;
namespace mf = mensurflow;

namespace {

std::vector<std::int64_t> parse_list(const std::string& text) {
    std::vector<std::int64_t> values;
    std::stringstream stream(text);
    std::string item;
    while (std::getline(stream, item, ',')) {
        values.push_back(std::stoll(item));
    }
    return values;
}

void settle() { std::this_thread::sleep_for(std::chrono::milliseconds(500)); }

cpu::AxisDims dims_of(const std::vector<std::int64_t>& shape, int axis) {
    cpu::AxisDims d;
    d.width = shape[static_cast<std::size_t>(axis)];
    for (int k = 0; k < axis; ++k) {
        d.outer *= shape[static_cast<std::size_t>(k)];
    }
    for (std::size_t k = static_cast<std::size_t>(axis) + 1; k < shape.size(); ++k) {
        d.inner *= shape[k];
    }
    return d;
}

struct Sweep {
    const bench::Config& config;
    bench::Table& table;
    const std::vector<int>& thread_counts;

    // seq and par write `length` floats at `result`; the parallel result must be within rel_tol.
    void run(const std::string& name, double bytes, const std::function<void()>& seq,
             const std::function<void()>& par, const float* result, std::size_t length,
             double rel_tol) const {
        cpu::set_max_threads(1);
        seq();
        const std::vector<float> want(result, result + length);
        settle();
        const bench::Sample base =
            bench::measure(config, seq, [&] { return bench::checksum(result, length); });
        table.row(name, "seq", "1", base, bytes, &base);
        for (int threads : thread_counts) {
            cpu::set_max_threads(threads);
            par();
            bench::check_close(want.data(), result, length, rel_tol, name);
            settle();
            const bench::Sample sample =
                bench::measure(config, par, [&] { return bench::checksum(result, length); });
            table.row(name, "par", std::to_string(threads), sample, bytes, &base);
        }
    }
};

struct AxisShape {
    const char* name;
    std::vector<std::int64_t> shape;
    int axis;
};

} // namespace

int main(int argc, char** argv) {
    const int maximum_threads = cpu::max_threads();
    std::vector<int> thread_counts = bench::thread_counts(maximum_threads);
    std::string only;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg.rfind("--threads=", 0) == 0) {
            thread_counts.clear();
            for (std::int64_t t : parse_list(arg.substr(10))) {
                thread_counts.push_back(static_cast<int>(t));
            }
        } else if (arg.rfind("--only=", 0) == 0) {
            only = arg.substr(7);
        }
    }
    auto skip = [&](const std::string& name) {
        return !only.empty() && name.find(only) == std::string::npos;
    };
    const bench::Config config;
    bench::print_header("sum_of_squares, any, logsumexp, cumsum, norm, normalize, sort, segments",
                        config,
                        {"seq = *_f32_sequential on one thread; par = *_f32_parallel",
                         "rate = GB/s of the input read (+ the output when it has x's size)",
                         "einsum / pairwise rows: GFLOP/s at the op level, vs = the bare GEMM"});
    bench::Table table("GB/s", 1e9, "vs seq", "");
    const Sweep sweep{config, table, thread_counts};

    // ---- Reductions along an axis -----------------------------------------------------------
    const AxisShape reductions[] = {
        {"[6272,768] axis 1 (layer)", {6272, 768}, 1},
        {"[100352,64] axis 0 (channel stats)", {100352, 64}, 0},
        {"[256,32000] axis 1 (vocab logits)", {256, 32000}, 1},
        {"vector 2^24", {1 << 24}, 0},
    };
    for (const AxisShape& a : reductions) {
        if (skip(a.name)) {
            continue;
        }
        const cpu::AxisDims d = dims_of(a.shape, a.axis);
        const auto n = static_cast<std::size_t>(d.outer * d.width * d.inner);
        const auto outputs = static_cast<std::size_t>(d.outer * d.inner);
        bench::Arrays arrays(n, 3);
        float* x = arrays[0];
        float* out = arrays[1];
        float* full = arrays[2];
        bench::fill_a(x, n);
        std::vector<std::uint8_t> mask(outputs);
        std::vector<float> mask_f(outputs);
        table.section(std::string("reductions ") + a.name);
        const double in_bytes = 4.0 * static_cast<double>(n);
        sweep.run("sum_of_squares", in_bytes,
                  [&] { cpu::sum_of_squares_f32_sequential(x, out, d); },
                  [&] { cpu::sum_of_squares_f32_parallel(x, out, d); }, out, outputs, 1e-6);
        sweep.run("norm p=2", in_bytes, [&] { cpu::norm_f32_sequential(x, out, d, 2.0); },
                  [&] { cpu::norm_f32_parallel(x, out, d, 2.0); }, out, outputs, 1e-6);
        sweep.run("norm p=1", in_bytes, [&] { cpu::norm_f32_sequential(x, out, d, 1.0); },
                  [&] { cpu::norm_f32_parallel(x, out, d, 1.0); }, out, outputs, 1e-6);
        sweep.run("logsumexp", in_bytes, [&] { cpu::logsumexp_f32_sequential(x, out, d); },
                  [&] { cpu::logsumexp_f32_parallel(x, out, d); }, out, outputs, 1e-6);
        auto any_to_float = [&] {
            for (std::size_t k = 0; k < outputs; ++k) {
                mask_f[k] = mask[k];
            }
        };
        sweep.run(
            "any", in_bytes,
            [&] {
                cpu::any_f32_sequential(x, mask.data(), d);
                any_to_float();
            },
            [&] {
                cpu::any_f32_parallel(x, mask.data(), d);
                any_to_float();
            },
            mask_f.data(), outputs, 0.0);
        sweep.run("cumsum", 2 * in_bytes, [&] { cpu::cumsum_f32_sequential(x, full, d, false); },
                  [&] { cpu::cumsum_f32_parallel(x, full, d, false); }, full, n, 1e-5);
        sweep.run("normalize p=2", 2 * in_bytes,
                  [&] { cpu::normalize_f32_sequential(x, full, d, 2.0, 1e-12); },
                  [&] { cpu::normalize_f32_parallel(x, full, d, 2.0, 1e-12); }, full, n, 1e-6);
    }

    // ---- Sort -------------------------------------------------------------------------------
    const AxisShape sorts[] = {
        {"top-p [64,32000] axis 1 descending", {64, 32000}, 1},
        {"rows [4096,128] axis 1", {4096, 128}, 1},
        {"vector 2^22", {1 << 22}, 0},
    };
    for (const AxisShape& a : sorts) {
        if (skip(std::string("sort ") + a.name)) {
            continue;
        }
        const cpu::AxisDims d = dims_of(a.shape, a.axis);
        const auto n = static_cast<std::size_t>(d.outer * d.width * d.inner);
        bench::Arrays arrays(n, 2);
        float* x = arrays[0];
        float* values = arrays[1];
        // Logit-like values: a smooth pseudo-random spread, few exact ties.
        for (std::size_t k = 0; k < n; ++k) {
            x[k] = static_cast<float>((k * 2654435761u) % 1000003u) / 1000003.0f * 20.0f - 10.0f;
        }
        std::vector<std::int64_t> indices(n);
        const bool descending = std::string(a.name).find("descending") != std::string::npos;
        table.section(std::string("sort ") + a.name);
        sweep.run("sort", 4.0 * n + 12.0 * n,
                  [&] { cpu::sort_f32_sequential(x, values, indices.data(), d, descending); },
                  [&] { cpu::sort_f32_parallel(x, values, indices.data(), d, descending); },
                  values, n, 0.0);
    }

    // ---- Segment reductions -----------------------------------------------------------------
    struct SegmentCase {
        const char* name;
        std::int64_t rows, inner, segments;
    };
    const SegmentCase segments[] = {
        {"graph messages 1M x 16 -> 100k nodes", 1 << 20, 16, 100000},
        {"pooling 100k x 64 -> 1000 graphs", 100000, 64, 1000},
        {"few segments 1M x 4 -> 8", 1 << 20, 4, 8},
    };
    for (const SegmentCase& c : segments) {
        if (skip(std::string("segment ") + c.name)) {
            continue;
        }
        const auto n = static_cast<std::size_t>(c.rows * c.inner);
        const auto outputs = static_cast<std::size_t>(c.segments * c.inner);
        bench::Arrays arrays(n, 2);
        float* data = arrays[0];
        float* out = arrays[1];
        bench::fill_a(data, n);
        std::vector<std::int64_t> ids(static_cast<std::size_t>(c.rows));
        std::uint32_t state = 12345;
        for (auto& id : ids) {
            state = state * 1664525u + 1013904223u;
            id = static_cast<std::int64_t>((state >> 8) % static_cast<std::uint32_t>(c.segments));
        }
        const cpu::SegmentShape s{c.rows, c.inner, c.segments};
        table.section(std::string("segment ") + c.name);
        for (const auto& [label, op] :
             std::vector<std::pair<std::string, cpu::SegmentOp>>{{"unsorted_segment_sum",
                                                                  cpu::SegmentOp::Sum},
                                                                 {"unsorted_segment_max",
                                                                  cpu::SegmentOp::Max}}) {
            sweep.run(label, 4.0 * n + 8.0 * c.rows,
                      [&] { cpu::segment_reduce_f32_sequential(data, ids.data(), out, s, op); },
                      [&] { cpu::segment_reduce_f32_parallel(data, ids.data(), out, s, op); },
                      out, outputs, 0.0);
        }
    }

    // ---- einsum and pairwise distances at the op level --------------------------------------
    if (skip("einsum") && skip("pairwise")) {
        cpu::set_max_threads(maximum_threads);
        return 0;
    }
    bench::Table flops("GFLOP/s", 1e9, "vs gemm", "");
    cpu::set_max_threads(maximum_threads);
    flops.section("einsum and pairwise_squared_distances, " + std::to_string(maximum_threads) +
                  " threads (vs = gemm_strided_batched on the same data)");
    {
        const std::vector<float> q = std::vector<float>(8 * 12 * 256 * 64, 0.5f);
        const mf::Tensor tq = mf::Tensor::from_vector(q, {8, 12, 256, 64});
        const mf::Tensor tk = mf::Tensor::from_vector(q, {8, 12, 256, 64});
        const double work = 2.0 * 8 * 12 * 256 * 256 * 64;
        mf::Tensor result;
        settle();
        const bench::Sample gemm = bench::measure(
            config,
            [&] { result = mf::gemm_strided_batched(tq, tk, 1.0f, nullptr, 0.0f, false, true); },
            [&] { return static_cast<double>(result.numel()); });
        flops.row("bhqd,bhkd->bhqk", "gemm_strided_batched", std::to_string(maximum_threads),
                  gemm, work, &gemm);
        settle();
        const bench::Sample ein = bench::measure(
            config, [&] { result = mf::einsum("bhqd,bhkd->bhqk", {tq, tk}); },
            [&] { return static_cast<double>(result.numel()); });
        flops.row("bhqd,bhkd->bhqk", "einsum", std::to_string(maximum_threads), ein, work, &gemm);
    }
    {
        const auto xs = std::vector<float>(4096 * 128, 0.25f);
        const auto ys = std::vector<float>(1024 * 128, 0.5f);
        const mf::Tensor tx = mf::Tensor::from_vector(xs, {4096, 128});
        const mf::Tensor ty = mf::Tensor::from_vector(ys, {1024, 128});
        const double work = 2.0 * 4096 * 1024 * 128;
        mf::Tensor result;
        settle();
        const bench::Sample gemm =
            bench::measure(config, [&] { result = mf::gemm(tx, ty, -2.0f, nullptr, 0.0f, false, true); },
                           [&] { return static_cast<double>(result.numel()); });
        flops.row("4096x1024 d=128", "gemm (x y^T)", std::to_string(maximum_threads), gemm, work,
                  &gemm);
        settle();
        const bench::Sample pair =
            bench::measure(config, [&] { result = mf::pairwise_squared_distances(tx, ty); },
                           [&] { return static_cast<double>(result.numel()); });
        flops.row("4096x1024 d=128", "pairwise", std::to_string(maximum_threads), pair, work,
                  &gemm);
    }
    cpu::set_max_threads(maximum_threads);
}

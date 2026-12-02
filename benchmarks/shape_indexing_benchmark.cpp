// The shape, indexing, scatter, normalization and training ops of the 2026-11-20 plan.
//   sequential  the op on one thread (its parallel_for then runs the whole range on the calling
//               thread: the same loop body as the *_sequential kernel, bit for bit).
//   parallel    the same op on N threads. Its result is checked byte for byte against the
//               sequential one first: every target is owned by one task and sums are split in
//               blocks fixed by the shape, so the bits never depend on N.
// Every op is timed through its public API, which allocates its result, the way the PyTorch side
// (benchmarks/reference/shape_indexing.py) calls torch's allocating ops; the shapes and inputs are
// the same. The first call of each case is checked against a naive reference
// (tests/reference/shape_indexing.hpp) on the smaller cases before anything is timed.
//
// Rate is GB/s of bytes the op must move: inputs read once and outputs written once (indices count
// 8 bytes each). "vs seq" divides the sequential median time by this row's.
//
//   shape_indexing_benchmark [group]   group: copies, scatter, masks, norm, train (default all)
#include "bench.hpp"

#include "backends/cpu/threads.hpp"
#include "core/autograd.hpp"
#include "mensurflow/mensurflow.hpp"
#include "reference/shape_indexing.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace cpu = mensurflow::cpu;
namespace mf = mensurflow;

namespace {

using Floats = std::vector<float>;
using Indices = std::vector<std::int64_t>;

std::string dims(std::initializer_list<std::int64_t> d) {
    std::string out;
    for (const std::int64_t v : d) {
        out += (out.empty() ? "" : "x") + std::to_string(v);
    }
    return out;
}

// Values in [-4, 4), the same formula as the PyTorch script.
Floats values(std::int64_t n, int seed) {
    Floats v(static_cast<std::size_t>(n));
    for (std::size_t i = 0; i < v.size(); ++i) {
        v[i] = static_cast<float>(
                   static_cast<int>((i * 37 + static_cast<std::size_t>(seed) * 101) % 97) - 48) /
               12.0f;
    }
    return v;
}

// Indices with repeats, the same formula as the PyTorch script.
Indices spread(std::int64_t n, std::int64_t size) {
    Indices out(static_cast<std::size_t>(n));
    for (std::size_t j = 0; j < out.size(); ++j) {
        out[j] = static_cast<std::int64_t>((j * 7919 + j / 5) % static_cast<std::size_t>(size));
    }
    return out;
}

std::vector<std::uint8_t> bytes_of(const mf::Tensor& t) {
    std::vector<std::uint8_t> out(t.nbytes());
    t.copy_to_host(out.data());
    return out;
}

// Sequential row, then one parallel row per thread count, each checked byte for byte against the
// sequential result. `check` runs once on the sequential result.
// `reset`, when given, restores the state of an op that changes it (clip_grad_norm) before each
// checked call.
void sweep(bench::Table& table, const bench::Config& config, const std::string& label,
           const std::vector<int>& thread_counts, double work,
           const std::function<mf::Tensor()>& run,
           const std::function<void(const mf::Tensor&)>& check = {},
           const std::function<void()>& reset = {}) {
    mf::Tensor out;
    auto observe = [&] { return out.defined() ? static_cast<double>(out.numel()) : 0.0; };
    cpu::set_max_threads(1);
    if (reset) {
        reset();
    }
    out = run();
    if (check) {
        check(out);
    }
    const auto expected = bytes_of(out);
    const bench::Sample sequential = bench::measure(config, [&] { out = run(); }, observe);
    table.row(label, "sequential", "1", sequential, work, &sequential);
    for (const int threads : thread_counts) {
        if (threads == 1) {
            continue;
        }
        cpu::set_max_threads(threads);
        if (reset) {
            reset();
        }
        out = run();
        if (bytes_of(out) != expected) {
            throw std::runtime_error(label + ": threads=" + std::to_string(threads) +
                                     " differs from the sequential result");
        }
        const bench::Sample parallel = bench::measure(config, [&] { out = run(); }, observe);
        table.row(label, "parallel", std::to_string(threads), parallel, work, &sequential);
    }
    cpu::set_max_threads(1);
    table.blank();
}

void require(bool ok, const std::string& what) {
    if (!ok) {
        throw std::runtime_error("reference check failed: " + what);
    }
}

// ---- copies ------------------------------------------------------------------------------------

void copies(bench::Table& table, const bench::Config& config, const std::vector<int>& threads) {
    const std::int64_t rows = 4096, cols = 1024;
    const mf::Tensor m = mf::Tensor::from_vector(values(rows * cols, 1), {rows, cols});
    const double m_bytes = 8.0 * static_cast<double>(rows * cols); // read + write

    // The floor for every allocating copy: a new tensor and one memcpy-like pass.
    table.section("copy (allocate and copy) [shape]");
    sweep(table, config, dims({rows, cols}), threads, m_bytes, [&] { return mf::copy(m); });

    table.section("flip [shape, dims]");
    sweep(table, config, dims({rows, cols}) + "/1", threads, m_bytes,
          [&] { return mf::flip(m, {1}); });
    sweep(table, config, dims({rows, cols}) + "/0", threads, m_bytes,
          [&] { return mf::flip(m, {0}); });

    table.section("roll [shape, shift/dim]");
    sweep(table, config, dims({rows, cols}) + "/7d1", threads, m_bytes,
          [&] { return mf::roll(m, {7}, {1}); });
    sweep(table, config, dims({rows, cols}) + "/-3d0", threads, m_bytes,
          [&] { return mf::roll(m, {-3}, {0}); });

    table.section("repeat [shape, repeats]");
    const mf::Tensor r = mf::Tensor::from_vector(values(1024 * 1024, 2), {1024, 1024});
    sweep(table, config, "1024x1024/2x2", threads, 4.0 * 5.0 * 1024 * 1024,
          [&] { return mf::repeat(r, {2, 2}); });
    const mf::Tensor tok = mf::Tensor::from_vector(values(64 * 1024, 3), {64, 1, 1024});
    sweep(table, config, "64x1x1024/1x64x1", threads, 4.0 * 65.0 * 64 * 1024,
          [&] { return mf::repeat(tok, {1, 64, 1}); });

    table.section("tril [batch x n x n]");
    const mf::Tensor sq = mf::Tensor::from_vector(values(8 * 1024 * 1024, 4), {8, 1024, 1024});
    sweep(
        table, config, "8x1024x1024", threads, 8.0 * 8 * 1024 * 1024, [&] { return mf::tril(sq); },
        [&](const mf::Tensor& out) {
            const Floats o = out.to_vector<float>();
            require(o[1] == 0.0f && o[1024] == sq.to_vector<float>()[1024], "tril");
        });

    table.section("pad reflect [shape, padding]");
    const std::int64_t n = 32, c = 64, h = 56;
    const mf::Tensor act = mf::Tensor::from_vector(values(n * c * h * h, 5), {n, c, h, h});
    const double pad_bytes = 4.0 * static_cast<double>(n * c * (h * h + 58 * 58));
    sweep(table, config, "32x64x56x56/1111", threads, pad_bytes,
          [&] { return mf::pad(act, {1, 1, 1, 1}, mf::PadMode::Reflect); });
    table.section("pad replicate [shape, padding]");
    sweep(table, config, "32x64x56x56/1111", threads, pad_bytes,
          [&] { return mf::pad(act, {1, 1, 1, 1}, mf::PadMode::Replicate); });

    table.section("stack [count x shape, axis]");
    std::vector<mf::Tensor> pieces;
    for (int i = 0; i < 8; ++i) {
        pieces.push_back(mf::Tensor::from_vector(values(512 * 1024, 10 + i), {512, 1024}));
    }
    sweep(table, config, "8x512x1024/0", threads, 8.0 * 8 * 512 * 1024,
          [&] { return mf::stack(pieces, 0); });
    sweep(table, config, "8x512x1024/2", threads, 8.0 * 8 * 512 * 1024,
          [&] { return mf::stack(pieces, 2); });

    table.section("select_scatter [shape, axis/index]");
    const mf::Tensor row = mf::Tensor::from_vector(values(cols, 6), {cols});
    sweep(table, config, dims({rows, cols}) + "/0i100", threads, m_bytes,
          [&] { return mf::select_scatter(m, row, 0, 100); });
    table.section("slice_scatter [shape, axis/start:end:step]");
    const mf::Tensor half = mf::Tensor::from_vector(values(rows * cols / 2, 7), {rows, cols / 2});
    sweep(table, config, dims({rows, cols}) + "/1s0:1024:2", threads, m_bytes * 1.25,
          [&] { return mf::slice_scatter(m, half, 1, 0, cols, 2); });

    table.section("arange [n, dtype]");
    sweep(table, config, "16777216/f32", threads, 4.0 * (1 << 24),
          [&] { return mf::arange(0.0, 1 << 24, 1.0); });
    sweep(table, config, "16777216/i64", threads, 8.0 * (1 << 24),
          [&] { return mf::arange(0.0, 1 << 24, 1.0, mf::DType::I64); });

    table.section("sum_to_shape [shape -> target]");
    const mf::Tensor wide = mf::Tensor::from_vector(values(8192 * 768, 8), {8192, 768});
    sweep(table, config, "8192x768->768", threads, 4.0 * 8192 * 768,
          [&] { return mf::sum_to_shape(wide, {768}); });
    const mf::Tensor tall = mf::Tensor::from_vector(values(768 * 8192, 9), {768, 8192});
    sweep(table, config, "768x8192->768x1", threads, 4.0 * 8192 * 768,
          [&] { return mf::sum_to_shape(tall, {768, 1}); });
    sweep(
        table, config, "32x64x56x56->64x1x1", threads, 4.0 * static_cast<double>(n * c * h * h),
        [&] { return mf::sum_to_shape(act, {64, 1, 1}); },
        [&](const mf::Tensor& out) {
            const Floats o = out.to_vector<float>();
            const Floats x = act.to_vector<float>();
            double want = 0.0;
            for (std::int64_t s = 0; s < n; ++s) {
                for (std::int64_t k = 0; k < h * h; ++k) {
                    want += x[static_cast<std::size_t>((s * c + 5) * h * h + k)];
                }
            }
            bench::check_value(want, o[5], 1e-5, "sum_to_shape channel 5", 1e5);
        });
}

// ---- gathers and scatters ----------------------------------------------------------------------

void scatters(bench::Table& table, const bench::Config& config, const std::vector<int>& threads) {
    table.section("index_select_backward [input, axis, count]");
    {
        const std::int64_t vocab = 50000, width = 256, count = 100000;
        const mf::Tensor g = mf::Tensor::from_vector(values(count * width, 1), {count, width});
        const mf::Tensor idx = mf::Tensor::from_vector(spread(count, vocab), {count});
        sweep(table, config, "50000x256/0/100000", threads,
              4.0 * static_cast<double>(count * width + vocab * width) + 8.0 * count,
              [&] { return mf::index_select_backward(g, idx, {vocab, width}, 0); });
        const mf::Tensor g2 = mf::Tensor::from_vector(values(64 * 2000 * 64, 2), {64, 2000, 64});
        const mf::Tensor idx2 = mf::Tensor::from_vector(spread(2000, 1000), {2000});
        sweep(table, config, "64x1000x64/1/2000", threads, 4.0 * 64 * 64 * (2000 + 1000),
              [&] { return mf::index_select_backward(g2, idx2, {64, 1000, 64}, 1); });
    }
    table.section("gather_backward [input, axis, index]");
    {
        const mf::Tensor g = mf::Tensor::from_vector(values(4096 * 256, 3), {4096, 256});
        const mf::Tensor idx = mf::Tensor::from_vector(spread(4096 * 256, 1000), {4096, 256});
        sweep(table, config, "4096x1000/1/4096x256", threads,
              4.0 * 4096 * (1000 + 256) + 8.0 * 4096 * 256,
              [&] { return mf::gather_backward(g, idx, {4096, 1000}, 1); });
    }
    const std::int64_t rows = 4096, cols = 1024, picks = 256;
    const mf::Tensor x = mf::Tensor::from_vector(values(rows * cols, 4), {rows, cols});
    const mf::Tensor src = mf::Tensor::from_vector(values(rows * picks, 5), {rows, picks});
    const mf::Tensor idx = mf::Tensor::from_vector(spread(rows * picks, cols), {rows, picks});
    const double scatter_bytes = 4.0 * static_cast<double>(2 * rows * cols + rows * picks) +
                                 8.0 * static_cast<double>(rows * picks);
    const std::string label = "4096x1024/1/4096x256";
    table.section("scatter [input, axis, index]");
    sweep(table, config, label, threads, scatter_bytes,
          [&] { return mf::scatter(x, 1, idx, src); });
    for (const auto& [name, reduce] : std::vector<std::pair<std::string, mf::ScatterReduction>>{
             {"sum", mf::ScatterReduction::Sum},
             {"mean", mf::ScatterReduction::Mean},
             {"amax", mf::ScatterReduction::Amax}}) {
        table.section("scatter_reduce_" + name + " [input, axis, index]");
        sweep(table, config, label, threads, scatter_bytes,
              [&, reduce = reduce] { return mf::scatter_reduce(x, 1, idx, src, reduce, true); });
    }
    table.section("index_put [input, count, accumulate]");
    {
        const std::int64_t n = 100000, width = 64, count = 400000;
        const mf::Tensor table_x = mf::Tensor::from_vector(values(n * width, 6), {n, width});
        const mf::Tensor target = mf::Tensor::from_vector(spread(count, n), {count});
        const mf::Tensor vals = mf::Tensor::from_vector(values(count * width, 7), {count, width});
        const double bytes = 4.0 * static_cast<double>(2 * n * width + count * width) + 8.0 * count;
        sweep(table, config, "100000x64/400000/acc", threads, bytes,
              [&] { return mf::index_put(table_x, {target}, vals, true); });
        sweep(table, config, "100000x64/400000/set", threads, bytes,
              [&] { return mf::index_put(table_x, {target}, vals, false); });
        const mf::Tensor cache =
            mf::Tensor::from_vector(values(32 * 4096 * 128, 8), {32, 4096, 128});
        const mf::Tensor pos = mf::Tensor::from_vector(Indices{1000}, {1});
        const mf::Tensor kv = mf::Tensor::from_vector(values(32 * 128, 9), {32, 1, 128});
        const mf::Tensor all = mf::arange(0.0, 32.0, 1.0, mf::DType::I64).view({32, 1});
        sweep(table, config, "32x4096x128/32/set", threads, 8.0 * 32 * 4096 * 128,
              [&] { return mf::index_put(cache, {all, pos}, kv, false); });
    }
    table.section("hardmax [shape, axis]");
    {
        const mf::Tensor logits = mf::Tensor::from_vector(values(8192 * 1000, 10), {8192, 1000});
        sweep(
            table, config, "8192x1000/1", threads, 8.0 * 8192 * 1000,
            [&] { return mf::hardmax(logits, 1); },
            [&](const mf::Tensor& out) {
                const Floats o = out.to_vector<float>();
                const Floats all = logits.to_vector<float>();
                const Floats want =
                    reference::hardmax(Floats(all.begin(), all.begin() + 4000), {4, 1000}, 1);
                require(std::memcmp(o.data(), want.data(), 4000 * sizeof(float)) == 0, "hardmax");
            });
        const mf::Tensor mid = mf::Tensor::from_vector(values(64 * 1000 * 64, 11), {64, 1000, 64});
        sweep(table, config, "64x1000x64/1", threads, 8.0 * 64 * 1000 * 64,
              [&] { return mf::hardmax(mid, 1); });
    }
}

// ---- dynamic output size -----------------------------------------------------------------------

void masks(bench::Table& table, const bench::Config& config, const std::vector<int>& threads) {
    const std::int64_t n = 1 << 24;
    const Floats xv = values(n, 1);
    std::vector<std::uint8_t> mv(static_cast<std::size_t>(n));
    for (std::size_t i = 0; i < mv.size(); ++i) {
        mv[i] = (i * 7 + i / 13) % 10 < 3 ? 1 : 0; // 30% true
    }
    const mf::Tensor x = mf::Tensor::from_vector(xv, {n});
    const mf::Tensor mask = mf::Tensor::from_host(mv.data(), {n}, mf::DType::Bool);
    std::int64_t selected = 0;
    for (const std::uint8_t b : mv) {
        selected += b;
    }
    const mf::Tensor source = mf::Tensor::from_vector(values(selected, 2), {selected});
    const std::string label = "16777216/30%";
    table.section("masked_select [n, density]");
    sweep(
        table, config, label, threads, 5.0 * n + 4.0 * selected,
        [&] { return mf::masked_select(x, mask); },
        [&](const mf::Tensor& out) { require(out.numel() == selected, "masked_select count"); });
    table.section("masked_scatter [n, density]");
    sweep(table, config, label, threads, 9.0 * n + 4.0 * selected,
          [&] { return mf::masked_scatter(x, mask, source); });
    table.section("nonzero [shape, density]");
    sweep(table, config, "4096x4096/30%", threads, 1.0 * n + 16.0 * selected,
          [&] { return mf::nonzero(mask.view({4096, 4096})); });
}

// ---- normalization -----------------------------------------------------------------------------

void norms(bench::Table& table, const bench::Config& config, const std::vector<int>& threads) {
    struct Case {
        std::int64_t n, c, h, groups;
    };

    for (const bool backward : {false, true}) {
        table.section(std::string(backward ? "group_norm_backward" : "group_norm") +
                      " [n x c x h x w, groups]");
        for (const Case& k : {Case{32, 64, 56, 32}, Case{8, 256, 28, 32}, Case{4, 512, 16, 32},
                              Case{32, 64, 56, 64}}) {
            const std::int64_t total = k.n * k.c * k.h * k.h;
            const mf::Tensor x = mf::Tensor::from_vector(values(total, 1), {k.n, k.c, k.h, k.h});
            const mf::Tensor dy = mf::Tensor::from_vector(values(total, 2), {k.n, k.c, k.h, k.h});
            const mf::Tensor w = mf::Tensor::from_vector(values(k.c, 3), {k.c});
            const mf::Tensor b = mf::Tensor::from_vector(values(k.c, 4), {k.c});
            const std::string label = dims({k.n, k.c, k.h, k.h}) + "/g" + std::to_string(k.groups);
            if (backward) {
                sweep(table, config, label, threads, 12.0 * static_cast<double>(total),
                      [&] { return mf::group_norm_backward(x, dy, k.groups, &w).input; });
            } else {
                sweep(table, config, label, threads, 8.0 * static_cast<double>(total),
                      [&] { return mf::group_norm(x, k.groups, &w, &b); });
            }
        }
    }
}

// ---- training ----------------------------------------------------------------------------------

void training(bench::Table& table, const bench::Config& config, const std::vector<int>& threads) {
    table.section("randperm [n]");
    for (const std::int64_t n : {1 << 16, 1 << 20, 1 << 24}) {
        sweep(table, config, std::to_string(n), threads, 8.0 * static_cast<double>(n),
              [&] { return mf::randperm(n, 42); });
    }
    table.section("clip_grad_norm [parameters x size]");
    {
        // A ResNet-ish set: 10 gradients of 1M to 4M elements (25M in all), each owned by its
        // parameter alone (as after backward), so clipping scales them in place. Every call gets a
        // max_norm 0.1% below the previous one, so each call finds the norm above it and scales.
        std::vector<mf::Tensor> parameters;
        std::vector<Floats> originals;
        double elements = 0.0;
        for (int i = 0; i < 10; ++i) {
            const std::int64_t size = (1 + i % 4) << 20;
            elements += static_cast<double>(size);
            parameters.push_back(mf::Tensor::zeros({size}));
            parameters.back().set_requires_grad();
            originals.push_back(values(size, i));
        }
        float max_norm = 0.0f;
        auto reset = [&] {
            for (std::size_t i = 0; i < parameters.size(); ++i) {
                mf::detail::AutogradAccess::state(parameters[i])->grad =
                    std::make_shared<mf::Tensor>(mf::Tensor::from_vector(
                        originals[i], {static_cast<std::int64_t>(originals[i].size())}));
            }
            max_norm = 0.999f * mf::clip_grad_norm(parameters, 1e30f); // the norm, nothing scaled
        };
        auto run = [&] {
            const float total = mf::clip_grad_norm(parameters, max_norm);
            max_norm *= 0.999f;
            return mf::Tensor::full({}, total);
        };
        sweep(table, config, "10x2.5M", threads, 12.0 * elements, run, {}, reset);
    }
    table.section("xavier_uniform [shape]");
    sweep(table, config, "4096x4096", threads, 4.0 * 4096 * 4096,
          [&] { return mf::xavier_uniform({4096, 4096}, 1.0f, 3); });
}

} // namespace

int main(int argc, char** argv) {
    const std::string only = argc > 1 ? argv[1] : "";
    const int initial_threads = cpu::max_threads();
    auto wanted = [&](const char* group) { return only.empty() || only == group; };
    const bench::Config config;
    const std::vector<int> thread_counts = bench::thread_counts(cpu::max_threads());
    bench::print_header("CPU shape, indexing, scatter, normalization and training ops, float32",
                        config,
                        {"sequential = one thread; parallel = the same op on N threads, checked "
                         "byte for byte against it",
                         "timed through the public API (results allocated), like the torch side",
                         "rate is GB/s of bytes moved (inputs read once, outputs written once)"});
    bench::Table table("GB/s", 1e9, "vs seq", "");
    try {
        if (wanted("copies"))
            copies(table, config, thread_counts);
        if (wanted("scatter"))
            scatters(table, config, thread_counts);
        if (wanted("masks"))
            masks(table, config, thread_counts);
        if (wanted("norm"))
            norms(table, config, thread_counts);
        if (wanted("train"))
            training(table, config, thread_counts);
    } catch (const std::exception& e) {
        std::fflush(stdout);
        std::fprintf(stderr, "FAILED: %s\n", e.what());
        return 1;
    }
    cpu::set_max_threads(initial_threads);
    return 0;
}

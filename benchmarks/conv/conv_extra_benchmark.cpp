// Grouped, dilated and depthwise conv2d (forward and both gradients), conv1d and conv_transpose2d,
// adaptive / global pooling and upsampling: sequential versus parallel kernels on layers from real
// networks (MobileNetV2, ResNeXt, DeepLab, U-Net, Whisper, Mamba, ResNet's head, FPN).
//
//   conv_extra_benchmark [--threads=1,6,12,24] [--only=name]
//
// Convolutions are rated in GFLOP/s (2 * multiply-adds); pooling and upsampling in GB/s of the
// input read plus the output written. conv1d and conv_transpose2d are timed through the op (they
// lower to conv2d kernels), at each thread count. The PyTorch side is
// benchmarks/reference/conv_extra.py.
#include "bench.hpp"

#include "backends/cpu/ops/conv/adaptive_pool.hpp"
#include "backends/cpu/ops/conv/conv2d_grouped.hpp"
#include "backends/cpu/ops/conv/upsample.hpp"
#include "backends/cpu/threads.hpp"
#include "mensurflow/mensurflow.hpp"

#include <chrono>
#include <cstdint>
#include <functional>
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

struct Sweep {
    const bench::Config& config;
    const std::vector<int>& thread_counts;

    void run(bench::Table& table, const std::string& name, double work,
             const std::function<void()>& seq, const std::function<void()>& par,
             const float* result, std::size_t length, double rel_tol) const {
        cpu::set_max_threads(1);
        seq();
        const std::vector<float> want(result, result + length);
        settle();
        const bench::Sample base =
            bench::measure(config, seq, [&] { return bench::checksum(result, length); });
        table.row(name, "seq", "1", base, work, &base);
        for (int threads : thread_counts) {
            cpu::set_max_threads(threads);
            par();
            bench::check_close(want.data(), result, length, rel_tol, name);
            settle();
            const bench::Sample sample =
                bench::measure(config, par, [&] { return bench::checksum(result, length); });
            table.row(name, "par", std::to_string(threads), sample, work, &base);
        }
    }
};

struct ConvCase {
    const char* name;
    cpu::GroupedConvShape s; // h_out and w_out filled in below
};

cpu::GroupedConvShape complete(cpu::GroupedConvShape s) {
    s.h_out = (s.h + 2 * s.pad_h - s.dilation_h * (s.kh - 1) - 1) / s.stride_h + 1;
    s.w_out = (s.w + 2 * s.pad_w - s.dilation_w * (s.kw - 1) - 1) / s.stride_w + 1;
    return s;
}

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
    bench::print_header(
        "grouped / dilated / depthwise conv2d, conv1d, conv_transpose2d, pooling, upsampling",
        config,
        {"seq = *_f32_sequential on one thread; par = *_f32_parallel",
         "conv rate = GFLOP/s (2 * multiply-adds); pool/upsample rate = GB/s in + out"});
    const Sweep sweep{config, thread_counts};

    // ---- conv2d with groups and dilation ----------------------------------------------------
    // n, c_in, h, w, c_out, kh, kw, stride_h, stride_w, pad_h, pad_w, dil_h, dil_w, groups
    const ConvCase convs[] = {
        {"MobileNetV2 dw 144x56x56 b32", {32, 144, 56, 56, 144, 3, 3, 1, 1, 1, 1, 1, 1, 144}},
        {"MobileNetV2 dw 96x112x112 s2 b32", {32, 96, 112, 112, 96, 3, 3, 2, 2, 1, 1, 1, 1, 96}},
        {"MobileNetV2 dw 384x14x14 b32", {32, 384, 14, 14, 384, 3, 3, 1, 1, 1, 1, 1, 1, 384}},
        {"MobileNetV2 dw 144x56x56 b1", {1, 144, 56, 56, 144, 3, 3, 1, 1, 1, 1, 1, 1, 144}},
        {"ResNeXt g32 128x56x56 b8", {8, 128, 56, 56, 128, 3, 3, 1, 1, 1, 1, 1, 1, 32}},
        {"ResNeXt g32 256x28x28 b1", {1, 256, 28, 28, 256, 3, 3, 1, 1, 1, 1, 1, 1, 32}},
        {"DeepLab d6 256x33x33 b4", {4, 256, 33, 33, 256, 3, 3, 1, 1, 6, 6, 6, 6, 1}},
        {"dilated d2 64x56x56 b8", {8, 64, 56, 56, 64, 3, 3, 1, 1, 2, 2, 2, 2, 1}},
    };
    bench::Table conv_table("GFLOP/s", 1e9, "vs seq", "");
    for (const ConvCase& c : convs) {
        if (skip(c.name)) {
            continue;
        }
        const cpu::GroupedConvShape s = complete(c.s);
        const std::int64_t cig = s.c_in / s.groups;
        const double flops = 2.0 * static_cast<double>(s.n * s.c_out * s.h_out * s.w_out) *
                             static_cast<double>(cig * s.kh * s.kw);
        const auto nx = static_cast<std::size_t>(s.n * s.c_in * s.h * s.w);
        const auto nw = static_cast<std::size_t>(s.c_out * cig * s.kh * s.kw);
        const auto ny = static_cast<std::size_t>(s.n * s.c_out * s.h_out * s.w_out);
        bench::Arrays xa(nx, 2);
        bench::Arrays ya(ny, 2);
        bench::Arrays wa(nw, 2);
        bench::fill_a(xa[0], nx);
        bench::fill_b(wa[0], nw);
        bench::fill_b(ya[1], ny);
        std::vector<float> bias(static_cast<std::size_t>(s.c_out), 0.125f);
        conv_table.section(std::string("conv2d ") + c.name);
        sweep.run(
            conv_table, "forward", flops,
            [&] { cpu::conv2d_grouped_f32_sequential(xa[0], wa[0], bias.data(), ya[0], s); },
            [&] { cpu::conv2d_grouped_f32_parallel(xa[0], wa[0], bias.data(), ya[0], s); }, ya[0],
            ny, 1e-5);
        sweep.run(
            conv_table, "backward data", flops,
            [&] { cpu::conv2d_grouped_backward_data_f32_sequential(ya[1], wa[0], xa[1], s); },
            [&] { cpu::conv2d_grouped_backward_data_f32_parallel(ya[1], wa[0], xa[1], s); }, xa[1],
            nx, 1e-5);
        sweep.run(
            conv_table, "backward weight", flops,
            [&] { cpu::conv2d_grouped_backward_weight_f32_sequential(ya[1], xa[0], wa[1], s); },
            [&] { cpu::conv2d_grouped_backward_weight_f32_parallel(ya[1], xa[0], wa[1], s); },
            wa[1], nw, 1e-5);
    }

    // ---- conv1d and conv_transpose2d through the op ------------------------------------------
    struct OpCase {
        const char* name;
        double flops;
        std::function<mf::Tensor()> run;
    };
    const mf::Tensor whisper_x = mf::Tensor::full({8, 80, 3000}, 0.5);
    const mf::Tensor whisper_w = mf::Tensor::full({384, 80, 3}, 0.01);
    const mf::Tensor mamba_x = mf::Tensor::full({8, 1536, 1024}, 0.5);
    const mf::Tensor mamba_w = mf::Tensor::full({1536, 1, 4}, 0.25);
    const mf::Tensor unet_x = mf::Tensor::full({8, 128, 32, 32}, 0.5);
    const mf::Tensor unet_w = mf::Tensor::full({128, 64, 2, 2}, 0.01);
    const mf::Tensor dcgan_x = mf::Tensor::full({32, 256, 8, 8}, 0.5);
    const mf::Tensor dcgan_w = mf::Tensor::full({256, 128, 4, 4}, 0.01);
    const OpCase ops[] = {
        {"conv1d Whisper 80>384 k3 L3000 b8", 2.0 * 8 * 384 * 3000 * 80 * 3,
         [&] { return mf::conv1d(whisper_x, whisper_w, nullptr, 1, 1); }},
        {"conv1d Mamba causal dw 1536 k4 L1024 b8", 2.0 * 8 * 1536 * 1027 * 4,
         [&] { return mf::conv1d(mamba_x, mamba_w, nullptr, 1, 3, 1, 1536); }},
        {"conv_transpose2d U-Net 128>64 k2 s2 32x32 b8", 2.0 * 8 * 128 * 32 * 32 * 64 * 4,
         [&] { return mf::conv_transpose2d(unet_x, unet_w, nullptr, {2, 2}); }},
        {"conv_transpose2d DCGAN 256>128 k4 s2 p1 8x8 b32", 2.0 * 32 * 256 * 8 * 8 * 128 * 16,
         [&] { return mf::conv_transpose2d(dcgan_x, dcgan_w, nullptr, {2, 2}, {1, 1}); }},
    };
    bench::Table op_table("GFLOP/s", 1e9, "vs 1 thread", "");
    for (const OpCase& c : ops) {
        if (skip(c.name)) {
            continue;
        }
        op_table.section(c.name);
        mf::Tensor result;
        bench::Sample base;
        bool first = true;
        std::vector<int> counts{1};
        counts.insert(counts.end(), thread_counts.begin(), thread_counts.end());
        for (int threads : counts) {
            cpu::set_max_threads(threads);
            settle();
            const bench::Sample sample = bench::measure(
                config, [&] { result = c.run(); }, [&] { return static_cast<double>(result.numel()); });
            if (first) {
                base = sample;
                first = false;
            }
            op_table.row("op", "conv", std::to_string(threads), sample, c.flops, &base);
        }
    }

    // ---- Pooling and upsampling -------------------------------------------------------------
    bench::Table bytes_table("GB/s", 1e9, "vs seq", "");
    struct PoolCase {
        const char* name;
        cpu::AdaptivePoolShape s;
    };
    const PoolCase pools[] = {
        {"ResNet head 2048x7x7 -> 1x1 b32", {32, 2048, 7, 7, 1, 1}},
        {"VGG adaptive 512x14x14 -> 7x7 b32", {32, 512, 14, 14, 7, 7}},
        {"adaptive 256x13x13 -> 6x6 b32", {32, 256, 13, 13, 6, 6}},
    };
    for (const PoolCase& c : pools) {
        if (skip(c.name)) {
            continue;
        }
        const auto& s = c.s;
        const auto nx = static_cast<std::size_t>(s.n * s.c * s.h * s.w);
        const auto ny = static_cast<std::size_t>(s.n * s.c * s.h_out * s.w_out);
        bench::Arrays xa(nx, 2);
        bench::Arrays ya(ny, 2);
        bench::fill_a(xa[0], nx);
        bench::fill_b(ya[1], ny);
        std::vector<std::int64_t> idx(ny);
        const double bytes = 4.0 * static_cast<double>(nx + ny);
        bytes_table.section(std::string("pool ") + c.name);
        sweep.run(
            bytes_table, "adaptive_avg_pool2d", bytes,
            [&] { cpu::adaptive_avg_pool2d_f32_sequential(xa[0], ya[0], s); },
            [&] { cpu::adaptive_avg_pool2d_f32_parallel(xa[0], ya[0], s); }, ya[0], ny, 1e-6);
        sweep.run(
            bytes_table, "adaptive_avg backward", bytes,
            [&] { cpu::adaptive_avg_pool2d_backward_f32_sequential(ya[1], xa[1], s); },
            [&] { cpu::adaptive_avg_pool2d_backward_f32_parallel(ya[1], xa[1], s); }, xa[1], nx,
            1e-6);
        if (s.h_out == 1 && s.w_out == 1) {
            sweep.run(
                bytes_table, "global_max_pool2d", bytes,
                [&] { cpu::global_max_pool2d_f32_sequential(xa[0], ya[0], idx.data(), s); },
                [&] { cpu::global_max_pool2d_f32_parallel(xa[0], ya[0], idx.data(), s); }, ya[0],
                ny, 0.0);
        }
    }

    struct UpCase {
        const char* name;
        cpu::UpsampleShape s;
    };
    const UpCase ups[] = {
        {"FPN 2x 256x64x64 b8", {8, 256, 64, 64, 128, 128, false}},
        {"segmentation 4x 21x64x64 b8", {8, 21, 64, 64, 256, 256, false}},
        {"U-Net 2x 64x128x128 b4", {4, 64, 128, 128, 256, 256, false}},
    };
    for (const UpCase& c : ups) {
        if (skip(c.name)) {
            continue;
        }
        const auto& s = c.s;
        const auto nx = static_cast<std::size_t>(s.n * s.c * s.h * s.w);
        const auto ny = static_cast<std::size_t>(s.n * s.c * s.h_out * s.w_out);
        bench::Arrays xa(nx, 2);
        bench::Arrays ya(ny, 2);
        bench::fill_a(xa[0], nx);
        bench::fill_b(ya[1], ny);
        const double bytes = 4.0 * static_cast<double>(nx + ny);
        bytes_table.section(std::string("upsample ") + c.name);
        sweep.run(
            bytes_table, "nearest", bytes,
            [&] { cpu::upsample_nearest2d_f32_sequential(xa[0], ya[0], s); },
            [&] { cpu::upsample_nearest2d_f32_parallel(xa[0], ya[0], s); }, ya[0], ny, 0.0);
        sweep.run(
            bytes_table, "nearest backward", bytes,
            [&] { cpu::upsample_nearest2d_backward_f32_sequential(ya[1], xa[1], s); },
            [&] { cpu::upsample_nearest2d_backward_f32_parallel(ya[1], xa[1], s); }, xa[1], nx,
            0.0);
        sweep.run(
            bytes_table, "bilinear", bytes,
            [&] { cpu::upsample_bilinear2d_f32_sequential(xa[0], ya[0], s); },
            [&] { cpu::upsample_bilinear2d_f32_parallel(xa[0], ya[0], s); }, ya[0], ny, 0.0);
        sweep.run(
            bytes_table, "bilinear backward", bytes,
            [&] { cpu::upsample_bilinear2d_backward_f32_sequential(ya[1], xa[1], s); },
            [&] { cpu::upsample_bilinear2d_backward_f32_parallel(ya[1], xa[1], s); }, xa[1], nx,
            0.0);
    }
    cpu::set_max_threads(maximum_threads);
}

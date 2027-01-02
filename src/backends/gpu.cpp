// The GPU ops: each builds the dispatches of our kernels and runs them on the device's backend. See gpu.hpp.
#include "backends/gpu.hpp"

#include "backends/cpu/backend.hpp"
#include "ops/ops.hpp"
#include <mensurflow/movement.hpp>
#include "runtime/memory.hpp"
#include "tensor/layout.hpp"
#include "tensor/tensor.hpp"
#if MENSURFLOW_HAS_METAL
#include "backends/metal/backend.hpp"
#endif
#if MENSURFLOW_HAS_VULKAN
#include "backends/vulkan/backend.hpp"
#endif
#include "backends/cuda/backend.hpp"

#include <algorithm>
#include <cstring>
#include <map>
#include <mutex>
#include <stdexcept>

namespace mensurflow {

// ---- kernel sources, for the backends that compile at run time ----

static const char* kernel_text(const std::string& name) {
    struct Text {
        const char* name;
        const char* text;
    };
    static const Text texts[] = {
        {"prelude",
#include "kernels/prelude.inc"
        },
        {"map",
#include "kernels/map.inc"
        },
        {"where",
#include "kernels/where.inc"
        },
        {"reduce",
#include "kernels/reduce.inc"
        },
        {"dot",
#include "kernels/dot.inc"
        },
        {"gemv",
#include "kernels/gemv.inc"
        },
        {"ger",
#include "kernels/ger.inc"
        },
        {"rows",
#include "kernels/rows.inc"
        },
        {"segments",
#include "kernels/segments.inc"
        },
        {"conv",
#include "kernels/conv.inc"
        },
        {"pool",
#include "kernels/pool.inc"
        },
        {"triangle",
#include "kernels/triangle.inc"
        },
        {"scan",
#include "kernels/scan.inc"
        },
        {"generate",
#include "kernels/generate.inc"
        },
        {"offsets",
#include "kernels/offsets.inc"
        },
        {"gather",
#include "kernels/gather.inc"
        },
        {"scatter",
#include "kernels/scatter.inc"
        },
        {"compact",
#include "kernels/compact.inc"
        },
        {"sort",
#include "kernels/sort.inc"
        },
        {"radix",
#include "kernels/radix.inc"
        },
        {"attention",
#include "kernels/attention.inc"
        },
        {"search",
#include "kernels/search.inc"
        },
        {"gemm",
#include "kernels/gemm.inc"
        },
    };
    for (const Text& t : texts) {
        if (name == t.name) {
            return t.text;
        }
    }
    throw std::logic_error("mensurflow: internal: no GPU kernel " + name);
}

// The kernel file in its four parts around the language's entry point (prelude.h explains the parts).
static std::string build_source(const GpuCall& call, bool cuda, bool simdgroup_matrix) {
    std::string defines = cuda ? "#define MF_CUDA 1\n" : "#define MF_MSL 1\n";
    if (simdgroup_matrix) {
        defines += "#define MF_SIMDGROUP_MATRIX 1\n";
    }
    for (size_t i = 0; i + 1 < call.variant.size(); i += 2) { // "x1o3": X_ID 1, O_ID 3
        defines += std::string("#define ") + char(call.variant[i] - 'a' + 'A') + "_ID " + call.variant[i + 1] + "\n";
    }
    const std::string kernel = kernel_text(call.kernel);
    const auto part = [&](int n) { return "#define MF_PART " + std::to_string(n) + "\n" + kernel + "\n#undef MF_PART\n"; };
    std::string s = defines + kernel_text("prelude") + "\n";
    if (cuda) {
        return s + part(1) + "extern \"C\" __global__ void mf_kernel(\n" + part(2) + "int OP) {\n" + part(3) + part(4) + "}\n";
    }
    return s + "constant uint OP_CODE [[function_constant(0)]];\n#define OP int(OP_CODE)\n" + part(1) +
           "kernel void mf_kernel(\n" + part(2) +
           "    uint mf_lid [[thread_position_in_threadgroup]], uint mf_block [[threads_per_threadgroup]],\n"
           "    uint mf_wg [[threadgroup_position_in_grid]], uint mf_groups [[threadgroups_per_grid]],\n"
           "    uint mf_gid [[thread_position_in_grid]], uint mf_nthreads [[threads_per_grid]],\n"
           "    uint mf_lane [[thread_index_in_simdgroup]], uint mf_sg [[simdgroup_index_in_threadgroup]],\n"
           "    uint mf_sg_size [[threads_per_simdgroup]], uint mf_subgroups [[simdgroups_per_threadgroup]]) {\n" +
           part(3) + part(4) + "}\n";
}

const std::string& gpu_kernel_source(const GpuCall& call, bool cuda, bool simdgroup_matrix) {
    static std::mutex lock;
    static std::map<std::string, std::string>& sources = *new std::map<std::string, std::string>;
    std::lock_guard<std::mutex> guard(lock);
    std::string& s = sources[std::string(cuda ? "cuda/" : simdgroup_matrix ? "msl-matrix/" : "msl/") + call.kernel + "_" +
                             call.variant];
    if (s.empty()) {
        s = build_source(call, cuda, simdgroup_matrix);
    }
    return s;
}

// ---- launching ----

void gpu_launch(const GpuCall& call, Device device) {
    switch (device.kind) {
#if MENSURFLOW_HAS_METAL
    case DeviceKind::metal:
        return metal_launch(call, device);
#endif
#if MENSURFLOW_HAS_VULKAN
    case DeviceKind::vulkan:
        return vulkan_launch(call, device);
#endif
    case DeviceKind::cuda:
        return cuda_run(call, device);
    default:
        break;
    }
    not_implemented(call.kernel, device);
}

uint32_t gpu_block_limit(const GpuCall& call, Device device) {
    switch (device.kind) {
#if MENSURFLOW_HAS_METAL
    case DeviceKind::metal:
        return metal_block_limit(call, device);
#endif
#if MENSURFLOW_HAS_VULKAN
    case DeviceKind::vulkan:
        return vulkan_block_limit(device);
#endif
    default:
        return 1024;
    }
}

GpuLaunch map_launch(const Kernel& how) { return {uint32_t(how.block ? how.block : 256), uint32_t(how.items ? how.items : 1)}; }

GpuLaunch reduce_launch(const Kernel& how) {
    return {uint32_t(how.block ? how.block : 256), uint32_t(how.items ? how.items : 16)};
}

uint32_t map_groups(uint32_t n, GpuLaunch launch, uint32_t most) {
    const uint64_t per_group = uint64_t(launch.block) * launch.items;
    return uint32_t(std::clamp<uint64_t>((uint64_t(n) + per_group - 1) / per_group, 1, most));
}

void block_too_large(const char* op, uint32_t block, uint64_t most, Device device) {
    throw std::invalid_argument("mensurflow: " + std::string(op) + ": block = " + std::to_string(block) + " is more than " +
                                name(device) + " runs in one workgroup (" + std::to_string(most) + ")");
}

static const uint32_t most_groups = 65535;

// A dtype as a variant letter's id ("x" + 1 for i32): src/backends/kernels/prelude.h.
static std::string id(char letter, DType dtype) { return std::string(1, letter) + std::to_string(int(dtype)); }

// A size or offset as the kernels' 32-bit index; std::invalid_argument past 2^32.
static uint32_t index32(const char* op, int64_t value) {
    if (value < 0 || value > int64_t(UINT32_MAX)) {
        throw std::invalid_argument(std::string("mensurflow: ") + op +
                                    ": the GPU kernels index with 32 bits, and this op reaches past element 2^32");
    }
    return uint32_t(value);
}

// The dimensions of an index space as the kernels take them: at most 6 (gpu_map_dims).
static uint32_t space_rank(const char* op, const Shape& shape) {
    if (shape.size() > size_t(gpu_map_dims)) {
        throw std::invalid_argument(std::string("mensurflow: ") + op + ": the GPU kernel takes up to " +
                                    std::to_string(gpu_map_dims) + " dimensions here; this has " +
                                    std::to_string(shape.size()));
    }
    return uint32_t(shape.size());
}

// ---- index errors ----

namespace {
struct StatusWord {
    Tensor tensor;
    bool armed = false; // a kernel bound it since the last check
};
std::mutex status_lock;
std::vector<std::string>& check_names() {
    static std::vector<std::string>& names = *new std::vector<std::string>;
    return names;
}
std::map<std::pair<int, int>, StatusWord>& status_words() {
    static std::map<std::pair<int, int>, StatusWord>& words = *new std::map<std::pair<int, int>, StatusWord>;
    return words;
}
} // namespace

uint32_t gpu_check_code(const char* op) {
    std::lock_guard<std::mutex> guard(status_lock);
    std::vector<std::string>& names = check_names();
    const auto found = std::find(names.begin(), names.end(), op);
    if (found != names.end()) {
        return uint32_t(found - names.begin()) + 1;
    }
    names.push_back(op);
    return uint32_t(names.size());
}

const Tensor& gpu_status(Device device) {
    std::lock_guard<std::mutex> guard(status_lock);
    StatusWord& s = status_words()[{int(device.kind), device.index}];
    if (!s.tensor.storage) {
        s.tensor = device_empty({1}, device, Writer::host, DType::i32);
        const uint32_t zero = 0;
        write_device(s.tensor, device, &zero, sizeof(zero));
    }
    s.armed = true;
    return s.tensor;
}

void gpu_check_errors(Device device) {
    std::lock_guard<std::mutex> guard(status_lock);
    const auto found = status_words().find({int(device.kind), device.index});
    if (found == status_words().end() || !found->second.armed) {
        return;
    }
    StatusWord& s = found->second;
    s.armed = false;
    uint32_t code = 0;
    read_device(s.tensor, device, &code, sizeof(code));
    if (code == 0) {
        return;
    }
    const uint32_t zero = 0;
    write_device(s.tensor, device, &zero, sizeof(zero));
    const std::string op = code <= check_names().size() ? check_names()[code - 1] : "a kernel";
    throw std::invalid_argument("mensurflow: " + op + " on " + name(device) +
                                ": an index was out of range, so its result is not valid (a GPU kernel reports this "
                                "when values next come back to the host)");
}

// ---- elementwise ----

static void run_map(const char* op, uint32_t code, const Tensor& out, const Tensor& x, const Tensor* y, float a, float b,
                    const Kernel& how) {
    if (numel(out) == 0) {
        return;
    }
    const GpuLaunch launch = map_launch(how);
    const GpuMapParams p = gpu_map_params(op, map_loop(out, {&x, y}), a, b);
    GpuCall call;
    call.kernel = "map";
    call.variant = id('x', x.dtype) + id('o', out.dtype);
    call.op = code;
    call.buffers = {{&x, false}, {y ? y : &x, false}, {&out, true}};
    call.params = params_bytes(p);
    call.groups = map_groups(p.n, launch, most_groups);
    call.block = launch.block;
    gpu_launch(call, how.device);
}

void gpu_unary(UnaryOp op, const Tensor& out, const Tensor& x, float a, float b, const Kernel& how) {
    run_map(name_of(op), uint32_t(op), out, x, nullptr, a, b, how);
}

void gpu_binary(BinaryOp op, const Tensor& out, const Tensor& x, const Tensor& y, float a, float b, const Kernel& how) {
    run_map(name_of(op), uint32_t(op), out, x, &y, a, b, how);
}

void gpu_cast(const Tensor& out, const Tensor& x, const Kernel& how) { run_map("cast", 0, out, x, nullptr, 0, 0, how); }

struct WhereParams {
    uint32_t n, rank, c_off, x_off, y_off;
    uint32_t shape[6], c_str[6], x_str[6], y_str[6];
};

void gpu_where(const Tensor& out, const Tensor& condition, const Tensor& x, const Tensor& y, const Kernel& how) {
    if (numel(out) == 0) {
        return;
    }
    const MapLoop loop = map_loop(out, {&condition, &x, &y});
    const GpuMapParams checked = gpu_map_params("where", loop, 0, 0); // dimensions and 32-bit indices
    WhereParams p = {};
    p.n = checked.n;
    p.rank = checked.rank;
    p.c_off = uint32_t(loop.offsets[1]);
    p.x_off = uint32_t(loop.offsets[2]);
    p.y_off = uint32_t(loop.offsets[3]);
    for (uint32_t d = 0; d < p.rank; ++d) {
        p.shape[d] = uint32_t(loop.shape[d]);
        p.c_str[d] = uint32_t(loop.strides[1][d]);
        p.x_str[d] = uint32_t(loop.strides[2][d]);
        p.y_str[d] = uint32_t(loop.strides[3][d]);
    }
    const GpuLaunch launch = map_launch(how);
    GpuCall call;
    call.kernel = "where";
    call.variant = id('x', x.dtype);
    call.buffers = {{&condition, false}, {&x, false}, {&y, false}, {&out, true}};
    call.params = params_bytes(p);
    call.groups = map_groups(p.n, launch, most_groups);
    call.block = launch.block;
    gpu_launch(call, how.device);
}

struct GenerateParams {
    uint32_t n, seed_lo, seed_hi, start_lo, start_hi, step_lo, step_hi;
    float a, b;
};

static void run_generate(uint32_t op, const Tensor& out, GenerateParams p, const Kernel& how) {
    p.n = index32("generate", numel(out));
    if (p.n == 0) {
        return;
    }
    const GpuLaunch launch = map_launch(how);
    GpuCall call;
    call.kernel = "generate";
    call.variant = id('o', out.dtype);
    call.op = op;
    call.buffers = {{&out, true}};
    call.params = params_bytes(p);
    call.groups = map_groups(p.n, launch, most_groups);
    call.block = launch.block;
    gpu_launch(call, how.device);
}

void gpu_arange(const Tensor& out, double start, double step, const Kernel& how) {
    GenerateParams p = {};
    p.a = float(start);
    p.b = float(step);
    const auto saturated = [](double v) { // as cast: 2^63 and above is the largest i64
        return v >= 9223372036854775807.0 ? INT64_MAX : v <= -9223372036854775808.0 ? INT64_MIN : int64_t(v);
    };
    const auto first = uint64_t(saturated(start)), by = uint64_t(saturated(step));
    p.start_lo = uint32_t(first);
    p.start_hi = uint32_t(first >> 32);
    p.step_lo = uint32_t(by);
    p.step_hi = uint32_t(by >> 32);
    run_generate(0, out, p, how);
}

void gpu_random(int kind, const Tensor& out, uint64_t seed, float a, float b, const Kernel& how) {
    GenerateParams p = {};
    p.seed_lo = uint32_t(seed);
    p.seed_hi = uint32_t(seed >> 32);
    p.a = a;
    p.b = b;
    run_generate(kind == 4 ? 3 : uint32_t(kind), out, p, how); // the hash is the integer variant's op 3
}

// ---- reductions ----

static void launch_reduce(ReduceOp op, const Tensor& out, const Tensor& x, const GpuReduceParams& p, GpuLaunch launch,
                          Device device) {
    const uint64_t threads = uint64_t(p.outputs) * p.groups_per_out;
    const uint64_t work = p.mode == 0 ? (threads + launch.block - 1) / launch.block : threads;
    GpuCall call;
    call.kernel = "reduce";
    call.variant = id('x', x.dtype) + id('o', out.dtype);
    call.op = uint32_t(op);
    call.buffers = {{&x, false}, {&out, true}};
    call.params = params_bytes(p);
    call.groups = uint32_t(std::clamp<uint64_t>(work, 1, most_groups));
    call.block = launch.block;
    gpu_launch(call, device);
}

// Reduces each run in `pieces` pieces into a [outputs, pieces] partial, then the pieces into out (in the
// mode p has: 0 or 1).
static void reduce_in_pieces(ReduceOp op, const Tensor& out, const Tensor& x, GpuReduceParams p, int64_t pieces, float scale,
                             GpuLaunch launch, Device device) {
    Tensor partial = device_empty({int64_t(p.outputs) * pieces}, device, Writer::gpu, out.dtype);
    p.groups_per_out = uint32_t(pieces);
    p.per_group = (p.n + uint32_t(pieces) - 1) / uint32_t(pieces);
    p.scale = 1;
    launch_reduce(op, partial, x, p, launch, device);
    GpuReduceParams q = {};
    q.outputs = p.outputs;
    q.rank = 1;
    q.n = uint32_t(pieces);
    q.stride = 1;
    q.per_group = uint32_t(pieces);
    q.groups_per_out = 1;
    q.mode = pieces <= 64 ? 0 : 1;
    q.scale = scale;
    q.shape[0] = p.outputs;
    q.x_str[0] = uint32_t(pieces);
    const bool summed = op == ReduceOp::sum_squares || op == ReduceOp::sum_abs; // squares (|x|) are taken once
    launch_reduce(summed ? ReduceOp::sum : op, out, partial, q, launch, device);
}

void gpu_reduce(ReduceOp op, const Tensor& out, const Tensor& x, const std::vector<int>& axes, float scale, const Kernel& how) {
    const Device device = how.device;
    const GpuLaunch launch = reduce_launch(how);
    int64_t n = 0, stride = 0;
    if (!reduced_run(x, axes, n, stride)) {
        throw std::logic_error("mensurflow: gpu_reduce: the reduced axes are not one run");
    }
    const Tensor kept = kept_view(x, axes);
    Tensor flat_out = out;
    flat_out.shape = kept.shape;
    flat_out.strides = contiguous_strides(kept.shape);
    GpuReduceParams p = gpu_reduce_params(name_of(op), map_loop(flat_out, {&kept}), n, stride, scale);
    if (p.outputs == 0) {
        return;
    }
    const bool arg = op == ReduceOp::argmax || op == ReduceOp::argmin;
    if (n <= 64) {
        p.mode = 0; // short runs: a workgroup per output would leave most of it idle
        return launch_reduce(op, out, x, p, launch, device);
    }
    // Runs down columns (the reduced axis is not the innermost, and neighbouring outputs are neighbours in
    // memory): a workgroup per output would read one element per memory line. Instead a thread per output,
    // so a warp reads consecutive elements, with each run cut into pieces of at least 32 elements until
    // there are about 64K threads to keep the GPU busy.
    if (stride != 1 && p.outputs >= 32 && p.rank > 0 && p.x_str[p.rank - 1] == 1) {
        p.mode = 0;
        const int64_t pieces = arg ? 1 : std::clamp<int64_t>(65536 / p.outputs, 1, std::max<int64_t>(n / 32, 1));
        if (pieces == 1) {
            return launch_reduce(op, out, x, p, launch, device);
        }
        return reduce_in_pieces(op, out, x, p, pieces, scale, launch, device);
    }
    // Aim for about 1024 workgroups: few outputs over long runs are cut into pieces of at least block · items
    // elements (4096 by default), so each thread adds up `items` of them before the workgroup combines. The
    // arg ops keep one piece: their partial results would need their indices too.
    const int64_t piece = int64_t(launch.block) * launch.items;
    const int64_t pieces = arg || p.outputs >= 512 ? 1 : std::clamp<int64_t>(1024 / p.outputs, 1, (n + piece - 1) / piece);
    if (pieces == 1) {
        return launch_reduce(op, out, x, p, launch, device);
    }
    return reduce_in_pieces(op, out, x, p, pieces, scale, launch, device);
}

struct ScanParams {
    uint32_t lines, size, inner, piece, pieces, reverse, has_carry, mode;
};

static void launch_scan(bool product, const Tensor& out, const Tensor& x, const Tensor& carry, const ScanParams& p,
                        GpuLaunch launch, Device device) {
    const uint64_t work = uint64_t(p.lines) * p.pieces;
    GpuCall call;
    call.kernel = "scan";
    call.variant = id('x', x.dtype) + id('o', out.dtype);
    call.op = product ? 1 : 0;
    call.buffers = {{&x, false}, {&carry, false}, {&out, true}};
    call.params = params_bytes(p);
    call.groups = uint32_t(std::clamp<uint64_t>(p.mode == 1 ? (work + launch.block - 1) / launch.block : work, 1, most_groups));
    call.block = launch.block;
    gpu_launch(call, device);
}

void gpu_scan(bool product, const Tensor& out, const Tensor& x, int axis, bool reverse, const Kernel& how) {
    int64_t outer = 1, size = x.shape[size_t(axis)], inner = 1;
    for (int d = 0; d < rank(x); ++d) {
        if (d != axis) {
            (d < axis ? outer : inner) *= x.shape[size_t(d)];
        }
    }
    const GpuLaunch launch = reduce_launch(how);
    if (launch.block > 1024) {
        block_too_large("cumsum", launch.block, 1024, how.device); // the kernel's shared arrays
    }
    ScanParams p = {};
    p.lines = index32("cumsum", outer * inner);
    p.size = index32("cumsum", size);
    p.inner = index32("cumsum", inner);
    p.reverse = reverse ? 1 : 0;
    p.mode = inner > 1 ? 1 : 0; // see scan.h: a workgroup per line along memory, a thread per line across it
    index32("cumsum", numel(x));
    // Enough lines: one piece each. Otherwise the lines are cut into pieces, whose totals (a first reduce)
    // are scanned, so each piece starts from the total of the pieces before it: up to about 1024
    // workgroups of at least a tile each (mode 0), or 16K threads of at least 32 elements each (mode 1).
    const int64_t pieces = p.mode == 1 ? std::clamp<int64_t>(16384 / p.lines, 1, std::max<int64_t>(size / 32, 1))
                                       : std::clamp<int64_t>(1024 / p.lines, 1, (size + 1023) / 1024);
    if (pieces == 1) {
        p.piece = p.size;
        p.pieces = 1;
        return launch_scan(product, out, x, x, p, launch, how.device);
    }
    p.piece = uint32_t((size + pieces - 1) / pieces);
    p.pieces = uint32_t((size + p.piece - 1) / p.piece);
    Tensor totals = device_empty({int64_t(p.lines) * p.pieces}, how.device, Writer::gpu, out.dtype);
    GpuReduceParams r = {};
    r.outputs = p.lines;
    r.rank = 2;
    r.n = p.size;
    r.stride = p.inner;
    r.per_group = p.piece;
    r.groups_per_out = p.pieces;
    r.mode = p.mode == 1 ? 0 : 1; // the reduce's coalesced mode for either layout (reduce.h)
    r.scale = 1;
    r.shape[0] = uint32_t(outer);
    r.shape[1] = p.inner;
    r.x_str[0] = p.size * p.inner;
    r.x_str[1] = 1;
    launch_reduce(product ? ReduceOp::prod : ReduceOp::sum, totals, x, r, launch, how.device);
    totals.shape = {int64_t(p.lines), int64_t(p.pieces)}; // the pieces of each line in a row
    totals.strides = contiguous_strides(totals.shape);
    Tensor carries = device_empty(totals.shape, how.device, Writer::gpu, out.dtype);
    gpu_scan(product, carries, totals, 1, reverse, how);
    p.has_carry = 1;
    launch_scan(product, out, x, carries, p, launch, how.device);
}

struct GpuGemvParams { // gemv.h's GemvParams
    uint32_t m, n, a_off, a_row, a_col, x_off, x_str, y_off, y_str, has_y, mode;
    float alpha, beta;
};

// The kernels index a storage with 32-bit element offsets.
static void require_small_storage(const char* op, const Tensor& t) {
    if (t.storage->bytes / int64_t(dtype_size(t.dtype)) > int64_t(UINT32_MAX)) {
        throw std::invalid_argument(std::string("mensurflow: ") + op +
                                    ": the GPU kernel takes tensors whose storage has fewer than 2^32 elements");
    }
}

Tensor gpu_gemv(const Tensor& a, bool trans_a, const Tensor& x, const Tensor* y, float alpha, float beta, Device device) {
    require_small_storage("gemv", a);
    require_small_storage("gemv", x);
    const int64_t m = trans_a ? a.shape[1] : a.shape[0], n = trans_a ? a.shape[0] : a.shape[1];
    const int64_t a_row = trans_a ? a.strides[1] : a.strides[0], a_col = trans_a ? a.strides[0] : a.strides[1];
    Tensor out = device_empty({m}, device, Writer::gpu);
    if (m == 0) {
        return out;
    }
    const bool thread_per_output = a_col != 1 && a_row == 1; // 32 outputs per workgroup
    const uint32_t block = 256;
    GpuGemvParams p = {uint32_t(m), uint32_t(n), uint32_t(a.offset), uint32_t(a_row), uint32_t(a_col),
                       uint32_t(x.offset), uint32_t(x.strides[0]), 0, 0, 0, thread_per_output ? 1u : 0u, alpha, beta};
    if (y) {
        require_small_storage("gemv", *y);
        p.y_off = uint32_t(y->offset);
        p.y_str = uint32_t(y->strides[0]);
        p.has_y = 1;
    }
    GpuCall call;
    call.kernel = "gemv";
    call.variant = "x0";
    call.buffers = {{&a, false}, {&x, false}, {y ? y : &x, false}, {&out, true}};
    call.params = params_bytes(p);
    // Mode 1 has 32 outputs per workgroup (a column each), mode 0 8 (a row per subgroup of 32 threads).
    call.groups = uint32_t(std::clamp<int64_t>(thread_per_output ? (m + 31) / 32 : (m + 7) / 8, 1, int64_t(most_groups)));
    call.block = block;
    gpu_launch(call, device);
    return out;
}

struct GpuGerParams { // ger.h's GerParams
    uint32_t m, n, a_off, a_row, a_col, x_off, x_str, y_off, y_str;
    float alpha;
};

Tensor gpu_ger(float alpha, const Tensor& x, const Tensor& y, const Tensor& a, Device device) {
    for (const Tensor* t : {&x, &y, &a}) {
        require_small_storage("ger", *t);
    }
    const int64_t m = a.shape[0], n = a.shape[1];
    Tensor out = device_empty({m, n}, device, Writer::gpu);
    if (m * n == 0) {
        return out;
    }
    GpuCall call;
    call.kernel = "ger";
    call.variant = "x0";
    call.buffers = {{&a, false}, {&x, false}, {&y, false}, {&out, true}};
    call.params = params_bytes(GpuGerParams{uint32_t(m), uint32_t(n), uint32_t(a.offset), uint32_t(a.strides[0]),
                                            uint32_t(a.strides[1]), uint32_t(x.offset), uint32_t(x.strides[0]),
                                            uint32_t(y.offset), uint32_t(y.strides[0]), alpha});
    call.groups = uint32_t(std::clamp<int64_t>((m * n + 255) / 256, 1, int64_t(most_groups)));
    call.block = 256;
    gpu_launch(call, device);
    return out;
}

static const char* name_of(RowsOp op) {
    switch (op) {
    case RowsOp::softmax: return "softmax";
    case RowsOp::log_softmax: return "log_softmax";
    case RowsOp::layer_norm: return "layer_norm";
    case RowsOp::rms_norm: return "rms_norm";
    case RowsOp::var: return "var";
    case RowsOp::std: return "std";
    }
    return "rows";
}

struct GpuRowsParams { // rows.h's RowsParams
    uint32_t rows, n, x_off, has_w, has_b, w_off, b_off, w_groups, w_per, w_inner;
    float eps;
    uint32_t causal, causal_l;
    int32_t causal_shift;
    uint32_t step;
};

Tensor gpu_rows(RowsOp op, const Tensor& x, int64_t n, const RowsWeights& weights, float eps, const Kernel& how,
                int64_t step) {
    require_small_storage(name_of(op), x);
    const int64_t rows = n == 0 ? 0 : numel(x) / n;
    const bool per_row = op == RowsOp::var || op == RowsOp::std;
    Tensor out = device_empty(per_row ? Shape{rows} : x.shape, how.device, Writer::gpu);
    if (rows == 0 || n == 0) {
        return out;
    }
    const Tensor* w = weights.weight;
    const Tensor* b = weights.bias;
    GpuRowsParams p = {uint32_t(rows), uint32_t(n), uint32_t(x.offset), w ? 1u : 0u, b ? 1u : 0u,
                       w ? uint32_t(w->offset) : 0u, b ? uint32_t(b->offset) : 0u, uint32_t(weights.groups),
                       uint32_t(weights.per), uint32_t(weights.inner), eps, weights.causal_l > 0 ? 1u : 0u,
                       uint32_t(std::max<int64_t>(weights.causal_l, 1)), int32_t(weights.causal_shift), uint32_t(step)};
    GpuCall call;
    call.kernel = "rows";
    call.variant = "x0";
    call.op = uint32_t(op);
    call.buffers = {{&x, false}, {w ? w : &x, false}, {b ? b : &x, false}, {&out, true}};
    call.params = params_bytes(p);
    // A row of up to 32 · 16 elements is one subgroup's (32 threads on Apple and NVIDIA GPUs), 8 of them in
    // a workgroup of 256; a longer one has a workgroup of at least n / 16 threads, so that its row fits in
    // their registers (kernels/rows.h). Groups are counted for subgroups of 32: with other sizes the kernel
    // walks the rows the same way, only with more or fewer of them at a time.
    // The large blocks stay within what this kernel's pipeline takes: a row beyond their registers is read
    // from memory again, which is slower but the same result.
    const int64_t cache = 16, short_row = 32 * cache;
    const uint32_t most = std::min<uint32_t>(gpu_block_limit(call, how.device), 1024);
    uint32_t block = 256;
    if (n > short_row) {
        block = 64;
        while (2 * block <= most && int64_t(block) * cache < n) {
            block *= 2;
        }
    }
    if (step > 1) { // rows across memory: 32 rows a workgroup, each in block / 32 slices
        block = most / 32 * 32;
    }
    block = uint32_t(how.block ? how.block : int(block));
    if (step > 1 && (block < 32 || block % 32 != 0)) {
        throw std::invalid_argument("mensurflow: " + std::string(name_of(op)) + ": block must be a multiple of 32 here, got " +
                                    std::to_string(block));
    }
    const int64_t per_group = step > 1 ? 32 : n <= short_row ? std::max<int64_t>(block / 32, 1) : 1;
    call.groups = uint32_t(std::min<int64_t>((rows + per_group - 1) / per_group, int64_t(most_groups)));
    call.block = block;
    gpu_launch(call, how.device);
    return out;
}

int64_t gemm_k_split(int64_t tiles, int64_t k, int64_t bk, bool use_c) {
    if (use_c || tiles >= 64 || k < 1024) {
        return 0;
    }
    const int64_t slices = std::clamp<int64_t>(std::min(256 / tiles, k / 256), 1, 64);
    if (slices < 2) {
        return 0;
    }
    const int64_t per = (k + slices - 1) / slices;
    return (per + bk - 1) / bk * bk;
}

void gpu_sum_slices(const Tensor& out, const Tensor& partial, int64_t slices, float alpha, Device device) {
    const int64_t batch = out.shape.size() == 3 ? out.shape[0] : 1, mn = numel(out) / std::max<int64_t>(batch, 1);
    Tensor sums = out;
    sums.shape = {batch, mn};
    sums.strides = {mn, 1};
    Tensor parts = partial;
    parts.shape = {batch, slices, mn};
    parts.strides = {slices * mn, mn, 1};
    Kernel how;
    how.device = device;
    gpu_reduce(ReduceOp::sum, sums, parts, {1}, alpha, how);
}

struct GpuGemmParams { // gemm.h's GemmParams
    uint32_t m, n, k, a_off, a_row, a_col, b_off, b_row, b_col, c_off, c_row, c_col, has_c;
    float alpha, beta;
    uint32_t a_batch, b_batch, count, k_split;
};

Tensor gpu_gemm(const Tensor& a, const Tensor& b, const Tensor* c, const GemmParams& what, Device device) {
    const size_t r = a.shape.size(); // 2, or 3 for a batch
    const int64_t batch = r == 3 ? a.shape[0] : 1;
    const int64_t m = what.trans_a ? a.shape[r - 1] : a.shape[r - 2], k = what.trans_a ? a.shape[r - 2] : a.shape[r - 1];
    const int64_t n = what.trans_b ? b.shape[r - 2] : b.shape[r - 1];
    Tensor out = device_empty(r == 3 ? Shape{batch, m, n} : Shape{m, n}, device, Writer::gpu);
    if (m == 0 || n == 0 || batch == 0) {
        return out;
    }
    require_small_storage("gemm", a);
    require_small_storage("gemm", b);
    const auto u = [](int64_t v) { return index32("gemm", v); };
    const bool use_c = c && what.beta != 0; // with beta = 0, C is not read (BLAS: even NaNs do not matter)
    GpuGemmParams p = {};
    p.m = u(m), p.n = u(n), p.k = u(k);
    // op(X)[i][j] is X[j][i] when transposed: swap the strides.
    p.a_off = u(a.offset), p.a_row = u(a.strides[what.trans_a ? r - 1 : r - 2]), p.a_col = u(a.strides[what.trans_a ? r - 2 : r - 1]);
    p.b_off = u(b.offset), p.b_row = u(b.strides[what.trans_b ? r - 1 : r - 2]), p.b_col = u(b.strides[what.trans_b ? r - 2 : r - 1]);
    if (use_c) {
        require_small_storage("gemm", *c);
        p.has_c = 1;
        p.c_off = u(c->offset);
        p.c_row = rank(*c) == 2 ? u(c->strides[0]) : 0; // a [n] C is one row, repeated for every row of out
        p.c_col = u(c->strides[rank(*c) - 1]);
    }
    const int64_t tiles = ((m + 63) / 64) * ((n + 63) / 64) * batch;
    const int64_t k_split = gemm_k_split(tiles, k, 16, use_c);
    const int64_t slices = k_split ? (k + k_split - 1) / k_split : 1;
    // With split k the workgroups write their slices' products here, summed into out below.
    const Tensor partial = k_split ? device_empty({batch * slices, m, n}, device, Writer::gpu) : out;
    p.alpha = k_split ? 1.0f : what.alpha;
    p.beta = use_c ? what.beta : 0.0f;
    p.a_batch = r == 3 ? u(a.strides[0]) : 0;
    p.b_batch = r == 3 ? u(b.strides[0]) : 0;
    p.count = u(tiles * slices);
    p.k_split = u(k_split);
    GpuCall call;
    call.kernel = "gemm";
    call.variant = "x0";
    const bool aligned = m % 64 == 0 && n % 64 == 0 && k % 32 == 0;
    call.op = (aligned ? 1u : 0u) | (p.a_col == 1 ? 2u : 0u) | (p.b_row == 1 && p.b_col != 1 ? 4u : 0u);
    call.buffers = {{&a, false}, {&b, false}, {use_c ? c : &a, false}, {&partial, true}};
    call.params = params_bytes(p);
    call.block = 256;
    call.groups = std::min(p.count, most_groups);
    gpu_launch(call, device);
    if (k_split) {
        gpu_sum_slices(out, partial, slices, what.alpha, device);
    }
    return out;
}

struct GpuDotParams { // dot.h's DotParams
    uint32_t n, x_off, x_stride, y_off, y_stride, items;
};

Tensor gpu_dot(const Tensor& x, const Tensor& y, const Kernel& how) {
    const Device device = how.device;
    const uint32_t block = uint32_t(how.block ? how.block : 256), items = uint32_t(how.items ? how.items : 8);
    const int64_t n = x.shape[0];
    require_small_storage("dot", x);
    require_small_storage("dot", y);
    // At most 1024 workgroups (the grid walks the rest), so their partial sums are one more dispatch.
    const int64_t span = int64_t(block) * items;
    const uint32_t groups = uint32_t(std::clamp<int64_t>((n + span - 1) / span, 1, 1024));
    Tensor partial = device_empty({int64_t(groups)}, device, Writer::gpu);
    GpuCall call;
    call.kernel = "dot";
    call.variant = "x0";
    call.buffers = {{&x, false}, {&y, false}, {&partial, true}};
    call.params = params_bytes(GpuDotParams{uint32_t(n), uint32_t(x.offset), uint32_t(x.strides[0]), uint32_t(y.offset),
                                            uint32_t(y.strides[0]), items});
    call.groups = groups;
    call.block = block;
    gpu_launch(call, device);
    if (groups == 1) { // one workgroup wrote the whole sum
        partial.shape = {};
        partial.strides = {};
        return partial;
    }
    Tensor out = device_empty({}, device, Writer::gpu);
    GpuReduceParams q = {};
    q.outputs = 1;
    q.rank = 1;
    q.n = groups;
    q.stride = 1;
    q.per_group = groups;
    q.groups_per_out = 1;
    q.mode = groups <= 64 ? 0 : 1; // a thread adds up to 64 sums, a workgroup more
    q.scale = 1;
    q.shape[0] = 1;
    q.x_str[0] = groups;
    launch_reduce(ReduceOp::sum, out, partial, q, {256, 1}, device);
    return out;
}

// ---- indexing ----

GpuIndexing along_axis(const char* op, const Tensor& target, int axis, const Tensor& indices, bool wrap) {
    GpuIndexing at;
    at.op = op;
    at.shape = indices.shape;
    at.target_strides = target.strides;
    at.target_strides[size_t(axis)] = 0;
    at.target_offset = target.offset;
    at.index_strides = indices.strides;
    at.index_offset = indices.offset;
    at.axis_stride = target.strides[size_t(axis)];
    at.axis_size = target.shape[size_t(axis)];
    at.wrap = wrap;
    return at;
}

GpuIndexing by_offsets(const char* op, const Tensor& target, const Tensor& offsets, int64_t inner) {
    GpuIndexing at;
    at.op = op;
    at.shape = offsets.shape;
    at.shape.push_back(inner);
    at.target_strides.assign(at.shape.size(), 0);
    at.target_strides.back() = 1;
    at.target_offset = target.offset;
    at.index_strides = offsets.strides;
    at.index_strides.push_back(0);
    at.index_offset = offsets.offset;
    at.axis_stride = 1;
    at.axis_size = numel(target);
    at.wrap = false;
    return at;
}

struct GatherParams {
    uint32_t n, rank, x_off, i_off, axis_stride, axis_size, wrap, check;
    uint32_t shape[6], x_str[6], i_str[6];
};

void gpu_gather(const Tensor& out, const Tensor& x, const Tensor& indices, const GpuIndexing& at, const Kernel& how) {
    GatherParams p = {};
    p.n = index32(at.op, numel(at.shape));
    if (p.n == 0) {
        return;
    }
    p.rank = space_rank(at.op, at.shape);
    p.x_off = index32(at.op, at.target_offset);
    p.i_off = index32(at.op, at.index_offset);
    p.axis_stride = uint32_t(at.axis_stride);
    p.axis_size = index32(at.op, at.axis_size);
    p.wrap = at.wrap ? 1 : 0;
    p.check = gpu_check_code(at.op);
    for (uint32_t d = 0; d < p.rank; ++d) {
        p.shape[d] = uint32_t(at.shape[d]);
        p.x_str[d] = uint32_t(at.target_strides[d]);
        p.i_str[d] = uint32_t(at.index_strides[d]);
    }
    const GpuLaunch launch = map_launch(how);
    GpuCall call;
    call.kernel = "gather";
    call.variant = id('x', x.dtype) + id('i', indices.dtype);
    call.buffers = {{&x, false}, {&indices, false}, {&out, true}, {&gpu_status(how.device), true}};
    call.params = params_bytes(p);
    call.groups = map_groups(p.n, launch, most_groups);
    call.block = launch.block;
    gpu_launch(call, how.device);
}

struct ScatterParams {
    uint32_t n, rank, o_off, s_off, i_off, axis_stride, axis_size, wrap, check, fill, serial;
    float value;
    uint32_t shape[6], o_str[6], s_str[6], i_str[6];
};

void gpu_scatter(const Tensor& out, const Tensor* source, const Tensor& indices, const GpuIndexing& at, ScatterMode mode,
                 int fill, float value, const Kernel& how) {
    ScatterParams p = {};
    p.n = index32(at.op, numel(at.shape));
    if (p.n == 0) {
        return;
    }
    p.rank = space_rank(at.op, at.shape);
    p.o_off = index32(at.op, at.target_offset);
    p.s_off = index32(at.op, at.source_offset);
    p.i_off = index32(at.op, at.index_offset);
    p.axis_stride = uint32_t(at.axis_stride);
    p.axis_size = index32(at.op, at.axis_size);
    p.wrap = at.wrap ? 1 : 0;
    p.check = gpu_check_code(at.op);
    p.fill = uint32_t(fill);
    p.value = value;
    // Combinations of 64-bit or bool values run in order on one thread (scatter.h).
    const bool wide = out.dtype == DType::i64 || out.dtype == DType::boolean;
    p.serial = mode != ScatterMode::assign && fill == 0 && wide ? 1 : 0;
    for (uint32_t d = 0; d < p.rank; ++d) {
        p.shape[d] = uint32_t(at.shape[d]);
        p.o_str[d] = uint32_t(at.target_strides[d]);
        p.s_str[d] = source ? uint32_t(at.source_strides[d]) : 0;
        p.i_str[d] = uint32_t(at.index_strides[d]);
    }
    uint32_t op = 0;
    switch (mode) {
    case ScatterMode::assign: op = 0; break;
    case ScatterMode::sum:
    case ScatterMode::mean: op = 1; break;
    case ScatterMode::prod: op = 2; break;
    case ScatterMode::amax: op = 3; break;
    case ScatterMode::amin: op = 4; break;
    }
    const GpuLaunch launch = map_launch(how);
    GpuCall call;
    call.kernel = "scatter";
    call.variant = id('x', out.dtype) + id('i', indices.dtype);
    call.op = op;
    call.buffers = {{&out, true}, {source ? source : &out, false}, {&indices, false}, {&gpu_status(how.device), true}};
    call.params = params_bytes(p);
    call.groups = p.serial ? 1 : map_groups(p.n, launch, most_groups);
    call.block = launch.block;
    gpu_launch(call, how.device);
}

struct OffsetsParams {
    uint32_t rows, k, i_off, per_batch, batch_stride, wrap, check;
    uint32_t sizes[8], strides[8];
};

Tensor gpu_offsets(const char* op, const Tensor& indices, const std::vector<int64_t>& sizes, const std::vector<int64_t>& strides,
                   int64_t per_batch, int64_t batch_stride, bool wrap, const Kernel& how) {
    const int64_t k = int64_t(sizes.size());
    if (k > 8) {
        throw std::invalid_argument(std::string("mensurflow: ") + op + ": the GPU kernel takes up to 8 index columns, got " +
                                    std::to_string(k));
    }
    const int64_t rows = k == 0 ? numel(indices) : numel(indices) / k;
    Tensor out = output_on({rows}, DType::i64, how.device);
    OffsetsParams p = {};
    p.rows = index32(op, rows);
    if (p.rows == 0) {
        return out;
    }
    p.k = uint32_t(k);
    p.i_off = index32(op, indices.offset);
    p.per_batch = index32(op, per_batch);
    p.batch_stride = index32(op, batch_stride);
    p.wrap = wrap ? 1 : 0;
    p.check = gpu_check_code(op);
    for (int64_t j = 0; j < k; ++j) {
        p.sizes[j] = index32(op, sizes[size_t(j)]);
        p.strides[j] = index32(op, strides[size_t(j)]);
    }
    const GpuLaunch launch = map_launch(how);
    GpuCall call;
    call.kernel = "offsets";
    call.variant = id('i', indices.dtype);
    call.buffers = {{&indices, false}, {&out, true}, {&gpu_status(how.device), true}};
    call.params = params_bytes(p);
    call.groups = map_groups(p.rows, launch, most_groups);
    call.block = launch.block;
    gpu_launch(call, how.device);
    return out;
}

struct CompactParams {
    uint32_t n, rank;
    uint32_t shape[6];
};

void gpu_compact(int op, const Tensor& out, const Tensor& mask, const Tensor& positions, const Tensor& x, const Shape& shape,
                 const Kernel& how) {
    CompactParams p = {};
    p.n = index32("compact", numel(mask));
    if (p.n == 0 || numel(out) == 0) {
        return;
    }
    p.rank = space_rank("nonzero", shape);
    for (uint32_t d = 0; d < p.rank; ++d) {
        p.shape[d] = uint32_t(shape[d]);
    }
    const GpuLaunch launch = map_launch(how);
    GpuCall call;
    call.kernel = "compact";
    call.variant = id('x', out.dtype) + id('i', positions.dtype);
    call.op = uint32_t(op);
    call.buffers = {{&mask, false}, {&positions, false}, {&x, false}, {&out, true}};
    call.params = params_bytes(p);
    call.groups = map_groups(p.n, launch, most_groups);
    call.block = launch.block;
    gpu_launch(call, how.device);
}

// ---- sorting ----

struct SortParams {
    uint32_t lines, size, padded, inner, k, j, descending, chunk;
};

struct RadixParams {
    uint32_t lines, size, inner, n, tiles, shift, value_bits, descending;
};

// Lines longer than the bitonic network's shared-memory chunk (kernels/radix.h): 4-bit digits of the
// value's key from the lowest (8 passes for 32-bit values, 16 for i64, 1 for bool), then of the line number
// when there are several lines. Each pass counts the digits of each tile of 1024 elements, scans the
// counts, and moves every element to its place, between two pairs of work buffers.
static void radix_sort(const Tensor& values, const Tensor& indices, const Tensor& x, int64_t outer, int64_t size,
                       int64_t inner, bool descending, const Kernel& how) {
    const int64_t lines = outer * inner, n = lines * size;
    if (n > int64_t(INT32_MAX)) {
        throw std::invalid_argument("mensurflow: sort: the GPU kernel sorts fewer than 2^31 elements at once");
    }
    const uint32_t block = 128, tile = block * 8; // radix.h's BLOCK · MF_RADIX_ITEMS
    RadixParams p = {};
    p.lines = uint32_t(lines);
    p.size = uint32_t(size);
    p.inner = uint32_t(inner);
    p.n = uint32_t(n);
    p.tiles = uint32_t((n + tile - 1) / tile);
    p.value_bits = x.dtype == DType::i64 ? 64 : x.dtype == DType::boolean ? 4 : 32;
    p.descending = descending ? 1 : 0;
    uint32_t line_bits = 0;
    while (line_bits < 32 && (uint64_t(lines - 1) >> line_bits) != 0) {
        line_bits += 4;
    }
    Tensor keys[2] = {device_empty({n}, how.device, Writer::gpu, x.dtype), device_empty({n}, how.device, Writer::gpu, x.dtype)};
    Tensor index[2] = {device_empty({n}, how.device, Writer::gpu, DType::i32),
                       device_empty({n}, how.device, Writer::gpu, DType::i32)};
    Tensor counts = device_empty({int64_t(16) * p.tiles}, how.device, Writer::gpu, DType::i32);
    Tensor offsets = device_empty(counts.shape, how.device, Writer::gpu, DType::i32);
    GpuCall call;
    call.kernel = "radix";
    call.variant = id('x', x.dtype);
    call.block = block;
    int from = 0; // the buffers holding the current order
    const auto run = [&](uint32_t op, uint64_t groups) {
        call.op = op;
        call.buffers = {{&x, false}, {&keys[from], true}, {&index[from], true}, {&keys[1 - from], true},
                        {&index[1 - from], true}, {&counts, true}, {&offsets, false}, {&values, true}, {&indices, true}};
        call.params = params_bytes(p);
        call.groups = uint32_t(std::clamp<uint64_t>(groups, 1, most_groups));
        gpu_launch(call, how.device);
    };
    run(0, (n + block - 1) / block);
    // i64 keys: the value digits some element differs in from the first (a bit each), read back so the
    // passes of the others, which would move nothing, are skipped. Values of 32 bits take every pass: the
    // wait for the plan would cost more than the passes it could save.
    uint32_t moves = ~0u;
    if (x.dtype == DType::i64) {
        run(4, p.tiles);
        moves = 0;
        for (int64_t bits : read_ints(slice(counts, 0, 0, p.tiles))) {
            moves |= uint32_t(bits);
        }
    }
    for (uint32_t shift = 0; shift < p.value_bits + line_bits; shift += 4) {
        if (shift < p.value_bits && (moves >> (shift / 4) & 1u) == 0) {
            continue;
        }
        p.shift = shift;
        run(1, p.tiles);
        gpu_scan(false, offsets, counts, 0, false, how);
        run(2, p.tiles);
        from = 1 - from;
    }
    run(3, (n + block - 1) / block);
}

void gpu_sort(const Tensor& values, const Tensor& indices, const Tensor& x, int axis, bool descending, const Kernel& how) {
    int64_t outer = 1, size = x.shape[size_t(axis)], inner = 1;
    for (int d = 0; d < rank(x); ++d) {
        if (d != axis) {
            (d < axis ? outer : inner) *= x.shape[size_t(d)];
        }
    }
    int64_t padded = 1;
    while (padded < size) {
        padded *= 2;
    }
    if (padded > 2048) {
        return radix_sort(values, indices, x, outer, size, inner, descending, how);
    }
    SortParams p = {};
    p.lines = index32("sort", outer * inner);
    p.size = index32("sort", size);
    p.padded = index32("sort", padded);
    index32("sort", int64_t(p.lines) * padded);
    p.inner = uint32_t(inner);
    p.descending = descending ? 1 : 0;
    // Passes with j < chunk run in shared memory: up to 2048 elements, four per thread at 512 threads (24 KB
    // at most: i64 keys and i32 indices).
    const uint32_t block = std::min<uint32_t>(map_launch(how).block, 512);
    p.chunk = std::min<uint32_t>(std::min<uint32_t>(4 * block, 2048), p.padded);
    Tensor keys = device_empty({int64_t(p.lines) * padded}, how.device, Writer::gpu, x.dtype);
    Tensor work = device_empty({int64_t(p.lines) * padded}, how.device, Writer::gpu, DType::i32);
    GpuCall call;
    call.kernel = "sort";
    call.variant = id('x', x.dtype);
    call.buffers = {{&x, false}, {&keys, true}, {&work, true}, {&values, true}, {&indices, true}};
    call.block = block;
    const auto run = [&](uint32_t op, uint64_t work_items, bool per_chunk) {
        call.op = op;
        call.params = params_bytes(p);
        call.groups = uint32_t(std::clamp<uint64_t>(per_chunk ? work_items : (work_items + block - 1) / block, 1, most_groups));
        gpu_launch(call, how.device);
    };
    const uint64_t chunks = uint64_t(p.lines) * p.padded / p.chunk;
    run(0, uint64_t(p.lines) * p.padded, false);
    run(2, chunks, true); // every k up to chunk
    for (uint32_t k = 2 * p.chunk; k <= p.padded; k *= 2) {
        p.k = k;
        for (uint32_t j = k / 2; j >= p.chunk; j /= 2) { // j >= chunk: across chunks, one pass each
            p.j = j;
            run(1, uint64_t(p.lines) * p.padded / 2, false);
        }
        run(3, chunks, true); // j < chunk: inside each chunk
    }
    run(4, uint64_t(p.lines) * p.size, false);
}

struct SearchParams {
    uint32_t count, m, per_row, rows, right;
};

void gpu_search(const Tensor& out, const Tensor& sorted, const Tensor& values, bool right, const Kernel& how) {
    SearchParams p = {};
    p.count = index32("searchsorted", numel(values));
    if (p.count == 0) {
        return;
    }
    p.m = index32("searchsorted", sorted.shape.back());
    p.rows = rank(sorted) == 1 ? 1 : 2;
    p.per_row = rank(sorted) == 1 ? p.count : index32("searchsorted", values.shape.back());
    p.right = right ? 1 : 0;
    const GpuLaunch launch = map_launch(how);
    GpuCall call;
    call.kernel = "search";
    call.variant = id('x', sorted.dtype);
    call.buffers = {{&sorted, false}, {&values, false}, {&out, true}};
    call.params = params_bytes(p);
    call.groups = map_groups(p.count, launch, most_groups);
    call.block = launch.block;
    gpu_launch(call, how.device);
}

struct GpuSegmentsParams { // segments.h's SegmentsParams
    uint32_t segments, d, data_off;
};

Tensor gpu_segment_sum(const Tensor& data, const Tensor& bounds, int64_t segments, const Kernel& how) {
    require_small_storage("segment_sum", data);
    Shape shape = data.shape;
    shape[0] = segments;
    Tensor out = device_empty(shape, how.device, Writer::gpu);
    const int64_t d = data.shape[0] == 0 ? 0 : numel(data) / data.shape[0];
    if (segments == 0 || d == 0) {
        if (numel(out) > 0) {
            return full_on(shape, 0, DType::f32, how.device);
        }
        return out;
    }
    GpuSegmentsParams p = {index32("segment_sum", segments), index32("segment_sum", d), uint32_t(data.offset)};
    GpuCall call;
    call.kernel = "segments";
    call.variant = "x0";
    call.op = d >= 64 ? 1 : 0;
    call.buffers = {{&data, false}, {&bounds, false}, {&out, true}};
    call.params = params_bytes(p);
    call.groups = uint32_t(std::min<int64_t>(segments, int64_t(most_groups)));
    call.block = uint32_t(how.block ? how.block : 256);
    gpu_launch(call, how.device);
    return out;
}

struct GpuConvParams { // conv.h's ConvParams
    uint32_t n, c, h, w, o, ho, wo, kh, kw, sh, sw, ph, pw, dh, dw, cg, og, x_off, w_off, b_off, has_b, count;
};

// op 0 direct, 2 implicit gemm, 3 transposed implicit gemm (kernels/conv.h); o the output's channels.
static Tensor conv_launch(int op, const Tensor& x, const Tensor& weight, const Tensor* bias, const ConvShape& s, int64_t o,
                          Device device) {
    const char* name = op == 3 ? "conv_transpose2d" : "conv2d";
    require_small_storage(name, x);
    Tensor out = device_empty({x.shape[0], o, s.ho, s.wo}, device, Writer::gpu);
    if (numel(out) == 0) {
        return out;
    }
    const int64_t c = x.shape[1], og = o / s.groups;
    // The gemms run a tile of 64 channels × 64 or 128 pixels of one phase per workgroup (a transposed
    // convolution has sh · sw phases), counted here for 64; the direct kernel 4 outputs of a row per thread.
    const int64_t phases = op == 3 ? s.sh * s.sw : 1;
    const int64_t grid = ((s.ho + s.sh - 1) / s.sh) * ((s.wo + s.sw - 1) / s.sw);
    const int64_t count = op == 0 ? x.shape[0] * o * s.ho * ((s.wo + 3) / 4)
                                  : x.shape[0] * s.groups * phases * ((og + 63) / 64) * (((op == 3 ? grid : s.ho * s.wo) + 63) / 64);
    const auto u = [&](int64_t v) { return index32(name, v); };
    GpuConvParams p = {u(x.shape[0]), u(c), u(x.shape[2]), u(x.shape[3]), u(o), u(s.ho), u(s.wo), u(s.kh), u(s.kw),
                       u(s.sh), u(s.sw), u(s.ph), u(s.pw), u(s.dh), u(s.dw), u(c / s.groups), u(og),
                       u(x.offset), u(weight.offset), bias ? u(bias->offset) : 0u, bias ? 1u : 0u, u(count)};
    GpuCall call;
    call.kernel = "conv";
    call.variant = "x0";
    call.op = uint32_t(op);
    call.buffers = {{&x, false}, {&weight, false}, {bias ? bias : &weight, false}, {&out, true}};
    call.params = params_bytes(p);
    call.block = 256;
    call.groups = uint32_t(std::min<int64_t>(op == 0 ? (count + 255) / 256 : count, int64_t(most_groups)));
    gpu_launch(call, device);
    return out;
}

Tensor gpu_conv2d(const Tensor& x, const Tensor& weight, const Tensor* bias, const ConvShape& s, Device device) {
    return conv_launch(0, x, weight, bias, s, weight.shape[0], device);
}

Tensor gpu_conv2d_tiled(const Tensor& x, const Tensor& weight, const Tensor* bias, const ConvShape& s, Device device) {
    return conv_launch(2, x, weight, bias, s, weight.shape[0], device);
}

Tensor gpu_conv_transpose2d(const Tensor& x, const Tensor& weight, const Tensor* bias, const ConvShape& s, Device device) {
    return conv_launch(3, x, weight, bias, s, s.groups * weight.shape[1], device);
}

struct GpuPoolParams { // pool.h's PoolParams
    uint32_t planes, h, w, ho, wo, kh, kw, sh, sw, ph, pw, x_off, include_pad, count;
};

Tensor gpu_pool(int op, const Tensor& x, const PoolShape& s, Device device, Tensor* indices) {
    require_small_storage("pooling", x);
    const Shape shape = {x.shape[0], x.shape[1], s.ho, s.wo};
    Tensor out = device_empty(shape, device, Writer::gpu);
    Tensor idx = op == 2 ? device_empty(shape, device, Writer::gpu, DType::i64) : Tensor{};
    if (indices) {
        *indices = idx;
    }
    if (numel(out) == 0) {
        return out;
    }
    const auto u = [](int64_t v) { return index32("pooling", v); };
    GpuPoolParams p = {u(x.shape[0] * x.shape[1]), u(x.shape[2]), u(x.shape[3]), u(s.ho), u(s.wo), u(s.kh), u(s.kw),
                       u(s.sh), u(s.sw), u(s.ph), u(s.pw), u(x.offset), s.include_pad ? 1u : 0u, u(numel(out))};
    GpuCall call;
    call.kernel = "pool";
    call.variant = "x0";
    call.op = uint32_t(op);
    call.buffers = {{&x, false}, {&out, true}, {op == 2 ? &idx : &out, true}};
    call.params = params_bytes(p);
    call.block = 256;
    call.groups = uint32_t(std::min<int64_t>((numel(out) + 255) / 256, int64_t(most_groups)));
    gpu_launch(call, device);
    return out;
}

struct GpuTriangleParams { // triangle.h's TriangleParams
    uint32_t count, rows, columns, x_off;
    int32_t diagonal;
};

bool gpu_matrix_units(Device device) {
    switch (device.kind) {
#if MENSURFLOW_HAS_METAL
    case DeviceKind::metal:
        return metal_matrix_units(device);
#endif
    default:
        return false;
    }
}

struct AttentionParams { // attention.h's
    uint32_t batch, l, s, d, dv, causal;
    int32_t shift;
    float scale;
};

Tensor gpu_attention(const Tensor& q, const Tensor& k, const Tensor& v, bool causal, float scale, const Kernel& how) {
    const int64_t batch = q.shape[0], l = q.shape[1], d = q.shape[2], s = k.shape[1], dv = v.shape[2];
    Tensor out = device_empty({batch, l, dv}, how.device, Writer::gpu);
    if (numel(out) == 0) {
        return out;
    }
    const AttentionParams p = {uint32_t(batch), uint32_t(l), uint32_t(s), uint32_t(d), uint32_t(dv), causal ? 1u : 0u,
                               int32_t(s - l), scale};
    GpuCall call;
    call.kernel = "attention";
    call.variant = "x0";
    call.op = uint32_t((d + 7) / 8 + 16 * ((dv + 7) / 8));
    call.buffers = {{&q, false}, {&k, false}, {&v, false}, {&out, true}};
    call.params = params_bytes(p);
    call.block = 256; // 64 queries a workgroup (kernels/attention.h)
    call.groups = uint32_t(std::min<int64_t>(batch * ((l + 63) / 64), int64_t(most_groups)));
    gpu_launch(call, how.device);
    return out;
}

Tensor gpu_triangle(const Tensor& x, int64_t diagonal, bool upper, Device device) {
    require_small_storage(upper ? "triu" : "tril", x);
    Tensor out = device_empty(x.shape, device, Writer::gpu);
    if (numel(out) == 0) {
        return out;
    }
    const int64_t rows = x.shape[x.shape.size() - 2], columns = x.shape.back();
    // Past ±(rows + columns) every element is kept or every one is zeroed: clamp so it fits an int.
    const int64_t d = std::clamp<int64_t>(diagonal, -(rows + columns), rows + columns);
    GpuTriangleParams p = {index32("tril", numel(x)), index32("tril", rows), index32("tril", columns), index32("tril", x.offset),
                           int32_t(d)};
    GpuCall call;
    call.kernel = "triangle";
    call.variant = "x0";
    call.op = upper ? 1u : 0u;
    call.buffers = {{&x, false}, {&out, true}};
    call.params = params_bytes(p);
    call.block = 256;
    call.groups = uint32_t(std::min<int64_t>((numel(out) + 255) / 256, int64_t(most_groups)));
    gpu_launch(call, device);
    return out;
}

} // namespace mensurflow

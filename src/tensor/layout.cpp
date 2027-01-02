#include "tensor/layout.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>

namespace mensurflow {

// The strides of t over `shape`, which t's shape broadcasts to: aligned from the right, 0 where t has
// size 1 or no dimension.
static Strides broadcast_strides(const Tensor& t, const Shape& shape) {
    Strides strides(shape.size(), 0);
    const size_t skip = shape.size() - t.shape.size();
    for (size_t d = 0; d < t.shape.size(); ++d) {
        strides[skip + d] = t.shape[d] == 1 ? 0 : t.strides[d];
    }
    return strides;
}

// Drops size-1 dimensions and merges neighbours that every operand walks as one.
static void coalesce(MapLoop& loop) {
    Shape shape;
    std::array<Strides, max_operands> strides;
    for (size_t d = 0; d < loop.shape.size(); ++d) {
        if (loop.shape[d] == 1) {
            continue;
        }
        bool merge = !shape.empty();
        for (int k = 0; k < loop.operands && merge; ++k) {
            merge = strides[size_t(k)].back() == loop.strides[size_t(k)][d] * loop.shape[d];
        }
        if (merge) {
            shape.back() *= loop.shape[d];
            for (int k = 0; k < loop.operands; ++k) {
                strides[size_t(k)].back() = loop.strides[size_t(k)][d];
            }
            continue;
        }
        shape.push_back(loop.shape[d]);
        for (int k = 0; k < loop.operands; ++k) {
            strides[size_t(k)].push_back(loop.strides[size_t(k)][d]);
        }
    }
    loop.shape = std::move(shape);
    loop.strides = std::move(strides);
}

MapLoop map_loop(const Tensor& out, std::initializer_list<const Tensor*> inputs) {
    MapLoop loop;
    loop.shape = out.shape;
    loop.strides[0] = out.strides;
    loop.offsets[0] = out.offset;
    loop.operands = 1;
    for (const Tensor* t : inputs) {
        if (!t) {
            continue;
        }
        loop.strides[size_t(loop.operands)] = broadcast_strides(*t, out.shape);
        loop.offsets[size_t(loop.operands)] = t->offset;
        ++loop.operands;
    }
    coalesce(loop);
    return loop;
}

void magic_divider(uint32_t d, uint32_t& magic, uint32_t& shift) {
    if (d < 2) {
        throw std::logic_error("mensurflow: internal: magic_divider needs a divisor of at least 2");
    }
    shift = 0;
    while ((uint64_t(1) << shift) < d) {
        ++shift;
    }
    magic = uint32_t((uint64_t(1) << 32) * ((uint64_t(1) << shift) - d) / d + 1);
}

GpuMapParams gpu_map_params(const char* op, const MapLoop& loop, float a, float b) {
    const int dims = int(loop.shape.size());
    if (dims > gpu_map_dims) {
        throw std::invalid_argument(std::string("mensurflow: ") + op + ": the GPU kernel takes views of up to " +
                                    std::to_string(gpu_map_dims) + " dimensions that cannot be merged; this one has " +
                                    std::to_string(dims) + " (make it contiguous first)");
    }
    // Every element each operand touches must have a 32-bit index: check its first and last.
    int64_t n = 1;
    for (int64_t size : loop.shape) {
        n *= size;
    }
    const int64_t most = std::numeric_limits<uint32_t>::max();
    for (int k = 0; k < loop.operands; ++k) {
        int64_t low = loop.offsets[size_t(k)], high = low;
        for (int d = 0; d < dims; ++d) {
            const int64_t span = (loop.shape[size_t(d)] - 1) * loop.strides[size_t(k)][size_t(d)];
            (span < 0 ? low : high) += span;
        }
        if (low < 0 || high > most || n > most) {
            throw std::invalid_argument(std::string("mensurflow: ") + op +
                                        ": the GPU kernels index with 32 bits, and this op reaches past element 2^32");
        }
    }
    GpuMapParams p = {};
    p.n = uint32_t(n);
    p.rank = uint32_t(dims);
    p.a = a;
    p.b = b;
    const int y = loop.operands > 2 ? 2 : 1; // a unary map reads x as y
    p.o_off = uint32_t(loop.offsets[0]);
    p.x_off = uint32_t(loop.offsets[1]);
    p.y_off = uint32_t(loop.offsets[size_t(y)]);
    for (int d = 0; d < dims; ++d) {
        p.shape[d] = uint32_t(loop.shape[size_t(d)]);
        p.o_str[d] = uint32_t(loop.strides[0][size_t(d)]); // two's complement for a negative stride
        p.x_str[d] = uint32_t(loop.strides[1][size_t(d)]);
        p.y_str[d] = uint32_t(loop.strides[size_t(y)][size_t(d)]);
        if (dims > 1 && p.shape[d] >= 2) { // the kernel walks only these (coalesce leaves no size 1; 0 runs nothing)
            magic_divider(p.shape[d], p.magic[d], p.shift[d]);
        }
    }
    return p;
}

bool reduced_run(const Tensor& x, const std::vector<int>& axes, int64_t& n, int64_t& stride) {
    n = 1;
    stride = 0;
    std::vector<int> sorted = axes;
    std::sort(sorted.begin(), sorted.end());
    for (int d : sorted) {
        const int64_t size = x.shape[size_t(d)];
        if (size == 1) {
            continue;
        }
        if (n == 1 || stride == x.strides[size_t(d)] * size) {
            n *= size;
            stride = x.strides[size_t(d)];
        } else {
            return false;
        }
        if (size == 0) {
            n = 0;
        }
    }
    return true;
}

Tensor kept_view(const Tensor& x, const std::vector<int>& axes) {
    Tensor v;
    v.offset = x.offset;
    v.dtype = x.dtype;
    for (int d = 0; d < rank(x); ++d) {
        if (std::find(axes.begin(), axes.end(), d) == axes.end()) {
            v.shape.push_back(x.shape[size_t(d)]);
            v.strides.push_back(x.strides[size_t(d)]);
        }
    }
    return v;
}

GpuReduceParams gpu_reduce_params(const char* op, const MapLoop& kept, int64_t n, int64_t stride, float scale) {
    const GpuMapParams m = gpu_map_params(op, kept, 0, 0); // the kept axes, checked for 32-bit indices
    const int64_t first = kept.offsets[1];
    int64_t last = first;
    for (size_t d = 0; d < kept.shape.size(); ++d) {
        last += (kept.shape[d] - 1) * std::abs(kept.strides[1][d]);
    }
    if (n > 0 && last + (n - 1) * std::abs(stride) > int64_t(std::numeric_limits<uint32_t>::max())) {
        throw std::invalid_argument(std::string("mensurflow: ") + op +
                                    ": the GPU kernels index with 32 bits, and this op reaches past element 2^32");
    }
    GpuReduceParams p = {};
    p.outputs = m.n;
    p.rank = m.rank;
    p.x_off = m.x_off;
    p.n = uint32_t(n);
    p.stride = uint32_t(stride);
    p.per_group = uint32_t(n);
    p.groups_per_out = 1;
    p.mode = 1;
    p.scale = scale;
    for (int d = 0; d < gpu_map_dims; ++d) {
        p.shape[d] = m.shape[d];
        p.x_str[d] = m.x_str[d];
    }
    return p;
}

} // namespace mensurflow

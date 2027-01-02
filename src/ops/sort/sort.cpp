// Sorting, search and segment reductions, on every device (sort.h and search.h on the GPUs). The segment
// reductions are a scatter along axis 0 into rows of the empty-segment value.
#include <mensurflow/indexing.hpp>
#include <mensurflow/movement.hpp>
#include <mensurflow/sort.hpp>

#include <mensurflow/reduction.hpp>

#include "backends/cpu/backend.hpp"
#include "backends/gpu.hpp"
#include "ops/indexing/indexing.hpp"
#include "ops/ops.hpp"
#include "ops/tuned.hpp"
#include "tensor/tensor.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>

namespace mensurflow {

static Kernel on_device(const char* op, const Kernel& how, std::initializer_list<NamedInput> inputs) {
    Kernel k = how;
    k.device = op_device(op, how.device, inputs);
    return k;
}

static void require_sortable(const char* op, const char* name, const Tensor& t) {
    require_dtype(op, name, t, {DType::f32, DType::i32, DType::i64});
}

SortResult sort(const Tensor& x, int axis, bool descending, Kernel how) {
    const TunedScope tuned("sort", threads_use, how, {x}, {{"axis", axis, false}, {"descending", descending, false}},
                           [=](const std::vector<Tensor>& in, const Kernel& k) { sort(in[0], axis, descending, k); });
    require_sortable("sort", "x", x);
    const Kernel k = on_device("sort", tuned.how, {{"x", &x}});
    SortResult r{output_on(x.shape, x.dtype, k.device), output_on(x.shape, DType::i64, k.device)};
    if (numel(x) == 0) {
        return r;
    }
    const bool scalar = rank(x) == 0;
    const int d = scalar ? 0 : normalize_axis("sort", axis, rank(x));
    const Tensor values = scalar ? reshape(r.values, {1}) : r.values, indices = scalar ? reshape(r.indices, {1}) : r.indices;
    const Tensor input = scalar ? reshape(x, {1}) : x;
    if (k.device.kind == DeviceKind::cpu) {
        cpu_sort(values, indices, input, d, descending, k);
    } else {
        gpu_sort(values, indices, contiguous(input, k), d, descending, k); // sort.h reads lines in order
    }
    return r;
}

Tensor argsort(const Tensor& x, int axis, bool descending, Kernel how) { return sort(x, axis, descending, how).indices; }

Tensor searchsorted(const Tensor& sorted_sequence, const Tensor& values, bool right, Kernel how) {
    const TunedScope tuned("searchsorted", threads_use, how, {sorted_sequence, values}, {{"right", right, false}},
                           [=](const std::vector<Tensor>& in, const Kernel& k) { searchsorted(in[0], in[1], right, k); });
    require_sortable("searchsorted", "sorted_sequence", sorted_sequence);
    require_same_dtype("searchsorted", "sorted_sequence", sorted_sequence, "values", values);
    const Kernel k = on_device("searchsorted", tuned.how, {{"sorted_sequence", &sorted_sequence}, {"values", &values}});
    require_rank_at_least("searchsorted", "sorted_sequence", sorted_sequence, 1);
    if (rank(sorted_sequence) > 1 &&
        (rank(values) != rank(sorted_sequence) ||
         !std::equal(values.shape.begin(), values.shape.end() - 1, sorted_sequence.shape.begin()))) {
        op_error("searchsorted", "values " + shape_text(values.shape) + " need the leading axes of sorted_sequence " +
                                     shape_text(sorted_sequence.shape));
    }
    Tensor out = output_on(values.shape, DType::i64, k.device);
    if (numel(values) == 0) {
        return out;
    }
    if (k.device.kind == DeviceKind::cpu) {
        cpu_search(out, sorted_sequence, values, right, k);
    } else {
        gpu_search(out, contiguous(sorted_sequence, k), contiguous(values, k), right, k);
    }
    return out;
}

Tensor bucketize(const Tensor& values, const Tensor& boundaries, bool right, Kernel how) {
    if (rank(boundaries) != 1) {
        op_error("bucketize", "boundaries must be 1-d, got " + shape_text(boundaries.shape));
    }
    return searchsorted(boundaries, values, right, how);
}

// data's rows combined by segment: scatter_reduce into `segments` rows of the empty-segment value.
static Tensor segment_reduce(const char* op, const Tensor& data, const Tensor& ids, int64_t segments, ScatterReduction r,
                             double empty_value, const Kernel& how) {
    require_sortable(op, "data", data);
    require_dtype(op, "segment_ids", ids, {DType::i32, DType::i64});
    require_rank_at_least(op, "data", data, 1);
    if (rank(ids) != 1 || ids.shape[0] != data.shape[0]) {
        op_error(op, "segment_ids must be [N] for data [N, ...]; got " + shape_text(ids.shape) + " and " +
                         shape_text(data.shape));
    }
    if (segments < 0) {
        op_error(op, "the number of segments must not be negative");
    }
    const Kernel k = on_device(op, how, {{"data", &data}, {"segment_ids", &ids}});
    Shape shape = data.shape;
    shape[0] = segments;
    Shape lifted(data.shape.size(), 1);
    lifted[0] = data.shape[0];
    const Tensor index = broadcast_to(reshape(ids, lifted), data.shape);
    if (k.device.kind != DeviceKind::cpu) { // empty_value is the combination's identity, so x's rows can stay in
        const Tensor out = full_on(shape, empty_value, data.dtype, k.device);
        return gpu_scatter_along(op, out, 0, index, data, r == ScatterReduction::sum    ? ScatterMode::sum
                                                         : r == ScatterReduction::prod  ? ScatterMode::prod
                                                         : r == ScatterReduction::amax  ? ScatterMode::amax
                                                                                        : ScatterMode::amin,
                                 true, false, k); // ids out of [0, segments) are an index error
    }
    for (int64_t id : to_ints(ids)) {
        if (id < 0 || id >= segments) {
            op_error(op, "segment id " + std::to_string(id) + " is not in [0, " + std::to_string(segments) + ")");
        }
    }
    return scatter_reduce(full(shape, empty_value, data.dtype), 0, index, data, r, false, k);
}

static double lowest(DType dtype) {
    return dtype == DType::f32 ? -INFINITY : dtype == DType::i32 ? double(std::numeric_limits<int32_t>::lowest())
                                                                  : double(std::numeric_limits<int64_t>::lowest());
}

static double highest(DType dtype) {
    return dtype == DType::f32 ? INFINITY : dtype == DType::i32 ? double(std::numeric_limits<int32_t>::max())
                                                                 : double(std::numeric_limits<int64_t>::max());
}

Tensor segment_sum(const Tensor& data, const Tensor& segment_ids, Kernel how) {
    const TunedScope tuned("segment_sum", block_use, how, {data, segment_ids}, {},
                           [=](const std::vector<Tensor>& in, const Kernel& k) { segment_sum(in[0], in[1], k); });
    how = tuned.how;
    require_dtype("segment_sum", "segment_ids", segment_ids, {DType::i32, DType::i64});
    if (rank(segment_ids) != 1) {
        op_error("segment_sum", "segment_ids must be [N], got " + shape_text(segment_ids.shape));
    }
    // Whether the ids are sorted, and the last (the number of segments - 1): computed where the ids are and
    // read back, since the result's size depends on them.
    const Kernel k = on_device("segment_sum", how, {{"segment_ids", &segment_ids}});
    const int64_t n = numel(segment_ids);
    if (n > 1 && item(all(ge(slice(segment_ids, 0, 1, n), slice(segment_ids, 0, 0, n - 1), k), {}, false, k)) == 0) {
        op_error("segment_sum", "segment_ids must be sorted (use unsorted_segment_sum otherwise)");
    }
    const int64_t segments = n == 0 ? 0 : read_ints(select(segment_ids, 0, -1))[0] + 1;
    if (k.device.kind != DeviceKind::cpu && data.dtype == DType::f32 && rank(data) >= 1 && data.shape[0] == n &&
        n > 0 && read_ints(select(segment_ids, 0, 0))[0] >= 0) {
        // Sorted ids: segment s is the rows [start of s, start of s + 1), found by binary search; adding each
        // range in one workgroup avoids the atomics every row of a segment would contend for.
        const Tensor ids = contiguous(segment_ids, k);
        const Tensor bounds = searchsorted(ids, arange(0, double(segments + 1), 1, ids.dtype, k.device), false, k);
        return gpu_segment_sum(contiguous(data, k), bounds, segments, k);
    }
    return segment_reduce("segment_sum", data, segment_ids, segments, ScatterReduction::sum, 0, k);
}

Tensor unsorted_segment_sum(const Tensor& data, const Tensor& segment_ids, int64_t segments, Kernel how) {
    const TunedScope tuned("unsorted_segment_sum", block_use, how, {data, segment_ids}, {{"segments", segments, true}},
                           [=](const std::vector<Tensor>& in, const Kernel& k) { unsorted_segment_sum(in[0], in[1], segments, k); });
    how = tuned.how;
    return segment_reduce("unsorted_segment_sum", data, segment_ids, segments, ScatterReduction::sum, 0, how);
}

Tensor unsorted_segment_prod(const Tensor& data, const Tensor& segment_ids, int64_t segments, Kernel how) {
    const TunedScope tuned("unsorted_segment_prod", block_use, how, {data, segment_ids}, {{"segments", segments, true}},
                           [=](const std::vector<Tensor>& in, const Kernel& k) { unsorted_segment_prod(in[0], in[1], segments, k); });
    how = tuned.how;
    return segment_reduce("unsorted_segment_prod", data, segment_ids, segments, ScatterReduction::prod, 1, how);
}

Tensor unsorted_segment_max(const Tensor& data, const Tensor& segment_ids, int64_t segments, Kernel how) {
    const TunedScope tuned("unsorted_segment_max", block_use, how, {data, segment_ids}, {{"segments", segments, true}},
                           [=](const std::vector<Tensor>& in, const Kernel& k) { unsorted_segment_max(in[0], in[1], segments, k); });
    how = tuned.how;
    return segment_reduce("unsorted_segment_max", data, segment_ids, segments, ScatterReduction::amax, lowest(data.dtype), how);
}

Tensor unsorted_segment_min(const Tensor& data, const Tensor& segment_ids, int64_t segments, Kernel how) {
    const TunedScope tuned("unsorted_segment_min", block_use, how, {data, segment_ids}, {{"segments", segments, true}},
                           [=](const std::vector<Tensor>& in, const Kernel& k) { unsorted_segment_min(in[0], in[1], segments, k); });
    how = tuned.how;
    return segment_reduce("unsorted_segment_min", data, segment_ids, segments, ScatterReduction::amin, highest(data.dtype), how);
}

} // namespace mensurflow

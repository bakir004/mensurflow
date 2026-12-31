// Sorting, search and segment reductions (CPU). The segment reductions are scatter_reduce along axis 0.
#include <mensurflow/indexing.hpp>
#include <mensurflow/movement.hpp>
#include <mensurflow/sort.hpp>

#include "backends/cpu/backend.hpp"
#include "ops/ops.hpp"
#include "ops/tuned.hpp"
#include "tensor/tensor.hpp"

#include <cmath>
#include <limits>
#include <string>

namespace mensurflow {

static void cpu_only(const char* op, const Kernel& how, std::initializer_list<NamedInput> inputs) {
    const Device device = op_device(op, how.device, inputs);
    if (device.kind != DeviceKind::cpu) {
        not_implemented(op, device);
    }
}

static void require_sortable(const char* op, const char* name, const Tensor& t) {
    require_dtype(op, name, t, {DType::f32, DType::i32, DType::i64});
}

SortResult sort(const Tensor& x, int axis, bool descending, Kernel how) {
    const TunedScope tuned("sort", cpu_use, how, {x}, {{"axis", axis, false}, {"descending", descending, false}},
                           [=](const std::vector<Tensor>& in, const Kernel& k) { sort(in[0], axis, descending, k); });
    how = tuned.how;
    require_sortable("sort", "x", x);
    cpu_only("sort", how, {{"x", &x}});
    SortResult r{empty(x.shape, x.dtype), empty(x.shape, DType::i64)};
    if (numel(x) > 0) {
        const bool scalar = rank(x) == 0;
        const int d = scalar ? 0 : normalize_axis("sort", axis, rank(x));
        cpu_sort(scalar ? reshape(r.values, {1}) : r.values, scalar ? reshape(r.indices, {1}) : r.indices,
                 scalar ? reshape(x, {1}) : x, d, descending, how);
    }
    return r;
}

Tensor argsort(const Tensor& x, int axis, bool descending, Kernel how) { return sort(x, axis, descending, how).indices; }

Tensor searchsorted(const Tensor& sorted_sequence, const Tensor& values, bool right, Kernel how) {
    const TunedScope tuned("searchsorted", cpu_use, how, {sorted_sequence, values}, {{"right", right, false}},
                           [=](const std::vector<Tensor>& in, const Kernel& k) { searchsorted(in[0], in[1], right, k); });
    how = tuned.how;
    require_sortable("searchsorted", "sorted_sequence", sorted_sequence);
    require_same_dtype("searchsorted", "sorted_sequence", sorted_sequence, "values", values);
    cpu_only("searchsorted", how, {{"sorted_sequence", &sorted_sequence}, {"values", &values}});
    require_rank_at_least("searchsorted", "sorted_sequence", sorted_sequence, 1);
    if (rank(sorted_sequence) > 1 &&
        (rank(values) != rank(sorted_sequence) ||
         !std::equal(values.shape.begin(), values.shape.end() - 1, sorted_sequence.shape.begin()))) {
        op_error("searchsorted", "values " + shape_text(values.shape) + " need the leading axes of sorted_sequence " +
                                     shape_text(sorted_sequence.shape));
    }
    Tensor out = empty(values.shape, DType::i64);
    if (numel(values) > 0) {
        cpu_search(out, sorted_sequence, values, right, how);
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
    for (int64_t id : to_ints(ids)) {
        if (id < 0 || id >= segments) {
            op_error(op, "segment id " + std::to_string(id) + " is not in [0, " + std::to_string(segments) + ")");
        }
    }
    Shape shape = data.shape;
    shape[0] = segments;
    Shape lifted(data.shape.size(), 1);
    lifted[0] = data.shape[0];
    const Tensor index = broadcast_to(reshape(ids, lifted), data.shape);
    return scatter_reduce(full(shape, empty_value, data.dtype), 0, index, data, r, false, how);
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
    const TunedScope tuned("segment_sum", no_use, how, {data, segment_ids}, {},
                           [=](const std::vector<Tensor>& in, const Kernel& k) { segment_sum(in[0], in[1], k); });
    how = tuned.how;
    require_dtype("segment_sum", "segment_ids", segment_ids, {DType::i32, DType::i64});
    const std::vector<int64_t> ids = to_ints(segment_ids);
    for (size_t i = 1; i < ids.size(); ++i) {
        if (ids[i] < ids[i - 1]) {
            op_error("segment_sum", "segment_ids must be sorted (use unsorted_segment_sum otherwise)");
        }
    }
    return segment_reduce("segment_sum", data, segment_ids, ids.empty() ? 0 : ids.back() + 1, ScatterReduction::sum, 0, how);
}

Tensor unsorted_segment_sum(const Tensor& data, const Tensor& segment_ids, int64_t segments, Kernel how) {
    const TunedScope tuned("unsorted_segment_sum", no_use, how, {data, segment_ids}, {{"segments", segments, true}},
                           [=](const std::vector<Tensor>& in, const Kernel& k) { unsorted_segment_sum(in[0], in[1], segments, k); });
    how = tuned.how;
    return segment_reduce("unsorted_segment_sum", data, segment_ids, segments, ScatterReduction::sum, 0, how);
}

Tensor unsorted_segment_prod(const Tensor& data, const Tensor& segment_ids, int64_t segments, Kernel how) {
    const TunedScope tuned("unsorted_segment_prod", no_use, how, {data, segment_ids}, {{"segments", segments, true}},
                           [=](const std::vector<Tensor>& in, const Kernel& k) { unsorted_segment_prod(in[0], in[1], segments, k); });
    how = tuned.how;
    return segment_reduce("unsorted_segment_prod", data, segment_ids, segments, ScatterReduction::prod, 1, how);
}

Tensor unsorted_segment_max(const Tensor& data, const Tensor& segment_ids, int64_t segments, Kernel how) {
    const TunedScope tuned("unsorted_segment_max", no_use, how, {data, segment_ids}, {{"segments", segments, true}},
                           [=](const std::vector<Tensor>& in, const Kernel& k) { unsorted_segment_max(in[0], in[1], segments, k); });
    how = tuned.how;
    return segment_reduce("unsorted_segment_max", data, segment_ids, segments, ScatterReduction::amax, lowest(data.dtype), how);
}

Tensor unsorted_segment_min(const Tensor& data, const Tensor& segment_ids, int64_t segments, Kernel how) {
    const TunedScope tuned("unsorted_segment_min", no_use, how, {data, segment_ids}, {{"segments", segments, true}},
                           [=](const std::vector<Tensor>& in, const Kernel& k) { unsorted_segment_min(in[0], in[1], segments, k); });
    how = tuned.how;
    return segment_reduce("unsorted_segment_min", data, segment_ids, segments, ScatterReduction::amin, highest(data.dtype), how);
}

} // namespace mensurflow

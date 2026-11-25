// Validation and dispatch for the segment reductions; conventions in
// include/mensurflow/ops/segment.hpp.
#include "mensurflow/ops/segment.hpp"

#include "core/autograd.hpp"
#include "core/dispatcher.hpp"

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace mensurflow {

namespace {

// Validates data and ids; returns the ids on the host.
std::vector<std::int64_t> checked_ids(const std::string& name, const Tensor& data,
                                      const Tensor& segment_ids) {
    if (!data.defined() || !segment_ids.defined()) {
        throw std::invalid_argument(name + ": undefined tensor");
    }
    if (data.dtype() != DType::F32) {
        throw std::invalid_argument(name + ": data must be float32, got " +
                                    dtype_name(data.dtype()));
    }
    if (segment_ids.dtype() != DType::I64) {
        throw std::invalid_argument(name + ": segment_ids must be I64, got " +
                                    dtype_name(segment_ids.dtype()));
    }
    if (data.dim() == 0) {
        throw std::invalid_argument(name + ": data must have at least one dimension");
    }
    if (segment_ids.dim() != 1 || segment_ids.size(0) != data.size(0)) {
        throw std::invalid_argument(name + ": segment_ids must be [" +
                                    std::to_string(data.size(0)) + "], got " +
                                    to_string(segment_ids.shape()));
    }
    if (segment_ids.device() != data.device()) {
        throw std::invalid_argument(name + ": data and segment_ids are on different devices");
    }
    return segment_ids.to_vector<std::int64_t>();
}

void check_range(const std::string& name, const std::vector<std::int64_t>& ids,
                 std::int64_t segments) {
    for (std::size_t r = 0; r < ids.size(); ++r) {
        if (ids[r] < 0 || ids[r] >= segments) {
            throw std::invalid_argument(name + ": segment id " + std::to_string(ids[r]) +
                                        " at row " + std::to_string(r) + " is outside [0, " +
                                        std::to_string(segments) + ")");
        }
    }
}

Tensor segment_reduce(const std::string& name, int op, const Tensor& data,
                      const Tensor& segment_ids, std::int64_t segments, Execution execution) {
    Shape out_shape = data.shape();
    out_shape[0] = segments;
    Tensor out = Tensor::empty(out_shape, data.dtype(), data.device());
    const Tensor ids = segment_ids.contiguous();
    const Tensor input = data.contiguous();
    detail::OpArgs args{{input, ids}, {out}};
    args.segment_op = op;
    detail::dispatch(detail::OpId::SegmentReduce, args, execution);
    if (data.requires_grad()) {
        // A copy of the result, which the max, min and prod gradients read (capturing `out` itself
        // would make the node keep its own output alive).
        Tensor out_value = Tensor::empty(out_shape, data.dtype(), data.device());
        out_value.copy_from(out);
        detail::AutogradAccess::record(
            out, {data}, [data, ids, out_value, op, execution](const Tensor& gradient) {
                detail::autograd::NoGradGuard guard;
                Tensor grad_data = Tensor::empty(data.shape(), data.dtype(), data.device());
                detail::OpArgs back{{data.contiguous(), ids, out_value, gradient.contiguous()},
                                    {grad_data}};
                back.segment_op = op;
                detail::dispatch(detail::OpId::SegmentReduceBackward, back, execution);
                detail::autograd::propagate(data, grad_data);
            });
    }
    (void)name;
    return out;
}

Tensor unsorted(const std::string& name, int op, const Tensor& data, const Tensor& segment_ids,
                std::int64_t num_segments, Execution execution) {
    const auto ids = checked_ids(name, data, segment_ids);
    if (num_segments < 0) {
        throw std::invalid_argument(name + ": num_segments must be non-negative");
    }
    check_range(name, ids, num_segments);
    return segment_reduce(name, op, data, segment_ids, num_segments, execution);
}

} // namespace

Tensor segment_sum(const Tensor& data, const Tensor& segment_ids, Execution execution) {
    const std::string name = "segment_sum";
    const auto ids = checked_ids(name, data, segment_ids);
    for (std::size_t r = 1; r < ids.size(); ++r) {
        if (ids[r] < ids[r - 1]) {
            throw std::invalid_argument(name + ": segment_ids must be sorted (row " +
                                        std::to_string(r) + " has " + std::to_string(ids[r]) +
                                        " after " + std::to_string(ids[r - 1]) +
                                        "); use unsorted_segment_sum");
        }
    }
    const std::int64_t segments = ids.empty() ? 0 : ids.back() + 1;
    check_range(name, ids, segments);
    return segment_reduce(name, 0, data, segment_ids, segments, execution);
}

Tensor unsorted_segment_sum(const Tensor& data, const Tensor& segment_ids,
                            std::int64_t num_segments, Execution execution) {
    return unsorted("unsorted_segment_sum", 0, data, segment_ids, num_segments, execution);
}

Tensor unsorted_segment_max(const Tensor& data, const Tensor& segment_ids,
                            std::int64_t num_segments, Execution execution) {
    return unsorted("unsorted_segment_max", 1, data, segment_ids, num_segments, execution);
}

Tensor unsorted_segment_min(const Tensor& data, const Tensor& segment_ids,
                            std::int64_t num_segments, Execution execution) {
    return unsorted("unsorted_segment_min", 2, data, segment_ids, num_segments, execution);
}

Tensor unsorted_segment_prod(const Tensor& data, const Tensor& segment_ids,
                             std::int64_t num_segments, Execution execution) {
    return unsorted("unsorted_segment_prod", 3, data, segment_ids, num_segments, execution);
}

} // namespace mensurflow

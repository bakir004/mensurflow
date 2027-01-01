#include "backends/cpu/loop.hpp"

#include <algorithm>
#include <numeric>

namespace mensurflow {

Shape reduced_shape(const Shape& shape, const std::vector<int>& axes, bool keepdim) {
    Shape out;
    for (size_t d = 0; d < shape.size(); ++d) {
        const bool reduced = std::find(axes.begin(), axes.end(), int(d)) != axes.end();
        if (!reduced) {
            out.push_back(shape[d]);
        } else if (keepdim) {
            out.push_back(1);
        }
    }
    return out;
}

ReduceLoop reduce_loop(const Tensor& x, const std::vector<int>& axes, const Tensor& out) {
    ReduceLoop r;
    r.x = x;
    std::vector<int> run_axes = axes;
    if (!reduced_run(x, axes, r.n, r.stride)) {
        // Permute the reduced axes last and copy, so they are one contiguous run.
        std::vector<int> order;
        for (int d = 0; d < rank(x); ++d) {
            if (std::find(axes.begin(), axes.end(), d) == axes.end()) {
                order.push_back(d);
            }
        }
        const size_t kept = order.size();
        order.insert(order.end(), axes.begin(), axes.end());
        Tensor permuted = x;
        for (size_t i = 0; i < order.size(); ++i) {
            permuted.shape[i] = x.shape[size_t(order[i])];
            permuted.strides[i] = x.strides[size_t(order[i])];
        }
        r.x = host_contiguous(permuted);
        run_axes.clear();
        for (size_t i = kept; i < order.size(); ++i) {
            run_axes.push_back(int(i));
        }
        reduced_run(r.x, run_axes, r.n, r.stride);
    }
    // The kept axes of r.x, in the output's order, as the input of a map over the output.
    const Tensor kept = kept_view(r.x, run_axes);
    Tensor flat_out = out; // the output viewed over the kept axes only (keepdim's 1s dropped)
    flat_out.shape = kept.shape;
    flat_out.strides = contiguous_strides(kept.shape);
    r.loop = map_loop(flat_out, {&kept});
    r.outputs = numel(flat_out.shape);
    return r;
}

} // namespace mensurflow

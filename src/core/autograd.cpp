#include "core/autograd.hpp"

#include "core/dispatcher.hpp"
#include "mensurflow/ops/elementwise.hpp"
#include "mensurflow/ops/movement.hpp"

#include <cstddef>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace mensurflow::detail {

namespace {

thread_local int no_grad_depth = 0;

// The gradients of one backward pass that are still waiting for their node, keyed by the tensor's
// autograd state. Null outside a pass. A node's backward function hands its parents' gradients to
// propagate(), which adds them here; the pass runs each node once, after every node that can
// still contribute to its gradient has run.
using PendingGradients = std::unordered_map<const AutogradState*, Tensor>;
thread_local PendingGradients* pending = nullptr;

// Restores the enclosing pass's table (null for the outermost pass), also when a node throws.
class PendingScope {
  public:
    explicit PendingScope(PendingGradients* table) : saved_(pending) { pending = table; }

    ~PendingScope() { pending = saved_; }

    PendingScope(const PendingScope&) = delete;
    PendingScope& operator=(const PendingScope&) = delete;

  private:
    PendingGradients* saved_;
};

// The states with a pending node that the graph above `root` reaches, in topological order: every
// node comes before the nodes of its parents, so a tensor used by several later ops (a residual
// connection, x * x) has received all of its gradients when its own node runs. Iterative
// depth-first search, so a long chain of ops cannot overflow the stack.
std::vector<std::shared_ptr<AutogradState>> topological_order(std::shared_ptr<AutogradState> root) {
    struct Frame {
        std::shared_ptr<AutogradState> state;
        std::size_t next_parent = 0;
    };

    std::vector<std::shared_ptr<AutogradState>> post_order;
    std::unordered_set<const AutogradState*> visited{root.get()};
    std::vector<Frame> stack;
    stack.push_back({std::move(root)});
    while (!stack.empty()) {
        Frame& frame = stack.back();
        const auto& parents = frame.state->node->parents;
        if (frame.next_parent == parents.size()) {
            post_order.push_back(std::move(frame.state));
            stack.pop_back();
            continue;
        }
        auto parent = AutogradAccess::state(parents[frame.next_parent++]);
        if (parent != nullptr && parent->requires_grad && parent->node != nullptr &&
            visited.insert(parent.get()).second) {
            stack.push_back({std::move(parent)}); // invalidates `frame`, which is not used again
        }
    }
    return {post_order.rbegin(), post_order.rend()};
}

// One backward pass from `root`, whose gradient has already been accumulated into its state.
void run_graph(const std::shared_ptr<AutogradState>& root, const Tensor& gradient) {
    const auto order = topological_order(root);
    PendingGradients gradients;
    gradients.emplace(root.get(), gradient);
    const PendingScope scope(&gradients);
    for (const auto& state : order) {
        const auto it = gradients.find(state.get());
        if (it == gradients.end()) {
            continue; // no gradient reached this node (its consumers did not need it)
        }
        const Tensor upstream = std::move(it->second);
        gradients.erase(it);
        const auto node = std::move(state->node); // leaves it null: the graph is used once
        node->backward(upstream);
    }
}

} // namespace

void AutogradAccess::record(Tensor& output, std::vector<Tensor> parents,
                            std::function<void(const Tensor&)> backward_fn) {
    if (!autograd::enabled()) {
        return;
    }
    bool needs_grad = false;
    for (const Tensor& parent : parents) {
        needs_grad = needs_grad || parent.requires_grad();
    }
    if (!needs_grad) {
        return;
    }
    if (output.dtype() != DType::F32 || output.device().type != DeviceType::CPU) {
        throw std::runtime_error("autograd: only CPU f32 tensors are supported");
    }
    auto& state_ref = state(output);
    if (state_ref == nullptr) {
        state_ref = std::make_shared<AutogradState>();
    }
    state_ref->requires_grad = true;
    state_ref->node =
        std::make_shared<AutogradNode>(AutogradNode{std::move(parents), std::move(backward_fn)});
}

namespace autograd {

Tensor reduce_gradient(const Tensor& gradient, const Shape& target_shape) {
    if (gradient.shape() == target_shape) {
        return gradient;
    }
    return sum_to_shape(gradient, target_shape);
}

Tensor view_gradient(const Tensor& gradient, const Shape& parent_shape, std::int64_t view_offset,
                     const Strides& view_strides) {
    Tensor out = Tensor::empty(parent_shape, DType::F32, gradient.device());
    if (out.numel() == 0) {
        return out;
    }
    // Without an x input the kernel starts from zeros.
    OpArgs args{{gradient.contiguous()}, {out}};
    args.view_offset = view_offset;
    args.view_strides = view_strides;
    dispatch(OpId::SliceScatter, args, Execution::Auto);
    return out;
}

Tensor strided_gradient(const Tensor& gradient, std::int64_t n, std::int64_t view_offset,
                        const Strides& view_strides) {
    Tensor out = Tensor::empty({n}, DType::F32, gradient.device());
    if (n == 0) {
        return out;
    }
    OpArgs args{{gradient.contiguous()}, {out}};
    args.view_offset = view_offset;
    args.view_strides = view_strides;
    dispatch(OpId::AsStridedBackward, args, Execution::Auto);
    return out;
}

bool enabled() { return no_grad_depth == 0; }

NoGradGuard::NoGradGuard() { ++no_grad_depth; }

NoGradGuard::~NoGradGuard() { --no_grad_depth; }

void propagate(const Tensor& tensor, const Tensor& gradient) {
    if (!tensor.requires_grad()) {
        return;
    }
    if (tensor.shape() != gradient.shape() || tensor.device() != gradient.device() ||
        gradient.dtype() != DType::F32) {
        throw std::invalid_argument("autograd: gradient shape, device, or dtype mismatch");
    }
    const auto state = AutogradAccess::state(tensor);
    NoGradGuard guard;
    if (state->grad == nullptr) {
        state->grad = std::make_shared<Tensor>(gradient);
    } else {
        state->grad = std::make_shared<Tensor>(add(*state->grad, gradient));
    }
    if (state->node == nullptr) {
        return; // a leaf: its gradient is complete once every node above it has run
    }
    if (pending == nullptr) {
        run_graph(state, gradient);
        return;
    }
    // Inside a pass: the node runs later, with the sum of everything it receives.
    const auto [it, inserted] = pending->try_emplace(state.get(), gradient);
    if (!inserted) {
        it->second = add(it->second, gradient);
    }
}

void backward(const Tensor& output) {
    if (!output.requires_grad()) {
        throw std::logic_error("backward: tensor does not require gradients");
    }
    if (output.numel() != 1) {
        throw std::invalid_argument("backward: implicit gradient requires a scalar tensor");
    }
    const Tensor seed = Tensor::ones({}, DType::F32, output.device());
    propagate(output, seed);
}

} // namespace autograd
} // namespace mensurflow::detail

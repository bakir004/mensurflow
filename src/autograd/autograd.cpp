// Leaves, recording, backward() and the optimizer steps. The formulas are in elementwise.cpp, shapes.cpp
// and nn.cpp, next to the ops they differentiate.
#include "autograd/autograd.hpp"

#include "ops/ops.hpp"

#include <mensurflow/elementwise.hpp>
#include <mensurflow/movement.hpp>
#include <mensurflow/optim.hpp>

#include <stdexcept>
#include <string>
#include <unordered_set>

namespace mensurflow {

static thread_local bool grad_enabled = true;

NoGrad::NoGrad() : previous(grad_enabled) { grad_enabled = false; }
NoGrad::~NoGrad() { grad_enabled = previous; }

static Var leaf(Tensor value, bool needs_grad) {
    if (!value.storage) {
        throw std::invalid_argument("mensurflow: param() and constant() need a tensor with values");
    }
    auto node = std::make_shared<Node>();
    node->value = std::move(value);
    node->requires_grad = needs_grad;
    return {node};
}

Var param(Tensor value) {
    if (!is_floating_point(value.dtype)) {
        throw std::invalid_argument(std::string("mensurflow: param() needs a floating-point tensor, not ") +
                                    dtype_name(value.dtype));
    }
    return leaf(std::move(value), true);
}
Var constant(Tensor value) { return leaf(std::move(value), false); }

static const Node& checked(const Var& v) {
    if (!v.node) {
        throw std::invalid_argument("mensurflow: a default-constructed Var has no value");
    }
    return *v.node;
}

const Tensor& value(const Var& v) { return checked(v).value; }
Tensor& value(Var& v) { return const_cast<Node&>(checked(v)).value; }
Tensor grad(const Var& v) { return checked(v).grad; }
bool requires_grad(const Var& v) { return checked(v).requires_grad; }
Var detach(const Var& v) { return constant(value(v)); }
const Tensor& value_of(const Node& n) { return n.value; }

std::shared_ptr<Node> node_of(const Var* v) {
    if (!v) {
        return nullptr;
    }
    checked(*v);
    return v->node;
}

Var record(Tensor value, GradOp op, std::vector<std::shared_ptr<Node>> inputs) {
    auto node = std::make_shared<Node>();
    node->value = std::move(value);
    bool any = false;
    for (const auto& in : inputs) {
        any = any || (in && in->requires_grad);
    }
    if (grad_enabled && any) {
        node->requires_grad = true;
        node->op = op;
        node->inputs = std::move(inputs);
    }
    return {node};
}

Tensor constant_like(const Tensor& like, double v) { return scalar_on(v, DType::f32, device_of(like)); }

Axes axes_of(const std::vector<int64_t>& ints) {
    std::vector<int> axes;
    for (int64_t a : ints) {
        axes.push_back(int(a));
    }
    return Axes(axes);
}

Shape kept_shape(const Shape& x, const std::vector<int64_t>& axes) {
    Shape shape = x;
    if (axes.empty()) {
        for (auto& size : shape) {
            size = 1;
        }
    }
    for (int64_t a : axes) {
        shape[size_t(a < 0 ? a + int64_t(x.size()) : a)] = 1;
    }
    return shape;
}

std::vector<Tensor> input_grads(const Node& n, const Tensor& g) {
    if (n.op <= GradOp::clamp) {
        return elementwise_grads(n, g);
    }
    if (n.op <= GradOp::embedding) {
        return shape_grads(n, g);
    }
    return nn_grads(n, g);
}

// Every node reachable from `root` that needs a gradient, each after all the nodes that use it (a
// depth-first search, iterative so that long chains do not overflow the stack). Owning pointers: freeing a
// node's records during backward() drops what may be the last other reference to a node still to come.
static std::vector<std::shared_ptr<Node>> order_from(const std::shared_ptr<Node>& root) {
    std::vector<std::shared_ptr<Node>> post; // a node after all of its inputs
    std::unordered_set<Node*> seen = {root.get()};
    std::vector<std::pair<std::shared_ptr<Node>, size_t>> stack = {{root, 0}};
    while (!stack.empty()) {
        auto& [node, next] = stack.back();
        if (next < node->inputs.size()) {
            std::shared_ptr<Node> in = node->inputs[next++];
            if (in && in->requires_grad && seen.insert(in.get()).second) {
                stack.push_back({in, 0});
            }
            continue;
        }
        post.push_back(node);
        stack.pop_back();
    }
    return {post.rbegin(), post.rend()};
}

static void accumulate(Node& n, Tensor g) {
    if (g.shape != n.value.shape) {
        throw std::logic_error("mensurflow: autograd made a gradient of shape " + to_string(g.shape) + " for a value of " +
                               to_string(n.value.shape));
    }
    if (!n.grad.storage) {
        n.grad = is_contiguous(g) ? g : contiguous(g); // a broadcast view would be read many times later
    } else {
        n.grad = add(n.grad, g);
    }
}

void backward(const Var& out, const Tensor& seed) {
    Node& root = const_cast<Node&>(checked(out));
    if (!root.requires_grad) {
        throw std::invalid_argument("mensurflow: backward() of a value that no param went into (or was made "
                                    "under NoGrad, or whose records a previous backward() freed)");
    }
    if (seed.shape != root.value.shape || device_of(seed) != device_of(root.value)) {
        throw std::invalid_argument("mensurflow: backward()'s seed must have the output's shape " +
                                    to_string(root.value.shape) + " and be on its device " +
                                    name(device_of(root.value)));
    }
    NoGrad no_records; // the formulas are plain ops
    accumulate(root, seed);
    for (const std::shared_ptr<Node>& n : order_from(out.node)) {
        if (n->op == GradOp::leaf) {
            continue;
        }
        if (n->grad.storage) {
            const std::vector<Tensor> grads = input_grads(*n, n->grad);
            for (size_t i = 0; i < n->inputs.size(); ++i) {
                Node* in = n->inputs[i].get();
                if (in && in->requires_grad && i < grads.size() && grads[i].storage) {
                    accumulate(*in, grads[i]);
                }
            }
        }
        // Free what only the backward needed; the value stays readable.
        n->grad = {};
        n->inputs.clear();
        n->saved.clear();
        n->requires_grad = false;
    }
}

void backward(const Var& loss) {
    const Tensor& v = value(loss);
    if (numel(v) != 1) {
        throw std::invalid_argument("mensurflow: backward(loss) needs a loss with one element, not shape " +
                                    to_string(v.shape) + "; pass a seed: backward(out, seed)");
    }
    backward(loss, full_on(v.shape, 1.0, v.dtype, device_of(v)));
}

void zero_grad(const std::vector<Var>& params) {
    for (const Var& p : params) {
        const_cast<Node&>(checked(p)).grad = {};
    }
}

// ---- optimizer steps ----

void sgd_step(const std::vector<Var>& params, float lr, float weight_decay) {
    for (const Var& p : params) {
        Node& n = const_cast<Node&>(checked(p));
        if (n.grad.storage) {
            sgd(n.value, n.grad, lr, 0, weight_decay);
        }
    }
}

void adam_step(const std::vector<Var>& params, Adam& state) {
    if (state.first.empty()) {
        for (const Var& p : params) {
            state.first.push_back(zeros_like(value(p)));
            state.second.push_back(zeros_like(value(p)));
        }
    }
    if (state.first.size() != params.size()) {
        throw std::invalid_argument("mensurflow: adam_step() was given a different number of params than before");
    }
    state.step += 1;
    for (size_t i = 0; i < params.size(); ++i) {
        Node& n = const_cast<Node&>(checked(params[i]));
        if (!n.grad.storage) {
            continue;
        }
        if (state.decoupled) {
            adamw(n.value, n.grad, state.first[i], state.second[i], state.lr, state.step, state.beta1, state.beta2,
                  state.eps, state.weight_decay);
        } else {
            adam(n.value, n.grad, state.first[i], state.second[i], state.lr, state.step, state.beta1, state.beta2,
                 state.eps, state.weight_decay);
        }
    }
}

} // namespace mensurflow

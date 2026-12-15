// A small MLP training step: forward, backward, then concat, pad and dropout on the hidden layer.
#include "registry.hpp"

using namespace mensurflow;
using observe::random_tensor;
using observe::wait_for;

MF_PROGRAM(mlp, "MLP training step: forward, backward, concat, pad and dropout") {
    const Execution e = ctx.execution;
    Tensor x = random_tensor({256, 512}, 1, ctx.device);
    Tensor w1 = random_tensor({512, 1024}, 2, ctx.device);
    Tensor b1 = random_tensor({1024}, 3, ctx.device);
    Tensor w2 = random_tensor({1024, 64}, 4, ctx.device);
    w1.set_requires_grad();
    w2.set_requires_grad();
    ctx.begin();
    for (int i = 0; i < ctx.iterations; ++i) {
        Tensor h = relu(bias_add(matmul(x, w1, e), b1, e), e);
        Tensor logits = matmul(h, w2, e);
        Tensor p = exp(logits, e);
        Tensor z = sum(p, 1, true, e);
        Tensor loss = mean(div(p, z, e), e);
        wait_for(loss);
        loss.backward();
        wait_for(w1.grad());
        Tensor joined = concat({h, h}, 1, e);
        wait_for(pad(joined, {1, 1}, 0.0f, e));
        wait_for(dropout(h, 0.1f, true, 7, 0, e).output);
    }
    ctx.end();
}

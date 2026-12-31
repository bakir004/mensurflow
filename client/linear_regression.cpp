// Linear regression by gradient descent: find w with y ≈ X·w by minimizing the mean squared error.
// Same inputs and outputs as linear_regression.py.
#include "client.hpp"

int main(int argc, char** argv) {
    mf::init(argc, argv);

    const int64_t n = 1024;
    const int64_t d = 16;
    const int steps = 200;
    // The gradient of mean((X·w − y)²) is (2/n)·Xᵀ(X·w − y); a learning rate of 0.5 makes the step
    // 0.5 · 2/n = 1/1024, a power of two, so both languages use exactly the same number.
    const float step_size = 1.0f / 1024.0f;

    client::Rng rng = {2};
    Tensor x = client::random_tensor(rng, {n, d});
    Tensor w_true = client::random_tensor(rng, {d});
    Tensor noise = client::random_tensor(rng, {n}, 1.0f / 64.0f);

    // gemv computes alpha·op(A)·x + beta·y; with y = noise and beta = 1 this is X·w_true + noise.
    Tensor y = mf::gemv(x, w_true, &noise, {.beta = 1});

    Tensor w = mf::to(mf::zeros({d}), client::device());
    for (int i = 0; i < steps; ++i) {
        Tensor r = mf::gemv(x, w, &y, {.beta = -1});                        // r = X·w − y
        w = mf::gemv(x, r, &w, {.alpha = -step_size, .beta = 1, .trans_a = true}); // w −= step·Xᵀr
    }

    Tensor r = mf::gemv(x, w, &y, {.beta = -1});
    const float loss = mf::item(mf::dot(r, r)) / float(n);

    client::report("linear_regression", {
                                            {"loss", {loss}},
                                            {"w", client::values(w)},
                                            {"w_true", client::values(w_true)},
                                        });
}

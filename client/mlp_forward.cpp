// A two-layer MLP forward pass: softmax(relu(X·W1 + b1)·W2 + b2).
// Same inputs and outputs as mlp_forward.py.
#include "client.hpp"

int main(int argc, char** argv) {
    mf::init(argc, argv);

    const int64_t batch = 64;
    const int64_t inputs = 128;
    const int64_t hidden = 256;
    const int64_t classes = 10;

    client::Rng rng = {3};
    Tensor x = client::random_tensor(rng, {batch, inputs});
    Tensor w1 = client::random_tensor(rng, {inputs, hidden}, 1.0f / 16.0f);
    Tensor b1 = client::random_tensor(rng, {hidden}, 1.0f / 16.0f);
    Tensor w2 = client::random_tensor(rng, {hidden, classes}, 1.0f / 16.0f);
    Tensor b2 = client::random_tensor(rng, {classes}, 1.0f / 16.0f);

    // gemm computes alpha·A·B + beta·C. A C of shape [n] is added to every row, like torch.addmm,
    // so beta = 1 adds the bias.
    Tensor h = mf::relu(mf::gemm(x, w1, &b1, {.beta = 1}));
    Tensor logits = mf::gemm(h, w2, &b2, {.beta = 1});
    Tensor probs = mf::softmax(logits, 1);

    client::report("mlp_forward", {
                                      {"logits_total", {client::total(logits)}},
                                      {"logits_row0", client::head(logits, int(classes))},
                                      {"probs_row0", client::head(probs, int(classes))},
                                      {"hidden_total", {client::total(h)}},
                                  });
}

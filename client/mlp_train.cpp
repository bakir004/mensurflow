// Training a two-layer classifier with autograd: relu(X·W1 + b1)·W2 + b2, cross-entropy against labels a
// fixed random "teacher" gives, 60 steps of SGD. Same inputs and outputs as mlp_train.py.
#include "client.hpp"

using mf::Var;

int main(int argc, char** argv) {
    mf::init(argc, argv);

    const int64_t batch = 128;
    const int64_t inputs = 32;
    const int64_t hidden = 64;
    const int64_t classes = 8;
    const float lr = 0.5f;

    client::Rng rng = {5};
    Tensor x = client::random_tensor(rng, {batch, inputs});
    Tensor teacher = client::random_tensor(rng, {inputs, classes});
    Tensor labels = mf::argmax(mf::matmul(x, teacher), 1);

    Var w1 = mf::param(client::random_tensor(rng, {inputs, hidden}, 1.0f / 4.0f));
    Var b1 = mf::param(client::random_tensor(rng, {hidden}, 1.0f / 16.0f));
    Var w2 = mf::param(client::random_tensor(rng, {hidden, classes}, 1.0f / 8.0f));
    Var b2 = mf::param(client::random_tensor(rng, {classes}, 1.0f / 16.0f));
    const std::vector<Var> params = {w1, b1, w2, b2};
    const Var input = mf::constant(x);

    std::vector<double> losses;
    double first_grad_total = 0;
    for (int step = 0; step < 60; ++step) {
        mf::zero_grad(params);
        Var h = mf::relu(mf::matmul(input, w1) + b1);
        Var loss = mf::cross_entropy(mf::matmul(h, w2) + b2, labels);
        mf::backward(loss);
        if (step == 0) {
            first_grad_total = client::total(mf::grad(w1));
        }
        if (step % 10 == 0) {
            losses.push_back(mf::value(loss).item());
        }
        mf::sgd_step(params, lr);
    }
    Tensor logits;
    {
        mf::NoGrad no;
        logits = mf::value(mf::matmul(mf::relu(mf::matmul(input, w1) + b1), w2) + b2);
    }

    client::report("mlp_train", {
                                    {"losses", losses},
                                    {"w1_grad_total_step0", {first_grad_total}},
                                    {"accuracy", {mf::accuracy(logits, labels).item()}},
                                    {"w2_total", {client::total(mf::value(w2))}},
                                });
}

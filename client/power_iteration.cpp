// Power iteration: the largest eigenvalue of S = A·Aᵀ and its eigenvector.
// Same inputs and outputs as power_iteration.py.
#include "client.hpp"

int main(int argc, char** argv) {
    mf::init(argc, argv); // --device, --mf-autotune

    const int64_t n = 256;
    const int iterations = 200;

    client::Rng rng = {1};
    Tensor a = client::random_tensor(rng, {n, n});
    Tensor x = client::random_tensor(rng, {n});

    // S is symmetric and positive semi-definite, so its largest eigenvalue is real and positive.
    Tensor s = mf::gemm(a, a, nullptr, {.trans_b = true});

    x = mf::scal(1.0f / mf::item(mf::nrm2(x)), x);
    float eigenvalue = 0;
    for (int i = 0; i < iterations; ++i) {
        Tensor y = mf::matvec(s, x);
        eigenvalue = mf::item(mf::dot(x, y)); // the Rayleigh quotient, since x has length 1
        x = mf::scal(1.0f / mf::item(mf::nrm2(y)), y);
    }

    client::report("power_iteration", {
                                          {"eigenvalue", {eigenvalue}},
                                          {"vector_head", client::head(x, 8)},
                                          {"vector_asum", {mf::item(mf::asum(x))}},
                                      });
}

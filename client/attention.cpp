// Scaled dot-product attention over several heads: softmax(Q·Kᵀ / √d)·V for every head.
// Same inputs and outputs as attention.py.
#include "client.hpp"

int main(int argc, char** argv) {
    mf::init(argc, argv);

    const int64_t heads = 4;
    const int64_t sequence = 64;
    const int64_t dim = 64; // √64 = 8, so the scale 1/8 is exact in both languages

    client::Rng rng = {4};
    Tensor q = client::random_tensor(rng, {heads, sequence, dim});
    Tensor k = client::random_tensor(rng, {heads, sequence, dim});
    Tensor v = client::random_tensor(rng, {heads, sequence, dim});

    // One gemm per head over the leading dimension: scores[h] = (1/8)·Q[h]·K[h]ᵀ.
    Tensor scores = mf::gemm_strided_batched(q, k, nullptr, {.alpha = 1.0f / 8.0f, .trans_b = true});
    Tensor probs = mf::softmax(scores, 2);
    Tensor output = mf::gemm_strided_batched(probs, v);

    client::report("attention", {
                                    {"output_total", {client::total(output)}},
                                    {"output_head", client::head(output, 8)},
                                    {"probs_head", client::head(probs, 8)},
                                });
}

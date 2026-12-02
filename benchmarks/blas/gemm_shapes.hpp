// The 25 neural-network shaped matrix products used by gemm_shapes_openblas_benchmark (timing against
// reference BLAS) and gemm_shapes_tune_benchmark (the auto-tuner on the same products).
#pragma once

#include <cstdint>

namespace gemm_shapes {

struct Shape {
    const char* what;
    std::int64_t m, n, k;
    int layout; // 0 plain; 1 A stored as its transpose [k, m] (the weight gradient); 2 B stored as
                // its transpose [n, k] (the gradient of the input: delta times the weights transposed)
};

// Rows are batch (or batch * tokens, or output pixels); B is the weight matrix [inputs, outputs].
inline constexpr Shape shapes[] = {
    {"mlp 784->512, batch 1", 1, 512, 784, 0},
    {"mlp 784->512, batch 16", 16, 512, 784, 0},
    {"mlp 784->512, batch 64", 64, 512, 784, 0},
    {"mlp 784->512, batch 256", 256, 512, 784, 0},
    {"mlp 512->10, batch 64", 64, 10, 512, 0},
    {"mlp 4096->4096, batch 32", 32, 4096, 4096, 0},
    {"mlp 4096->4096, batch 256", 256, 4096, 4096, 0},
    {"transformer 768->768, 128 tok", 128, 768, 768, 0},
    {"transformer 768->768, 2048 tok", 2048, 768, 768, 0},
    {"transformer 768->3072, 512 tok", 512, 3072, 768, 0},
    {"transformer 3072->768, 512 tok", 512, 768, 3072, 0},
    {"transformer 768->3072, 8192 tok", 8192, 3072, 768, 0},
    {"attention scores 128x128, d 64", 128, 128, 64, 0},
    {"logits 768->32000, batch 64", 64, 32000, 768, 0},
    {"conv im2col 3136 px, 576->64", 3136, 64, 576, 0},
    {"conv im2col 784 px, 1152->128", 784, 128, 1152, 0},
    {"conv im2col 196 px, 2304->256", 196, 256, 2304, 0},
    {"conv im2col 12544 px, 147->64", 12544, 64, 147, 0},
    {"weight grad 768x3072, batch 64", 768, 3072, 64, 1},
    {"weight grad 4096x4096, batch 256", 4096, 4096, 256, 1},
    {"weight grad 784x512, batch 16", 784, 512, 16, 1},
    {"input grad 784<-512, batch 64", 64, 784, 512, 2},
    {"input grad 4096<-4096, batch 256", 256, 4096, 4096, 2},
    {"input grad 768<-3072, 512 tok", 512, 768, 3072, 2},
    {"input grad 3072<-768, 512 tok", 512, 3072, 768, 2},
};

} // namespace gemm_shapes

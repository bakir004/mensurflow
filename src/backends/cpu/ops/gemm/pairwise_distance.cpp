#include "backends/cpu/ops/gemm/pairwise_distance.hpp"

#include "backends/cpu/parallel.hpp"

#include <cstdint>

namespace mensurflow::cpu {

namespace {

// Rows [begin, end) of all batches, a row being (b, i).
void finish_rows(float* d, const float* xx, const float* yy, std::int64_t n, std::int64_t m,
                 std::int64_t begin, std::int64_t end) {
    for (std::int64_t row = begin; row < end; ++row) {
        const float* y_norms = yy + (row / n) * m;
        const float x_norm = xx[row];
        float* out = d + row * m;
        for (std::int64_t j = 0; j < m; ++j) {
            const float v = out[j] + x_norm + y_norms[j];
            out[j] = v < 0.0f ? 0.0f : v;
        }
    }
}

} // namespace

void pairwise_distance_finish_f32_sequential(float* d, const float* xx, const float* yy,
                                             std::int64_t batch, std::int64_t n, std::int64_t m) {
    finish_rows(d, xx, yy, n, m, 0, batch * n);
}

void pairwise_distance_finish_f32_parallel(float* d, const float* xx, const float* yy,
                                           std::int64_t batch, std::int64_t n, std::int64_t m) {
    parallel_for(batch * n, grain_for(std::int64_t{1} << 15, m),
                 [&](std::int64_t b, std::int64_t e) { finish_rows(d, xx, yy, n, m, b, e); });
}

} // namespace mensurflow::cpu

// The last step of pairwise_squared_distances: after the GEMM has written -2 x_i . y_j into
// d[batch, n, m], add the squared norms and clamp at 0 in one pass:
//   d[b, i, j] = max(d[b, i, j] + xx[b, i] + yy[b, j], 0)   (a NaN stays NaN).
// The parallel version splits rows and gives exactly the sequential bits.
#pragma once

#include <cstdint>

namespace mensurflow::cpu {

void pairwise_distance_finish_f32_sequential(float* d, const float* xx, const float* yy,
                                             std::int64_t batch, std::int64_t n, std::int64_t m);
void pairwise_distance_finish_f32_parallel(float* d, const float* xx, const float* yy,
                                           std::int64_t batch, std::int64_t n, std::int64_t m);

} // namespace mensurflow::cpu

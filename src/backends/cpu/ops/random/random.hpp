// CPU F32 RNG and dropout kernels, and randperm. Callers validate parameters and pack strided
// inputs. One loop supplies sequential and OpenMP execution, following the existing CPU convention;
// randperm has separate sequential and parallel versions.
#pragma once

#include <cstdint>

namespace mensurflow::cpu {

void uniform_f32(float* out, std::int64_t n, float low, float high, std::uint64_t seed,
                 std::uint64_t offset);
void normal_f32(float* out, std::int64_t n, float mean, float stddev, std::uint64_t seed,
                std::uint64_t offset);
void bernoulli_f32(float* out, std::int64_t n, float probability, std::uint64_t seed,
                   std::uint64_t offset);
void dropout_f32(const float* x, float* out, std::uint8_t* mask, std::int64_t n, float probability,
                 bool training, std::uint64_t seed, std::uint64_t offset);
// A uniformly random permutation of [0, n) as I64. Every index gets a 64-bit Philox key (index i
// reads half of block i / 2 of the stream), and the permutation is the indices sorted by key: the
// key's top bits followed by the index, so the order is total and ties cannot depend on the sort.
// The sort is a counting pass on the top bits into 256 buckets, then a counting pass and an
// insertion sort inside each bucket; the parallel version shares both steps among the threads (by
// blocks of the array, then by buckets), and both versions give the same permutation.
void randperm_i64_sequential(std::int64_t* out, std::int64_t n, std::uint64_t seed);
void randperm_i64_parallel(std::int64_t* out, std::int64_t n, std::uint64_t seed);

void dropout_backward_f32(const float* gradient, const std::uint8_t* mask, float* out,
                          std::int64_t n, float probability, bool training);

} // namespace mensurflow::cpu

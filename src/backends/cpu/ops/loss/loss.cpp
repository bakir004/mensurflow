// CPU losses: one parallel loop per kernel. With no reduction each thread writes its own rows or
// elements. With sum or mean the loop runs over fixed chunks, each chunk's sum goes to its own
// slot, and the slots are added in order afterwards: the same additions in the same order at
// every thread count, so the loss is bit-identical whether it ran on 1 or 11 threads.
#include "backends/cpu/ops/loss/loss.hpp"

#include "backends/cpu/ops/simd_exp.hpp"
#include "backends/cpu/parallel.hpp"
#include "backends/cpu/threads.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

namespace mensurflow::cpu {

namespace {

constexpr int reduce_none = 0;
constexpr int reduce_mean = 2;

// Elements per chunk of a reduced loss: big enough that the chunk sums are a small serial tail.
constexpr std::int64_t chunk_elements = 1 << 14;

template <typename Item>
void reduce_items(float* out, std::int64_t n, int reduction, Item item) {
    if (reduction == reduce_none) {
        parallel_for(n, chunk_elements, [&](std::int64_t begin, std::int64_t end) {
            for (std::int64_t i = begin; i < end; ++i) {
                out[i] = static_cast<float>(item(i));
            }
        });
        return;
    }
    const double total = parallel_sum<double>(n, chunk_elements, [&](std::int64_t begin,
                                                                     std::int64_t end) {
        double sum = 0.0;
        for (std::int64_t i = begin; i < end; ++i) {
            sum += item(i);
        }
        return sum;
    });
    out[0] = static_cast<float>(reduction == reduce_mean ? total / static_cast<double>(n) : total);
}

double kl_probability(float input, float target) {
    const double p = target;
    const double p_log_p = p == 0.0 ? 0.0 : p * std::log(p);
    return p_log_p - p * input;
}

#ifdef MENSURFLOW_EXP_AVX2
MENSURFLOW_EXP_TARGET double centered_exp_sum_avx2(const float* x, std::int64_t n,
                                                  float maximum) {
    const __m256 max_value = _mm256_set1_ps(maximum);
    __m256d low = _mm256_setzero_pd();
    __m256d high = _mm256_setzero_pd();
    std::int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 e = simd::exp_avx2(_mm256_sub_ps(_mm256_loadu_ps(x + i), max_value));
        low = _mm256_add_pd(low, _mm256_cvtps_pd(_mm256_castps256_ps128(e)));
        high = _mm256_add_pd(high, _mm256_cvtps_pd(_mm256_extractf128_ps(e, 1)));
    }
    double lanes[4];
    _mm256_storeu_pd(lanes, _mm256_add_pd(low, high));
    double sum = lanes[0] + lanes[1] + lanes[2] + lanes[3];
    for (; i < n; ++i) {
        sum += std::exp(x[i] - maximum);
    }
    return sum;
}

// Positive normal F32 inputs are split into an exact mantissa and exponent.
// Keeping the mantissa in [sqrt(0.5), sqrt(2)] makes the odd log series
// converge quickly. Evaluate in F64 to match the scalar loss near cancellation.
MENSURFLOW_EXP_TARGET __m256d log_positive_f32x4(__m128 value) {
    const __m128i bits = _mm_castps_si128(value);
    const __m128i exponent = _mm_sub_epi32(_mm_srli_epi32(bits, 23), _mm_set1_epi32(127));
    const __m128i mantissa_bits =
        _mm_or_si128(_mm_and_si128(bits, _mm_set1_epi32(0x007fffff)), _mm_set1_epi32(0x3f800000));
    const __m256d one = _mm256_set1_pd(1.0);
    __m256d mantissa = _mm256_cvtps_pd(_mm_castsi128_ps(mantissa_bits));
    const __m256d half = _mm256_cmp_pd(mantissa, _mm256_set1_pd(1.4142135623730951), _CMP_GT_OQ);
    mantissa = _mm256_mul_pd(mantissa, _mm256_blendv_pd(one, _mm256_set1_pd(0.5), half));
    const __m256d power = _mm256_add_pd(_mm256_cvtepi32_pd(exponent), _mm256_and_pd(half, one));
    const __m256d z = _mm256_div_pd(_mm256_sub_pd(mantissa, one), _mm256_add_pd(mantissa, one));
    const __m256d square = _mm256_mul_pd(z, z);
    __m256d poly = _mm256_set1_pd(1.0 / 21.0);
    poly = _mm256_fmadd_pd(poly, square, _mm256_set1_pd(1.0 / 19.0));
    poly = _mm256_fmadd_pd(poly, square, _mm256_set1_pd(1.0 / 17.0));
    poly = _mm256_fmadd_pd(poly, square, _mm256_set1_pd(1.0 / 15.0));
    poly = _mm256_fmadd_pd(poly, square, _mm256_set1_pd(1.0 / 13.0));
    poly = _mm256_fmadd_pd(poly, square, _mm256_set1_pd(1.0 / 11.0));
    poly = _mm256_fmadd_pd(poly, square, _mm256_set1_pd(1.0 / 9.0));
    poly = _mm256_fmadd_pd(poly, square, _mm256_set1_pd(1.0 / 7.0));
    poly = _mm256_fmadd_pd(poly, square, _mm256_set1_pd(1.0 / 5.0));
    poly = _mm256_fmadd_pd(poly, square, _mm256_set1_pd(1.0 / 3.0));
    poly = _mm256_fmadd_pd(poly, square, _mm256_set1_pd(1.0 / 1.0));
    return _mm256_fmadd_pd(power, _mm256_set1_pd(0.69314718055994530942),
                           _mm256_mul_pd(_mm256_add_pd(z, z), poly));
}

MENSURFLOW_EXP_TARGET double kl_probability_block_avx2(const float* x, const float* target,
                                                      float* out, std::int64_t n) {
    double sum = 0.0;
    std::int64_t i = 0;
    for (; i + 4 <= n; i += 4) {
        const __m128 values = _mm_loadu_ps(target + i);
        const __m128 normal = _mm_and_ps(_mm_cmpge_ps(values, _mm_set1_ps(0x1p-126f)),
                                         _mm_cmple_ps(values, _mm_set1_ps(0x1.fffffep127f)));
        const int normal_mask = _mm_movemask_ps(normal);
        const __m128 safe = _mm_blendv_ps(_mm_set1_ps(1.0f), values, normal);
        const __m256d p = _mm256_cvtps_pd(safe);
        const __m256d input = _mm256_cvtps_pd(_mm_loadu_ps(x + i));
        const __m256d result =
            _mm256_mul_pd(p, _mm256_sub_pd(log_positive_f32x4(safe), input));
        double lane[4];
        _mm256_storeu_pd(lane, result);
        for (int j = 0; j < 4; ++j) {
            const double value = (normal_mask & (1 << j)) != 0
                                     ? lane[j]
                                     : kl_probability(x[i + j], target[i + j]);
            if (out) {
                out[i + j] = static_cast<float>(value);
            } else {
                sum += value;
            }
        }
    }
    for (; i < n; ++i) {
        const double value = kl_probability(x[i], target[i]);
        if (out) {
            out[i] = static_cast<float>(value);
        } else {
            sum += value;
        }
    }
    return sum;
}

void kl_probability_avx2(const float* x, const float* target, float* out,
                         std::int64_t n, int reduction) {
    if (reduction == reduce_none) {
        // Partition whole vectors so only the final elements use the scalar tail.
        const std::int64_t blocks = (n + chunk_elements - 1) / chunk_elements;
        parallel_for(blocks, 1, [&](std::int64_t begin, std::int64_t end) {
            const auto offset = begin * chunk_elements;
            kl_probability_block_avx2(x + offset, target + offset, out + offset,
                                      std::min(n, end * chunk_elements) - offset);
        });
        return;
    }
    const double sum = parallel_sum<double>(n, chunk_elements, [&](std::int64_t begin,
                                                                   std::int64_t end) {
        return kl_probability_block_avx2(x + begin, target + begin, nullptr, end - begin);
    });
    out[0] = static_cast<float>(reduction == reduce_mean ? sum / static_cast<double>(n) : sum);
}
#endif

double centered_exp_sum(const float* x, std::int64_t n, float maximum, bool vectorize) {
#ifdef MENSURFLOW_EXP_AVX2
    if (vectorize) {
        return centered_exp_sum_avx2(x, n, maximum);
    }
#else
    (void)vectorize;
#endif
    double sum = 0.0;
    for (std::int64_t i = 0; i < n; ++i) {
        sum += std::exp(x[i] - maximum);
    }
    return sum;
}

} // namespace

void cross_entropy_f32(const float* logits, const std::int64_t* labels, float* out,
                       std::int64_t rows, std::int64_t classes, int reduction, float label_smoothing) {
    const bool vectorize = classes >= 8 && simd::exp_avx2_available();
    // Rows per chunk so a chunk holds about chunk_elements logits; at least one row.
    const std::int64_t rows_per_chunk = std::max<std::int64_t>(1, chunk_elements / classes);
    const std::int64_t chunks = (rows + rows_per_chunk - 1) / rows_per_chunk;
    std::vector<double> partial(reduction == reduce_none ? 0 : static_cast<std::size_t>(chunks));
    MENSURFLOW_PARALLEL_FOR(if (rows * classes > parallel_threshold))
    for (std::int64_t chunk = 0; chunk < chunks; ++chunk) {
        const std::int64_t end = std::min(rows, (chunk + 1) * rows_per_chunk);
        double chunk_sum = 0.0;
        for (std::int64_t row = chunk * rows_per_chunk; row < end; ++row) {
            const float* x = logits + row * classes;
            float maximum = x[0];
            for (std::int64_t j = 1; j < classes; ++j) {
                maximum = x[j] > maximum || std::isnan(x[j]) ? x[j] : maximum;
            }
            // logsumexp - x[label], with the maximum taken out of both terms.
            const double log_sum = std::log(centered_exp_sum(x, classes, maximum, vectorize));
            double loss = log_sum - static_cast<double>(x[labels[row]] - maximum);
            if (label_smoothing != 0.0f) {
                double centered_sum = 0.0;
                for (std::int64_t j = 0; j < classes; ++j) {
                    centered_sum += static_cast<double>(x[j]) - maximum;
                }
                const double uniform = log_sum - centered_sum / static_cast<double>(classes);
                const double nll = log_sum - (static_cast<double>(x[labels[row]]) - maximum);
                loss = label_smoothing == 1.0f
                           ? uniform
                           : (1.0 - label_smoothing) * nll + label_smoothing * uniform;
            }
            if (reduction == reduce_none) {
                out[row] = static_cast<float>(loss);
            } else {
                chunk_sum += loss;
            }
        }
        if (reduction != reduce_none) {
            partial[static_cast<std::size_t>(chunk)] = chunk_sum;
        }
    }
    if (reduction != reduce_none) {
        double total = 0.0;
        for (double value : partial) {
            total += value;
        }
        out[0] = static_cast<float>(reduction == reduce_mean ? total / static_cast<double>(rows)
                                                             : total);
    }
}

void cross_entropy_backward_f32(const float* logits, const std::int64_t* labels,
                                const float* gradient, float* out, std::int64_t rows,
                                std::int64_t classes, int reduction, float label_smoothing) {
    // One upstream value for sum and mean. Read only then: with no reduction an empty batch has
    // no gradient values at all.
    const float shared = reduction == reduce_none   ? 0.0f
                         : reduction == reduce_mean ? gradient[0] / static_cast<float>(rows)
                                                    : gradient[0];
    MENSURFLOW_PARALLEL_FOR(if (rows * classes > parallel_threshold))
    for (std::int64_t row = 0; row < rows; ++row) {
        const float* x = logits + row * classes;
        float* dx = out + row * classes;
        const float upstream = reduction == reduce_none ? gradient[row] : shared;
        float maximum = x[0];
        for (std::int64_t j = 1; j < classes; ++j) {
            maximum = x[j] > maximum || std::isnan(x[j]) ? x[j] : maximum;
        }
        double sum = 0.0;
        for (std::int64_t j = 0; j < classes; ++j) {
            const float e = std::exp(x[j] - maximum);
            dx[j] = e;
            sum += static_cast<double>(e);
        }
        const float scale = static_cast<float>(1.0 / sum) * upstream;
        for (std::int64_t j = 0; j < classes; ++j) {
            dx[j] *= scale; // softmax * upstream
        }
        if (label_smoothing == 0.0f) {
            dx[labels[row]] -= upstream;
        } else {
            const float uniform = (label_smoothing / static_cast<float>(classes)) * upstream;
            for (std::int64_t j = 0; j < classes; ++j) {
                dx[j] -= uniform;
            }
            dx[labels[row]] -= (1.0f - label_smoothing) * upstream;
        }
    }
}

void mse_loss_f32(const float* x, const float* target, float* out, std::int64_t n, int reduction) {
    if (reduction == reduce_none) {
        // Memory-bound like a copy: threads only pay off from the larger cutoff (see below).
        MENSURFLOW_PARALLEL_FOR(if (n > parallel_work_threshold))
        for (std::int64_t i = 0; i < n; ++i) {
            const float d = x[i] - target[i];
            out[i] = d * d;
        }
        return;
    }
    const std::int64_t chunks = (n + chunk_elements - 1) / chunk_elements;
    std::vector<double> partial(static_cast<std::size_t>(chunks));
    MENSURFLOW_PARALLEL_FOR(if (n > parallel_threshold))
    for (std::int64_t chunk = 0; chunk < chunks; ++chunk) {
        const std::int64_t end = std::min(n, (chunk + 1) * chunk_elements);
        double sum = 0.0;
        for (std::int64_t i = chunk * chunk_elements; i < end; ++i) {
            const double d = static_cast<double>(x[i]) - static_cast<double>(target[i]);
            sum += d * d;
        }
        partial[static_cast<std::size_t>(chunk)] = sum;
    }
    double total = 0.0;
    for (double value : partial) {
        total += value;
    }
    out[0] = static_cast<float>(reduction == reduce_mean ? total / static_cast<double>(n) : total);
}

// One multiply-subtract per element, so it is limited by memory like a copy. With the 32,768
// cutoff, 2 to 11 threads were 1.6 to 4 times slower than one thread at 65,536 elements on an
// M3 Pro (0.0067 ms on one thread), so it uses the 262,144 cutoff of the matrix kernels, as concat
// and pad do.
void mse_loss_backward_f32(const float* x, const float* target, const float* gradient, float* out,
                           std::int64_t n, int reduction) {
    if (reduction == reduce_none) {
        MENSURFLOW_PARALLEL_FOR(if (n > parallel_work_threshold))
        for (std::int64_t i = 0; i < n; ++i) {
            out[i] = 2.0f * (x[i] - target[i]) * gradient[i];
        }
        return;
    }
    const float scale =
        2.0f * (reduction == reduce_mean ? gradient[0] / static_cast<float>(n) : gradient[0]);
    MENSURFLOW_PARALLEL_FOR(if (n > parallel_work_threshold))
    for (std::int64_t i = 0; i < n; ++i) {
        out[i] = (x[i] - target[i]) * scale;
    }
}

void bce_with_logits_f32(const float* x, const float* target, float* out, std::int64_t n,
                         int reduction) {
    if (reduction == reduce_none) {
        MENSURFLOW_PARALLEL_FOR(if (n > parallel_threshold))
        for (std::int64_t i = 0; i < n; ++i) {
            const float v = x[i];
            out[i] = std::max(v, 0.0f) - v * target[i] + std::log1p(std::exp(-std::abs(v)));
        }
        return;
    }
    const std::int64_t chunks = (n + chunk_elements - 1) / chunk_elements;
    std::vector<double> partial(static_cast<std::size_t>(chunks));
    MENSURFLOW_PARALLEL_FOR(if (n > parallel_threshold))
    for (std::int64_t chunk = 0; chunk < chunks; ++chunk) {
        const std::int64_t end = std::min(n, (chunk + 1) * chunk_elements);
        double sum = 0.0;
        for (std::int64_t i = chunk * chunk_elements; i < end; ++i) {
            const float v = x[i];
            sum += static_cast<double>(std::max(v, 0.0f) - v * target[i] +
                                       std::log1p(std::exp(-std::abs(v))));
        }
        partial[static_cast<std::size_t>(chunk)] = sum;
    }
    double total = 0.0;
    for (double value : partial) {
        total += value;
    }
    out[0] = static_cast<float>(reduction == reduce_mean ? total / static_cast<double>(n) : total);
}

void bce_with_logits_backward_f32(const float* x, const float* target, const float* gradient,
                                  float* out, std::int64_t n, int reduction) {
    const float shared = reduction == reduce_none   ? 0.0f // see cross_entropy_backward_f32
                         : reduction == reduce_mean ? gradient[0] / static_cast<float>(n)
                                                    : gradient[0];
    MENSURFLOW_PARALLEL_FOR(if (n > parallel_threshold))
    for (std::int64_t i = 0; i < n; ++i) {
        const float v = x[i];
        // sigmoid(v) - t without cancellation. With e = exp(-|v|) <= 1 (never overflows) and
        // p = e / (1 + e) < 0.5: for v >= 0, sigmoid = 1 - p, so sigmoid - t = (1 - t) - p, exact
        // for t = 1 where the plain form would subtract two numbers near 1; for v < 0, sigmoid = p.
        const float e = std::exp(-std::abs(v));
        const float p = e / (1.0f + e);
        const float difference = v >= 0.0f ? (1.0f - target[i]) - p : p - target[i];
        out[i] = difference * (reduction == reduce_none ? gradient[i] : shared);
    }
}

void nll_loss_f32(const float* log_probabilities, const std::int64_t* labels, float* out,
                  std::int64_t rows, std::int64_t classes, int reduction) {
    reduce_items(out, rows, reduction, [&](std::int64_t row) {
        return -log_probabilities[row * classes + labels[row]];
    });
}

void huber_loss_f32(const float* x, const float* target, float* out, std::int64_t n,
                    int reduction, float delta) {
    reduce_items(out, n, reduction, [&](std::int64_t i) {
        const double error = std::abs(static_cast<double>(x[i]) - target[i]);
        return error < delta ? 0.5 * error * error : delta * (error - 0.5 * delta);
    });
}

void smooth_l1_loss_f32(const float* x, const float* target, float* out, std::int64_t n,
                        int reduction, float beta) {
    reduce_items(out, n, reduction, [&](std::int64_t i) {
        const double error = std::abs(static_cast<double>(x[i]) - target[i]);
        return error < beta ? 0.5 * error * error / beta : error - 0.5 * beta;
    });
}

void kl_div_f32(const float* x, const float* target, float* out, std::int64_t n, int reduction,
                bool log_target) {
    if (log_target) {
        reduce_items(out, n, reduction, [&](std::int64_t i) {
            const double log_p = target[i];
            return std::exp(log_p) * (log_p - x[i]);
        });
        return;
    }
#ifdef MENSURFLOW_EXP_AVX2
    if (n >= 4 && simd::exp_avx2_available()) {
        kl_probability_avx2(x, target, out, n, reduction);
        return;
    }
#endif
    reduce_items(out, n, reduction, [&](std::int64_t i) {
        return kl_probability(x[i], target[i]);
    });
}

float accuracy_bool(const std::uint8_t* matches, std::int64_t n) {
    const auto correct = parallel_sum<std::int64_t>(n, chunk_elements, [&](std::int64_t begin,
                                                                           std::int64_t end) {
        std::int64_t count = 0;
        for (std::int64_t i = begin; i < end; ++i) {
            count += matches[i] != 0;
        }
        return count;
    });
    return static_cast<float>(static_cast<double>(correct) / static_cast<double>(n));
}

} // namespace mensurflow::cpu

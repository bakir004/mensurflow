// The CPU BLAS kernels against a double-precision reference: the default (gemm: the system BLAS when the
// build has one) and our four modes (single- or multi-threaded, each with SIMD off or on), for every
// transpose combination, every kind of C, cache blocks smaller than the matrices, and transposed views.
// Through the public header only.
#include <mensurflow.hpp>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace mf = mensurflow;

static int failures = 0;

#define CHECK(condition)                                                                           \
    do {                                                                                           \
        if (!(condition)) {                                                                        \
            std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #condition);     \
            ++failures;                                                                            \
        }                                                                                          \
    } while (0)

// Deterministic values in [-1, 1).
static uint32_t rng_state = 12345;
static mf::Tensor random_tensor(mf::Shape shape) {
    std::vector<float> data(size_t(mf::numel(shape)));
    for (float& v : data) {
        rng_state ^= rng_state << 13;
        rng_state ^= rng_state >> 17;
        rng_state ^= rng_state << 5;
        v = float(rng_state >> 8) / 8388608.0f - 1.0f;
    }
    return mf::tensor(data, shape);
}

struct Mode {
    const char* name;
    int threads;
    mf::Toggle simd;
};
static const int mt = 2;
static const Mode modes[] = {
    {"default", 0, mf::Toggle::unset}, // gemm: the system BLAS when the build has one
    {"ST", 1, mf::Toggle::off},
    {"ST+SIMD", 1, mf::Toggle::on},
    {"MT", mt, mf::Toggle::off},
    {"MT+SIMD", mt, mf::Toggle::on},
};

// gemm against the reference; `c` may be null, [m, n] or [n].
static void check_gemm(int64_t m, int64_t n, int64_t k, bool trans_a, bool trans_b, const mf::Tensor* c, float alpha,
                       float beta, bool views) {
    // A is stored as op(A) or its transpose; `views` builds the transposed one as a transpose() view instead.
    mf::Tensor a = trans_a ? random_tensor({k, m}) : random_tensor({m, k});
    mf::Tensor b = trans_b ? random_tensor({n, k}) : random_tensor({k, n});
    const mf::GemmParams what = {.alpha = alpha, .beta = beta, .trans_a = trans_a, .trans_b = trans_b};
    if (views) { // the same math through views: op(A) given as an untransposed but strided tensor
        a = trans_a ? mf::transpose(a, 0, 1) : a;
        b = trans_b ? mf::transpose(b, 0, 1) : b;
    }
    const mf::GemmParams call_what = views ? mf::GemmParams{.alpha = alpha, .beta = beta} : what;

    // Reference in double, from the row-major values of op(A) and op(B).
    const std::vector<float> av = mf::to_vector(views ? a : (trans_a ? mf::transpose(a, 0, 1) : a));
    const std::vector<float> bv = mf::to_vector(views ? b : (trans_b ? mf::transpose(b, 0, 1) : b));
    const std::vector<float> cv = c ? mf::to_vector(*c) : std::vector<float>{};
    std::vector<double> ref(size_t(m * n));
    for (int64_t i = 0; i < m; ++i) {
        for (int64_t j = 0; j < n; ++j) {
            double sum = 0;
            for (int64_t p = 0; p < k; ++p) {
                sum += double(av[size_t(i * k + p)]) * double(bv[size_t(p * n + j)]);
            }
            double cij = 0;
            if (c && beta != 0) {
                cij = mf::rank(*c) == 2 ? cv[size_t(i * n + j)] : cv[size_t(j)];
            }
            ref[size_t(i * n + j)] = alpha * sum + beta * cij;
        }
    }

    for (const Mode& mode : modes) {
        const mf::GemmKernel how = {.device = mf::cpu(), .threads = mode.threads, .simd = mode.simd};
        const mf::Tensor out = views ? mf::gemm(a, b, c, call_what, how) : mf::gemm(a, b, c, what, how);
        CHECK((out.shape == mf::Shape{m, n}));
        const std::vector<float> got = mf::to_vector(out);
        double worst = 0;
        for (size_t e = 0; e < got.size(); ++e) {
            worst = std::fmax(worst, std::fabs(double(got[e]) - ref[e]));
        }
        const double tolerance = 1e-5 * double(k + 1);
        if (!(worst <= tolerance)) {
            std::fprintf(stderr, "  gemm %s m=%lld n=%lld k=%lld trans_a=%d trans_b=%d views=%d: max |diff| %g > %g\n",
                         mode.name, (long long)m, (long long)n, (long long)k, trans_a, trans_b, views, worst, tolerance);
            ++failures;
        }
    }
}

static void check_dot(int64_t n) {
    const mf::Tensor x = random_tensor({n});
    const mf::Tensor y = random_tensor({n});
    const std::vector<float> xv = mf::to_vector(x), yv = mf::to_vector(y);
    double ref = 0;
    for (int64_t i = 0; i < n; ++i) {
        ref += double(xv[size_t(i)]) * double(yv[size_t(i)]);
    }
    for (const Mode& mode : modes) {
        const mf::Tensor result = mf::dot(x, y, {.device = mf::cpu(), .threads = mode.threads, .simd = mode.simd});
        CHECK(mf::rank(result) == 0);
        const double got = result.item();
        const double tolerance = 1e-5 * std::sqrt(double(n) + 1) + 1e-6 * double(n);
        if (!(std::fabs(got - ref) <= tolerance)) {
            std::fprintf(stderr, "  dot %s n=%lld: got %.9g, reference %.9g\n", mode.name, (long long)n, got, ref);
            ++failures;
        }
    }
}

int main() {
    // ---- dot: empty, shorter than one vector, not a multiple of 16, long enough for several threads ----
    for (int64_t n : {0, 1, 3, 4, 17, 1000, 100003}) {
        check_dot(n);
    }

    // ---- gemm: every transpose, with and without views ----
    for (bool views : {false, true}) {
        for (bool trans_a : {false, true}) {
            for (bool trans_b : {false, true}) {
                check_gemm(1, 1, 1, trans_a, trans_b, nullptr, 1, 0, views);
                check_gemm(5, 7, 3, trans_a, trans_b, nullptr, 1, 0, views);
                check_gemm(33, 65, 17, trans_a, trans_b, nullptr, 1, 0, views);
            }
        }
    }

    // ---- gemm: alpha, beta and C ----
    const mf::Tensor c_full = random_tensor({6, 9});
    const mf::Tensor c_row = random_tensor({9});
    check_gemm(6, 9, 4, false, false, &c_full, 0.5f, 2.0f, false);
    check_gemm(6, 9, 4, false, false, &c_row, 1.0f, 1.0f, false);   // a bias row
    check_gemm(6, 9, 4, true, true, &c_full, -1.0f, 0.25f, false);
    check_gemm(6, 9, 4, false, false, &c_full, 1.0f, 0.0f, false);  // beta = 0: C not read
    check_gemm(6, 9, 4, false, false, &c_full, 0.0f, 3.0f, false);  // alpha = 0: just beta·C
    check_gemm(6, 9, 0, false, false, &c_row, 1.0f, 1.0f, false);   // k = 0

    // ---- gemm: larger sizes, with and without trans_b ----
    const mf::Tensor bias70 = random_tensor({70});
    for (bool trans_b : {false, true}) {
        check_gemm(70, 45, 37, false, trans_b, nullptr, 1, 0, false);
        check_gemm(130, 70, 300, false, trans_b, &bias70, 1, 1, false);
    }

    // ---- matmul is gemm ----
    const mf::Tensor a = random_tensor({4, 5});
    const mf::Tensor b = random_tensor({5, 3});
    CHECK((mf::to_vector(mf::matmul(a, b, {.device = mf::cpu()})) ==
           mf::to_vector(mf::gemm(a, b, nullptr, {}, {.device = mf::cpu()}))));

    // ---- empty matrices ----
    CHECK(mf::numel(mf::gemm(mf::zeros({0, 3}), mf::zeros({3, 4}), nullptr, {}, {.device = mf::cpu()})) == 0);

    if (failures == 0) {
        std::printf("blas_cpu_test: all checks passed\n");
    }
    return failures == 0 ? 0 : 1;
}

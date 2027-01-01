// The "ops" suite of client/bench.cpp: one case per op of the library outside BLAS level 3, on the same
// inputs as client/ops_cases.py, which lists the same cases in the same order. Included by bench.cpp, which
// defines input(), Run and add().
//
// Shapes: maps and reductions on 2048 × 2048 (4 M elements, 16 MB), reductions along the last axis unless
// the name says otherwise; the rest at sizes of a typical model layer.

// An i32 or i64 tensor with elements (hash(i) >> 8) % modulo: the same values as int_input in ops_cases.py.
Tensor int_input(Shape shape, uint32_t seed, int64_t modulo, mf::DType dtype = mf::DType::i64) {
    const int64_t count = mf::numel(shape);
    std::vector<int64_t> data(static_cast<size_t>(count));
    for (int64_t i = 0; i < count; ++i) {
        const uint32_t h = uint32_t(uint64_t(i + 1) * 2654435761u + uint64_t(seed) * 40503u);
        data[size_t(i)] = int64_t(h >> 8) % modulo;
    }
    return mf::to(mf::int_tensor(data, shape, dtype), bench_device());
}

// Row r of [rows, n]: (c·7 + r) mod n, a permutation of 0..n-1 (n a power of two), so scattering with it
// writes every element once and the result does not depend on the order of the writes.
Tensor permutation_rows(int64_t rows, int64_t n) {
    std::vector<int64_t> data(size_t(rows * n));
    for (int64_t r = 0; r < rows; ++r) {
        for (int64_t c = 0; c < n; ++c) {
            data[size_t(r * n + c)] = (c * 7 + r) % n;
        }
    }
    return mf::to(mf::int_tensor(data, {rows, n}), bench_device());
}

#define MF_OP(name, shape, setup, ...)                                             \
    add("ops", name, shape, [=]() -> Run {                                         \
        setup;                                                                     \
        return [=] { return std::vector<Tensor>{__VA_ARGS__}; };                   \
    })
#define MF_X Tensor x = input({2048, 2048}, 100, 1)
#define MF_XY MF_X, y = input({2048, 2048}, 102, 1)
#define MF_P Tensor p = mf::add(input({2048, 2048}, 101, 1), mf::full_like(input({2048, 2048}, 101, 1), 2))
#define MF_BC Tensor b = mf::gt(input({2048, 2048}, 100, 1), mf::full_like(input({2048, 2048}, 100, 1), 0)), \
                     c = mf::gt(input({2048, 2048}, 102, 1), mf::full_like(input({2048, 2048}, 102, 1), 0))

void add_op_cases(std::vector<Case>& out) {
    auto add = [&](std::string suite, std::string name, std::string shape, std::function<Run()> make) {
        out.push_back({std::move(suite), std::move(name), std::move(shape), std::move(make)});
    };
    const std::string E = "2048x2048";

    // ---- elementwise, one input in [-1, 1) ----
    MF_OP("abs", E, MF_X, mf::abs(x));
    MF_OP("neg", E, MF_X, mf::neg(x));
    MF_OP("square", E, MF_X, mf::square(x));
    MF_OP("sign", E, MF_X, mf::sign(x));
    MF_OP("ceil", E, MF_X, mf::ceil(mf::scal(10, x)));
    MF_OP("floor", E, MF_X, mf::floor(x));
    MF_OP("round", E, MF_X, mf::round(x));
    MF_OP("trunc", E, MF_X, mf::trunc(x));
    MF_OP("exp", E, MF_X, mf::exp(x));
    MF_OP("expm1", E, MF_X, mf::expm1(x));
    MF_OP("sin", E, MF_X, mf::sin(x));
    MF_OP("cos", E, MF_X, mf::cos(x));
    MF_OP("tan", E, MF_X, mf::tan(x));
    MF_OP("tanh", E, MF_X, mf::tanh(x));
    MF_OP("sinh", E, MF_X, mf::sinh(x));
    MF_OP("cosh", E, MF_X, mf::cosh(x));
    MF_OP("asin", E, MF_X, mf::asin(x));
    MF_OP("acos", E, MF_X, mf::acos(x));
    MF_OP("atan", E, MF_X, mf::atan(x));
    MF_OP("asinh", E, MF_X, mf::asinh(x));
    MF_OP("atanh", E, MF_X, mf::atanh(x));
    MF_OP("erf", E, MF_X, mf::erf(x));
    MF_OP("sigmoid", E, MF_X, mf::sigmoid(x));
    MF_OP("relu", E, MF_X, mf::relu(x));
    MF_OP("relu6", E, MF_X, mf::relu6(x));
    MF_OP("leaky_relu", E, MF_X, mf::leaky_relu(x, 0.01f));
    MF_OP("elu", E, MF_X, mf::elu(x));
    MF_OP("selu", E, MF_X, mf::selu(x));
    MF_OP("celu", E, MF_X, mf::celu(x));
    MF_OP("gelu", E, MF_X, mf::gelu(x));
    MF_OP("gelu_tanh", E, MF_X, mf::gelu(x, true));
    MF_OP("silu", E, MF_X, mf::silu(x));
    MF_OP("mish", E, MF_X, mf::mish(x));
    MF_OP("softplus", E, MF_X, mf::softplus(x));
    MF_OP("softsign", E, MF_X, mf::softsign(x));
    MF_OP("hardsigmoid", E, MF_X, mf::hardsigmoid(x));
    MF_OP("hardswish", E, MF_X, mf::hardswish(x));
    MF_OP("hardtanh", E, MF_X, mf::hardtanh(x, -0.5f, 0.5f));
    MF_OP("hardshrink", E, MF_X, mf::hardshrink(x));
    MF_OP("softshrink", E, MF_X, mf::softshrink(x));
    MF_OP("thresholded_relu", E, MF_X, mf::thresholded_relu(x, 0.5f));
    MF_OP("squared_relu", E, MF_X, mf::squared_relu(x));
    MF_OP("isnan", E, MF_X, mf::isnan(x));
    MF_OP("isinf", E, MF_X, mf::isinf(x));
    MF_OP("copy", E, MF_X, mf::copy(x));
    MF_OP("cast_i32", E, MF_X, mf::cast(mf::scal(1000, x), mf::DType::i32));
    MF_OP("clamp", E, MF_X, mf::clamp(x, -0.5f, 0.5f));
    // one input in [1, 3)
    MF_OP("log", E, MF_P, mf::log(p));
    MF_OP("log2", E, MF_P, mf::log2(p));
    MF_OP("log10", E, MF_P, mf::log10(p));
    MF_OP("log1p", E, MF_P, mf::log1p(p));
    MF_OP("sqrt", E, MF_P, mf::sqrt(p));
    MF_OP("rsqrt", E, MF_P, mf::rsqrt(p));
    MF_OP("reciprocal", E, MF_P, mf::reciprocal(p));
    MF_OP("acosh", E, MF_P, mf::acosh(p));

    // ---- elementwise, two inputs ----
    MF_OP("add", E, MF_XY, mf::add(x, y));
    MF_OP("sub", E, MF_XY, mf::sub(x, y));
    MF_OP("mul", E, MF_XY, mf::mul(x, y));
    MF_OP("div", E, MF_X; MF_P, mf::div(x, p));
    MF_OP("maximum", E, MF_XY, mf::maximum(x, y));
    MF_OP("minimum", E, MF_XY, mf::minimum(x, y));
    MF_OP("pow", E, MF_XY; MF_P, mf::pow(p, y));
    MF_OP("atan2", E, MF_XY, mf::atan2(x, y));
    MF_OP("fmod", E, MF_X; MF_P, mf::fmod(mf::scal(8, x), p));
    MF_OP("remainder", E, MF_X; MF_P, mf::remainder(mf::scal(8, x), p));
    MF_OP("floor_div", E, MF_X; MF_P, mf::floor_div(mf::scal(8, x), p));
    MF_OP("eq", E, MF_X, mf::eq(mf::round(mf::scal(4, x)), mf::round(mf::scal(4, mf::neg(x)))));
    MF_OP("ne", E, MF_XY, mf::ne(x, y));
    MF_OP("lt", E, MF_XY, mf::lt(x, y));
    MF_OP("le", E, MF_XY, mf::le(x, y));
    MF_OP("gt", E, MF_XY, mf::gt(x, y));
    MF_OP("ge", E, MF_XY, mf::ge(x, y));
    MF_OP("logical_and", E, MF_BC, mf::logical_and(b, c));
    MF_OP("logical_or", E, MF_BC, mf::logical_or(b, c));
    MF_OP("logical_xor", E, MF_BC, mf::logical_xor(b, c));
    MF_OP("logical_not", E, MF_BC, mf::logical_not(b));
    MF_OP("where", E, MF_XY; MF_BC, mf::where(b, x, y));
    MF_OP("axpy", E, MF_XY, mf::axpy(2, x, y));
    MF_OP("bias_add", E, MF_X; Tensor bias = input({2048}, 103, 1), mf::bias_add(x, bias));
    MF_OP("add_n", "3 x 2048x2048", MF_XY; Tensor z = input({2048, 2048}, 104, 1), mf::add_n({x, y, z}));
    MF_OP("prelu", E, MF_X; Tensor w = input({2048}, 105, 0.25f), mf::prelu(x, w));
    MF_OP("bitwise_and", E + " i32", Tensor i = int_input({2048, 2048}, 106, 1 << 20, mf::DType::i32);
          Tensor j = int_input({2048, 2048}, 107, 1 << 20, mf::DType::i32), mf::bitwise_and(i, j));
    MF_OP("bitwise_or", E + " i32", Tensor i = int_input({2048, 2048}, 106, 1 << 20, mf::DType::i32);
          Tensor j = int_input({2048, 2048}, 107, 1 << 20, mf::DType::i32), mf::bitwise_or(i, j));
    MF_OP("bitwise_xor", E + " i32", Tensor i = int_input({2048, 2048}, 106, 1 << 20, mf::DType::i32);
          Tensor j = int_input({2048, 2048}, 107, 1 << 20, mf::DType::i32), mf::bitwise_xor(i, j));
    MF_OP("bitwise_not", E + " i32", Tensor i = int_input({2048, 2048}, 106, 1 << 20, mf::DType::i32), mf::bitwise_not(i));
    MF_OP("shift_left", E + " i32", Tensor i = int_input({2048, 2048}, 106, 1 << 20, mf::DType::i32);
          Tensor j = int_input({2048, 2048}, 108, 11, mf::DType::i32), mf::shift_left(i, j));
    MF_OP("shift_right", E + " i32", Tensor i = int_input({2048, 2048}, 106, 1 << 20, mf::DType::i32);
          Tensor j = int_input({2048, 2048}, 108, 11, mf::DType::i32), mf::shift_right(i, j));

    // ---- reductions ----
    MF_OP("sum", E, MF_X, mf::sum(x, 1));
    MF_OP("sum_columns", E, MF_X, mf::sum(x, 0));
    MF_OP("sum_all", E, MF_X, mf::sum(x));
    MF_OP("mean", E, MF_X, mf::mean(x, 1));
    MF_OP("prod", E, Tensor q = mf::add(input({2048, 2048}, 109, 1.0f / 1024), mf::full_like(input({2048, 2048}, 109, 1), 1)),
          mf::prod(q, 1));
    MF_OP("max", E, MF_X, mf::max(x, 1));
    MF_OP("min", E, MF_X, mf::min(x, 1));
    MF_OP("sum_of_squares", E, MF_X, mf::sum_of_squares(x, 1));
    MF_OP("var", E, MF_X, mf::var(x, 1));
    MF_OP("std", E, MF_X, mf::std(x, 1));
    MF_OP("norm", E, MF_X, mf::norm(x, 2, 1));
    MF_OP("norm_1", E, MF_X, mf::norm(x, 1, 1));
    MF_OP("logsumexp", E, MF_X, mf::logsumexp(x, 1));
    MF_OP("normalize", E, MF_X, mf::normalize(x, 2, 1));
    MF_OP("argmax", E, MF_X, mf::argmax(x, 1));
    MF_OP("argmin", E, MF_X, mf::argmin(x, 1));
    MF_OP("cumsum", E, MF_X, mf::cumsum(x, 1));
    MF_OP("cumprod", E, Tensor q = mf::add(input({2048, 2048}, 109, 1.0f / 1024), mf::full_like(input({2048, 2048}, 109, 1), 1)),
          mf::cumprod(q, 1));
    MF_OP("any", E, MF_BC, mf::any(b, 1));
    MF_OP("all", E, MF_BC, mf::all(b, 1));
    MF_OP("softmax", E, MF_X, mf::softmax(x, -1));
    MF_OP("log_softmax", E, MF_X, mf::log_softmax(x, -1));
    MF_OP("softmax_columns", E, MF_X, mf::softmax(x, 0));
    MF_OP("sum_to_shape", E, MF_X, mf::sum_to_shape(x, {1, 2048}));

    // ---- BLAS levels 1 and 2 ----
    const std::string V = std::to_string(int64_t(1) << 24);
    MF_OP("asum", V, Tensor v = input({int64_t(1) << 24}, 110, 1), mf::asum(v));
    MF_OP("nrm2", V, Tensor v = input({int64_t(1) << 24}, 110, 1), mf::nrm2(v));
    MF_OP("scal", V, Tensor v = input({int64_t(1) << 24}, 110, 1), mf::scal(2, v));
    MF_OP("matvec", "4096x4096", Tensor a = input({4096, 4096}, 111, 1); Tensor v = input({4096}, 112, 1), mf::matvec(a, v));
    MF_OP("gemv_trans", "4096x4096", Tensor a = input({4096, 4096}, 111, 1); Tensor v = input({4096}, 112, 1),
          mf::gemv(a, v, nullptr, {.trans_a = true}));
    MF_OP("ger", "4096x4096", Tensor a = input({4096, 4096}, 111, 1); Tensor u = input({4096}, 112, 1);
          Tensor v = input({4096}, 113, 1), mf::ger(0.5f, u, v, a));
    MF_OP("gemm_strided_batched", "64 x 256x256x256", Tensor a = input({64, 256, 256}, 114, 1);
          Tensor b = input({64, 256, 256}, 115, 1), mf::gemm_strided_batched(a, b));

    // ---- movement ----
    MF_OP("transpose", E, MF_X, mf::contiguous(mf::transpose(x, 0, 1)));
    MF_OP("permute", "32x64x32x64", Tensor x = input({32, 64, 32, 64}, 116, 1), mf::contiguous(mf::permute(x, {0, 2, 1, 3})));
    MF_OP("concat", "2 x 2048x2048", MF_XY, mf::concat({x, y}, 1));
    MF_OP("stack", "2 x 2048x2048", MF_XY, mf::stack({x, y}, 0));
    MF_OP("flip", E, MF_X, mf::flip(x, {1}));
    MF_OP("roll", E, MF_X, mf::roll(x, {3}, {1}));
    MF_OP("pad", E, MF_X, mf::pad(x, {1, 1, 1, 1}));
    MF_OP("pad_reflect", E, MF_X, mf::pad(x, {2, 2, 2, 2}, mf::PadMode::reflect));
    MF_OP("repeat", "1024x1024 x (2, 2)", Tensor x = input({1024, 1024}, 117, 1), mf::repeat(x, {2, 2}));
    MF_OP("tril", E, MF_X, mf::tril(x));
    MF_OP("triu", E, MF_X, mf::triu(x));
    MF_OP("gather", E, MF_X; Tensor idx = int_input({2048, 2048}, 118, 2048), mf::gather(x, idx, 1));
    MF_OP("index_select", "2048x2048, 1024 rows", MF_X; Tensor idx = int_input({1024}, 119, 2048), mf::index_select(x, idx, 0));
    MF_OP("diagonal", E, MF_X, mf::contiguous(mf::diagonal(x)));
    MF_OP("depth_to_space", "8x256x64x64, block 2", Tensor x = input({8, 256, 64, 64}, 120, 1),
          mf::depth_to_space(x, 2, mf::DepthToSpaceMode::crd));
    MF_OP("space_to_depth", "8x64x128x128, block 2", Tensor x = input({8, 64, 128, 128}, 121, 1),
          mf::space_to_depth(x, 2, mf::DepthToSpaceMode::crd));

    // ---- indexing ----
    MF_OP("embedding", "50000x256, 16384 ids", Tensor w = input({50000, 256}, 122, 1); Tensor ids = int_input({16384}, 123, 50000),
          mf::embedding(w, ids));
    MF_OP("one_hot", "65536 ids, 1000 classes", Tensor ids = int_input({65536}, 124, 1000), mf::one_hot(ids, 1000));
    MF_OP("scatter", E, MF_XY; Tensor idx = permutation_rows(2048, 2048), mf::scatter(x, 1, idx, y));
    MF_OP("scatter_reduce_sum", E, MF_XY; Tensor idx = int_input({2048, 2048}, 118, 2048),
          mf::scatter_reduce(x, 1, idx, y, mf::ScatterReduction::sum));
    MF_OP("index_put_accumulate", "4M + 1M values", Tensor x = input({int64_t(1) << 22}, 125, 1);
          Tensor ids = int_input({int64_t(1) << 20}, 126, int64_t(1) << 22); Tensor v = input({int64_t(1) << 20}, 127, 1),
          mf::index_put(x, {ids}, v, true));
    MF_OP("masked_select", E, MF_X; MF_BC, mf::masked_select(x, b));
    MF_OP("masked_scatter", E, MF_XY; MF_BC, mf::masked_scatter(x, b, y));
    MF_OP("nonzero", E, MF_BC, mf::nonzero(b));
    MF_OP("unique", "1M in [0, 4096)", Tensor i = int_input({int64_t(1) << 20}, 128, 4096), mf::unique(i).values);
    MF_OP("arange", V, , mf::arange(0, double(int64_t(1) << 24), 1, mf::DType::f32, bench_device()));
    MF_OP("full_like", E, MF_X, mf::full_like(x, 3));
    MF_OP("slice_scatter", E, MF_X; Tensor s = input({2048, 1024}, 129, 1), mf::slice_scatter(x, s, 1, 0, 2048, 2));
    MF_OP("select_scatter", E, MF_X; Tensor s = input({2048}, 130, 1), mf::select_scatter(x, s, 0, 5));
    MF_OP("diagonal_scatter", E, MF_X; Tensor s = input({2048}, 130, 1), mf::diagonal_scatter(x, s));

    // ---- sort and search ----
    MF_OP("sort", E, MF_X, mf::sort(x, -1).values);
    MF_OP("sort_flat", "1M", Tensor x = input({int64_t(1) << 20}, 131, 1), mf::sort(x).values);
    MF_OP("argsort", E, MF_X, mf::argsort(x, -1));
    MF_OP("searchsorted", "65536 sorted, 1M values", Tensor s = mf::sort(input({65536}, 132, 1)).values;
          Tensor v = input({int64_t(1) << 20}, 133, 1), mf::searchsorted(s, v));
    MF_OP("bucketize", "1M values, 1024 boundaries", Tensor s = mf::sort(input({1024}, 134, 1)).values;
          Tensor v = input({int64_t(1) << 20}, 133, 1), mf::bucketize(v, s));
    MF_OP("unsorted_segment_sum", "4M into 1024", Tensor d = input({int64_t(1) << 22}, 135, 1);
          Tensor ids = int_input({int64_t(1) << 22}, 136, 1024), mf::unsorted_segment_sum(d, ids, 1024));
    MF_OP("unsorted_segment_max", "4M into 1024", Tensor d = input({int64_t(1) << 22}, 135, 1);
          Tensor ids = int_input({int64_t(1) << 22}, 136, 1024), mf::unsorted_segment_max(d, ids, 1024));
    MF_OP("segment_sum", "4M into 1024 sorted", Tensor d = input({int64_t(1) << 22}, 135, 1);
          Tensor ids = mf::sort(int_input({int64_t(1) << 22}, 136, 1024)).values, mf::segment_sum(d, ids));

    // ---- normalization and losses ----
    MF_OP("layer_norm", "8192x1024", Tensor x = input({8192, 1024}, 137, 1); Tensor w = input({1024}, 138, 1);
          Tensor b = input({1024}, 139, 1), mf::layer_norm(x, {1024}, &w, &b));
    MF_OP("rms_norm", "8192x1024", Tensor x = input({8192, 1024}, 137, 1); Tensor w = input({1024}, 138, 1),
          mf::rms_norm(x, {1024}, &w, 1e-6f));
    MF_OP("group_norm", "32x64x32x32, 8 groups", Tensor x = input({32, 64, 32, 32}, 140, 1); Tensor w = input({64}, 141, 1);
          Tensor b = input({64}, 142, 1), mf::group_norm(x, 8, &w, &b));
    MF_OP("instance_norm", "32x64x32x32", Tensor x = input({32, 64, 32, 32}, 140, 1), mf::instance_norm(x));
    add("ops", "batch_norm", "32x64x32x32, training", [=]() -> Run {
        Tensor x = input({32, 64, 32, 32}, 140, 1), w = input({64}, 141, 1), b = input({64}, 142, 1);
        return [=] {
            Tensor mean = mf::full_like(w, 0), var = mf::full_like(w, 1);
            return std::vector<Tensor>{mf::batch_norm(x, mean, var, &w, &b, true)};
        };
    });
    MF_OP("mse_loss", E, MF_XY, mf::mse_loss(x, y));
    MF_OP("huber_loss", E, MF_XY, mf::huber_loss(x, y, mf::Reduction::mean, 0.5f));
    MF_OP("smooth_l1_loss", E, MF_XY, mf::smooth_l1_loss(x, y, mf::Reduction::mean, 0.5f));
    MF_OP("bce_with_logits", E, MF_XY, mf::bce_with_logits(x, mf::sigmoid(y)));
    MF_OP("kl_div", "8192x1000", Tensor a = mf::log_softmax(input({8192, 1000}, 143, 1), 1);
          Tensor t = mf::softmax(input({8192, 1000}, 144, 1), 1), mf::kl_div(a, t));
    MF_OP("cross_entropy", "8192x1000", Tensor l = input({8192, 1000}, 143, 4); Tensor y = int_input({8192}, 145, 1000),
          mf::cross_entropy(l, y));
    MF_OP("nll_loss", "8192x1000", Tensor l = mf::log_softmax(input({8192, 1000}, 143, 4), 1);
          Tensor y = int_input({8192}, 145, 1000), mf::nll_loss(l, y));
    MF_OP("accuracy", "8192x1000", Tensor l = input({8192, 1000}, 143, 4); Tensor y = int_input({8192}, 145, 1000),
          mf::accuracy(l, y));

    // ---- layers ----
    MF_OP("attention", "8x8x1024x64", Tensor q = input({8, 8, 1024, 64}, 146, 1); Tensor k = input({8, 8, 1024, 64}, 147, 1);
          Tensor v = input({8, 8, 1024, 64}, 148, 1), mf::attention(q, k, v));
    MF_OP("attention_causal", "8x8x1024x64", Tensor q = input({8, 8, 1024, 64}, 146, 1);
          Tensor k = input({8, 8, 1024, 64}, 147, 1); Tensor v = input({8, 8, 1024, 64}, 148, 1), mf::attention(q, k, v, nullptr, true));
    MF_OP("lstm_cell", "256x512", Tensor x = input({256, 512}, 149, 1); Tensor h = input({256, 512}, 150, 1);
          Tensor c = input({256, 512}, 151, 1); Tensor wi = input({2048, 512}, 152, 1.0f / 32);
          Tensor wh = input({2048, 512}, 153, 1.0f / 32); Tensor bi = input({2048}, 154, 1); Tensor bh = input({2048}, 155, 1),
          mf::lstm_cell(x, h, c, wi, wh, &bi, &bh).h, mf::lstm_cell(x, h, c, wi, wh, &bi, &bh).c);
    MF_OP("gru_cell", "256x512", Tensor x = input({256, 512}, 149, 1); Tensor h = input({256, 512}, 150, 1);
          Tensor wi = input({1536, 512}, 152, 1.0f / 32); Tensor wh = input({1536, 512}, 153, 1.0f / 32);
          Tensor bi = input({1536}, 154, 1); Tensor bh = input({1536}, 155, 1), mf::gru_cell(x, h, wi, wh, &bi, &bh));
    MF_OP("rnn_cell", "256x512", Tensor x = input({256, 512}, 149, 1); Tensor h = input({256, 512}, 150, 1);
          Tensor wi = input({512, 512}, 152, 1.0f / 32); Tensor wh = input({512, 512}, 153, 1.0f / 32);
          Tensor bi = input({512}, 154, 1); Tensor bh = input({512}, 155, 1), mf::rnn_cell(x, h, wi, wh, &bi, &bh));
    MF_OP("conv2d", "16x64x56x56, 64 3x3", Tensor x = input({16, 64, 56, 56}, 156, 1); Tensor w = input({64, 64, 3, 3}, 157, 1.0f / 16);
          Tensor b = input({64}, 158, 1), mf::conv2d(x, w, &b, {1, 1}, {1, 1}));
    MF_OP("conv2d_stride2", "16x64x56x56, 128 3x3 /2", Tensor x = input({16, 64, 56, 56}, 156, 1);
          Tensor w = input({128, 64, 3, 3}, 159, 1.0f / 16), mf::conv2d(x, w, nullptr, {2, 2}, {1, 1}));
    MF_OP("conv2d_depthwise", "16x64x56x56, 3x3", Tensor x = input({16, 64, 56, 56}, 156, 1);
          Tensor w = input({64, 1, 3, 3}, 160, 1.0f / 4), mf::conv2d(x, w, nullptr, {1, 1}, {1, 1}, {1, 1}, 64));
    MF_OP("conv1d", "16x128x1024, 128 k3", Tensor x = input({16, 128, 1024}, 161, 1); Tensor w = input({128, 128, 3}, 162, 1.0f / 16),
          mf::conv1d(x, w, nullptr, 1, 1));
    MF_OP("conv_transpose2d", "16x64x28x28, 32 4x4 /2", Tensor x = input({16, 64, 28, 28}, 163, 1);
          Tensor w = input({64, 32, 4, 4}, 164, 1.0f / 16), mf::conv_transpose2d(x, w, nullptr, {2, 2}, {1, 1}));
    MF_OP("conv_transpose1d", "16x128x512, 64 k4 /2", Tensor x = input({16, 128, 512}, 165, 1);
          Tensor w = input({128, 64, 4}, 166, 1.0f / 16), mf::conv_transpose1d(x, w, nullptr, 2, 1));
    MF_OP("max_pool2d", "16x64x112x112, 2x2", Tensor x = input({16, 64, 112, 112}, 167, 1), mf::max_pool2d(x, {2, 2}));
    MF_OP("max_pool2d_3x3", "16x64x112x112, 3x3 /2", Tensor x = input({16, 64, 112, 112}, 167, 1),
          mf::max_pool2d(x, {3, 3}, {2, 2}, {1, 1}));
    MF_OP("max_pool2d_with_indices", "16x64x112x112, 2x2", Tensor x = input({16, 64, 112, 112}, 167, 1),
          mf::max_pool2d_with_indices(x, {2, 2}).output, mf::max_pool2d_with_indices(x, {2, 2}).indices);
    MF_OP("avg_pool2d", "16x64x112x112, 2x2", Tensor x = input({16, 64, 112, 112}, 167, 1), mf::avg_pool2d(x, {2, 2}));
    MF_OP("adaptive_avg_pool2d", "16x64x56x56 to 7x7", Tensor x = input({16, 64, 56, 56}, 156, 1), mf::adaptive_avg_pool2d(x, {7, 7}));
    MF_OP("global_avg_pool2d", "16x64x56x56", Tensor x = input({16, 64, 56, 56}, 156, 1), mf::global_avg_pool2d(x));
    MF_OP("global_max_pool2d", "16x64x56x56", Tensor x = input({16, 64, 56, 56}, 156, 1), mf::global_max_pool2d(x));
    MF_OP("upsample_nearest2d", "16x64x56x56 to 112", Tensor x = input({16, 64, 56, 56}, 156, 1), mf::upsample_nearest2d(x, {112, 112}));
    MF_OP("upsample_bilinear2d", "16x64x56x56 to 112", Tensor x = input({16, 64, 56, 56}, 156, 1),
          mf::upsample_bilinear2d(x, {112, 112}));
    MF_OP("einsum", "bij,bjk->bik 32x256", Tensor a = input({32, 256, 256}, 168, 1); Tensor b = input({32, 256, 256}, 169, 1),
          mf::einsum("bij,bjk->bik", {a, b}));
    MF_OP("pairwise_squared_distances", "4096x128, 4096x128", Tensor a = input({4096, 128}, 170, 1);
          Tensor b = input({4096, 128}, 171, 1), mf::pairwise_squared_distances(a, b));

    // ---- optimizers (a fresh step each call: the state before the step is the inputs) ----
    add("ops", "sgd_momentum", "4M", [=]() -> Run {
        Tensor p = input({int64_t(1) << 22}, 172, 1), g = input({int64_t(1) << 22}, 173, 1), m = input({int64_t(1) << 22}, 174, 1);
        return [=] {
            Tensor q = p, buf = m;
            mf::sgd(q, g, 0.01f, 0.9f, 0, &buf);
            return std::vector<Tensor>{q, buf};
        };
    });
    add("ops", "adam", "4M", [=]() -> Run {
        Tensor p = input({int64_t(1) << 22}, 172, 1), g = input({int64_t(1) << 22}, 173, 1), m = input({int64_t(1) << 22}, 174, 1);
        Tensor v = mf::square(input({int64_t(1) << 22}, 175, 1));
        return [=] {
            Tensor q = p, m1 = m, v1 = v;
            mf::adam(q, g, m1, v1, 0.001f, 3);
            return std::vector<Tensor>{q, m1, v1};
        };
    });
    add("ops", "adamw", "4M", [=]() -> Run {
        Tensor p = input({int64_t(1) << 22}, 172, 1), g = input({int64_t(1) << 22}, 173, 1), m = input({int64_t(1) << 22}, 174, 1);
        Tensor v = mf::square(input({int64_t(1) << 22}, 175, 1));
        return [=] {
            Tensor q = p, m1 = m, v1 = v;
            mf::adamw(q, g, m1, v1, 0.001f, 3);
            return std::vector<Tensor>{q, m1, v1};
        };
    });
    add("ops", "clip_grad_norm", "4 x 1M", [=]() -> Run {
        std::vector<Tensor> grads;
        for (uint32_t i = 0; i < 4; ++i) {
            grads.push_back(input({int64_t(1) << 20}, 176 + i, 1));
        }
        return [=] {
            std::vector<Tensor> g = grads;
            mf::clip_grad_norm(g, 1.0f);
            return g;
        };
    });

    // ---- random (different generators: the sums agree only statistically) ----
    MF_OP("uniform", E, , mf::uniform({2048, 2048}, 0, 1, 7, bench_device()));
    MF_OP("normal", E, , mf::normal({2048, 2048}, 0, 1, 7, bench_device()));
    MF_OP("bernoulli", E, , mf::bernoulli({2048, 2048}, 0.5f, 7, bench_device()));
    MF_OP("randperm", "1M", , mf::randperm(int64_t(1) << 20, 7, bench_device()));
    MF_OP("dropout", E, MF_X, mf::dropout(x, 0.5f, true, 7).output);
    MF_OP("xavier_uniform", "4096x1024", , mf::xavier_uniform({4096, 1024}, 1, 7, bench_device()));
    MF_OP("kaiming_normal", "4096x1024", , mf::kaiming_normal({4096, 1024}, 0, mf::FanMode::fan_in, mf::Nonlinearity::relu, 7,
                                                             bench_device()));
}

#undef MF_OP
#undef MF_X
#undef MF_XY
#undef MF_P
#undef MF_BC

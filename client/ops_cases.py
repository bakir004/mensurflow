"""The "ops" suite of client/bench.py: the same cases as client/ops_cases.hpp, in the same order, with the
same names, shapes and inputs. Each is one PyTorch call where PyTorch has one; where it has none (asum,
squared_relu, accuracy, the optimizers' formulas) the comment says what runs instead."""
import math

import torch
import torch.nn.functional as F


def int_input(make_input, dev, shape, seed, modulo, dtype=torch.int64):
    """The same values as int_input in ops_cases.hpp: (hash(i) >> 8) % modulo."""
    count = math.prod(shape)
    i = torch.arange(1, count + 1, dtype=torch.int64)
    h = (i * 2654435761 + seed * 40503) & 0xFFFFFFFF
    return ((h >> 8) % modulo).to(dtype).reshape(shape).to(dev)


def permutation_rows(dev, rows, n):
    r = torch.arange(rows, dtype=torch.int64).reshape(rows, 1)
    c = torch.arange(n, dtype=torch.int64).reshape(1, n)
    return ((c * 7 + r) % n).to(dev)


def add_op_cases(add, make_input, dev, tick):
    inp = make_input
    E = "2048x2048"
    V = str(1 << 24)
    ii = lambda shape, seed, modulo, dtype=torch.int64: int_input(inp, dev, shape, seed, modulo, dtype)

    def op(name, shape, setup, run):
        def make():
            t = setup()
            return lambda: [r for r in run(t)]
        add("ops", name, shape, make)

    X = lambda: {"x": inp([2048, 2048], 100, 1)}
    XY = lambda: {"x": inp([2048, 2048], 100, 1), "y": inp([2048, 2048], 102, 1)}
    P = lambda: {"p": inp([2048, 2048], 101, 1) + 2}
    XP = lambda: {**X(), **P()}
    XYP = lambda: {**XY(), **P()}
    BC = lambda: {"b": inp([2048, 2048], 100, 1) > 0, "c": inp([2048, 2048], 102, 1) > 0}
    XYBC = lambda: {**XY(), **BC()}
    XBC = lambda: {**X(), **BC()}
    Q = lambda: {"q": inp([2048, 2048], 109, 1 / 1024) + 1}

    def unary(name, f, setup=X, key="x", shape=E):
        op(name, shape, setup, lambda t: [f(t[key])])

    # ---- elementwise, one input in [-1, 1) ----
    for name, f in [("abs", torch.abs), ("neg", torch.neg), ("square", torch.square), ("sign", torch.sign)]:
        unary(name, f)
    # ceil of 10·x: the scaling is a second kernel on both sides
    unary("ceil", lambda x: torch.ceil(x * 10))
    for name, f in [
        ("floor", torch.floor), ("round", torch.round), ("trunc", torch.trunc), ("exp", torch.exp),
        ("expm1", torch.expm1), ("sin", torch.sin), ("cos", torch.cos), ("tan", torch.tan), ("tanh", torch.tanh),
        ("sinh", torch.sinh), ("cosh", torch.cosh), ("asin", torch.asin), ("acos", torch.acos), ("atan", torch.atan),
        ("asinh", torch.asinh), ("atanh", torch.atanh), ("erf", torch.erf), ("sigmoid", torch.sigmoid),
        ("relu", torch.relu), ("relu6", F.relu6), ("leaky_relu", lambda x: F.leaky_relu(x, 0.01)), ("elu", F.elu),
        ("selu", F.selu), ("celu", F.celu), ("gelu", F.gelu), ("gelu_tanh", lambda x: F.gelu(x, approximate="tanh")),
        ("silu", F.silu), ("mish", F.mish), ("softplus", F.softplus), ("softsign", F.softsign),
        ("hardsigmoid", F.hardsigmoid), ("hardswish", F.hardswish), ("hardtanh", lambda x: F.hardtanh(x, -0.5, 0.5)),
        ("hardshrink", F.hardshrink), ("softshrink", F.softshrink),
        ("thresholded_relu", lambda x: F.threshold(x, 0.5, 0.0)),
        ("squared_relu", lambda x: torch.square(torch.relu(x))),  # no one-call op: relu, then square
        ("isnan", torch.isnan), ("isinf", torch.isinf), ("copy", torch.clone),
    ]:
        unary(name, f)
    unary("cast_i32", lambda x: (x * 1000).to(torch.int32))
    unary("clamp", lambda x: torch.clamp(x, -0.5, 0.5))
    for name, f in [("log", torch.log), ("log2", torch.log2), ("log10", torch.log10), ("log1p", torch.log1p),
                    ("sqrt", torch.sqrt), ("rsqrt", torch.rsqrt), ("reciprocal", torch.reciprocal), ("acosh", torch.acosh)]:
        unary(name, f, P, "p")

    # ---- elementwise, two inputs ----
    op("add", E, XY, lambda t: [torch.add(t["x"], t["y"])])
    op("sub", E, XY, lambda t: [torch.sub(t["x"], t["y"])])
    op("mul", E, XY, lambda t: [torch.mul(t["x"], t["y"])])
    op("div", E, XP, lambda t: [torch.div(t["x"], t["p"])])
    op("maximum", E, XY, lambda t: [torch.maximum(t["x"], t["y"])])
    op("minimum", E, XY, lambda t: [torch.minimum(t["x"], t["y"])])
    op("pow", E, XYP, lambda t: [torch.pow(t["p"], t["y"])])
    op("atan2", E, XY, lambda t: [torch.atan2(t["x"], t["y"])])
    op("fmod", E, XP, lambda t: [torch.fmod(t["x"] * 8, t["p"])])
    op("remainder", E, XP, lambda t: [torch.remainder(t["x"] * 8, t["p"])])
    op("floor_div", E, XP, lambda t: [torch.floor_divide(t["x"] * 8, t["p"])])
    op("eq", E, X, lambda t: [torch.eq(torch.round(t["x"] * 4), torch.round(-t["x"] * 4))])
    for name, f in [("ne", torch.ne), ("lt", torch.lt), ("le", torch.le), ("gt", torch.gt), ("ge", torch.ge)]:
        op(name, E, XY, lambda t, f=f: [f(t["x"], t["y"])])
    for name, f in [("logical_and", torch.logical_and), ("logical_or", torch.logical_or), ("logical_xor", torch.logical_xor)]:
        op(name, E, BC, lambda t, f=f: [f(t["b"], t["c"])])
    op("logical_not", E, BC, lambda t: [torch.logical_not(t["b"])])
    op("where", E, XYBC, lambda t: [torch.where(t["b"], t["x"], t["y"])])
    op("axpy", E, XY, lambda t: [torch.add(t["y"], t["x"], alpha=2)])
    op("bias_add", E, lambda: {**X(), "bias": inp([2048], 103, 1)}, lambda t: [t["x"] + t["bias"]])
    # add_n of three: two adds (torch has no n-ary add)
    op("add_n", "3 x 2048x2048", lambda: {**XY(), "z": inp([2048, 2048], 104, 1)}, lambda t: [t["x"] + t["y"] + t["z"]])
    op("prelu", E, lambda: {**X(), "w": inp([2048], 105, 0.25)}, lambda t: [F.prelu(t["x"], t["w"])])
    IJ = lambda: {"i": ii([2048, 2048], 106, 1 << 20, torch.int32), "j": ii([2048, 2048], 107, 1 << 20, torch.int32)}
    IS = lambda: {"i": ii([2048, 2048], 106, 1 << 20, torch.int32), "j": ii([2048, 2048], 108, 11, torch.int32)}
    op("bitwise_and", E + " i32", IJ, lambda t: [torch.bitwise_and(t["i"], t["j"])])
    op("bitwise_or", E + " i32", IJ, lambda t: [torch.bitwise_or(t["i"], t["j"])])
    op("bitwise_xor", E + " i32", IJ, lambda t: [torch.bitwise_xor(t["i"], t["j"])])
    op("bitwise_not", E + " i32", IJ, lambda t: [torch.bitwise_not(t["i"])])
    op("shift_left", E + " i32", IS, lambda t: [torch.bitwise_left_shift(t["i"], t["j"])])
    op("shift_right", E + " i32", IS, lambda t: [torch.bitwise_right_shift(t["i"], t["j"])])

    # ---- reductions ----
    unary("sum", lambda x: x.sum(1))
    unary("sum_columns", lambda x: x.sum(0))
    unary("sum_all", lambda x: x.sum())
    unary("mean", lambda x: x.mean(1))
    op("prod", E, Q, lambda t: [t["q"].prod(1)])
    unary("max", lambda x: x.amax(1))
    unary("min", lambda x: x.amin(1))
    unary("sum_of_squares", lambda x: torch.linalg.vector_norm(x, 2, 1).square())  # no one-call op: norm, then square
    unary("var", lambda x: x.var(1))
    unary("std", lambda x: x.std(1))
    unary("norm", lambda x: torch.linalg.vector_norm(x, 2, 1))
    unary("norm_1", lambda x: torch.linalg.vector_norm(x, 1, 1))
    unary("logsumexp", lambda x: torch.logsumexp(x, 1))
    unary("normalize", lambda x: F.normalize(x, 2, 1))
    unary("argmax", lambda x: x.argmax(1))
    unary("argmin", lambda x: x.argmin(1))
    unary("cumsum", lambda x: torch.cumsum(x, 1))
    op("cumprod", E, Q, lambda t: [torch.cumprod(t["q"], 1)])
    op("any", E, BC, lambda t: [t["b"].any(1)])
    op("all", E, BC, lambda t: [t["b"].all(1)])
    unary("softmax", lambda x: torch.softmax(x, -1))
    unary("log_softmax", lambda x: torch.log_softmax(x, -1))
    unary("softmax_columns", lambda x: torch.softmax(x, 0))
    unary("sum_to_shape", lambda x: x.sum(0, keepdim=True))

    # ---- BLAS levels 1 and 2 ----
    Vv = lambda: {"v": inp([1 << 24], 110, 1)}
    op("asum", V, Vv, lambda t: [torch.linalg.vector_norm(t["v"], 1)])
    op("nrm2", V, Vv, lambda t: [torch.linalg.vector_norm(t["v"])])
    op("scal", V, Vv, lambda t: [torch.mul(t["v"], 2)])
    AV = lambda: {"a": inp([4096, 4096], 111, 1), "v": inp([4096], 112, 1)}
    op("matvec", "4096x4096", AV, lambda t: [torch.mv(t["a"], t["v"])])
    op("gemv_trans", "4096x4096", AV, lambda t: [torch.mv(t["a"].t(), t["v"])])
    op("ger", "4096x4096", lambda: {**AV(), "u": inp([4096], 112, 1), "w": inp([4096], 113, 1)},
       lambda t: [torch.addr(t["a"], t["u"], t["w"], alpha=0.5)])
    op("gemm_strided_batched", "64 x 256x256x256", lambda: {"a": inp([64, 256, 256], 114, 1), "b": inp([64, 256, 256], 115, 1)},
       lambda t: [torch.bmm(t["a"], t["b"])])

    # ---- movement ----
    unary("transpose", lambda x: x.t().contiguous())
    op("permute", "32x64x32x64", lambda: {"x": inp([32, 64, 32, 64], 116, 1)}, lambda t: [t["x"].permute(0, 2, 1, 3).contiguous()])
    op("concat", "2 x 2048x2048", XY, lambda t: [torch.cat([t["x"], t["y"]], 1)])
    op("stack", "2 x 2048x2048", XY, lambda t: [torch.stack([t["x"], t["y"]], 0)])
    unary("flip", lambda x: torch.flip(x, [1]))
    unary("roll", lambda x: torch.roll(x, 3, 1))
    unary("pad", lambda x: F.pad(x, (1, 1, 1, 1)))
    # reflect pads the last two axes only from 3-d on: a leading axis of 1 (a view) in front
    unary("pad_reflect", lambda x: F.pad(x[None], (2, 2, 2, 2), mode="reflect")[0])
    op("repeat", "1024x1024 x (2, 2)", lambda: {"x": inp([1024, 1024], 117, 1)}, lambda t: [t["x"].repeat(2, 2)])
    unary("tril", torch.tril)
    unary("triu", torch.triu)
    op("gather", E, lambda: {**X(), "i": ii([2048, 2048], 118, 2048)}, lambda t: [torch.gather(t["x"], 1, t["i"])])
    op("index_select", "2048x2048, 1024 rows", lambda: {**X(), "i": ii([1024], 119, 2048)},
       lambda t: [torch.index_select(t["x"], 0, t["i"])])
    unary("diagonal", lambda x: torch.diagonal(x).contiguous())
    op("depth_to_space", "8x256x64x64, block 2", lambda: {"x": inp([8, 256, 64, 64], 120, 1)}, lambda t: [F.pixel_shuffle(t["x"], 2)])
    op("space_to_depth", "8x64x128x128, block 2", lambda: {"x": inp([8, 64, 128, 128], 121, 1)},
       lambda t: [F.pixel_unshuffle(t["x"], 2)])

    # ---- indexing ----
    op("embedding", "50000x256, 16384 ids", lambda: {"w": inp([50000, 256], 122, 1), "i": ii([16384], 123, 50000)},
       lambda t: [F.embedding(t["i"], t["w"])])
    op("one_hot", "65536 ids, 1000 classes", lambda: {"i": ii([65536], 124, 1000)}, lambda t: [F.one_hot(t["i"], 1000)])
    op("scatter", E, lambda: {**XY(), "i": permutation_rows(dev, 2048, 2048)}, lambda t: [torch.scatter(t["x"], 1, t["i"], t["y"])])
    op("scatter_reduce_sum", E, lambda: {**XY(), "i": ii([2048, 2048], 118, 2048)},
       lambda t: [torch.scatter_reduce(t["x"], 1, t["i"], t["y"], "sum")])
    op("index_put_accumulate", "4M + 1M values",
       lambda: {"x": inp([1 << 22], 125, 1), "i": ii([1 << 20], 126, 1 << 22), "v": inp([1 << 20], 127, 1)},
       lambda t: [t["x"].index_put((t["i"],), t["v"], accumulate=True)])
    op("masked_select", E, XBC, lambda t: [torch.masked_select(t["x"], t["b"])])
    op("masked_scatter", E, XYBC, lambda t: [t["x"].masked_scatter(t["b"], t["y"])])
    op("nonzero", E, BC, lambda t: [torch.nonzero(t["b"])])
    op("unique", "1M in [0, 4096)", lambda: {"i": ii([1 << 20], 128, 4096)}, lambda t: [torch.unique(t["i"], sorted=True)])
    op("arange", V, lambda: {}, lambda t: [torch.arange(0, 1 << 24, dtype=torch.float32, device=dev)])
    unary("full_like", lambda x: torch.full_like(x, 3))
    op("slice_scatter", E, lambda: {**X(), "s": inp([2048, 1024], 129, 1)},
       lambda t: [torch.slice_scatter(t["x"], t["s"], 1, 0, 2048, 2)])
    op("select_scatter", E, lambda: {**X(), "s": inp([2048], 130, 1)}, lambda t: [torch.select_scatter(t["x"], t["s"], 0, 5)])
    op("diagonal_scatter", E, lambda: {**X(), "s": inp([2048], 130, 1)}, lambda t: [torch.diagonal_scatter(t["x"], t["s"])])

    # ---- sort and search ----
    unary("sort", lambda x: torch.sort(x, -1).values)
    op("sort_flat", "1M", lambda: {"x": inp([1 << 20], 131, 1)}, lambda t: [torch.sort(t["x"]).values])
    unary("argsort", lambda x: torch.argsort(x, -1))
    op("searchsorted", "65536 sorted, 1M values", lambda: {"s": torch.sort(inp([65536], 132, 1)).values, "v": inp([1 << 20], 133, 1)},
       lambda t: [torch.searchsorted(t["s"], t["v"])])
    op("bucketize", "1M values, 1024 boundaries", lambda: {"s": torch.sort(inp([1024], 134, 1)).values, "v": inp([1 << 20], 133, 1)},
       lambda t: [torch.bucketize(t["v"], t["s"])])
    SEG = lambda: {"d": inp([1 << 22], 135, 1), "i": ii([1 << 22], 136, 1024)}
    # index_add_ into zeros: torch's scatter-add by segment (a fill and a scatter)
    op("unsorted_segment_sum", "4M into 1024", SEG,
       lambda t: [torch.zeros(1024, device=dev).index_add_(0, t["i"], t["d"])])
    op("unsorted_segment_max", "4M into 1024", SEG,
       lambda t: [torch.zeros(1024, device=dev).scatter_reduce_(0, t["i"], t["d"], "amax", include_self=False)])
    op("segment_sum", "4M into 1024 sorted", lambda: {"d": inp([1 << 22], 135, 1), "i": torch.sort(ii([1 << 22], 136, 1024)).values},
       lambda t: [torch.zeros(1024, device=dev).index_add_(0, t["i"], t["d"])])

    # ---- normalization and losses ----
    LN = lambda: {"x": inp([8192, 1024], 137, 1), "w": inp([1024], 138, 1), "b": inp([1024], 139, 1)}
    op("layer_norm", "8192x1024", LN, lambda t: [F.layer_norm(t["x"], [1024], t["w"], t["b"])])
    op("rms_norm", "8192x1024", LN, lambda t: [F.rms_norm(t["x"], [1024], t["w"], 1e-6)])
    GN = lambda: {"x": inp([32, 64, 32, 32], 140, 1), "w": inp([64], 141, 1), "b": inp([64], 142, 1)}
    op("group_norm", "32x64x32x32, 8 groups", GN, lambda t: [F.group_norm(t["x"], 8, t["w"], t["b"])])
    op("instance_norm", "32x64x32x32", GN, lambda t: [F.instance_norm(t["x"])])
    op("batch_norm", "32x64x32x32, training", GN,
       lambda t: [F.batch_norm(t["x"], torch.zeros(64, device=dev), torch.ones(64, device=dev), t["w"], t["b"], training=True)])
    op("mse_loss", E, XY, lambda t: [F.mse_loss(t["x"], t["y"])])
    op("huber_loss", E, XY, lambda t: [F.huber_loss(t["x"], t["y"], delta=0.5)])
    op("smooth_l1_loss", E, XY, lambda t: [F.smooth_l1_loss(t["x"], t["y"], beta=0.5)])
    op("bce_with_logits", E, lambda: {"x": inp([2048, 2048], 100, 1), "t": torch.sigmoid(inp([2048, 2048], 102, 1))},
       lambda t: [F.binary_cross_entropy_with_logits(t["x"], t["t"])])
    op("kl_div", "8192x1000",
       lambda: {"a": torch.log_softmax(inp([8192, 1000], 143, 1), 1), "t": torch.softmax(inp([8192, 1000], 144, 1), 1)},
       lambda t: [F.kl_div(t["a"], t["t"], reduction="mean")])
    CE = lambda: {"l": inp([8192, 1000], 143, 4), "y": ii([8192], 145, 1000)}
    op("cross_entropy", "8192x1000", CE, lambda t: [F.cross_entropy(t["l"], t["y"])])
    op("nll_loss", "8192x1000", lambda: {"l": torch.log_softmax(inp([8192, 1000], 143, 4), 1), "y": ii([8192], 145, 1000)},
       lambda t: [F.nll_loss(t["l"], t["y"])])
    # no one-call op: argmax, compare, mean
    op("accuracy", "8192x1000", CE, lambda t: [(t["l"].argmax(1) == t["y"]).float().mean()])

    # ---- layers ----
    QKV = lambda: {"q": inp([8, 8, 1024, 64], 146, 1), "k": inp([8, 8, 1024, 64], 147, 1), "v": inp([8, 8, 1024, 64], 148, 1)}
    op("attention", "8x8x1024x64", QKV, lambda t: [F.scaled_dot_product_attention(t["q"], t["k"], t["v"])])
    op("attention_causal", "8x8x1024x64", QKV, lambda t: [F.scaled_dot_product_attention(t["q"], t["k"], t["v"], is_causal=True)])

    def cell(gates):
        return lambda: {"x": inp([256, 512], 149, 1), "h": inp([256, 512], 150, 1), "c": inp([256, 512], 151, 1),
                        "wi": inp([gates * 512, 512], 152, 1 / 32), "wh": inp([gates * 512, 512], 153, 1 / 32),
                        "bi": inp([gates * 512], 154, 1), "bh": inp([gates * 512], 155, 1)}
    op("lstm_cell", "256x512", cell(4),
       lambda t: list(torch.lstm_cell(t["x"], (t["h"], t["c"]), t["wi"], t["wh"], t["bi"], t["bh"])))
    op("gru_cell", "256x512", cell(3), lambda t: [torch.gru_cell(t["x"], t["h"], t["wi"], t["wh"], t["bi"], t["bh"])])
    op("rnn_cell", "256x512", cell(1), lambda t: [torch.rnn_tanh_cell(t["x"], t["h"], t["wi"], t["wh"], t["bi"], t["bh"])])
    C56 = lambda: {"x": inp([16, 64, 56, 56], 156, 1)}
    op("conv2d", "16x64x56x56, 64 3x3", lambda: {**C56(), "w": inp([64, 64, 3, 3], 157, 1 / 16), "b": inp([64], 158, 1)},
       lambda t: [F.conv2d(t["x"], t["w"], t["b"], 1, 1)])
    op("conv2d_stride2", "16x64x56x56, 128 3x3 /2", lambda: {**C56(), "w": inp([128, 64, 3, 3], 159, 1 / 16)},
       lambda t: [F.conv2d(t["x"], t["w"], None, 2, 1)])
    op("conv2d_depthwise", "16x64x56x56, 3x3", lambda: {**C56(), "w": inp([64, 1, 3, 3], 160, 1 / 4)},
       lambda t: [F.conv2d(t["x"], t["w"], None, 1, 1, 1, 64)])
    op("conv1d", "16x128x1024, 128 k3", lambda: {"x": inp([16, 128, 1024], 161, 1), "w": inp([128, 128, 3], 162, 1 / 16)},
       lambda t: [F.conv1d(t["x"], t["w"], None, 1, 1)])
    op("conv_transpose2d", "16x64x28x28, 32 4x4 /2", lambda: {"x": inp([16, 64, 28, 28], 163, 1), "w": inp([64, 32, 4, 4], 164, 1 / 16)},
       lambda t: [F.conv_transpose2d(t["x"], t["w"], None, 2, 1)])
    op("conv_transpose1d", "16x128x512, 64 k4 /2", lambda: {"x": inp([16, 128, 512], 165, 1), "w": inp([128, 64, 4], 166, 1 / 16)},
       lambda t: [F.conv_transpose1d(t["x"], t["w"], None, 2, 1)])
    C112 = lambda: {"x": inp([16, 64, 112, 112], 167, 1)}
    op("max_pool2d", "16x64x112x112, 2x2", C112, lambda t: [F.max_pool2d(t["x"], 2)])
    op("max_pool2d_3x3", "16x64x112x112, 3x3 /2", C112, lambda t: [F.max_pool2d(t["x"], 3, 2, 1)])
    op("max_pool2d_with_indices", "16x64x112x112, 2x2", C112, lambda t: list(F.max_pool2d(t["x"], 2, return_indices=True)))
    op("avg_pool2d", "16x64x112x112, 2x2", C112, lambda t: [F.avg_pool2d(t["x"], 2)])
    op("adaptive_avg_pool2d", "16x64x56x56 to 7x7", C56, lambda t: [F.adaptive_avg_pool2d(t["x"], 7)])
    op("global_avg_pool2d", "16x64x56x56", C56, lambda t: [t["x"].mean((2, 3), keepdim=True)])
    op("global_max_pool2d", "16x64x56x56", C56, lambda t: [t["x"].amax((2, 3), keepdim=True)])
    op("upsample_nearest2d", "16x64x56x56 to 112", C56, lambda t: [F.interpolate(t["x"], size=(112, 112), mode="nearest")])
    op("upsample_bilinear2d", "16x64x56x56 to 112", C56,
       lambda t: [F.interpolate(t["x"], size=(112, 112), mode="bilinear", align_corners=False)])
    op("einsum", "bij,bjk->bik 32x256", lambda: {"a": inp([32, 256, 256], 168, 1), "b": inp([32, 256, 256], 169, 1)},
       lambda t: [torch.einsum("bij,bjk->bik", t["a"], t["b"])])
    # cdist, squared: torch has no squared form
    op("pairwise_squared_distances", "4096x128, 4096x128", lambda: {"a": inp([4096, 128], 170, 1), "b": inp([4096, 128], 171, 1)},
       lambda t: [torch.cdist(t["a"], t["b"]).square()])

    # ---- optimizers: PyTorch's single-tensor formulas, out of place (the inputs stay the state before the step) ----
    OPT = lambda: {"p": inp([1 << 22], 172, 1), "g": inp([1 << 22], 173, 1), "m": inp([1 << 22], 174, 1),
                   "v": inp([1 << 22], 175, 1).square()}

    def sgd(t):
        buf = torch.add(t["g"], t["m"], alpha=0.9)
        return [torch.add(t["p"], buf, alpha=-0.01), buf]

    def adam(t, decay):
        lr, b1, b2, eps, step = 0.001, 0.9, 0.999, 1e-8, 3
        p = t["p"] * (1 - lr * decay) if decay else t["p"]
        m = torch.lerp(t["m"], t["g"], 1 - b1)
        v = torch.addcmul(t["v"] * b2, t["g"], t["g"], value=1 - b2)
        denom = (v.sqrt() / math.sqrt(1 - b2 ** step)).add_(eps)
        return [torch.addcdiv(p, m, denom, value=-lr / (1 - b1 ** step)), m, v]
    op("sgd_momentum", "4M", OPT, sgd)
    op("adam", "4M", OPT, lambda t: adam(t, 0))
    op("adamw", "4M", OPT, lambda t: adam(t, 0.01))

    def clip(t):  # what clip_grad_norm_ does to its parameters' .grad: foreach norms, then one foreach scale
        norms = torch._foreach_norm(t["g"])
        total = torch.linalg.vector_norm(torch.stack(norms))
        return list(torch._foreach_mul(t["g"], torch.clamp(1.0 / (total + 1e-6), max=1.0)))
    op("clip_grad_norm", "4 x 1M", lambda: {"g": [inp([1 << 20], 176 + i, 1) for i in range(4)]}, clip)

    # ---- random (different generators: the sums agree only statistically) ----
    N = lambda: {}
    op("uniform", E, N, lambda t: [torch.rand(2048, 2048, device=dev)])
    op("normal", E, N, lambda t: [torch.randn(2048, 2048, device=dev)])
    op("bernoulli", E, N, lambda t: [torch.empty(2048, 2048, dtype=torch.bool, device=dev).bernoulli_(0.5)])
    op("randperm", "1M", N, lambda t: [torch.randperm(1 << 20, device=dev)])
    unary("dropout", lambda x: F.dropout(x, 0.5, training=True))
    op("xavier_uniform", "4096x1024", N, lambda t: [torch.nn.init.xavier_uniform_(torch.empty(4096, 1024, device=dev))])
    op("kaiming_normal", "4096x1024", N,
       lambda t: [torch.nn.init.kaiming_normal_(torch.empty(4096, 1024, device=dev), nonlinearity="relu")])

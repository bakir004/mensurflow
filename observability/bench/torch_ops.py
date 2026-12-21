"""Each mensurflow op the Benchmarks page compares, as PyTorch: the same input shapes as observe.cpp's
op table builds for a size, and the torch call that does the same work. f32 throughout.

    OPS["matmul"](size, device) -> (fn, inputs)   # fn() runs the op once on the prepared inputs

Inputs are made on the device before anything is timed. Values are in [0.1, 1.1), like observe's,
so log, sqrt and division stay finite.
"""

import torch
import torch.nn.functional as F


def rnd(shape, device, seed):
    g = torch.Generator().manual_seed(seed)
    return (torch.rand(shape, generator=g) + 0.1).to(device)


def idx(shape, limit, device, seed=7):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, limit, shape, generator=g).to(device)


def rows_of_256(n):
    return (max(1, n // 256), 256)


def classes_1000(n):
    return (max(1, n // 1000), 1000)


def unary(f):
    def make(n, d):
        x = rnd((n,), d, 1)
        return (lambda: f(x)), [x]
    return make


def binary(f):
    def make(n, d):
        a, b = rnd((n,), d, 1), rnd((n,), d, 2)
        return (lambda: f(a, b)), [a, b]
    return make


def axis(f):
    def make(n, d):
        x = rnd(rows_of_256(n), d, 1)
        return (lambda: f(x)), [x]
    return make


def square_matrices(count, f):
    def make(m, d):
        xs = [rnd((m, m), d, i + 1) for i in range(count)]
        return (lambda: f(*xs)), xs
    return make


def matvec(m, d):
    a, x = rnd((m, m), d, 1), rnd((m,), d, 2)
    return (lambda: torch.mv(a, x)), [a, x]


def gemv(m, d):
    a, x, y = rnd((m, m), d, 1), rnd((m,), d, 2), rnd((m,), d, 3)
    return (lambda: torch.addmv(y, a, x, beta=0.5, alpha=1.5)), [a, x, y]


def ger(m, d):
    x, y, a = rnd((m,), d, 1), rnd((m,), d, 2), rnd((m, m), d, 3)
    return (lambda: torch.addr(a, x, y, alpha=1.5)), [x, y, a]


def gemm(m, d):
    a, b, c = rnd((m, m), d, 1), rnd((m, m), d, 2), rnd((m, m), d, 3)
    return (lambda: torch.addmm(c, a, b.t(), beta=0.5, alpha=1.5)), [a, b, c]


def batched(m, d):
    a, b = rnd((16, m, m), d, 1), rnd((16, m, m), d, 2)
    return (lambda: torch.bmm(a, b)), [a, b]


def bias_add(n, d):
    x, bias = rnd(rows_of_256(n), d, 1), rnd((256,), d, 2)
    return (lambda: x + bias), [x, bias]


def where(n, d):
    x, y = rnd((n,), d, 1), rnd((n,), d, 2)
    cond = x > y
    return (lambda: torch.where(cond, x, y)), [cond, x, y]


def concat(n, d):
    a, b = rnd(rows_of_256(n // 2), d, 1), rnd(rows_of_256(n // 2), d, 2)
    return (lambda: torch.cat([a, b], 0)), [a, b]


def pad(n, d):
    x = rnd(rows_of_256(n), d, 1)
    return (lambda: F.pad(x, (1, 1, 1, 1))), [x]


def gather(n, d):
    shape = rows_of_256(n)
    x, i = rnd(shape, d, 1), idx(shape, 256, d)
    return (lambda: torch.gather(x, 1, i)), [x, i]


def index_select(n, d):
    shape = rows_of_256(n)
    x, i = rnd(shape, d, 1), idx((shape[0],), shape[0], d)
    return (lambda: torch.index_select(x, 0, i)), [x, i]


def one_hot(n, d):
    i = idx((max(1, n // 16),), 16, d)
    return (lambda: F.one_hot(i, 16).float()), [i]


def embedding(n, d):
    w, i = rnd((1024, 64), d, 1), idx((max(1, n // 64),), 1024, d)
    return (lambda: F.embedding(i, w)), [w, i]


def softmax_like(f):
    def make(n, d):
        x = rnd(classes_1000(n), d, 1)
        return (lambda: f(x)), [x]
    return make


def cross_entropy(n, d):
    shape = classes_1000(n)
    x, labels = rnd(shape, d, 1), idx((shape[0],), shape[1], d)
    return (lambda: F.cross_entropy(x, labels)), [x, labels]


def loss(f):
    def make(n, d):
        x, t = rnd((n,), d, 1), rnd((n,), d, 2)
        return (lambda: f(x, t)), [x, t]
    return make


def attention(length, d):
    q, k, v = (rnd((1, 8, length, 64), d, i) for i in (1, 2, 3))
    return (lambda: F.scaled_dot_product_attention(q, k, v, is_causal=True)), [q, k, v]


def generator(f):
    def make(n, d):
        return (lambda: f(n, d)), []
    return make


OPS = {
    "dot": lambda n, d: (lambda a, b: ((lambda: torch.dot(a, b)), [a, b]))(rnd((n,), d, 1), rnd((n,), d, 2)),
    "scal": unary(lambda x: x * 1.5),
    "asum": unary(lambda x: x.abs().sum()),
    "nrm2": unary(lambda x: torch.linalg.vector_norm(x)),
    "copy": unary(lambda x: x.clone()),
    "matvec": matvec,
    "gemv": gemv,
    "ger": ger,
    "matmul": square_matrices(2, torch.mm),
    "gemm": gemm,
    "gemm_strided_batched": batched,
    "add": binary(torch.add),
    "sub": binary(torch.sub),
    "mul": binary(torch.mul),
    "div": binary(torch.div),
    "pow": binary(torch.pow),
    "minimum": binary(torch.minimum),
    "maximum": binary(torch.maximum),
    "eq": binary(torch.eq),
    "ne": binary(torch.ne),
    "lt": binary(torch.lt),
    "le": binary(torch.le),
    "gt": binary(torch.gt),
    "ge": binary(torch.ge),
    "axpy": binary(lambda x, y: torch.add(y, x, alpha=1.5)),
    "bias_add": bias_add,
    "where": where,
    "clamp": unary(lambda x: torch.clamp(x, 0.3, 0.7)),
    "cast": unary(lambda x: x.to(torch.int32)),
    "neg": unary(torch.neg),
    "abs": unary(torch.abs),
    "square": unary(torch.square),
    "sqrt": unary(torch.sqrt),
    "rsqrt": unary(torch.rsqrt),
    "reciprocal": unary(torch.reciprocal),
    "exp": unary(torch.exp),
    "log": unary(torch.log),
    "sin": unary(torch.sin),
    "cos": unary(torch.cos),
    "tanh": unary(torch.tanh),
    "sigmoid": unary(torch.sigmoid),
    "relu": unary(torch.relu),
    "silu": unary(F.silu),
    "leaky_relu": unary(lambda x: F.leaky_relu(x, 0.01)),
    "gelu": unary(F.gelu),
    "elu": unary(F.elu),
    "softplus": unary(F.softplus),
    "sum": unary(torch.sum),
    "mean": unary(torch.mean),
    "max": unary(torch.max),
    "min": unary(torch.min),
    "prod": unary(torch.prod),
    "sum(axis)": axis(lambda x: x.sum(1)),
    "mean(axis)": axis(lambda x: x.mean(1)),
    "max(axis)": axis(lambda x: x.amax(1)),
    "min(axis)": axis(lambda x: x.amin(1)),
    "prod(axis)": axis(lambda x: x.prod(1)),
    "argmax": axis(lambda x: x.argmax(-1)),
    "concat": concat,
    "pad": pad,
    "gather": gather,
    "index_select": index_select,
    "one_hot": one_hot,
    "embedding": embedding,
    "uniform": generator(lambda n, d: torch.rand(n, device=d)),
    "normal": generator(lambda n, d: torch.randn(n, device=d)),
    "bernoulli": generator(lambda n, d: torch.bernoulli(torch.full((n,), 0.5, device=d))),
    "dropout": unary(lambda x: F.dropout(x, 0.5, training=True)),
    "softmax": softmax_like(lambda x: torch.softmax(x, -1)),
    "log_softmax": softmax_like(lambda x: torch.log_softmax(x, -1)),
    "cross_entropy": cross_entropy,
    "mse_loss": loss(F.mse_loss),
    "binary_cross_entropy_with_logits": loss(F.binary_cross_entropy_with_logits),
    "attention": attention,
}

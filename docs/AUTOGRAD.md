# Autograd

Reverse-mode automatic differentiation for every device. The public API is
[`include/mensurflow/autograd.hpp`](../include/mensurflow/autograd.hpp); the code is `src/autograd/`
(about 1,000 lines).

```cpp
Var w = mf::param(mf::to(mf::xavier_uniform({784, 128}), mf::gpu(0)));
Var x = mf::constant(images_on_gpu);
Var loss = mf::cross_entropy(mf::relu(mf::matmul(x, w)), labels_on_gpu);
mf::zero_grad({w});
mf::backward(loss);          // grad(w) is on gpu(0)
mf::sgd_step({w}, 0.1f);     // the update too; or adam_step({w}, adam_state)
```

## How it works

- **A `Var` points to a `Node`:** a plain struct with:
  - the value (a `Tensor`);
  - the gradient added up so far;
  - the op that made it, a `GradOp` enum;
  - its inputs;
  - what its backward reads: masks, indices, the op's arguments.

  `param()` and `constant()` make leaves. Every op on Vars computes its value with the ordinary Tensor op. It
  records a node only when grad mode is on and an input needs a gradient, so inference under `NoGrad` (or on
  constants only) costs nothing extra.
- **`backward(loss)`:**
  1. Sorts the nodes reachable from the loss so that each comes before its inputs. This is an iterative
     depth-first search, so long chains don't overflow the stack.
  2. Seeds the loss's gradient with 1.
  3. Walks the nodes in that order. At each one, `input_grads()` turns the node's finished gradient into one
     gradient per input, and those are added into the inputs' grads.
  4. Frees each node's records after its step. Only the values stay, as with PyTorch's default
     `retain_graph=False`.
- **One `switch`, no virtual calls:** `input_grads()` dispatches on `GradOp`, as the code style asks, with
  one file per group:

  | File | Ops |
  |---|---|
  | `elementwise.cpp` | 26 ops |
  | `shapes.cpp` | reductions, views, indexing |
  | `nn.cpp` | BLAS, norms, softmax, attention |
  | `conv.cpp` | conv and pools |
  | `losses.cpp` | losses |

  Grep `GradOp::conv2d` and you find both the forward record and its formula.
- **Every backward formula is made of ordinary ops.** So gradients are computed on the device the forward ran
  on and never move, and each formula gets each backend's kernels (cuBLAS, MPS, our Vulkan and CPU ones) for
  free:
  - `matmul`: two gemms with transpose flags;
  - `relu`: a `where`;
  - a broadcast input: `sum_to_shape`;
  - `embedding`: an accumulating `index_put`;
  - `max_pool2d`: a `scatter_reduce` at the saved indices;
  - `conv2d`'s input gradient: a `conv_transpose2d`;
  - `conv2d`'s weight gradient: the patches of x times g, as one gemm;
  - `avg_pool2d`: a `conv_transpose2d` by a constant kernel.

  No op needed a new kernel.
- **Constants are made on the gradient's device** (`constant_like`, `full_on`), because ops take no host
  tensors.

## What is differentiable

| Group | Ops |
|---|---|
| Elementwise | `add sub mul div maximum` (broadcasting), scalar `add mul pow`, `neg exp log sqrt rsqrt square abs sin cos tanh sigmoid relu leaky_relu gelu` (exact and tanh) `silu softplus clamp`, and the `+ - * /` operators |
| Reductions | `sum mean max logsumexp` over any axes, with `keepdim` |
| Shapes | `reshape flatten unsqueeze squeeze transpose permute broadcast_to slice select concat stack gather embedding` |
| BLAS | `matmul`:<br>• 2-d, batched 3-d (and more, same batch axes);<br>• `[..., m, k]·[k, n]`;<br>• 1-d sides.<br>`gemm` (all flags, alpha, beta, C), `linear` |
| NN | `softmax log_softmax layer_norm rms_norm dropout`, `attention` (causal, any scale), `conv2d` (stride, padding, dilation; groups 1), `max_pool2d avg_pool2d` |
| Losses | `mse_loss bce_with_logits cross_entropy` (label smoothing) `nll_loss`, with every `Reduction` |
| Optimizers | `sgd_step`, `adam_step` (Adam and AdamW), on the Tensor `sgd`/`adam`/`adamw` |

**Not yet:**
- `conv2d` with groups;
- `avg_pool2d` without padding counted;
- matmul with broadcast batch axes;
- the recurrent cells (they can be written with the ops above);
- higher-order gradients.

## Tests

`tests/autograd_test.cpp` has 51 cases covering every op above, plus shared inputs and a whole MLP:
- **CPU:** the gradient of `sum(f(params) · r)` (r a fixed random tensor) against central finite differences.
- **GPU:** the same gradients computed on every GPU (Metal and Vulkan here) against the CPU's, within 1e-3.
- **API semantics:**
  - gradients add up until `zero_grad`;
  - a second `backward` over freed records throws;
  - `NoGrad` records nothing;
  - constants get no gradient;
  - SGD and Adam converge.

`client/mlp_train.cpp` trains a classifier for 60 SGD steps, and `mlp_train.py` does the same in PyTorch with
the same inputs. `uv run client/compare.py mlp_train --device cpu` (and `metal:0`) agree:
- the loss curve to 7 digits (2.1134 → 0.3105);
- the first step's gradient total;
- the final weights.

Vulkan matches our CPU to the same digits.

## Benchmarks: one training step against PyTorch

`client/train_bench.cpp` and `train_bench.py` time the same three models in the same way. Each number is the
median over 10 runs, after 3 warm-up runs, synchronized after each run.
- **Step:** `zero_grad`, forward, backward, SGD update.
- **Forward:** the loss under `NoGrad` / `torch.no_grad`.

Machine: M3 Pro, PyTorch 2.16.0 on CPU and MPS. Every implementation ends at the same loss (2.30487, 2.2994,
0.709527).

- **mlp:** batch 256, 784 → 1024 → 1024 → 10, relu, cross-entropy.
- **cnn:** [64, 3, 32, 32], then:
  - conv 3×3 → 32, relu, max pool 2;
  - conv 3×3 → 64, relu, max pool 2;
  - linear → 10.
- **transformer:** one pre-norm block on [16, 128, 256]: 4-head causal attention and a 1024-wide gelu MLP,
  with residuals and an mse loss.

| Model | Device | Forward (ms) | Step (ms) | PyTorch forward | PyTorch step | Step vs PyTorch |
|---|---|---|---|---|---|---|
| mlp | CPU | 1.03 | 4.39 | 0.84 | 2.45 | 0.56× |
| mlp | Metal | 2.16 | 2.93 | 0.93 (MPS) | 1.62 (MPS) | 0.55× |
| mlp | Vulkan | 2.05 | 2.72 | 0.93 (MPS) | 1.62 (MPS) | 0.59× |
| cnn | CPU | 15.0 | 37.0 | 3.16 | 7.53 | 0.20× |
| cnn | Metal | 2.56 | 7.68 | 1.08 (MPS) | 2.38 (MPS) | 0.31× |
| cnn | Vulkan | 2.82 | 17.4 | 1.08 (MPS) | 2.38 (MPS) | 0.14× |
| transformer | CPU | 10.9 | 29.7 | 4.38 | 16.2 | 0.55× |
| transformer | Metal | 3.21 | 10.1 | 2.52 (MPS) | 5.03 (MPS) | 0.50× |
| transformer | Vulkan | 3.17 | 12.8 | 2.52 (MPS) | 5.03 (MPS) | 0.39× |

Above 1× would mean we're faster.

**What the numbers say:**
- **Autograd itself costs little.** A backward should cost about twice the forward. On Metal the step is
  1.4–3.2× the forward pass; PyTorch's is 1.7–2.2×. The gap to PyTorch is mostly in the forward kernels the
  backward reuses:
  - **mlp:** the 256×784×1024 gemm alone takes 0.55–0.8 ms on Metal through our MPS path (0.55 ms without a
    bias and transpose), about as long as PyTorch's whole forward pass. So speeding up the MPS gemm path (the
    bias add, the transposed B) would speed up both the forward and the backward.
  - **cnn:** the forward conv is ours, not MPS's (`docs/OPS_BENCHMARKS.md`: dense conv is 0.28× PyTorch). The
    backward adds `conv_transpose2d` (0.17× in the same report).
  - **transformer:** the causal attention writes the whole score matrix, where PyTorch uses a fused kernel.
    The backward does the same, twice.
- **One change made here:** the conv2d weight gradient began as a conv2d with g as a 32×32 filter. On our
  direct conv kernel that took 20 ms for the first layer. It is now the patches of x (one strided view, one
  copy) times g as a single gemm: 1 ms. The CNN step on Metal went from 32.4 to 7.7 ms, and on Vulkan from
  32.4 to 17.4 ms.
- **The CPU is not a target** (the CPU kernels are OpenMP loops, not tuned); its numbers are here for
  completeness.

**Next, for training speed,** in order of gain:
1. the MPS gemm path with bias and transposes (every linear layer, forward and backward);
2. a simdgroup-matrix conv and `conv_transpose2d` on Metal;
3. a fused attention with its own backward;
4. fusing the elementwise chains of the backward formulas (gelu's slope is 12 elementwise ops; the graph
   layer planned in `FINAL_PLAN.md` would fuse them).

Rerun with, one process per case:

```sh
./build/client/train_bench --device metal:0 --runs 10 --only cnn
uv run client/train_bench.py --device metal --runs 10 --only cnn
```

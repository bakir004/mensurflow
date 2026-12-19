# Where We Can Do Better Than PyTorch and TensorFlow

We won't beat the big frameworks on their home turf:

- peak speed on NVIDIA GPUs (cuBLAS, cuDNN, FlashAttention);
- breadth of operations (~87 here versus thousands);
- multi-GPU training;
- their ecosystem.

There are, however, specific areas where a small library can genuinely be better.

## 1. Portability: one binary, any GPU

- **The big frameworks follow vendors.** PyTorch's GPU support is CUDA (NVIDIA), ROCm (some AMD cards, mostly Linux) and MPS (Apple). Its Vulkan backend has stayed limited to mobile inference experiments.
- **Our Vulkan backend runs everywhere:** AMD, Intel, NVIDIA, Apple via MoltenVK, and Android GPUs (Qualcomm, ARM Mali).
- **No vendor SDK is needed at run time**, because Vulkan is loaded dynamically.
- **Precedent:** llama.cpp's Vulkan backend is one of the main ways people run LLMs on AMD and Intel consumer GPUs, where PyTorch support is weak.

## 2. Low per-op overhead

- **PyTorch eager:** about 5–20 µs of CPU time per op (Python, the dispatcher, autograd bookkeeping) before the GPU does anything.
- **Here:** recording a matmul takes about 1–6 µs (visible in our traces), and submits are batched.
- **When it matters:** this overhead dominates for small models, batch-size-1 inference, reinforcement learning, and chains of many tiny ops.

## 3. Using unified memory properly

- On Apple silicon and integrated GPUs, the CPU and the GPU share RAM.
- PyTorch's MPS backend still treats them as separate devices and **copies** data when a tensor moves.
- Here, `to(gpu)` on unified memory could be **zero-copy**, with the GPU using the same pages. Moving a 1 GB dataset to the GPU would then cost nothing.

## 4. Explaining performance, not just measuring it

- PyTorch's profiler shows *what* ran and how long it took.
- Our trace shows *why*, for example:
  - "staging copy into batch 3";
  - "waited for batch 2, which still uses this buffer";
  - "reused from the pool";
  - GPU timestamps next to the CPU's wait.
- That's rare, and valuable for teaching, debugging and research. It's arguably the project's strongest differentiator.

## 5. No hidden data movement: a strict mode

- **The problem:** implicit CPU↔GPU transfers are a classic performance bug. Here they come from `Execution::Auto` running on the CPU, or from `contiguous()` round trips. In PyTorch they come from accidental `.item()` calls and implicit syncs.
- **What exists today:** PyTorch only offers a warning mode for syncs.
- **What we can offer:** a strict mode that **throws** on any implicit transfer, guaranteeing that code stays on the GPU.

## 6. Tuning on the user's own GPU

- On NVIDIA, frameworks call libraries tuned by NVIDIA engineers.
- On AMD, Intel and mobile through Vulkan, **no such tuned library exists**, so a fixed kernel is a guess.
- Our auto-tuner, run on the user's actual device, picks tile sizes that fit *that* GPU. Where vendor libraries are missing, that's a real edge.

## 7. Explicit synchronization

- In CUDA, stream order hides barriers, so CUDA-first frameworks never optimize them.
- Vulkan exposes barriers, which makes two optimizations possible here:
  - **barrier elision:** skip barriers between independent commands;
  - **a dedicated transfer queue:** uploads overlap computation.
- The gain is modest, but CUDA-first designs don't express these at all.

## Making the claims measurable

"Better" only counts with numbers:

| Claim | How to show it |
|---|---|
| Lower per-op overhead than PyTorch | Per-op CPU time for small ops, this library vs PyTorch MPS on the same Mac |
| Zero-copy on unified memory | Time and bytes moved for `to(gpu)` of 1 GB: ~0 vs PyTorch's copy |
| Runs on any Vulkan GPU from one binary | The same build on the M3 Pro, an RX 5700 and an Intel iGPU |
| Explains every byte moved; strict mode | A trace, and a test showing an implicit transfer is caught |

**The combined story:** portability, low overhead and explainability. *A lean, inspectable GPU runtime that runs anywhere and tells you exactly what it did*: a niche the big frameworks don't serve well.

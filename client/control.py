"""The low layer in PyTorch, as close as it gets to control.cpp.

Same inputs and outputs as control.cpp. PyTorch has no per-call "how" argument, so each step uses the
nearest equivalent and says where there is none:

| control.cpp                          | PyTorch                                                    |
|--------------------------------------|------------------------------------------------------------|
| mf::to(a, dev), then the call        | a.to(dev): the same rule, ops run where their inputs are   |
| {.tiles = {...}}                     | none for torch ops; it needs a hand-written Triton kernel  |
| an invalid tile fails with the list  | none                                                       |
| {.autotune = true} on one call       | TunableOp on CUDA/ROCm (a process-wide switch, not per call)|
| mf::stats(): transfers, allocations  | memory statistics only, on CUDA and MPS; no transfer count  |
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "common"))
import client  # noqa: E402
import torch  # noqa: E402


def max_difference(a, b):
    return (a.cpu().double() - b.cpu().double()).abs().max().item()


def available_devices():
    devices = [torch.device("cpu")]
    if torch.cuda.is_available():
        devices += [torch.device(f"cuda:{i}") for i in range(torch.cuda.device_count())]
    if torch.backends.mps.is_available():
        devices.append(torch.device("mps"))
    return devices


dev = client.device()

n = 512
rng = client.Rng(5)
# Created on the host; each step moves them where it runs. (control.cpp gets them on its device from
# client::random_tensor and moves them on from there: the same moves, counted from a different start.)
cpu = torch.device("cpu")
a = client.random_tensor(rng, (n, n), cpu)
b = client.random_tensor(rng, (n, n), cpu)
x = client.random_tensor(rng, (n,), cpu)
y = client.random_tensor(rng, (n,), cpu)

# 1. "The library decides": in PyTorch, the device is wherever the inputs are.
c_auto = a.to(dev) @ b.to(dev)

# 2. The same product on every device: moving the inputs is how PyTorch chooses a device.
for d in available_devices():
    c = a.to(d) @ b.to(d)
    print(f"matmul on {str(d):9} max |diff| to auto: {max_difference(c, c_auto):.3g}", file=sys.stderr)

# 3. Forced tiles: not possible for torch.matmul. The library (cuBLAS, MPS, oneDNN) picks its own
#    tiles; controlling them means writing the kernel yourself in Triton. The plain product is the
#    stand-in, so the result can still be compared.
c_tiled = a.to(dev) @ b.to(dev)

# 4. An invalid tile value: nothing to validate, since there is no tile argument.

# 5. Tuning: TunableOp tries several GEMM implementations and writes the best one to a CSV file,
#    like our tuning file. It is a switch for the whole process, not for one call, and CUDA/ROCm only.
if dev.type == "cuda":
    torch.cuda.tunable.enable(True)
    torch.cuda.tunable.tuning_enable(True)
    torch.cuda.tunable.set_filename("tunableop_results.csv")
    c_tuned = a.to(dev) @ b.to(dev)
    torch.cuda.tunable.write_file()
    torch.cuda.tunable.enable(False)
else:
    print(f"no per-call autotuner for {dev.type}; using the plain product", file=sys.stderr)
    c_tuned = a.to(dev) @ b.to(dev)

# 6. Small work on the CPU: keep (or move) the tensors there.
dot_cpu = torch.dot(x, y).item()
norm_cpu = torch.linalg.vector_norm(x).item()

# 7. What happened underneath: PyTorch reports memory, but has no counter of host<->device copies.
if dev.type == "cuda":
    stats = torch.cuda.memory_stats(dev)
    print(f"allocations {stats['allocation.all.allocated']}, "
          f"peak bytes {stats['allocated_bytes.all.peak']}", file=sys.stderr)
elif dev.type == "mps":
    print(f"allocated bytes {torch.mps.current_allocated_memory()}", file=sys.stderr)
else:
    print("no memory statistics on the CPU", file=sys.stderr)

client.report(
    "control",
    dev,
    total_auto=client.total(c_auto),
    total_tiled=client.total(c_tiled),
    total_tuned=client.total(c_tuned),
    head_auto=client.head(c_auto, 8),
    dot_cpu=dot_cpu,
    norm_cpu=norm_cpu,
)

# Asja Vulkan fork/join handoff: 2026-12-13

This is Asja's deliverable from the [December 15-17 plan](../weekly/2026-12-15-plan.md),
separate from the earlier CPU milestone. The integrated demo lives in the existing
`tests/ops/vulkan_test.cpp` runner. It uses the upstream `axpby` elementwise shader,
the existing shared-memory tiled matmul, and the existing Vulkan stream API.

## First validated run

Recorded **2026-12-13 at 17:47:10 CET** on `vulkan:0`, **NVIDIA GeForce RTX 3060**,
driver **617.42**, Windows 11, MSVC 1951 Release. The Vulkan SDK is **1.4.363.1**,
Khronos validation layer **1.4.363**, shaderc **2026.4**, and the system Vulkan
loader reports instance version **1.4.341**. Shader compilation targets Vulkan 1.2.

The run required synchronization validation and a Vulkan device; neither may be
silently skipped. Both cases passed numerical checks with **zero validation errors**.
[Exact first-run output](raw/asja-vulkan-2026-12-13/first-validated-run.txt).

| Case: M x N x K | A shape | B shape | C shape | D elements |
|---|---|---|---|---:|
| 65 x 130 x 17 | 65 x 17 | 17 x 130 | 65 x 130 | 1003 |
| 129 x 67 x 33 | 129 x 33 | 33 x 67 | 129 x 67 | 1003 |

The matmul tile is **64 x 64 x 16**, register micro-tile 4 x 4, 256 invocations
per workgroup. Both rectangular cases cross tile boundaries in M, N and K. The
elementwise kernel has 256 invocations per workgroup; D=1003 exercises a partial
final workgroup. Data are deterministic multiples of 0.25. C is checked against
the existing independent float64 matrix-multiplication reference, and D against
its known-answer CPU expression.

## GPU graph and bindings

```text
X,Y ---- axpby ---- A --\
                        matmul ---- C
U,V ---- axpby ---- B --/
DX,DY -- axpby -------------------- D
```

- A = X + Y, B = U - 0.5 V, C = A B, D = 2 DX + DY.
- A, B, C, D and all six source buffers have separate live allocations. D uses
  independent source and output buffers. A and B reach C through GPU buffers,
  with no intermediate host copy or readback.
- `axpby` set 0 bindings: 0=input a, 1=input b, 2=output d. Its push constants
  are four uint32 values (length and three element offsets), followed by two
  F32 values (alpha, beta); specialization constant 0 is 256.
- Matmul bindings: 0=A, 1=B, 2=C. Push constants are six uint32 values
  (M,N,K,A offset,B offset,C offset). Specialization values are
  `{256,64,64,16,4,4}`, matching the existing matmul launch.
- Four dispatches are recorded in order A, B, C, D. The stream's conservative
  barriers can serialize them; the demo makes no physical-overlap claim.

## Submission and transfer accounting

Observed deltas for **each** case in the first run:

| Phase | Compute dispatches | Transfer commands | Queue submits | Blocking host waits |
|---|---:|---:|---:|---:|
| Six input uploads | 0 | 6 | 0 | 0 |
| Record A, B, C, D | 4 | 0 | 0 | 0 |
| One explicit `stream.flush()` | 0 | 0 | 1 | 0 |
| Wait for results, read C and D | 0 | 2 | 2 | 3 |

The RTX 3060 takes the staging path. Upload copies are recorded before compute
and included in the same explicit submission. Each final readback creates a
separate transfer submission; the test accounts for those separately from the
single compute submission. Wait counters count calls that actually blocked, so
their result-phase value may vary if the GPU has already completed.

After `flush()` returns, the CPU prepares the independent reference inputs and D
answer. The test verifies that this preparation adds no GPU waits. It waits on
the completion only when it needs C and D. Assertions check that recording adds
no submits, host waits or transfers, and flush adds exactly one submit and no
host wait. The existing compute-to-compute barrier counter must also advance.

## Reproduce on Windows

Use an installed SDK, or a copy-only SDK extracted to a local build directory.
The validated setup used LunarG's signed Windows SDK 1.4.363.1 installer with
`--root <path> --accept-licenses --default-answer --confirm-command install copy_only=1`.
See [LunarG's unattended installation instructions](https://vulkan.lunarg.com/doc/view/latest/windows/getting_started.html).
No SDK files or generated build products are committed.

```powershell
# Set this to your SDK root. This was the local copy-only extraction used here:
$env:VULKAN_SDK = "$PWD/build-vulkan-asja/deps/sdk"
$env:VK_LAYER_PATH = "$env:VULKAN_SDK/Bin"
$env:MENSURFLOW_VULKAN_VALIDATION = '1'

cmake -S . -B build-vulkan-asja -G "Visual Studio 18 2026" -A x64 `
  -DMENSURFLOW_VULKAN=ON -DMENSURFLOW_CUDA=OFF -DMENSURFLOW_METAL=OFF `
  -DMENSURFLOW_NATIVE=OFF -DMENSURFLOW_OPENBLAS=OFF `
  "-DMENSURFLOW_VULKAN_INCLUDE=$env:VULKAN_SDK/Include" `
  "-DMENSURFLOW_GLSLC=$env:VULKAN_SDK/Bin/glslc.exe" `
  -DMENSURFLOW_VULKAN_LOADER=C:/Windows/System32/vulkan-1.dll
cmake --build build-vulkan-asja --config Release --target vulkan_test -j 12
& build-vulkan-asja/Release/vulkan_test.exe --fork-join-demo --require-validation
```

Expected: device name plus `(validation + sync validation on)`, two `C=PASS D=PASS`
cases, four recorded dispatches per case, one submit from flush, no compute-phase
waits/transfers, zero validation errors, and process exit 0. `--require-validation`
fails if synchronization validation is unavailable. The demo also fails if no
Vulkan device is found, unlike the default runner's permitted no-device skip.

For forced staging and the complete upstream Vulkan regression tests:

```powershell
$env:MENSURFLOW_VULKAN_STAGING = '1'
& build-vulkan-asja/Release/vulkan_test.exe --fork-join-demo --require-validation
Remove-Item Env:MENSURFLOW_VULKAN_STAGING
ctest --test-dir build-vulkan-asja -C Release -R vulkan -V --output-on-failure
```

## Verification and handoff

- The strict first run and [forced-staging run](raw/asja-vulkan-2026-12-13/forced-staging-run.txt)
  pass on the RTX 3060 with synchronization validation enabled.
- Both complete Vulkan CTest entries pass (7.52 seconds), covering transfers,
  matmul tiles/views, the 600-dispatch chain, the minimal API, synchronization
  directions, lifetime/reuse, and the new fork/join cases.
  [Verbose output](raw/asja-vulkan-2026-12-13/vulkan-tests.txt).
- With validation deliberately disabled, strict mode exits 1 with
  `synchronization validation is required for this run`.
  [Expected-failure output](raw/asja-vulkan-2026-12-13/missing-validation-negative.txt).
- Full Vulkan-enabled Release suite: **58/58 passed in 100.00 seconds**.
  [Full output](raw/asja-vulkan-2026-12-13/all-tests.txt).

The initial full-suite run passed 57/58 tests and exposed an existing assumption
in `dot_test`'s mixed-device subtest: it requested native dot on a Vulkan device
even though Vulkan currently only registers matmul. The main dot loop already
handled that capability correctly. The mixed-device subtest now checks the
missing-kernel error and explicit CPU execution (including returning the result
to the GPU), while preserving native-dot coverage where available. The initial
[failure log](raw/asja-vulkan-2026-12-13/all-tests-initial.txt) is retained; no dot
GPU implementation or backend behavior was changed.

Vedad can independently reproduce the recorded command; this run does not claim
his independent verification. Aldin's standalone shared-workgroup reduction is
a separate assignment. No wrapper redesign or performance tuning was needed for
Asja's demo.

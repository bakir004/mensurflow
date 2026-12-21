# Vulkan demo rerun: Vedad, AMD Radeon RX 5700, 2026-12-13

Vedad's row of the [2026-12-15 plan](../weekly/2026-12-15-plan.md): an independent rerun of
[Asja's fork/join demo](asja-rtx3060-vulkan-2026-12-13.md) (`173ef31`) from her recorded command; a
check of the device, dispatch, submit and validation counts; a check that the validation output
means something; and a third input case. This is a correctness and synchronization check, not a
timing benchmark. Raw output is in [`raw/vedad-vulkan-2026-12-13/`](raw/vedad-vulkan-2026-12-13/).

## Who and when

| | |
|---|---|
| Name | Vedad (with Claude Code assistance) |
| Date | 2026-12-13, 18:26–18:31 CET |
| Machine type | desktop |

## Machine

| | |
|---|---|
| CPU | AMD Ryzen 5 5500 |
| GPU | AMD Radeon RX 5700 (discrete), AMD proprietary driver 26.6.2, Vulkan 1.4.315 |
| OS | Windows 11 Pro, build 26300 |
| Vulkan SDK | 1.4.363.1, installed (`C:\VulkanSDK\1.4.363.1`); loader 1.4.363; `VK_LAYER_KHRONOS_validation` 1.4.363 |
| Compiler | MSVC 14.50.35717 (Visual Studio 18 2026), x64 Release; CMake 4.3.0 |

This is a different GPU vendor, driver and loader from Asja's first run (NVIDIA RTX 3060, driver
617.42, loader 1.4.341). Both take the staging path.

## 1. Independent rerun of `173ef31`, unchanged

Asja's command from her result file, run as written in a fresh `build-vulkan-asja` folder. The only
difference is the SDK root: `VULKAN_SDK` and `VK_LAYER_PATH` point to the installed SDK instead of
her copy-only extraction.

| Recorded step | Asja (RTX 3060) | Vedad (RX 5700) | Log |
|---|---|---|---|
| `vulkan_test --fork-join-demo --require-validation` | exit 0 | exit 0 | `rerun-demo-strict.log` |
| same, `MENSURFLOW_VULKAN_STAGING=1` | exit 0 | exit 0 | `rerun-demo-strict-staging.log` |
| `ctest -R vulkan -V` | 2/2 | 2/2 | `rerun-vulkan-ctest.log` |
| strict demo, `MENSURFLOW_VULKAN_VALIDATION=0` (must fail) | exit 1 | exit 1, `synchronization validation is required for this run` | `rerun-negative-no-validation.log` |

Per-case output is **identical** to Asja's recorded first run, for both cases:

| Check | Expected (plan) | Asja | Vedad |
|---|---|---|---|
| Device line | a real GPU, sync validation on | `NVIDIA GeForce RTX 3060 (validation + sync validation on), staging transfers` | `AMD Radeon RX 5700 (validation + sync validation on), staging transfers` |
| Uploads | counted separately | 6 transfers, 0 submits, 0 waits | same |
| Recording A, B, C, D | no submit, wait or transfer between dispatches | 4 dispatches, 0 submits, 0 waits, 0 transfers | same |
| `flush()` | one explicit submit, CPU continues | 1 submit, 0 waits | same |
| CPU reference after flush | no GPU wait | PASS | PASS |
| Result phase | transfers counted separately | 2 transfers, 2 submits, 3 waits | same |
| C and D vs CPU references | pass | `C=PASS D=PASS` | `C=PASS D=PASS` |
| Validation errors | 0 | 0 | 0 |

## 2. Does "0 validation errors" mean anything? Negative control

For this check, the compute -> compute barrier in `Stream::barrier` was temporarily removed (and
then reverted with `git checkout`). The strict demo was run on `173ef31`:

| Layer setting | Demo result | Validation messages | Log |
|---|---|---|---|
| defaults (what the first run and CTest used) | C wrong (`entry 0 got -31.656250, want -34.656250`) | **0** | `control-no-barrier-default-layer.log` |
| `VK_KHRONOS_VALIDATION_SYNCVAL_SHADER_ACCESSES_HEURISTIC=true` | C wrong | **2**: `vkCmdDispatch(): READ_AFTER_WRITE hazard detected` on matmul descriptor bindings 0 (A) and 1 (B) | `control-no-barrier-shader-analysis.log` |

- The demo's own numeric check catches a broken dependency.
- With its default settings, layer 1.4.363 does **not** report the dispatch-to-dispatch hazard,
  even though it says synchronization validation is on. The first run's "0 validation errors"
  therefore did not test the synchronization.
- With the layer's SPIR-V shader-access analysis on, it reports exactly the two fork/join edges.
  `CMakeLists.txt` now sets this variable for `vulkan_test` and `vulkan_test_staging`. With the
  barriers in place, everything reports 0 errors with it (section 4).

## 3. Vedad's input case

`Shape3{1, 65, 257}` (m, n, k) was added to Asja's case list. It tests a single-row A (batch-1
inference): one live row in the 64-row tile, so 63 rows of every A slice load as zeros. It also
uses a deep K of 16 full 16-wide slices plus a partial one, against K = 17 and 33 in the first two
cases. Same graph, checks and D (1003 elements).

```
fork_join shape=1x65x257 tile=64x64x16 D=1003 C=PASS D=PASS
  uploads: transfers=6 submits=0 waits=0
  recording: dispatches=4 submits=0 waits=0 transfers=0
  flush: submits=1 waits=0 completion=7 cpu_reference_after_flush=PASS
  result phase: transfers=2 submits=2 waits=3 validation_errors=0
```

## 4. Final state (Asja's demo + Vedad's case + the two fixes below)

Fresh `build-vk-final` with the plain command (no `MENSURFLOW_VULKAN_LOADER` workaround):

```
cmake -S . -B build-vk-final -G "Visual Studio 18 2026" -A x64 -DMENSURFLOW_VULKAN=ON
cmake --build build-vk-final --config Release
ctest --test-dir build-vk-final -C Release --output-on-failure
```

- Full suite: **58/58 passed** (89.54 s), `final-full-ctest.log`. This includes Asja's `dot_test`
  fix.
- Vulkan CTest with the shader-access analysis in its environment: 2/2, three cases each, 0
  validation errors (`final-vulkan-ctest.log`).
- Strict demo with sensitive validation: 5 runs on each path, all exit 0, 3/3 cases, 0 validation
  errors in every case (`final-repeat-5x-sensitive.log`, `final-demo-strict-sensitive.log`).
- 0 Windows "Bad Image" popups during the whole build and suite.

## Fixes in this change

1. **Windows "Bad Image" popup (0xc000012f).** CMake compiled the `find_library` result into the
   runtime loader as its first candidate. On Windows that is the SDK's import library
   `Lib\vulkan-1.lib`, and `LoadLibraryA` on it raised a modal popup (System log, Application
   Popup, event 26) that blocked every Vulkan-enabled test exe until dismissed. Asja's command
   avoided it by passing `-DMENSURFLOW_VULKAN_LOADER=C:/Windows/System32/vulkan-1.dll`. Now no
   path is baked in on Windows (the loader is `vulkan-1.dll` by name), and `open_library` probes
   with `SEM_FAILCRITICALERRORS`, so a bad candidate fails quietly. Her command still works. It just
   no longer needs that flag.
2. **Sensitive synchronization validation in CTest** (section 2).

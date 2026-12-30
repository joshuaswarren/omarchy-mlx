# No Mac? Vulkan development guide

Back to the [README](../README.md). Results so far:
[TESTED-HARDWARE.md](TESTED-HARDWARE.md).

omarchy-mlx targets Apple Silicon GPUs on Omarchy through Honeykrisp.
Other Vulkan 1.3 devices are a development path, not the supported
Omarchy/Apple Silicon target. The backend refuses them at device discovery.
`MLX_OMARCHY_ALLOW_NON_APPLE=1` lifts that refusal for development.
The kernels and tools are unchanged; what changes is which device the
loader hands the backend.

This is a development path. A non-Apple GPU has no qualification
contract (that concept is defined for Apple Silicon in
[docs/new-chip-bringup.md](new-chip-bringup.md)). Do not set the flag
on an Apple-GPU receipt.

## One command

`scripts/run-on-your-hardware.sh` runs the whole path in this document:
it checks the prerequisites and names the Omarchy/Arch packages to
install, stages the pinned MLX source, builds and runs the runtime
suite, and prints the quick capability report.

```bash
./scripts/run-on-your-hardware.sh            # check, build, run, collect
./scripts/run-on-your-hardware.sh --submit   # also publish the report
```

A run on a terminal offers the same publish step as an exact-word
`SUBMIT` prompt after the report prints. The published row is the
printed report and nothing else; the dataset deduplicates identical
reports by content hash, and [contribute-data.md](contribute-data.md)
describes the dataset and the redaction. The suite log is not
published; it stays in the output directory the script prints, and a
failure report needs it (see "Attach your results").

Measured paths and hardware:

| Status | Path or hardware | Scope and source |
|---|---|---|
| Measured | Script prerequisite checks, device detection, `--help`, `--dry-run` | Debian 12 x86_64 CPU-only container with software Vulkan; [script verification](https://github.com/joshuaswarren/omarchy-mlx/pull/150). |
| Measured | Full script with lavapipe software Vulkan 1.3 | 57/57 runtime tests; 27/28 copy-offset tests. The remaining test requests 256 MiB against a 128 MiB device limit; [recorded result](https://github.com/joshuaswarren/omarchy-mlx/pull/150). This is not hardware inference. |
| Measured | Intel UHD 770, Mesa ANV 26.2.4 | CachyOS x86_64, Linux 7.2.9: 55/55 runtime tests and op check clean; [PR #111](https://github.com/joshuaswarren/omarchy-mlx/pull/111). Not an Omarchy x86 run or full-script result. |
| Measured | NVIDIA RTX 5060 Ti, driver 615.71.09 | Same CachyOS host: 54/55 runtime tests; independent-streams timing check failed. Op checks within bf16 tolerance; [PR #111](https://github.com/joshuaswarren/omarchy-mlx/pull/111). Not a fully passing suite or full-script result. |
| Not measured | Full script on AMD, Intel or NVIDIA hardware | The hardware runtime results above do not cover this entry point. |
| Not measured | AMD hardware with RADV | No recorded hardware run in [TESTED-HARDWARE.md](TESTED-HARDWARE.md). |
| Not measured | Fresh Omarchy install from the ISO | No recorded end-to-end installation run in [script verification](https://github.com/joshuaswarren/omarchy-mlx/pull/150). |

Each status covers only the named workload. A build, client check or runtime
suite does not establish same-model throughput or qualify every model on a GPU.

## Prerequisites

- Linux with a Vulkan 1.3 driver: Mesa ANV (Intel), Mesa RADV (AMD),
  the NVIDIA proprietary driver, or lavapipe/llvmpipe for software.
  Check with `vulkaninfo --summary` (package `vulkan-tools` on most
  distros).
- A C++ toolchain, CMake, and Python 3.
- Stock Mesa stays your system driver. The Honeykrisp ICD package
  (`omarchy-mlx-vulkan`, built from joshuaswarren/mesa-1) is only for
  Apple GPUs; a non-Apple box does not need it.

## Build

```bash
git clone https://github.com/joshuaswarren/omarchy-mlx.git
cd omarchy-mlx
./scripts/prepare-mlx.sh
MLX_OMARCHY_ALLOW_NON_APPLE=1 .work/mlx/tools/ci/run-omarchy-runtime.sh
```

The repository root has no `CMakeLists.txt`. `prepare-mlx.sh` downloads
the pinned MLX source, applies the overlay and the patch set, and stages
the buildable tree at `.work/mlx` (it prints that path when it
finishes). Build and test commands run in the staged tree.
`run-omarchy-runtime.sh` takes its CMake source directory from its own
location, so the runnable copy is
`.work/mlx/tools/ci/run-omarchy-runtime.sh`; the copy under `overlay/`
cannot configure a build.

The script configures `build-omarchy/` (CMake, `MLX_BUILD_OMARCHY=ON`,
`MLX_BUILD_TESTS=ON`), builds, and runs `omarchy_runtime_tests`,
`omarchy_copy_offset_tests`, and `mlx-omarchy-info` with a `--json`
receipt. Its header says it directly: on a non-Omarchy development
machine, export `MLX_OMARCHY_ALLOW_NON_APPLE=1` first.

The full battery instead of the runtime slice:

```bash
cmake -S .work/mlx -B .work/mlx/build-omarchy \
  -DMLX_BUILD_OMARCHY=ON -DMLX_BUILD_TESTS=ON
cmake --build .work/mlx/build-omarchy -j"$(nproc)"
MLX_OMARCHY_ALLOW_NON_APPLE=1 \
  ctest --test-dir .work/mlx/build-omarchy --output-on-failure
```

## Editable wheel on Ubuntu + NVIDIA

The builds above cover the C++ gates. To get `import mlx` and the
`mlx_vulkan` `torch.compile` backend in a Python venv, install the
editable wheel with the release flags:

```bash
sudo apt install libvulkan-dev liblapacke-dev libopenblas-dev glslang-tools
./scripts/prepare-mlx.sh
source scripts/wheel-cmake-args.sh   # sets CMAKE_ARGS, incl. -DMLX_BUILD_OMARCHY=ON
export CMAKE_ARGS                    # the script does not export it; pip subprocesses need it
rm -rf .work/mlx/build               # a stale cache keeps OMARCHY off silently
python3 -m venv ~/vemlx && ~/vemlx/bin/pip install -e .work/mlx
```

`pip install -e .` from the repository root fails: the root has no
`pyproject.toml`; the buildable tree is the staged `.work/mlx`. A bare
`pip install -e .work/mlx` without `wheel-cmake-args.sh` configures
`MLX_BUILD_OMARCHY=OFF` and the backend sources do not compile. The
script assigns `CMAKE_ARGS` without exporting it, so the
`export CMAKE_ARGS` line is required — without it `pip` subprocesses
silently compile with `MLX_BUILD_OMARCHY=OFF` anyway. The
NVIDIA runtime ICD ships with the driver; `libvulkan-dev` supplies the
headers and loader the build links against.

**Shader compiler on Ubuntu 24.04:** use `glslang-tools`
(glslangValidator 15.1.0), not `shaderc`. The distro `glslc` 2023.8
segfaults (cmake `Error 139`) on the
`gated_delta_prefill_coopmat*_bf16` shaders. CMake prefers `glslc` when
both are installed (`overlay/mlx/backend/omarchy/CMakeLists.txt`), so
`sudo apt remove shaderc` if it is present. On the glslangValidator
path the `GL_EXT_bfloat16` probe fails, so the bf16 direct-GEMM
shaders are skipped and matmul takes the staged `MatmulBF16Coopmat`
route — correct, and what the RTX 5090 build below ran.

Run probes and benches with the driver pinned:

```bash
MLX_OMARCHY_ALLOW_NON_APPLE=1 \
VK_DRIVER_FILES=/usr/share/vulkan/icd.d/nvidia_icd.json \
~/vemlx/bin/python -c "import mlx.core as mx; print(mx.default_device())"
```

Verified on Ubuntu 24.04, RTX 5090 (sm_120, driver 580, CUDA 13.2):
wheel `0.32.4.dev<timestamp>+49409e40b`, `torch.compile`
`backend="mlx_vulkan"` runs a quantized GEMV correctly
(`max_abs_err 5.04e-4` against eager). Full receipt:
[`receipts/2026-12-08-rtx5090-vulkan-gemv-qmm.md`](../receipts/2026-12-08-rtx5090-vulkan-gemv-qmm.md).

## Run the test suite

```bash
MLX_OMARCHY_ALLOW_NON_APPLE=1 \
VK_DRIVER_FILES=/usr/share/vulkan/icd.d/<driver>_icd.json \
./.work/mlx/build-omarchy/tests/omarchy/omarchy_runtime_tests
```

- `VK_DRIVER_FILES` selects the ICD: `nvidia_icd.json` (proprietary
  NVIDIA), `intel_icd.x86_64.json` (Mesa ANV), `radeon_icd.x86_64.json`
  (Mesa RADV), `lvp_icd.x86_64.json` (lavapipe). `ls
  /usr/share/vulkan/icd.d/` lists yours. The loader default is fine
  when only one driver is installed.
- More than one GPU: `MLX_OMARCHY_DEVICE_INDEX=<n>` picks the device.
  `mlx-omarchy-info --list-devices` (or `--json`) lists every local GPU,
  including eGPUs, with PCI and Vulkan device IDs, VRAM capacity, and
  current load where the operating system exposes it: driver sysfs busy
  and memory counters, plus `nvidia-smi` for NVIDIA cards. The
  inventory sorts discrete GPUs first, mirroring the backend's device
  ordering, but its index is an inventory position, not a promise about
  which device MLX selects; the PCI bus address and Vulkan device UUID
  are the stable identifiers for pooling.
- With several drivers installed, name one with `VK_DRIVER_FILES` so
  the suite measures the device you mean.
- The fused masked batch-2 decode route is on by default;
  `MLX_OMARCHY_SDPA_DECODE_BOOL_MASK=0` restores the composed route
  when you bisect a decode difference. [kernel-flags.md](kernel-flags.md)
  lists the rest.

## Discrete GPU checkpoint placement

A card that cannot map device-local memory into host space — a discrete GPU behind a link without a resizable-bar aperture — takes the unmapped VRAM weight path automatically: every direct Safetensors load becomes an inference-weight candidate.
Set `MLX_OMARCHY_VRAM_WEIGHTS` to the absolute path of a local checkpoint directory to flag only loads from that directory; set it to any other value to keep the default mapped path.
Cards with a mapped device-local memory type and Apple GPUs keep the default mapped path unless the env names the checkpoint directory.
The backend reuses one mapped 4 MiB upload buffer per device.
If VRAM allocation fails, the load reports the error without moving weights to host memory.

Host access to these arrays is unsupported.
Set `MLX_OMARCHY_VRAM_WEIGHTS_LOG=1` to see allocation heaps, upload sizes, and copy counts on stderr.

### Hybrid offload on small cards

A 7B-13B model quantized to FITQ does not fit a 6 GB card all at once: weights that
filled the heap would leave the KV cache and activations nowhere to live.
`MLX_OMARCHY_HYBRID_OFFLOAD=1` turns the load into a planned split: each weight
tensor takes the card only while the card weights so far, the tensor, a KV reserve,
and the 64 MiB headroom fit the device-local heap; the rest stays host-resident and
the GPU still executes it, reading the host buffers over the bus.
The KV cache and activations stay device-local in the reserved room.
`MLX_OMARCHY_HYBRID_KV_RESERVE_BYTES` sets the reserve (default 1 GiB).

The served and benchmarked context is sized to that remainder: `bench_decode.py`
prints a `kv-budget:` line from the device-local heap minus the card weights
(`device_info()["device_local_weight_memory"]`) and exits before generation when
prompt plus tokens would overrun it, and `mlx-omarchy serve` clamps an over-budget
`--context` to the same cap with a warning. A context inside the cap holds its KV
cache in VRAM with no allocation failure at any decode step.

The hybrid switch is for directly attached cards. Keep it off on a card behind an
external link, where `MLX_OMARCHY_DISCRETE_HOST_SPILL=1` is the explicit host-spill
opt-out.

### Expert placement on unified memory

A two-heap device — a discrete Vulkan card such as the Intel Arc Pro B60,
which reports a pure `DEVICE_LOCAL` VRAM heap of 23.66 GiB beside a
host-visible system-memory heap of 46.71 GiB — is where expert placement
applies. Only a direct Safetensors load can take the device-local heap
(`MLX_OMARCHY_VRAM_WEIGHTS` naming the checkpoint), the fill places each
tensor by the bytes already placed, and every derived array (a slice, a stack,
a copy) is mapped into system memory. A mixture-of-experts checkpoint stacks
all experts of a layer into one tensor per projection, so load order alone
places whole projections and never a subset of a layer's experts; and a
95B-class model at 4-bit (about 47 GiB of experts) exceeds the system-memory
heap when everything is mapped.

The Apple GPU under Borealis is not a two-heap device: it reports one
`DEVICE_LOCAL | HOST_VISIBLE` heap (31.14 GiB on a 64 GB M1 Max, sized by
`HK_SYSMEM`) with no host-only heap, so the backend finds no staging type for
the card-memory route and every weight is mapped into that one heap
([receipt](../receipts/2026-12-30-g25-moe-expert-placement/README.md)). The
23.66 GiB / 46.71 GiB heap pair on that machine belongs to the eGPU;
`vulkaninfo` lists the discrete card first.

Expert placement keeps the hot experts of every layer on the device-local
heap and the rest in system memory, with no backend change. The backend's
loads are lazy and the fill runs at evaluation, so evaluation order is the
placement priority (see the loader bullet below).

- `scripts/moe_expert_stats.py` counts router picks per expert per layer
  (`--prompts`, or `--random-tokens` for a checkpoint without a tokenizer).
- `scripts/moe_expert_banks.py plan` (`omarchy_mlx.moe_expert_placement`)
  gives every layer a device-local share proportional to its expert bytes,
  takes each layer's hottest experts up to that share, spends the remainder
  on the globally hottest experts left, and never exceeds the budget: the
  device-local heap minus the dense weights, the backend's 64 MiB headroom
  and an activation reserve. The plan also carries
  `MLX_OMARCHY_HYBRID_KV_RESERVE_BYTES` = heap − dense − hot banks − 64 MiB,
  so the hybrid budget refuses VRAM to everything that loads after the hot
  banks. `--uniform` plans a cold start (lowest ids first): plan, materialize,
  profile the placed model, plan again.
- `scripts/moe_expert_banks.py materialize` writes a banked copy one tensor
  at a time (through the model's own `sanitize`), every switched projection
  becoming `banks.vram.*` and `banks.ram.*` tensors plus a `weight_placement`
  and a `bank_index` vector. A `BankedQuantizedSwitchLinear` holds the two
  banks. Decode-sized calls gather both banks with the other bank's rows
  masked to slot 0; sorted (prefill) calls re-sort rows bank-major and gather
  each bank once. Output is bit-exact against the unbanked checkpoint.
- The backend's loads are lazy and the fill runs at evaluation, so
  **evaluation order is placement priority** — left alone it is the parameter
  tree's (sorted-key) order, which interleaves cold banks with hot ones. The
  patched `mlx_lm.load`, on a banked checkpoint, evaluates the dense weights
  and every `banks.vram` tensor before any `banks.ram` tensor is touched.
- `scripts/moe_expert_placement_check.py` loads a banked checkpoint under its
  plan and classifies every tensor's heap from the backend's own
  `[omarchy-weights]` log (`MLX_OMARCHY_VRAM_WEIGHTS_LOG=1`), then runs decode
  and prefill; `--control` expects no device-local weight with the env unset.
- `scripts/moe_expert_banks.py fixture OUT` writes a banked random-weight
  95B-class `qwen3_moe` (48 layers, 128 experts, 4-bit) with a planted router
  whose hot set is what the planner picks for `--device-local-heap-bytes`,
  for machines without a real checkpoint.

Requirements: `vulkaninfo` `memoryHeaps[0]` names the pure device-local heap
(`--device-local-heap-bytes`); the host needs the model's dense weights and
hot banks inside that heap's live `budget`, and the cold banks plus the
process inside free system memory.

On a discrete GPU, general/activation buffers are also placed in unmapped `DEVICE_LOCAL` VRAM by default, with lazy CPU shadow buffers and chunked 4 MiB host-visible staging transfers on host readback/upload, and the wider `2x16` (`512`-thread) Qmm decode workgroup is selected when the device reports support (`subgroup_size == 32`, subgroup arithmetic, and `>= 512` compute workgroup invocations and X size). This route is required on cards behind a narrow BAR window, where the small device-local+host-visible heap (~256 MiB on the B60 over USB4) otherwise captures every mapped buffer until `vkAllocateMemory` fails far below real VRAM. `MLX_OMARCHY_VRAM_ACTIVATIONS=0` opts a discrete GPU out; `=1` enables the route on other devices. Apple GPUs, software Vulkan, and runs on non-discrete parts keep the default mapped path unchanged.

Freed blocks serve any request they cover, not just sizes inside the upstream 2x/2-page reuse window: the strict window misses on tensors that grow a row per decode token, and every miss is a `vkAllocateMemory`/`vkFreeMemory` ioctl pair. The second chance picks the smallest covering block. `MLX_OMARCHY_NO_CACHE_WIDE=1` restores the strict window. `MLX_OMARCHY_ALLOC_STATS=1` prints reuse/miss/release counters to stderr at exit.

The reuse cache defaults to a quarter of the heap on each route (`mx.set_cache_limit` clamps both at runtime). `MLX_OMARCHY_CACHE_LIMIT_MB=<MiB>` sets that cap at startup for workloads that cannot call the API — a video/avatar/VL loop on a ~62 GiB UMA heap would otherwise retain up to ~15 GiB of freed buffers next to resident weights. `0` disables reuse caching; unset keeps the heap/4 default.

## Reading a pass/fail

doctest prints the summary at the end:

```
[doctest] test cases:   55 |   55 passed |   0 failed | 0 skipped
```

Exit code 0 is pass. A failure prints the case name, the assertion,
and `file:line`; paste all of it. A case that skipped says why
(usually "no qualifying Vulkan device"): that means the flag or the
ICD is wrong, not that the test passed.

## Attach your results

Open an issue on
[joshuaswarren/omarchy-mlx](https://github.com/joshuaswarren/omarchy-mlx/issues)
with:

- the full test-suite output, including the doctest summary and exit code
- `vulkaninfo --summary`
- driver package versions (`pacman -Q mesa`, `nvidia-smi`, or your
  distro's equivalent)
- `uname -r` and the distro
- `git rev-parse HEAD` of this checkout

## Submit through the collector where it works

- `python3 scripts/collect_quick.py --submit` publishes host facts
  and, when `vulkaninfo` is installed, the Vulkan device section to
  the public community dataset. Without `vulkaninfo` there is no GPU
  identity on an x86_64 host, so the collector refuses to publish
  (see the decision below); install `vulkan-tools` and rerun.
- `python3 scripts/collect_deep.py --out FILE` adds correctness and
  benchmark sections, but only where a `mlx` module is importable.
  Use a source-built module matching the collector's interpreter.
  Set `MLX_OMARCHY_ALLOW_NON_APPLE=1` before running the collector on a
  non-Apple GPU. This development guide does not validate release-wheel
  installation or ANE execution.

## Non-Apple results stay issue-only

Decided 2026-10-12. The payload schema has no field for test-suite
output, and adding one means a schema version bump and a Worker
deploy. Decision: non-Apple test results stay issue-only. Follow
"Attach your results" above; the non-Apple tables in
[TESTED-HARDWARE.md](TESTED-HARDWARE.md) grow from those issues.

The quick and deep collectors also refuse to publish a row that names
no hardware (no Vulkan device and no chip or model). The dataset held
10 such rows from 2026-09-17 and 2026-09-18; they stay as they are.
Install `vulkan-tools` so `vulkaninfo` runs, then submit. The refusal
exits with status 3 and sends nothing; the report still prints and
`--out` still writes it.

The collector always previews first; nothing uploads without
`--submit`.

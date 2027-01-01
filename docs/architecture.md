# Architecture

## Goal

Existing MLX Python and C++ graph code must run on M1 Linux without a Metal layer.
The Omarchy GPU provides the full tensor backend through Vulkan.
The ANE can replace supported static graph regions after numerical and performance gates pass.

The CPU may schedule commands, copy buffers, tokenize input, and serve requests.
It must not evaluate tensor primitives in a release build.

## Offline assistant application

The application lives in `serve/mlx_omarchy_assistant/`. The browser and terminal use one authenticated loopback coordinator.
The coordinator owns conversation IDs, ordered events, opt-in history, cancellation, and generated-component validation.
PairManager prepares pinned chat and converted Laya artifacts, then reserves both workers through the existing memory ledger.
Each worker inherits a lifetime pipe. Reservations remain until the manager verifies process exit.

On Linux the serving ledger reads per-client GPU limits from `gpu_memory`.
A zero limit imposes no ceiling on that ledger. When idle VM reclaim is
unavailable or cannot be confirmed on the matching render node, apply the
tighter nonzero limit from `client_limit` and `client_unreclaimable_limit`.
With idle VM reclaim, only the general client limit applies to the estimate.
Host memory and all concurrent reservations still constrain admission.

The shared GPU admission lock serializes generation, dictation, synthesis, setup, and transfer activation.
The coordinator parks chat generation at a real decode boundary and hands the GPU lock to one queued speech request between chunks (mlx_omarchy_assistant.speech_yield + the pinned-server yield gate).
A persistent synthesis worker returns PCM chunks over a pipe; the HTTP layer streams them to the browser.
Recognition uses a bounded subprocess and retains the installed Parakeet fixture route.

Sizing searches token counts against byte-based memory admission and declared model limits.
Above the default context the CLI and pair manager both use the smallest
covering measured mlx-lm worker tier, with the scalar peak as fallback.
The measurement can raise the ordinary estimate. Extra active and retained
KV slots and additional prefill rows are charged on top.
Missing backend qualification imposes an explicit unqualified cap; it does not create a ready recommendation.
All model inference, including speech, keeps the no-CPU-tensor contract below.
The open acceptance gates are the measured workspace and latency curves below.

## Backend boundary

MLX exposes `DeviceType::cpu` and `DeviceType::gpu`.
It also selects complete GPU backends at build time.
Metal and CUDA each implement the `mlx::core::gpu` namespace and primitive `eval_gpu` methods.
MLX does not expose an external GPU plug-in API.

`mlx-omarchy` will add `MLX_BUILD_OMARCHY` and implement the same internal GPU boundary.
Applications will keep `mx.gpu`.
ANE selection stays inside the Linux GPU evaluator and runs before compiled-fusion lowering.
Each release records its exact upstream MLX tag and commit.
The runtime, primitive, and semantic gates rerun after every baseline change.

```mermaid
flowchart TB
  APP[MLX application] --> GRAPH[Lazy graph and transforms]
  GRAPH --> PART[ANE partition before fusion]
  PART -->|remaining graph| VK[Vulkan fusion and primitives]
  PART -->|eligible static region| REGION[Opaque AneRegion primitive]
  REGION --> BUNDLE[ANE bundle lookup]
  BUNDLE --> COPY1[GPU to shared host staging]
  COPY1 --> ANE[Worker-owned libane submit]
  ANE --> COPY2[Shared host staging to GPU]
  COPY2 --> VK
  PART -->|unsupported by both| ERROR[Compatibility error]
  VK --> OUT[MLX arrays]
```

## Two-device expert sharding

`scripts/bench_expert_sharding.py` splits a single batch-one decode, not
separate requests. Each GPU gets a process pinned before MLX initializes.
Use `--devices 0,1` for local Vulkan devices, or `--peer` and `--peer-root`
for an SSH worker. With a separate `--peer-icd PATH`, the second index is
relative to that ICD. Both workers need the same converted Qwen3.5 MoE,
Qwen4-Exp, or native Ergo (`model_type: "ergo"`) safetensors and the patched
MLX-LM package.

`--plan` reads headers only. `--split N` puts experts `[0,N)` on the driver
and `[N,E)` on the peer at every MoE layer. Packed weights, scales and biases
are sliced before allocation. Discrete GPUs use the Vulkan checkpoint
upload path and require a device-local allocation record for each tensor.
Each budget excludes scratch and KV cache. The driver owns attention, the
cache, global router, dense blocks and shared experts. It sends one
activation and local IDs to the peer and restores pick order before the
model combines the routed outputs.

By default both expert partitions stay resident. `--page-peer` reads only
the peer's selected rows per layer (using parallel preads across tensor
parts). Qwen4-Exp's sharded n-gram embeddings also read individual rows, and
Ergo tables exceeding Vulkan's 2 GiB binding cap chunk directly during load.
The receipt distinguishes assigned weights from resident expert bytes and
peak paged payload. Its decode interval includes I/O, communication and
synchronization, excluding prefill, the first token and warmup. Both GPUs
must execute routed experts during the timed interval. A supervisor on each
rank holds the host lock through process teardown and a fresh GPU compute
check. It records memory and temperature counters where available and writes
the result only after both devices reopen successfully.

## Vulkan backend


The Vulkan backend owns these responsibilities:

- Honeykrisp device discovery and capability checks. On drivers with
  `VK_EXT_pci_bus_info`, `mx.device_info()` reports `pci_bus` so the
  [eGPU pool](serve.md#egpu-device-pool) can match inventory to supported
  devices independently of enumeration order.
- Mapped tensor allocation and [opt-in VRAM placement for inference weights](ANY-GPU.md#discrete-gpu-checkpoint-placement)
- Hybrid weight residency under `MLX_OMARCHY_HYBRID_OFFLOAD`: card-resident weights
  stop short of the device-local heap by a KV reserve, the remainder stays
  host-resident, and `device_info()["device_local_weight_memory"]` reports the
  card share so the KV context is capped to the remaining space
- [Expert-granular weight placement](ANY-GPU.md#expert-placement-on-unified-memory)
  for MoE checkpoints on a two-heap device (a discrete card with pure
  device-local VRAM beside host-visible system memory): the backend's loads
  are lazy and the fill runs at evaluation, so evaluation order is the
  placement priority; a banked checkpoint (`scripts/moe_expert_banks.py`,
  planned by `omarchy_mlx.moe_expert_placement`) stores every layer's hot
  experts as `banks.vram` tensors and the cold experts as `banks.ram`
  tensors; the backend's loads are lazy and the fill runs at evaluation, so
  the patched loader evaluates the dense weights and every `banks.vram`
  tensor before any `banks.ram` tensor (evaluation order is the placement
  priority), and the hybrid KV reserve, set to the VRAM heap minus the dense
  weights and the hot banks, refuses VRAM to every later tensor. No backend
  change: the fill, the budget and the counters are G27's.
  The Apple GPU under Borealis reports one unified
  `DEVICE_LOCAL | HOST_VISIBLE` heap and no host-only heap, so the card-memory
  route is unavailable there and every weight is mapped.
- MLX streams, events, command buffers, queues, and fences
- Copies, views, aliasing, and lifetime rules
- `CommandEncoder::dispatch_texture_upload` transfers one R8_UINT page (up to 4 MiB).
  A sparse request uses fully backed opaque image memory when `sparseBinding`
  and a sparse queue are available. Its transfer descriptor uses
  `VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL`; dense uploads use `GENERAL`.
  This is a transfer path, not a shader descriptor or an MSL texture argument.
  `.github/workflows/sparse-texture-parity.yml` uploads pages on an M1 Max and
  requires every texel to equal the page a Metal sparse heap stored. The same
  job publishes `sparse-format-report.json`: every `VkFormat` the driver
  enables, with its 2D sparse residency support. The `sparse-format-report` job
  fails when a format with sparse residency has no entry in that report.
  `CommandEncoder::unmap_texture_page` unbinds a sparse page and frees its memory
  while keeping the image; `map_texture_page` backs it again and uploads new texels.
  `TexturePage::residency` is `Unbound`, `Pending`, `Bound` or `Resident`. A page
  whose fence has not retired stays `Pending` and keeps its memory.
- SPIR-V kernels for each `eval_gpu` primitive
- Matmul and quantized matmul kernels
- Runtime fusion compilation and a content-addressed shader cache
- Backend traces that name each primitive and execution device
- Opt-in allocation-pool diagnostics (`MLX_OMARCHY_ALLOC_STATS=1`,
  `mx.set_memory_pool_tracking(True)`, `mx.get_memory_pool_stats()`); the
  reported hit rate is `(strict_hits + wide_hits) / (hits + misses)` and
  `scripts/bench_decode.py --memory-pool --tokens 256` measures the decode
  window after the first token with peak resident allocation (resident
  weights included; prefill-only temporaries excluded)

BF16 RMSNorm, scaled and gated normalization, GDN decode normalization, and RoPE normalization use the Apple-style row reduction by default when the device has 32-lane subgroup arithmetic and the row shape measured faster with it (256-wide rows at any row count; 2048-wide rows up to 64 rows). The same shape guard applies to the fused rope+norm and GDN epilogue selections, so fused and composed paths always share one reduction order. The fused rope+norm dispatch has one extra clause: at 128-wide rows up to 64 rows it selects the subgroup build on the parts of `norm_apple_128_default_part` (the gated/scaled family measured slower at that width and stays on the shared tree), so the fused and composed chains there share output bits rather than an internal order. Set `MLX_OMARCHY_NORM_APPLE=0` (or `off`, `false`, `no`) to restore the previous reduction paths; `MLX_OMARCHY_NORM_APPLE_128` overrides only the 128-wide rope clause.
M1 Vulkan reports FP16 support but lacks native BF16, FP4, integer dot-product, and matrix-core operations.
The backend must implement MLX storage and arithmetic semantics with Vulkan packing and conversion.
A missing native format does not permit CPU fallback.
Each storage-buffer binding covers the whole allocation behind its array, or as much of it as the limit allows when the array fits and the allocation does not (it can be up to 12.5% larger, or a larger recycled block), and a binding past the device's `maxStorageBufferRange` (2 GiB - 1 on Honeykrisp) is refused by name before the driver sees it.

`MLX_OMARCHY_MATMUL_BM32=1` selects the Vulkan 32×64×16 tile for eligible dense BF16 projections (`x @ weight.T`). It reads packed BF16 words, accumulates in FP32, and rounds to BF16 at the store. Other shapes and layouts keep the normal Vulkan matmul selection.

With an affine 8-bit KV cache (group size 64), Qwen4 decode and verification use
Split-K attention for one to eight BF16 queries. The QSA selection becomes an
additive mask. On Apple Vulkan and RADV, each workgroup stages 64 packed
256-element keys in 16 KiB. Two groups of four query heads share each tile.
The shader keeps the 128-key softmax reduction and skips empty mask blocks.
It needs 25,344 bytes of shared memory including the scores, mask and value fold.
Set `MLX_OMARCHY_SDPA_KV8_STAGE64=0` to read keys directly with the same
Split-K reduction. Set `MLX_OMARCHY_Q8_SDPA=0` to use the mlx-lm matrix products.

The [Vulkan decode execution guide](decode-execution.md) maps graph evaluation,
descriptor updates, submission, synchronization, and host costs to their source paths.


### Kernel dispatch path (host to AGX)

One request's route from the MLX graph to the Apple GPU compute cores, with
the source file each hop lives in. The ANE branch is documented above; this
diagram covers the Vulkan dispatch path.

```mermaid
flowchart TB
  subgraph HOST["Host process (libmlx + overlay)"]
    EVAL["mx.eval on a lazy graph"] --> BUDGET["budget.py admission: fit table,
    memory estimate, per-model limits"]
    BUDGET -->|accepted| PRIM["primitive eval_gpu
    (primitives.cpp, the Vulkan backend)"]
    PRIM --> ENC["CommandEncoder buffers ops
    (encoder.cpp: dep_tracker ranges, wave scheduling)"]
    ENC --> SHADER["kernel selection: 368 SPIR-V .comp shaders among the directory's 372 entries,
    runtime fusion + content-addressed cache (compute.cpp shader_bytes)"]
    SHADER --> REC["dispatch_compute_pipeline (encoder.cpp:1149):
    gates, CmdBindPipeline, CmdBindDescriptorSets, CmdDispatch"]
    REC --> WAVES["emit_pending (encoder.cpp:1717): dependency barriers in wave order,
    one per wave boundary: full, narrowed to compute-scoped when safe"]
    WAVES --> SUB["submit (encoder.cpp:2138): semaphore waits/signals,
    timeline completions, QueueSubmit"]
  end
  SUB -->|"VkQueueSubmit (dt.QueueSubmit, encoder.cpp:2406)"| ICD["Vulkan ICD: Honeykrisp
  (sha-pinned per chip, DRIVER-AND-KERNEL.md)"]
  ICD --> MESA["Honeykrisp userspace driver (Mesa-derived):
    command stream + AGX kernel-mode submission"]
  MESA --> KERN["Linux kernel: asahi DRM driver
    (the AGX UAPI, the scheduler, the DART IOMMU mappings)"]
  KERN --> FW["AGX firmware (the Apple GPU microcontroller)
    firmware build pinned and identity-checked"]
  FW --> GPU["Apple GPU compute cores
    (the G13-G17 family clusters)"]
  SUB -.->|"completion: timeline::Kind::QueueSubmit
    (timeline semaphore, no VkFence)"| EVAL
```
## ANE integration

ANE integration starts after the `v0.5.0` Vulkan compatibility release.
It also requires the corrected 13-layer Qwen graph and 11-layer tail to pass on Linux.

**ANE current scope (updated 2026-10-18).** Live Linux ANE inference is qualified
on the 16-inch M1 Max (T6001) and previously qualified on the 13-inch M1
(T8103, historical: a fresh Arch boot on that machine was reported, with
Omarchy provisioning and benchmark recertification pending). The T6021 ANE was
live-inference-unqualified as of 2026-09-20 on the machine checked that day
(it read kernel 7.1.13-3-1-ARCH with ANE_UNBOUND and no `/dev/accel/accel0`;
its macOS ANE numbers are macOS CoreML / `aned` measurements). On separate T6021 lab
hosts, sealed H14 ANEC programs execute on the Linux `ane_t6021` driver with
an output check on every run (33 of 33 runs in band on 2026-10-18, from
4.2 M to 537 M MACs; see the receipt above); serving qualification on the
M2 Max ANE follows the same bounded-worker path as the other chips. Apple
GPU and Apple ANE are separate lanes.

The partitioner uses an exact capability key:

- operation sequence
- dtype and quantization
- static shape and layout
- input, output, state, intermediate, slice, and per-program scratch contracts
- graph, dispatch-plan, descriptor, and payload hashes
- compiler target and source identity plus exact driver ABI major
- measured transfer and execution cost

Measured ANE work rates feed that key. Every number is a Linux driver
measurement from 2026-10-18 with sealed constant-weight matmul programs at
M=64, 200 calls per rung, three rounds, one pinned performance core per host,
and an output check on every run. The full identity, commands, per-round
values and recovery record are in
`receipts/2026-10-18-ane-matmul-work-rates/`.

Busy per job, ms, per-round ranges:

| Chip | 268 M MACs | 537 M MACs |
|---|---|---|
| M1 (T8103) | 0.2151 to 0.2161 | 0.3998 to 0.4009 |
| M1 Max (T6001) | 0.5966 to 0.6524 | 1.0146 to 1.1256 |
| M2 Max (T6021) | 0.8069 to 0.8088 | 1.1088 to 1.1166 |

On the M2 Max the same sealed family also ran at 4.2 M and 67 M MACs
(0.2872 to 0.3261 and 0.3752 to 0.3977 ms): the busy time changes 1.19 to
1.31 times for 16 times the MACs when the rounds are paired, so ANE-side
cost on that chip changes slowly below 70 M MACs. These are ANE-side busy times only. The partitioner applies them
through the measured-cost key together with the crossover comparison the
architecture already requires (staging copies, process IPC, and the measured
Vulkan path for the same region); they are inputs to that comparison, not a
placement decision on their own.

ANE compilation must run on Linux without private Apple frameworks. The schema-4 adapter accepts explicit H13 ANEC v2 packages. It preserves ordered logical return views separately from physical buffers, plus programs, slices, allocations, and payload digests. It requires compiler provenance, target `h13`, and driver ABI major 1. Bundle versions 1 through 3 and dotted firmware fields are rejected.

Bundle validation is structural and device-free. It does not establish that H13 bytes are eligible for a physical t8103 or t6000 device, and the current compiler's separate HWX-extraction regression prevents compiler-wide qualification or a release pin. Physical-device and numerical qualification still run through the bounded worker before general MLX lowering can use a region. Runtime-generated, content-addressed bundles may be cached, but each cache hit passes the same strict loader. Linux rejects a bundle before device access if any contract field differs. A missing bundle keeps only the affected region on Vulkan.

Current `libane` buffer objects expose host mappings but no PRIME or dma-buf API.
The first hybrid path uses explicit Vulkan-to-host-to-ANE staging with fences and cache maintenance.
The ANE worker owns the device file descriptor and resident buffer objects.
The evaluator and worker exchange shared host staging buffers.
Every crossover result includes both copy and process IPC cost.
Direct sharing can replace staging only after isolated export, import, coherency, synchronization, and recovery tests pass.
dma-buf code stays disabled as probe-only scaffolding until those tests pass.
Eligible recurrent state buffers keep stable worker-owned ANE identities across decode evaluations.
The runtime rebinds per-step inputs and tears down residency after a graph, shape, or stream change.
The partitioner runs before `mx.compile` fusion.
It replaces selected regions with opaque `AneRegion` primitives and fuses the remaining graph for Vulkan.

## Affine attention masks in MLX-LM

The Python fallback accepts shared and per-batch masks, plus a head
axis of size one, KV heads or query heads. Use an explicit batch axis
when the batch size equals the number of heads. With no visible keys
the output row is zero. A finite additive bias is always visible.

The fallback subtracts a common bias per row before adding it to the
logits. This keeps differences between keys when a large offset would
otherwise swamp them. The monolithic additive path uses FP32 intermediates
and restores the promoted probability dtype before multiplying by values.
The 0.32 tiled path computes the offset across all keys for the current
query tile and widens only the current bias tile. It keeps the value
dtype for that multiplication and the query dtype for its output.
Boolean masks skip this offset calculation.

## Agentic KV residency

`omarchy_mlx.kv_hot_cold.TieredKV` holds immutable named KV blocks in a byte-budgeted
hot cache. A trusted namespace isolates tenants and model configurations. Pausing
a session spills blocks with no remaining active owner; shared blocks remain
eligible for hot residency. Lookup reloads cold blocks on demand. Recent reuse
decays by access count, and a cold candidate only displaces a hot block if its
score is at least as high.

`MLXBlockCodec` stores dense tensors or existing affine quantization planes
without changing their bits. The cold tier is serialized host RAM by default
or scratch files in a caller-provided directory. The file tier uses `F_NOCACHE`
on macOS and Linux page-cache discard advice after reads and synchronized writes.
Closing the last owner releases its blocks. No attention kernel changes are
needed to use either tier.

## Reference order for a sliding window

Set `MLX_OMARCHY_REFERENCE_WINDOW=1` in a separate diagnostic process to
compare prompt or verification chunks with one-token decode. The standard
single-request rotating caches with no fixed prefix use their logical
token positions to reproduce the physical slot order of single-token
writes. Dense and Q4/Q8 windows support this check. Nonstandard visibility
masks, attention sinks and batches keep their usual dispatch.

The check synchronizes mask comparisons and evaluates one query at a time.
It bounds each reordered view to a window and retains the output rows.
Leave the variable unset for throughput measurements.

## Sliding-window reference cache

`omarchy_mlx.window_ring_kv.WindowRingCache` stages at most two rings of
token payloads during a prefill. It slices common built-in sequences to the
surviving suffix and consumes other iterables in bounded chunks. Skipped
blocks advance the ring counters without writing spans. Full-attention
layers keep the complete stream.

## Speculative cache ownership

MLX-LM keeps the target and draft segments of a caller's cache in sync
when a layer switches to affine storage. Verification advances one input
at a time across a pending conversion. A rejection or an interrupted
iterator drops uncommitted rows. A draft ring saves at most one copy
of each live row at risk of overwrite, excluding any fixed prefix.
A verified target can trim the rejected suffix when its window is
contiguous. Recurrent state requires restoration and replay.

## Failure rules

- An ANE-ineligible region stays on Vulkan.
- A primitive unsupported by Vulkan and ANE returns its name, dtype, and shape.
- A Vulkan timeout returns a bounded error and must leave the device usable for the next process.
- An ANE timeout returns a bounded worker error and starts the documented reboot and bring-up procedure.
- A failed submit must not trigger CPU tensor evaluation.
- A failed ANE submit must not corrupt its source Vulkan buffers.
- Hardware testing stops until the ANE self-test passes after recovery.

## Boot and device tree

The kernel does not read a device tree out of `/boot`.
m1n1 patches the packaged dtb with per-boot values, and `update-m1n1`
bakes the dtbs into the ESP payload.
Replacing the whole tree discards those live values, and on this project's
M1 that left seven of eight cores offline.

See [`boot-and-kernel.md`](boot-and-kernel.md) for the chain, the
requirements for an Omarchy kernel that carries the ANE node, and the
verification commands that prove a node reached the kernel.

## Repository ownership

- `mlx-omarchy` owns the downstream MLX patch set, Omarchy backend, ANE partitioner, packaging, tests, and releases.
- `ane-linux-experiments` owns hardware probes, format research, fixtures, and evidence before interfaces stabilize.
- `joshuaswarren/omarchy-ane` owns the ANE DRM driver and `libane` ABI; `eiln/ane` is its upstream lineage (fork map: [`forks.md`](forks.md)).

Do not copy driver code into `mlx-omarchy`.
Prove a driver change in the experiment repository first.

Owner decision, 2026-09-03: driver, `libane`, and MLX changes are **not**
sent upstream. We maintain our own forks, backport upstream into them,
and add our fixes there, so no work waits on upstream review. Whether to
offer any of it upstream later is a separate, deferred decision.

The forks are `joshuaswarren/omarchy-mlx` (upstream `ml-explore/mlx`) and
`joshuaswarren/omarchy-ane`, which carries both the driver and `libane`
because `allbilly/libane` is a fork ahead of `eiln/ane` and GitHub allows
one repository per account per fork network. A prepared six-commit
`libane` series is kept as patches at `~/keep/eiln-ane-series/` and
inlined in `receipts/2026-09-01-libane-upstream-prep.md`; it is not to be
opened as a pull request.

Forking does not relax the rule above: driver code lives in the fork, not
vendored into this repository.
The fork map and the backport flow are in [`forks.md`](forks.md).

## Runtime identity and access

Before loading Vulkan, the backend selects the Honeykrisp ICD. With no `VK_DRIVER_FILES` or `VK_ICD_FILENAMES` override, the standard system ICD directories are searched first and the first Honeykrisp ICD (the `vulkan-aurora` system driver on Omarchy) wins; the packaged recipe ICD (`$prefix/vulkan/honeykrisp_icd.aarch64.json`, prefix `/usr/lib/omarchy-mlx`, runtime-seam `OMARCHY_MLX_SYSTEM_PREFIX`) is the fallback for a host with no system Honeykrisp ICD, and the loader variables follow the selection. A non-empty override value is honored when it includes Honeykrisp and the named file exists; a Honeykrisp entry whose JSON file is missing fails initialization with the exact path, and a value that excludes Honeykrisp fails with the value. One opt-in escape hatch exists for discrete non-Apple GPUs: when `MLX_OMARCHY_FOREIGN_ICD` names an absolute ICD JSON path and the override value selects exactly that file, initialization accepts it and marks the selection foreign; the raw strings must be absolute and name regular files (relative paths and symlinks never match), a software renderer (llvmpipe, lavapipe, Mesa lvp, swrast, softpipe, swiftshader) is refused by JSON markers, any `VK_PHYSICAL_DEVICE_TYPE_CPU` device is refused outright at enumeration under the hatch, and the default stays Honeykrisp-only. Runtime device information reports the selected ICD path and its source (packaged, override, search, or foreign hatch), Vulkan driver name and info, and a Mesa git SHA parsed from driver info when present. `MLX_OMARCHY_EXPECTED_HK_SHA` is enforced when set (source `env`); when unset and the packaged ICD is selected, the expected SHA comes from the packaged `mesa-git-sha` file (source `packaged file`) and a mismatch fails initialization naming both values; with no expectation the runtime records identity without enforcing it.

The default device never silently degrades to CPU. In release builds, a failed GPU backend initialization raises the recorded compatibility error instead of selecting the CPU device, so no tensor primitive can fall back to CPU evaluation. Debug builds keep the CPU fallback so development hosts without Apple GPUs can run unit logic.

The ANE worker checks `DRM_IOCTL_VERSION.version_major` against the ABI major used to build its runtime. It does not pin a module version string. ANE ownership and quarantine files use mode `0666` in a sticky shared runtime directory; if a shared legacy file cannot be opened for mode repair, the process uses private lock and quarantine files under `XDG_RUNTIME_DIR`. Device-node permissions remain the driver and udev configuration's responsibility.

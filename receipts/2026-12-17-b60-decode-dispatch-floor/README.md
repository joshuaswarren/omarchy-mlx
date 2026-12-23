# B60 (BMG G21) decode anatomy: QmmVec already streams at ~92% of spec; the loss is ~12 us per dependent state-changing dispatch, and a ticket-free norm-prologue fusion is the candidate lever (harness projection ~6%, not built)

Receipts and harness only; **no code change is merged.** Question asked: is there a
structural redesign of `QmmVecQ4WordSubgroupBF16R2S16` (the #1 decode kernel, 40-51% of
decode GPU time) that lifts Qwen3.8-9B-4bit decode above the current 44.2 tok/s? Answer:
the kernel is not the bottleneck. Measured on the Arc Pro B60 (Intel ICD pinned by exact
path, one GPU lock per run):

1. **The matmul kernel already streams near the hardware ceiling.** The 572 MB lm_head
   matmul reaches 421.6 GB/s, 92% of the 456 GB/s spec. Mid-size matmuls lose to a
   per-dispatch cost, not to tile structure.
2. **That per-dispatch cost is ~12 us on every dependent dispatch that changes pipeline
   or descriptors** (raw Vulkan, no mlx in the path). Decode issues ~547-560 dispatches and
   ~403-416 dependent barriers per token.
3. **The barrier type is not the problem.** 99.8% of decode barriers are already the cheap
   compute-scoped kind; only 1 full barrier per token.
4. **No synchronization-API variant removes the cost** (buffer-scoped, narrower access
   masks, events). Only issuing fewer dependent steps does.
5. **A norm-prologue fusion with no cross-workgroup communication hides the whole norm**
   in the raw harness (-18 to -25 us per norm+matmul pair, -26% to -55%), unlike the
   existing ticket-based epilogue fusions, which cost 150-200 us on this driver.
6. **The real-stack gain is not measured.** Two independent projections: the harness
   (65 pairs x ~22 us ~ 1.4 ms of a 22.6 ms token, ~6%) and the profiled norm spans
   (65 x 25-33 us ~ 1.6-2.1 ms, 7-9%). A skip-the-dispatch ablation that appeared to
   give +17% is **invalid** (section 7) and is not used.
7. **Erratum to the previous receipt in this series (section 8):** its release-wheel ABBA
   did not exercise the Split4 pair, so that lever is unmeasured on release, not falsified.

Harness (all new, in this directory): `scripts/` (Python, mlx) and `vk/` (raw Vulkan,
`vk/build.sh`). Nothing here depends on lab hardware names or paths. Raw-Vulkan numbers time
one submitted command buffer and are GPU-bound; the mlx-level numbers (sections 1, 2, 3)
are host-sensitive, and some runs overlapped with an unrelated compile on the same host.

## Setup

Intel Arc Pro B60 (BMG G21, `xe`, Mesa ANV 1.4), Linux, also exposing an integrated Apple
GPU, so every run pins the Intel ICD by **exact path**
(`VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/intel_icd.json`,
`MLX_OMARCHY_FOREIGN_ICD` set to the same full path) and every leg's JSON records
`device = Intel(R) Arc(tm) Pro B60 Graphics (BMG G21)`. Wheels built from `origin/main` at
`9fe37e0c0` on a separate build machine. Model Qwen3.8-9B-mlx-4Bit (32 layers: 24 GDN +
8 full attention; hidden 4096, FFN 12288; 4.8 GB), mlx-lm 0.31.3. Baseline
`bench_decode.py --raw-prompt --tokens 48 --warmup-tokens 8 --seed 0`: 44.2 tok/s,
`ids_sha256_16 = d99fc44df1d9dcc5`.

## 1. Matmul roofline (`scripts/roofline_qmm.py`)

`quantized_matmul`, M=1, 4-bit, group 64, packed random weights (incompressible), many
distinct weight copies cycled so the working set far exceeds cache, many independent ops
per eval.

| shape (K x N) | bytes/op | us/op | GB/s |
|---|---:|---:|---:|
| MLP gate/up 4096 x 12288 | 28.3 MB | 94.7 | 299 |
| MLP down 12288 x 4096 | 28.3 MB | 98.7 | 287 |
| GDN qkv 4096 x 8192 | 18.9 MB | 71.5 | 264 |
| o / out proj 4096 x 4096 | 9.4 MB | 47.4 | 199 |
| kv proj 4096 x 1024 | 2.4 MB | 29.1 | 81 |
| **lm_head 4096 x 248320** | **572 MB** | **1357** | **421.6** |

The two large points fit `t ~ 29 us + bytes / 431 GB/s`: a fixed ~29 us per dispatch plus a
streaming rate of ~431 GB/s (94% of spec). The decode-relevant gap is the fixed term.
(An initial bandwidth probe built on `mx.ones`, and `sum`/`max` reductions on random
`uint32`, was discarded: constant data is compressible/cached, and the reduction kernel
itself runs at only ~71 GB/s. The lm_head matmul is the honest ceiling evidence.)

## 2. Dispatch floors through mlx (`scripts/dispatch_floor_qmm.py`)

| op | us/op |
|---|---:|
| 1K-element elementwise add, independent ops | 17.0 |
| near-empty qmm (0.15 MB), independent ops | 16.9 |
| qmm 9.4 MB, independent ops | 42.4 (ideal at 431 GB/s: 21.9) |
| qmm 9.4 MB, **dependent chain** (as in decode) | **60.1** |

## 3. What decode actually issues (`scripts/barrier_census.py`)

Backend trace counters across 48 steady-state tokens (mlx-lm `stream_generate`, short
prompt): **547.3 compute dispatches/token, 403.3 barriers/token, 402.3 of them
compute-scoped (99.8%), 1.0 full barrier/token, 145 skipped.** A second stable state of
~560 dispatches / 416 barriers also appears across runs (no env cause found; it matches
the 560 / 415 in the earlier wall-time breakdown receipt). The expensive `ALL_COMMANDS`
barrier is not the cost.

## 4. Raw Vulkan anatomy (`vk/vkfloor.c`, `vk/vkfloor2.c`)

Trivial 1-workgroup kernels, 2000 dispatches per submit, one command buffer, median of 7.

| case | us/dispatch |
|---|---:|
| no barrier | 0.8 |
| compute->compute barrier, same pipeline and descriptors | 0.9-1.3 |
| **`ALL_COMMANDS` / `MEMORY_READ\|WRITE` barrier** | **19.7 (1 WG), 39.7 (64 WG)** |
| push 64 B constants every dispatch | 0.9 |
| alternate 2 pipelines, **no** barrier | 1.4 |
| push 8 descriptors every dispatch, **no** barrier | 1.8 |
| alternate 2 pipelines + barrier | **12.9** |
| pre-built descriptor sets rotated + barrier | **13.1** |
| `vkCmdPushDescriptorSetKHR` (8 bindings) + barrier | **13.1** |
| all of the above combined + barrier | 13.1 (not additive) |
| ... with a buffer-scoped barrier | 13.1 |
| ... with `dst = SHADER_READ` only | 13.1 |
| ... with `vkCmdSetEvent2` / `vkCmdWaitEvents2` | 19.7 |

Reading: a dependent barrier is nearly free when nothing changes, and a state change is
nearly free when nothing depends on it; **the combination costs ~12 us**, which is what
decode pays between consecutive kernels (547 dispatches x ~12 us ~ 6.6 ms of a 22.6 ms
token, upper bound). Caching descriptor sets does not help, and no way of expressing the
dependency helped. (The `ALL_COMMANDS` row is what the backend would pay if it fell back to
its full barrier; decode does so once per token.) For the streaming rows of `vkfloor.c`:
the 2 and 9 MB cases reread the same window and sit in cache; only the 28 MB row is
DRAM-bound (58.6 us none / 60.1 us compute barrier / 99.8 us `ALL_COMMANDS`).

## 5. Fusion-switch sweep (`scripts/barrier_census.py`)

`MLX_OMARCHY_EAGER_CHAIN=1`, `EAGER_SIGMUL=1`, `ADD_NORM_FUSE=1`, `ERGO_FUSE=1`,
`GROUPED_RMSNORM_FUSE=1`: **all leave dispatches/token unchanged.** The cheap switches are
no-ops or already on.

## 6. Norm-prologue fusion in the raw harness (`vk/vkfuse.c`)

A matmul stand-in that streams a 9 / 28 / 2 MB weight window per iteration from a 512 MB
buffer (DRAM-bound), with a stand-alone RMSNorm kernel using the backend's own math
(256 threads, strided f32 accumulation, halving shared-memory tree, `rsqrt(mean + eps)`).
Two dependent barriers per iteration unfused, one fused. Medians of 7, repeated twice
(agreement +-0.2 us).

| matmul window | matmul alone | unfused (norm + matmul) | fused, 16 KB shared `ys` | **fused, scalar-r prologue** | saved vs unfused |
|---|---:|---:|---:|---:|---:|
| 28 MB | 71.1 | 95.4 | 98.5 (+3%) | **70.8** | **-24.6 us (-26%)** |
| 9 MB | 28.1 | 48.4 | 33.6 | **27.9** | **-20.5 us (-42%)** |
| 2 MB | 10.9 | 32.7 | 21.2 | **14.6** | **-18.1 us (-55%)** |

Every workgroup recomputes the norm of the 8 KB input itself: no atomics, no ticket, no
extra dispatch. The first fused variant staged the whole normalised vector in shared
memory, cutting workgroup residency (it loses at 28 MB); keeping only the scalar `r` in
shared memory and scaling `x * r * w` at use makes the norm free. This is a stand-in
kernel, not the real R2S16 word GEMV, and it is not bit-exact-checked.

## 7. A skip-the-dispatch ablation is invalid (kept as a warning)

Skipping the 65 layer-level RMSNorm dispatches (early return in `RMSNorm::eval_gpu` for
`row_length == 4096`) gave a 12-leg ABBA median of 51.7 vs 44.2 tok/s (+17%), but the
backend counters show why it cannot be trusted: dispatches fell 547.3 -> 483.9 per token
as expected, yet **barriers fell 403.3 -> 68.0**. A skipped node never registers its
reads and writes with the hazard tracker, so the chain Add -> norm -> matmul loses its
dependency edges, ~335 barriers disappear, and downstream kernels run unsynchronised.
The control that keeps every barrier (`MLX_OMARCHY_GATED_BARRIERS=0`) is a different
regime (every barrier becomes a full barrier: 1094/token, ~15 tok/s) and is not a
substitute. Two legs (one per arm) also ran 3-5x slow while another process was compiling
on the host. None of these numbers is used as evidence. A faithful ceiling needs a fusion
that keeps the dependency edges, i.e. the real implementation.

## 8. Erratum to the earlier GDN DvSplit receipt in this series

`receipts/2026-12-17-b60-gdn-dvsplit-falsified.md` (merged) reported a release-wheel
12-leg ABBA of +0.22% for the Split4 pair ported into the fused_chain fold, and proved the
pair engaged using a diagnostics wheel. Checking engagement again on a **release** wheel
built from the same patch: total backend dispatches under `bench_decode.py` are
**identical (34,384) with `MLX_OMARCHY_GDN_DVSPLIT` unset, `=0` and `=1`**, and the
per-token census is 547.3 in all three. The pair does not run on the release wheel, so
that ABBA compared two identical configurations: **+0.22% is an A-vs-A noise
measurement** (legs spread 1.25%), not a result for the pair. What stands: on the
diagnostics wheel the pair measured slower per layer (254.4 + 34.8 us vs 264.5 us), and
the env flip on unpatched `main` is a no-op. What does not: the release-wheel verdict.
The lever is **unmeasured on release**; why the release build does not take the new
branch is not yet explained. That receipt has an erratum pointing here.

## What follows from this

- **No QmmVec tile/geometry redesign is warranted:** the kernel streams at 86-92% of the
  ceiling where it has enough work, and the remaining loss is not in its structure. This
  agrees with and extends the Dec 16 wall-time breakdown receipt (row-count ceiling;
  geometry, W2, K-split, FAST_ONLY all wash).
- That receipt concluded that dispatch-count reduction "is unavailable on BMG" because
  every fused column ends in a cross-workgroup ticket costing 150-200 us. **That holds for
  ticket-based fusions only.** A prologue that recomputes a tiny reduction per workgroup
  needs no ticket and measured free in section 6.
- **Candidate lever (not built here): norm-prologue fusion into the Q4 word GEMV consumers**
  of each RMSNorm (GDN in_proj, attention q/k/v, MLP gate/up, lm_head). 0-ULP is achievable
  by construction: the scalar norm is all-f32 (strided per-thread accumulation, halving
  shared-memory tree, `rsqrt(mean + eps)`, round-to-nearest-even bf16 store), and the `Sg`
  norm kernels already reproduce its 256-lane tree on a different workgroup size with
  "virtual lanes". The fused kernel would do the same, round the normalised value to bf16
  exactly where the norm kernel stores it, and feed that to the dot. It needs a planner
  change to skip the norm dispatch when all of its consumers take the fused route, and a
  matched 12-leg ABBA with `ids_sha256_16` equality plus a dispatch-count check that the
  fused route actually engages on the release wheel.
- **Corroboration on a different GPU:** the G18G receipt (#2524, Apple M6, merged) finds the
  same shape: the lm_head GEMV is at the memory rate and its apparent bandwidth "plateau" is
  a per-eval fixed cost, with no kernel route changing it. Two unrelated GPUs and drivers
  agreeing suggests the fixed per-dispatch term is general, not a B60 quirk. (The RADV
  gather-path norm-prologue receipt, #2512, removed one dispatch per token for +1.96%,
  just under its gate; here the prologue would remove ~65 on the dense path.)
- The ~12 us dependent state-change penalty looks like a driver behaviour worth an upstream
  report; `vk/vkfloor2.c` is a self-contained reproduction (single source, no mlx).

Author-Model: anthropic/claude-sonnet-5-5

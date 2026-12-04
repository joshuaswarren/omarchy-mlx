# R77: NIR-level scheduler audit — G13C SDPA decode kernel dependency-stall report

Row R77 / CARD-QUEUE (Compiler). One decode kernel's schedule dump reviewed for
dependency stalls. Target kernel: `SdpaDecodeOnlineRopeSg32BF16Hd128G13C` —
the G13C-tuned fused decode-attention kernel (kernel table id 798), the
hot-attention half of every Qwen3-4B decode step. Compared against the two
QmmVec kernels emitted in the same run.

## Method

- Host: jw16 (16-inch Apple M1 Max, **G13C**), Omarchy Linux, kernel
  `7.3.0-2-20261110.1-lab-ARCH`, Vulkan ICD `/usr/lib/libvulkan_asahi.so`
  (`vulkan-aurora` 1:26.3.0_devel.20261201.234660.a47a8a6766b-1 — Mesa
  26.3.0-devel "Borealis", joshuaswarren/mesa `a47a8a6766b`).
- Wheel `mlx_omarchy-0.32.4.dev202612010628+a87af56e5`, model
  `mlx-community/Qwen3-4B-Instruct-2507-4bit` @ snapshot
  `50d427756c6b1b2fe0c0a10f67fbda1fc8e82c1b` (the sole entry under
  `models--mlx-community--Qwen3-4B-Instruct-2507-4bit/snapshots/` on jw16),
  prompt 6 tokens, 4 generated, greedy decode.
- Binary provenance, `scripts/mlx_provenance.py` run on jw16 against the
  measuring venv: `{"dist": "mlx-omarchy", "verified": "match",
  "dist_version": "0.32.4.dev202612010628+a87af56e5",
  "mx_version": "0.32.4.dev202612010628+a87af56e5",
  "version_match": true}` — `mlx/core.cpython-314-aarch64-linux-gnu.so`
  sha256 `1b611ac52216026f7130b2bd4faa2db027748ffff85383c01098da1fbd33e1e7`
  and `mlx/lib/libmlx.so` sha256
  `1cbbd2bc776095467aa994b70ab6e5b6476c2f4bc26fdce65d544e3b57aa0cb7`, both
  equal to the installed wheel's RECORD.
- Env: `AGX_MESA_DEBUG=shaders,shaderdb` + `MESA_SHADER_CACHE_DISABLE=true`
  (mandatory — a warm disk cache skips compilation entirely, per the R20
  receipt) + `MLX_OMARCHY_TRACE_DISPATCH=1` to name dispatch order. Run was
  admitted by the idle-guard GPU queue (`jw16-gpu.queue`, 10-min cap, clean
  completion in ~5 s).
- Literal command (the queue ticket payload was `bash
  /home/joshuawarren/wAX-r77/run.sh`; the script, verbatim):

  ```bash
  #!/bin/bash
  set -u
  cd /home/joshuawarren/wAX-r77
  export AGX_MESA_DEBUG=shaders,shaderdb
  export MESA_SHADER_CACHE_DISABLE=true
  export MLX_OMARCHY_TRACE_DISPATCH=1
  export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/asahi_icd.aarch64.json
  uname -a > run-meta.log
  /usr/lib/omarchy-mlx/venv/bin/python3 -c "import mlx.core; print(mlx.core.__version__)" >> run-meta.log 2>&1
  /usr/lib/omarchy-mlx/venv/bin/python3 dump-decode.py 2>dump.log >gen.log
  echo "RC=$?" >> gen.log
  ```
- 24 compute pipelines compile per decode; 24 NIR dumps land on stdout
  (`impl main {` / `con block bN:` / `// preds:` = `nir_print` format), 24
  `CS shader:` stats lines on stderr. Kernel names map 1:1 to dump sections
  by compile order == first-dispatch order (verified structurally: each
  `CS shader` line immediately precedes that kernel's first `DISPATCH`, and
  workgroup/ssbo/shared sizes match the kernel roles).

## What the dump is (scope of the audit)

`shaders` dumps each pipeline's **backend-lowered NIR** — the final NIR stream
`nir_to_agx` walks into the AGX backend (AGX intrinsics: `@load_agx`,
`@load_shared`, `@load_preamble`, `imadshl_agx`, `unpack_32_2x16_split_y`,
`bcsel`). This is the instruction stream the backend `agx_pressure_schedule`
pass receives: this driver's build prints NIR only at this stage, so the audit
is at the NIR level — i.e. the dependency structure handed to the scheduler —
not the post-schedule AIR order. Distances below are positions in that stream.
Latency model taken from `agx_pressure_schedule.c`: ALU latency 4, device
loads/atomics/shared 16 (`4×` ALU). 4 of 24 sections (including this kernel)
print without `con`/`div` annotations — a different dump site for shared-mem
shaders; NIR order is unaffected.

Compiled-binary stats for this kernel (`CS shader` #20): 1166 instrs,
1347 alu-ops, 8000 B code, **59 gprs**, 158 uniforms, 1024 threads
(32 subgroups), 0:0 spills, 0 scratch, 17536 B shared. Parsed NIR body:
**1316 instructions across 81 blocks**, 2129 operand uses, 546 cross-block
(26% — phis at block heads dominate).

## Stall table — same-block def→use distances

Uses placed closer than the latency model to their producer, per producer
class (`load_const` excluded — immediates are free):

| producer class | same-block uses | under latency | rate |
|---|---:|---:|---:|
| ALU (need ≥4) | 1256 | 851 | 68% |
| uniform `@load_preamble` (need ≥4) | 32 | 18 | 56% |
| **memory `@load_agx`/`@load_shared` (need ≥16)** | 100 | **68** | **68%** |

Memory violations by producer/distance: `@load_agx` d=1 **×16**, d=5 **×14**,
`@load_shared` d≤4 **×10**, `@load_agx` d∈{3,4,6,8,12,14,15} the rest.

## The recurring stall motif: dequant extract chain

The dominant pattern, repeated once per KV-tile branch (16×):

```
32   %33 = @load_agx (%31, %32)   (access=readonly|reorderable|speculatable)
16   %34 = unpack_32_2x16_split_y %33        <- d=1
32   %35 = u2u32 %34                          <- d=1
32   %36 = iand %30, %16
1    %37 = ieq %36, %15
32   %38 = bcsel %37, %33, %35               <- d=5
```

Each tile's `load_agx` (a KV bf16 fetch) is consumed **one instruction later**
by `unpack`, and again at d=5 by the byte-select `bcsel`. At the 16-cycle load
latency that is ~15 and ~11 uncovered cycles per consumer per tile — the worst
dependency placements in the kernel — and the loads sit inside tiny if/else
tile blocks (5–9 instrs each), so in-block scheduling has almost nothing to
interleave them with. This placement is what the NIR emits; whether the
backend scheduler can hoist past it depends on cross-block motion the
pressure scheduler does not do — blocks stay blocks.

## Comparison: the QmmVec kernels already load upfront

Same capture, same method:

| kernel | instrs | mem uses | under-latency | rate |
|---|---:|---:|---:|---:|
| `SdpaDecodeOnlineRopeSg32BF16Hd128G13C` (k798) | 1316 | 100 | 68 | **68%** |
| `QmmVecQ4MultiSubgroupBF16R2S32W2UpfrontFast3M` (k827) | 971 | 132 | 12 | 9% |
| `QmmVecQ4ResNormBF16R2S10W2VecFast` (k826) | 556 | 54 | 11 | 20% |

The `W2Upfront`/`UpfrontFast` naming is literal: the QmmVec generators batch
their weight-tile `load_agx`s ahead of the dequant/FMA consumers (typical
load→first-use d=8–12+), so their same-block under-latency rate is 9–20%
despite doing far more loads. The G13C SDPA emitter does not follow the
convention — it interleaves load/use per tile inside branch blocks.

## Non-findings

- 0 spills / 0 scratch (59 gprs) — no pressure-driven serialization.
- No `wait`/`barrier` serialization inside the KV loop body at NIR level;
  `shared_size` traffic is confined to the reduction epilogue.
- `load_const` chains (the other big d<4 population) are immediates — free.
- `if %N` conditions sit at d≈0.5 from their compares by construction (the
  `AGX_EXIT_COMPARE_DISTANCE=5` guidance is an AIR-level placement the NIR
  can't express).

## Interpretation (bounded)

- At NIR level, 68% of this kernel's memory-load consumers are inside the
  latency window. The backend scheduler *will* repair some of this in AIR —
  but the per-tile if/else structure caps in-block hoisting, and
  `agx_pressure_schedule` does not move instructions across blocks.
- The straight fix is emitter-level, and precedent exists in this same
  codegen: emit the tile's `load_agx`s upfront (the `W2Upfront` convention
  the QmmVec kernels already use) so each dequant chain starts ≥16
  instructions after its load. Expected recoverable: ~15 stall-cycles × ~16
  tile loads per KV iteration per thread.
- Caveat: with 32 subgroups per workgroup there is real TLP to hide some of
  this in practice; the audit measures structural placement, not achieved
  IPC. A
  post-schedule AIR dump (needs `AGX_MESA_DEBUG` site added post-`agx_ra`, or
  `asahi_clc` on a build host) would close the loop on how much the backend
  actually recovered.

## Artifacts

- Capture dir on jw16: `~/wAX-r77/` (`gen.log` = 24 NIR dumps, `dump.log` =
  dispatch trace + 24 `CS shader` stats, `run-meta.log` = host/wheel).
- Analyzer + pull of both logs on omp-studio-local: `~/scratch/wAX-r77/`
  (`stall_audit.py` — block-aware def→use distance counter over the NIR
  print).

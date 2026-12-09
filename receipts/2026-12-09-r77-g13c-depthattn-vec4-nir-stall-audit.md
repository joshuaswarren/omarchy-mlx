# R77: NIR-level scheduler audit — `DepthAttentionNormVec4Sg32BF16` dependency-stall report

Row R77 / CARD-QUEUE (Compiler). One decode kernel's schedule dump reviewed
for dependency stalls. Target kernel: `DepthAttentionNormVec4Sg32BF16`
(kernel-table id 1057, `CS shader` #19 of the run) — the fused RMSNorm +
vec4 depth-attention kernel on Inkling-2-Mini's full-attention path, 48
dispatches per decode token. Its sibling `DepthAttentionVec4Sg32F32`
(id 1056, 72 dispatches per token) is compared. Both are the kernels
`64a272658` (#2007) load-hoisted on 2026-12-09; the measured wheel predates
that merge, so this audit is the pre-hoist baseline for the landed change.

## Method

- Host: jw16 (16-inch Apple M1 Max, G13C), Omarchy Linux, kernel
  `7.3.0-2-20261110.1-lab-ARCH`, boot `29d59f27-2815-48b5-b3a6-52fa71241dd3`.
- Packaged wheel `mlx_omarchy-0.32.4.dev202612052121+6d50a472c` (source
  commit `6d50a472c`, pre-#2007). Binary provenance: `libmlx.so` sha256
  `0ac9b8e9fd56cc40599fe4191be55ab72fe8bc8bebfaa2122e356c673b43bf16`,
  `core.cpython-314-aarch64-linux-gnu.so` sha256
  `032e83b23cd329450c56584622916f6de744f9c46236eccd4bf9cf4e4c088c87`.
- Vulkan ICD pin `/usr/lib/omarchy-mlx/vulkan/honeykrisp_icd.aarch64.json`
  → `libvulkan_asahi.so`, `mesa-git-sha a47a8a6766`, API 1.4.363.
- Model `mlx-community/Inkling-2-Mini-4bit` @ snapshot
  `9c0e2960609ba7cb40daf92c6f7bf8ed56e1dd62` (the sole snapshot dir on
  jw16); 9-token prompt, evaluated prefill + 8 greedy decode steps through
  `mlx_lm.generate_step` with `MODEL_REMAPPING inkling2_loop→inkling2`
  (the model_type the packaged mlx_lm registers as `inkling2`).
- Env: `AGX_MESA_DEBUG=shaders,shaderdb` + `MESA_SHADER_CACHE_DISABLE=true`
  (mandatory — a warm disk cache skips compilation entirely) +
  `MLX_OMARCHY_TRACE_DISPATCH=1` to name dispatch order. Run admitted by
  the idle-guard GPU queue (`jw16-gpu.queue`), ticket sha `c756c3b2`,
  SUBMIT `2026-12-09T21:04:52Z`, `clean-completion` in 11 s, 15-min cap.
- Literal command (the queue ticket payload):

  ```bash
  bash /home/joshuawarren/scratch/w98-r77/run.sh
  ```

  with `run.sh` (verbatim, sha256
  `d3917d3231d922912584d9bf07f51e3675f5679f12d7066bdd69ef1785166500`):

  ```bash
  #!/bin/bash
  set -u
  cd /home/joshuawarren/scratch/w98-r77
  export AGX_MESA_DEBUG=shaders,shaderdb
  export MESA_SHADER_CACHE_DISABLE=true
  export MLX_OMARCHY_TRACE_DISPATCH=1
  export VK_ICD_FILENAMES=/usr/lib/omarchy-mlx/vulkan/honeykrisp_icd.aarch64.json
  uname -a > run-meta.log
  printf "mesa-git-sha %s\n" "$(cat /usr/lib/omarchy-mlx/vulkan/mesa-git-sha)" >> run-meta.log
  /usr/lib/omarchy-mlx/venv/bin/python3 -c "import mlx.core; print(mlx.core.__version__)" >> run-meta.log 2>&1
  /usr/lib/omarchy-mlx/venv/bin/python3 dump-decode.py >gen.log 2>dump.log
  echo "RC=$?" >> gen.log
  ```

- 57 compute pipelines compiled for the run; `GEN_DONE` printed 8 tokens.
  Kernel names map to dump sections by compile order == first-dispatch
  order (same structural check as the Dec-04 audit: each `CS shader`
  stats line in `dump.log` immediately precedes that kernel's first
  `DISPATCH kernel=<id>`, and workgroup/shared/uniform sizes match the
  kernel roles).

## What the dump is (scope of the audit)

`shaders` dumps, per pipeline: backend-lowered **NIR** (`impl main` /
`block bN:`), **AIR pre-** and **post-**`agx_pressure_schedule` (SSA
`blockN {`), **AIR post-RA with `agx_insert_waits`** (`r8...r11`,
`wait #0x0, slot N`), the **agx2 disassembly**, and the same stage chain
for the `@preamble` uniform-setup function. The latency model comes from
`agx_pressure_schedule.c`: ALU 4, device loads 16 cycles (4× ALU).
`agx_insert_waits` is use-driven: a `wait` is emitted just before the
first consumer of an outstanding slot.

Compiled-binary stats for this kernel (`CS shader` #19): 981 instrs,
1003 alu-ops, 166 immediates-carried, 6806 B code, **103 gprs**,
92 uniforms, 1024 threads (32 subgroups), 4 loops, **0:0 spills**,
0 scratch, 1152 B shared. Parsed NIR body: **1112 instructions across
113 blocks**.

## Stall table — NIR same-block def→use distances

Uses placed closer than the latency model to their producer, per producer
class (`load_const` excluded — immediates are free):

| producer class | same-block uses | under latency | rate |
|---|---:|---:|---:|
| ALU (need ≥4) | 821 | 466 | 57% |
| uniform `@load_preamble` (need ≥4) | 9 | 3 | 33% |
| **memory `@load_agx`/`@load_shared`/`@load_constant_agx` (need ≥16)** | 210 | **200** | **95%** |

Memory-use distance histogram: d=1 ×35, d=2 ×23, d=3 ×20, d=4 ×20, then a
near-uniform tail d∈{5..15} (~12 each), d≥16 ×10. 98 uses sit at d≤4 —
the immediate-consume cluster. Per producer op: `@load_agx` 162/168
under-latency (96%), `@load_shared` 16/16 (100%), `@load_constant_agx`
22/26 (85%).

## Stall table — post-RA `wait` coverage

Distance in instructions between a `wait` and the last async producer
issued on its slot:

| stage | blocks | waits | cover=1 | cover 3-15 | cover ≥16 |
|---|---:|---:|---:|---:|---:|
| AIR3 (final) | 113 | **36** | **27** | 0 | 9 |

27 of 36 drains see **one instruction** of cover. No waits at any
intermediate cover exist at all: a drain is either point-blank (1) or
properly fed (20-48). Median cover = 1.

## The recurring stall motif: per-tile if-guarded vec4 loads

The dominant pattern — the exact code #2007's commit message names
("each lane loaded its vec4s inside `if (a0)`, `if (a1)` and `if (a2)`").
Once per K/V tile, repeated 12×:

```
block2 {                                    // 5 instrs, tile guard
   r6 = iadd u14, r2, #0x0
   if_icmp r3, u10, #0xaaab386a36c0, n=1
} -> block2 block3  from block0

block2 {   // taken arm
   r6 = iadd r5, r3, #0x0
   r8...r11 = device_load u16:u17, r6.abs, xyzw, #0x0, shift=2, slot 0
   wait #0x0, slot 0                        <- cover = 1
} -> block4
```

Each tile's `device_load` (a vec4 KV bf16 fetch) is drained **one
instruction** after issue — ~15 uncovered cycles per tile load, ~15 tiles
per invocation — and the loads live inside 5-9-instruction if/else
blocks, so nothing can be scheduled between them without cross-block
motion `agx_pressure_schedule` does not do. Verified at all three levels:
every one of the 45 `device_load` producers in pre-schedule AIR has its
first consumer ≤2 instructions away; pressure-scheduling leaves them in
their blocks (its only diffs are symmetric iadd/load triple reversals);
post-RA the same sites become the 27 `wait cover=1`s above.

Secondary motifs:

- **Dual-slot asymmetry** (blocks 15/18/21, 79/82/85): paired
  `device_load`s on slots 0 and 1 to the same tile — the slot-0 load
  gets ~20 instructions of cover, the slot-1 load waits at cover 1.
  The pair issues together but only one load is covered.
- **Q/state `xy`+`xyzw` pairs** (blocks 107-121): the narrow `xy` load
  waits at cover 1 and the wide `xyzw` load's *first* consumer waits at
  cover 1; the same load's *second* consumer is properly covered
  (~46-48). First use is always the stall.

## Comparison — the sibling kernel and the Dec-04 audit

Same capture, same method:

| kernel | instrs (NIR) | mem uses | under-latency | zero-cover waits (AIR3) |
|---|---:|---:|---:|---:|
| `DepthAttentionNormVec4Sg32BF16` (k1057, 48/token) | 1112 | 210 | **95%** | **27/36** |
| `DepthAttentionVec4Sg32F32` (k1056, 72/token) | 816 | 180 | **95%** | **21/30** |
| `SdpaDecodeOnlineRopeSg32BF16Hd128G13C` (wAX Dec-04) | 1316 | 100 | 68% | n/a |

The depth-attention kernels are *tighter* than the classic SDPA kernel:
95% of memory uses inside the latency window vs 68% — the norm fusion
packs more loads per block. Combined the two kernels expose ~48
zero-cover load drains per decode token (27+21), ~700 stall-cycles of
uncovered memory latency per token before TLP.

## Non-findings

- 0 spills / 0 scratch at 103 gprs — no pressure-driven serialization.
- `load_const` chains are immediates — free.
- `agx_pressure_schedule` neither created nor could fix the pattern: its
  pre/post diff is 72 symmetric reorder lines inside blocks; the
  zero-cover waits sit in the same tiny blocks in final code.
- The 9 covered waits (cover 20-48) are the *later* consumers of loads
  whose *first* consumer already stalled — cover arrives only by
  accident of source order.

## Interpretation (bounded)

- This audit is the **pre-hoist baseline** for #2007 (`64a272658`):
  the merged change issues each iteration's vec4 loads before their
  first use — exactly the cover-1 drains above. The audit quantifies
  what the fix addresses (27 + 21 zero-cover stalls per token in the
  two kernels) and predicts the same emitter-level fix class for the
  remaining sites the hoist did not touch (the dual-slot pair tail and
  the Q/state `xy` first-uses).
- The straight follow-up is a repeat dump on a post-`64a272658` wheel:
  count how many of the 27+21 zero-cover waits the hoist actually
  recovered. Expected: the tile-load drains move from cover 1 to
  cover ≥16; the Q/state and slot-1 sites should be unchanged.
- Caveat: with 32 subgroups per workgroup there is real TLP to hide
  some of this in practice; the audit measures structural placement,
  not achieved IPC.

## Artifacts

- Capture dir on jw16: `~/scratch/w98-r77/` (`gen.log` = 57 NIR/AIR
  dumps, `dump.log` = dispatch trace + 57 `CS shader` stats,
  `run-meta.log` = host/wheel, `receipt.log` = guard wrapper).
- Pulled copies of the logs plus the analyzer on the analysis
  workstation: `~/scratch/w98-r77/` (`stall_audit.py` — stage-split +
  wait-cover + NIR def→use counter; `sec19.log`, `sec31.log` = the two
  audited kernel sections).

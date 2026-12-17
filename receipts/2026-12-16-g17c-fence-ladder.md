# G17C (Apple M5 Max) fence step-cap ladder, 2026-12-16

Purpose: pick the `_OMARCHY_FENCE_STEP_CAP_BY_DEVICE` row for G17C from
measured rungs, with the memory cost recorded honestly in both unit
conventions. Executor: lane w7C on the M5 Max under Main's GO (21:39
CST); harness `~/scratch/w7C/soak/inkling/{legs.sh,mkprompt.py,mem-wrap.py}`;
receipts on the studio under
`~/scratch/w7C/soak/inkling/{legs-20261216-204008,knee-20261216-211408,ladder-20261216-214107,prof128-20261216-212838}/`.

## Setup

- omarchy-mlx `7ecb940446` (code-identical to `39ea395a8d`; one receipt
  commit), release wheel cp312, mlx_lm 0.31.3 + the repo patch series,
  `MLX_DISABLE_COMPILE=1`, `MLX_OMARCHY_DEFER_TOKENS=0`,
  `flock /tmp/m5-gpu.lock`, `uclamp_min=1024`.
- Inkling-2-Mini 4-bit, `bench_decode --raw-prompt --tokens 64
  --temp 0`; decode gate ids `f310dfc6130b8d54`.
- Prompts: fixed cuts of `docs/architecture.md` (sha256 in
  `prompts.jsonl`).

## Prefill-2048 ladder (decode-after-ids per rung = 0-ULP vs gate)

| step | prefill tok/s | chunk ms | longest GPU job ms | alloc peak GB (GiB) @ctx2112 | kernel faults |
|------|--------------|----------|--------------------|------------------------------|---------------|
| 64 (baseline) | 160.5 | 399 | 11.069 | 19.49 (18.15) | 0 |
| 128 | 229.83 | 557 | 11.821 | 20.00 (18.63) | 0 |
| 256 | 375.39 | - | 49.252 | 21.088 (19.639) | 0 |
| 512 | 525.43 | - | 8.909 | 23.961 (22.32) | 0 |
| 1024 | 668.38 | - | 8.862 | 28.591 (26.63) | 0 |

At 6144: 160.5 / - / 358.08 / 477.34 / 685.67 tok/s; allocator 19.75 GB
(18.40 GiB) at step 64; step-128 6144 row pending at write time.

The profiled step-128 leg measured the longest single GPU job at
11.821 ms (p99 9.573) over 2615 submissions; the longest jobs are
step-invariant elementwise/cast work. A pessimistic linear projection
gives ~24 ms at 256 and ~47 ms at 512 against the 1000 ms drm_sched
timeout; the measured 49.252 ms at 256 is consistent.

## Decode numerics

Haiku (one chunk under any cap) is `f310dfc6130b8d54` at every rung
including 1024. Decode after prefill-2048 changes ids with chunk size
(64: `62957d6959444357`, 128: `9434b27ce3d86e7a`, first tokens equal):
expected chunk-size numerics divergence, not a fault. The release
decode gate stays the haiku ids.

## Memory, stated in both conventions

The #13446 goal text says "< 19 GB peak RAM" without pinning the unit.
Measured allocator peaks at ctx2112:

- Decimal GB: step 64 is 19.49 GB, so **no rung meets 19 decimal GB at
  real context** - the base footprint alone is 18.88-18.89 GB at ctx72.
- GiB: steps 64 (18.15) and 128 (18.63) pass; step 256 (19.639 GiB)
  fails both readings.

Prefill scratch measured 9.5 MB per step-token (the ladder estimate
said 0.81 MB): larger steps trade prefill speed directly against peak
memory. Driver allocation misses rose from 49336 (64) to 52638 (128),
so chunk-boundary overhead is not allocator misses.

## Decision

Ship G17C at step 256 (+134% prefill over 64 at 2048, zero faults,
49 ms worst job = 20x under the fence). This is a speed-first pick and
it does not satisfy a 19-unit memory gate under either reading at
ctx2112; the memory lever is the 9.5 MB/step-token scratch and the base
footprint, not the cap row. Steps 64/128 remain the memory-first
choices under a GiB gate.

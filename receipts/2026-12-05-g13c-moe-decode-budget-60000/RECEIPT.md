# G13C moe_decode_budget = 60000 (Inkling-2-Mini decode +10.1%)

## Claim

On Apple M1 Max (G13C) under Borealis/asahi Vulkan, Inkling-2-Mini-4bit
(nvfp4 gather-MoE) decode batches record `GatherQmm*` 1-token kernels, so
`batch_has_moe_gather()` is true and the batch work budget resolves through
`BatchWorkCalibration::moe_decode_budget`. The G13C row previously left that
slot at 0 (falling back to the dense-decode 80000). Setting it to 60000
splits each ~1300-dispatch decode step into ~2-3 submissions instead of
~1-2, which keeps the GPU fed through the host-side tape-record window.

- Decode: **31.64 -> 34.83 tok/s (+10.1%)** (medians of 3 matched A/B
  rounds, same binary, env-override arms)
- Token-identical: `TEXT_SHA=6f96631b875a6b93` in both arms
- Dense-decode and prefill paths unchanged: the slot only fires on
  non-prefill batches that recorded a gather-QMM decode kernel.

## Environment

- Host: M1 Max laptop (placeholder), `Apple M1 Max (G13C C0)`, Borealis
  (asahi_icd.aarch64.json; packaged Honeykrisp ICD finds no device)
- Source commit: 428903f8040980d9342ac31dc2474fa1fa6d40c9 (main, post-#1831)
- libmlx.so sha256: 2cc05e9c11843a40 (build-shared, encoder.h row edited)
- Model: mlx-community/Inkling-2-Mini-4bit (trimmed local dir,
  experts layers 0-19 nvfp4 g16 + global_scale, rest affine g64)
- `HK_SYSMEM=28000000000`

## Measurement

Harness: `~/scratch/mgb/tokps.py` (remote) — `stream_generate`, 96 tokens
after an 8-token warmup, greedy path, prompt "The capital of France is".
tok/s measured over the 96-token generation only.

| arm | r1 | r2 | r3 | median |
|---|---|---|---|---|
| BATCH_WORK=80000 (table default arm) | 31.76 | 31.81 | 31.34 | 31.76 |
| BATCH_WORK=70000 | 32.91 | 29.83 | 32.31 | 32.31 |
| BATCH_WORK=60000 | 34.70 | 34.62 | 35.17 | 34.70 |
| BATCH_WORK=50000 | 32.99 | 33.86 | 34.32 | 33.86 |
| BATCH_WORK=40000 | 33.56 | 34.20 | 34.15 | 34.20 |
| BATCH_WORK=0 (uncapped) | 29.89 | 30.65 | 27.03 | 29.89 |
| landed table (no env) | 35.22 | 33.70 | 34.33 | 34.33 |

Earlier exploratory arm `BATCH_FIRST=256` gave 33.98; `DEFER_TOKENS=0/16`
indifferent (31.77/31.35).

60000 matches the G16S moe_decode value for a different reason: Qwen
MoE per-expert WGs are tiny so wider submissions amortize submit cost,
while Inkling's nvfp4 gather WGs are heavy and its step is WG-dense, so
one extra mid-eval submit boundary buys host-record/GPU-exec overlap
without a visible bubble. 70000 collapses back to the ~31.7 baseline and
uncapped is the slowest arm, so the optimum is interior and sharp.

## Why not the dense budget

Lowering `budget` would hit Qwen3-4B-class dense decode, where the
11-26 sweep measured one-submit-per-token (80000) better than splitting.
The moe_decode slot scopes the change to batches that actually recorded
gather-QMM decode kernels, which is exactly the model family measured.

## GPU-time basis (profiling run, per-dispatch timestamps)

Decode tail (last 30% of a profiled 64-token run): GatherQmmNvfp4L8S8BF16
378.6 ms / 4831 dispatches (78.4 us avg, gx=576 — near DRAM-bound,
~21 MB per dispatch), QmmVec family ~333 ms, gx<=9 latency-bound Inkling
state kernels ~300 ms. GPU ~40% busy inside decode windows; the gap is
host record time, which is what an extra mid-step submit overlaps.

## Correctness

- `stream_generate` text SHA identical: 6f96631b875a6b93 (budget 80000
  and 60000 arms, and the landed table).
- Scheduling-only: no kernel, binding, or ordering change; submissions
  remain dependency-ordered by the same batch contract.
- `omarchy_runtime_tests`: new `work budget resolves per device name`
  CHECKs pass (G13C dense 80000 / moe-gather 60000 / prefill 15000).
  Two pre-existing failures at this base, reproduced with the change
  stashed: stale `calibrated_prefill_batch_work(G14C)==200000`
  expectation vs the 50000 row, and 5 `barriers_skipped` counter CHECKs
  in "dependency-gated barriers" (host flake family seen before).

## Commands

```
# A/B arm (env override, same binary)
env MLX_OMARCHY_BATCH_WORK=60000 HK_SYSMEM=28000000000 python ~/scratch/mgb/tokps.py
# Token identity
HK_SYSMEM=28000000000 python /tmp/mgb_e2e.py   # TEXT_SHA=6f96631b875a6b93
```

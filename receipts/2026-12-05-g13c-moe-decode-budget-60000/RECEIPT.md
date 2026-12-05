# G13C moe_decode_budget = 60000 (Inkling-2-Mini decode +10.3%)

## Claim

On Apple M1 Max (G13C) under Borealis/asahi Vulkan, Inkling-2-Mini-4bit
(nvfp4 gather-MoE) decode batches record `GatherQmm*` 1-token kernels, so
`batch_has_moe_gather()` is true and the batch work budget resolves through
`BatchWorkCalibration::moe_decode_budget`. The G13C row previously left that
slot at 0 (falling back to the dense-decode 80000). Setting it to 60000
splits each ~1300-dispatch decode step into ~2-3 submissions instead of
~1-2, which keeps the GPU fed through the host-side tape-record window.

- Decode: **31.97 -> 35.25 tok/s (+10.3%)** (medians of 4 interleaved
  A/B rounds, distinct parent vs changed libmlx.so builds, sha256
  verified per arm, no env override)
- Token-identical: `TEXT_SHA=6f96631b875a6b93` in both arms
- Dense-decode and prefill paths unchanged: the slot only fires on
  non-prefill batches that recorded a gather-QMM decode kernel.

## Environment

- Host: M1 Max laptop (placeholder), `Apple M1 Max (G13C C0)`,
  vendorID 0x10005 / deviceID 0x6001, Vulkan apiVersion 1.4.363
- Kernel: 7.3.0-2-20261110.1-lab-ARCH (asahi)
- Driver: Borealis `Mesa 26.3.0-devel (git-a47a8a6766)` via
  asahi_icd.aarch64.json (packaged Honeykrisp ICD finds no device);
  mesa-aurora pkg 1:26.3.0_devel.20261201.234660.a47a8a6766b-1
- Firmware: asahi kernel driver; no user-visible firmware blob
- Source commit: 428903f8040980d9342ac31dc2474fa1fa6d40c9 (main, post-#1831)
- Model: mlx-community/Inkling-2-Mini-4bit, HF snapshot
  9c0e2960609ba7cb40daf92c6f7bf8ed56e1dd62 (trimmed local dir;
  experts layers 0-19 nvfp4 g16 + global_scale, rest affine g64)
- Model hashes (sha256): config.json df541505558c5dcc...;
  model.safetensors.index.json
  6e2d0fbb83f4ec2488f22f521e57855375ea93b473a704da10871398f952d9f5;
  tokenizer.json 7f332727f9a3f093...; quantization-map sha256
  f832acb00f072e16 (per-module nvfp4/affine map injected via
  model_config at load)
- `HK_SYSMEM=28000000000`

## Measurement

Harness: `~/scratch/mgb/tokps.py` (remote) — `stream_generate`, 96 tokens
after an 8-token warmup, greedy path, prompt "The capital of France is".
tok/s measured over the 96-token generation only.

### Distinct-build ABBA (authoritative)

Two libmlx.so builds on the same .work tree — parent = row reverted to
`{"G13C", 80000, 15000}` (moe_decode slot 0), changed = `..., 60000}`.
Deployed to the same venv per arm; NO env override on any arm.
libmlx.so sha256 recorded per run; the two arms differ:
parent 8fb8c0ef2ae2715a, changed 2cc05e9c11843a40.
Interleaved A B B A ... order, 4 rounds:

| arm | r1 | r2 | r3 | r4 | median |
|---|---|---|---|---|---|
| parent (80000 fallback) | 32.17 | 31.56 | 32.15 | 31.80 | 31.97 |
| changed (60000) | 35.33 | 35.47 | 34.82 | 34.74 | 35.25 |

**+10.3%** (31.97 -> 35.25 median), token-identical output.

### Exploratory sweep (same-binary env-override arms, pre-landing)

These locate the optimum; the distinct-build table above is the claim.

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
# Distinct-build ABBA (no env override; venv lib swapped per arm)
HK_SYSMEM=28000000000 python ~/scratch/mgb/tokps.py
# Token identity
HK_SYSMEM=28000000000 python /tmp/mgb_e2e.py   # TEXT_SHA=6f96631b875a6b93
```

## Thermal procedure

Single-user idle host, lid-open laptop on AC power, consecutive runs with
no cooldown inserted between arms (matched exposure); ambient ~21 C.
No thermal-throttle signature observed (within-arm drift < ~1 tok/s,
independent of arm order).

## Vulkan device reopen

Each arm is a fresh python process that opens the device, loads the
model, generates, and exits; 8 consecutive open/generate/close cycles
during the ABBA, zero failures. The deployed libmlx.so was restored to
the changed build afterward (sha256 2cc05e9c11843a40).

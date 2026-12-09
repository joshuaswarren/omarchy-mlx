# NVFP4 expert-gather W2 variant sweep + G17C batch-work calibration — 2026-12-08

Lane w92. Two related experiments against the Inkling-2-Mini decode path
(the nvfp4 expert gather is the largest single kernel family in the decode
step, ~1.7 GB/token of weight reads), plus the `{"G17C", 100000}` batch-work
row that was an uncalibrated G14C guess.

## Variant probes (env-gated, on branch w92/nvfp4-gather-r8 — NOT merged)

Two instantiations of `gather_qmm_fp4_w2.comp` built and measured:

- **R8** (`GatherQmmNvfp4W2R8S8BF16`, `MLX_OMARCHY_GATHER_FP4_R8=1`):
  ROWS_PER_SG=8 → 64 cols/WG, 2x weight loads in flight per lane iteration.
- **H2** (`GatherQmmNvfp4W2H2S8BF16`, `MLX_OMARCHY_GATHER_FP4_H2=1`):
  DUAL_H loop, each lane covers h and h+32 per iteration → halves the
  serial load-latency chain at unchanged 32 cols/WG.

Both are 0-ULP vs `GatherQmmFpWordBF16` by construction (identical per-row
fma order; DUAL_H clamps tail loads in-bounds and skips slot-2 accum).
Verified: pytest 3/3 (subprocess-env bit-exact across 7 shapes) and
in-model token-digest equality across all W2 arms on both parts.

## Decode medians (6 rounds × 3 prompts × 64 tok, ms/token)

| arm | G13C (M1 Max, jw16) | G17C (M5 Max, w7C) |
|-----|--------------------|--------------------|
| default (lanes8 on G13C / W2R4 on G17C) | 22.33 | 46.7–46.9 |
| W2R4 (forced on G13C) | 22.63 | — |
| R8 | 23.10 (+3.5%) | 48.9–49.0 (+4.3–4.8%) |
| R2 | 23.15 (+3.7%) | 46.7–46.9 (tie) |
| H2 | 24.46 (+9.5%) | 48.1–48.2 (+2.7–2.9%) |
| LANES=8 (forced on G17C) | — | 47.3–47.5 (+1.0–1.7%) |

gqmm microbench (Inkling expert shapes, 15-run medians):
G13C: lanes8 214.6 > R4 209.3 > R8 203.2 > R2 200.9 > H2 182.6 GB/s.
G17C: default 122.3 ≈ R4 120.7 ≈ R2 118.6 ≈ H2 118.1 > R8 113.9 GB/s
(all within ~7%; an earlier H2=66.5 3-run reading was cold-GPU warm-up
noise — do not quote it).

**Verdict: R8 and H2 lose on both parts. W2R4 is the right G17C default
(the 2026-12-08 W2-on-G17C flip is re-validated; lanes loses ~1.2% there).
Not merged — env-gated probes stay on the unmerged branch; this receipt is
the record so nobody re-tries the same two axes (more loads in flight per
iteration, shorter serial chain) blind.**

## G17C batch-work calibration (7 budgets × 3 rounds × 3 prompts)

5000 → ~52.9 ms/tok (−14%, clearly harmful; splits every token into many
short submits). 40000/80000/100000/150000/200000/uncapped → 46.4–47.0
(all within ~1%, noise). **No knee: the row is not load-bearing on G17C
at this dispatch size.** The current 100000 guess is fine; only a floor
note (≥40000) is defensible — reflected in the encoder.h comment.

## Infrastructure findings

1. **>2 GiB single-buffer binds are not portable.** G13C's driver accepted
   a 2.95 GB storage-buffer binding in one dispatch; M5/daily2 reports
   maxStorageBufferRange = INT32_MAX and rejects it. Anything doing
   one-shot multi-GB tensor binds (benches, big model loads) needs
   chunking under 2 GiB to run on both driver lines.
2. **jw16-built wheels are not portable to M5.** The jw16 (G13C line)
   build of this branch's wheel crashed natively at model load on M5;
   the same branch built natively on M5 ran clean with digests identical
   to the system wheel. Per-host wheel builds are required for cross-part
   A/B — a git bundle + `MLX_OMARCHY_WHOLE_BUNDLE_WHEEL=<whl>` build on
   the target host works.

## Data

G13C: jw16 receipts decode-r8.log, gqmm-r8.log, parity-r8h2.log
(guard-queued rows). M5: receipts shipped to
jw16:~/scratch/w92/m5-leg/receipts-m5/ (decode-m5.log, gqmm-m5.log,
batchwork-m5.log, isolation-system.log, legs-runner.log).

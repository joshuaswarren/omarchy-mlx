# NVFP4 expert-gather W2 variant sweep + G17C batch-work calibration — 2026-12-08

Two related experiments against the Inkling-2-Mini decode path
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
Caveat: lanes8 and W2 produce **different chat-prompt tokens** on both
parts (G13C arm A `5b7cd87b` vs W2 family `2b2603e9`; G17C forced
LANES=8 `5b7cd87b` vs W2 `2138290c`; code/eng digests match). So the
W2-on-G17C default is faster but **not output-neutral** vs lanes8 on
the chat prompt — expected accumulation-order difference, not a bug.

## Decode medians (6 rounds × 3 prompts × 64 tok, ms/token)

| arm | G13C (the 16-inch M1 Max) | G17C (the M5 Max) |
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
short submits). 40000/80000/100000/150000/200000/uncapped → 46.37–47.10
(1.6% spread, noise-level). **No knee: the row is not load-bearing on G17C
at this dispatch size.** The current 100000 guess is fine; only a floor
note (≥40000) is defensible — reflected in the encoder.h comment.

## Infrastructure findings

1. **>2 GiB single-buffer binds are not portable.** G13C's driver accepted
   a 2.95 GB storage-buffer binding in one dispatch; the M5 Max reports
   maxStorageBufferRange = INT32_MAX and rejects it. Anything doing
   one-shot multi-GB tensor binds (benches, big model loads) needs
   chunking under 2 GiB to run on both driver lines.
2. **Wheels built on the 16-inch M1 Max are not portable to the M5 Max.**
   The G13C-line build of this branch's wheel crashed natively at model
   load on the M5 Max; the same branch built natively on the M5 Max ran
   clean with digests identical
   to the system wheel. Per-host wheel builds are required for cross-part
   A/B — a git bundle + `MLX_OMARCHY_WHOLE_BUNDLE_WHEEL=<whl>` build on
   the target host works.

## Data

Summarized raw rows committed beside this file:
`2026-12-08-nvfp4-gather-w2-variants-m5-calibration.rows.jsonl`
(one JSON object per measurement: decode_steady_multi arms per part,
the G17C batch-work sweep, and the gqmm_bank microbench tables,
including per-round token digests).

Provenance:

- **G13C (the 16-inch M1 Max):** wheel
  `0.32.4.dev202612082328+ed03e6ed9e` (branch build, commit
  `ed03e6ed9e`), packaged Honeykrisp ICD, kernel
  7.3.0-2-20261110.1-lab-ARCH. Suite: `decode_steady_multi` 6 rounds ×
  3 prompts × 64 tokens per arm; gqmm_bank 15 runs × 16 calls;
  0-ULP parity pytest 3/3.
- **G17C (the M5 Max):** wheel `0.32.4.dev202612090042+7866bfd58`
  (same branch built natively on the M5 Max, commit `7866bfd58`),
  system Mesa Vulkan ICD (the packaged Honeykrisp ICD declined
  the device and fell back). Suite: `decode_steady_multi` 6 rounds ×
  3 prompts × 64 tokens per arm; gqmm_bank 15 runs; batch-work sweep
  3 rounds × 3 prompts × 64 tokens at 7 budgets.

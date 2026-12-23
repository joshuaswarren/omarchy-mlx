# BEY-05 — jw16 wheel-vs-host ABBA: the 85.5-vs-99.39 "gap" was prompt length, not code

Row BEY-05 follow-up. Question on the table: w70's `receipts/2026-12-09-w70-bey05-abba-4764b4f.md`
measured shipped BEY-05 defaults at **85.50 tok/s** `4B@2048` on wheel `4764b4f` (jw16 boot
`29d59f27`, kernel `7.3.0-2-20261110.1-lab-ARCH`), while the same morning a `b660ab700` wheel
showed **99.39 tok/s** — 151 commits apart. Was there a wheel regression in the window, or was
the difference host-side?

## Answer: neither. It was a prompt-length mismatch; and ctx=2048's residual gap is a host-stack hypothesis, not yet measured.

The 99.39 figure comes from `bench_decode.py` over a **11-token prompt**
(`~/scratch/main/r97/results/20261209T071703Z/baseline-stream.log` on jw16:
`prompt_tokens 11`, `prefill 0.166s`, `decode 99.39 tok/s over 63 tokens`). w70's 85.50 was
`ptok=2048`. Short-context decode reads ~1 MB of KV per step versus ~hundreds of MB at
ctx 2048 — the two cells are not comparable and never were.

Measured on jw16 boot `b8007c71` (`7.3.0-6-2-egpu-ARCH`, mesa-aurora `26.3.0_devel.a47a8a6766b`,
`VK_ICD=asahi_icd.aarch64.json`, harness `dec_cell.py` = greedy `generate_step`, 4-token warmup,
95 timed tokens, one process per leg, `HF_HUB_OFFLINE=1`):

### ptok=11 parity check (3 BABA pairs — 6 legs per arm)

| arm | wheel | tok/s |
|---|---|---|
| vcur-B (shipped) | `9ecfe8e` (≡ main `2ba765904` for G13C) | 100.62 / 100.69 / 100.82 / 100.65 / 100.43 / 100.63 |
| v99-B | `b660ab700` (the R97 wheel) | 99.66 / 99.68 / 99.68 / 99.37 / 99.58 / 99.58 |

(12 legs total; one v99-B line logged with its arm label partially interleaved with a guard
marker but intact `tok_s`/`ids` fields.)

`b660ab700` reproduces its own 99.39-class number on the **new** boot: ~99.59. Current main
exceeds 100 (mean 100.64). No boot-state or wheel regression exists at short context.

### 4B@2048 4-arm wheel comparison — fixed-order rotation, 3 of 4 planned rounds
### (run order `vcur-B, vcur-A, v99-B, v85-B` each round; the GPU-timeout kill
### truncated round 4, so arm ordering is NOT counterbalanced)

| arm | wheel/env | tok/s (mean) |
|---|---|---|
| vcur-B shipped | `9ecfe8e` | **86.11** |
| vcur-B (4764b4f) | w70's wheel | 85.38 |
| v99-B | `b660ab700` | **82.62** — the R97 wheel is the *slowest* arm at ctx 2048 |
| vcur-A (BLK4 only) | `9ecfe8e` + `MLX_OMARCHY_SDPA_G13C_BLK=4` | 86.02 |

The 151-commit window `b660ab700 → 9ecfe8e` reads **+4.2%** at ctx 2048 on this boot — an **uncounterbalanced estimate**: the rotation ran every arm in fixed order and stopped after round 3, so drift/thermal ordering effects are not canceled. The qualitative ranking (v99 slowest, no wheel regression) is robust to that; the exact percentage is not.

### 4B@2048 shipped-vs-pre corrected ABBA (3 pairs, `9ecfe8e`)

A arm = `MLX_OMARCHY_SDPA_G13C_BLK=4` **and** `MLX_OMARCHY_LM_R2S32=0` (true pre-state:
restores the R2S16-midsb lm_head chain). An earlier draft arm used `MLX_OMARCHY_LM_R2S16=0`
which suppresses the *old* path and does not revert the new one — that arm is discarded.

| cell | B shipped | A pre-state | delta |
|---|---|---|---|
| 4B@2048 | 85.93–86.24 (≈86.11) | 86.20–86.37 (≈86.29) | **−0.2% (A>B, inside noise)** |
| 4B@512  | 95.48–95.55 | 94.93–95.19 | +0.45% (B>A) |
| 9B@2048 | 53.38–53.76 | 53.48–53.64 | ≈ parity |

Every leg emits identical greedy digests per cell: `047c270fb3c53aae` (4B@2048),
`7b2a1fdfad969cea` (4B@512), `d288934689340478` (9B@2048), `ccda19f9b16e7100` (4B@11).
GPU-TIMEOUTS delta 0 during the logged window; the run's one `xe` Timedout-job pair
(seqno 4627/4628, 08:01:34Z, warmup compile on the B60 `xe` channel) recovered and 12 clean
cells followed — retirement hold released with `gpu_queue_supervisor release` evidence.

## Conclusions for the row

1. **All BEY-05 code pieces are merged and hold**: SDPA BLK=8 (#1390), lm_head R2S32W2 (#1942),
   plus #2063/#2079/#2083/#2088/#2091/#2094/#2110. On this host stack they are parity-to-+0.4%
   vs the reverted chain — the larger gains quoted on those PRs were measured on the
   `7.3.0-2-lab` + unified-Mesa stack and do not transfer to `7.3.0-6-egpu` + aurora-devel
   Mesa. The wiring remains correct to keep (zero-regression, bit-exact digests).
2. **`>100 tok/s` is only real at short context on this host**: ptok=11 hits 100.64 on current
   main. At `4B@2048` the wheel-side ceiling on this boot is ~86 vs the 96–99 quoted in the
   `#1135`-era stack (`7.3.0-2-lab` + unified Mesa). **Hypothesis**: the ~12% long-context
   delta sits in kernel/Mesa rather than `mlx-omarchy` source. Preliminary but
   VOID-contaminated support: the separating cell (pre-#1135 wheel `c1af0b1`, Nov-24, predates
   the Nov-27 `#1135` merge, vs `9ecfe8e` at 4B@2048 on `b8007c71`) was attempted **three
   times** and every run hit `VOID-FOREIGN` (foreign-used=2, =2, =3 — other lanes' GPU jobs on
   this shared host). Each attempt still logged ~1 complete BABA pair with identical token ids
   `047c270fb3c53aae`, and all three are consistent — era1: old-B 86.07 / 86.13 / 86.11 vs
   vcur-B 85.88 / 86.12; era2: old-B 85.94 vs vcur-B 85.83 / 86.03; era3: old-B 85.48 vs
   vcur-B 85.58 / 85.38. Parity at ~86 across three independent contaminated runs is the
   expected signature of a host-stack residual, but all runs are contaminated and truncated;
   this hypothesis must not be treated as measured until a clean uncontaminated run lands.
3. **Measurement hygiene**: any future "regression" claim must quote `prompt_tokens` (or ptok)
   next to the rate. An 11-token-prompt decode rate and a 2048-token-prompt decode rate differ
   by ~15% on identical code.

## Provenance / artifacts on jw16

- `~/scratch/wAY-bey05-2/receipt-abba.log` — 4-arm wheel rotation, fixed order, 3 of 4 rounds (4B@2048)
- `~/scratch/wAY-bey05-2/receipt-abba2.log` — corrected B-vs-A ABBA + guards
- `~/scratch/wAY-bey05-2/receipt-shortctx.log` — ptok=11 parity check
- `~/scratch/wAY-bey05-2/run-era{,2,3}.sh` → `receipt-era{,2,3}.log` — era-separating cell ×3, all VOID-FOREIGN (Conclusion 2)
- `~/scratch/wAY-bey05-2/{run-abba,run-abba2,run-shortctx}.sh`, `dec_cell.py`
- venvs: `venv-v99` (b660ab700), `venv-vcur` (9ecfe8e), `~/venvs/w70-bey05` (4764b4f),
  `~/venvs/w7w-2085` (c1af0b1, pre-#1135 era)

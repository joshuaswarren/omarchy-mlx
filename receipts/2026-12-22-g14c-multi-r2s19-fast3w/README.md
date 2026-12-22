# M2 Max (G14C) decode: Multi R2S19W2Fast3w (608-thread/38-col) loses ~1.5% to its 256-thread sibling

Receipts-only; no code change. Last untested env arm of the G14C
multi-matvec sweep (CARD-QUEUE row "G14C multi-matvec kernel
efficiency"). Sibling of
`receipts/2026-12-18-g14c-multi-r2s31-r2s16off-falsified.md`, which
closed every other arm; this measures the one pick never run on G14C:
`QmmVecQ4MultiSubgroupBF16R2S19W2Fast3w` — the 608-thread / 38-cols-per-WG
sibling of the 256-thread / 16-col `R2S8W2Fast3w`, same UPFIFO+MULTI_3W
code path and in-slot per-column reduction tree (0-ULP identical by
construction, verified below).

Same harness: `SiddhJagani/Qwen3.8-2B-mlx-4Bit` (`0867d98b`), raw prompt
"What is the capital of France?", greedy 32 tokens, `flock -w 600` GPU
lock, `MLX_DISABLE_COMPILE=1`, release wheel `+57cb4069`, box on
`7.3.0-2-20261110.1-lab-ARCH`.

## Reaching the arm on G14C

The R2S19 pick only fires on top of the `R2S8W2Fast3w` base
(`primitives.cpp` `kernel == ...Fast3w` upgrade at the 608-gate), and on
G14C four envs are required to land on that base — G14C is deliberately
absent from `qmm_fast_only_default_part` (the non-upfront fast path is a
RADV/G13x pick), so `MLX_OMARCHY_QMM_FAST_ONLY=1` must force it:

```
MLX_OMARCHY_MULTI_R2S16=0    # off the R2S16W2UpfrontFast3M default
MLX_OMARCHY_Q4_UPFRONT=0     # off the R2S8W2Upfront -> UpfrontFast path
MLX_OMARCHY_QMM_FAST_ONLY=1  # force R2S8W2 -> R2S8W2Fast3w on G14C
MLX_OMARCHY_MULTI_3W_R2S19=1 # Fast3w -> R2S19W2Fast3w (the arm)
```

## Engagement + exactness

`check-qmm-multi-3w-r2s19-exact.py` under the four-env stack, 24
randomized qkv trials (N=4096+1024+1024, K=2560), `TRACE_DISPATCH`
gx-verified:

    off gx=384 x24; on gx=162 x24; elements=147456 bit_diffs=0   PASS

The pick engages on G14C (gx 384 -> 162 per fused-qkv dispatch) and is
bit-identical to the sibling — not just on G18G where it is default-on.

## Sibling ABBA — R2S19W2Fast3w vs R2S8W2Fast3w, 10 pairs

ABBA legs, `ids_sha256_16` = `d2911863770a7bee` on all 40 legs
(raw log: `abba-sibling.log`):

| pair | A (R2S8W2Fast3w) | B (R2S19W2Fast3w) | B−A |
|---|---|---|---|
| 1 | 163.90 / 163.23 | 159.30 / 161.40 | −1.97% |
| 2 | 162.61 / 163.73 | 162.42 / 158.94 | −1.53% |
| 3 | 164.64 / 163.16 | 163.78 / 163.12 | −0.27% |
| 4 | 162.57 / 162.50 | 160.88 / 161.21 | −0.92% |
| 5 | 164.49 / 163.38 | 162.55 / 162.22 | −0.94% |
| 6 | 164.31 / 164.42 | 146.68 / 162.00 | −6.11% (B1 outlier) |
| 7 | 162.19 / 163.87 | 157.48 / 163.03 | −1.70% |
| 8 | 165.02 / 164.25 | 161.83 / 161.02 | −1.95% |
| 9 | 160.14 / 160.00 | 160.45 / 157.97 | −0.54% |
| 10 | 164.11 / 162.81 | 159.58 / 156.80 | −3.23% |

Leg medians: A **163.56** vs B **161.12** tok/s — **−1.5%**, 10/10 pairs
negative, no sign flips. Excluding the pair-6 B1 outlier the median pair
delta is ≈ −1.6%. Falsified: the wider 608-thread tile does not pay on
G14C — consistent with the established mechanism (a memory-parallelism
ceiling at the grid level; coarsening to fewer, fatter WGs trades away
independent workgroups, it does not add lanes).

## Context legs — vs the shipped default

The Fast3w base itself (forced via `QMM_FAST_ONLY=1`) is a wash against
the shipping default `R2S16W2UpfrontFast3M` — 6-pair ABBA
(`default-vs-fast3w.log`): F median 162.63 vs D 162.74 (−0.1%, mixed
signs, no pair separation). So `QMM_FAST_ONLY` alone is not a
default-change candidate on G14C either. R2S19 vs default, 3 interleaved
legs (`default-vs-r2s19.log`): 160.6 vs 160.9 — wash, but the sibling
result above shows the arm still carries its ~1.5% handicap; the
Fast3w-path gain and the R2S19 loss roughly cancel.

## Env-variant screen — final state

| arm | result |
|---|---|
| `MULTI_3W_R2S19=1` (608-thr/38-col) | **−1.5% (10-pair ABBA, 0 bit diffs)** |
| `MULTI_3M_R4S8=1` | −1.7% (10-pair ABBA) |
| `MULTI_3M_R2S32=1` | −1.1% |
| `MULTI_3M_R2S31=1` | −1.0% (non-native shapes) |
| `MULTI_R2S32=1` | wrong results (all-zero tokens; GFX1201 probe arm) |
| `MULTI_UPFAST_P2=1` | −4.2% (10-pair ABBA) |
| `MULTI_R2S16=0` | wash — default confirmed |
| `QMM_FAST_ONLY=1` (Fast3w base) | wash vs default |
| `QMM_GEOM` probes | −5 to −8% or wash |
| `GDN_INPROJ_BA_FOLD` (fast twin) | −2.6% (structural) |
| `GDN_DVSPLIT` / `SG32_FAST=0` | −1.2% / −2.1% |
| ResNorm / Swiglu / word arms | wash |

Every compiled env-selectable multi arm has now been measured on G14C.
All larger-tile variants lose (S19, S31, S32, R4S8, P2); the ~146 GB/s vs
272 GB/s (lm_head) Multi efficiency gap is confirmed kernel-redesign
territory — specifically the per-member weight-base coalescing break,
not a schedule pick. A true R1 multi build does not exist; nothing at
the env layer remains.

Lane: w7W | Model: devin/swe-2-high

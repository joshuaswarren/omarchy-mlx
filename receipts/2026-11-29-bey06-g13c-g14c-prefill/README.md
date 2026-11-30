# BEY-06: G13C (M1 Max) & G14C (M2 Max) prefill beyond parity

Date: 2026-11-29. Hosts: jw16 (Apple M1 Max, `G13C`, 38 GPU cores) and
m2 (Apple M2 Max, `G14C`, 38 GPU cores), Honeykrisp ICD.
Confirm wheels `mlx_omarchy-0.32.4.dev202611300039+686444f27` (jw16),
`+202611300041+686444f27` (m2); screen wheels `+3a1588eda` (both hosts).
Models: `mlx-community/Qwen3-4B-Instruct-2507-4bit` (dense, causal-flash
eligible: head_dim 128, GQA repeats 4), `mlx-community/Qwen3.5-4B-MLX-4bit`,
`mlx-community/Qwen3.5-9B-MLX-4bit` (hybrids, head_dim 256 — geometry
cells only; the flash route never qualifies).

Prompt ctx = 512 / 2048 / 4096 (prompt_tokens 524 / 2060 / 4098+);
prefill_tps = prompt_tokens / time-to-first-token; 8 greedy decode
tokens; `ids_sha256_16` digest per leg. Every cell × model × ctx
bucket in both rounds produced a single digest — all arms bit-exact.

## What landed (`686444f27`)

| Change | Before | After | Basis |
|---|---|---|---|
| `qmm_coopmat_pref64_m` (new, `qmm_prefill_select.h`) | G13C/G14C always pick 128sg8-K64 at M>=256 | prefer 64sg4-K64 when `matrix_m < 1024` | screen + confirm below |
| `MLX_OMARCHY_QMM_COOPMAT_P64_M` | — | env override of the bound (0 restores shipped pick) | confirm arm A |
| `sdpa_causal_flash_tail` | G13C only, any ragged k_len | G13C+G14C, ragged k_len only when `k_len <= 1024` | tail cells below |
| `sdpa_causal_flash_heads2_requested` | env-only (`heads2` forces) | unchanged — `3a1588eda`'s default-on was reverted | h2 cells below |

## Screen (3-pair ABBA, env arms on the `3a1588eda` wheel)

geo64 = forced `MLX_OMARCHY_QMM_COOPMAT_ROWS=64sg4` vs default 128sg8;
h2 = `MLX_OMARCHY_SDPA_FLASH_KV=heads2` vs default; tail =
`MLX_OMARCHY_SDPA_CAUSAL_FLASH_TAIL=0` (composed) vs new G14C tail
default; old = all-off vs `3a1588eda` defaults. Medians, prefill tps.

```
jw16 geo64 Qwen3-4B      : ctx512 +6.1% | ctx2048 +0.8% | ctx4096 -0.7%
jw16 geo64 Qwen3.5-4B    : ctx512 +9.2% | ctx2048 -5.7% | ctx4096 -2.2%
jw16 geo64 Qwen3.5-9B    : ctx512 +8.7% | ctx2048 +2.2% | ctx4096 +3.9%
m2   geo64 Qwen3-4B      : ctx512 +4.3% | ctx2048 -7.6% | ctx4096 -5.3%
m2   geo64 Qwen3.5-4B    : ctx512 +3.4% | ctx2048 -5.7% | ctx4096 -4.8%
m2   geo64 Qwen3.5-9B    : ctx512 +3.1% | ctx2048 -9.0% | ctx4096 -8.6%
jw16 h2    Qwen3-4B      : ctx512 -0.6% | ctx2048 -3.9% | ctx4096 -7.4%
m2   h2    Qwen3-4B      : ctx512 -1.0% | ctx2048 +0.3% | ctx4096 -3.2%
m2   tail  Qwen3-4B      : ctx512 +3.9% | ctx2048 -2.0% | ctx4096 -0.5%
jw16 tail  Qwen3-4B      : ctx512 +2.7% | ctx2048 -3.4% | ctx4096 +0.4%
                         (separate 3-pair isolation cell, TAIL=0 vs on)
m2   old   Qwen3-4B      : ctx512 +2.1% | ctx2048 -5.3% | ctx4096 -0.4%
```

Read: 64sg4 wins at M=511 on every model and both hosts (+3.1..+9.2%)
and loses at M>=2047 on G14C (-5.7..-9.0%, beyond the confirmed noise
floor) — crossover between 511 and 2047, gate at <1024. heads2 never
pays on Max parts (-7.4% G13C ctx4096): stays env-only. The tail twin
wins at k_len=511 (+3.9/+2.7%) and loses at 2047 (-2.0/-3.4%) on both
hosts — shipped G13C unconditional tail was already a ~3% regression at
ctx2048; the k_len<=1024 gate removes it and adds G14C under the same
bound. `old` confirms unconditional landing would regress ctx2048 by
-5.3%.

## Confirm (5-pair ABBA on `686444f27`, fresh wheel)

geo cell: A = `MLX_OMARCHY_QMM_COOPMAT_P64_M=0` (shipped pick) vs
B = noop (new gate). tail cell: A = `MLX_OMARCHY_SDPA_CAUSAL_FLASH_TAIL=0`
(composed) vs B = noop (gated tail). 4B dense model for tail (the only
flash-eligible model in the set). Medians; `w` = per-pair B wins;
all digests identical (EXACT).

### geo — jw16 (G13C)

| Model | ctx | A med (range) | B med (range) | d | w |
|---|---|---|---|---|---|
| Qwen3-4B | 512 | 575.0 (501.2-576.1) | 613.2 (511.3-620.5) | +6.6% | 3/5 |
| Qwen3-4B | 2048 | 641.2 (632.5-645.0) | 635.7 (624.8-639.1) | -0.9% | 1/5 |
| Qwen3-4B | 4096 | 592.0 (589.8-592.4) | 587.1 (585.5-598.8) | -0.8% | 1/5 |
| Qwen3.5-4B | 512 | 487.0 (465.1-488.0) | 502.5 (484.3-512.6) | +3.2% | 5/5 |
| Qwen3.5-4B | 2048 | 612.2 (542.7-620.9) | 573.3 (539.3-617.4) | -6.4%* | 1/5 |
| Qwen3.5-4B | 4096 | 631.5 (582.6-639.9) | 587.1 (584.1-634.5) | -7.0%* | 1/5 |
| Qwen3.5-9B | 512 | 282.3 (281.0-286.7) | 316.8 (303.4-320.2) | +12.2% | 3/3 |
| Qwen3.5-9B | 2048 | 332.5 (330.2-334.6) | 326.3 (325.8-327.2) | -1.9%* | 0/3 |
| Qwen3.5-9B | 4096 | 340.0 (338.2-343.1) | 339.1 (338.8-339.5) | -0.2%* | 1/2 |

### geo — m2 (G14C)

| Model | ctx | A med (range) | B med (range) | d | w |
|---|---|---|---|---|---|
| Qwen3-4B | 512 | 698.9 (696.2-703.1) | 733.6 (727.8-734.6) | +5.0% | 5/5 |
| Qwen3-4B | 2048 | 854.3 (794.3-865.6) | 821.8 (809.2-868.0) | -3.8%* | 3/5 |
| Qwen3-4B | 4096 | 770.1 (721.1-800.5) | 726.5 (718.1-799.2) | -5.7%* | 1/5 |
| Qwen3.5-4B | 512 | 605.0 (603.4-608.8) | 626.0 (624.5-629.3) | +3.5% | 5/5 |
| Qwen3.5-4B | 2048 | 791.1 (769.6-795.2) | 778.4 (763.7-797.3) | -1.6%* | 2/5 |
| Qwen3.5-4B | 4096 | 803.8 (771.2-832.8) | 798.2 (767.5-824.4) | -0.7%* | 2/5 |
| Qwen3.5-9B | 512 | 391.2 (389.7-391.8) | 403.3 (402.9-403.9) | +3.1% | 4/4 |
| Qwen3.5-9B | 2048 | 475.0 (451.0-477.6) | 476.5 (457.7-479.9) | +0.3%* | 3/4 |
| Qwen3.5-9B | 4096 | 489.8 (461.5-490.2) | 490.3 (473.1-491.1) | +0.1%* | 3/4 |

`*` ctx>=2048 rows run identical dispatch in both arms (the gate only
fires below M=1024; the screen's geo64-vs-default deltas at 2048/4096
prove the pick differs there, so `matrix_m` is the full prompt length —
no chunking). These deltas are leg noise: concurrent lane work on both
hosts during the round inflated variance to +-10% on the worst buckets
(m2 4B ctx4096 range 718-800).

### tail — both hosts (Qwen3-4B dense only)

| Host | ctx | A med (range) | B med (range) | d | w |
|---|---|---|---|---|---|
| jw16 | 512 | 545.3 (532.9-597.7) | 588.4 (553.5-619.7) | +7.9% | 4/5 |
| jw16 | 2048 | 593.9 (580.0-636.4) | 602.1 (588.5-638.1) | +1.4% | 3/5 |
| jw16 | 4096 | 550.7 (546.1-585.8) | 552.7 (549.6-586.5) | +0.4% | 3/5 |
| m2 | 512 | 700.9 (698.7-701.4) | 729.0 (724.3-732.1) | +4.0% | 5/5 |
| m2 | 2048 | 859.8 (838.5-862.7) | 854.4 (832.6-859.3) | -0.6% | 0/5 |
| m2 | 4096 | 776.4 (769.9-783.0) | 771.0 (767.9-774.8) | -0.7% | 1/5 |

tail ctx>=2048 rows are also identical dispatch (ragged k_len > 1024
refuses the tail twin in arm B, matching arm A's composed route): the
unconditional-tail losses measured in the screen (-2.0/-3.0% at 2048)
are gone by construction.

## Methodology

`/tmp/bey06-abba/bey06_abba.sh` + `bey06_prefill_leg.py` on each host:
ABBA pair ordering (odd pairs A,B; even B,A), fresh python process per
leg, `gpu-turn` queue serialisation. Both hosts deliver an external
transient SIGTERM to the gpu-turn wrapper mid-leg (root-caused to a
foreign pid; not systemd — `busctl monitor` shows no StopUnit), whose
watchdog then stops the leg scope. Legs trap and eat the cgroup SIGINT
via a `sigtimedwait` thread and finish all RESULTs; the harness counts
a leg when >=3 RESULT lines landed regardless of rc. A few 9B legs on
each host were lost to the SIGKILL escalation anyway — every reported
bucket retains >=3 pairs.

## Verdict

Ship `686444f27`. On both Max parts: 64sg4-K64 wins prefill below
M=1024 (+3.1..+12.2% across 3 models, bit-exact) and the k_len<=1024
tail gate keeps the +4..+8% ctx512 flash-twin win while removing the
measured -2..-3% regression the unconditional tail imposed at
ragged >=2048 (including the already-shipped G13C loss). heads2 KV
amortization stays env-only: wash-to-loss (-7.4%) on Max parts.

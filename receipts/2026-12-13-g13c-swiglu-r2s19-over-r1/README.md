# G13C: prefer SwiGLU R2S19W2Fast over R1S8W2 at N % 1216 == 0 (BEY-05)

## Context

BEY-05 row: push M1 Max (G13C) Qwen3-4B-4bit ctx2048 decode past
100 tok/s (reference 99.49 on #1135). Decode is ~97% GPU-bound on the
16-inch M1 Max Borealis box (11.7 ms GPU vs 11.36 ms median wall per
token). Kernel split per token: SwigluBF16R1S8W2Fast 3.87 ms,
ResNormBF16R2S10W2VecFast 3.36 ms, SdpaDecodeOnlineRopeSg32 G13CB8
2.21 ms, MultiSubgroup R2S16W2UpfrontFast3M 1.42 ms, lm_head
R2S32W2FastB1 0.64 ms.

The dispatch order checks R2S16 (N % 1024) before the R1 arm but never
checks R2S19 (N % 1216), so Qwen3-4B N=9728 always took R1S8W2 even
though R2S19W2Fast is the G13C-tuned winner for that width (256 WGs =
8.00 exact waves on 32 cores, 2.375x fewer X L1 reads).

## Measurement (16-inch M1 Max, Borealis, wheel +diag.afd660bba)

Qwen3-4B-4bit, prompt-tokens 2048, 64 generated tokens, interleaved
A/B via MLX_OMARCHY_SWIGLU_R1 unset (A = R1S8W2) vs =0 (B = R2S19):

| arm | ms_tok_med runs | median | decode tok/s |
|-----|-----------------|--------|--------------|
| A R1S8W2 | 11.40, 11.39, 11.43 | 11.41 | ~87.7 |
| B R2S19  | 10.98, 10.98, 10.99 | 10.98 | ~91.1 |

+3.7% decode ms/tok, 3/3 pairs, greedy toksha c1d13eaf6e49070c
identical on every arm (token-exact greedy IDs).

Regression arms in the same session (same box, same wheel, same
env-emulated route):

**4B ctx512** (Qwen3-4B-4bit, prompt-tokens 512, interleaved A/B):

| arm | ms_tok_med runs | median | delta |
|-----|-----------------|--------|-------|
| A R1S8W2 (default) | 10.30, 10.31 | 10.31 | - |
| B R2S19 (SWIGLU_R1=0) | 9.90, 9.92 | 9.91 | +3.9% |

toksha 8eab7d492a57a0c1 identical on every leg (token-exact greedy
IDs). ctx512 also improves, not "unchanged" — corrected vs the first
PR-body wording.

**9B ctx2048** (Qwen3.8-9B-4bit, prompt-tokens 2048, interleaved A/B):
swiglu N=12288 is not % 1216 so the new gate does not fire; both arms
run R1.

| arm | ms_tok_med runs | median | delta |
|-----|-----------------|--------|-------|
| A default | 17.22, 17.27 | 17.25 | - |
| B SWIGLU_R1=0 | 17.24, 17.25 | 17.25 | ~0.0% |

toksha a00e6fc1527f45ee identical on every leg.

## Provenance

The numbers above were measured on wheel
`mlx_omarchy-0.32.4.dev202612130819+diag.afd660bba` (Dec-12 main
afd660bba, pre-change) via `MLX_OMARCHY_SWIGLU_R1=0`, which reproduces
the new default's kernel pick (R2S19W2Fast) without the patch — the
measured route and the shipped route dispatch the same kernel on the
same shape gate.

### Exact-head env-unset verification (wheel +diag.4259fb2)

Wheel `mlx_omarchy-0.32.4.dev202612130841+diag.4259fb2cd2464fbdd77137e679096196009b7cfd`
built on the G13C box at exact PR head 4259fb2cd, run with the swiglu
env unset (the shipped default):

- `QmmVecQ4SwigluBF16R2S19W2Fast` dispatched x2571 over 64 decode
  tokens (zero `QmmVecQ4SwigluBF16R1S8W2*` dispatches).
- Unprofiled run: `ms_tok_med` 10.97 — matches the env-emulated R2S19
  arm (10.98 median).
- Greedy toksha `c1d13eaf6e49070c` — identical to every measured arm
  (token-exact greedy IDs).

Adjacent probes (env, same box): SDPA BLK=6 is NOT token-exact
(toksha a67535d0a78d10bb vs c1d13eaf6e49070c) - excluded;
RESNORM_D2560_R2S19_VEC=1 neutral (10.96 vs 10.95 ms); lm_head
R2S32W2 already default (prior BEY-05 land).

## Change

primitives.cpp dispatch_quantized_gemv_group: add an R2S19 arm before
the R1 arm, mirroring the existing R2S16-before-R1 gate (G13C/G13D
only via the part table, plus sg32/WG>=608 caps). The preference is
resolved by the pure qmm_swiglu_r2s19_want (device.h): a forced
MLX_OMARCHY_SWIGLU_R1 keeps R1, MLX_OMARCHY_SWIGLU_R2S19=0 still opts
out. Route/env controls are pinned by the committed capsim case
"capsim g13c swiglu r2s19 prefers over r1" in
tests/omarchy/test_capability_simulation.cpp.

## Status vs target

4B@2048 decode 87.7 -> 91.1 tok/s (median). Short of the 100 tok/s
bar; remaining gap is resnorm (3.4 ms) + SDPA (2.2 ms) + multi
(1.4 ms) with no untried bit-exact sibling found yet.

# RTX 5060 Ti decode fast-path admissions: +3.7% e2e, bit-exact

Date: 2026-12-11. Device: NVIDIA GeForce RTX 5060 Ti 16 GB on
Thunderbolt, NVIDIA driver 620.73.04
(`VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json`,
`MLX_OMARCHY_ALLOW_NON_APPLE=1`). Host: a 16-inch M1 Max under Linux
(aarch64), headless. Model:
`~/models/Qwen3.8-9B-mlx-4Bit` (hybrid qwen3_5, 4-bit g64, bf16
activations). Bench: `scripts/bench_decode.py --tokens 64 --temp 0`,
raw prompt of 482 tokens. GPU runs serialized under
`/tmp/m1-gpu.lock`.

## Question

Every fast decode path this project tuned on Apple/RADV parts is
device-name gated away from NVIDIA, so the 5060 Ti decoded on the
generic R2S8W2-family tiles. Which of the env-screenable fast paths
are bit-exact wins here, and what is the stack worth end to end?

## Verdict

Admit the part to five defaults, worth +3.7% e2e decode in a matched
4-pair ABBA with identical greedy ids on every leg and base
(72.37 -> 75.04 tok/s median). Sixteen of sixteen legs bit-exact;
every B leg above every A leg. `MLX_OMARCHY_WORD_B1` was in the
screened env stack but verified a no-op on this model (the vocab head
kept `QmmVecQ4WordSubgroupBF16R2S8W2` in the dispatch profile), so it
is not admitted.

## Method

Env-forced arms on one wheel (`mlx_omarchy
0.32.4.dev202612101853+diag.d01f14f`), so the dispatch deltas are
runtime-equivalent to the admissions. ids digest verified both per
leg and by a paired base-vs-combo run on the same prompt: base
`803d89483e599f2b` == combo `803d89483e599f2b`.

Admissions (env that screens each gate -> function):

- `MLX_OMARCHY_MULTI_R2S16` -> `qmm_g14c_multi_r2s16_default_part`
- `MLX_OMARCHY_RESNORM_VEC4` -> `qmm_resnorm_vec4_default(name, row)`
  at `row_length == 4096` (the model's hidden width; unmeasured
  widths keep the generic tile)
- `MLX_OMARCHY_SWIGLU_R2S16` -> `qmm_swiglu_r2s16_default_part`
  (N % 1024 gate already; the model's intermediate N=12288)
- `MLX_OMARCHY_QMM_FAST_ONLY` -> `qmm_fast_only_default_part`
- `MLX_OMARCHY_G14C_FAST_ONLY` -> `qmm_g14c_fast_only_default_part`

## ABBA (4 interleaved pairs, same prompt)

A = shipped defaults, B = combo above.

| Pair | A dec t/s | B dec t/s | ids |
|---|---:|---:|---|
| 1 | 72.3 | 74.9 | identical |
| 2 | 72.4 | 75.1 | identical |
| 3 | 72.5 | 75.2 | identical |
| 4 | 72.4 | 74.9 | identical |

Median 72.37 -> 75.04 = +3.7%. ids `803d89483e599f2b` on all 8 runs.

## Screened and excluded (all bit-exact unless noted)

Neutral: `LM_R2S16`/`LM_R2S32` (engage the head kernel but e2e-flat),
`RESNORM_SPEC`, `SWIGLU_R2S32`, `MULTI_4M_R2S15`, `SDPA_G13C_FAST`,
`SDPA_HD256_FAST`, `FUSED_GEMV`, `FUSED_TRIO`, `NORM_APPLE_128`,
`GDN_RECUR32`, `SDPA_OUTGATE`, `GREEDY_WORD`, `MULTI_3M_R2S31`,
`MULTI_3W_R2S19`. Slower: `BATCH_WORK` 80k/160k/320k/640k (-4..-9%),
`Q4_UPFRONT`, `Q4_TOP1_GEMV`, `QMM_EPILOGUE_GEMV`, `QMM_FUSED_Q4`,
`NORM_PAIR128`, `PROLOGUE_NORM`, `ROPE_NORM_PAIR*`, `RESNORM_R2S32`,
`RESNORM_D4096_*`, `GDN_DECODE_COALESCED`, `WAVE_SCHED`,
`VOCAB_TAIL_CHUNKED`, `DEFER_TOKENS=0`, `WORD_R2S4`. Diverges ids
(not bit-exact): `GDN_COALESCED`. Known-broken, untouched:
`MULTI_R2S32` (S32 build under bisect).

## Scope note

These are decode-GEMV tile selections; prefill routes are governed
separately (the CMAT16 min-m admission covers prefill). Single-slot
greedy decode only.

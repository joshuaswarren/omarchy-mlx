# G16G (Apple M4): structural decode/prefill profile + env-gate exhaustion — no >10% cell

2026-12-12, w7W lane. Board: `m4base14` (MacLab V2, Apple M4 G16G B0,
7.42 GiB client heap). Model: `SiddhJagani/Qwen3.8-2B-mlx-4Bit`
(snapshot 0867d98b). Harnesses: `scripts/defer_commit_abba.py`
(env-forced, decode) + `/root/calib/abba.py` (4-pair interleaved,
pp_tps + gen_tps + greedy sha per leg) on wheel
`0.32.4.dev202612120152+f7c556d` (`verified=match` every leg);
dispatch-level profile on `+diag.2041b25` built on-box via
`scripts/build-wheel.sh --diagnostics` (`MLX_OMARCHY_GPU_PROFILE`
+ `scripts/profile_generate.py` + `scripts/profile_analyze.py`).

## 1. Env-gate screen — 8 un-admitted knobs, all flat

3-cycle env-forced ABBA each (`--a 0 --b 1`, decode tok/s,
`ids_sha256_16 c5e14963e85862bd` identical on every leg):

| knob | speedup |
|------|---------|
| MLX_OMARCHY_RESNORM_D2560_R2S10 | 1.000x |
| MLX_OMARCHY_RESNORM_VEC | 1.000x |
| MLX_OMARCHY_PROLOGUE_NORM | 1.000x |
| MLX_OMARCHY_QMM_FAST_ONLY | 0.999x |
| MLX_OMARCHY_SWIGLU_R1S4 | 0.999x |
| MLX_OMARCHY_SDPA_G13C_FAST | 1.000x |
| MLX_OMARCHY_MULTI_R2S16 | 1.000x |
| MLX_OMARCHY_QMM_PAD_ROWS | 1.000x |

Combined with w95's r3 10-cell suite (receipts/2026-12-12-w95-g16g-rsi1-r3),
the G16G un-admitted env surface on the 2B workload is fully screened —
every cell flat, every cell bit-exact.

## 2. Prefill route checks — the G17S row-chunking wall does not hit G16G

- `MLX_OMARCHY_QMM_COOPMAT_ROWS=32` (the w95 G17S cut, +5.8% pf512 there):
  decode ABBA 1.000x; prefill ABBA (abba.py, 4 pairs) A pp med ~559.5 vs
  B ~559.0 — flat. The instrumented profile shows G16G already dispatches
  `QmmPrefillCoopmatM16BF16Xbf16FullN` (M16 tile) on the fallback shapes,
  not the 128-row SG8 tile that loses on G17S — no 128-row wall exists
  to reclaim on this part.
- `MLX_OMARCHY_QMM_BF16W=1` (two-pass dequant+matmul): 1.000x decode —
  the capability-default single-kernel coopmat route holds.

## 3. Dispatch-level decode profile (diag wheel, 32 tokens)

- 260 dispatches/token in 2 submissions (241 + 19); GPU busy in the
  decode window ~fully occupied; 162 barriers emitted/token
  (38.8% already skipped by gated-barriers); dependency proxy says only
  ~32% of consecutive pairs fully disjoint — most barriers load-bearing.
- Kernel shares of decode GPU time:
  `QmmVecQ4WordSubgroupBF16R2S4W2FastB1` 44.2% (134/tok, the Q4 GEMV
  body — this IS the work, no alternative tile wins);
  `QmmVecQ4ResNormVec4BF16R2S16W2Fast` 19.6% (51/tok; R2S10/R2S19
  variants measured flat in §1);
  `QmmVecQ4WordSubgroupBF16R2S32W2FastB1` 16.8% (vocab head, 1×2.58ms/
  tok — already the +8% admitted `qmm_lm_r2s32` pick; midsb fallback is
  G13C-only and measured inferior there);
  `GatedDeltaDecodeConvNormBF16Sg32Fast` 2.8% (coalesced GDN, admitted).

## Verdict

G16G decode is at its bandwidth/dispatch-geometry wall: the three
kernels holding >80% of GPU time are each already on their measured-best
variant. No gate flip remains that clears +2%; a >10% move needs new
kernel work (e.g., fusing the resnorm epilogue into the GEMV chain or
cutting the ~110 non-proxy-proven barriers/token), not an admission.
Leave m4base14 calibrated as-is.

Author-Model: devin/swe-2

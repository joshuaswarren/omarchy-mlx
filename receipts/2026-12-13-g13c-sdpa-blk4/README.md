# G13C decode SDPA: BLK=4 default at k_len>=1024 (BEY-05 re-measurement)

16-inch M1 Max (G13C), Borealis ICD, wheel `+diag.4259fb2` (post-#2299
code — the arm under test predates this PR by env flip only).

## Why

`sdpa_g13c_blk_setting` routes k_len>=1024 to
`SdpaDecodeOnlineRopeSg32BF16Hd128G13CB8` on G13C/G13D and `G13CB4`
everywhere else. The B8 carve-out cites a +0.5% Honeykrisp-era
measurement. B4 is also the 1-bf16-ULP-exact tile vs the baseline
kernel; B8 drifts up to 2 bf16-ULP (test bound). A same-box
re-measurement on Borealis flips the speed order, so B4 is both
faster and tighter.

## 4B ctx2048 interleaved A/B (A=default B8, B=`MLX_OMARCHY_SDPA_G13C_BLK=4`)

| pair | A ms/tok | B ms/tok | winner |
|------|----------|----------|--------|
| 1    | 10.95    | 10.95    | tie    |
| 2    | 10.98    | 10.89    | B      |
| 3    | 10.97    | 10.89    | B      |

Medians 10.97 vs 10.89 = **+0.7%** for B4. toksha
`c1d13eaf6e49070c` identical on every arm.

## Regression legs

- 4B ctx512 (k_len 511 < 1024 -> B2 route either way; forced-B4 arm
  also measured): 9.90 vs 9.92 ms/tok, toksha `e8340de374a11908`
  identical — unaffected by construction and measured.
- 9B ctx2048: 17.27 vs 17.24 ms/tok (neutral), toksha
  `a96317fff67a7f89` identical.

## Falsified this session (same wheel, ctx2048, toksha identical)

- `MLX_OMARCHY_RESNORM_D2560_R2S19=1`: 11.62/11.63 ms/tok (-6%)
- `MLX_OMARCHY_RESNORM_D2560_R2S20=1`: 12.26/12.60 ms/tok (-13%)
- `MLX_OMARCHY_MULTI_3M_R2S31=1`: 11.35/11.43 ms/tok (-4%)
- `MLX_OMARCHY_SDPA_G13C_BLK=6` (earlier): changes toksha — excluded.

## Change

`primitives.cpp` at `matrix_k >= 1024`: G13C joins the universal
`G13CB4` route; G13D alone keeps `G13CB8` (no Borealis measurement
this round). `MLX_OMARCHY_SDPA_G13C_BLK=8` still forces B8.
Test: `test_fused_chain.cpp` expects B4 on non-G13D parts and keeps
the 2-ULP allowance only for G13D.

## Exact-head env-unset verification (wheel +diag.8c82324)

- Profiled run (`MLX_OMARCHY_GPU_PROFILE`):
  `SdpaDecodeOnlineRopeSg32BF16Hd128G13CB4` dispatched x792 by default;
  zero B8 dispatches; wheel `0.32.4.dev202612130856+diag.8c823248c`.
- Unprofiled 64-token runs on the exact-head wheel (hotter window,
  both sides ~0.4 ms slower): default B4 11.31/11.31 vs forced
  `BLK=8` 11.39/11.39 ms/tok — B4 wins both pairs, same +0.7%;
  toksha `c1d13eaf6e49070c` identical.

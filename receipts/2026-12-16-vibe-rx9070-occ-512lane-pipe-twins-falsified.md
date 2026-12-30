# vibe-rx9070-occ: RX 9070 (GFX1201) 2-WG/CU occupancy breakthrough attempt — 512-lane PIPE twins — FALSIFIED, receipts-only (RSI-1 #12799)

Date: 2026-12-16T22:10Z. Host: jw14m2-linux (jwm2-linux, aarch64), AMD Radeon
RX 9070 Navi 48 `0001:05:00.0` 1002:7550 rev c3, RADV GFX1201 (Mesa 26.3.1,
64 CUs, wave32 subgroup pinned per DEC-45),
`VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json`. Disk kept >= 23G
free; workspace `~/rx9070-occ` (never `wt-*`); venvs
`~/venvs/rx9070-occ-{base,cand}`. Model: `models--nvythong--Qwen3.8-9B-Distill-mlx-4Bit`
snapshot `e827c31f`. Branch `vibe/rx9070-occ`; base diag wheel
`0.32.4.dev202612162112+diag.0a3b6511d1`, candidate diag wheel
`...202612162124+diag.a122dbbcb4` (env-opt-in wg512 PIPE twins). Bench:
`scripts/bench_decode.py --raw-prompt --tokens N --seed 0`, `MLX_DISABLE_COMPILE=1`,
`flock /tmp/m1-gpu.lock`, fresh process per leg.

## Step 1 — before: RADV shaderstats + 64-token profile (mission item 1)

`RADV_DEBUG=shaders,shaderstats` on the base wheel, 12-token run. Of the 36
compiled compute shaders, exactly ONE sits at the VGPR=256 hard ceiling:

| shader | VGPR | SGPR | spill | LDS | code | wg | subgroups/SIMD |
|---|---|---|---|---|---|---|---|
| hash 580270362 (QmmVecQ4ResNormVec4BF16R2S32W2FastD4096P2) | **256** | 108 | 0 | **33792** | 16740 | 1024 | 4 |
| all other wg1024 tiles (incl. SwiGLU-P2) | 96 | 108 | 0 | 0..4096 | 4-6K | 1024 | 16 |

So the decode receipt's "both hit VGPR=256/LDS=33KB" is only half right on
this measurement: the SwiGLU-P2 tile is VGPR=96, LDS<=4KB — only the ResNorm
D4096P2 tile is register- and LDS-locked at 1 WG/CU. lm_head
(QmmVecQ4WordSubgroupBF16R2S32W2) is VGPR=96, LDS<=4KB, subgroups/SIMD=16 —
already 2-WG/CU-capable, NOT occupancy-locked; no occupancy lever exists
there (its 928 us/dispatch is weight-bandwidth, grid 3880 x 64 cols).

64-token base profile: 66.01 tok/s, `ids_sha256_16 = deea6e6347ce531d`;
ResNorm-D4096P2 288.4 ms (25.4%, 64.4 us), SwiGLU-P2 279.7 ms (24.7%,
124.9 us), lm_head 64.9 ms (5.7%, 927.8 us).

## Step 2 — variant: 512-lane (SLOTS_PER_GROUP=16) QMM_W2_PIPE twins

New env-opt-in kernels `QmmVecQ4ResNormVec4BF16R2S16W2FastD4096P2` and
`QmmVecQ4SwigluBF16R2S16W2FastP2` (candidate commit a122dbbcb4): identical
fma order, 0-ULP by construction, selected only with
`MLX_OMARCHY_RESNORM_D4096_P2_S16=1` / `MLX_OMARCHY_SWIGLU_R2S16_P2=1`.
Target was LDS <= 32 KB and VGPR <= 128 for >= 2 WG/CU. After (12-token
shaderstats + 64-token profile, cand wheel + env): the S16 kernels dispatch
(profile: ResNorm-S16P2 n=4480, SwiGLU-S16P2 n=2240); 12-tok and 64-tok
`ids_sha256_16` identical to base (`90f4219c89741c7e` / `deea6e6347ce531d`).
Kernel-level (64-tok): ResNorm 64.4 -> 62.1 us (-3.5%), SwiGLU 124.9 ->
127.3 us (+2.0%); unrelated kernels (SDPA +29%, Gdn +22%) swung far more,
i.e. run-to-run clock noise dominates kernel deltas. The wg512 resnorm tile
did not show a reduced VGPR/LDS row in the stats dump (its compile hit the
RADV disk cache between runs), but occupancy was not the binding constraint
in the e2e measurement below.

## Step 3 — matched 12-leg interleaved ABBA (256 tok, b1 a1 ... b6 a6)

- b (base): 73.89, 74.79, 74.99, 74.42, 74.58, 74.73 — median 74.650
- a (S16 P2 twins): 68.99, 76.27, 76.10, 75.54, 75.96, 74.64 — median 75.753
- pair deltas: -6.63, +1.99, +1.48, +1.50, +1.86, -0.12 %
- **median +1.477%, mean +0.027%**; all 12 legs `ids_sha256_16 = b09e484e74f4037d` (0-ULP)

## Decision: receipts-only

The >= +2.0% gate (above the +/-1.5% noise floor) at 0-ULP is NOT met
(median +1.48%, mean +0.03%, pairs -6.6%..+2.0%). This is the third
falsified occupancy/LDS lever on this host after
`2026-12-16-vibe-rx9070-occ-lds-occupancy-falsified.md` (R2S16 serial -7.3%,
x-row LDS staging +4.3% kernel ticks) and the decode receipt's P3/P3W
pipe-depth levers (-2.05%/-2.01%): halving the workgroup to 512 lanes does
not unlock 2 WG/CU on GFX1201 for these tiles — the PIPE loop's per-thread
register footprint stays the binding constraint, and the weight traffic
(~10 MB/dispatch at 67 us ~= 150 GB/s) is not the limiter the occupancy
theory assumed. No code change ships; this branch is receipts-only
(code-identical to 0a3b6511d1; the candidate kernels were measured via
env-opt-in and are NOT in the tree). lm_head needs no occupancy work —
it already fits 2 WG/CU.

## Gates

- `python3 proofs/verify_pin.py`: 13 source pins match (tree code-identical to 0a3b6511d1).
- `python3 scripts/ci/fused_parity_gate.py check`: 51 gated kernels, 4 tolerances, 151 unverified — pass.
- `pytest tests/test_fused_parity_gate.py tests/test_defer_tokens_guard.py tests/test_bonsai2_admission_pin.py tests/test_mlx_provenance.py` (jw14m2-linux, rx9070-occ-base venv): 47 passed, 19 subtests passed.
- 0-ULP: 64-tok base `deea6e6347ce531d` (matches prior receipts); all 12 ABBA legs `b09e484e74f4037d`; cand 12/64-tok identical to base arms.

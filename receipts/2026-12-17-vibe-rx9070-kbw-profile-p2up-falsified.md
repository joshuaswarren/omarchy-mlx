# 2026-12-17 vibe-rx9070: GFX1201 kernel-bandwidth profile-first + occupancy/upfront levers — receipts-only (RSI-1 #12799/#13295)

Host: AMD Radeon RX 9070 eGPU (RADV GFX1201, Mesa RADV, 64 CUs, native wave64 with
requiredSubgroupSize=32 pins on the 32-lane kernel family, api_subgroup_size=32 in
shaderstats), M2 Max Linux host. Model: nvythong/Qwen3.8-9B-Distill-mlx-4Bit
(hidden 4096, inter 12288, 32 layers, 16 heads / 4 KV heads, hd 256, 8 full-attn
layers). Bench: scripts/bench_decode.py --raw-prompt --tokens N --seed 0,
MLX_DISABLE_COMPILE=1, VK_ICD_FILENAMES=radeon_icd.json.

Builds (diag wheels, MLX_OMARCHY_GPU_PROFILING=ON):
- base = origin/main 9fe37e0c0c clean, wheel 0.32.4.dev202612170414+diag.9fe37e0
- cand = branch vibe/rx9070-kbw-occ c1d1cbb5c7 (adds env-opt-in
  QmmVecQ4SwigluBF16R2S32W2FastP2Up, MLX_OMARCHY_SWIGLU_R2S32_P2_UP=1), wheel
  0.32.4.dev202612170442+diag.c1d1cbb

## Step 1 — mandatory profile-first on clean main (MLX_OMARCHY_GPU_PROFILE + RADV_DEBUG=shaders,shaderstats)

256-token decode: 65.44 tok/s (15.28 ms/tok wall); total kernel time 3864.0 ms over
the run, ~15.09 ms/tok of pure kernel execution — the GPU timeline is saturated
during decode (intra-submission gaps p50 240 ns). Effective streaming of the
~5.5 GB Q4 weights: 5.5 GB / 15.09 ms = **364 GB/s = 57% of the 640 GB/s GDDR6
theoretical peak** (realistic ceiling ~520-550 GB/s), matching the "~40% of real
bandwidth on the table" hypothesis.

TOP 5 decode kernels by cumulative GPU time (share, grid, workgroup, RADV stats,
achieved GB/s from streamed weight bytes):

| # | kernel | share | grid | wg | VGPR/SGPR/spill/LDS | wave | mean | est. GB/s |
|---|---|---|---|---|---|---|---|---|
| 1 | QmmVecQ4ResNormVec4BF16R2S32W2FastD4096P2 | 28.5% | 64 | 1024 | 96/108/0/<=4KB | 32-pin on wave64 | 65.6 us | ~244 (o_proj 8 MB@42us, down 24 MB@85us) |
| 2 | QmmVecQ4SwigluBF16R2S32W2FastP2 | 26.1% | 192 | 1024 | 96/108/0/0 | 32-pin on wave64 | 120.4 us | ~200 (24 MB/dispatch) |
| 3 | QmmVecQ4MultiSubgroupBF16R2S15W2UpfrontFast4M | 14.0% | 415 | 480 | 96/108/0/0 | 32-pin on wave64 | 86.0 us | ~296 (25.5 MB/dispatch) |
| 4 | SdpaDecodeNativeRopeOutgateBF16Hd256 | 6.7% | 16 | 256 | 256/108/0/33KB | 32-pin on wave64 | 123.6 us | latency-bound (16/64 CUs) |
| 5 | QmmVecQ4WordSubgroupBF16R2S32W2 (lm_head) | 6.4% | 3880 | 1024 | 96/108/0/0 | 32-pin on wave64 | 947.8 us | ~328 (311 MB/token) |

The Q4 GEMV family (rows 1,2,3,5 + 3M 4.8% + batch6 2.4%) is ~82% of GPU time and
runs at a uniform ~200-330 GB/s (~3-5 GB/s per CU). All 1024-lane builds allocate
VGPR=96 -> 96*1024 = 98304 > 65536, so exactly **1 WG/CU** on GFX1201; the 512-lane
R2S16 build is also VGPR=96 -> still 1 WG/CU; only the 256-lane R2S8 build fits
2 WG/CU (256*96*2 = 49152 <= 65536).

## Step 2 — levers measured (64-token profiles unless noted; all 0-ULP)

1. **256-lane R2S8 resnorm (2 WG/CU, MLX_OMARCHY_RESNORM_VEC4=0)**: 58.52 tok/s
   vs 62.28 base (64 tok); resnorm kernel 70.2 us vs 65.6 us (grid 256 vs 64).
   FALSIFIED — halving resident lanes (32768 vs 65536 GPU-wide) costs more than
   the second workgroup's barrier overlap buys. ids deea6e6347ce531d everywhere.
2. **512-lane R2S16 resnorm re-confirm (MLX_OMARCHY_RESNORM_R2S32=0)**: 60.14 tok/s
   vs 62.28 base; VGPR=96 confirmed at wg=512 -> still 1 WG/CU. Consistent with the
   earlier #2501/#2503 falsification: occupancy via smaller WGs without a VGPR cut
   is a dead end, and with the cut (256-lane) resident lanes drop and lose.
3. **Swiglu R2S32W2FastP2Up (QMM_W2_UPFRONT twin, cand wheel + P2_UP=1)**: target
   kernel (26.1%) measured 303.7 ms vs 286.8 ms base in the 64-token profile
   (-5.9% on the kernel; the whole cand run was a slow sample, +7.7% total kernel
   time, and base-vs-base run variance is +/-8%: resnorm 303.1 vs 279.8 ms across
   two base runs). FALSIFIED as a kernel win.
4. **Strict true-ABBA** (1 discarded warm-up + B A A B x3, 12 measured legs,
   256 tok greedy, seed 0, base wheel vs cand wheel + P2_UP=1):
   B = 70.97, 67.08, 68.74, 74.08, 67.17, 68.36 (median 68.55);
   A = 67.49, 73.84, 74.15, 73.59, 67.49, 74.16 (median 73.72);
   median +7.54%, mean +3.44%, per-leg deltas -4.9/+10.1/+7.9/-0.7/+0.5/+8.5%.
   ids_sha256_16 = b09e484e74f4037d on ALL 13 runs (warm-up + 12 legs) — 0-ULP.
   The median clears +2.0% but is NOT consistent with the profiled kernel savings
   (lever 3 measured a kernel-side loss), and the per-leg spread straddles zero —
   run/thermal variance, not a real effect. Per the gate (median >= +2.0% AND
   consistent with profiled kernel savings AND 0-ULP), **default-on is NOT
   warranted: receipts-only, variant stays env-opt-in**.

## Shipped

- QmmVecQ4SwigluBF16R2S32W2FastP2Up env-opt-in (MLX_OMARCHY_SWIGLU_R2S32_P2_UP=1)
  on branch vibe/rx9070-kbw-occ: new shader target (qmm_vec.comp unchanged, existing
  QMM_W2_UPFRONT+QMM_W2_PIPE macro path), enum appended before Count (profile ids
  stable), subgroup32 workgroup table (1024), shader table, device.h tri-state
  resolver, primitives.cpp upgrade after the P2 pick, fused_parity gate
  swiglu-r2s32-w2pipe-p2up + differential doctest. Bit-exact by construction (same
  per-lane strided accumulation and subgroup reduction; only load-issue grouping
  moves) and confirmed 0-ULP on all 13 ABBA runs.
- Re-pinned device.h/primitives.cpp in proofs/verify_pin.py and the two
  kvarn-k4v2 parity receipts (established practice for device.h edits).
- No default changes: GFX1201 keeps R2S32W2FastD4096P2 resnorm + R2S32W2FastP2
  swiglu.

## Gates

- proofs/verify_pin.py: 13 source pins match.
- scripts/ci/fused_parity_gate.py check: 51 gated kernels, 4 tolerances,
  151 unverified — pass.
- scripts/check_compute_kernel_wiring.py: ok (1663 declared).
- pytest tests/test_fused_parity_gate.py tests/test_defer_tokens_guard.py: 30 passed.
- bench_decode.py --self-test on the cand venv: OK.
- 0-ULP: ids_sha256_16 b09e484e74f4037d on all 13 ABBA runs (256 tok); deea6e6347ce531d
  on all 64-token runs.

## Conclusion for the bandwidth hunt

The decode ceiling is DRAM streaming efficiency of the Q4 GEMV kernels (~364 GB/s
aggregate, 57% of 640 GB/s theoretical), not occupancy: 1 WG/CU at 1024 lanes
(65536 lanes GPU-wide) is the best resident-lane config measured, 2 WG/CU at 256
lanes loses, and the subgroup-width (wave32-pin vs native wave64) or load-grouping
(upfront vs plain-W2) axes move nothing beyond noise. Bit-exactness constrains the
remaining levers to load-issue timing and column remapping (per-lane word walk and
the 32-lane reduction order must stay fixed), so the next real lever must come from
DRAM burst locality (fatter contiguous per-row reads) while preserving the strided
per-lane accumulation order, or from cutting the per-dispatch serial tail
(resnorm ticket + single-WG norm epilogue, ~65 dispatches/token).

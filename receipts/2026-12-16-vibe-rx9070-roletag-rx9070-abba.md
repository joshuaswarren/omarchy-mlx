# vibe-rx9070-roletag: O(1) role-tag fusion_check on AMD RX 9070 — 0-ULP parity, fusion_check -14.6% host ms/tok, end-to-end -0.48% (receipts-only) (RSI-1 #12799/#13190)

Host: jw14m2-linux (jwm2-linux, aarch64, 14" M2 Max Linux boot), AMD Radeon RX 9070 eGPU
`0001:05:00.0` bound to `amdgpu`, RADV GFX1201 via `VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json`.
Disk kept >= 23G free throughout; temp dirs cleaned after.

## Sides (wheel stamps asserted distinct, per A/B rule)
- A = base = origin/main `56474cef15` → wheel `0.32.4.dev202612161703+diag.56474ce` (venv `~/venvs/roletag-base`)
- B = role-tag = `5f8ec7d63f` (this branch) → wheel `0.32.4.dev202612161709+diag.5f8ec7d` (venv `~/venvs/roletag-after`)
- Model: `nvythong/Qwen3.8-9B-Distill-mlx-4Bit` snapshot `e827c31fbd588828f43180a87ab34415a6d8a4bf`
- Workload: `scripts/bench_decode.py --prompt "What is the capital of France?" --raw-prompt --tokens 256`,
  `MLX_DISABLE_COMPILE=1`, EOS suppressed, under `flock /tmp/m1-gpu.lock`.

## Verification gates
- `scripts/ci/fused_parity_gate.py check`: 51 gated kernels, 4 tolerances — pass.
- `pytest tests/test_fused_parity_gate.py`: 21 passed.
- `proofs/verify_pin.py`: 11 pins match (fused_chain.cpp pin updated in this branch).
- llvmpipe ctest (`build-omarchy`, `MLX_OMARCHY_ALLOW_NON_APPLE=1`): `omarchy_fused_chain_tests`
  fails an IDENTICAL set of 11 pre-existing cases on base `56474cef` and patched `5f8ec7d`
  (llvmpipe environment failures: dispatch-count/bit-exact expectations; diff of failing
  TEST CASE lists is empty). No new failures from the patch. Same result with
  `MLX_OMARCHY_ROLE_PREFILTER=0` (full-walk kill switch).

## Matched 12-leg interleaved ABBA (a1 b1 a2 b2 ... a6 b6), 2026-12-16T17:49Z
All legs exit 0, timeline dropped=0 busy_dropped=0, fusion_check count identical 191108/leg.

| leg | tok/s | ids_sha256_16 | fusion_check ms/tok |
|-----|-------|---------------|---------------------|
| a1 | 71.86 | b09e484e74f4037d | 0.6288 |
| a2 | 70.03 | b09e484e74f4037d | 0.5725 |
| a3 | 74.48 | b09e484e74f4037d | 0.5494 |
| a4 | 73.51 | b09e484e74f4037d | 0.5789 |
| a5 | 68.27 | b09e484e74f4037d | 0.5864 |
| a6 | 74.90 | b09e484e74f4037d | 0.6294 |
| b1 | 68.89 | b09e484e74f4037d | 0.4972 |
| b2 | 74.76 | b09e484e74f4037d | 0.4985 |
| b3 | 67.40 | b09e484e74f4037d | 0.5179 |
| b4 | 74.77 | b09e484e74f4037d | 0.4970 |
| b5 | 73.37 | b09e484e74f4037d | 0.4970 |
| b6 | 71.30 | b09e484e74f4037d | 0.5134 |

- 0-ULP token parity: PASS — all 12 legs `b09e484e74f4037d`.
- fusion_check host time: A median 0.5827 → B median 0.4978 ms/tok = **-14.56%** (structural: role-bearing nodes probe 1 table instead of up to 53).
- End-to-end decode: A median 72.684 vs B median 72.333 tok/s = **-0.48%** — below the >= +1.5% default-ON gate.

## RADV GPU profile (MLX_OMARCHY_GPU_PROFILE, one leg per side)
- Dispatch-identical: 45894 dispatches / 2144 submissions / 1832 joins on BOTH sides.
- Top GPU kernels (share of measured GPU-busy time): QmmVecQ4ResNormVec4BF16R2S32W2FastD4096P2 28.1%,
  QmmVecQ4SwigluBF16R2S32W2FastP2 27.1%, QmmVecQ4MultiSubgroupBF16R2S15W2UpfrontFast4M 13.6%,
  SdpaDecodeNativeRopeOutgateBF16Hd256 6.7%, QmmVecQ4WordSubgroupBF16R2S32W2 6.6%.
  Note: this profile runs per-dispatch timing (2144 submissions vs 1/token unprofiled), which
  inflates the measured span and the GPU-idle fraction; a "GPU busy %" or host-bound figure
  from it is not comparable to the unprofiled decode wall and is not published here.

## Decision: receipts-only (NOT default-ON)
The >= +1.5% end-to-end wall-clock gate at 0-ULP parity is NOT met (-0.48%, within leg noise
67.4-74.9 tok/s on both sides). The patch ships behind the default-ON flag only when the gate
passes; here it is merged as receipts-only evidence: fusion_check host tape-walk is
structurally -14.6% with identical dispatch counts and identical token digests.

## Next RX 9070 bottleneck
The per-dispatch profile above measures kernel time under instrumentation, not the
unprofiled decode wall, so it cannot rank host-submission gaps against kernel time. The
honest next step is an unprofiled (or tick-unit-corrected) GPU-occupancy measurement before
choosing between submission coalescing and kernel work; this receipt does not pick one.

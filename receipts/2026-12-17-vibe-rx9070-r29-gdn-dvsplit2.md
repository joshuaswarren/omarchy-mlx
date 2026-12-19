# 2026-12-17 — vibe-rx9070-r29b-finish (Run #29): 2-way Dv-split GDN decode (GDN_DVSPLIT2) on RADV GFX1201 — gate NOT met, receipts-only

Run: vibe-rx9070-r29 (finished by vibe-rx9070-r29b-finish) on RX 9070 lab host,
AMD Radeon RX 9070 (RADV GFX1201, 0001:05:00.0) ONLY —
`VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json` +
`MLX_OMARCHY_FOREIGN_ICD=/usr/share/vulkan/icd.d/radeon_icd.json` +
`MLX_OMARCHY_ALLOW_NON_APPLE=1` + `MESA_VK_DEVICE_SELECT=1002:7550`;
the asahi (M2 iGPU) ICD is never loaded. Every leg reports
`device = "AMD Radeon RX 9070 (RADV GFX1201)"`.
Model: nvythong/Qwen3.8-4B-Distill-mlx-4Bit.
Prefill prompt: deterministic 16-distinct-sentences cycle trimmed to
exactly N=2048 tokens, prompt_ids_sha256_16 = bc6d40cb5f4f908c on every leg.
Decode: 256 greedy tokens per ABBA leg, EOS suppressed, seed 0.

## Candidate (never committed to main; code stays default-OFF)

2-way Dv-split GDN decode conv+delta+norm pair on the fused
`gated_delta_decode_conv_coalesced.comp` (GDN_DVSPLIT2): each head's 128
Dv rows split across 2 workgroups of 512 lanes (vs the fused default of one
1024-lane workgroup per head) to restore full 64-CU occupancy at B*Hv=32.
New enum `GatedDeltaDecodeConvNormSplit2BF16Sg32Fast` + dispatch in
`primitives.cpp` (staged ssq buffer + follow-on `GatedDeltaNormApplyBF16Sg32`,
replaying the fused epilogue's exact reduction order), wg=512 in
`compute.cpp`, shader rule in `CMakeLists.txt`, and
`gdn_conv_dvsplit2_default()` in `device.h` gated on `RADV GFX1201`
(`MLX_OMARCHY_GDN_DVSPLIT2=0/1` overrides). Build-time fix applied during
Run #29b: `GDN_SLICE_SHIFT`/`GDN_IS_SPLIT` macros dropped the `u` suffix
(GLSL preprocessor rejects unsigned literals in `#if`); all three shader
variants (fused, DVSPLIT4, DVSPLIT2) compile with glslc after the fix.
The patch lived only in the cand venv build (rebuild anchor: cand wheel
`libmlx.so` md5 `308e09d272d42ffb2a69622f39a35880` vs base `fe7e27b290a1a7fc4a1efc538428cd14`);
this PR is receipts-only and does not commit the overlay diff.

## Wheels / provenance

- base venv r29-base: mlx 0.32.4.dev202612171540+diag.649527e wheel,
  libmlx.so md5 fe7e27b290a1a7fc4a1efc538428cd14
- cand venv r29-cand: mlx 0.32.4.dev202612171635+diag.ebcfeb1 wheel
  (649527e-lineage + the DVSPLIT2 patch), libmlx.so md5
  308e09d272d42ffb2a69622f39a35880 (distinct from base)
- No wt-* worktrees created on RX 9070 lab host; edits applied in the
  omarchy-mlx-rx9070 checkout, branch agent/rx9070-r29-gdn-dvsplit2.

## Strict interleaved ABBA — 1 warmup + B A A B x3 (A = cand, B = base), N=2048, 256 decode tokens

Raw ndjson: receipts/2026-12-17-vibe-rx9070-r29-gdn-dvsplit2/abba-N2048.ndjson
(13 legs complete) + abba.log (runner output).

| leg | arm | prefill_tps | decode_tps | ids_sha256_16 |
|---|---|---|---|---|
| warmup | A | 3161.780 | 86.8101 | b5be24b2685caed3 |
| b1a | B | 3072.285 | 94.7383 | b5be24b2685caed3 |
| a1x | A | 3146.251 | 95.2354 | b5be24b2685caed3 |
| a1y | A | 3001.937 | 86.4812 | b5be24b2685caed3 |
| b1b | B | 2988.989 | 87.1913 | b5be24b2685caed3 |
| b2a | B | 3145.681 | 98.6133 | b5be24b2685caed3 |
| a2x | A | 3111.258 | 99.4618 | b5be24b2685caed3 |
| a2y | A | 2978.914 | 94.6101 | b5be24b2685caed3 |
| b2b | B | 2981.417 | 88.8815 | b5be24b2685caed3 |
| b3a | B | 2919.794 | 88.6513 | b5be24b2685caed3 |
| a3x | A | 2922.071 | 86.2827 | b5be24b2685caed3 |
| a3y | A | 3001.717 | 86.3433 | b5be24b2685caed3 |
| b3b | B | 2962.441 | 87.7577 | b5be24b2685caed3 |

Timed legs (12: 6 A + 6 B): decode median A=90.5456 vs B=88.7664 tok/s →
**+2.00%** (mean A=91.40 vs B=90.97 → +0.47%); prefill median A=3001.83 vs
B=2985.20 tok/s → **+0.56%** (no regression). Parity: token-identical over
256 greedy tokens × 13 ABBA legs — single ids_sha256_16 b5be24b2685caed3
(warmup included); no per-op or logits digests.

## Gate decision

Default-ON requires >= +3.0% real decode speedup with token parity and
zero prefill regression. Decode mean +0.47% is the stable summary; median
+2.00% is within leg-to-leg bimodality (~13% intra-arm spread) and still
< +3.0% → **gate not met →
receipts-only PR; the DVSPLIT2 path stays default-OFF** (env-gated behind
MLX_OMARCHY_GDN_DVSPLIT2 and the RADV GFX1201 device default in the
unmerged candidate patch).

- `python3 scripts/ci/fused_parity_gate.py check` → exit 0 on clean origin/main (repo hygiene; not the cand venv build)
- `python3 proofs/verify_pin.py` → 13 source pins match on clean origin/main (repo hygiene; not the cand venv build)

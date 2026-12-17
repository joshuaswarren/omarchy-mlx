# 2026-12-17 — vibe-rx9070-r27b-finish: QmmVec ResNorm VecFast P2 depth-2 software pipeline on RADV GFX1201 — gates NOT met, receipts-only

Run: vibe-rx9070-r27b-finish-abba on jw14m2-linux, AMD Radeon RX 9070 (RADV
GFX1201, 0001:05:00.0) ONLY — `VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json`
+ `MLX_OMARCHY_FOREIGN_ICD` + `MLX_OMARCHY_ALLOW_NON_APPLE=1` +
`MESA_VK_DEVICE_SELECT=1002:7550`; the asahi (M2 iGPU) ICD is never loaded.
Every leg reports `device = "AMD Radeon RX 9070 (RADV GFX1201)"`.
Model: nvythong/Qwen3.8-4B-Distill-mlx-4Bit.
Decode prompt (30 tok): maple-syrup sentence from the r27 env. Prefill prompt:
deterministic non-repeating 16-distinct-sentences cycle trimmed to exactly
2048 tokens (prompt_tokens=2048 on every leg), prompt sha256_16 = fcddee0701eb6e17.

## Wheels / provenance (distinct binaries)

- base: mlx_omarchy-0.32.4.dev202612171514+diag.6c04d83-cp314-cp314-linux_aarch64.whl,
  wheel md5 b3918747f227b99bc00b7e8cc7c7dfa0, libmlx.so md5 f374198417e64502e19e4e439e899e7d
  (clean 6c04d83, patch stashed, warm-tree rebuild)
- cand: mlx_omarchy-0.32.4.dev202612171503+diag.6c04d83-cp314-cp314-linux_aarch64.whl,
  wheel md5 ee70850394da90b572d9a0508385fabb, libmlx.so md5 6e9280307582a015ab87c72ef6bde397
  (6c04d83 + depth-2 P2 pipeline in qmm_vec.comp, +109 lines)
- venvs r27-base / r27-cand created fresh via mkvenv.sh (own pip each);
  installed libmlx.so md5s match the wheels exactly (f3741984… / 6e928030…).
- every leg: `provenance: … verified=match`.

## Strict interleaved ABBA — 1 warmup + B A A B x3 = 12 timed legs (6 A + 6 B)

A = candidate, B = base. One fresh process per leg, flock-serialized.

### Decode mode — 256-token decode over the 30-token prompt

Raw ndjson: receipts/2026-12-17-vibe-rx9070-r27b-qmmvec-vecfast-p2-abba/decode.ndjson

| leg | arm | prefill_tps | decode_tps | ids_sha256_16 |
|---|---|---|---|---|
| warmup | A | 205.457 | 99.3768 | 578f6ff112b43b9d |
| d-b1a | B | 262.3385 | 108.4724 | 1cf4d17ff99e04c7 |
| d-a1x | A | 199.2871 | 103.7738 | 388eba1226f42f76 |
| d-a1y | A | 206.8873 | 104.0263 | 18fcb6cae3349b82 |
| d-b1b | B | 219.6648 | 107.7909 | 1cf4d17ff99e04c7 |
| d-b2a | B | 219.5215 | 106.824 | 1cf4d17ff99e04c7 |
| d-b2b | B | 221.8243 | 108.4526 | 1cf4d17ff99e04c7 |
| d-a2x | A | 198.6856 | 92.3846 | 305481cc804bb48b |
| d-a2y | A | 197.8384 | 90.115 | 2e0416f158733c78 |
| d-b3a | B | 215.4734 | 92.4587 | 1cf4d17ff99e04c7 |
| d-b3b | B | 222.7106 | 94.5369 | 1cf4d17ff99e04c7 |
| d-a3x | A | 205.4756 | 103.5017 | 5120a69dcbc3aca6 |
| d-a3y | A | 214.3355 | 94.2074 | fb3daa94a244fdb8 |

Timed legs: decode median A=98.85 vs B=107.31 tok/s → **-7.88%**
(short-prompt prefill median A=202.38 vs B=220.74 → -8.32%.)

### Prefill mode — 2048-token prompt, 16 decode tokens

Raw ndjson: receipts/2026-12-17-vibe-rx9070-r27b-qmmvec-vecfast-p2-abba/prefill.ndjson

| leg | arm | prefill_tps | decode_tps | ids_sha256_16 |
|---|---|---|---|---|
| warmup | A | 3120.2721 | 74.3659 | 1410de99fe873d09 |
| d-b1a | B | 3129.9206 | 72.9423 | 8ef56110d5be8ce5 |
| d-a1x | A | 3173.0465 | 79.3167 | fbcccd82ece1da9d |
| d-a1y | A | 3023.7626 | 70.7141 | 18f80465fc850009 |
| d-b1b | B | 3074.7904 | 76.3009 | 8ef56110d5be8ce5 |
| d-b2a | B | 3066.3149 | 72.7772 | 8ef56110d5be8ce5 |
| d-b2b | B | 3117.2614 | 76.4877 | 8ef56110d5be8ce5 |
| d-a2x | A | 3153.9268 | 78.332 | a2e7e02ecf4f39fa |
| d-a2y | A | 3151.9495 | 72.7383 | 4998f6e58ebe7a71 |
| d-b3a | B | 3144.9703 | 73.0831 | 8ef56110d5be8ce5 |
| d-b3b | B | 3207.4122 | 76.0678 | 8ef56110d5be8ce5 |
| d-a3x | A | 3109.8782 | 70.6786 | 60619ef3fe7f6169 |
| d-a3y | A | 3125.4596 | 74.6621 | 4998f6e58ebe7a71 |

Timed legs: prefill median A=3138.70 vs B=3123.59 tok/s → **+0.48%** (within noise);
16-token decode after the 2048 prefill: A=73.70 vs B=74.58 tok/s → -1.17%.

## Parity (strict 0-ULP / identical ids_sha256_16): FAIL

- Base is run-to-run deterministic: all 6 B decode legs = 1cf4d17ff99e04c7,
  all 6 B prefill legs = 8ef56110d5be8ce5 (repeat spot-checks identical too).
- Candidate is NOT even self-consistent: 7 distinct digests across its 7 decode
  legs, 6 distinct across its 6 timed prefill legs, and none equal the base
  digest. Parity gate (single digest across all 13 legs per mode) fails in both
  modes → the depth-2 pipeline's "0-ULP by construction" claim does not hold on
  RADV GFX1201.

## Gates

Default-ON requires >= +3.0% real decode speedup AND zero prefill regression AND
strict 0-ULP parity. Result: decode -7.88% (256-tok decode mode), prefill +0.48%
(2048-tok mode), parity FAIL → **gates not met, receipts-only; the P2 depth-2
pipeline stays opt-in / default-OFF.**

## CI-style checks

- `python3 scripts/ci/fused_parity_gate.py check` → exit 0
  ("fused-parity: 51 gated kernels, 4 tolerances, 151 unverified").
- `python3 proofs/verify_pin.py` → passes on this clean origin/main tree
  (fails only on the r27 candidate worktree where qmm_vec.comp is modified,
  as designed).

## RADV shaderstats (run #27 capture, RADV_DEBUG on GFX1201)

34 compute-shader stat blocks; per-kernel hash/sgpr/vgpr/lds summary in
receipts/2026-12-17-vibe-rx9070-r27b-qmmvec-vecfast-p2-abba/shaderstats-summary.txt
(all kernels sgpr=108; vgpr 12–120; lds 0–24576 across the 34 pipelines).

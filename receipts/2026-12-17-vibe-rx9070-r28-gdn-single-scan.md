# 2026-12-17 — vibe-rx9070-r28: GDN prefill single-scan (whole-sequence chunk) on RADV GFX1201 — gate NOT met, receipts-only

Run: vibe-rx9070-r28 (finished by vibe-rx9070-r28b-open-pr) on jw14m2-linux,
AMD Radeon RX 9070 (RADV GFX1201, 0001:05:00.0) ONLY —
`VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json` +
`MLX_OMARCHY_FOREIGN_ICD=1` + `MLX_OMARCHY_ALLOW_NON_APPLE=1` +
`MESA_VK_DEVICE_SELECT=1002:7550`; the asahi (M2 iGPU) ICD is never loaded.
Every leg reports `device = "AMD Radeon RX 9070 (RADV GFX1201)"`.
Model: nvythong/Qwen3.8-4B-Distill-mlx-4Bit.
Prefill prompt: deterministic non-repeating 16-distinct-sentences cycle trimmed
to exactly N=2048 tokens, prompt sha256_16 = 13d9f78bf78a9ab9 on every leg.
Decode: 256 greedy tokens per ABBA leg, EOS suppressed.

## Candidate (never committed; branch r28-gdn-single-scan == origin/main 649527e)

Patch `gdn-single-scan-primitives.patch` on
`overlay/mlx/backend/omarchy/primitives.cpp` (`GatedDeltaUpdate::eval_gpu`):
default `kGdnChunk` = whole sequence T (single-pass hoisted-products scan,
one workgroup group per head) instead of the 64-token chunked two-pass scan;
`MLX_OMARCHY_GDN_PREFILL_CHUNKED=1` restores the 64-token chunks. The patch
lives only in the cand venv build; the git branch carries no code change, so this
PR is receipts-only and the code stays default-OFF.

## Wheels / provenance

- base venv r28-base: mlx 0.32.4.dev202612171540+diag.649527e (clean origin/main
  649527e wheel)
- cand venv r28-cand: mlx 0.32.4.dev202612171549+diag.649527e (649527e + the
  single-scan patch, built 9 s later)
- All RADV-profile captures ran the base wheel (…1540…); env levers
  MLX_OMARCHY_GDN_RECUR32=0 and MLX_OMARCHY_NO_COOPMAT_GDN=1 select among the
  base GDN prefill variants.

## Strict interleaved ABBA — 1 warmup + B A A B x3 (A = cand, B = base), N=2048, 256 decode tokens

Raw ndjson:
- receipts/2026-12-17-vibe-rx9070-r28-gdn-single-scan/abba-N2048.ndjson (default env, 13 legs complete)
- receipts/2026-12-17-vibe-rx9070-r28-gdn-single-scan/abba-scan2pass.ndjson (MLX_OMARCHY_GDN_RECUR32=0 + MLX_OMARCHY_NO_COOPMAT_GDN=1, 13 legs complete)

### Default env (abba-N2048.ndjson, 12 timed legs)

| leg | arm | prefill_tps | decode_tps | ids_sha256_16 |
|---|---|---|---|---|
| warmup | A | 3248.200 | 97.5538 | d31fa209f8b9419b |
| b1a | B | 3153.178 | 98.7750 | d31fa209f8b9419b |
| a1x | A | 3183.416 | 99.5809 | d31fa209f8b9419b |
| a1y | A | 3103.152 | 87.5770 | d31fa209f8b9419b |
| b1b | B | 3282.056 | 96.3012 | d31fa209f8b9419b |
| b2a | B | 3089.607 | 96.3080 | d31fa209f8b9419b |
| a2x | A | 3080.105 | 87.6234 | d31fa209f8b9419b |
| a2y | A | 3072.639 | 88.6353 | d31fa209f8b9419b |
| b2b | B | 3106.584 | 86.7906 | d31fa209f8b9419b |
| b3a | B | 3161.901 | 87.7512 | d31fa209f8b9419b |
| a3x | A | 3232.221 | 89.7503 | d31fa209f8b9419b |
| a3y | A | 3251.695 | 94.1185 | d31fa209f8b9419b |
| b3b | B | 3223.520 | 94.4443 | d31fa209f8b9419b |

Timed legs: prefill median A=3143.28 vs B=3157.54 tok/s → **-0.45%** (mean
A=3153.87 vs B=3169.47 → -0.49%); decode median A=89.19 vs B=95.37 tok/s →
**-6.48%** (mean A=91.21 vs B=93.40 → -2.34%).

### RECUR32=0 + NO_COOPMAT_GDN env (abba-scan2pass.ndjson, 12 timed legs, complete)

prefill median A=2837.53 vs B=2711.13 tok/s → +4.66% (mean A=2827.91 vs
B=2708.94 → +4.39%); decode median A=89.18 vs B=89.36 tok/s → -0.20% (mean
A=91.54 vs B=92.14 → -0.65%). Non-default env — not a default-ON result.

## Parity (strict 0-ULP / single ids_sha256_16 across legs)

- Both ABBA captures: one digest only, d31fa209f8b9419b, identical across
  all A and B legs in each capture → 0-ULP PASS (13/13 legs default env,
  13/13 legs env-capture).
- Profile legs (16 decode tokens after prefill): ids a51a544669c71ef2 at
  N=2048 and c71d257943876364 at N=4096, identical for base / twopass /
  scan2pass variants → bit-identical outputs.

## Gates

Default-ON requires >= +3.0% real speedup AND 0-ULP parity AND zero
regression. Default-env strict ABBA: prefill -0.45% median, decode -6.48%
median, parity PASS → **gate not met → receipts-only; the single-scan patch
stays out of the default path (branch carries no code change).**

## CI-style checks (clean origin/main tree 649527e)

- `python3 scripts/ci/fused_parity_gate.py check` → exit 0
  ("fused-parity: 51 gated kernels, 4 tolerances, 151 unverified").
- `python3 proofs/verify_pin.py` → exit 0, "13 source pins match".

## RADV shaderstats — GDN kernels (RADV_DEBUG=shaders,shaderstats on GFX1201)

Exact per-kernel stat blocks (source_blake3 matched to the embedded
`gated_delta_*_bf16.spv` / `fast_norm_gated*_bf16.spv` SPIR-V):
receipts/2026-12-17-vibe-rx9070-r28-gdn-single-scan/shaderstats-summary.txt

GDN prefill kernel per capture (the only pipeline whose blake3 changes with
the GDN env levers):

- base (default): gated_delta_prefill_recur8_staged_bf16 — wg 128, ssbo 9,
  VGPRs 72, LDS 13312, Code 1860, Instructions 325, Hash 1245096535,
  source_blake3 {0x8df1c910, 0x1c383d24, 0xf5ae0e79, 0xb49dab3f, 0xf833d80d, 0xf79dd7db, 0x4518f3fd, 0x7f0e9411}
- twopass (MLX_OMARCHY_GDN_RECUR32=0): gated_delta_prefill_coopmat16_nax_bf16 —
  wg 32, ssbo 11, VGPRs 256, LDS 13312, Code 21844, Instructions 3514,
  Hash 3036478295, source_blake3 {0xefabe81c, 0x65a3cee2, 0x22c31f18, 0xfbf7c32e, 0x5669a34b, 0xdc1107ec, 0x1627bdf1, 0xa4480389}
- scan2pass (RECUR32=0 + NO_COOPMAT_GDN=1): gated_delta_prefill_bf16 — wg 128,
  ssbo 11, VGPRs 108, LDS 3072, Code 5796, Instructions 1227, Hash 2399666293,
  source_blake3 {0x031d2991, 0x48ca8c3a, 0xdbea8be7, 0xaf557495, 0x29f2cda4, 0xad7002a9, 0xd85f1056, 0x4b15c3f4}

GDN decode kernel (all captures): gated_delta_decode_conv_norm_bf16_sg32_fast
— wg 1024, ssbo 13, VGPRs 96, LDS 4096, Code 4960, Instructions 893,
Hash 2344469112, source_blake3 {0x12185e7f, 0xfe65745f, 0x63d442de, 0x59bf1f42, 0xec9a3da8, 0xa3b0cb2f, 0x9399ac5c, 0x13cf7123}.

MLX GPU profiler GatedDeltaUpdate dispatches at N=2048: 384 (base), 384
(twopass), 576 (scan2pass); pass-0 grid 1024x1 bar=0, pass-1 grid 32x8 bar=1
(scan2pass splits pass 1 into 128x1 + 128x8).

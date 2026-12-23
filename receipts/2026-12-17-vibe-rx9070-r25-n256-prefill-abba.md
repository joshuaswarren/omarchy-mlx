# 2026-12-17 — vibe-rx9070-r25-finish: QmmPrefill Coopmat16 NAX V2 N256 wide tile (TILE_N=256 / LANES=512) on RADV GFX1201 — gate NOT met (prefill -3.45% med), receipts-only

Run: vibe-rx9070-r25b-finish finishing Run #25 on jw14m2-linux, AMD Radeon RX 9070
(RADV GFX1201, 0001:05:00.0) only — `VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json`
+ `MLX_OMARCHY_FOREIGN_ICD` + `MLX_OMARCHY_ALLOW_NON_APPLE=1` + `MLX_DISABLE_COMPILE=1` +
`MLX_OMARCHY_DEFER_TOKENS=0` + `MESA_VK_DEVICE_SELECT=1002:7550!`; the asahi (M2 iGPU)
ICD is never loaded. Every leg reports `device = "AMD Radeon RX 9070 (RADV GFX1201)"`.
Model: nvythong/Qwen3.8-4B-Distill-mlx-4Bit. Non-repeating natural-language prompt
(16 distinct sentences cycled), N=8192, prompt sha256_16 = 9de12d5cc48506b3.

Candidate: working tree 6c04d83 + qmm_prefill_coopmat16_nax_v2_bf16.comp N256 variant
(TILE_N=256, LANES=512 subgroup remap, TILE_N/LANES compile-time levers in compute.cpp/
compute.h/primitives.cpp/CMakeLists.txt); all shader variants compiled including N256.

## Isolation

- base venv ~/venvs/r25-base from wheel mlx_omarchy-0.32.4.dev202612171301+diag.6c04d83,
  libmlx.so md5 **fcf5cba405f9d89bd6a9e1822ce3b26f** (sha256 880a39fd46c3…), N256 strings = 0
- cand venv ~/venvs/r25-cand from wheel mlx_omarchy-0.32.4.dev202612171319+diag.6c04d83,
  libmlx.so md5 **0d30478d0efa4afe2f63601f22401061** (sha256 4fabbc77b18f…), N256 strings = 3
- Distinct md5 verified; each venv installed from its own wheel with its own pip.

## Strict interleaved ABBA — 1 warmup + B A A B x3 = 12 timed legs (6 A + 6 B)

A = candidate (r25-cand), B = base (r25-base). One process per leg, flock-serialized on
/tmp/m2-gpu-9070.lock. N=8192 prefill + 256-token decode per leg, seed 0, EOS suppressed.
Raw ndjson: /tmp/r25/abba-r25-N8192.ndjson (on jw14m2-linux, deleted after the run).

| order | arm | prefill tok/s | decode tok/s | ids digest |
|---|---|---|---|---|
| 1 (warmup) | A | 3187.25 | 83.13 | d123d70f81634121 |
| 2 | B | 3299.03 | 84.57 | d123d70f81634121 |
| 3 | A | 3090.03 | 82.75 | d123d70f81634121 |
| 4 | A | 3037.49 | 83.16 | d123d70f81634121 |
| 5 | B | 3072.55 | 83.10 | d123d70f81634121 |
| 6 | B | 3123.29 | 83.09 | d123d70f81634121 |
| 7 | A | 3263.76 | 85.18 | d123d70f81634121 |
| 8 | A | 3110.45 | 85.03 | d123d70f81634121 |
| 9 | B | 3304.30 | 83.45 | d123d70f81634121 |
| 10 | B | 3273.08 | 83.17 | d123d70f81634121 |
| 11 | A | 3296.06 | 83.76 | d123d70f81634121 |
| 12 | A | 3235.08 | 83.24 | d123d70f81634121 |
| 13 | B | 3386.23 | 86.68 | d123d70f81634121 |

Timed legs only (2-13): prefill median A=3172.77 vs B=3286.05 tok/s → **-3.45%**
(mean A=3172.15 vs B=3243.08 → -2.19%). Decode median A=83.50 vs B=83.31 tok/s →
**+0.23%** (mean 83.85 vs 84.01 → -0.19%). All 13 legs: single digest
d123d70f81634121, ids_first=[12076,1396,13071], ids_last=[13,561,62944] → 0-ULP
parity, identical greedy tokens. Smoke (N=2048, gen 32): cand decode 69.26 tok/s,
ids_sha256_16 ec26d6c1e5d88320.

## Gates

- scripts/ci/fused_parity_gate.py check: exit 0 on clean origin/main and on the
  candidate tree (51 gated kernels, 4 tolerances, 151 unverified, same counts).
- proofs/verify_pin.py: 13 pins match on clean origin/main (exit 0); on the candidate
  tree it flags overlay/mlx/backend/omarchy/primitives.cpp for Lean review (expected —
  the patch modifies it; pin would need review before any merge), exit 0.

## Verdict

The N256 (TILE_N=256 / LANES=512) wide-tile variant is **NOT default-ON** on GFX1201:
prefill at N=8192 regresses -3.45% median wall-clock vs the N128 base and decode is
within noise (+0.23% med), with 0-ULP output parity on all 13 legs. The >= +3.0%
real wall-clock win with zero regression on the other phase gate is not met; the code
stays out of main (receipts-only PR on a fresh origin/main branch).

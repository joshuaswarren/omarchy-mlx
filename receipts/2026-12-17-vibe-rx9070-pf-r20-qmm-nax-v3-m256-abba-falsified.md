# 2026-12-17 — vibe-rx9070-prefill R20: QmmPrefillQ4Coopmat16NaxV3M256K32BF16 (M256 wide tile) FALSIFIED on RADV GFX1201

Run: vibe-rx9070-prefill #20 on jw14m2-linux, AMD Radeon RX 9070 (RADV GFX1201,
0001:05:00.0) only — `VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json`
+ `MLX_OMARCHY_FOREIGN_ICD` + `MLX_OMARCHY_ALLOW_NON_APPLE=1` +
`MESA_VK_DEVICE_SELECT=1002:7550!`; the asahi (M2 iGPU) ICD is never loaded.
Every leg reports `device = "AMD Radeon RX 9070 (RADV GFX1201)"`.
Model: nvythong/Qwen3.8-4B-Distill-mlx-4Bit. Non-repeating prompt (16 distinct
sentences cycled), prompt sha256_16 = d2bb0d356d81a8bf (N=2048) /
per-N prompt digest identical across all legs of a run.

## Isolation (the r20 venv-copy bug, fixed)

r20-cand had been `cp -r`'d from r20-base, so its `bin/pip` shebang pointed at
r20-base and both venvs ended with the SAME libmlx (md5 2a4475f0…, candidate
binary in both). Rebuilt cleanly from wheels:

- base wheel: mlx_omarchy-0.32.4.dev202612171049+diag.8a23250 (clean origin/main
  8a23250be, patch stashed; warm-tree rebuild), sha256 b590248e…,
  libmlx.so md5 **82c2c9b64165eb328ea97d733c038711**, V3M256 strings = 0
- cand wheel: mlx_omarchy-0.32.4.dev202612171044+diag.8a23250 (8a23250be + NAX V3
  M256K32 patch), sha256 4a01f6f1…, libmlx.so md5 **82cd0db3cd587bda23c971ae10cfd2d8**,
  V3M256 strings = 1
- r20-base reinstalled from base wheel (own pip), r20-cand recreated as a fresh
  `python3.14 -m venv` and installed from the cand wheel. Distinct md5 verified.

## Strict interleaved ABBA — 1 warmup + B A A B x3 = 12 timed legs (6 A + 6 B)

A = candidate (r20-cand), B = base (r20-base). One process per leg, flock-serialized.

### N=2048, gen=32 — raw ndjson: ~/scratch/r20-abba-r20-N2048.ndjson (copy)

| order | arm | prefill tok/s | decode tok/s | ids digest |
|---|---|---|---|---|
| 1 (warmup) | A | 3632.67 | 56.84 | d8cec1d1d3c80d83 |
| 2 | B | 4496.62 | 81.12 | d8cec1d1d3c80d83 |
| 3 | A | 4051.72 | 71.00 | d8cec1d1d3c80d83 |
| 4 | A | 4930.67 | 71.41 | d8cec1d1d3c80d83 |
| 5 | B | 4584.58 | 81.82 | d8cec1d1d3c80d83 |
| 6 | B | 5290.08 | 84.36 | d8cec1d1d3c80d83 |
| 7 | A | 4044.63 | 71.60 | d8cec1d1d3c80d83 |
| 8 | A | 4077.75 | 68.93 | d8cec1d1d3c80d83 |
| 9 | B | 4583.85 | 81.79 | d8cec1d1d3c80d83 |
| 10 | B | 5280.37 | 84.46 | d8cec1d1d3c80d83 |
| 11 | A | 4069.65 | 71.05 | d8cec1d1d3c80d83 |
| 12 | A | 4047.45 | 69.38 | d8cec1d1d3c80d83 |
| 13 | B | 4604.87 | 74.81 | d8cec1d1d3c80d83 |

Timed legs only: prefill median A=4060.68 vs B=4594.73 tok/s → **-11.62%**
(mean -12.55%). Decode median A=71.03 vs B=81.81 tok/s → **-13.18%**.
All 13 legs: single digest d8cec1d1d3c80d83, ids_first=[17967, 13, 462],
ids_last=[4031, 310, 17724] → 0-ULP parity, identical greedy tokens.

### N=512, gen=32 — raw ndjson: ~/scratch/r20-abba-r20-N512.ndjson (copy)

| order | arm | prefill tok/s | decode tok/s | ids digest |
|---|---|---|---|---|
| 1 (warmup) | A | 2457.98 | 72.28 | bb41d754149ea195 |
| 2 | B | 2802.72 | 80.20 | bb41d754149ea195 |
| 3 | A | 2394.98 | 70.81 | bb41d754149ea195 |
| 4 | A | 2341.52 | 67.01 | bb41d754149ea195 |
| 5 | B | 2801.64 | 80.66 | bb41d754149ea195 |
| 6 | B | 2853.68 | 81.95 | bb41d754149ea195 |
| 7 | A | 2490.64 | 72.27 | bb41d754149ea195 |
| 8 | A | 3219.40 | 71.15 | bb41d754149ea195 |
| 9 | B | 3550.20 | 84.20 | bb41d754149ea195 |
| 10 | B | 2863.05 | 79.80 | bb41d754149ea195 |
| 11 | A | 3212.43 | 78.47 | bb41d754149ea195 |
| 12 | A | 2463.02 | 71.01 | bb41d754149ea195 |
| 13 | B | 2815.79 | 81.53 | bb41d754149ea195 |

Timed legs only: prefill median A=2476.83 vs B=2834.73 tok/s → **-12.63%**.
Decode median A=71.08 vs B=81.09 → **-12.35%**. Single digest across all
legs → 0-ULP parity.

## Gates

- fused_parity_gate.py check: PASS on clean origin/main (51 gated, 4 tolerances,
  151 unverified) and on the candidate tree (same counts).
- proofs/verify_pin.py: PASS on clean origin/main (13 pins match); on the
  candidate tree it flags primitives.cpp (expected — the patch modifies it;
  pin would need review before any merge).

## Verdict

The M256K32 wide-tile twin is **FALSIFIED** as a default-ON prefill route on
GFX1201: -11.62% (N=2048) / -12.63% (N=512) median wall-clock prefill vs the
M128K32 base, plus a -13% decode delta, with 0-ULP output parity. The +3.0%
gate is not met; the code stays out of main (receipts-only PR).

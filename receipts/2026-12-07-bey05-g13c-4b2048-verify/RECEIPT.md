# BEY-05 verify: G13C shipped defaults vs env-emulated pre-#1390 (4B@2048)

## Claim

Matched disjoint ABBA on jw16 (M1 Max G13C) at main `ca3bf76db59`
(wheel `0.32.4.dev202612070536+14212d2c2d`, contains merged BEY-05 #1390 +
#1640): shipped G13C defaults (SDPA `BLK=8` at k_len>=1024 + lm_head
`R2S16`) vs env-emulated pre-#1390 defaults (`MLX_OMARCHY_SDPA_G13C_BLK=4`
`MLX_OMARCHY_LM_R2S16=0`) on the same wheel, one process per leg, BABA
interleave, 4 pairs per cell, decode-phase-only timing (95 tokens after
prefill, token-id prompt).

- **4B@2048**: shipped med **82.4** vs old med **82.6** tok/s — parity
  within box noise (see Noise below); greedy ids_sha identical on every leg
- **4B@512**: shipped med **94.0** vs old med **94.2** — parity
- **9B@2048** (Qwen3.5-9B-4bit): shipped med **52.35** vs old **52.14**
  (+0.4%) — no regression
- Zero regression on every disjoint cell.

## Environment

- Host: jw16 M1 Max laptop, `Apple M1 Max (G13C C0)`, vendorID 0x10005 /
  deviceID 0x6001, Vulkan apiVersion 1.4.363
- Kernel: 7.3.0-2-20261110.1-lab-ARCH (asahi)
- Driver: Borealis `Mesa 26.3.0-devel (git-a47a8a6766)` via
  asahi_icd.aarch64.json; mesa-aurora pkg
  `1:26.3.0_devel.20261201.234660.a47a8a6766b-1`
- Wheel: `mlx_omarchy-0.32.4.dev202612070536+14212d2c2d9a1300cff16c847774cb3fd0c17185`
  (cp314), ancestor of main tip `ca3bf76db59` — includes all merged BEY-05
  work (env overrides `#1640`, G13C defaults `#1390`)
- Models: `mlx-community/Qwen3-4B-Instruct-2507-4bit` (safetensors sha256
  `2a73c6c2…`), `mlx-community/Qwen3.5-9B-4bit` (`a68b8755…`)
- Harness: `dec_cell.py` (this dir) — `mlx_lm.generate_step`, warmup,
  decode-only timing, ids_sha per leg. `abba.sh` runs BABA-interleaved
  processes under `flock /tmp/m1-gpu.lock`.

## Measurement

### 4B@2048 (target cell)

| pair | B (shipped) | A (old) | A | B |
|---|---|---|---|---|
| 1 | 74.08 | 78.75 | 64.13 | 79.25 |
| 2 | 82.39 | 82.41 | 71.19 | 82.43 |
| 3 | 82.54 | 83.04 | 82.97 | — |
| 4 | 82.65 | 82.93 | 82.60 | 82.46 |

medians: B 82.4 / A 82.6 — ids_sha `047c270fb3c53aae` every leg.

### 4B@512

B: 94.16 93.24 93.90 94.27 93.36 94.11 94.36 93.59 → med 94.0
A: 93.58 94.37 94.21 94.09 94.23 93.60 94.27 94.48 → med 94.2
ids_sha `7b2a1fdfad969cea` every leg.

### 9B@2048

B: 52.15 52.42 52.40 52.33 52.36 52.31 52.38 52.24 → med 52.35
A: 52.23 52.15 52.29 52.04 52.39 52.05 52.12 51.95 → med 52.14
ids_sha `d288934689340478` every leg.

## Noise

Box state during the run was contended (load 1.7-3.4; persistent
`ane-run --repeat 50000` and a llama-server on the eGPU; transient
strata-inkling benches). Steady legs cluster at 82.4-83.0 for both arms;
intermittent dips to 64-71 hit both arms. The merged +0.43% #1390 win is
below this window's noise floor — this receipt verifies **no regression at
current main**, not the +0.43% magnitude (see #1390 body for the
quiet-window measurement). Absolute decode reads ~82 tok/s this window vs
the 99.49 #1135-era baseline — host-state drift, consistent with #1390's
own note (~90.5 in its window).

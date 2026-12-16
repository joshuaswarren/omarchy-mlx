# 2026-12-16 vibe-rx9070: GDN conv-norm + SDPA-Hd256 decode kernel internals on RADV GFX1201 (RSI-1 #12799)

Host: jw14m2-linux, AMD Radeon RX 9070 (RADV GFX1201, 0001:05:00.0, 64 CUs, wave64).
Model: nvythong/Qwen3.8-9B-Distill-mlx-4Bit (hidden 4096, inter 12288, hd 256,
24 GDN + 8 full-attention layers).
Builds (diag wheels, MLX_OMARCHY_GPU_PROFILING=ON):
- before = origin/main 251b4a38a clean (venv vibe-rx9070-occ, wheel +diag.aade0d7d,
  code-identical tree)
- after  = 251b4a38a + two shader-only edits (venv vibe-rx9070-gdn, wheel
  +diag.251b4a3 0.32.4.dev202612160751)
Bench: scripts/bench_decode.py, prompt "What is the capital of France?"
--raw-prompt, MLX_DISABLE_COMPILE=1, VK_ICD_FILENAMES=radeon_icd.json,
256-token legs under flock /tmp/m1-gpu.lock.

## Step 1 — profile (MLX_OMARCHY_GPU_PROFILE + RADV_DEBUG=shaders), 64-token decode

Base (131.95 ms GPU total, matches #2471):
- SdpaDecodeNativeRopeOutgateBF16Hd256:        6.65 ms ( 5.0%), grid (16,1,1), wg 256,
  32800 B shared, 54 barriers, 256 VGPR (register-maxed: 1 WG/CU)
- GatedDeltaDecodeConvNormBF16Sg32Fast:        7.60 ms ( 5.8%), grid (32,1,1), wg 1024,
  3592 B shared, 3 barriers, 96 VGPR

Both kernels leave most CUs idle (16 and 32 workgroups on 64 CUs).

## Step 2 — levers tested (each in its own diag build, 64-token profile)

1. SDPA output-dim split x4 (grid (16,4,1), slice = WorkGroupID.y, per-d
   accumulation order unchanged, K-write on slice 0 only):
   6.65 -> 8.47 ms (+27%). FALSIFIED — 4x redundant K-row reads blow L2.
2. SDPA score-loop vectorized K loads (KeyCache as uvec4, 8 bf16 per
   16-byte load, alignment guaranteed by the existing dispatch gate):
   6.65 -> 8.42 ms (+27%). FALSIFIED — scalar 2-byte loads coalesce better
   across the warp on GFX1201 than per-thread uvec4s here.
   (First attempt also broke parity via an out-of-bounds s_krow index in the
   packed K write; fixed and re-verified 0-ULP before measuring the loss.)
3. GDN_DVSPLIT (4x256 per head): previously falsified on this device
   (2026-12-10-radv-gfx1201-gdn-sg32.md: 3.66 vs 2.98 ms) — not retested.

## Step 3 — shipped changes (both bit-exact by construction, default-on, no host change)

- gated_delta_decode_conv_coalesced.comp (GDN_SG32_FAST phase 2): the 12
  scalar shared reads of sk/skg/sq per lane (c0..c0+3, c0 = lane*4) become
  three 16-byte vec4 LDS.128 loads; identical values, identical fma order.
  Kernel: 7.60 -> 7.33 ms (-3.5%) on the 64-token profile.
- sdpa_decode_native_rope.comp (max phase): on 32-lane devices (`apple`
  flag) the 256-lane binary max tree (9 barriers) becomes strided
  per-lane scan + subgroupMax per 32-lane subgroup + one 8-way
  subgroupMax combine (2 barriers); non-32-lane devices keep the
  shared-memory tree. IEEE max is exact and order-independent, so the
  row max is bit-identical; the exp-sum tree keeps its exact pinned
  order.
  Kernel: 6.65 -> 6.59 ms (-1.0%) on the 64-token profile.
Total decode GPU window: 131.95 -> 130.24 ms (-1.3%).

0-ULP: 64-token profile ids sha256_16 deea6e6347ce531d identical before/after;
all 256-token ABBA legs ids=b09e484e74f4037d on both arms (see below).

## Step 4 — matched interleaved ABBA, 6 pairs x 256 tokens (B=before, A=after)

- B (before): 72.85, 74.22, 71.40, 69.29, 73.90, 67.40  median 72.13, mean 71.51
- A (after):  72.78, 73.31, 67.58, 74.49, 68.08, 74.74  median 73.05, mean 71.83
- pair deltas: -0.10%, -1.22%, -5.35%, +7.50%, -7.88%, +10.89% (mixed, as expected:
  GPU is ~14% of wall on this bench, so a -1.3% GPU-window delta lands at
  ~0.2% e2e, below leg noise; leg range 67.4-74.7 on both arms)
- non-interleaved base legs (6): 71.88, 67.98, 74.87, 67.93, 69.22, 65.66
  median 69.60, mean 69.59
- every leg on both arms: ids sha256_16 = b09e484e74f4037d (0-ULP)

## Gates

python3 proofs/verify_pin.py -> 11 source pins match (exit 0; no pinned file
touched — shader-only diff). python3 scripts/ci/fused_parity_gate.py check ->
exit 0 (no new ComputeKernel; both edits reuse existing kernel names).
M2 Max Honeykrisp: the SDPA kernel is RADV-GFX1201-only (sdpa_native_rope_
hd256_part), so Apple never dispatches it; the GDN vec4-LDS change is
bit-exact by construction (same shared values, same arithmetic order).
macOS boot of jw14m2 (laptop/jw14m2) was unreachable from this host during
the run (Tailscale timeout), so no live Honeykrisp ABBA — flagged here.

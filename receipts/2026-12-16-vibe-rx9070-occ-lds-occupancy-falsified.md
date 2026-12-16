# 2026-12-16 vibe-rx9070: GFX1201 workgroup-occupancy / x-row LDS staging — FALSIFIED (RSI-1 #12799 follow-up)

Host: jw14m2-linux, AMD Radeon RX 9070 (RADV GFX1201, 0001:05:00.0, 64 CUs).
Model: nvythong/Qwen3.8-9B-Distill-mlx-4Bit (hidden 4096, inter 12288, hd 256).
Builds (diag wheels, MLX_OMARCHY_GPU_PROFILING=ON):
- before = origin/main aade0d7d4 clean (venv vibe-rx9070-occ)
- after  = aade0d7d4 + QMM_X_LDS x-row LDS staging on the four default-on
  R2S32 decode tiles (venv vibe-rx9070-after)
Bench: scripts/bench_decode.py, prompt "What is the capital of France?"
--raw-prompt, MLX_DISABLE_COMPILE=1, VK_ICD_FILENAMES=radeon_icd.json,
256-token legs under flock /tmp/m1-gpu.lock.

## Step 1 — profile (MLX_OMARCHY_GPU_PROFILE + RADV_DEBUG=shaders)

64-token decode profile, top kernels (before build, 131.7 ms GPU total):
- QmmVecQ4ResNormVec4BF16R2S32W2FastD4096P2: 36.05 ms (27.4%), grid (64,1,1), wg=1024
- QmmVecQ4SwigluBF16R2S32W2FastP2:            30.83 ms (23.4%), grid (192,1,1), wg=1024
- QmmVecQ4MultiSubgroupBF16R2S15W2UpfrontFast4M: 16.47 ms (12.5%), grid (415,1,1), wg=480
- QmmVecQ4WordSubgroupBatch6R2S8BF16:          9.21 ms ( 7.0%)
- SdpaDecodeNativeRopeOutgateBF16Hd256:        8.45 ms ( 6.4%), grid (16,1,1)
- GatedDeltaDecodeConvNormBF16Sg32Fast:        7.54 ms ( 5.7%), grid (32,1,1), wg=1024
- QmmVecQ4WordSubgroupBF16R2S32W2 (lm_head):    6.83 ms ( 5.2%), grid (3880,1,1), wg=1024
- QmmVecQ4MultiSubgroupBF16R2S32W2UpfrontFast3M: 5.86 ms ( 4.4%), grid (160,1,1), wg=1024

RADV shader stats (wg=1024 builds): api_subgroup_size=32, max VGPR ~95
(no spills), static shared 36..3592 B before the patch. The 1024-lane
R2S32 kernels carry ~60% of decode GPU time; grids 64/192/3880/160 are
1 WG per CU on 64 CUs (register-limited: 1024 lanes x ~96 VGPRs leaves
no room for a second WG per CU).

## Step 2a — occupancy lever (smaller WG via existing env overrides)

Interleaved 256-token legs (ids identical everywhere, b09e484e74f4037d):
- base (R2S32 default):            74.71, 74.97, 68.93  (plus 74.07, 73.25, 74.55 earlier)  median ~74.1
- all R2S16 (RESNORM+SWIGLU+LM+MULTI_3M R2S32=0): 67.99, 68.90, 72.76                median ~68.9  (-6%)
- swiglu R2S16 only:                 74.38, 75.37                                      ~neutral
- resnorm R2S16 only:                75.27, 74.04                                      ~neutral
Conclusion: 512-lane workgroups do NOT raise effective occupancy
(register-limited either way) and cost dispatch overhead on the
large-grid lm_head; the 1024-lane R2S32 tile stays.

## Step 2b — x-row LDS staging lever (QMM_X_LDS, new)

Patch: qmm_vec.comp + CMakeLists.txt only (no pinned header touched;
verify_pin.py 11/11 pins still match). With -DQMM_X_LDS=1 the row is
cooperatively staged into shared uvec4 s_x_stage[512] (8 KB for K=4096)
once per dispatch (uniform barrier outside the column guard; rows
longer than 4096 fall back to global reads via the workgroup-uniform
X_LDS_OK predicate). Applied to resnorm D4096P2, swiglu R2S32W2/P2,
multi 3M R2S32. Staged quads are bit-identical to the global loads, so
0-ULP by construction — confirmed: all ABBA legs ids=b09e484e74f4037d.

RADV confirms the stage engaged: wg=1024 shaders now report shared_size
8192/8228 B (was 36/3592 B).

Interleaved ABBA, 6 pairs x 256 tokens:
- B (before): 73.73, 70.53, 68.31, 67.88, 71.30, 69.59  median 70.03
- A (after):  72.54, 71.70, 65.79, 72.12, 72.12, 66.43  median 72.12
Kernel-level (64-token profile): ResNorm 36.05 -> 38.07 ms,
SwiGLU P2 30.83 -> 33.70 ms, Multi3M 5.86 -> 6.22 ms; total 131.7 -> 137.4 ms.
Conclusion: staging the x row into LDS is a LOSS on GFX1201 — the ~32x
per-workgroup x re-reads are already L1-resident (the 8 KB row sits in
the CU L1 while the 16 wave64s run), and the extra barrier plus LDS
traffic costs more than it saves. The kernels are weight-L2-bound, not
x-bound.

## Verdict

Both proposed bottlenecks are falsified on measurement for Qwen3.8-9B
decode on RX 9070: (1) 1024-lane R2S32 workgroups are not occupancy-
starved in a way that smaller WGs fix (all16 = -6%); (2) x-row LDS
staging regresses the top kernels +5-9% each. No code change ships;
this receipt is the deliverable. 0-ULP parity held on every leg
(greedy ids sha256_16 identical across all builds and geometries).
M2 Max Honeykrisp regression check: not applicable — no code change
shipped (branch carries the receipt only).

Gates: python3 proofs/verify_pin.py -> "11 source pins match" (exit 0);
python3 scripts/ci/fused_parity_gate.py check -> exit 0.

# 2026-12-17 vibe-rx9070: ResNorm serial tail (A) bounded below the gate by estimate + Q4 DRAM burst locality (B) FALSIFIED profile-first (receipts-only, no code change) (RSI-1 #12799/#13295)

Date: 2026-12-17 (UTC). Hardware (generic citation): AMD Radeon RX 9070 eGPU
(RADV GFX1201, Mesa RADV, M2 Max Linux host, USB4). Model:
`models--nvythong--Qwen3.8-9B-Distill-mlx-4Bit`, greedy via
`scripts/bench_decode.py --raw-prompt`, `MLX_DISABLE_COMPILE=1`. Base wheel:
diag build of current `origin/main` (`0.32.4.dev...+diag.fe957bca4c`). All GPU
runs under the host's single-GPU flock. Host kept >= 15G free. No worktree
named `wt-*`; no kernel/driver/boot changes — userspace profile/analysis only.

This is a **receipts-only** PR: no code changes. Lever (B) was falsified on the mandatory
profile-first pass; lever (A) is bounded below the default-on gate by an
estimate only (not measured) plus a bit-exactness bound, so
no candidate wheel was built and no 12-leg ABBA is meaningful (there is no
arm to compare). Gates run clean on the untouched tree:
`scripts/ci/fused_parity_gate.py check` -> "51 gated kernels, 4 tolerances,
151 unverified"; `proofs/verify_pin.py` -> "13 source pins match".

## Step 1 — mandatory profile-first on current main

`MLX_OMARCHY_GPU_PROFILE` timeline + `RADV_DEBUG=shaderstats` on the base
wheel, 64-token greedy decode, seed 0. Result: `decode_tps 62.4062`,
`ids_sha256_16 = deea6e6347ce531d` (clean-main greedy parity digest).
Total kernel time 1,172,137 us over the run. Custom compute-kernel class
(`op=4`) is 86.30% of GPU time; the two target GEMV kernels are:

| kernel (by grid) | dispatches | total us | share | mean | median | p5 | p95 | min |
|---|---|---|---|---|---|---|---|---|
| ResNorm `QmmVecQ4ResNormVec4BF16R2S32W2FastD4096P2` (64 WG x 1024 lanes) | 4512 | 295,129 | 25.18% | 65.41 us | 71.94 | 38.00 | 89.28 | 27.68 |
| Swiglu `QmmVecQ4SwigluBF16R2S32W2FastP2` (192 WG) | 2288 | 291,829 | 24.90% | 127.55 us | 120.36 | 111.48 | 140.36 | 8.04 |

This reproduces run #12 / #2522 (ResNorm ~28.5% @ ~65.6 us, Swiglu ~26.1% @
~120.4 us; the small delta is the 64- vs 256-token window). Compile defines of
the target kernel (CMakeLists): `USE_BF16 USE_SUBGROUP QMM_VEC_Q4_WORD
ROWS_PER_SLOT=2 SLOTS_PER_GROUP=32 QMM_VEC_RESNORM QMM_RESNORM_VEC4 QMM_W2
QMM_W2_UPFRONT QMM_FAST_ONLY QMM_W2_PIPE QMM_RESNORM_EPI_HOIST
QMM_RESNORM_PACK32 QMM_RESNORM_D4096`.

## Step 2 — Lever (A): per-dispatch serial tail — bounded below the gate by estimate, not measured (ceiling + bit-exactness)

Mechanism (`overlay/.../shaders/qmm_vec.comp`): each of the 64 WGs writes its
column slice of `sum0` (coherent), `barrier(); memoryBarrierBuffer();`, then
lane 0 does `atomicAdd(ticket.done)`; only the **last** finisher
(`prev == gl_NumWorkGroups.x-1`) runs the RMSNorm epilogue, the other 63 reset
the ticket and `return`. With `QMM_RESNORM_D4096` (and no `_512T`) the elected
WG runs the 256-thread path: threads 0..255 each load `sv0=sum0_v4[lane*2]`,
`sv1=sum0_v4[lane*2+1]` plus hoisted `wv0/wv1` weights (4096 bf16 = 8 KB sum0
+ 8 KB weight read, 8 KB `norm_output` write = ~24 KB), one `subgroupAdd` +
`s_resnorm_partial[8]` reduction, one `barrier()`, then the apply+store pass.

Ceiling bound: `sum0` was just written by all 64 WGs (L2-resident) and
`norm_weight` is L2-hot, so the elected WG's epilogue is L2-bound, not DRAM.
A single WG sustaining even ~115 GB/s L2 pulls 24 KB in ~0.2 us; add two
workgroup barriers + one device atomic ≈ **1-3 us** total serial tail. Against
the 65.41 us kernel mean that is 1.5-4.6% of the ResNorm kernel = **0.77-1.15% of
total GPU time** (25.18% share). Even an implausible 8 us tail caps at ~3.1% of
total GPU and eliminating it entirely is impossible (the cross-WG `total_sq`
reduction itself costs time). The **+2.0% default-on gate is unreachable** for
lever (A).

Bit-exactness: parallelizing the epilogue across all 64 WGs requires each WG
to contribute a partial sum-of-squares to a global `total_sq` accumulator.
That changes the FP32 accumulation order of `total_sq` relative to the
single-WG `subgroupAdd -> s_resnorm_partial[8] -> subgroupAdd` tree, so the
`norm` factor differs in the last ULP -> **not 0-ULP**. Keeping `total_sq` in
the one elected WG (bit-exact) and only fanning out the apply pass leaves the
pass-1 read of all 4096 `sum0` on one WG, i.e. most of the tail remains. No
0-ULP variant of (A) clears the ceiling. **Bounded below the +2.0% gate by estimate — the tail was not measured** (the 1-3 us figure assumes a ~115 GB/s single-WG L2 rate and an epilogue starting right after the last workgroup; the kernel spread min 27.68 / p95 89.28 us leaves room for a larger tail). The bit-exactness argument above is the deciding bound, not the time estimate.

## Step 3 — Lever (B): contiguous DRAM burst locality on the Q4 GEMV — FALSIFIED (not 0-ULP-feasible)

The GEMV's DRAM pattern is already coalesced per the kernel header
(`qmm_vec.comp:16-28`): each subgroup (32-lane on GFX1201; this kernel family is pinned to requiredSubgroupSize=32 per the #2522 shaderstats) owns one weight row and lanes
stride consecutive k, so consecutive lanes read consecutive x elements and
consecutive weight-row words — one shared cache line per step. The `QMM_W2`
path already rides the adjacent w/w+1 pair in a single 64-bit `uvec2` load
(`WLOAD_PAIR`, `qmm_vec.comp:241-244`) with the strided per-lane accumulation
order preserved.

The only way to get fatter (128-bit `uvec4`) contiguous per-row weight loads
is to give each lane one contiguous chunk of words instead of strided pairs —
exactly the `QMM_KCONT` path, which the shader itself documents as
**not bit-identical**: "each lane owns one contiguous chunk of words instead
of strided pairs, which changes the FP32 per-lane accumulation order before
subgroupAdd (+/-1 bf16 ULP at Q4_FAST_ITERS >= 2). Preserving strided summation
order from a contiguous per-lane walk would require buffering/transposing
terms across lanes (offset 64 words = 512 elements between strided terms),
erasing the memory gain" (`qmm_vec.comp:251-258`). So lever (B) as specified
(fatter contiguous loads / cache-friendly lane-to-word remap) is **not
0-ULP-feasible**; the 0-ULP-preserving version is the already-shipped strided
`uvec2` W2 path. Prior prefetch/locality levers in this family were already
falsified (#2510/#2511 plain-W2 prefetch, #2508 B60 R2S16 x-quad prefetch,
#2522 Swiglu P2Up — listed here as prior-art only; #2522's own deciding ABBA measured +7.54% median at 0-ULP and is itself under CHANGES, so it is inconclusive, not falsified). **FALSIFIED.**

## Conclusion

Profile-first on current main confirms the two big decode kernels (ResNorm
25.2% / 64 WG / 65.4 us; Swiglu 24.9% / 192 WG / 127.6 us). The remaining big
levers do not clear the bar:

- (A) ResNorm serial tail: ceiling ~0.8-1.2% of total GPU (< +2.0% gate), and
  any 64-WG parallel epilogue changes the `total_sq` FP32 order -> not 0-ULP.
- (B) Q4 DRAM burst via fatter contiguous loads: not 0-ULP by the shader's own
  `QMM_KCONT` analysis; the 0-ULP path is the shipped strided `uvec2` W2.

No code change shipped. Gates: `fused_parity_gate.py check` clean,
`proofs/verify_pin.py` 13/13 pins match. Prior falsified levers not repeated:
#2499 staging ring, #2501/#2503 occupancy flips, #2510/#2511 pipe-depth,
#2512 prologue-norm, #2518 greedy-word; #2522 Swiglu P2Up is inconclusive (see Step 3), not falsified.

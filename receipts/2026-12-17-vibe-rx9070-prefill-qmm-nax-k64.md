# GFX1201 prefill kernel profile at cap=512 + NAX V2 TILE_K=64 lever (RSI-1 #12799/#13295)

Part: `AMD Radeon RX 9070 (RADV GFX1201)` eGPU on aarch64 Linux, Mesa RADV
26.3.1, Vulkan apiVersion 1.4.363, `maxComputeSharedMemorySize=65536`,
`maxComputeWorkGroupInvocations=1024`, `subgroupSize` 32..64. Model:
`nvythong/Qwen3.8-9B-Distill-mlx-4Bit` (qwen3_5, hidden 4096, inter 12288,
32 layers = 24 GDN + 8 full, head_dim 256, q4 affine group 64), fixed prompt
= one seed sentence repeated to exactly N tokens, greedy, 16 decode tokens.

Setup: omarchy-mlx `7bc2eac15c` (clean main) diagnostics wheel
`0.32.4.dev202612170527+diag.7bc2eac` (per-dispatch VkQueryPool harness),
mlx_lm pinned `94cdcae13` + repo patch series, `MLX_DISABLE_COMPILE=1`, GPU
lock per leg, `FENCE_CAP_OVERRIDE=512` (the #2528 lever, applied via env on
both arms of every run here), profile env `MLX_OMARCHY_GPU_PROFILE=<ndjson>` +
`RADV_DEBUG=shaderstats` for the profiled legs.

## Profile at cap=512 (the regime #2528 unlocked)

Per-dispatch GPU profile, 3 reps per N, Qwen3.8-9B-4Bit:

N=512 (GPU busy 49.4% of the qmm share shown against 3681 ms busy / 3 prompts):

| rank | kernel | share | total ms | ms/prompt | mean |
|---|---|---|---|---|---|
| 1 | `QmmPrefillQ4Coopmat16NaxV2M128K32BF16` | 49.4% | 1818.2 | 606.1 | 311.8 us |
| 2 | `QmmVecQ4SwigluBF16R2S32W2FastP2` | 6.1% | 223.8 | 74.6 | 137.1 us |
| 3 | `QmmVecQ4ResNormVec4BF16R2S32W2FastD4096P2` | 6.0% | 221.1 | 73.7 | 67.7 us |
| 4 | `CastBF16F32` | 4.5% | 165.4 | 55.1 | 155.6 us |
| 5 | `CopyGeneralU128` | 4.2% | 153.6 | 51.2 | 47.8 us |

N=2048 (GPU busy fraction 40.5% overall; 11805 ms busy / 3 prompts):

| rank | kernel | share | total ms | ms/prompt | mean |
|---|---|---|---|---|---|
| 1 | `QmmPrefillQ4Coopmat16NaxV2M128K32BF16` | 57.6% | 6799.9 | 2266.6 | 291.5 us |
| 2 | `CastBF16F32` | 6.1% | 722.5 | 240.8 | 160.9 us |
| 3 | `CopyGeneralU128` | 5.3% | 626.3 | 208.8 | 48.7 us |
| 4 | `FusedChainF32` | 4.0% | 475.1 | 158.4 | 103.1 us |
| 5 | `BinaryVecBF16` | 2.7% | 324.0 | 108.0 | 31.9 us |

The #1 prefill kernel is unambiguous at both N: the NAX V2 q4 coopmat16
M128K32 BF16 GEMM at 49-58% of GPU time (23328 dispatches at N=2048, mean
291.5 us; grid (n_tiles, 1, 1) with the m-tile loop inside the workgroup).
Contrast cap=64 at N=2048 (#2528 receipt): same kernel at 58.0%, mean
303 us — the fence cap fixed the chunk-join tax, not the kernel.

RADV shaderstats for the M128K32 build: VGPR=120, SGPR=108, 0 spills,
LDS=24576 B, code 12692 B -> 2 workgroups/CU by both registers and LDS.

## Lever: TILE_K=64 build of the same kernel (opt-in, default OFF)

`QmmPrefillQ4Coopmat16NaxV2M128K64BF16` =
`shaders/qmm_prefill_coopmat16_nax_v2_bf16.comp -DQMM_BITS=4 -DTILE_M=128
-DTILE_K=64`, selected only by `MLX_OMARCHY_QMM_NAX_V2_K64=1` (and
`max_compute_shared_memory_size >= 40960`). The per-16-k accumulation
order and the staged values are identical to the K32 build, so output bits
are unchanged; only the staged-K step (barrier count per n-tile) doubles.
LDS rises 24576 -> 40960 B, so occupancy drops 2 -> 1 workgroup/CU.

First K64 build exposed a real shader bug: the TILE_M=128 X-staging branch
hardcoded `X_V4_PER_T=4` (32 elems/row/step), half of a 64-deep step, so
the first K64 wheel produced `ids_sha256_16=51639f22e3466e74` at N=2048
instead of `13a235656a13a1d2`. Fixed by staging 8 vec4 per lane (chunks
at elem 0 and 32); the fixed wheel reproduces the base digest exactly.

Candidate wheel: `0.32.4.dev202612170646+diag.dd1d30a4f`.

## Strict interleaved ABBA (1 warmup + B A A B x3, 13 legs per N)

Both arms: same candidate wheel `dd1d30a4f` at `FENCE_CAP_OVERRIDE=512`;
B = `MLX_OMARCHY_QMM_NAX_V2_K64=0`, A = `=1`. Legs in protocol order
(warm, then B A A B x3):

| N | leg tps (protocol order) | B med | A med | true-ABBA median | ids_sha256_16 (all 13 legs) |
|---|---|---|---|---|---|
| 512 | warm 699.51; 691.47, 706.27, 696.15, 762.00, 696.37, 785.19, 710.81, 758.08, 754.16, 657.34, 776.58, 669.54 | 725.27 | 708.54 | **-2.31%** | `d9ae916329303124`, 0-ULP |
| 2048 | warm 826.44; 785.25, 812.97, 823.40, 775.20, 734.89, 819.14, 820.29, 785.61, 805.11, 791.05, 809.62, 795.22 | 785.43 | 816.05 | **+3.90%** | `13a235656a13a1d2`, 0-ULP |

Per-pair deltas vs the leading B of each round: N=512 +2.14 / +0.68 /
+12.75 / +2.07 / -12.84 / +2.97%; N=2048 +3.53 / +4.86 / +11.46 / +11.62 /
-1.75 / +0.56% (noisy legs; the median is the reported statistic).

A first, non-strict pass (same wheel, colliding leg tags, 3 pairs per N)
measured +1.09% at N=2048 and -7.66% at N=512. A second strict 13-leg run
(same protocol, fresh legs) measured N=512 -1.42% (B med 706.93 vs A med
696.86, 0-ULP `d9ae916329303124` all 13 legs) and N=2048 +1.85% (B med 812.48
vs A med 827.52, 0-ULP `13a235656a13a1d2` all 13 legs; per-pair +3.99 /
-3.46 / +1.31 / +4.78 / +1.76 / +1.44%).

## Decision

Receipts-only: the lever stays opt-in (`MLX_OMARCHY_QMM_NAX_V2_K64=1`,
default off). Across two strict 13-leg runs the true-ABBA median at N=2048
is +3.90% and +1.85% (not stable at the >= +3.0% default-on gate), and N=512
is negative in both runs (-2.31%, -1.42%) — the 40960 B LDS of the K64 build
halves occupancy to 1 workgroup/CU, which costs more at short prompts than
the halved barrier count buys. 0-ULP parity holds on every leg of every
run (structural: identical per-16-k accumulation order and staged values).
The K64 kernel variant remains compiled in and env-selectable for future
re-measurement; the TILE_M=128/TILE_K=64 X-staging fix is the durable
finding (without it the K64 build is not bit-exact).

## Gates

- `python3 scripts/check_compute_kernel_wiring.py`: ok (enum/dispatch/shader rows consistent).
- `python3 scripts/ci/fused_parity_gate.py check`: exit 0.
- `python3 proofs/verify_pin.py`: 13 source pins match, exit 0
  (primitives.cpp pin re-stamped for this change).

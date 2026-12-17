# 2026-12-17 RADV GFX1201 decode: shaderstats diagnosis of the 330 vs ~590 GB/s QmmVec latency gap + depth-3-prefetch (QMM_W2_PIPE4) swiglu lever — FALSIFIED (+0.13% median, 0-ULP all 13 legs, receipts-only) (RSI-1 #12799/#13295)

RSI-1 #12799/#13295 decode attack on the AMD RX 9070 eGPU (RADV GFX1201,
RDNA4, USB4), lab host name withheld. Model:
`nvythong/Qwen3.8-9B-Distill-mlx-4Bit` (fully cached 4.8 GB snapshot).
512-token prompt + 64 greedy tokens, seed 0, `MLX_DISABLE_COMPILE=1
MLX_OMARCHY_DEFER_TOKENS=0`, `VK_ICD_FILENAMES`/`MLX_OMARCHY_FOREIGN_ICD`
pinned to the Radeon ICD so the integrated Apple GPU was never enumerated,
`flock` on a private lock, fresh process per leg, host kept >= 15G free, no
worktree named `wt-*`, no kernel/driver/boot changes — userspace only.

## 1. Mandated profile first (`MLX_OMARCHY_GPU_PROFILE=<path>` + `RADV_DEBUG=shaders,shaderstats`, fresh pipeline cache)

Base wheel: diag build of `origin/main` @ `9fe37e0c0c`
(`mlx_omarchy-0.32.4.dev202612170414+diag.9fe37e0`). 64-token decode:
**59.88 tok/s** (16.7 ms/tok), 512-token prefill 455.9 tok/s,
`ids_sha256_16 = 1db427ba5c50e6a1`.

Steady-decode per-kernel GPU share (share of kernel time in the last 1 s
GPU-tick window; 10369 dispatches, ~62 tokens):

| share | grid | kernel |
|---|---|---|
| 27.8% | 64 | QmmVecQ4ResNormVec4BF16R2S32W2FastD4096P2 |
| 26.5% | 192 | QmmVecQ4SwigluBF16R2S32W2FastP2 |
| 14.5% | 415 | QmmVecQ4MultiSubgroupBF16R2S15W2UpfrontFast4M |
| 9.7% | 16 | SdpaDecodeNativeRopeOutgateBF16Hd256 |
| 6.4% | 32 | GatedDeltaDecodeConvNormBF16Sg32Fast |
| 6.3% | 3880 | QmmVecQ4WordSubgroupBF16R2S32W2 (lm_head) |
| 5.4% | 160 | QmmVecQ4MultiSubgroupBF16R2S32W2UpfrontFast3M |

QmmVec q4-GEMV family ~= 80% of decode GPU time. Matches the #2540 census.

RADV shader stats for the wg=1024 QmmVec builds (no VGPR/SGPR spills
anywhere): the resnorm D4096P2 tile sits at the **VGPR 256 ceiling**
(SGPR 108, LDS 33792, code 16740, 4 subgroups/SIMD, VMEM 33 / SMEM 41
clauses); the swiglu P2 tile is at VGPR 120 / LDS 24576 / 8 subgroups/SIMD.
Occupancy: the resnorm kernel's grid of 64 workgroups maps to **1 WG per CU**
(register-locked at 256 VGPR x 1024 lanes), so its entire latency hiding
rests on the in-WG software pipeline (depth 2). The swiglu kernel's grid of
192 gives 3 WGs/CU.

Roofline on this part (fresh `mx.sum` f32 pure-read probe, this wheel):
**518.7 / 561.6 / 589.9 GB/s** at 0.54 / 1.07 / 2.15 GiB. Decode streams
the ~4.8 GB q4 weight set in 14.63 ms/tok = **~330 GB/s = 56% of the read
ceiling**. DRAM bursts from the W2 tiles are 256 B per row per iteration
(32 lanes x uvec2); widening them per-lane is not bit-exact in this
layout (per-lane pair order fixes the accumulation order), and every
geometry/occupancy/pipe/fusion lever in the family was already falsified
on GFX1201 (#2540 and receipts/).

## 2. Candidate lever (new, untested on GFX1201): depth-3 prefetch swiglu tile — `QMM_W2_PIPE4`

New shader branch `QMM_W2_PIPE4` in the swiglu R2S32W2 fast-tile loop:
primes iterations 0 and 1, then issues iteration wi_+2's weight/scale/bias/x
loads before the wi_ fma block, so three iterations of DRAM requests stay
in flight (P2 keeps two). Identical quad/acc fma order — 0-ULP by
construction. New kernel `QmmVecQ4SwigluBF16R2S32W2FastP4` (appended before
Count), opt-in via `MLX_OMARCHY_SWIGLU_R2S32_P4=1` (default off; P2 stays
default). Candidate wheel: diag build of the same base + this change
(`mlx_omarchy-0.32.4.dev202612170931+diag.9fe37e0p4`), fresh venv, same
patched mlx-lm pin.

Dispatch verified: profile run with `MLX_OMARCHY_SWIGLU_R2S32_P4=1` shows
`QmmVecQ4SwigluBF16R2S32W2FastP4` dispatched 704 times, P2 zero — the arm
really ran the new kernel.

## 3. Strict interleaved ABBA: 1 discarded warm-up + `B A A B` x3 = 13 legs, same wheel

Arm B: env unset (P2). Arm A: `MLX_OMARCHY_SWIGLU_R2S32_P4=1`.
512-token prompt, 64 greedy tokens per leg.

| leg | arm | tok/s | ids_sha256_16 |
|-----|-----|-------|---------------|
| warm | A | 66.7985 (discarded) | 1db427ba5c50e6a1 |
| b1 | B | 66.8835 | 1db427ba5c50e6a1 |
| a1x | A | 61.1272 | 1db427ba5c50e6a1 |
| a1y | A | 63.1468 | 1db427ba5c50e6a1 |
| b1z | B | 60.9636 | 1db427ba5c50e6a1 |
| b2 | B | 60.5947 | 1db427ba5c50e6a1 |
| a2x | A | 61.3788 | 1db427ba5c50e6a1 |
| a2y | A | 61.7578 | 1db427ba5c50e6a1 |
| b2z | B | 62.7105 | 1db427ba5c50e6a1 |
| b3 | B | 61.3776 | 1db427ba5c50e6a1 |
| a3x | A | 60.9411 | 1db427ba5c50e6a1 |
| a3y | A | 60.3708 | 1db427ba5c50e6a1 |
| b3z | B | 60.3004 | 1db427ba5c50e6a1 |

B median **61.171** vs A median **61.253** tok/s = **+0.135% median**
(mean +0.30%). **0-ULP: all 13 legs share `ids_sha256_16 = 1db427ba5c50e6a1`,
identical to the base-wheel profile run.** Gate (+3.0% median) NOT met —
well inside leg noise, so this is a clean falsification, not a near-miss.

## Verdict

Receipts-only, no code change (the candidate wheel is not merged; the tree
stays on the P2 tile by default). Deeper per-WG prefetch on the swiglu tile
does not move decode: with 3 WGs/CU already resident the kernel is not
in-flight-starved, and the binding constraint remains the serial 168-dispatch
chain over q4-GEMV kernels streaming at ~330 GB/s against a ~590 GB/s
read ceiling, with the resnorm tile register-locked at 1 WG/CU (VGPR 256).
No single bit-exact kernel lever tested on GFX1201 so far moves decode
>= +3%.

## Gates

`scripts/ci/fused_parity_gate.py check`: 51 gated kernels, 4 tolerances — pass.
`proofs/verify_pin.py`: 13 source pins match. 0-ULP: all 13 ABBA legs share
`ids_sha256_16 = 1db427ba5c50e6a1`.

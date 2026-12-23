# 2026-12-17 RADV GFX1201 decode: profile-first + `MLX_OMARCHY_QMM_EPILOGUE_GEMV=1` epilogue-only GEMV route — FALSIFIED (-2.17% median, 0-ULP all 13 legs, receipts-only) (RSI-1 #12799/#13295)

RSI-1 #12799/#13295 decode attack on the RX 9070 eGPU (RADV GFX1201, RDNA4,
USB4), lab host name withheld. Model: `nvythong/Qwen3.8-9B-Distill-mlx-4Bit`
(fully cached 4.8 GB snapshot; the cached Qwen4-35B-A3B MoE entries hold
configs only — no weight blobs — so no MoE vehicle was available without a
large download, which the mission forbids). 512-token prompt + 64 greedy
tokens, seed 0, `MLX_DISABLE_COMPILE=1 MLX_OMARCHY_DEFER_TOKENS=0`,
`VK_ICD_FILENAMES`/`MLX_OMARCHY_FOREIGN_ICD` pinned to the Radeon ICD so the
integrated Apple GPU was never enumerated, `flock` on a private lock, fresh
process per leg, host kept >= 15G free, no worktree named `wt-*`, no
kernel/driver/boot changes.

## 1. Mandated profile first (`MLX_OMARCHY_GPU_PROFILE=1` + `RADV_DEBUG=shaderstats`)

Wheel: diag build of clean `origin/main` @ `9fe37e0c0c`
(`mlx_omarchy-0.32.4.dev202612170414+diag.9fe37e0`), patched mlx-lm venv.
64-token decode: **59.28 tok/s**, 771-token prompt prefill 441 tok/s,
`ids_sha256_16 = 305d778dc697fdec`. Phase-attributed decode (63 inter-token
intervals): **168 dispatches/token, 1 submission/token, 167 barriers/token,
GPU-busy 14.63 ms/tok** (wall 15.77 ms/tok, ~93% GPU-occupied).

Per-kernel decode GPU time (share of 14.63 ms/tok):

| ms/tok | x/tok | share | kernel |
|---|---|---|---|
| 4.216 | 64 | 28.8% | QmmVecQ4ResNormVec4BF16R2S32W2FastD4096P2 |
| 3.854 | 32 | 26.3% | QmmVecQ4SwigluBF16R2S32W2FastP2 |
| 2.175 | 24 | 14.9% | QmmVecQ4MultiSubgroupBF16R2S15W2UpfrontFast4M |
| 1.156 | 8 | 7.9% | SdpaDecodeNativeRopeOutgateBF16Hd256 |
| 0.987 | 24 | 6.7% | GatedDeltaDecodeConvNormBF16Sg32Fast |
| 0.942 | 1 | 6.4% | QmmVecQ4WordSubgroupBF16R2S32W2 (lm_head) |
| 0.800 | 8 | 5.5% | QmmVecQ4MultiSubgroupBF16R2S32W2UpfrontFast3M |

The QmmVec q4-GEMV family is ~77% of decode GPU time.

## 2. Roofline on this part (unlike G18G, decode is NOT at the memory rate)

Pure-read probe (`mx.sum` f32, 0.5-3.2 GiB): **540 -> 610 GB/s** read
bandwidth on GFX1201. The decode GEMV kernels stream the ~4.8 GB q4 weight
set in 14.63 ms/tok = **~330 GB/s**, i.e. ~54% of the measured read ceiling.
Every QmmVec shape (ResNorm/Swiglu/Multi/Word) lands at the same ~330 GB/s,
so the family is bound by a common per-dispatch limit (small per-WG work at
1-WG/CU register occupancy, latency-bound), not by DRAM peak. That leaves
real headroom, but every geometry/occupancy/pipelining lever on these kernels
was already falsified on GFX1201 (ResNorm R2S32=0 -9.7%, VEC4-plain -4%,
VEC -3.5%, MIDSB/T512 divergent digests; MULTI_4M_R2S15=0 -> R2S16 -7%;
all-R2S16, 2-WG/CU occupancy twins, x-row LDS staging, plain-W2 prefetch,
ResNorm-D4096P2 pipe-depth, SDPA out-dim/uvec4/expsum, GDN dvsplit,
early-kick, DEF_TOKENS, buffer-scoped barriers — see receipts/).

## 3. Candidate lever (untested on GFX1201): `MLX_OMARCHY_QMM_EPILOGUE_GEMV=1`

Single-member residual-Add epilogue GEMV groups
(`gemv_epilogue_only_part` is false on RADV GFX1201 — the env forces the
route on). Expected win: fold residual adds into the GEMV epilogue, cutting
dispatches and barriers out of the 168-dispatch serial chain. Same wheel both
arms; env-switch only.

## 4. Strict interleaved ABBA: 1 discarded warm-up + `B A A B` x3 = 13 legs, same wheel

Arm B: default (env unset). Arm A: `MLX_OMARCHY_QMM_EPILOGUE_GEMV=1`.
512-token prompt, 64 greedy tokens per leg.

| leg | arm | tok/s | ids_sha256_16 |
|-----|-----|-------|---------------|
| warm | A | 65.8673 (discarded) | b43fd5023e29cd65 |
| b1 | B | 65.6571 | b43fd5023e29cd65 |
| a1x | A | 64.8812 | b43fd5023e29cd65 |
| a1y | A | 65.5150 | b43fd5023e29cd65 |
| b1z | B | 71.6011 | b43fd5023e29cd65 |
| b2 | B | 67.8970 | b43fd5023e29cd65 |
| a2x | A | 65.4133 | b43fd5023e29cd65 |
| a2y | A | 67.9459 | b43fd5023e29cd65 |
| b2z | B | 68.7435 | b43fd5023e29cd65 |
| b3 | B | 65.4008 | b43fd5023e29cd65 |
| a3x | A | 65.3771 | b43fd5023e29cd65 |
| a3y | A | 65.9592 | b43fd5023e29cd65 |
| b3z | B | 65.9365 | b43fd5023e29cd65 |

B median **66.917** vs A median **65.464** tok/s = **-2.171% median**
(mean -2.503%). **0-ULP: all 13 legs share `ids_sha256_16 = b43fd5023e29cd65`.**
Gate (+3.0% median) NOT met — and the sign is negative, so this is a clean
falsification, not a near-miss.

## Verdict

Receipts-only, no code change: the epilogue-only GEMV route is a loss on
RADV GFX1201 (consistent with the documented BMG measurement that epilogue
tickets cost more than the composed fallback there). Decode on GFX1201
remains a latency-bound serial dispatch chain over q4-GEMV kernels streaming
at ~330 GB/s against a ~610 GB/s read ceiling; with all geometry, occupancy,
pipelining, fusion, and barrier levers already falsified on this part, no
single bit-exact kernel lever tested here moves decode >= +3%.

## Gates

`scripts/ci/fused_parity_gate.py check`: 51 gated kernels, 4 tolerances — pass.
`proofs/verify_pin.py`: 13 source pins match. 0-ULP: all 13 ABBA legs share
`ids_sha256_16 = b43fd5023e29cd65`.

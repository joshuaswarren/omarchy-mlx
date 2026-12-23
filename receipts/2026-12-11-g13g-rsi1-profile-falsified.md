# G13G (13-inch M1) RSI-1: decode/prefill profile + variant sweep — falsified dead end at the flag level

2026-12-11, wFW (google-ai-ultra/gemini-4-neon). RSI-1 dispatch (Main 13:08 CST): profile decode + prefill on the idle 13-inch M1 (G13G), attack the largest structural bottleneck (>=10%), verify with matched 4-pair ABBA + bit-exact greedy parity, or log the falsified dead end. This is that log.

## Setup
- Models on box: `Qwen3-4B-4bit` (dense Q4 affine g64, bf16, 2.332 GB peak) and `qwen35-0.8b-4bit` (hybrid 18 GDN + 6 full-attention layers, head_dim 256, attn_output_gate).
- Wheel: system `0.32.4.dev202612090258+c5a236c` (Dec 9 main — recent enough that every route default below is current). A fresh `origin/main` `23d1e6e8a` wheel build was attempted and failed at cmake configure; the 13-inch lacks the Vulkan development headers `find_package(Vulkan)` needs (`/usr/share/vulkan/icd.d/asahi_icd.aarch64.json` runtime is present, no `vulkan.hpp`). Fixing that is a pacman action outside this lane's scope; every sweep number below runs on the system wheel via live-read env flags, which the flagged routes honor.
- Profile: dispatch census via `MLX_OMARCHY_TRACE_DISPATCH=1` (kernel ids mapped through `compute.h`), wall TPS via `mlx_lm.generate --temp 0.0 --verbose true`.

## Roofline / dispatch breakdown
- **0.8B decode**: 160 tok/s = 6.24 ms/token; weights 0.462 GB -> 74 GB/s effective, ~108% of the nominal 68.25 GB/s part bandwidth (L2-assisted). Decode is bandwidth-saturated; <5% theoretical slack.
- **4B decode**: 49 tok/s at 13-token context, 36 tok/s at 73-token context; 2.332 GB -> 84-114 GB/s effective. At-or-above the part's effective bandwidth with the active set — no naive-roofline slack.
- **4B prefill**: 191 tok/s at 315 tokens = 6.4 GFLOP/token -> ~1.22 TFLOP/s, ~47% of the part's ~2.6 TFLOP/s fp16 peak. Prefill has the theoretical 2x headroom, and is where the sweeps focused.
- **Dispatch census, 0.8B decode token** (trace over 8 generate tokens + warmups, ids -> `compute.h`): 54x `QmmVecQ4MultiSubgroupBF16R2S8W2UpfrontFast`, 41x `FastRmsNormBF16`, 18x `QmmVecQ4SwigluBF16R1S8W2Fast` (gate+up already fused), 13.5x `GatedDeltaDecodeConvNormSplit4BF16Sg32Fast`, 13.5x `GatherQmmTileFpCoopmat8BF16` (GDN in-proj, 18 GDN layers/token), `FastRopeNormAppleBF16` x10, SDPA flash/split x9, casts ~10. No unfused norm-add cluster big enough to reach 10% on a bandwidth-saturated decode.

## Sweep 1 — 4B decode flags (73-token ctx, 24 greedy tokens, single shot, then 4-pair ABBA on the top two)
`MLX_OMARCHY_QMM_VEC_TOKEN_MULTI` =1/0, `MLX_OMARCHY_Q4_UPFRONT` =1/0, `MLX_OMARCHY_MATMUL_VEC_WIDE` =1/0, `MLX_OMARCHY_MATMUL_VEC_BF16_M1` =1/0, `MLX_OMARCHY_QMM_VEC_Q4_WORD` =1/0. Best delta vs baseline 36.1 tok/s: `Q4_WORD=1` +2.0%, `VEC_WIDE=0` +1.5%, `BF16_M1=0` +2.4% — all inside the run-to-run band; `Q4_WORD=0` collapses to 7.5 tok/s (sanity: the flag is load-bearing).
**4-pair interleaved ABBA** (legs d/w/g x4): baseline med 36.4, `MATMUL_VEC_WIDE=0` med 36.3, `GATHER_QMM_COOPMAT8=1` med 36.1 — medians within 0.8%, noise band ±2.7%. No candidate approaches 10%.

## Sweep 2 — 4B prefill flags (315-token prompt, 1 token)
`MLX_OMARCHY_INT8_COOPMAT` =0/1, `MLX_OMARCHY_INT8_COOP_I8` =1/0, `MLX_OMARCHY_INT8_COOPF32` =0, `MLX_OMARCHY_GATHER_QMM_COOPMAT8` =1/0, `MLX_OMARCHY_GATHER_QMM_COOPMAT16` =1, `MLX_OMARCHY_SDPA_PREFILL_FLASH` =0, `MLX_OMARCHY_NO_COOPMAT=1`. Baseline 190.9 tok/s; every real variant 192.8-194.1 (+1.0-1.7%, noise band); `NO_COOPMAT=1` collapses to 94.8 tok/s (-50%) — the SG8 coopmat prefill GEMM (`QmmPrefillCoopmatSG8BF16X32FullNLdsPadK64ShiftM/Swiglu`) is the right route and every available alternate flag is noise on G13G.

## Verdict — falsified at the flag level
G13G decode runs bandwidth-saturated on both models with the default routes; 4B prefill's ~2x compute-roofline gap cannot be reached by any shipped route flag (all within noise), and the dispatch census shows decode fusion opportunities (41 RMSNorm + ~10 casts/token) worth far below the 10% bar on a saturated part. The remaining prefill lever is new kernel code — larger prefill tile shapes tuned for the 8-core part (or an FP16 fast path) — logged as follow-up work, not a flag-level win. No PR ships a change; the matched 4-pair ABBA receipt above is the falsified dead end the dispatch asked for.

## Notes for the next person
- The 13-inch lacks Vulkan dev headers; a wheel build needs `pacman -S vulkan-headers` (or headers staged) before `prepare-mlx.sh` + pip works there. The clone's `origin` pointed at a LAN git remote; `git remote set-url origin https://github.com/joshuaswarren/omarchy-mlx.git` is needed to fetch current main.
- `mlx_lm.generate` on this wheel needs `--verbose true` (a bare `--verbose` errors) and the VLM-style `Qwen3_5ForConditionalGeneration` wrapper exposes no `.model` attribute, so op-level timing should go through `generate` + the dispatch trace.

Author-Model: google-ai-ultra/gemini-4-neon

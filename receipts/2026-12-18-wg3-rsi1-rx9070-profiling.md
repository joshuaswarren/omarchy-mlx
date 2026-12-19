# RSI-1 RX 9070 dispatch profiling + lever sweep (no admission)

Lane wG3, 2026-12-18. Coreglass/RADV shaderstats + dispatch-level GPU
profile first, then matched 8-leg process-per-leg ABBA on env levers
targeting the measured top kernels. No kernel or Mesa change: no arm met
the >=1.05x (+5%) bar under today's ambient load.

## Platform

Host jwm2-linux (jw14m2-linux-ts), kernel 7.3.0-2-20261110.1-lab-ARCH.
RX 9070 0001:05:00.0 (RADV GFX1201), Mesa 26.3.1-arch1.3, ICD pinned to
radeon_icd.json. Wheel mlx-omarchy 0.32.4.dev202612170200+diag on venv
rx9070-main. Qwen3.8-9B-mlx-4Bit, greedy, --raw-prompt, 96 tokens, 16
warmup, MLX_DISABLE_COMPILE=1.

## Profiling (mandatory)

MLX_OMARCHY_GPU_PROFILE_DISPATCH=1 + RADV_DEBUG=shaderstats + coreglass
xray. Rank-1 bottleneck: host join wait share 0.7901. Top GPU kernels by
dispatch time: QmmVecQ4ResNormVec4BF16R2S32W2FastD4096P2 458ms/7296 disp;
QmmVecQ4SwigluBF16R2S32W2FastP2 445ms/3648; QmmVecQ4MultiSubgroup...;
SdpaDecodeNativeRopeOutgateBF16Hd256 135ms. Shaderstats: spill-free, 72
VGPR max. Evidence under receipts/2026-12-18-wg3-rsi1-rx9070-profile/ (gpu-dispatch.ndjson.gz, xray-summary.txt, radv.log).

## ABBA (median tok/s, parity fd93bd676dcc51ec all legs)

Falsified or neutral: QMM_FAST_ONLY -2.75%; full fast stack -5.9%;
BATCH_WORK=0 -3.1%; RESNORM_D4096_MIDSB=1 -2.0%; MULTI_R2S16=0 -10.4%;
SWIGLU_R2S16=1 -2.0%; CHAIN_KICK=1 -3.7%; TAPE_PER_NODE +0.5% (diagnostic).
Best headroom: BATCH_WORK=100000 +3.6% (68.82 vs 71.30), 120000 +3.1%;
200000 regresses. ABBA leg logs and scripts: receipts/2026-12-18-wg3-rsi1-rx9070-abba/.

All below +5% gate.

## Conclusion

Top kernels are already GFX1201 defaults (ResNorm/Swiglu P2). Further
decode wins likely need quiet-window built-in BATCH_WORK row tuning
(encoder.h GFX1201 commentary) or same-process paired traces, not new
fast-math variants. No code PR from this row.

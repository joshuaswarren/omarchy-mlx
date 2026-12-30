# RSI-1 RX 9070 dispatch profiling + lever sweep (no admission)

Lane wG3, 2026-12-18. Dispatch-level GPU profile and RADV shaderstats first,
then one env lever exercised with eight process-per-leg alternations
(**MLX_OMARCHY_QMM_FAST_ONLY** only). All other levers below are single runs
without matched legs. No kernel or Mesa change: nothing met the >=1.05x (+5%)
gate under ambient load.

## Platform

Host `<lab-host>` (lab Linux), kernel 7.3.0-2-20261110.1-lab-ARCH.
RX 9070 0001:05:00.0 (RADV GFX1201), Mesa 26.3.1-arch1.3, ICD pinned to
radeon_icd.json. Wheel mlx-omarchy 0.32.4.dev202612170200+diag on venv
rx9070-main. Qwen3.8-9B-mlx-4Bit, greedy, --raw-prompt, 96 tokens, 16
warmup, MLX_DISABLE_COMPILE=1.

## Profiling (mandatory)

**Dispatch bundle** (`receipts/2026-12-18-wg3-rsi1-rx9070-profile/`): one
decode with `MLX_OMARCHY_GPU_PROFILE_DISPATCH=1`, label `wG3-rsi1-dispatch`,
source `$HOME/scratch/wG3-rsi1/prof/gpu-dispatch.ndjson` (copied as
`gpu-dispatch.ndjson.gz`). This run is separate from the ABBA script bundle.

**Shaderstats leg** (`receipts/2026-12-18-wg3-rsi1-rx9070-abba/`):
`scripts/m2-rx9070-run.sh` warms with `MLX_OMARCHY_GPU_PROFILE_DISPATCH=0`,
writes `$HOME/scratch/wG3-rx9070/prof/radv.log` (three compute shaders captured:
VGPR 72 / 24 / 36, all spill-free — not an exhaustive kernel list).

Coreglass xray on the dispatch capture: host "join wait" share **0.7901** is
**expected GPU-bound idle** (xray note: share of profiled host time **includes
waiting for the GPU**); rank-1 there is not evidence of host-side overhead.
Top GPU kernels by dispatch time: QmmVecQ4ResNormVec4BF16R2S32W2FastD4096P2
458ms/7296 disp; QmmVecQ4SwigluBF16R2S32W2FastP2 445ms/3648;
QmmVecQ4MultiSubgroup…; SdpaDecodeNativeRopeOutgateBF16Hd256 135ms.

## Matched legs — QMM_FAST_ONLY only (parity fd93bd676dcc51ec every leg)

`scripts/m2-rx9070-run.sh` alternates **BABA** per process
(`b1 a1 b2 a2 b3 a3 b4 a4` — baseline first each pair, so leg `b1` is the
first cold start on the baseline arm). `a*` sets `MLX_OMARCHY_QMM_FAST_ONLY=1`;
`b*` clears it. Logs: `receipts/2026-12-18-wg3-rsi1-rx9070-abba/logs/`.

| leg | arm | tok/s |
|-----|-----|------:|
| b1 | base | 68.60 |
| a1 | fast | 70.74 |
| b2 | base | 68.46 |
| a2 | fast | 65.99 |
| b3 | base | 70.19 |
| a3 | fast | 66.87 |
| b4 | base | 66.69 |
| a4 | fast | 66.41 |

Base (`b1`–`b4`) median **68.53** tok/s (σ≈1.43); fast (`a1`–`a4`) median
**66.64** tok/s (σ≈2.19); median delta **-2.76%**. Spread across legs is
~3 tok/s — **no +5% gain shown**; calling this a falsified win from median
alone would over-read the noise (`a1` is the fastest leg overall).

## Exploratory single shots (not ABBA-verified)

Full fast stack -5.9%; BATCH_WORK=0 -3.1%; RESNORM_D4096_MIDSB=1 -2.0%;
MULTI_R2S16=0 -10.4%; SWIGLU_R2S16=1 -2.0%; CHAIN_KICK=1 -3.7%;
TAPE_PER_NODE +0.5% (diagnostic); BATCH_WORK=100000 +3.6% vs baseline
(68.82 vs 71.30 tok/s), 120000 +3.1%, 200000 regresses. Re-run with matched
legs before any admission claim. All reported arms remain below the +5% gate.

## Conclusion

Top kernels are already GFX1201 defaults (ResNorm/Swiglu P2). Exploratory
BATCH_WORK=100000/120000 is worth a quiet-window matched ABBA but is unbundled
today. Otherwise decode wins likely need encoder.h GFX1201 BATCH_WORK row tuning
or same-process paired traces, not new fast-math variants. No code PR from this
row.
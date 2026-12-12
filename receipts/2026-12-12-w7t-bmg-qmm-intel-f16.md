# BMG G21 QmmPrefillIntelF16 - f16 DPAS qmm prefill admission

## Platform

- GPU: Intel Arc Pro B60 (BMG G21), Vulkan deviceName
  `Intel(R) Arc(tm) Pro B60 Graphics (BMG G21)`, eGPU over Thunderbolt
  on an aarch64 host (lab machine).
- Driver: Mesa ANV (intel_icd.json), xe kernel driver.
- OS/kernel: Linux aarch64, kernel 6.x (Omarchy host jw16).
- Build: `mlx_omarchy-0.32.4.dev202612112153+diag.62bade8` plus the
  QmmPrefillIntelF16 wiring (branch w7t/bmg-qmm-intel-f16).
- Model: `mlx-community/Qwen1.5-MoE-A2.7B-Chat-4bit` local snapshot
  (f16 activations, f16 scales/biases, q4 group-64 transposed).
- ANV advertised coopmat shape used: 8x16x16 f16 x f16 -> f32,
  subgroup scope, non-saturating (probed via
  vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR on the same GPU).

## Method

`bench_decode.py`, temp 0, ~600-token prompt, 24 generated tokens.
4-pair ABBA interleaved (arm order intel-fma-fma-intel inside each
pair); the OFF arm carries `MLX_OMARCHY_QMM_INTEL=0` (the shared
kill-switch for both Intel coopmat kernels), the ON arm carries no
extra env. Greedy ids compared per leg.

## Result

| side | prefill tok/s (8 legs) | median | ids_sha256_16 |
|---|---|---|---|
| QMM_INTEL=0 (FMA) | 295.0 294.9 192.3 188.0 268.8 279.2 221.3 220.4 | 245.1 | `ca730fbc389671bb` |
| default (IntelF16) | 404.7 308.2 231.5 334.2 365.7 212.2 269.2 300.2 | 304.2 | `ca730fbc389671bb` |

**+24.1% prefill wall, identical greedy ids on all 16 legs.**
Kernel-marginal on the same call set (GPU-profiled runs):
QmmPrefillIntelF16 mean 183.8us vs QmmPrefillFmaF16 mean 500.7us
(~2.7x); residual ragged-m calls (m % 16 != 0) keep the FMA route.

Isolated quantized_matmul check (m=512, n=768, k=512, g=64):
max abs diff vs FMA 0.125 on ref scale ~41 (rounding-class, not an
indexing defect); deterministic re-run identical.

## Caveat

Not bit-identical to the FMA route by construction - the dequantized
B tile rounds to f16 operands (the same class as QmmPrefillIntelBF16's
bf16 rounding). One 1399-token prompt leg diverged in greedy ids at
token ~14 (first-3 ids matched); the measured 600-token corpus held
parity on all 16 legs.

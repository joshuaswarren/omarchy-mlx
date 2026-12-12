# DEC-29 — top non-QMV decode kernel on Qwen3.8-2B: GDN Dv-split screen measured neutral on M2 Max G14C

Claim: w7Z DEC-29 2026-12-11. The row asked for a kn-stamped
MLX_OMARCHY_GPU_PROFILE decode kernel table on the M2 Max (G14C)
qwen3.8-2b-4bit cell at ctx=512 and ctx=2048, then an attack on the #1
non-QMV kernel.

## Profile (kn-stamped diag wheel 0.32.4.dev202612111829+diag.c83dce48f)

Host: apple,t6021 M2 Max (G14C B1) via Borealis (aurora ICD),
Mesa 26.3.0-devel, kernel 7.3.0-6-1-egpu-ARCH. Driver emits per-token
windows (w8e harness); analyzer slices d-records into per-kernel GPU-ms
tables with ComputeKernel ordinal names at the wheel commit. 32-token
decode, 28 steady tokens; kernel times are RELATIVE shares (profiler
barriers), counts exact. Steady-state decode wall: 86.6 tok/s ctx512,
78.3 tok/s ctx2048; GPU busy 94.6% / 85.3%; 142 dispatches/token median.

ctx512 top kernels by GPU time (steady 305.8 ms total):

| share | GPU ms | n | us/call | kernel |
|---|---|---|---|---|
| 26.5% | 81.15 | 1344 | 60.4 | QmmVecQ4ResNormVec4BF16R2S32W2FastD2048 n=32 |
| 24.8% | 75.93 | 672 | 113.0 | QmmVecQ4SwigluBF16R1S4W2Fast n=1536 |
| 14.0% | 42.83 | 504 | 85.0 | QmmVecQ4MultiSubgroupBF16R2S16W2UpfrontFast3M n=256 |
| 11.0% | 33.73 | 28 | 1204.5 | QmmVecQ4WordSubgroupBF16R2S32W2FastB1 n=248320 |
| 7.8% | 23.81 | 504 | 47.2 | QmmVecQ4MultiSubgroupBF16R2S16W2UpfrontFast3M n=2 |
| **7.4%** | **22.64** | **504** | **44.9** | **GatedDeltaDecodeConvNormBF16Sg32Fast n=128** |
| 3.7% | 11.18 | 168 | 66.6 | QmmVecQ4MultiSubgroupBF16R2S16W2UpfrontFast3M n=160 |
| 0.6% | 1.83 | 28 | 65.4 | QmmVecGreedyWordBF16 op=1 |
| 0.3% | 0.88 | 28 | 31.4 | QmmVecGreedyWordBF16 op=2 |

ctx2048 is the same ordering (GatedDeltaDecodeConvNormBF16Sg32Fast 7.3%,
22.38 ms, n=504, 44.4 us). The whole top-5 is the QmmVec family; the #1
non-QMV kernel is the fused GDN decode conv+delta+norm: 504 calls = 18
GDN layers x 28 steady tokens, ~45 us each, gx = B*Hv = 16 workgroups of
1024 threads — 16 of 38 cores occupied inside each dispatch.

## Screen: MLX_OMARCHY_GDN_DVSPLIT=1 on G14C

The in-tree attack already exists: the Dv-split pair
GatedDeltaDecodeConvNormSplit4BF16Sg32Fast + GatedDeltaNormApplyBF16Sg32
(4 workgroups of 256 threads per head, bit-identical reduction replay),
measured +6.4% on G13C at this occupancy class, regressive on G16C
(215.2 vs 218.9 tok/s on this same model), and not admitted on G14C by
gdn_conv_dvsplit_default(). The env var forces the route on any chip.

Wheel 0.32.4.dev202612111959+b80809d in one venv; only the env differs
between arms. Harness scripts/bench_decode.py: EOS suppressed, pinned
128-token decode, greedy ids sha256 per leg, MLX_DISABLE_COMPILE=1,
flock /tmp/m1-gpu.lock, provenance match. 5-pair ABBA, alternating leg
order per pair.

SiddhJagani/Qwen3.8-2B-mlx-4Bit:

| arm | legs (tok/s) | median | delta |
|---|---|---|---|
| DVSPLIT=0 | 160.17 161.72 161.58 161.15 159.57 | 161.15 | — |
| DVSPLIT=1 | 161.63 161.61 161.28 160.52 161.00 | 161.28 | +0.08% |

Greedy ids sha256:defc185469ffe2f7 — identical all 10 legs. Per-pair:
+0.91%, -0.07%, -0.19%, -0.39%, +0.90% — inside the +/-1 tok/s noise
band both directions.

## Dispatch evidence (MLX_OMARCHY_TRACE_DISPATCH, same wheel)

Kernel ids resolve through the ComputeKernel enum at b80809d. 16-token
probe, 396 GDN-layer dispatches per arm:

- DVSPLIT=0: kernel 805 GatedDeltaDecodeConvNormBF16Sg32Fast x396
  (gx=16, 1024 threads).
- DVSPLIT=1: kernel 1194 GatedDeltaDecodeConvNormSplit4BF16Sg32Fast
  x396 (gx=B*Hv*4=64, 256 threads) + kernel 1195
  GatedDeltaNormApplyBF16Sg32 x396 (gx=16).

The arm genuinely swapped routes — gx 16 -> 64 workgroups for the conv
phase — and produced no measurable decode gain.

## Disposition

Do not admit G14C in gdn_conv_dvsplit_default(). The +6.4% G13C split
gain does not transfer to the 38-core part: on G14C the occupancy win
(16 -> 64 WGs) is eaten by the second per-layer NormApply dispatch
(+18 dispatches/token) plus its ssq partial traffic — the same shape
as the measured G16C regression. The kernel's 7.4% share bounds the
possible end-to-end win at low single digits even if the dispatch ran
free; measured, it nets zero.

Residual observations for a future row: (1) the top-5 remains the
QmmVec family (~84% of GPU time combined); (2)
QmmVecQ4WordSubgroupBF16R2S32W2FastB1 n=248320 runs 1.2 ms/call at
n=28 — one per token, likely the lm_head GEMV — the largest single
dispatch in decode.

Raw legs: ~/scratch/w7z-dec29/ on the bench host (abba.log,
out/dvsplit-*.out, trace-leg{0,1}.out, prof-ctx{512,2048}.ndjson,
kernels-ctx{512,2048}.txt).

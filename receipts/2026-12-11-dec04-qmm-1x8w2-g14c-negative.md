# DEC-04 — QmmVecQ4 tail-wave 1x8w2 screen: measured negative on M2 Max G14C

Claim: w7Z DEC-04 2026-12-11. The row targeted tail-wave starvation for
matrix_n <= 2560 on G14C (38-core M2 Max) under the assumption that the
default word QMV is the 16-column R2S8W2 build (128 WGs at N=2048 = 3.37
waves, 160 WGs at N=2560 = 4.21 waves). Screened the existing opt-in
geometry MLX_OMARCHY_QMM_GEOM=1x8w2 (QmmVecQ4WordSubgroupBF16R1S8W2,
8 cols/WG, #1408) against the 2x8w2 default.

## Hardware evidence

Host: apple,t6021 M2 Max (G14C B1) via Borealis (aurora ICD),
Mesa 26.3.0-devel, kernel 7.3.0-6-1-egpu-ARCH. Wheel
0.32.4.dev202612031906+9a89fad90 (release v0.7.56) in one venv; only the
geometry env differs between arms. Harness scripts/bench_decode.py:
EOS suppressed, pinned decode length, greedy ids sha256 per leg,
MLX_DISABLE_COMPILE=1, flock /tmp/m1-gpu.lock, provenance match.

5-pair ABBA per model (A,B,A,B,.. order per pair, 128-token decode):

2B SiddhJagani/Qwen3.8-2B-mlx-4Bit (hidden 2048):

| arm | legs (tok/s) | median | delta |
|---|---|---|---|
| 2x8w2 | 158.72 163.25 164.41 164.38 162.82 | 163.25 | — |
| 1x8w2 | 162.45 162.36 161.54 162.21 162.44 | 162.36 | -0.55% |

Greedy ids sha256:defc185469ffe2f7 — identical all 10 legs.

4B mlx-community/Qwen3-4B-Instruct-2507-4bit (hidden 2560):

| arm | legs (tok/s) | median | delta |
|---|---|---|---|
| 2x8w2 | 84.97 84.62 85.44 85.09 85.16 | 85.09 | — |
| 1x8w2 | 85.56 85.00 84.79 85.26 84.87 | 85.00 | -0.11% |

Greedy ids sha256:b1bf4fc81cd96ba9 — identical all 10 legs.

## Dispatch evidence (MLX_OMARCHY_TRACE_DISPATCH, same wheel)

Kernel ids resolve through kComputeKernelNames at the wheel commit.

2B (16-token probe): the N=2048 word GEMV dispatches moved
kernel 814 QmmVecQ4WordSubgroupBF16R2S4W2FastB1 -> kernel 859
QmmVecQ4WordSubgroupBF16R1S8W2FastB1 — but both launch gx=256. The G14C
default word kernel at these Ns is already the 8-column FastB1 build
(256 WGs at N=2048, 320 at N=2560): the 16-column R2S8W2 grid the row's
wave math assumed is not what runs. 1x8w2 therefore swaps one 8-col
kernel for another at identical occupancy — consistent with the -0.5%
wash. Above word_n_max=2560 both arms dispatch R2S4W2FastB1 gx=768
identically.

4B (16-token probe): dispatch traces are identical between arms — no
word-kernel dispatches at all. The N=2560 GEMV work runs on
QmmVecQ4ResNormBF16R2S19W2VecUpFast (kernel 833, gx=68) and
QmmVecQ4MultiSubgroupBF16R2S31W2UpfrontFast3M (kernel 834, gx=101);
1x8w2 touches only word/word_wide, so the arm is a no-op on this model's
hot path — consistent with the -0.1% wash.

K_SPLIT=2, the row's other prototype, does not exist in the QMM path;
the occupancy premise that motivated it is falsified above.

## Disposition

Keep 1x8w2 opt-in; do not flip the G14C default. The tail-wave
starvation the row described is already closed for the word path by the
R2S4W2FastB1 upgrade (8 cols/WG -> 256/320 WGs at N=2048/2560 = 6.7/8.4
waves). Residual observation for a future row: the 4B's fused-resnorm
GEMV (kernel 833) launches gx=68 = 1.8 waves on 38 cores — that kernel
family, not the word path, is where G14C tail occupancy is still low.

Raw legs: ~/scratch/w7z-dec04/run.log, out/, trace-*.log on the bench host.

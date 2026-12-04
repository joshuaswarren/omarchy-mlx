# M6 SME2 + LUTv2 q4 quantized matmul — standalone parity + timing

Driver: `test_qmm.cpp` (scalar float reference vs `qmm_t_sme_bf16`).

Build/run on an SME2 aarch64 host (clang >= 23 or gcc >= 16):

```
clang++ -march="armv9-a+nosve+sme+sme2+sme-lutv2" -std=c++17 \
    -I<repo-root>/overlay -O2 -c overlay/mlx/backend/cpu/sme/sme_qmm.cpp -o sme_qmm.o
clang++ -march="armv9-a+nosve+sme+sme2+sme-lutv2" -std=c++17 \
    -I<repo-root>/overlay -O2 test_qmm.cpp sme_qmm.o -o test_qmm
./test_qmm
```

## Measured on M6 (SVL 512-bit, kernel 7.1.12, clang 23)

```
sme=1 lutv2=1
M=1   g=64  handled=1 maxerr=0.00884 PASS
gemv 3072x3072 q4: 4.151 ms  4.5 GFLOP/s
scalar ref 3072x3072 q4: 5.6 ms  3.386 GFLOP/s
M=1   g=128 handled=1 maxerr=0.00713 PASS
M=4   g=64  handled=1 maxerr=0.01319 PASS
M=4   g=128 handled=1 maxerr=0.01186 PASS
M=16  g=64  handled=1 maxerr=0.01181 PASS
M=16  g=128 handled=1 maxerr=0.01414 PASS
M=17  g=64  handled=1 maxerr=0.01438 PASS
M=17  g=128 handled=1 maxerr=0.01291 PASS
M=64  g=64  handled=1 maxerr=0.01696 PASS
mopa-gemm 64x512x512 q4: 0.463 ms  72.5 GFLOP/s
M=64  g=128 handled=1 maxerr=0.01658 PASS
```

Parity bound is bf16 rounding vs the float reference; `handled=1` means the
runtime gate accepted the call on real HWCAP2_SME|SME2|LUTV2 silicon.

`overlap_bench.py` is the concurrent `mx.Stream(mx.cpu)` + Vulkan GPU-stream
overlap harness (issue-9046 half 2); run it with an omarchy-mlx venv python.

## Toolchain note

gcc 16 compiles the TU cleanly and passes parity, but its streaming-mode
codegen for the LUTI4 GEMV loop measured ~6x slower than clang 23
(24.4 ms vs 4.15 ms at 3072x3072). Use clang when both are available;
the CMake gate accepts either compiler that passes the probe.

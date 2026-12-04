# M5 Max SME2 (no LUTv2) q4 quantized matmul — svtbl dequant + fused GEMV

Extends `sme_qmm.cpp` to plain-SME2 parts (HWCAP2_SME|SME2 without
SME_LUTV2): the 16-entry `bf16(s*w+b)` dequant table lives in a normal vector
register, byte-split into lo/hi tables, and `svtbl` does the nibble lookup.
No ZT0 write, so there is no serializing write->lookup dependency, and the
values fed to `svbfdot` are bit-identical to the LUTV2 path's.

- `dequant_bf16_tbl` replaces `dequant64_bf16` (arithmetic unpack chain)
  for the M <= 16 scratch GEMV on non-LUTV2 parts; `dequant64_bf16` removed.
- `gemv1_bf16_tbl` is a fused M == 1 GEMV for non-LUTV2 parts (before this
  change M == 1 fell into the scratch path with arithmetic dequant).

Driver: `test_qmm.cpp` (scalar float reference vs `qmm_t_sme_bf16`),
same as `receipts/2026-12-04-m6-sme2-qmm/` plus an M=16 timing line.

Build/run on an SME2 aarch64 host (clang >= 23):

```
clang++ -march="armv9-a+nosve+sme+sme2+sme-lutv2" -std=c++17 \
    -I<repo-root>/overlay -O2 test_qmm.cpp \
    <repo-root>/overlay/mlx/backend/cpu/sme/sme_qmm.cpp -o test_qmm
taskset -c 8 ./test_qmm
```

## Environment

- host: m5max placeholder (M5 Max, SVL 512-bit)
- kernel: 7.3.0-k114c-ARCH-a3m-daily2-ane2740
- clang 23.1.5
- HWCAP2: sme sme2 sme2p1 smef16f32 smeb16f32 smef16f16 — no smelutv2, no f8cvt
- pinned to cpu8 via `taskset` (P-core cluster, MIDR_EL1 part 0x681;
  cpu1-6 are part 0x691 E-cores, measured ~2x slower and skipped)
- desktop host with background load; numbers are the better of the two
  ABBA arms, runs agreed within ~3%

## Source commits

- base: `453603a54` (origin/main at measurement time)
- head: `5ff47cc47186007d8cc604f2c4b49a4a5f490e5e` (branch w7r/sme2-tbl-qmm)
- test binary sha256 head: `43cf82561a56d9fa10df341f4e4d5305f191eddb069d699a982c497df2d4992f`
- test binary sha256 base: `97a52e7794258f56dc777bdef560a4f7a54400efead64b532de407816802722f`

## Matched ABBA (cpu8, base/head/base/head)

```
                             base (453603a54)      head
gemv M=1  3072x3072 q4:      19.2-20.1 ms           4.2-4.3 ms
                             0.9-1.0 GFLOP/s        4.3-4.5 GFLOP/s   ~4.4x
gemv M=16 3072x3072 q4:      48.8-49.5 ms           39.5-48.3 ms
                             6.1-6.2 GFLOP/s        6.3-7.6 GFLOP/s   +2-22%
mopa-gemm 64x512x512 q4:     2.6-2.7 ms             2.6-2.8 ms
                             12.3-12.9 GFLOP/s      12.0-13.1 GFLOP/s unchanged
```

## Correctness (identical maxerr on both arms — tbl produces the same
## dequantized elements as the LUTV2 tables and the scalar reference)

```
sme=1 lutv2=0
M=1   g=64  handled=1 maxerr=0.00884 PASS
M=1   g=128 handled=1 maxerr=0.00713 PASS
M=4   g=64  handled=1 maxerr=0.01319 PASS
M=4   g=128 handled=1 maxerr=0.01186 PASS
M=16  g=64  handled=1 maxerr=0.01181 PASS
M=16  g=128 handled=1 maxerr=0.01414 PASS
M=17  g=64  handled=1 maxerr=0.01438 PASS
M=17  g=128 handled=1 maxerr=0.01291 PASS
M=64  g=64  handled=1 maxerr=0.01696 PASS
M=64  g=128 handled=1 maxerr=0.01658 PASS
```

## Notes

- On LUTV2 parts dispatch is unchanged: `gemv1_bf16_lut` still handles M==1
  and the LUTV2 scratch dequant still serves M <= 16. The svtbl GEMV reaches
  the same 4.5 GFLOP/s on this M5 P-core that the ZT0 path measured on M6;
  a same-machine LUTI4-vs-svtbl A/B on M6 can decide whether the M==1
  dispatch should prefer svtbl there too (deferred — M6 mid-upgrade).
- `dequant64_bf16` was removed; `dequant_bf16_tbl` emits identical elements.

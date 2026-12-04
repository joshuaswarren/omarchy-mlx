# M6 SME2 fp-mode quantized matmul (mxfp4 / nvfp4 / mxfp8)

Extends the SME2 bf16 q4 qmm from #1731 with the fp-quantization modes that
`fp_qmm_dispatch_transpose` selects for `QuantizationMode::{Mxfp4,Nvfp4,Mxfp8}`.

## Scope

- `overlay/mlx/backend/cpu/sme/sme_qmm.cpp`: fp4 LUTI4 ZT0 tables
  (`s * FP4_LUT`, exact in bf16 — e8m0 is a power of two; e4m3 scale (4
  significand bits) x e2m1 element (2 bits) needs <= 6), fused M==1 GEMV,
  scratch GEMV for M <= 16, ZA-tile MOPA for M > 16; fp8 e4m3 dequant as a
  vectorized `FromFP8` bit trick (f16 reinterpret, x256 to e4m3, then the
  e8m0 scale — applied in two multiplies so high exponents can't overflow
  before the true element value would), same three paths.
- `overlay/mlx/backend/cpu/sme/sme_qmm.h`: `fp_qmm_t_sme_bf16` entry point.
- `patches/mlx-cpu-sme-qmm.patch`: hook in `fp_qmm_dispatch_transpose`
  (bf16 + transposed_w + runtime HWCAP2 gate; also covers `fp_bs_qmm`,
  which calls `fp_qmm_dispatch_transpose` per index pair).

## Mode coverage

| mode   | bits | group | scale | element | path              |
|--------|------|-------|-------|---------|-------------------|
| Mxfp4  | 4    | 32    | e8m0  | e2m1    | ZT0 LUTI4         |
| Nvfp4  | 4    | 16    | e4m3  | e2m1    | ZT0 LUTI4 (half)  |
| Mxfp8  | 8    | 32    | e8m0  | e4m3    | vector bit-trick  |

Anything outside this set declines to `fp_qmm_t_simd` / scalar.

## Environment

- Host: Apple M6, Omarchy Linux (kernel 7.1.12-aurora-m6usb-ARCH)
- HWCAP2: sme sme2 sme2p1 f8cvt smef8f16 smef8f32 smelutv2; SVL 512-bit
- Toolchain: clang 23 (`/usr/bin/clang++`)
- Build (from the repo root):
  `clang++ -O2 -std=c++17 -march=armv9-a+nosve+sme+sme2+sme-lutv2 -I overlay receipts/2026-12-04-m6-sme2-fp-qmm/test_fp_qmm.cpp overlay/mlx/backend/cpu/sme/sme_qmm.cpp -o test_fp_qmm`

## Results

Correctness: all 19 cases PASS — 15 parity cases at max abs err 0.00000 vs
the float scalar reference (`fp_qmm_t` equivalent), three nonfinite
propagation cases (NaN rows matched element-for-element across the fused
GEMV / scratch GEMV / MOPA paths), and one high-e8m0-exponent case.

Timing (taskset -c 8, P-core part 0x073, single thread):

| mode   | shape                       | GFLOP/s | scalar ref |
|--------|-----------------------------|---------|------------|
| mxfp4  | M=1  N=K=3072 (decode GEMV) | 12.0    | 3.5        |
| nvfp4  | M=1  N=K=3072 (decode GEMV) | 6.0     | 3.5        |
| mxfp8  | M=1  N=K=3072 (decode GEMV) | 6.3     | 3.3        |
| mxfp4  | M=64 N=K=512  (prefill)     | 62.6    |            |
| nvfp4  | M=64 N=K=512  (prefill)     | 61.0    |            |
| mxfp8  | M=64 N=K=512  (prefill)     | 62.1    |            |
| mxfp4  | M=64 N=K=3072               | 62.7    |            |
| nvfp4  | M=64 N=K=3072               | 60.6    |            |
| mxfp8  | M=64 N=K=3072               | 61.8    |            |

Scalar reference is the in-harness `ref_fp_qmm_t` loop (same math as
`fp_qmm_t_simd`), measured on the same core.

## Verification log

```
sme=1 lutv2=1
bits=4 g=16  M=1   handled=1 maxerr=0.00000 PASS
bits=4 g=32  M=1   handled=1 maxerr=0.00000 PASS
bits=4 g=16  M=4   handled=1 maxerr=0.00000 PASS
bits=4 g=32  M=4   handled=1 maxerr=0.00000 PASS
bits=4 g=16  M=16  handled=1 maxerr=0.00000 PASS
bits=4 g=32  M=16  handled=1 maxerr=0.00000 PASS
bits=4 g=16  M=17  handled=1 maxerr=0.00000 PASS
bits=4 g=32  M=17  handled=1 maxerr=0.00000 PASS
bits=4 g=16  M=64  handled=1 maxerr=0.00000 PASS
bits=4 g=32  M=64  handled=1 maxerr=0.00000 PASS
bits=8 g=32  M=1   handled=1 maxerr=0.00000 PASS
bits=8 g=32  M=4   handled=1 maxerr=0.00000 PASS
bits=8 g=32  M=16  handled=1 maxerr=0.00000 PASS
bits=8 g=32  M=17  handled=1 maxerr=0.00000 PASS
bits=8 g=32  M=64  handled=1 maxerr=0.00000 PASS
nonfinite bits=8 M=1   handled=1 nan-rows-matched=32 PASS
nonfinite bits=8 M=2   handled=1 nan-rows-matched=64 PASS
nonfinite bits=8 M=17  handled=1 nan-rows-matched=544 PASS
hi-scale bits=8 g=32 M=1 handled=1 maxerr=0.00000 PASS
correctness: PASS
```

## Bugs found by this run

- `dequant32_fp8`: widening `fcvt` f16->f32 reads the *even* lanes of its
  source (and `fcvtlt` the odd), not the low/high halves — outputs came out
  strided by 2. Fixed by `zip1`/`zip2` on the f16 source so even lanes hold
  elements 0..15 / 16..31. fp8 GEMV paths (M <= 16) were the only users.
- `fp_scale_decode` e8m0 branch: `memcpy` into a 16-bit bf16 object forced
  a store->load round trip through the stack on the critical path to the
  ZT0 table write (g32 fp4 GEMV measured 1.6 GFLOP/s, below scalar 3.5).
  Rewritten as the equivalent f32 bit construction (`s<<23`, plus the
  s==0 -> 0x400000 special case) — g32 GEMV now 12.0 GFLOP/s.
- `dequant32_fp8` callers folded the e4m3 -> real-value x256 into the
  scale before the multiply (review finding): for scale bytes >= 248,
  `s*256` overflows f32 to inf while the true element `s*e4m3` can still
  be finite. Now applied as two multiplies (`*256` to e4m3, then `*s`),
  matching the GEMM pack path's element semantics.

## Provenance

- Source commit: `a3b93f21297b3415fd1ea538e4a17d84eaa3040c` (`w7r/sme2-fp-qmm`)
- Test binary sha256:
  `0e959d3ca4dd2f434ac27fb98ecd2957a42e183f41f9b90919ebd00fbbd8af5b`
- Toolchain: clang 23.1.5 (`/usr/bin/clang++`)
- Kernel: 7.1.12-aurora-m6usb-ARCH
- Core pinned: cpu8 via `taskset -c 8`, MIDR_EL1 0x611f0731 (part 0x073)
- Thermal procedure: single-threaded runs, 2-5 warmup iterations,
  100-400 timed iterations per case, interleaved repeats to check drift;
  short bursts, no sustained thermal load.

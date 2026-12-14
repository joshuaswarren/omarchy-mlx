# GatherQMM `bits == 6` Scalar Bit-Stream + `GatherQmmWordQ6{BF16,F16}` Decode Receipt

- **Date:** 2026-12-14
- **Author-Model:** `google-ai-ultra/gemini-4-neon`
- **Measured Wheel:** `mlx_omarchy-0.32.4.dev202612141417+3e01377-cp314-cp314-linux_aarch64.whl` (production C++/GLSL/CMake files byte-identical to PR head; subsequent commit delta is test tolerance alignment in `tests/test_gather_qmm_q6.py` + this receipt only).
- **Devices Tested:**
  - AMD Radeon RX 9070 (RADV GFX1201)
  - Apple M2 Max (G14C B1, Honeykrisp)

## Kernel IDs Verified (`MLX_OMARCHY_TRACE_DISPATCH=1`)

- Default-ON (`MLX_OMARCHY_GATHER_QMM_WORD_STREAM` unset): `GatherQmmWordQ6BF16` (`1644`), `GatherQmmWordQ6F16` (`1645`); `GatherQmmWordQ5{BF16,F16}` never dispatched.
- Kill-switch (`MLX_OMARCHY_GATHER_QMM_WORD_STREAM=0`): scalar `GatherQmmF16` (`219`), `GatherQmmBF16` (`220`); neither `GatherQmmWordQ6*` nor `GatherQmmWordQ5*` dispatched.

## Live Unit Test + Parity Results (`tests/test_gather_qmm_q6.py`)

Both GPUs pass `3/3` (`test_contract`, `test_shaders_compile_and_validate`, `test_runtime_q6_word_stream_and_scalar_parity`):
- **Decode `m == 1` (`8` shapes, default `GatherQmmWordQ6*` AND `WORD_STREAM=0` scalar):** `E=6..8, top_k=2..4`, `group_size in {32, 64, 128}`, `bfloat16` + `float16`, ragged `N=131` / `N=21`, `K=2304` / `2048` / `1024` / `256`, `batch in {1, 4, 8}`. Every output element finite and within `1.5` output-dtype ULPs at tensor `max_abs` scale against FP64 contraction of dequantized weights and activations (same criterion as `overlay/tests/omarchy/test_matmul_family.cpp:11417`).
- **Multi-row `m > 1` (`3` shapes, scalar `gather_qmm.comp`):** `m in {3, 4}`, `bfloat16` + `float16` + `float32`, `group_size in {32, 64, 128}`.
- **AMD Radeon RX 9070 (RADV GFX1201):** `3/3 PASS` (`5.49s`).
- **Apple M2 Max (G14C B1):** `3/3 PASS` (`1.75s`).

## Matched 4-Pair ABBA Benchmark (`A B B A A B B A`, 12 timed iters + 3 warmup per leg)

Comparing `MLX_OMARCHY_GATHER_QMM_WORD_STREAM=0` (scalar `gather_qmm.comp`) vs default-ON (`GatherQmmWordQ6{BF16,F16}`, `-DSTREAM_BITS=6`), `E=8, top_k=4`:

### AMD Radeon RX 9070 (RADV GFX1201) — `8/8` cases, `32/32` pairs won (`7.99x–17.12x`)

| Case | Shape (`N, K, g, B, dtype`) | Scalar (`us`) | `GatherQmmWordQ6` (`us`) | Speedup | Pairs Won |
|---|---|---:|---:|---:|---:|
| `q6_g32_bf16_b1` | `2048, 2048, g32, B=1, bf16` | `2208.8` | `205.2` | `10.77x` | `4/4` |
| `q6_g32_f16_b1` | `2048, 2048, g32, B=1, f16` | `2114.2` | `215.6` | `9.81x` | `4/4` |
| `q6_g64_bf16_b1` | `2048, 2048, g64, B=1, bf16` | `1949.6` | `225.4` | `8.65x` | `4/4` |
| `q6_g64_f16_b1` | `2048, 2048, g64, B=1, f16` | `1978.5` | `231.3` | `8.55x` | `4/4` |
| `q6_g128_bf16_b1` | `2048, 2048, g128, B=1, bf16` | `1839.7` | `230.2` | `7.99x` | `4/4` |
| `q6_g64_bf16_b4` | `2048, 2048, g64, B=4, bf16` | `4676.9` | `273.2` | `17.12x` | `4/4` |
| `q6_inkling_g64_bf16` | `1536, 2304, g64, B=1, bf16` | `2102.1` | `223.1` | `9.42x` | `4/4` |
| `q6_inkling_g64_f16` | `1536, 2304, g64, B=1, f16` | `2082.4` | `218.8` | `9.52x` | `4/4` |

### Apple M2 Max (G14C B1) — `8/8` cases, `32/32` pairs won (`5.30x–18.87x`)

| Case | Shape (`N, K, g, B, dtype`) | Scalar (`us`) | `GatherQmmWordQ6` (`us`) | Speedup | Pairs Won |
|---|---|---:|---:|---:|---:|
| `q6_g32_bf16_b1` | `2048, 2048, g32, B=1, bf16` | `2163.1` | `317.7` | `6.81x` | `4/4` |
| `q6_g32_f16_b1` | `2048, 2048, g32, B=1, f16` | `2160.8` | `316.3` | `6.83x` | `4/4` |
| `q6_g64_bf16_b1` | `2048, 2048, g64, B=1, bf16` | `2133.9` | `316.6` | `6.74x` | `4/4` |
| `q6_g64_f16_b1` | `2048, 2048, g64, B=1, f16` | `2127.9` | `304.6` | `6.99x` | `4/4` |
| `q6_g128_bf16_b1` | `2048, 2048, g128, B=1, bf16` | `1560.4` | `294.6` | `5.30x` | `4/4` |
| `q6_g64_bf16_b4` | `2048, 2048, g64, B=4, bf16` | `7582.4` | `401.8` | `18.87x` | `4/4` |
| `q6_inkling_g64_bf16` | `1536, 2304, g64, B=1, bf16` | `2352.5` | `295.0` | `7.98x` | `4/4` |
| `q6_inkling_g64_f16` | `1536, 2304, g64, B=1, f16` | `2364.3` | `309.6` | `7.64x` | `4/4` |

# Hardware receipt: two-phase multi-workgroup vectorized row sum reduction (`ReduceRowChunk` + `ReduceRowCombine`)

Date: 2026-12-02 UTC
Branch: `w9p/reduce-row-multiwg`
Baseline commit: `bf2035e0c` (`origin/main`)
Candidate commit: `7c3440bae` (wheel stamp `cd549a8`, identical patch applied cleanly on `bf2035e0c`)

## Hardware and software identity

- Host: `<host-m5>` (Apple M5 Max, G17C B1)
- Kernel: `Linux <host-m5> 7.3.0-k114c-ARCH-a3m-daily2 #1 SMP PREEMPT_DYNAMIC Wed Nov 18 17:52:07 UTC 2026 aarch64 GNU/Linux`
- Vulkan API: `1.4.363`
- Vulkan device: `Apple M5 Max (G17C B1)`
- Vulkan driver: `Borealis`, `Mesa 26.3.0-devel (git-d4ad4a4dce), Borealis, derived from Honeykrisp`
- Model (end-to-end verification): `mlx-community/Inkling-2-Mini-4bit` (`nvfp4` g16 + `mxfp8` g32 routed experts, affine 4-bit g64 dense projections)

## Build provenance (two distinct sealed wheels)

| Arm | Wheel version | Wheel SHA-256 | `libmlx.so` SHA-256 (prefix) |
| --- | --- | --- | --- |
| BEFORE (`A1`, `A2`) | `0.32.4.dev202612012335+bf2035e` | `759a1a91f522570a89fa5e138ba1a8d183c5fb1da50d32305181b52dd2aab988` | `5930e5e1e9443d6b` |
| AFTER (`B1`, `B2`) | `0.32.4.dev202612012359+cd549a8` | `952e276aefe3afdbc2c2350c35d91c153808149241d3b3cce6fdde66e14e78f5` | `a5d3145feb7c03cd` |

## Command and procedure

Matched ABBA (`A1_before`, `B1_after`, `B2_after`, `A2_before`) on the same machine, kernel, and Python runtime, alternating only the unpacked `mlx-omarchy` wheel on `PYTHONPATH`:

```bash
PYTHONPATH="<wheel-dir>:<mlx_lm-dir>:<site-packages>" \
  python3 bench_reduce_multiwg_abba.py --arm <arm> --out <out.json>
```

Each bandwidth benchmark performs warmup followed by repeated `mx.eval` + `mx.synchronize()` timings (best-of-10 when `< 100 ms/iter`, best-of-3 on the slow single-workgroup baseline) with exact numerical validation against analytical totals (`0.00e+00` relative error) plus a 1,048,576-element mixed-sign random sum check. End-to-end inference verifies 64-token greedy decode (`eng`) and 250-token prefill + 16-token greedy decode (`code`) bit-identity across all four arms.

## Matched ABBA results (Apple M5 Max, G17C B1)

### Scalar reduction bandwidth (`mx.sum`)

| Benchmark | BEFORE mean best (GB/s) | AFTER mean best (GB/s) | Peak AFTER (GB/s) | BEFORE -> AFTER (ms) | Speedup | Relative error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `bw_cal_2x1gib_bf16` (2 x 1 GiB bf16) | 3.77 | 294.98 | 297.69 | 569.11 -> 7.28 | 78.1x | `0.00e+00` |
| `sum_128mib_bf16` (67,108,864 bf16) | 1.92 | 179.68 | 187.15 | 70.08 -> 0.75 | 93.8x | `0.00e+00` |
| `sum_256mib_bf16` (134,217,728 bf16) | 1.90 | 242.56 | 244.24 | 140.72 -> 1.11 | 127.3x | `0.00e+00` |
| `sum_1gib_bf16` (536,870,912 bf16) | 1.88 | 279.38 | 287.25 | 569.47 -> 3.85 | 148.2x | `0.00e+00` |
| `sum_1gib_f32` (268,435,456 f32) | 3.85 | 278.64 | 287.64 | 278.55 -> 3.86 | 72.3x | `0.00e+00` |
| `sum_1gib_f16` (536,870,912 f16) | 1.84 | 278.77 | 286.91 | 583.66 -> 3.85 | 151.5x | `0.00e+00` |

Random 1,048,576-element mixed-sign check (`seed=42`, uniform `[-1, 1]`):
- `bfloat16`: BEFORE `-864.0`, AFTER `-864.0` (exact match across all four arms)
- `float32`: BEFORE `-860.27001953125`, AFTER `-860.2696533203125` (relative difference `4.26e-07`, identical across `B1` and `B2`)

### Inkling-2-Mini-4bit end-to-end ABBA

| Prompt | BEFORE -> AFTER decode (tok/s) | BEFORE -> AFTER prefill (tok/s) | Token SHA-256 prefix (all 4 arms) | Bit-identical |
| --- | ---: | ---: | --- | --- |
| `eng` (64-tok greedy) | 7.787 -> 7.784 (1.000x) | 37.5 -> 37.5 | `4e55220c716d2363` | Yes (64/64) |
| `code` (250-tok prefill + 16-tok) | 7.694 -> 7.702 (1.001x) | 42.2 -> 42.2 | `fdb49e40b0edd988` | Yes (16/16) |

Inkling-2-Mini-4bit decode is unaffected because its normalization, router, and depth-attention ops use dedicated fused shaders and argmax uses two-phase `ArgReduceChunkF32` + `ArgReduceCombine` (`0.053 ms/tok`, zero `ReduceRow` calls in decode).

## Unit tests (`glslc` + Lavapipe)

- `omarchy_reduce_row_tests`: 7/7 test cases, 304/304 assertions passed (including multi-chunk scalar, batched, odd-width, unaligned slice offset, determinism, and NaN/+Inf/-Inf boundary cases)
- `omarchy_reduce_ops_tests`: 37/37 test cases, 7,490/7,490 assertions passed
- Zero CPU tensor dispatches (release-equivalent build with `MLX_BUILD_CPU=OFF`)

## Vulkan device reopen verification

```
REOPEN_OK 0.32.4.dev202612012359+cd549a8 2.0
```

# F16 Sorted-Expert MoE FP4/FP8 Cooperative-Matrix Prefill V2 (`GatherQmmTile{Nvfp4,Mxfp4,Mxfp8}Coopmat16V2M128K32F16`) — RX 9070 Verification Receipt

- **Date:** 2026-12-14
- **Measured exact-head wheel:** `mlx-omarchy 0.32.4.dev202612140713+2327b33` (`core.cpython-314-aarch64-linux-gnu.so=sha256:bb56eabc4725e0fe`, `libmlx.so=sha256:8d8c31079dd5ff90`, `verified=match`)
- **Hardware / driver:** AMD Radeon RX 9070 (RADV GFX1201), Mesa `26.3.1-arch1.3` (pin32 wave64 WMMA)
- **Non-coopmat16 device safety check:** Apple M2 Max (G14C B1), Mesa `26.3.0-devel` (Borealis / Honeykrisp) — clean skip (`tests/test_gather_qmm_tile_fp_v2_f16.py` 2 pass + 1 hardware skip, `0.317s`).
- **Commit delta after measured wheel `2327b33`:** Test harness + receipt only (zero shader or C++ delta vs measured wheel `+2327b33`).

## 1. Shader Non-Regression & Live Suites (`+2327b33`)

- **BF16 SPIR-V non-regression (`cmp` vs `origin/main`):** All 3 `GatherQmmTile{Nvfp4,Mxfp4,Mxfp8}Coopmat16V2M128K32BF16` SPIR-V binaries verified **byte-identical** (`rc=0`).
- **FP16 SPIR-V compilation & validation:** All 3 F16 V2 binaries compiled with `glslc --target-env=vulkan1.3` and validated with `spirv-val --target-env vulkan1.3` (`rc=0`).
- **AMD Radeon RX 9070 (`tests/test_gather_qmm_tile_fp_v2_f16.py`): 3/3 PASS (`1.258s`):**
  - Exact V2 dispatch verified across all 3 F16 kernels (`NVFP4`, `MXFP4`, `MXFP8` with ragged `N=193` and ragged `rows=273`, single-expert and per-expert `global_scale`, and large `e8m0 > 65504` scale stress cases proving deferred fp32 scaling has zero fp16 overflow), plus exact V1 fallback (`GatherQmmTileFpCoopmat16F16`) under `MLX_OMARCHY_NAX_V2=0`.
  - **Strict 0-ULP bit-identity** (`u16` exact equality) against V1 across all 7 live test cases, with `0` nonfinite values and `rel_err < 0.02` against independent `float64` reference.

## 2. AMD Radeon RX 9070 — 4-Pair Interleaved ABBA (`MLX_OMARCHY_NAX_V2=0` V1 vs `=1` V2, `+2327b33`)

Every pair runs interleaved in fresh warm-clocked subprocesses (`old->new` even pairs, `new->old` odd pairs), 3 warmups, `8–12` batched eval reps. **11/11 shapes, 44/44 unanimous zero-overlap pairs, 11/11 `max_ulp = 0` on sampled output prefixes:**

| Shape | V1 (`=0`) median | V1 TFLOP/s | **V2 (`=1`) median** | **V2 TFLOP/s** | **Speedup** | Pairs | `max_ulp` | Raw old (us) | Raw new (us) |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| `F16 NVFP4 16r/e 512 2048x2048` | `1141.5 us` | `3.76` | **`472.7 us`** | **`9.09`** | **`2.42x`** | 4/4 | 0 | `[1142.7, 1140.3, 1164.5, 1135.7]` | `[468.4, 486.1, 469.6, 475.7]` |
| `F16 NVFP4 64r/e 2048 2048x2048` | `2876.6 us` | `5.97` | **`797.8 us`** | **`21.53`** | **`3.61x`** | 4/4 | 0 | `[2877.9, 2885.5, 2864.5, 2875.2]` | `[796.6, 799.8, 793.0, 799.0]` |
| `F16 NVFP4 128r/e 2048 2048x2048` | `2484.6 us` | `6.91` | **`657.7 us`** | **`26.12`** | **`3.78x`** | 4/4 | 0 | `[2486.8, 2492.8, 2481.3, 2482.3]` | `[650.8, 647.8, 664.7, 664.8]` |
| `F16 NVFP4 64r/e 2048 2304x1152` | `1849.9 us` | `5.88` | **`599.9 us`** | **`18.12`** | **`3.08x`** | 4/4 | 0 | `[1821.3, 1843.2, 1873.7, 1856.7]` | `[620.1, 615.9, 583.8, 573.7]` |
| `F16 NVFP4 gs 128r/e 2048x2048` | `2483.8 us` | `6.92` | **`644.6 us`** | **`26.65`** | **`3.85x`** | 4/4 | 0 | `[2467.2, 2483.7, 2483.8, 2484.0]` | `[641.8, 648.3, 647.5, 629.2]` |
| `F16 MXFP4 16r/e 512 2048x2048` | `1227.5 us` | `3.50` | **`806.3 us`** | **`5.33`** | **`1.52x`** | 4/4 | 0 | `[1222.7, 1218.9, 1232.7, 1232.3]` | `[808.3, 820.8, 757.4, 804.4]` |
| `F16 MXFP4 64r/e 2048 2048x2048` | `2940.4 us` | `5.84` | **`1269.4 us`** | **`13.53`** | **`2.32x`** | 4/4 | 0 | `[2938.4, 2941.0, 2939.8, 2956.2]` | `[1261.0, 1273.7, 1272.3, 1266.6]` |
| `F16 MXFP4 128r/e 2048 2048x2048` | `2580.9 us` | `6.66` | **`988.7 us`** | **`17.38`** | **`2.61x`** | 4/4 | 0 | `[2583.1, 2600.1, 2578.6, 2562.3]` | `[982.6, 994.7, 980.8, 996.1]` |
| `F16 MXFP8 16r/e 512 2048x2048` | `1234.3 us` | `3.48` | **`768.4 us`** | **`5.59`** | **`1.61x`** | 4/4 | 0 | `[1238.0, 1226.4, 1232.2, 1236.3]` | `[767.7, 769.2, 770.2, 761.2]` |
| `F16 MXFP8 64r/e 2048 2048x2048` | `2994.1 us` | `5.74` | **`1282.8 us`** | **`13.39`** | **`2.33x`** | 4/4 | 0 | `[2997.4, 2993.4, 2994.8, 2973.9]` | `[1275.5, 1286.8, 1280.3, 1285.3]` |
| `F16 MXFP8 128r/e 2048 2048x2048` | `2645.5 us` | `6.49` | **`986.3 us`** | **`17.42`** | **`2.68x`** | 4/4 | 0 | `[2645.5, 2642.3, 2645.6, 2660.4]` | `[984.0, 987.3, 1005.5, 985.4]` |

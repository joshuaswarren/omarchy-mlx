# TurboNAX-Adapted SINT8 Cooperative-Matrix Fused SwiGLU (`Int8MatmulS8Coop16V2RawF32Op` + `Int8SwigluEpilogueOp`) — RX 9070 Verification Receipt

- **Date:** 2026-12-14
- **Attribution:** Extends `#2369`'s `int8_matmul_s8coop16_v2.comp` (adapted from David Tai's **TurboNAX**, `https://github.com/davidtai/turbonax`, Apache-2.0: `src/kernels/gemm.metal` and `src/w8a8/w8a8_fold.metal`) with `-DOUT_F32_RAW=1` for zero-staging int8 two-pass SwiGLU via `Int8SwigluEpilogueOp`.
- **Measured exact-head wheel:** `mlx-omarchy 0.32.4.dev202612140918+1e1f12c` (`core.cpython-314-aarch64-linux-gnu.so=sha256:bb56eabc4725e0fe`, `libmlx.so=sha256:3042508e56f9eea0`, `verified=match`)
- **Hardware / driver:** AMD Radeon RX 9070 (RADV GFX1201), Mesa `26.3.1-arch1.3` (pin32 wave64 `16×16×16` SINT8×SINT8->SINT32 WMMA)
- **Non-s8-coopmat16 device safety check:** Apple M2 Max (G14C B1), Mesa `26.3.0-devel` (Borealis / Honeykrisp) — clean skip (`tests/test_int8_matmul_s8coop16_v2_swiglu.py` 2 pass + 1 hardware skip, `0.177s`).
- **Commit delta after measured wheel `1e1f12c`:** Receipt-only commit (plus any pure enum-tail rebase over merged main, zero shader/dispatch/test delta vs measured wheel `+1e1f12c`).

## 1. Shader Non-Regression & Live Suites (`+1e1f12c`)

- **BF16 SPIR-V non-regression (`cmp` vs `origin/main`):** `int8_matmul_s8coop16_v2` (without `-DOUT_F32_RAW=1`) verified **byte-identical** (`rc=0`).
- **Raw F32 SPIR-V compilation & validation:** `int8_matmul_s8coop16_v2_raw_f32` (`-DOUT_F32_RAW=1`) compiled with `glslc --target-env=vulkan1.3` and validated with `spirv-val --target-env vulkan1.3` (`rc=0`).
- **AMD Radeon RX 9070:**
  - `tests/test_int8_matmul_s8coop16_v2_swiglu.py` + `tests/test_int8_matmul_s8coop16_v2.py`: **6/6 PASS (`1.799s`)** — exact dispatch `[Int8MatmulS8Coop16V2RawF32Op, Int8MatmulS8Coop16V2RawF32Op, Int8SwigluEpilogueOp]` on `=1`/default and exact scalar fallback on `MLX_OMARCHY_INT8_NAX_V2=0` across all 6 SwiGLU cases (`rf_swiglu_ragged`, `rf_swiglu_ws2d`, `hint8_g64/128/256`, 1D & 2D `ws`), **strict 0-ULP bit-identity** vs scalar SwiGLU (`0` nonfinite, `rel_err < 0.02` vs exact `int64`/`float64` oracle), plus zero regression on non-SwiGLU `#2369`.

## 2. AMD Radeon RX 9070 — 4-Pair Interleaved ABBA (`MLX_OMARCHY_INT8_NAX_V2=0` scalar SwiGLU vs `=1` V2 SwiGLU, `+1e1f12c`)

Every pair runs interleaved in fresh warm-clocked subprocesses (`old->new` even pairs, `new->old` odd pairs), 2 warmups, `2–4` batched eval reps. **11/11 shapes, 44/44 unanimous zero-overlap pairs, 11/11 `max_ulp = 0` on sampled output prefixes:**

| Shape | Scalar (`=0`) median | Scalar TOP/s | **V2 SwiGLU (`=1`) median** | **V2 TOP/s** | **Speedup** | Pairs | `max_ulp` | Raw old (us) | Raw new (us) |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| `SWIGLU RF M64 4096x8192` | `14,828.1 us` | `0.29` | **`306.2 us`** | **`14.03`** | **`48.43x`** | 4/4 | 0 | `[14772.9, 14732.7, 15119.3, 14883.3]` | `[327.5, 284.3, 307.5, 304.8]` |
| `SWIGLU RF M128 4096x8192` | `27,277.3 us` | `0.31` | **`309.3 us`** | **`27.77`** | **`88.20x`** | 4/4 | 0 | `[27264.3, 27290.3, 27623.6, 27193.3]` | `[291.5, 283.0, 409.1, 327.1]` |
| `SWIGLU RF M256 4096x8192` | `51,874.9 us` | `0.33` | **`451.7 us`** | **`38.03`** | **`114.84x`** | 4/4 | 0 | `[51682.7, 51782.2, 51967.6, 53107.6]` | `[555.8, 386.8, 380.3, 516.7]` |
| `SWIGLU RF M512 4096x8192` | `88,515.7 us` | `0.39` | **`664.2 us`** | **`51.73`** | **`133.26x`** | 4/4 | 0 | `[88318.4, 88615.7, 88654.7, 88415.8]` | `[670.6, 630.8, 657.8, 673.2]` |
| `SWIGLU RF M1024 4096x8192` | `136,567.2 us` | `0.50` | **`1,026.0 us`** | **`66.98`** | **`133.10x`** | 4/4 | 0 | `[136831.0, 136303.3, 118734.9, 137676.8]` | `[1092.5, 1019.1, 1001.8, 1033.0]` |
| `SWIGLU RF M512 2304x4608` | `34,047.5 us` | `0.32` | **`436.3 us`** | **`24.92`** | **`78.04x`** | 4/4 | 0 | `[22685.3, 34739.9, 33355.1, 35507.7]` | `[459.5, 376.2, 454.4, 418.1]` |
| `SWIGLU HINT8 g256 M512` | `88,151.3 us` | `0.39` | **`837.1 us`** | **`41.04`** | **`105.30x`** | 4/4 | 0 | `[88578.0, 87724.6, 87483.9, 89191.3]` | `[749.7, 842.4, 831.9, 855.9]` |
| `SWIGLU HINT8 g128 M512` | `88,241.8 us` | `0.39` | **`946.7 us`** | **`36.30`** | **`93.21x`** | 4/4 | 0 | `[88051.7, 89572.0, 85891.5, 88432.0]` | `[973.7, 871.7, 931.9, 961.4]` |
| `SWIGLU HINT8 g64 M512` | `88,166.9 us` | `0.39` | **`1,181.8 us`** | **`29.07`** | **`74.60x`** | 4/4 | 0 | `[86668.2, 88038.7, 88295.3, 88295.1]` | `[1205.8, 1198.1, 1099.1, 1165.6]` |
| `SWIGLU HINT8 g256 ws2d` | `87,913.0 us` | `0.39` | **`805.1 us`** | **`42.68`** | **`109.19x`** | 4/4 | 0 | `[87845.6, 88870.8, 87980.4, 87517.1]` | `[749.6, 750.3, 859.9, 861.9]` |
| `SWIGLU HINT8 g256 2304x4608` | `34,092.1 us` | `0.32` | **`451.8 us`** | **`24.06`** | **`75.46x`** | 4/4 | 0 | `[30113.4, 35233.7, 33399.9, 34784.3]` | `[505.1, 448.4, 455.3, 445.8]` |

# FP16 MXFP8 Exact-Row Batch Decode & Strided-X Bypass (`QmmVecMxfp8Batch{1..8}F16`) — Dual-GPU Verification Receipt

- **Date:** 2026-12-13
- **Measured exact-head wheel:** `mlx-omarchy 0.32.4.dev202612140520+7a16ea3` (`core.cpython-314-aarch64-linux-gnu.so=sha256:bb56eabc4725e0fe`, `libmlx.so=sha256:fc31b0d860e6d526`, `verified=match`)
- **Dual hardware / drivers:**
  - **GPU 1:** AMD Radeon RX 9070 (RADV GFX1201), Mesa `26.3.1-arch1.3`
  - **GPU 2:** Apple M2 Max (G14C B1), Mesa `26.3.0-devel` (Borealis / Honeykrisp)
- **Commit delta after measured wheel `7a16ea3`:** Receipt-only commit (zero shader, C++, or test delta vs measured wheel `+7a16ea3`).

## 1. Shader Non-Regression & Live Suites (`+7a16ea3`)

- **BF16 SPIR-V non-regression (`cmp` vs `origin/main`):** All 8 `QmmVecMxfp8Batch{1..8}BF16` SPIR-V binaries verified **byte-identical** (`rc=0`).
- **FP16 SPIR-V compilation & validation:** All 8 `QmmVecMxfp8Batch{1..8}F16` SPIR-V binaries compiled and validated with `spirv-val --target-env vulkan1.3` (`rc=0`).
- **AMD Radeon RX 9070:**
  - `tests/test_qmm_vec_mxfp8_f16_batch.py`: **3/3 PASS** (`2.069s`) — exact dispatch across `M=1..8`, zero-copy `strided_m4` (`[QmmVecMxfp8Batch4F16]`), `batched_3d_m3` (`2× QmmVecMxfp8Batch3F16`), `MLX_OMARCHY_QMV_MXFP8_BATCH=0` fallback, strict **0-ULP row invariance** across `M=1..8` and `strided_m4` vs dense, and independent `float64` reference (`max_abs < 0.01`, `nonfinite = 0`).
  - `tests/test_qmm_vec_mxfp8_batch.py`: **5/5 PASS** (`1.463s`, zero BF16 regression).
- **Apple M2 Max (G14C B1):**
  - `tests/test_qmm_vec_mxfp8_f16_batch.py`: **3/3 PASS** (`2.025s`).

## 2. Dual-GPU 4-Pair Interleaved ABBA (`MLX_OMARCHY_QMV_MXFP8_BATCH=0` vs Unset Default, `+7a16ea3`)

Every pair runs interleaved in fresh subprocesses (`old->new` even pairs, `new->old` odd pairs), 4 warmups, 16 batched eval reps. **16/16 faster medians, 63/64 winning pairs (15/16 cells 4/4 zero-overlap; 1 single-leg background spike in pair 1 of RX 9070 `M4_2304x2304` with clean legs `64.4–81.0 us` vs `166.5–177.9 us`), 16/16 `max_ulp = 0` on sampled output prefixes:**

### GPU 1 — AMD Radeon RX 9070 (RADV GFX1201, Mesa `26.3.1-arch1.3`)

| Shape | Fallback (`=0`) median | **`Mxfp8BatchF16` median** | **Speedup** | Pairs | `max_ulp` | Raw old (us) | Raw new (us) |
|---|---:|---:|---:|---:|---:|---|---|
| `F16 MXFP8 M1 4096x12288` | `723.0 us` | **`108.1 us`** | **`6.69x`** | 4/4 | 0 | `[641.3, 654.9, 808.2, 791.1]` | `[106.2, 107.8, 114.2, 108.4]` |
| `F16 MXFP8 M2 4096x12288` | `907.3 us` | **`133.0 us`** | **`6.82x`** | 4/4 | 0 | `[902.0, 915.9, 907.5, 907.1]` | `[128.2, 141.8, 137.9, 128.1]` |
| `F16 MXFP8 M4 4096x12288` | `883.6 us` | **`166.9 us`** | **`5.29x`** | 4/4 | 0 | `[882.8, 886.6, 880.7, 884.4]` | `[147.0, 169.9, 163.9, 172.4]` |
| `F16 MXFP8 M8 4096x12288` | `903.1 us` | **`207.2 us`** | **`4.36x`** | 4/4 | 0 | `[911.4, 894.7, 883.0, 930.9]` | `[199.1, 241.1, 206.6, 207.8]` |
| `F16 MXFP8 M1 2304x2304` | `134.5 us` | **`45.2 us`** | **`2.98x`** | 4/4 | 0 | `[111.4, 129.5, 139.5, 139.9]` | `[49.9, 45.7, 40.8, 44.7]` |
| `F16 MXFP8 M4 2304x2304` | `173.2 us` | **`77.8 us`** | **`2.23x`** | 3/4 | 0 | `[175.2, 171.3, 166.5, 177.9]` | `[74.5, 262.3, 81.0, 64.4]` |
| `F16 MXFP8 M8 2304x2304` | `178.9 us` | **`68.5 us`** | **`2.61x`** | 4/4 | 0 | `[181.6, 176.1, 174.3, 183.1]` | `[63.8, 67.8, 76.1, 69.3]` |
| `F16 MXFP8 strided M4 4096x12288` | `912.5 us` | **`154.3 us`** | **`5.91x`** | 4/4 | 0 | `[915.6, 896.5, 909.4, 922.4]` | `[171.8, 162.8, 133.9, 145.9]` |

### GPU 2 — Apple M2 Max (G14C B1, Borealis / Honeykrisp)

| Shape | Fallback (`=0`) median | **`Mxfp8BatchF16` median** | **Speedup** | Pairs | `max_ulp` | Raw old (us) | Raw new (us) |
|---|---:|---:|---:|---:|---:|---|---|
| `F16 MXFP8 M1 4096x12288` | `842.5 us` | **`188.7 us`** | **`4.46x`** | 4/4 | 0 | `[841.6, 843.4, 847.4, 840.7]` | `[189.3, 188.2, 188.2, 199.9]` |
| `F16 MXFP8 M2 4096x12288` | `1547.8 us` | **`192.5 us`** | **`8.04x`** | 4/4 | 0 | `[1543.6, 1547.9, 1552.7, 1547.8]` | `[188.2, 188.5, 197.7, 196.5]` |
| `F16 MXFP8 M4 4096x12288` | `1559.9 us` | **`239.0 us`** | **`6.53x`** | 4/4 | 0 | `[1560.3, 1553.8, 1559.4, 1569.2]` | `[241.2, 236.9, 234.7, 241.3]` |
| `F16 MXFP8 M8 4096x12288` | `1563.0 us` | **`329.9 us`** | **`4.74x`** | 4/4 | 0 | `[1563.3, 1562.6, 1564.3, 1562.7]` | `[335.7, 323.1, 324.7, 335.1]` |
| `F16 MXFP8 M1 2304x2304` | `160.8 us` | **`49.9 us`** | **`3.22x`** | 4/4 | 0 | `[158.0, 163.7, 228.1, 156.1]` | `[47.5, 50.3, 49.6, 50.2]` |
| `F16 MXFP8 M4 2304x2304` | `288.1 us` | **`69.1 us`** | **`4.17x`** | 4/4 | 0 | `[291.2, 290.5, 280.9, 285.7]` | `[69.9, 67.3, 69.5, 68.8]` |
| `F16 MXFP8 M8 2304x2304` | `288.6 us` | **`83.3 us`** | **`3.46x`** | 4/4 | 0 | `[278.2, 287.9, 297.2, 289.3]` | `[83.0, 81.3, 83.7, 85.3]` |
| `F16 MXFP8 strided M4 4096x12288` | `1575.3 us` | **`246.1 us`** | **`6.40x`** | 4/4 | 0 | `[1575.7, 1574.9, 1572.8, 1579.7]` | `[256.8, 241.7, 240.2, 250.5]` |

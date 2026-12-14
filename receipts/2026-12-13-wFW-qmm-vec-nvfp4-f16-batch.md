# FP16 NVFP4 Exact-Row Batch Decode & Strided-X Bypass (`QmmVecNvfp4Batch{1..8}F16`) — Dual-GPU Verification Receipt

- **Date:** 2026-12-13
- **Measured exact-head wheel:** `mlx-omarchy 0.32.4.dev202612140427+9006afb` (`core.cpython-314-aarch64-linux-gnu.so=sha256:bb56eabc4725e0fe`, `libmlx.so=sha256:670140bc34a5edec`, `verified=match`)
- **Dual hardware / drivers:**
  - **GPU 1:** AMD Radeon RX 9070 (RADV GFX1201), Mesa `26.3.1-arch1.3`
  - **GPU 2:** Apple M2 Max (G14C B1), Mesa `26.3.0-devel` (Borealis / Honeykrisp)
- **Commit delta after measured wheel `9006afb`:** Test-only + receipt commit (`tests/test_qmm_vec_nvfp4_f16_batch.py` added `CASE _prep` trace delimiter after `strided_m4` and re-run live on both GPUs with 3/3 PASS each; zero shader/C++ delta vs measured wheel `+9006afb`).

## 1. Shader Non-Regression & Live Suites (`+9006afb`)

- **BF16 SPIR-V non-regression (`cmp` vs `origin/main`):** All 8 `QmmVecNvfp4Batch{1..8}BF16` SPIR-V binaries verified **byte-identical** (`rc=0`).
- **FP16 SPIR-V compilation & validation:** All 8 `QmmVecNvfp4Batch{1..8}F16` SPIR-V binaries compiled and validated with `spirv-val --target-env vulkan1.3` (`rc=0`).
- **AMD Radeon RX 9070:**
  - `tests/test_qmm_vec_nvfp4_f16_batch.py`: **3/3 PASS** (`2.011s`) — exact dispatch across `M=1..8`, zero-copy `strided_m4` (`[QmmVecNvfp4Batch4F16]`), `batched_3d_m3` (`2× QmmVecNvfp4Batch3F16`), `MLX_OMARCHY_QMV_NVFP4_BATCH=0` fallback, strict **0-ULP row invariance** across `M=1..8` and `strided_m4` vs dense, and independent `float64` reference (`max_abs < 0.01`, `nonfinite = 0`).
  - `tests/test_qmm_vec_nvfp4_batch.py`: **5/5 PASS** (`1.505s`, zero BF16 regression).
- **Apple M2 Max (G14C B1):**
  - `tests/test_qmm_vec_nvfp4_f16_batch.py`: **3/3 PASS** (`2.054s`).

## 2. Dual-GPU 4-Pair Interleaved ABBA (`MLX_OMARCHY_QMV_NVFP4_BATCH=0` vs Unset Default, `+9006afb`)

Every pair runs interleaved in fresh subprocesses (`old->new` even pairs, `new->old` odd pairs), 4 warmups, 16 batched eval reps. **16/16 shape-GPU cells, 64/64 unanimous zero-overlap pairs, 16/16 `max_ulp = 0` on sampled output prefixes:**

### GPU 1 — AMD Radeon RX 9070 (RADV GFX1201, Mesa `26.3.1-arch1.3`)

| Shape | Fallback (`=0`) median | **`Nvfp4BatchF16` median** | **Speedup** | Pairs | `max_ulp` | Raw old (us) | Raw new (us) |
|---|---:|---:|---:|---:|---:|---|---|
| `F16 NVFP4 M1 4096x12288` | `710.3 us` | **`111.7 us`** | **`6.36x`** | 4/4 | 0 | `[688.0, 710.9, 714.7, 709.8]` | `[104.7, 104.7, 124.2, 118.7]` |
| `F16 NVFP4 M2 4096x12288` | `915.6 us` | **`96.8 us`** | **`9.46x`** | 4/4 | 0 | `[917.9, 913.4, 910.4, 918.0]` | `[96.0, 94.9, 97.6, 101.3]` |
| `F16 NVFP4 M4 4096x12288` | `928.0 us` | **`140.8 us`** | **`6.59x`** | 4/4 | 0 | `[933.3, 919.3, 932.6, 923.3]` | `[141.1, 153.3, 140.5, 137.5]` |
| `F16 NVFP4 M8 4096x12288` | `935.1 us` | **`202.9 us`** | **`4.61x`** | 4/4 | 0 | `[941.3, 929.0, 946.6, 928.1]` | `[201.1, 204.8, 207.0, 192.2]` |
| `F16 NVFP4 M1 2304x2304` | `138.2 us` | **`44.9 us`** | **`3.08x`** | 4/4 | 0 | `[123.3, 140.7, 135.7, 149.7]` | `[45.6, 43.1, 51.5, 44.3]` |
| `F16 NVFP4 M4 2304x2304` | `187.2 us` | **`53.1 us`** | **`3.53x`** | 4/4 | 0 | `[186.3, 188.1, 193.4, 177.9]` | `[56.3, 49.1, 54.5, 51.6]` |
| `F16 NVFP4 M8 2304x2304` | `189.6 us` | **`72.9 us`** | **`2.60x`** | 4/4 | 0 | `[185.3, 190.0, 193.9, 189.2]` | `[82.9, 67.9, 74.4, 71.3]` |
| `F16 NVFP4 strided M4 4096x12288` | `952.1 us` | **`127.5 us`** | **`7.47x`** | 4/4 | 0 | `[951.5, 955.4, 952.8, 950.5]` | `[135.2, 127.3, 127.8, 119.0]` |

### GPU 2 — Apple M2 Max (G14C B1, Borealis / Honeykrisp)

| Shape | Fallback (`=0`) median | **`Nvfp4BatchF16` median** | **Speedup** | Pairs | `max_ulp` | Raw old (us) | Raw new (us) |
|---|---:|---:|---:|---:|---:|---|---|
| `F16 NVFP4 M1 4096x12288` | `841.5 us` | **`118.3 us`** | **`7.11x`** | 4/4 | 0 | `[843.5, 843.1, 840.0, 834.0]` | `[122.8, 116.2, 120.5, 115.0]` |
| `F16 NVFP4 M2 4096x12288` | `1537.7 us` | **`129.2 us`** | **`11.90x`** | 4/4 | 0 | `[1542.7, 1536.4, 1539.0, 1534.6]` | `[131.4, 126.9, 125.1, 131.4]` |
| `F16 NVFP4 M4 4096x12288` | `1544.1 us` | **`185.2 us`** | **`8.34x`** | 4/4 | 0 | `[1562.1, 1544.1, 1544.1, 1541.1]` | `[179.7, 189.9, 188.1, 182.3]` |
| `F16 NVFP4 M8 4096x12288` | `1557.3 us` | **`278.1 us`** | **`5.60x`** | 4/4 | 0 | `[1558.4, 1550.0, 1556.1, 1560.0]` | `[278.7, 278.2, 277.9, 277.0]` |
| `F16 NVFP4 M1 2304x2304` | `158.8 us` | **`47.0 us`** | **`3.38x`** | 4/4 | 0 | `[160.8, 155.8, 157.4, 160.2]` | `[47.3, 46.1, 46.6, 49.5]` |
| `F16 NVFP4 M4 2304x2304` | `287.5 us` | **`62.8 us`** | **`4.58x`** | 4/4 | 0 | `[288.4, 282.5, 288.9, 286.5]` | `[59.4, 69.2, 63.0, 62.6]` |
| `F16 NVFP4 M8 2304x2304` | `287.4 us` | **`77.7 us`** | **`3.70x`** | 4/4 | 0 | `[285.3, 286.3, 288.4, 290.2]` | `[78.9, 76.9, 75.3, 78.5]` |
| `F16 NVFP4 strided M4 4096x12288` | `1571.7 us` | **`185.7 us`** | **`8.46x`** | 4/4 | 0 | `[1577.6, 1565.8, 1563.0, 1589.6]` | `[178.5, 185.1, 187.8, 186.4]` |

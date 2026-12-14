# FP16 MXFP4 Exact-Row Small-Batch Decode & Strided-X Bypass (`QmmVecMxfp4Batch{2..8}F16`) — Dual-GPU Verification Receipt

- **Date:** 2026-12-13
- **Measured exact-head wheel:** `mlx-omarchy 0.32.4.dev202612140533+5ea585c` (`core.cpython-314-aarch64-linux-gnu.so=sha256:bb56eabc4725e0fe`, `libmlx.so=sha256:a610a1b5d4b3969f`, `verified=match`)
- **Dual hardware / drivers:**
  - **GPU 1:** AMD Radeon RX 9070 (RADV GFX1201), Mesa `26.3.1-arch1.3`
  - **GPU 2:** Apple M2 Max (G14C B1), Mesa `26.3.0-devel` (Borealis / Honeykrisp)
- **Commit delta after measured wheel `5ea585c`:** Receipt-only commit (zero shader, C++, or test delta vs measured wheel `+5ea585c`).

## 1. Shader Non-Regression & Live Suites (`+5ea585c`)

- **BF16 SPIR-V non-regression (`cmp` vs `origin/main`):** All 7 `QmmVecMxfp4Batch{2..8}BF16` SPIR-V binaries verified **byte-identical** (`rc=0`).
- **FP16 SPIR-V compilation & validation:** All 7 `QmmVecMxfp4Batch{2..8}F16` SPIR-V binaries compiled and validated with `spirv-val --target-env vulkan1.3` (`rc=0`).
- **AMD Radeon RX 9070:**
  - `tests/test_qmm_vec_mxfp4_f16_batch.py`: **3/3 PASS** (`1.896s`) — exact dispatch across `M=2..8`, zero-copy `strided_m4` (`[QmmVecMxfp4Batch4F16]`), `batched_3d_m3` (`2× QmmVecMxfp4Batch3F16`), `MLX_OMARCHY_QMV_MXFP4_BATCH=0` fallback, strict **0-ULP row invariance** across `M=2..8` (and 0-ULP bit-identity of row 0 with the existing `M=1` F16 word kernel!) and `strided_m4` vs dense, and independent `float64` reference (`max_abs < 0.01`, `nonfinite = 0`).
  - `tests/test_qmm_vec_mxfp4_batch.py`: **5/5 PASS** (`1.325s`, zero BF16 regression).
- **Apple M2 Max (G14C B1):**
  - `tests/test_qmm_vec_mxfp4_f16_batch.py`: **3/3 PASS** (`1.879s`).

## 2. Dual-GPU 4-Pair Interleaved ABBA (`MLX_OMARCHY_QMV_MXFP4_BATCH=0` vs Unset Default, `+5ea585c`)

Every pair runs interleaved in fresh subprocesses (`old->new` even pairs, `new->old` odd pairs), 4 warmups, 16 batched eval reps. **16/16 shape-GPU cells, 64/64 unanimous zero-overlap pairs, 16/16 `max_ulp = 0` on sampled output prefixes:**

### GPU 1 — AMD Radeon RX 9070 (RADV GFX1201, Mesa `26.3.1-arch1.3`)

| Shape | Fallback (`=0`) median | **`Mxfp4BatchF16` median** | **Speedup** | Pairs | `max_ulp` | Raw old (us) | Raw new (us) |
|---|---:|---:|---:|---:|---:|---|---|
| `F16 MXFP4 M2 4096x12288` | `945.6 us` | **`128.9 us`** | **`7.33x`** | 4/4 | 0 | `[887.3, 974.2, 985.8, 917.0]` | `[125.8, 161.4, 125.1, 132.0]` |
| `F16 MXFP4 M4 4096x12288` | `922.4 us` | **`162.6 us`** | **`5.67x`** | 4/4 | 0 | `[915.6, 975.5, 922.6, 922.1]` | `[165.7, 155.9, 159.4, 165.7]` |
| `F16 MXFP4 M6 4096x12288` | `936.7 us` | **`184.6 us`** | **`5.08x`** | 4/4 | 0 | `[957.1, 936.2, 926.3, 937.3]` | `[194.8, 205.2, 174.4, 158.4]` |
| `F16 MXFP4 M8 4096x12288` | `970.9 us` | **`224.2 us`** | **`4.33x`** | 4/4 | 0 | `[922.7, 1009.6, 1012.9, 932.3]` | `[245.2, 243.2, 204.7, 205.3]` |
| `F16 MXFP4 M2 2304x2304` | `173.2 us` | **`58.2 us`** | **`2.97x`** | 4/4 | 0 | `[152.5, 165.6, 188.5, 180.8]` | `[63.8, 52.2, 81.9, 52.7]` |
| `F16 MXFP4 M4 2304x2304` | `181.2 us` | **`58.8 us`** | **`3.08x`** | 4/4 | 0 | `[187.1, 175.6, 184.2, 178.2]` | `[58.6, 59.1, 69.5, 53.4]` |
| `F16 MXFP4 M8 2304x2304` | `184.1 us` | **`68.3 us`** | **`2.69x`** | 4/4 | 0 | `[197.1, 145.9, 182.1, 186.2]` | `[67.7, 74.9, 69.0, 66.7]` |
| `F16 MXFP4 strided M4 4096x12288` | `951.9 us` | **`131.5 us`** | **`7.24x`** | 4/4 | 0 | `[945.1, 958.6, 986.5, 936.3]` | `[162.3, 135.4, 126.0, 127.7]` |

### GPU 2 — Apple M2 Max (G14C B1, Borealis / Honeykrisp)

| Shape | Fallback (`=0`) median | **`Mxfp4BatchF16` median** | **Speedup** | Pairs | `max_ulp` | Raw old (us) | Raw new (us) |
|---|---:|---:|---:|---:|---:|---|---|
| `F16 MXFP4 M2 4096x12288` | `1540.3 us` | **`127.8 us`** | **`12.05x`** | 4/4 | 0 | `[1540.3, 1542.1, 1537.0, 1540.3]` | `[127.5, 128.1, 134.5, 126.5]` |
| `F16 MXFP4 M4 4096x12288` | `1547.0 us` | **`179.8 us`** | **`8.61x`** | 4/4 | 0 | `[1543.7, 1547.4, 1546.6, 1548.0]` | `[179.9, 179.6, 178.1, 183.6]` |
| `F16 MXFP4 M6 4096x12288` | `1551.9 us` | **`235.8 us`** | **`6.58x`** | 4/4 | 0 | `[1562.9, 1554.0, 1549.8, 1547.6]` | `[228.1, 238.0, 233.6, 241.1]` |
| `F16 MXFP4 M8 4096x12288` | `1554.6 us` | **`280.3 us`** | **`5.55x`** | 4/4 | 0 | `[1562.3, 1553.4, 1552.9, 1555.8]` | `[279.5, 281.1, 278.6, 285.0]` |
| `F16 MXFP4 M2 2304x2304` | `287.7 us` | **`50.0 us`** | **`5.76x`** | 4/4 | 0 | `[285.7, 298.4, 276.0, 289.7]` | `[49.6, 49.8, 53.0, 50.2]` |
| `F16 MXFP4 M4 2304x2304` | `279.9 us` | **`59.4 us`** | **`4.71x`** | 4/4 | 0 | `[278.0, 281.9, 274.7, 282.1]` | `[62.0, 59.9, 57.5, 59.0]` |
| `F16 MXFP4 M8 2304x2304` | `288.3 us` | **`78.5 us`** | **`3.67x`** | 4/4 | 0 | `[317.4, 284.0, 288.9, 287.7]` | `[74.2, 81.4, 80.1, 76.9]` |
| `F16 MXFP4 strided M4 4096x12288` | `1566.6 us` | **`186.7 us`** | **`8.39x`** | 4/4 | 0 | `[1566.3, 1567.0, 1585.4, 1562.0]` | `[178.1, 188.6, 186.3, 187.2]` |

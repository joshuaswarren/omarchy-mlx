# TurboNAX-Adapted Subgroup-Cooperative `Int8MatmulGemvBatch{1..8}Op` (Plain + Fused SwiGLU) — Dual-GPU Verification Receipt

- **Date:** 2026-12-14
- **Attribution:** Adapted from David Tai's **TurboNAX** (`https://github.com/davidtai/turbonax`, Apache-2.0, `src/w8a8/hint8_gemv.metal`: zero-shmem subgroup-cooperative `LPR = group / 16` streaming int8/HINT8 GEMV).
- **Measured wheel provenance:** `mlx-omarchy 0.32.4.dev202612141036+1612de1` (`verified=match`, `core.cpython-314-aarch64-linux-gnu.so=sha256:bb56eabc4725e0fe`, `libmlx.so=sha256:10587ddbe4acf35d`).
- **Post-measurement delta:** The final PR head keeps `overlay/mlx/backend/omarchy/shaders/int8_matmul_gemv_batch.comp` **byte-identical** to `+1612de1` and adds only (1) a 2-line scope guard in `overlay/mlx/backend/omarchy/primitives.cpp` narrowing Apple M2 Max (G14C) default admission for multi-group (`reduce_size < matrix_k`) from `M <= 8` to `M <= 4` (excluding the measured `0.80x` `HINT8-g256 M=8` row below while preserving full `M <= 8` on RF and full `M <= 8` on AMD RADV GFX1201), (2) corresponding unit-test coverage in `tests/test_int8_matmul_gemv_batch.py`, and (3) this receipt.
- **Hardware tested:**
  1. **AMD Radeon RX 9070 (RADV GFX1201)**, Linux aarch64, Mesa 26.3.1 RADV
  2. **Apple M2 Max (G14C B1)**, Linux aarch64, Mesa 26.3.0-devel Borealis (Honeykrisp)

## Summary

- **Root cause:** `fast::Int8Matmul` at decode / speculative-verify batch sizes (`1 <= M <= 8`) bypassed `Int8MatmulS8Coop16V2*` (`M >= 16`) and `Int8MatmulGemvI8Op` (Intel Battlemage `M == 1, group == 64` only), falling back to tiled `Int8MatmulOp` / `Int8MatmulF32CoopDirectOp` (`4.3–8.2 GB/s` on RX 9070; `9.3–29.9 GB/s` on Apple M2 Max) or scalar `Int8MatmulSwigluOp` (`4.5–5.5 GB/s`, `12.2 ms` on RX 9070!).
- **Fix:** `overlay/mlx/backend/omarchy/shaders/int8_matmul_gemv_batch.comp` (`Int8MatmulGemvBatch{1..8}Op`, compile-time `-DBATCH_ROWS=1..8`, 256 threads = 8 × 32-lane subgroups pinned via `kernel_subgroup32_workgroup`, zero shared memory, zero barriers, streaming `uvec4` weight words once across all `BATCH_ROWS` rows, and handling both plain and fused `swiglu=True` `[gate; value]` in the same 8 shaders via exact-int32 per-group sums + ascending-group lane-0 `fma()` reduction).
- **Kill switch / opt-in:** Default ON on measured parts (`RADV GFX1201` for `1 <= M <= 8` all groups; `G14C` for `1 <= M <= 8` RF and `1 <= M <= 4` multi-group). `MLX_OMARCHY_INT8_GEMV_BATCH=0` disables all 8 variants; `MLX_OMARCHY_INT8_GEMV_BATCH=1` opts in on any subgroup32-capable GPU (e.g., Apple M5 Max G17C, M1 Max G13C, Intel Arc Pro B60) for `1 <= M <= 8`.

## Live Unit & Non-Regression Tests (Wheel `+1612de1`)

- **AMD Radeon RX 9070 (RADV GFX1201):** `9/9 PASS` (`3.089s`) across `tests/test_int8_matmul_gemv_batch.py`, `tests/test_int8_matmul_s8coop16_v2.py`, and `tests/test_int8_matmul_s8coop16_v2_swiglu.py` — strict `0-ULP` vs `MLX_OMARCHY_INT8_NAIVE=1`, exact kernel IDs verified for all 8 variants (`Int8MatmulGemvBatch{1..8}Op`), kill switch verified, zero regression on `M >= 16` coopmat16 V2 plain + SwiGLU.
- **Apple M2 Max (G14C B1):** `3/3 PASS` (`1.903s`) on `tests/test_int8_matmul_gemv_batch.py` — strict `0-ULP` across all 12 suite cases, exact kernel IDs verified for all 8 variants, kill switch verified.

## Matched 4-Pair Interleaved ABBA Results

Protocol: 4 interleaved pairs (`A,B, B,A, A,B, B,A`) in fresh subprocesses per leg, 3 warmups + 12 timed dispatches with `mx.synchronize()`, comparing `old` (`MLX_OMARCHY_INT8_GEMV_BATCH=0`) vs `new` (default ON) on wheel `+1612de1`.

### 1. AMD Radeon RX 9070 (RADV GFX1201) — **56/56 Unanimous Zero-Overlap Wins (`6.28x–48.92x`), 14/14 Strict `0-ULP`**

| Shape | Old median (BW) | New median (BW) | Speedup | Pairs | Parity vs old | Raw old / new (us) |
|---|---:|---:|---:|---:|---|---|
| `RF M=1 4096x12288` | 6137.3 us (8.2 GB/s) | 234.0 us (215.1 GB/s) | **26.22x** | 4/4 | 0-ULP | `[5732.2, 6127.2, 7986.9, 6147.4]` / `[242.7, 225.3, 226.0, 242.1]` |
| `RF M=2 4096x12288` | 6413.7 us (7.8 GB/s) | 608.8 us (82.7 GB/s) | **10.54x** | 4/4 | 0-ULP | `[6392.0, 6456.7, 6435.3, 6383.1]` / `[648.3, 652.8, 569.2, 560.7]` |
| `RF M=4 4096x12288` | 7637.9 us (6.6 GB/s) | 775.8 us (64.9 GB/s) | **9.85x** | 4/4 | 0-ULP | `[6458.3, 8492.6, 8406.6, 6869.2]` / `[805.9, 779.2, 772.3, 745.0]` |
| `RF M=8 4096x12288` | 6479.2 us (7.8 GB/s) | 1032.0 us (48.8 GB/s) | **6.28x** | 4/4 | 0-ULP | `[6352.9, 6515.9, 6546.3, 6442.4]` / `[1119.0, 1003.1, 1061.0, 898.8]` |
| `HINT8-g64 M=1 4096x12288` | 6187.8 us (8.1 GB/s) | 289.2 us (174.0 GB/s) | **21.40x** | 4/4 | 0-ULP | `[6182.2, 6177.0, 8049.9, 6193.3]` / `[333.7, 293.9, 277.4, 284.5]` |
| `HINT8-g128 M=4 4096x12288` | 6563.0 us (7.7 GB/s) | 926.3 us (54.3 GB/s) | **7.09x** | 4/4 | 0-ULP | `[6552.8, 6573.2, 6687.6, 6460.4]` / `[1110.4, 915.8, 935.5, 917.0]` |
| `HINT8-g256 M=8 4096x12288` | 7066.9 us (7.1 GB/s) | 1052.7 us (47.8 GB/s) | **6.71x** | 4/4 | 0-ULP | `[8009.6, 6155.8, 6138.6, 7978.1]` / `[988.5, 981.6, 1195.7, 1116.9]` |
| `Inkling g256 M=1 2304x4608` | 2309.9 us (4.6 GB/s) | 195.5 us (54.3 GB/s) | **11.82x** | 4/4 | 0-ULP | `[2759.2, 2156.9, 2443.9, 2176.0]` / `[191.4, 186.0, 206.6, 199.6]` |
| `Inkling g256 M=4 2304x4608` | 2480.3 us (4.3 GB/s) | 320.7 us (33.1 GB/s) | **7.73x** | 4/4 | 0-ULP | `[2790.7, 2181.6, 2778.9, 2154.6]` / `[330.7, 310.6, 344.2, 301.5]` |
| `SwiGLU RF M=1 4096x8192` | 12163.0 us (5.5 GB/s) | 248.6 us (269.9 GB/s) | **48.92x** | 4/4 | 0-ULP | `[15864.3, 12165.3, 12160.5, 12160.7]` / `[246.1, 244.8, 260.1, 251.2]` |
| `SwiGLU RF M=4 4096x8192` | 12172.3 us (5.5 GB/s) | 522.7 us (128.4 GB/s) | **23.29x** | 4/4 | 0-ULP | `[12178.2, 12166.4, 15851.3, 12150.8]` / `[530.1, 520.8, 524.6, 516.5]` |
| `SwiGLU RF M=8 4096x8192` | 12169.3 us (5.5 GB/s) | 843.5 us (79.6 GB/s) | **14.43x** | 4/4 | 0-ULP | `[12151.5, 12181.3, 12157.3, 12202.7]` / `[837.4, 852.7, 836.3, 849.6]` |
| `SwiGLU HINT8-g128 M=4 4096x8192` | 12205.9 us (5.5 GB/s) | 761.5 us (88.1 GB/s) | **16.03x** | 4/4 | 0-ULP | `[12198.3, 12196.0, 12235.9, 12213.5]` / `[760.3, 763.7, 761.7, 761.2]` |
| `SwiGLU Inkling g256 M=4 2304x4608` | 4692.1 us (4.5 GB/s) | 399.8 us (53.1 GB/s) | **11.74x** | 4/4 | 0-ULP | `[5223.1, 4161.1, 5230.8, 4155.9]` / `[410.8, 376.3, 437.7, 388.8]` |

### 2. Apple M2 Max (G14C B1) — **52/52 Unanimous Wins on All Admitted Shapes (`1.11x–4.37x`), 0 Regressions After Multi-Group `M <= 4` Scope**

| Shape | Old median (BW) | New median (BW) | Speedup | Pairs | Parity vs old | Raw old / new (us) |
|---|---:|---:|---:|---:|---|---|
| `RF M=1 4096x12288` | 2064.1 us (24.4 GB/s) | 472.2 us (106.6 GB/s) | **4.37x** | 4/4 | 0-ULP | `[2066.7, 2057.4, 2069.0, 2061.6]` / `[460.7, 472.5, 486.6, 471.8]` |
| `RF M=2 4096x12288` | 2071.0 us (24.3 GB/s) | 545.4 us (92.3 GB/s) | **3.80x** | 4/4 | 0-ULP | `[2098.9, 2063.5, 2078.5, 2049.2]` / `[546.0, 562.9, 544.8, 537.9]` |
| `RF M=4 4096x12288` | 2074.0 us (24.3 GB/s) | 707.5 us (71.1 GB/s) | **2.93x** | 4/4 | 0-ULP | `[2076.3, 2078.6, 2071.6, 2069.1]` / `[724.4, 705.8, 698.2, 709.2]` |
| `RF M=8 4096x12288` | 2078.7 us (24.2 GB/s) | 1040.1 us (48.4 GB/s) | **2.00x** | 4/4 | <=1-ULP (1/98304) | `[2073.6, 2079.5, 2082.4, 2078.0]` / `[1053.6, 1026.9, 1019.4, 1053.3]` |
| `HINT8-g64 M=1 4096x12288` | 2230.2 us (22.6 GB/s) | 710.8 us (70.8 GB/s) | **3.14x** | 4/4 | <=1-ULP (1/12288) | `[2230.1, 2230.3, 2229.1, 2238.1]` / `[716.6, 698.1, 731.9, 705.1]` |
| `HINT8-g128 M=4 4096x12288` | 2170.7 us (23.2 GB/s) | 1665.8 us (30.2 GB/s) | **1.30x** | 4/4 | 0-ULP | `[2177.7, 2177.2, 2164.3, 2146.2]` / `[1674.8, 1677.2, 1656.9, 1656.7]` |
| `HINT8-g256 M=8 4096x12288` *(excluded on G14C default)* | 2135.8 us (23.6 GB/s) | 2658.5 us (18.9 GB/s) | **0.80x** | 0/4 | 0-ULP | `[2134.7, 2148.2, 2126.3, 2136.9]` / `[2666.5, 2667.0, 2645.7, 2650.6]` |
| `Inkling g256 M=1 2304x4608` | 1111.2 us (9.6 GB/s) | 380.2 us (27.9 GB/s) | **2.92x** | 4/4 | 0-ULP | `[1105.5, 1080.6, 1134.1, 1117.0]` / `[384.9, 375.6, 392.0, 370.7]` |
| `Inkling g256 M=4 2304x4608` | 1138.0 us (9.3 GB/s) | 690.2 us (15.4 GB/s) | **1.65x** | 4/4 | 0-ULP | `[1142.1, 1134.0, 1105.0, 1212.5]` / `[692.5, 688.0, 665.6, 768.8]` |
| `SwiGLU RF M=1 4096x8192` | 2243.2 us (29.9 GB/s) | 541.2 us (124.0 GB/s) | **4.15x** | 4/4 | 0-ULP | `[2243.2, 2270.1, 2232.6, 2243.2]` / `[537.8, 544.5, 546.9, 500.8]` |
| `SwiGLU RF M=4 4096x8192` | 2253.1 us (29.8 GB/s) | 845.8 us (79.3 GB/s) | **2.66x** | 4/4 | <=1-ULP (4/32768) | `[2252.4, 2256.6, 2253.7, 2242.0]` / `[849.0, 863.2, 842.6, 842.0]` |
| `SwiGLU RF M=8 4096x8192` | 2250.6 us (29.8 GB/s) | 1266.1 us (53.0 GB/s) | **1.78x** | 4/4 | <=1-ULP (3/65536) | `[2246.3, 2254.8, 2237.8, 2269.1]` / `[1268.6, 1301.1, 1263.2, 1263.6]` |
| `SwiGLU HINT8-g128 M=4 4096x8192` | 2349.7 us (28.6 GB/s) | 2118.7 us (31.7 GB/s) | **1.11x** | 4/4 | 0-ULP | `[2372.6, 2353.5, 2346.0, 2340.4]` / `[2139.9, 2126.1, 2111.4, 2109.4]` |
| `SwiGLU Inkling g256 M=4 2304x4608` | 1603.9 us (13.2 GB/s) | 794.2 us (26.7 GB/s) | **2.02x** | 4/4 | 0-ULP | `[1448.3, 1789.8, 1759.5, 1424.9]` / `[789.2, 799.1, 1003.5, 782.4]` |

*Note on Apple M2 Max <=1-ULP boundary elements:* On 4 of 14 shapes on Apple M2 Max (G14C B1), 1–4 elements out of 12,288–98,304 (`<=0.012%`) sit on a BF16 rounding midpoint where driver FMA contraction differs by 1 BF16 ULP (the exact behavior documented in `int8_matmul_naive.comp:120`). On AMD RX 9070 (RADV GFX1201), all 14/14 shapes are strict `0-ULP` bit-identical (`0` differing elements across all `690,176` tested outputs).

# TurboNAX-Adapted Subgroup-Cooperative `GatherInt8MatmulGemvOp` (MoE Decode / Small-Batch Verify) — Dual-GPU Verification Receipt

- **Date:** 2026-12-14
- **Attribution:** Adapted from David Tai's **TurboNAX** (`https://github.com/davidtai/turbonax`, Apache-2.0, `src/w8a8/hint8_gemv.metal`: zero-shmem subgroup-cooperative streaming int8/HINT8 GEMV).
- **Measured wheel provenance:** `mlx-omarchy 0.32.4.dev202612141114+ea6c20a` (`verified=match`, `core.cpython-314-aarch64-linux-gnu.so=sha256:bb56eabc4725e0fe`, `libmlx.so=sha256:fd012c66c2d13ae1`).
- **Hardware tested:** 1. **AMD Radeon RX 9070 (RADV GFX1201)**, Linux aarch64, Mesa 26.3.1 RADV; 2. **Apple M2 Max (G14C B1)**, Linux aarch64, Mesa 26.3.0-devel Borealis (Honeykrisp).
- **Exact-head CI:** `mergeable=MERGEABLE`, CI green on `ea6c20aa15c` at time of report.

## Root Cause & Fix

`fast::GatherInt8Matmul` at decode / speculative-verify row counts (`rows <= 64`, i.e. sorted top-k expert indices for `M = 1..8`) serialized distinct experts across `ceil(rows / 32)` M-tiles of the 32x64 / 128x128 cooperative-matrix kernels (`GatherInt8MatmulS8Coop16{,V2}Op`, `GatherInt8MatmulF32CoopOp`) or the portable `GatherInt8MatmulTileOp` fallback, leaving 95%+ of every tile padding-padded and reaching only `7.4–19 GB/s` (M2 Max) / `35–131 GB/s` (RX 9070).

**Fix:** `overlay/mlx/backend/omarchy/shaders/gather_int8_matmul_gemv.comp` (`GatherInt8MatmulGemvOp`), adapting `davidtai/turbonax` to Vulkan:
- 256 threads = 8 × 32-lane subgroups pinned via `kernel_subgroup32_workgroup` (`256u`), zero shared memory, zero workgroup barriers, streaming `uvec4` weight words once across each expert row.
- Grid: `gy` parallelizes across `rows` (each expert-token row runs concurrently across CUs/cores) and `gx` across `ceil(N / 16)` column subgroups (16 cols/WG, 2 cols/subgroup).
- Handles RF (`group == K`), sub-512 HINT8 (`group = 64/128/256` with `LPR = group / 16` full-32-lane coalesced bursts + ascending lane-0 `fma()` fold), and `group >= 512`, for both per-channel `ws [E, N]` and per-group `ws [E, N, K/group]` (bit0).
- Host wiring (`primitives.cpp`): default ON on measured parts (`RADV GFX1201` and Apple M2 Max `G14C`) for `1 <= rows <= 64`, guarded `uint32` vector offsets; `MLX_OMARCHY_GATHER_INT8_GEMV=0` kill switch and `=1` opt-in for any other subgroup32-capable GPU (e.g., Apple M5 Max G17C, M1 Max G13C, Intel Arc Pro B60).

## Live Unit & Non-Regression Tests (Wheel `+ea6c20a`)

- **AMD Radeon RX 9070 (RADV GFX1201):** `9/9 PASS` (`3.012s`) across `tests/test_gather_int8_matmul_gemv.py` (strict `0-ULP` vs `MLX_OMARCHY_GATHER_INT8_GEMV=0`, exact `GatherInt8MatmulGemvOp` kernel-ID trace verified, kill switch verified), `tests/test_gather_int8_matmul_s8coop16_v2.py` (zero regression), and `tests/test_int8_matmul_gemv_batch.py` (`#2383` non-regression).
- **Apple M2 Max (G14C B1):** `6/6 PASS` (`2.465s`) on `tests/test_gather_int8_matmul_gemv.py` + `tests/test_int8_matmul_gemv_batch.py` (strict `0-ULP`, exact kernel-ID trace, kill switch verified).

## Matched 4-Pair Interleaved ABBA Results

Protocol: 4 interleaved pairs (`A,B, B,A, A,B, B,A`) in fresh subprocesses per leg, 3 warmups + 16 timed dispatches with `mx.synchronize()`, comparing `old` (`MLX_OMARCHY_GATHER_INT8_GEMV=0`) vs `new` (default ON) on wheel `+ea6c20a`. Top-k expert indices: distinct sorted for `rows <= 8`, sorted with duplicate runs for `rows > 8`.

### 1. AMD Radeon RX 9070 (RADV GFX1201) — **56/56 Unanimous Zero-Overlap Wins (`1.81x–3.81x`), 14/14 Strict `0-ULP` (`0` differing outputs across all `353,184` tested outputs)**

| Shape | Old median (BW) | New median (BW) | Speedup | Pairs | Parity | Raw old / new (us) |
|---|---:|---:|---:|---:|---|---|
| `Qwen4 RF M=1 (r=8) up 1024x2048` | 401.6 us (41.8 GB/s) | 188.5 us (89.0 GB/s) | **2.13x** | 4/4 | 0-ULP | `[418.2, 400.2, 403.0, 394.9]` / `[177.8, 191.5, 189.1, 187.9]` |
| `Qwen4 RF M=2 (r=16) up 1024x2048` | 461.7 us (72.7 GB/s) | 194.0 us (173.0 GB/s) | **2.38x** | 4/4 | 0-ULP | `[392.6, 453.0, 470.4, 529.1]` / `[170.4, 191.4, 196.6, 217.1]` |
| `Qwen4 RF M=4 (r=32) up 1024x2048` | 706.6 us (95.0 GB/s) | 245.1 us (273.8 GB/s) | **2.88x** | 4/4 | 0-ULP | `[704.7, 708.5, 693.9, 733.2]` / `[240.1, 229.2, 260.7, 250.2]` |
| `Qwen4 RF M=8 (r=64) up 1024x2048` | 1192.4 us (112.6 GB/s) | 364.5 us (368.2 GB/s) | **3.27x** | 4/4 | 0-ULP | `[1197.0, 1199.5, 1187.8, 1178.8]` / `[371.9, 365.0, 358.6, 363.9]` |
| `Qwen4 g128 M=1 (r=8) up 1024x2048` | 565.9 us (29.6 GB/s) | 186.3 us (90.1 GB/s) | **3.04x** | 4/4 | 0-ULP | `[564.1, 568.9, 567.8, 538.1]` / `[186.6, 195.3, 185.9, 185.9]` |
| `Qwen4 g128 M=4 (r=32) up 1024x2048` | 894.3 us (75.0 GB/s) | 234.9 us (285.6 GB/s) | **3.81x** | 4/4 | 0-ULP | `[770.2, 873.4, 915.2, 1022.8]` / `[225.6, 224.8, 244.3, 260.8]` |
| `Qwen4 RF M=1 (r=8) dn 2048x1024` | 360.4 us (46.5 GB/s) | 199.1 us (84.3 GB/s) | **1.81x** | 4/4 | 0-ULP | `[342.5, 357.7, 363.2, 374.2]` / `[172.7, 206.2, 192.8, 205.4]` |
| `Qwen4 RF M=4 (r=32) dn 2048x1024` | 470.7 us (142.6 GB/s) | 244.4 us (274.6 GB/s) | **1.93x** | 4/4 | 0-ULP | `[389.9, 455.2, 486.3, 511.0]` / `[229.4, 230.8, 263.0, 258.0]` |
| `Inkling g256 M=1 (r=8) 1024x2304` | 538.9 us (35.0 GB/s) | 195.5 us (96.5 GB/s) | **2.76x** | 4/4 | 0-ULP | `[542.6, 529.5, 545.0, 535.2]` / `[194.5, 180.6, 196.5, 200.1]` |
| `Inkling g256 M=4 (r=32) 1024x2304` | 754.0 us (100.1 GB/s) | 230.4 us (327.6 GB/s) | **3.27x** | 4/4 | 0-ULP | `[750.7, 759.3, 754.9, 753.1]` / `[239.1, 230.8, 230.0, 230.1]` |
| `Inkling RF M=1 (r=8) 1024x2304` | 409.2 us (46.1 GB/s) | 184.3 us (102.4 GB/s) | **2.22x** | 4/4 | 0-ULP | `[409.7, 419.5, 408.6, 402.5]` / `[172.4, 185.4, 183.3, 216.4]` |
| `Inkling g256 M=2 (r=16) 2304x1024` | 464.3 us (81.3 GB/s) | 204.9 us (184.2 GB/s) | **2.27x** | 4/4 | 0-ULP | `[450.1, 454.0, 474.7, 507.6]` / `[203.8, 204.1, 206.4, 205.7]` |
| `Qwen1.5 g64 M=1 (r=4) 2816x2048` | 426.0 us (54.2 GB/s) | 185.7 us (124.3 GB/s) | **2.29x** | 4/4 | 0-ULP | `[429.8, 421.2, 425.3, 426.6]` / `[187.3, 174.3, 185.3, 186.0]` |
| `Qwen1.5 g64 M=4 (r=16) 2816x2048` | 706.5 us (130.6 GB/s) | 316.9 us (291.1 GB/s) | **2.23x** | 4/4 | 0-ULP | `[727.3, 698.9, 706.2, 706.7]` / `[326.4, 304.5, 320.3, 313.6]` |

### 2. Apple M2 Max (G14C B1) — **56/56 Unanimous Zero-Overlap Wins (`3.93x–13.43x`), 9/14 Strict `0-ULP`**

| Shape | Old median (BW) | New median (BW) | Speedup | Pairs | Parity | Raw old / new (us) |
|---|---:|---:|---:|---:|---|---|
| `Qwen4 RF M=1 (r=8) up 1024x2048` | 2273.8 us (7.4 GB/s) | 322.9 us (52.0 GB/s) | **7.04x** | 4/4 | 0-ULP | `[2277.1, 2259.4, 2276.7, 2270.9]` / `[318.2, 316.3, 328.2, 327.7]` |
| `Qwen4 RF M=2 (r=16) up 1024x2048` | 4135.3 us (8.1 GB/s) | 381.2 us (88.0 GB/s) | **10.85x** | 4/4 | 0-ULP | `[4120.1, 4150.5, 4156.3, 4102.3]` / `[395.1, 379.8, 378.6, 382.7]` |
| `Qwen4 RF M=4 (r=32) up 1024x2048` | 6769.2 us (9.9 GB/s) | 504.2 us (133.1 GB/s) | **13.43x** | 4/4 | 0-ULP | `[6800.5, 6749.7, 6762.6, 6775.9]` / `[499.8, 507.0, 512.5, 501.4]` |
| `Qwen4 RF M=8 (r=64) up 1024x2048` | 7069.7 us (19.0 GB/s) | 750.2 us (178.9 GB/s) | **9.42x** | 4/4 | 0-ULP | `[7062.0, 7050.6, 7077.4, 7155.8]` / `[750.9, 745.0, 749.4, 753.4]` |
| `Qwen4 g128 M=1 (r=8) up 1024x2048` | 2885.2 us (5.8 GB/s) | 366.1 us (45.8 GB/s) | **7.88x** | 4/4 | <=1U (1/8192) | `[2869.3, 2878.8, 2908.5, 2891.5]` / `[359.2, 372.1, 360.0, 374.4]` |
| `Qwen4 g128 M=4 (r=32) up 1024x2048` | 8861.5 us (7.6 GB/s) | 681.8 us (98.4 GB/s) | **13.00x** | 4/4 | <=1U (1/32768) | `[8875.3, 8864.0, 8859.0, 8851.0]` / `[682.9, 682.1, 679.1, 681.5]` |
| `Qwen4 RF M=1 (r=8) dn 2048x1024` | 1277.1 us (13.1 GB/s) | 325.3 us (51.6 GB/s) | **3.93x** | 4/4 | 0-ULP | `[1277.2, 1266.2, 1277.0, 1285.4]` / `[330.3, 300.2, 326.6, 324.0]` |
| `Qwen4 RF M=4 (r=32) dn 2048x1024` | 3578.3 us (18.8 GB/s) | 530.6 us (126.5 GB/s) | **6.74x** | 4/4 | 0-ULP | `[3569.9, 3551.1, 3586.8, 3592.2]` / `[532.3, 535.9, 528.8, 521.0]` |
| `Inkling g256 M=1 (r=8) 1024x2304` | 2806.6 us (6.7 GB/s) | 383.4 us (49.2 GB/s) | **7.32x** | 4/4 | 0-ULP | `[2805.2, 2808.1, 2800.1, 2838.7]` / `[379.3, 391.5, 376.4, 387.6]` |
| `Inkling g256 M=4 (r=32) 1024x2304` | 9317.8 us (8.1 GB/s) | 704.1 us (107.2 GB/s) | **13.23x** | 4/4 | <=1U (3/32768) | `[9318.2, 9345.9, 9316.2, 9317.4]` / `[698.6, 709.5, 714.1, 695.2]` |
| `Inkling RF M=1 (r=8) 1024x2304` | 2548.8 us (7.4 GB/s) | 340.3 us (55.5 GB/s) | **7.49x** | 4/4 | 0-ULP | `[2544.7, 2553.0, 2531.7, 2558.7]` / `[333.9, 346.7, 348.4, 333.0]` |
| `Inkling g256 M=2 (r=16) 2304x1024` | 2761.9 us (13.7 GB/s) | 484.6 us (77.9 GB/s) | **5.70x** | 4/4 | <=1U (3/36864) | `[2742.4, 2761.7, 2762.1, 2767.4]` / `[495.3, 483.2, 486.0, 480.4]` |
| `Qwen1.5 g64 M=1 (r=4) 2816x2048` | 2028.9 us (11.4 GB/s) | 477.4 us (48.3 GB/s) | **4.25x** | 4/4 | 0-ULP | `[2077.4, 2024.4, 1987.1, 2033.3]` / `[476.9, 452.4, 477.9, 478.6]` |
| `Qwen1.5 g64 M=4 (r=16) 2816x2048` | 6896.3 us (13.4 GB/s) | 1036.1 us (89.1 GB/s) | **6.66x** | 4/4 | <=1U (6/45056) | `[6893.8, 6931.8, 6878.6, 6898.9]` / `[1041.8, 1034.5, 1032.5, 1037.7]` |

*Note on Apple M2 Max <=1-ULP boundary elements:* On 5/14 shapes on Apple M2 Max (G14C B1), `1–6` elements out of `8,192–45,056` (`<=0.019%`) sit on BF16 rounding midpoints where driver FMA contraction differs by `<=1` BF16 ULP (the exact behavior documented in `int8_matmul_naive.comp:120`). On AMD RX 9070 (RADV GFX1201), all 14/14 shapes are strict `0-ULP` bit-identical.

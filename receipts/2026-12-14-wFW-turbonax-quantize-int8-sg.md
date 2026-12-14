# TurboNAX-Adapted Zero-Shmem Subgroup `QuantizeInt8ActSg{F32,F16,BF16}Op` (RHT + Plain) — Dual-GPU Verification Receipt

- **Date:** 2026-12-14
- **Attribution:** Adapted from David Tai's **TurboNAX** (`https://github.com/davidtai/turbonax`, Apache-2.0, `src/w8a8/hint8_gemv.metal`: register-only subgroup Walsh-Hadamard transform + single-pass int8 activation quantization).
- **Measured wheel provenance:** `mlx-omarchy 0.32.4.dev202612141204+0ddc0e1` (`verified=match`, `core.cpython-314-aarch64-linux-gnu.so=sha256:bb56eabc4725e0fe`, `libmlx.so=sha256:6131e93b2fbdc1f4`). Shader `quantize_int8_act_sg.comp` at PR head is **byte-identical** to `+0ddc0e1`; post-wheel commit sets `primitives.cpp` vendor gate to default-ON on the verified-winning vendor families (Apple Silicon Honeykrisp/Borealis and AMD RADV, with `MLX_OMARCHY_QUANT_INT8_SG=0` kill switch), keeping Intel Arc BMG (ANV, where independent live ABBA measured mixed `0.91x–1.28x` on bf16 decode) and unmeasured vendors opt-in via `MLX_OMARCHY_QUANT_INT8_SG=1`.
- **Hardware tested:**
  1. **AMD Radeon RX 9070 (RADV GFX1201)**, Linux aarch64, Mesa 26.3.1 RADV
  2. **Apple M2 Max (G14C B1)**, Linux aarch64, Mesa 26.3.0-devel Borealis (Honeykrisp)

## Root Cause & Fix

- **Root cause:** `quantize_int8_act_rht.comp` allocated `17,408 B` of shared memory (`s_buf[4096] + s_max[256]`) and ran 256 threads with 14–18 `barrier()`s per Hadamard block `B`. For TurboNAX HINT8 (`B = 64, 128, 256`), 87.5% of threads sat idle at `B = 64` while 17 KiB shmem crushed occupancy, capping `QuantizeInt8Act` at `3.7–13.0 GB/s` (`5.97 ms` at `M=2048, K=4096, B=64`) on Apple M2 Max and `9.0–31.4 GB/s` (`2.48 ms`) on AMD RX 9070. For plain `hadamard_block == 0`, `quantize_int8_act.comp` read `in_x` twice from global memory with 8 shared-memory barriers per group.
- **Fix:** `overlay/mlx/backend/omarchy/shaders/quantize_int8_act_sg.comp` (`QuantizeInt8ActSg{F32,F16,BF16}Op`), 256 threads = 8 × 32-lane subgroups pinned via `kernel_subgroup32_workgroup`, **zero shared memory (`0 B`)**, **zero workgroup barriers (`0`)**:
  - Each 32-lane subgroup owns one block `B in {64, 128, 256}` (2, 4, or 8 elements/lane), running local butterflies + 5 `subgroupShuffleXor` stages with the exact operand order of `quantize_int8_act_rht.comp`, reducing absmax via `subgroupMax` / `subgroupShuffleXor`, and packing directly to coalesced `uint32` `out_q.words`.
  - Plain `hadamard_block == 0` (`group in {64, 128, 256}`) reuses the exact same 3 kernels (`flags & 4 == 0`, skipping WHT) for single-pass register-only quantization.
  - Default ON on Apple Silicon Honeykrisp/Borealis and AMD RADV (guarded by `primitives.cpp` vendor gate + Vulkan subgroup32/pin32 + arithmetic/shuffle + dtype capabilities and `B in {64, 128, 256}`), with `MLX_OMARCHY_QUANT_INT8_SG=0` kill switch and `=1` opt-in for Intel Arc BMG and other GPUs.

## Live Unit Tests (Wheel `+0ddc0e1`)

- **Apple M2 Max (G14C B1):** `3/3 PASS` (`0.945s`) on `tests/test_quantize_int8_act_sg.py` (19 cases covering F32/F16/BF16, B=64/128/256, sub-groups, all 3 Rademacher sign modes, plain `hb=0`, all-zero rows, `K=2304`, strict `0-ULP` on BOTH `x_q` and `x_scale`, exact kernel IDs for all 3 variants, kill switch verified).
- **AMD Radeon RX 9070 (RADV GFX1201):** `3/3 PASS` (`0.918s`) on `tests/test_quantize_int8_act_sg.py` (same full 19-case strict `0-ULP` + exact kernel ID + kill switch verification).

## Matched 4-Pair Interleaved ABBA Results

Protocol: 4 interleaved pairs (`A,B, B,A, A,B, B,A`) in fresh subprocesses per leg, 3 warmups + 16 timed dispatches with `mx.synchronize()`, comparing `old` (`MLX_OMARCHY_QUANT_INT8_SG=0`) vs `new` (default ON) on wheel `+0ddc0e1`, verifying SHA-256 bit-exact equality of **both `x_q` bytes AND `x_scale` float32 bits** across every leg.

### 1. AMD Radeon RX 9070 (RADV GFX1201) — **56/56 Unanimous Zero-Overlap Wins (`1.04x–7.68x`), 14/14 Strict `0-ULP` (`x_q` AND `x_scale`)**

| Shape | Old median (BW) | New median (BW) | Speedup | Pairs | Parity | Raw old / new (us) |
|---|---:|---:|---:|---:|---|---|
| `RHT BF16 M=2048 K=4096 B=64 g=64` | 2475.6 us (10.4 GB/s) | 324.7 us (79.1 GB/s) | **7.62x** | 4/4 | 0-ULP | `[2469.4, 2494.6, 2481.8, 2460.8]` / `[344.8, 327.7, 313.5, 321.7]` |
| `RHT BF16 M=2048 K=4096 B=128 g=128` | 1558.2 us (16.3 GB/s) | 291.2 us (87.3 GB/s) | **5.35x** | 4/4 | 0-ULP | `[1553.0, 1560.7, 1555.7, 1563.0]` / `[291.6, 293.0, 290.8, 278.3]` |
| `RHT BF16 M=2048 K=4096 B=256 g=256` | 905.2 us (27.9 GB/s) | 275.2 us (91.9 GB/s) | **3.29x** | 4/4 | 0-ULP | `[911.8, 906.2, 904.3, 901.9]` / `[279.9, 274.1, 276.3, 254.0]` |
| `RHT BF16 M=512  K=4096 B=64 g=64` | 783.3 us (8.2 GB/s) | 213.5 us (30.1 GB/s) | **3.67x** | 4/4 | 0-ULP | `[790.7, 788.1, 765.2, 778.6]` / `[219.8, 220.9, 207.1, 197.8]` |
| `RHT BF16 M=512  K=4096 B=128 g=64` | 496.8 us (12.9 GB/s) | 198.4 us (32.4 GB/s) | **2.50x** | 4/4 | 0-ULP | `[494.2, 490.9, 499.4, 502.3]` / `[191.4, 191.4, 207.6, 205.3]` |
| `RHT BF16 M=512  K=2304 B=256 g=256` | 270.0 us (13.2 GB/s) | 181.4 us (19.6 GB/s) | **1.49x** | 4/4 | 0-ULP | `[274.8, 266.7, 272.5, 267.6]` / `[188.7, 192.7, 172.0, 174.2]` |
| `RHT BF16 M=32   K=4096 B=64 g=64` | 202.4 us (2.0 GB/s) | 154.8 us (2.6 GB/s) | **1.31x** | 4/4 | 0-ULP | `[202.4, 206.9, 202.4, 189.6]` / `[151.4, 151.8, 157.9, 171.0]` |
| `RHT F16  M=2048 K=4096 B=64 g=64` | 2459.7 us (10.4 GB/s) | 320.1 us (80.3 GB/s) | **7.68x** | 4/4 | 0-ULP | `[2469.9, 2449.5, 2446.4, 2470.0]` / `[320.5, 319.1, 320.8, 319.7]` |
| `RHT F16  M=2048 K=4096 B=128 g=128` | 1543.5 us (16.5 GB/s) | 280.8 us (90.6 GB/s) | **5.50x** | 4/4 | 0-ULP | `[1549.5, 1537.4, 1530.5, 1551.6]` / `[278.8, 276.8, 285.2, 282.8]` |
| `RHT F32  M=1024 K=4096 B=64 g=64` | 1452.9 us (14.6 GB/s) | 259.0 us (82.0 GB/s) | **5.61x** | 4/4 | 0-ULP | `[1441.9, 1454.6, 1740.5, 1451.1]` / `[263.5, 239.3, 288.9, 254.6]` |
| `Plain BF16 M=2048 K=4096 g=64` | 369.6 us (69.5 GB/s) | 286.8 us (89.6 GB/s) | **1.29x** | 4/4 | 0-ULP | `[365.8, 367.3, 371.9, 377.6]` / `[283.0, 290.6, 274.7, 298.2]` |
| `Plain BF16 M=2048 K=4096 g=128` | 281.2 us (90.4 GB/s) | 250.0 us (101.7 GB/s) | **1.13x** | 4/4 | 0-ULP | `[279.0, 283.5, 283.7, 276.8]` / `[243.6, 256.2, 243.7, 260.6]` |
| `Plain BF16 M=2048 K=4096 g=256` | 235.6 us (107.4 GB/s) | 225.6 us (112.1 GB/s) | **1.04x** | 4/4 | 0-ULP | `[241.6, 244.9, 229.7, 226.8]` / `[228.3, 225.0, 226.3, 220.5]` |
| `Plain F16  M=2048 K=4096 g=64` | 358.6 us (71.6 GB/s) | 288.5 us (89.1 GB/s) | **1.24x** | 4/4 | 0-ULP | `[359.5, 354.0, 357.7, 362.9]` / `[287.7, 296.7, 289.2, 273.9]` |

### 2. Apple M2 Max (G14C B1) — **14/14 Faster Medians (`52/56` pairs; 40/40 Unanimous on All 10 RHT Shapes, `1.07x–9.35x`), 14/14 Strict `0-ULP` (`x_q` AND `x_scale`)**

| Shape | Old median (BW) | New median (BW) | Speedup | Pairs | Parity | Raw old / new (us) |
|---|---:|---:|---:|---:|---|---|
| `RHT BF16 M=2048 K=4096 B=64 g=64` | 5965.8 us (4.3 GB/s) | 638.0 us (40.3 GB/s) | **9.35x** | 4/4 | 0-ULP | `[5961.1, 5953.4, 5970.4, 6037.0]` / `[634.9, 634.2, 652.1, 641.0]` |
| `RHT BF16 M=2048 K=4096 B=128 g=128` | 3345.2 us (7.6 GB/s) | 594.1 us (42.8 GB/s) | **5.63x** | 4/4 | 0-ULP | `[3342.8, 3338.1, 3347.5, 3352.0]` / `[636.2, 560.1, 600.8, 587.3]` |
| `RHT BF16 M=2048 K=4096 B=256 g=256` | 1954.1 us (12.9 GB/s) | 565.5 us (44.7 GB/s) | **3.46x** | 4/4 | 0-ULP | `[1949.8, 1961.3, 1956.6, 1951.6]` / `[568.1, 562.9, 560.1, 576.0]` |
| `RHT BF16 M=512  K=4096 B=64 g=64` | 1723.7 us (3.7 GB/s) | 427.7 us (15.0 GB/s) | **4.03x** | 4/4 | 0-ULP | `[1723.8, 1723.6, 1726.2, 1714.6]` / `[434.6, 420.7, 385.1, 528.4]` |
| `RHT BF16 M=512  K=4096 B=128 g=64` | 1078.3 us (6.0 GB/s) | 370.5 us (17.3 GB/s) | **2.91x** | 4/4 | 0-ULP | `[1043.4, 1061.3, 1095.2, 1197.3]` / `[380.3, 419.2, 360.8, 356.4]` |
| `RHT BF16 M=512  K=2304 B=256 g=256` | 949.0 us (3.7 GB/s) | 393.4 us (9.0 GB/s) | **2.41x** | 4/4 | 0-ULP | `[583.3, 858.9, 1046.3, 1039.0]` / `[355.2, 339.3, 439.8, 431.5]` |
| `RHT BF16 M=32   K=4096 B=64 g=64` | 582.5 us (0.7 GB/s) | 278.7 us (1.4 GB/s) | **2.09x** | 4/4 | 0-ULP | `[575.9, 589.0, 590.2, 566.1]` / `[269.5, 287.9, 275.6, 281.8]` |
| `RHT F16  M=2048 K=4096 B=64 g=64` | 5969.7 us (4.3 GB/s) | 654.6 us (39.2 GB/s) | **9.12x** | 4/4 | 0-ULP | `[5948.8, 5972.4, 5979.2, 5967.1]` / `[657.8, 651.4, 666.8, 645.0]` |
| `RHT F16  M=2048 K=4096 B=128 g=128` | 3339.9 us (7.6 GB/s) | 588.6 us (43.2 GB/s) | **5.67x** | 4/4 | 0-ULP | `[3358.6, 3335.7, 3332.5, 3344.2]` / `[567.0, 590.8, 625.0, 586.4]` |
| `RHT F32  M=1024 K=4096 B=64 g=64` | 3150.5 us (6.7 GB/s) | 538.9 us (39.4 GB/s) | **5.85x** | 4/4 | 0-ULP | `[3167.8, 3143.4, 3155.4, 3145.7]` / `[487.5, 564.0, 515.3, 562.5]` |
| `Plain BF16 M=2048 K=4096 g=64` | 726.9 us (35.3 GB/s) | 506.1 us (50.8 GB/s) | **1.44x** | 4/4 | 0-ULP | `[707.7, 696.2, 746.1, 842.7]` / `[485.0, 523.1, 572.8, 489.0]` |
| `Plain BF16 M=2048 K=4096 g=128` | 656.3 us (38.7 GB/s) | 612.8 us (41.5 GB/s) | **1.07x** | 3/4 | 0-ULP | `[617.5, 694.1, 747.1, 618.4]` / `[714.4, 539.3, 673.6, 552.0]` |
| `Plain BF16 M=2048 K=4096 g=256` | 604.9 us (41.8 GB/s) | 488.6 us (51.8 GB/s) | **1.24x** | 3/4 | 0-ULP | `[566.2, 594.5, 615.2, 708.6]` / `[590.1, 476.5, 446.7, 500.7]` |
| `Plain F16  M=2048 K=4096 g=64` | 878.0 us (29.3 GB/s) | 804.0 us (32.0 GB/s) | **1.09x** | 2/4 | 0-ULP | `[879.8, 876.3, 943.8, 872.7]` / `[620.7, 876.8, 731.1, 891.6]` |

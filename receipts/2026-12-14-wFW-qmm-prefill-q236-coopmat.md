# Q2 / Q3 / Q6 Cooperative-Matrix Prefill (Coopmat16 V2 + Coopmat8 F32) — Dual-GPU Verification Receipt

- **Date:** 2026-12-14
- **Measured wheel provenance:** `mlx-omarchy 0.32.4.dev202612141220+856db7a` (`verified=match`, `core.cpython-314-aarch64-linux-gnu.so=sha256:bb56eabc4725e0fe`, `libmlx.so=sha256:0ed02ea96fc7b729`). All production code and tests at PR head are **byte-identical** to `+856db7a` (final commit adds only this receipt).
- **Hardware tested:**
  1. **AMD Radeon RX 9070 (RADV GFX1201)**, Linux aarch64, Mesa 26.3.1 RADV
  2. **Apple M2 Max (G14C B1)**, Linux aarch64, Mesa 26.3.0-devel Borealis (Honeykrisp)

## Root Cause & Fix

- **Root cause:** Prior cooperative-matrix QMM prefill kernels (`qmm_prefill_coopmat16_nax_v2_bf16.comp` and `qmm_coopmat.comp`) only admitted `bits == 4 || bits == 8`. All 6-bit, 3-bit, and 2-bit MLX models fell back to scalar `qmm_tile.comp` during prefill (`0.6–0.8 TF/s` / `20–27 ms` on Apple M2 Max; `1.1–1.5 TF/s` / `11–15 ms` on AMD RX 9070 at `M=512, 4096x4096`).
- **Fix:**
  1. **Coopmat16 V2 (`qmm_prefill_coopmat16_nax_v2_bf16.comp` -> `QmmPrefillQ{2,3,6}Coopmat16NaxV2M128K32{BF16,F16}`, 6 kernels):** Extends the 16x16x16 `M128xN128xK32` cooperative-matrix prefill shader to `QMM_BITS in {2, 3, 6}` (exact word-aligned 32-element K tiles: 2, 3, and 6 `uint32` words/tile; zero change to Q4/Q8 SPIR-V, verified byte-identical). Covers `group_size in {32, 64, 128}`, arbitrary ragged `M/N`, and 3D batched weights on AMD RADV GFX1201 and Apple M5 Max G17C NAX.
  2. **Coopmat8 F32 (`qmm_coopmat_q236.comp` -> `QmmPrefillCoopmat{F16,BF16X32}Q{2,3,6}`, 6 kernels):** Standalone 8x8x8 f32 cooperative-matrix prefill shader for `QBITS in {2, 3, 6}` with runtime `group_size in {32, 64, 128}`, bank-conflict-padded f32 LDS, and exact ascending-K f32 accumulation (leaves `qmm_coopmat.comp` untouched so all pinned Q4/Q8 fused-parity digests remain unchanged).
  3. **Default ON** with existing `MLX_OMARCHY_NO_COOPMAT=1` and `MLX_OMARCHY_NAX_V2=0` kill switches.

## Live Unit Tests (Wheel `+856db7a`)

- **AMD Radeon RX 9070 (RADV GFX1201):** `3/3 PASS` (`1.808s`) on `tests/test_qmm_prefill_q236_coopmat.py` (11 cases across Q2/Q3/Q6, g=32/64/128, BF16+F16, ragged M/N, K=2304, 3D batched weights, exact kernel IDs verified for all 6 Coopmat16 V2 kernels, kill switch verified).
- **Apple M2 Max (G14C B1):** `3/3 PASS` (`1.710s`) on `tests/test_qmm_prefill_q236_coopmat.py` (same 11 cases, exact kernel IDs verified for all 6 Coopmat8 kernels, kill switch verified).

## Matched 4-Pair Interleaved ABBA Results

Protocol: 4 interleaved pairs (`A,B, B,A, A,B, B,A`) in fresh subprocesses per leg, 2 warmups + 8 timed dispatches with `mx.synchronize()`, comparing `old` (`MLX_OMARCHY_NO_COOPMAT=1`, prior scalar `qmm_tile.comp` route for Q2/Q3/Q6) vs `new` (default ON) on wheel `+856db7a`.

### 1. AMD Radeon RX 9070 (RADV GFX1201) — **48/48 Unanimous Zero-Overlap Wins (`8.15x–16.98x`, up to `20.8 TF/s`)**

| Shape | Old median (TF/s) | New median (TF/s) | Speedup | Pairs | Parity vs f32 tile | Raw old / new (us) |
|---|---:|---:|---:|---:|---|---|
| `Q6 g64 BF16 M=512 4096x4096` | 14151.0 us (1.2 TF/s) | 904.7 us (19.0 TF/s) | **15.64x** | 4/4 | `max_abs=0.1250` | `[12834.0, 14167.4, 14134.6, 14171.3]` / `[923.3, 893.1, 879.6, 916.2]` |
| `Q6 g128 BF16 M=512 4096x4096` | 14131.2 us (1.2 TF/s) | 883.0 us (19.5 TF/s) | **16.00x** | 4/4 | `max_abs=0.1250` | `[14168.6, 14127.1, 14104.1, 14135.2]` / `[892.0, 864.6, 883.7, 882.3]` |
| `Q6 g64 F16  M=512 4096x4096` | 14028.0 us (1.2 TF/s) | 826.2 us (20.8 TF/s) | **16.98x** | 4/4 | `max_abs=0.0156` | `[14059.7, 14028.3, 14027.7, 14024.6]` / `[857.3, 821.0, 809.6, 831.5]` |
| `Q6 g64 BF16 M=128 4096x12288` | 11128.5 us (1.2 TF/s) | 1089.7 us (11.8 TF/s) | **10.21x** | 4/4 | `max_abs=0.1250` | `[11205.9, 11105.0, 11139.0, 11118.0]` / `[1309.4, 1021.3, 1055.8, 1123.6]` |
| `Q3 g64 BF16 M=512 4096x4096` | 15161.1 us (1.1 TF/s) | 1037.7 us (16.6 TF/s) | **14.61x** | 4/4 | `max_abs=0.1250` | `[15216.8, 15165.0, 15157.2, 15134.6]` / `[1077.2, 1042.2, 1033.2, 1017.7]` |
| `Q3 g32 BF16 M=512 4096x4096` | 15197.7 us (1.1 TF/s) | 1061.9 us (16.2 TF/s) | **14.31x** | 4/4 | `max_abs=0.1250` | `[15204.8, 15199.3, 15179.8, 15196.1]` / `[1066.6, 1060.6, 1063.2, 1060.2]` |
| `Q3 g64 F16  M=512 4096x4096` | 15056.3 us (1.1 TF/s) | 914.1 us (18.8 TF/s) | **16.47x** | 4/4 | `max_abs=0.0156` | `[15107.6, 15082.5, 15012.3, 15030.1]` / `[895.4, 923.5, 912.4, 915.8]` |
| `Q3 g64 BF16 M=128 4096x12288` | 11888.4 us (1.1 TF/s) | 1122.4 us (11.5 TF/s) | **10.59x** | 4/4 | `max_abs=0.1250` | `[11856.5, 11647.8, 12114.1, 11920.2]` / `[1296.0, 1086.5, 1158.3, 1071.3]` |
| `Q2 g64 BF16 M=512 4096x4096` | 11125.5 us (1.5 TF/s) | 883.0 us (19.5 TF/s) | **12.60x** | 4/4 | `max_abs=0.0625` | `[11137.6, 11113.4, 11159.1, 11099.9]` / `[893.2, 882.7, 876.5, 883.4]` |
| `Q2 g32 F16  M=512 4096x4096` | 11097.1 us (1.5 TF/s) | 850.5 us (20.2 TF/s) | **13.05x** | 4/4 | `max_abs=0.0078` | `[11106.2, 11087.9, 11081.1, 11138.4]` / `[857.8, 859.1, 831.2, 843.2]` |
| `Q2 g64 BF16 M=128 4096x12288` | 9053.1 us (1.4 TF/s) | 1111.1 us (11.6 TF/s) | **8.15x** | 4/4 | `max_abs=0.0625` | `[9095.4, 9039.3, 9066.9, 8955.1]` / `[1329.7, 1022.1, 1171.0, 1051.1]` |
| `Q6 g64 BF16 M=512 Inkling 2304x4608` | 9094.8 us (1.2 TF/s) | 695.8 us (15.6 TF/s) | **13.07x** | 4/4 | `max_abs=0.0625` | `[9180.6, 9086.6, 9102.9, 9084.4]` / `[737.2, 696.5, 695.1, 628.9]` |

*Note:* RX 9070 uses 16x16x16 `bf16`/`f16` operand MMA (rounding dequantized weights to `bf16`/`f16` before `coopMatMulAdd`, identical to the shipped Q4/Q8 V2 route and Apple Metal's `QuantizedBlockLoader`), producing `max_abs <= 0.125` (BF16) / `<= 0.0156` (F16) vs f32-dequant `qmm_tile.comp` across `K=4096` dot products.

### 2. Apple M2 Max (G14C B1) — **48/48 Unanimous Zero-Overlap Wins (`5.59x–7.03x`), 12/12 Strict `0-ULP` Bit-Identical to Scalar `qmm_tile.comp`**

| Shape | Old median (TF/s) | New median (TF/s) | Speedup | Pairs | Parity vs scalar tile | Raw old / new (us) |
|---|---:|---:|---:|---:|---|---|
| `Q6 g64 BF16 M=512 4096x4096` | 27087.2 us (0.6 TF/s) | 3867.3 us (4.4 TF/s) | **7.00x** | 4/4 | **0-ULP** | `[27089.4, 27084.9, 27081.6, 27112.8]` / `[3828.6, 3879.1, 3855.5, 4045.7]` |
| `Q6 g128 BF16 M=512 4096x4096` | 27168.5 us (0.6 TF/s) | 3865.4 us (4.4 TF/s) | **7.03x** | 4/4 | **0-ULP** | `[27221.3, 27158.8, 27176.3, 27160.7]` / `[3860.3, 3855.0, 3870.6, 3926.9]` |
| `Q6 g64 F16  M=512 4096x4096` | 26950.4 us (0.6 TF/s) | 3880.1 us (4.4 TF/s) | **6.95x** | 4/4 | **0-ULP** | `[26985.0, 26939.2, 26944.1, 26956.6]` / `[3851.2, 3905.3, 3865.9, 3894.3]` |
| `Q6 g64 BF16 M=128 4096x12288` | 20661.5 us (0.6 TF/s) | 3137.9 us (4.1 TF/s) | **6.58x** | 4/4 | **0-ULP** | `[20661.9, 20661.2, 20664.9, 20641.4]` / `[3136.8, 3153.2, 3111.9, 3138.9]` |
| `Q3 g64 BF16 M=512 4096x4096` | 27343.9 us (0.6 TF/s) | 3922.0 us (4.4 TF/s) | **6.97x** | 4/4 | **0-ULP** | `[27344.6, 27343.2, 27361.1, 27331.9]` / `[3921.5, 3882.9, 3933.9, 3922.4]` |
| `Q3 g32 BF16 M=512 4096x4096` | 27357.4 us (0.6 TF/s) | 3932.2 us (4.4 TF/s) | **6.96x** | 4/4 | **0-ULP** | `[27342.0, 27372.9, 27334.6, 27375.3]` / `[3936.1, 4164.4, 3928.3, 3924.6]` |
| `Q3 g64 F16  M=512 4096x4096` | 27129.1 us (0.6 TF/s) | 4030.1 us (4.3 TF/s) | **6.73x** | 4/4 | **0-ULP** | `[27137.9, 27164.5, 27120.3, 27116.5]` / `[4039.4, 4024.8, 4021.0, 4035.4]` |
| `Q3 g64 BF16 M=128 4096x12288` | 20759.8 us (0.6 TF/s) | 3158.3 us (4.1 TF/s) | **6.57x** | 4/4 | **0-ULP** | `[20769.5, 20750.0, 20772.2, 20737.7]` / `[3158.8, 3176.3, 3150.5, 3157.7]` |
| `Q2 g64 BF16 M=512 4096x4096` | 20412.9 us (0.8 TF/s) | 3488.0 us (4.9 TF/s) | **5.85x** | 4/4 | **0-ULP** | `[20401.5, 20413.8, 20412.0, 20417.5]` / `[3523.9, 3494.5, 3481.5, 3468.6]` |
| `Q2 g32 F16  M=512 4096x4096` | 20271.1 us (0.8 TF/s) | 3598.2 us (4.8 TF/s) | **5.63x** | 4/4 | **0-ULP** | `[20272.6, 20248.7, 20270.9, 20271.3]` / `[3608.4, 3651.7, 3588.0, 3584.0]` |
| `Q2 g64 BF16 M=128 4096x12288` | 15474.6 us (0.8 TF/s) | 2770.3 us (4.7 TF/s) | **5.59x** | 4/4 | **0-ULP** | `[15477.3, 15453.2, 15480.5, 15472.0]` / `[2771.6, 2768.9, 2802.1, 2766.5]` |
| `Q6 g64 BF16 M=512 Inkling 2304x4608` | 17007.5 us (0.6 TF/s) | 2527.5 us (4.3 TF/s) | **6.73x** | 4/4 | **0-ULP** | `[17016.5, 16998.4, 17033.6, 16987.5]` / `[2838.6, 2522.0, 2509.3, 2533.1]` |

# Dense FP4/FP8 Cooperative-Matrix Prefill V2 (`QmmPrefill{Nvfp4,Mxfp4,Mxfp8}Coopmat16NaxV2M128K32{BF16,F16}`) — Hardware Verification Receipt

- **Date:** 2026-12-13
- **Measured exact-head wheel:** `mlx-omarchy 0.32.4.dev202612140550+0ae65f6` (`core.cpython-314-aarch64-linux-gnu.so=sha256:bb56eabc4725e0fe`, `libmlx.so=sha256:ef0a977c888cd6d7`, `verified=match`)
- **Hardware / driver:** AMD Radeon RX 9070 (RADV GFX1201), Mesa `26.3.1-arch1.3` (pin32 wave64 WMMA)
- **Non-coopmat16 device safety check:** Apple M2 Max (G14C B1), Mesa `26.3.0-devel` (Borealis / Honeykrisp) — clean skip (`tests/test_qmm_prefill_fp_nax_v2.py` 2 pass + 1 hardware skip, `0.476s`).
- **Commit delta after measured wheel `0ae65f6`:** Receipt-only commit (zero shader, C++, or test delta vs measured wheel `+0ae65f6`).

## 1. Shader Validation & Live Parity (`+0ae65f6`)

- **SPIR-V compilation & validation:** All 6 variants (`{nvfp4, mxfp4, mxfp8}` × `{bf16, f16}`) compiled with `glslc --target-env=vulkan1.3` and validated with `spirv-val --target-env vulkan1.3` (`rc=0`).
- **AMD Radeon RX 9070 (`tests/test_qmm_prefill_fp_nax_v2.py`): 3/3 PASS (`1.626s`):**
  - Exact V2 dispatch verified across all 6 kernels (`M=137, N=193` ragged, `M=19`, 3D batched `batch=2`, and large `e8m0` scale `>65504` stress cases for F16 MXFP4/MXFP8 confirming zero fp16 overflow via deferred fp32 scaling), plus exact V1 fallback under `MLX_OMARCHY_QMM_FP_NAX_V2=0`.
  - **Strict 0-ULP bit-identity** (`u16` exact equality) against V1 `QmmPrefillFpCoopmat16Nax{BF16,F16}` across all 11 live test cases, with `0` nonfinite values and `rel_err < 0.02` against independent `float64` reference.

## 2. AMD Radeon RX 9070 — 4-Pair Interleaved ABBA (`MLX_OMARCHY_QMM_FP_NAX_V2=0` V1 vs `=1` V2, `+0ae65f6`)

Every pair runs interleaved in fresh warm-clocked subprocesses (`old->new` even pairs, `new->old` odd pairs), 4 warmups, `8–16` batched eval reps. **22/22 shapes, 88/88 unanimous zero-overlap pairs, 22/22 `max_ulp = 0` on sampled output prefixes:**

| Shape | V1 (`=0`) median | V1 TFLOP/s | **V2 (`=1`) median** | **V2 TFLOP/s** | **Speedup** | Pairs | `max_ulp` | Raw old (us) | Raw new (us) |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| `BF16 NVFP4 M16 4096x4096` | `144.2 us` | `3.72` | **`115.8 us`** | **`4.64`** | **`1.25x`** | 4/4 | 0 | `[145.2, 178.7, 141.9, 143.2]` | `[113.4, 129.5, 118.1, 110.7]` |
| `BF16 NVFP4 M32 4096x4096` | `194.8 us` | `5.51` | **`122.4 us`** | **`8.77`** | **`1.59x`** | 4/4 | 0 | `[191.7, 190.2, 197.9, 245.8]` | `[123.2, 116.8, 121.5, 139.2]` |
| `BF16 NVFP4 M64 4096x4096` | `377.8 us` | `5.68` | **`162.5 us`** | **`13.21`** | **`2.32x`** | 4/4 | 0 | `[379.3, 376.3, 376.0, 393.3]` | `[166.2, 168.8, 157.4, 158.8]` |
| `BF16 NVFP4 M128 4096x4096` | `630.7 us` | `6.81` | **`233.1 us`** | **`18.42`** | **`2.71x`** | 4/4 | 0 | `[542.8, 678.6, 582.8, 680.0]` | `[234.0, 232.2, 229.5, 240.7]` |
| `BF16 NVFP4 M256 4096x4096` | `918.5 us` | `9.35` | **`360.3 us`** | **`23.84`** | **`2.55x`** | 4/4 | 0 | `[923.4, 1074.9, 902.6, 913.6]` | `[364.7, 352.6, 359.5, 361.0]` |
| `BF16 NVFP4 M512 4096x4096` | `1701.2 us` | `10.10` | **`500.1 us`** | **`34.35`** | **`3.40x`** | 4/4 | 0 | `[1718.9, 1712.5, 1689.8, 1688.6]` | `[497.1, 503.1, 492.8, 511.6]` |
| `BF16 NVFP4 M512 2304x6912` | `1677.9 us` | `9.72` | **`526.3 us`** | **`30.99`** | **`3.19x`** | 4/4 | 0 | `[1680.0, 1693.0, 1675.3, 1675.8]` | `[515.8, 526.7, 526.9, 525.8]` |
| `BF16 MXFP4 M128 4096x4096` | `671.1 us` | `6.40` | **`200.3 us`** | **`21.44`** | **`3.35x`** | 4/4 | 0 | `[512.9, 679.4, 675.6, 666.6]` | `[186.1, 189.5, 223.9, 211.2]` |
| `BF16 MXFP4 M256 4096x4096` | `915.9 us` | `9.38` | **`348.1 us`** | **`24.67`** | **`2.63x`** | 4/4 | 0 | `[1024.1, 916.2, 915.6, 888.6]` | `[294.8, 347.1, 363.0, 349.1]` |
| `BF16 MXFP4 M512 4096x4096` | `1698.4 us` | `10.12` | **`514.9 us`** | **`33.37`** | **`3.30x`** | 4/4 | 0 | `[1691.2, 1717.0, 1684.4, 1705.7]` | `[509.4, 533.0, 520.4, 502.4]` |
| `BF16 MXFP8 M128 4096x4096` | `496.8 us` | `8.64` | **`185.6 us`** | **`23.14`** | **`2.68x`** | 4/4 | 0 | `[491.8, 488.0, 501.9, 503.4]` | `[188.4, 174.9, 182.9, 195.7]` |
| `BF16 MXFP8 M256 4096x4096` | `891.9 us` | `9.63` | **`308.1 us`** | **`27.88`** | **`2.89x`** | 4/4 | 0 | `[901.3, 877.6, 882.6, 1092.0]` | `[357.0, 322.9, 285.8, 293.4]` |
| `BF16 MXFP8 M512 4096x4096` | `1636.2 us` | `10.50` | **`504.8 us`** | **`34.04`** | **`3.24x`** | 4/4 | 0 | `[1636.4, 1635.9, 1631.8, 1748.6]` | `[496.9, 509.5, 500.0, 521.8]` |
| `F16 NVFP4 M128 4096x4096` | `664.4 us` | `6.46` | **`223.0 us`** | **`19.26`** | **`2.98x`** | 4/4 | 0 | `[661.6, 667.2, 684.6, 661.0]` | `[225.5, 210.4, 231.0, 220.6]` |
| `F16 NVFP4 M256 4096x4096` | `1030.8 us` | `8.33` | **`331.8 us`** | **`25.89`** | **`3.11x`** | 4/4 | 0 | `[1071.5, 990.1, 986.5, 1080.2]` | `[330.3, 333.2, 269.3, 335.2]` |
| `F16 NVFP4 M512 4096x4096` | `1659.2 us` | `10.35` | **`482.7 us`** | **`35.59`** | **`3.44x`** | 4/4 | 0 | `[1667.9, 1705.8, 1639.3, 1650.5]` | `[486.4, 539.8, 479.1, 468.3]` |
| `F16 MXFP4 M128 4096x4096` | `547.6 us` | `7.84` | **`253.9 us`** | **`16.92`** | **`2.16x`** | 4/4 | 0 | `[519.3, 537.4, 572.6, 557.8]` | `[270.0, 275.7, 224.1, 237.8]` |
| `F16 MXFP4 M256 4096x4096` | `908.3 us` | `9.46` | **`375.4 us`** | **`22.88`** | **`2.42x`** | 4/4 | 0 | `[901.2, 913.0, 906.2, 910.4]` | `[375.5, 415.6, 375.3, 371.8]` |
| `F16 MXFP4 M512 4096x4096` | `1751.6 us` | `9.81` | **`709.1 us`** | **`24.23`** | **`2.47x`** | 4/4 | 0 | `[1758.3, 1738.9, 1744.8, 1775.9]` | `[699.7, 698.0, 818.9, 718.5]` |
| `F16 MXFP8 M128 4096x4096` | `684.7 us` | `6.27` | **`292.9 us`** | **`14.66`** | **`2.34x`** | 4/4 | 0 | `[681.2, 701.8, 533.4, 688.2]` | `[293.3, 297.5, 292.5, 280.8]` |
| `F16 MXFP8 M256 4096x4096` | `976.6 us` | `8.80` | **`391.5 us`** | **`21.94`** | **`2.49x`** | 4/4 | 0 | `[1089.2, 1052.0, 901.1, 899.6]` | `[395.4, 440.9, 381.9, 387.6]` |
| `F16 MXFP8 M512 4096x4096` | `1742.7 us` | `9.86` | **`688.0 us`** | **`24.97`** | **`2.53x`** | 4/4 | 0 | `[1744.4, 1732.5, 1746.8, 1740.9]` | `[688.6, 687.5, 695.4, 686.9]` |

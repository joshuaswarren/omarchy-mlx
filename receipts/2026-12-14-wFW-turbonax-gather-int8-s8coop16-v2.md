# TurboNAX-Adapted 128×128×64 SINT8 MoE Matmul (`GatherInt8MatmulS8Coop16V2Op`) — RX 9070 Verification Receipt

- **Date:** 2026-12-14
- **Attribution:** Tile geometry (`128×128×64`, 256 lanes / 8 subgroups), `+16 B` LDS stride padding (`BKP = BK + 16`), coalesced 16-byte `uvec4` global loads with register prefetch overlap, and compact `NO_DEAD_TG` row-band L2 tile swizzling adapted from David Tai's **TurboNAX** (`https://github.com/davidtai/turbonax`, Apache-2.0: `src/kernels/gemm.metal` and `src/w8a8/w8a8_fold.metal`).
- **Measured exact-head wheel:** `mlx-omarchy 0.32.4.dev202612140902+af91204` (`core.cpython-314-aarch64-linux-gnu.so=sha256:bb56eabc4725e0fe`, `libmlx.so=sha256:efd0a9334ce32e0e`, `verified=match`)
- **Hardware / driver:** AMD Radeon RX 9070 (RADV GFX1201), Mesa `26.3.1-arch1.3` (pin32 wave64 `16×16×16` SINT8×SINT8->SINT32 WMMA)
- **Non-s8-coopmat16 device safety check:** Apple M2 Max (G14C B1), Mesa `26.3.0-devel` (Borealis / Honeykrisp) — clean skip (`tests/test_gather_int8_matmul_s8coop16_v2.py` 2 pass + 1 hardware skip, `0.094s`).
- **Commit delta after measured wheel `af91204`:** Receipt-only commit (plus any pure enum-tail rebase over merged `#2369`, zero shader/dispatch/test delta vs measured wheel `+af91204`).

## 1. Shader Validation & Live Suites (`+af91204`)

- **SPIR-V compilation & validation:** `gather_int8_matmul_s8coop16_v2.comp` compiled with `glslc --target-env=vulkan1.3` and validated with `spirv-val --target-env vulkan1.3` (`rc=0`).
- **AMD Radeon RX 9070 (`tests/test_gather_int8_matmul_s8coop16_v2.py`): 3/3 PASS (`1.111s`):**
  - Exact dispatch (`GatherInt8MatmulS8Coop16V2Op` on `=1`/default, exact `GatherInt8MatmulS8Coop16Op` fallback on `MLX_OMARCHY_GATHER_INT8_NAX_V2=0`) across 8 cases: `rf_unit_exact` (exact unit-scale integers), `rf_ragged_sorted` (`rows=273, N=193`), `rf_unsorted_short`, `rf_ws3d`, and HINT8 block-scaled `g=64`, `g=128` (both 2D `ws` and 3D `ws_group`).
  - **Strict 0-ULP bit-identity** (`u16` exact equality) against V1 `GatherInt8MatmulS8Coop16Op` on all 8 cases, `0` nonfinite, and `rel_err < 0.02` against an independent exact `int64` / `float64` host oracle.

## 2. AMD Radeon RX 9070 — 4-Pair Interleaved ABBA (`MLX_OMARCHY_GATHER_INT8_NAX_V2=0` V1 vs `=1` V2, `+af91204`)

Every pair runs interleaved in fresh warm-clocked subprocesses (`old->new` even pairs, `new->old` odd pairs), 3 warmups, `8–10` batched eval reps. **12/12 shapes, 48/48 unanimous zero-overlap pairs, 12/12 `max_ulp = 0` on sampled output prefixes:**

| Shape | V1 (`=0`) median | V1 TOP/s | **V2 (`=1`) median** | **V2 TOP/s** | **Speedup** | Pairs | `max_ulp` | Raw old (us) | Raw new (us) |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| `MOE RF 16r/e 512 2048x2048` | `1181.4 us` | `3.64` | **`318.3 us`** | **`13.49`** | **`3.71x`** | 4/4 | 0 | `[1151.4, 1190.3, 1172.5, 1199.3]` | `[330.5, 306.2, 294.5, 331.3]` |
| `MOE RF 32r/e 1024 2048x2048` | `1591.4 us` | `5.40` | **`468.7 us`** | **`18.33`** | **`3.40x`** | 4/4 | 0 | `[1599.4, 1557.0, 1585.7, 1597.2]` | `[374.0, 509.6, 481.3, 456.1]` |
| `MOE RF 64r/e 2048 2048x2048` | `2296.4 us` | `7.48` | **`530.6 us`** | **`32.38`** | **`4.33x`** | 4/4 | 0 | `[2315.7, 2287.4, 2285.9, 2305.3]` | `[526.1, 525.7, 550.1, 535.1]` |
| `MOE RF 128r/e 2048 2048x2048` | `1963.5 us` | `8.75` | **`417.8 us`** | **`41.12`** | **`4.70x`** | 4/4 | 0 | `[1949.1, 1981.1, 1970.1, 1956.9]` | `[420.2, 391.5, 417.4, 418.2]` |
| `MOE RF 64r/e 2048 2304x1152` | `1626.8 us` | `6.68` | **`403.4 us`** | **`26.95`** | **`4.03x`** | 4/4 | 0 | `[1608.9, 1625.4, 1631.6, 1628.2]` | `[441.1, 397.2, 409.6, 396.0]` |
| `MOE RF 64r/e 4096 2048x1024` | `2409.5 us` | `7.13` | **`555.9 us`** | **`30.90`** | **`4.33x`** | 4/4 | 0 | `[2407.6, 2411.4, 2425.9, 2406.4]` | `[539.3, 582.4, 556.0, 555.9]` |
| `MOE HINT8 g256 128r/e 2048` | `2201.6 us` | `7.80` | **`506.0 us`** | **`33.95`** | **`4.35x`** | 4/4 | 0 | `[2217.5, 2209.5, 2193.8, 2191.0]` | `[505.0, 502.4, 506.9, 507.1]` |
| `MOE HINT8 g128 128r/e 2048` | `2574.1 us` | `6.67` | **`587.4 us`** | **`29.24`** | **`4.38x`** | 4/4 | 0 | `[2560.7, 2586.3, 2565.3, 2582.9]` | `[582.9, 591.9, 574.8, 599.4]` |
| `MOE HINT8 g64 128r/e 2048` | `3403.2 us` | `5.05` | **`748.3 us`** | **`22.96`** | **`4.55x`** | 4/4 | 0 | `[3403.8, 3408.8, 3389.7, 3402.5]` | `[753.8, 732.7, 748.6, 748.1]` |
| `MOE HINT8 g256 ws3d 128r/e` | `2281.1 us` | `7.53` | **`513.2 us`** | **`33.47`** | **`4.44x`** | 4/4 | 0 | `[2277.3, 2281.9, 2313.2, 2280.2]` | `[502.6, 541.8, 512.8, 513.7]` |
| `MOE HINT8 g256 2304x1152` | `1819.7 us` | `5.97` | **`494.6 us`** | **`21.98`** | **`3.68x`** | 4/4 | 0 | `[1829.2, 1843.6, 1795.6, 1810.2]` | `[489.4, 509.9, 499.8, 469.4]` |
| `MOE RF unsorted 256 2048` | `4842.8 us` | `0.44` | **`1013.9 us`** | **`2.12`** | **`4.78x`** | 4/4 | 0 | `[4848.2, 4836.0, 4850.4, 4837.4]` | `[1022.5, 1005.4, 1023.6, 994.4]` |

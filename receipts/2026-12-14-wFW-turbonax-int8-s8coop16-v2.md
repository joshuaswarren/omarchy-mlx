# TurboNAX-Adapted 128×128×64 SINT8 Cooperative-Matrix Matmul (`Int8MatmulS8Coop16V2Op`) — RX 9070 Verification Receipt

- **Date:** 2026-12-14
- **Attribution:** Tile geometry (`128×128×64`, 256 lanes / 8 subgroups), `+16 B` LDS stride padding (`BKP = BK + 16`), coalesced 16-byte `uvec4` global loads with register prefetch overlap, and compact `NO_DEAD_TG` row-band L2 tile swizzling adapted from David Tai's **TurboNAX** (`https://github.com/davidtai/turbonax`, Apache-2.0: `src/kernels/gemm.metal` and `src/w8a8/w8a8_fold.metal`).
- **Measured exact-head wheel:** `mlx-omarchy 0.32.4.dev202612140757+d6fa01a` (`core.cpython-314-aarch64-linux-gnu.so=sha256:bb56eabc4725e0fe`, `libmlx.so=sha256:c29894ba868f56ab`, `verified=match`)
- **Hardware / driver:** AMD Radeon RX 9070 (RADV GFX1201), Mesa `26.3.1-arch1.3` (pin32 wave64 `16×16×16` SINT8×SINT8->SINT32 WMMA)
- **Non-s8-coopmat16 device safety check:** Apple M2 Max (G14C B1), Mesa `26.3.0-devel` (Borealis / Honeykrisp) — clean skip (`tests/test_int8_matmul_s8coop16_v2.py` 2 pass + 1 hardware skip, `0.093s`).
- **Commit delta after measured wheel `d6fa01a`:** Purely additive rebase onto post-`#2366` `origin/main` (enum-tail context only) + receipt-only commit (zero shader, dispatch, or test delta vs measured wheel `+d6fa01a`).

## 1. Shader Validation & Live Suites (`+d6fa01a`)

- **SPIR-V compilation & validation:** `int8_matmul_s8coop16_v2.comp` compiled with `glslc --target-env=vulkan1.3` and validated with `spirv-val --target-env vulkan1.3` (`rc=0`).
- **AMD Radeon RX 9070 (`tests/test_int8_matmul_s8coop16_v2.py`): 3/3 PASS (`0.880s`):**
  - Exact dispatch (`Int8MatmulS8Coop16V2Op` on `=1` / default, exact `Int8MatmulS8Coop16Op` fallback on `MLX_OMARCHY_INT8_NAX_V2=0`) across 8 cases: `rf_unit_exact` (exact unit-scale integer sums), `rf_ragged` (`137×193`), `rf_ws2d` (per-group `ws_group` flag), and HINT8 block-scaled `g=64`, `g=128`, `g=256` (both 1D `ws` and 2D `ws_group`).
  - **Strict 0-ULP bit-identity** (`u16` exact equality) against V1 `Int8MatmulS8Coop16Op` on all 8 cases, `0` nonfinite, and `rel_err < 0.02` against an independent exact `int64` / `float64` host oracle.

## 2. AMD Radeon RX 9070 — 4-Pair Interleaved ABBA (`MLX_OMARCHY_INT8_NAX_V2=0` V1 vs `=1` V2, `+d6fa01a`)

Every pair runs interleaved in fresh warm-clocked subprocesses (`old->new` even pairs, `new->old` odd pairs), 3 warmups, `6–16` batched eval reps. **14/14 shapes, 56/56 unanimous zero-overlap pairs, 14/14 `max_ulp = 0` on sampled output prefixes:**

| Shape | V1 (`=0`) median | V1 TOP/s | **V2 (`=1`) median** | **V2 TOP/s** | **Speedup** | Pairs | `max_ulp` | Raw old (us) | Raw new (us) |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| `INT8 RF M16 4096x4096` | `132.5 us` | `4.05` | **`100.6 us`** | **`5.34`** | **`1.32x`** | 4/4 | 0 | `[137.9, 130.0, 135.0, 128.5]` | `[102.3, 87.0, 101.0, 100.2]` |
| `INT8 RF M32 4096x4096` | `140.0 us` | `7.67` | **`99.3 us`** | **`10.82`** | **`1.41x`** | 4/4 | 0 | `[134.3, 145.4, 136.9, 143.2]` | `[95.1, 101.4, 99.0, 99.6]` |
| `INT8 RF M64 4096x4096` | `166.8 us` | `12.87` | **`110.4 us`** | **`19.45`** | **`1.51x`** | 4/4 | 0 | `[155.4, 178.2, 169.9, 163.7]` | `[105.9, 104.3, 124.5, 114.9]` |
| `INT8 RF M128 4096x4096` | `276.2 us` | `15.55` | **`141.0 us`** | **`30.46`** | **`1.96x`** | 4/4 | 0 | `[273.2, 279.2, 298.6, 263.5]` | `[173.0, 135.7, 134.2, 146.3]` |
| `INT8 RF M256 4096x4096` | `464.9 us` | `18.48` | **`160.0 us`** | **`53.67`** | **`2.90x`** | 4/4 | 0 | `[460.7, 469.0, 435.8, 482.7]` | `[165.4, 160.7, 159.4, 152.5]` |
| `INT8 RF M512 4096x4096` | `813.1 us` | `21.13` | **`231.7 us`** | **`74.15`** | **`3.51x`** | 4/4 | 0 | `[808.6, 818.7, 814.6, 811.5]` | `[232.2, 246.2, 231.2, 230.2]` |
| `INT8 RF M1024 4096x4096` | `1583.9 us` | `21.69` | **`429.2 us`** | **`80.06`** | **`3.69x`** | 4/4 | 0 | `[1581.0, 1586.8, 1628.5, 1572.3]` | `[430.1, 428.2, 432.8, 408.8]` |
| `INT8 RF M2048 4096x4096` | `3052.3 us` | `22.51` | **`752.6 us`** | **`91.31`** | **`4.06x`** | 4/4 | 0 | `[3062.8, 3037.9, 3041.7, 3074.1]` | `[772.4, 727.1, 740.7, 764.5]` |
| `INT8 RF M512 2304x6912` | `850.2 us` | `19.18` | **`302.1 us`** | **`53.99`** | **`2.81x`** | 4/4 | 0 | `[842.8, 857.6, 831.5, 872.4]` | `[297.9, 307.5, 297.7, 306.2]` |
| `HINT8 g256 M512 4096x4096` | `869.0 us` | `19.77` | **`302.0 us`** | **`56.89`** | **`2.88x`** | 4/4 | 0 | `[866.0, 865.7, 872.0, 872.3]` | `[306.7, 304.2, 299.8, 297.0]` |
| `HINT8 g128 M512 4096x4096` | `937.1 us` | `18.33` | **`369.7 us`** | **`46.47`** | **`2.54x`** | 4/4 | 0 | `[938.6, 938.1, 927.2, 936.2]` | `[368.5, 368.2, 404.5, 370.8]` |
| `HINT8 g64 M512 4096x4096` | `1032.5 us` | `16.64` | **`504.2 us`** | **`34.07`** | **`2.05x`** | 4/4 | 0 | `[1050.8, 1018.0, 1040.0, 1025.0]` | `[504.5, 503.9, 516.5, 502.3]` |
| `HINT8 g256 ws2d M512 4096` | `882.3 us` | `19.47` | **`306.7 us`** | **`56.02`** | **`2.88x`** | 4/4 | 0 | `[883.4, 881.2, 879.6, 888.2]` | `[317.2, 301.3, 301.9, 311.5]` |
| `HINT8 g256 M512 2304x6912` | `902.2 us` | `18.08` | **`357.7 us`** | **`45.59`** | **`2.52x`** | 4/4 | 0 | `[903.6, 903.9, 881.0, 900.8]` | `[358.4, 360.8, 357.0, 351.4]` |

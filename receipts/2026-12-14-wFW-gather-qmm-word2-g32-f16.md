# 2-Bit Group-32 & FP16 Word-Per-Lane MoE Decode (`GatherQmmWord2F16` + `group_size=32`) — Dual-GPU Verification Receipt

- **Date:** 2026-12-14
- **Measured exact-head wheel:** `mlx-omarchy 0.32.4.dev202612140732+6e126c2` (`core.cpython-314-aarch64-linux-gnu.so=sha256:bb56eabc4725e0fe`, `libmlx.so=sha256:99dd56c819f96cb3`, `verified=match`)
- **Dual hardware / drivers:**
  - **GPU 1:** AMD Radeon RX 9070 (RADV GFX1201), Mesa `26.3.1-arch1.3`
  - **GPU 2:** Apple M2 Max (G14C B1), Mesa `26.3.0-devel` (Borealis / Honeykrisp)
- **Commit delta after measured wheel `6e126c2`:** Receipt-only commit (zero shader, C++, or test delta vs measured wheel `+6e126c2`).

## 1. Shader Validation & Live Suites (`+6e126c2`)

- **SPIR-V compilation & validation:** Both `gather_qmm_word2_bf16` and `gather_qmm_word2_f16` compiled with `glslc --target-env=vulkan1.3` and validated with `spirv-val --target-env vulkan1.3` (`rc=0`).
- **AMD Radeon RX 9070:** `tests/test_gather_qmm_word2_g32_f16.py` **3/3 PASS (`1.376s`)** — exact dispatch for `GatherQmmWord2BF16` and `GatherQmmWord2F16` across `{bf16, f16}` × `{g32, g64, g128}` (ragged `N=137` and wide `K=512, N=256`), verified bypass under `MLX_OMARCHY_GATHER_QMM_WORD2=0` and `MLX_OMARCHY_GATHER_QMM_SUB=0`, `0` nonfinite, `rel_err < 0.02` vs `float64` ref, and `<= 1 ULP` vs both `GatherQmmSub` (`WORD2=0`) and scalar `GatherQmm` (`SUB=0`).
- **Apple M2 Max (G14C B1):** `tests/test_gather_qmm_word2_g32_f16.py` **3/3 PASS (`1.229s`)**.

## 2. Dual-GPU 4-Pair Interleaved ABBA (`+6e126c2`, `M=1, E=64, tk=8`)

Every pair runs interleaved in fresh subprocesses (`old->new` even pairs, `new->old` odd pairs), 3 warmups, `12–16` batched eval reps. Baselines match the exact pre-PR route:
- `g32` (`bf16` & `f16`): pre-PR had `use_sub = false`, routing to scalar `GatherQmm` (reproduced by `MLX_OMARCHY_GATHER_QMM_SUB=0`).
- `f16 g64` & `g128`: pre-PR had `use_sub = true, word2_f16 = false`, routing to `GatherQmmSub` (reproduced by `MLX_OMARCHY_GATHER_QMM_WORD2=0`).

**16/16 faster shape-GPU medians, 63/64 winning pairs (`15/16` cells 4/4 zero-overlap; single transient spike in RX 9070 `F16 Q2 g128 2048x512`):**

### GPU 1 — AMD Radeon RX 9070 (RADV GFX1201, Mesa `26.3.1-arch1.3`)

| Shape | Pre-PR fallback median | **`GatherQmmWord2` median** | **Speedup** | Pairs | `max_ulp` | Raw old (us) | Raw new (us) |
|---|---:|---:|---:|---:|---:|---|---|
| `BF16 Q2 g32 2048x512` (vs scalar) | `1403.3 us` | **`95.0 us`** | **`14.77x`** | 4/4 | 0 | `[1407.7, 1435.8, 1390.4, 1398.9]` | `[109.0, 89.6, 82.9, 100.4]` |
| `BF16 Q2 g32 2048x1536` (vs scalar) | `4162.7 us` | **`122.9 us`** | **`33.87x`** | 4/4 | 0 | `[4142.5, 4225.6, 4183.0, 4130.3]` | `[128.0, 117.8, 111.1, 133.8]` |
| `F16 Q2 g32 2048x512` (vs scalar) | `1406.2 us` | **`99.8 us`** | **`14.09x`** | 4/4 | 2 | `[1431.8, 1397.0, 1400.6, 1411.9]` | `[101.8, 97.2, 120.5, 97.8]` |
| `F16 Q2 g32 2048x1536` (vs scalar) | `4193.5 us` | **`119.4 us`** | **`35.11x`** | 4/4 | 1 | `[4206.6, 4163.0, 4226.7, 4180.4]` | `[126.0, 117.3, 112.9, 121.5]` |
| `F16 Q2 g64 2048x512` (vs sub) | `131.6 us` | **`93.2 us`** | **`1.41x`** | 4/4 | 1 | `[133.7, 129.6, 140.0, 116.1]` | `[84.6, 95.2, 91.1, 103.2]` |
| `F16 Q2 g64 2048x1536` (vs sub) | `216.5 us` | **`118.5 us`** | **`1.83x`** | 4/4 | 1 | `[223.8, 214.2, 216.5, 216.6]` | `[132.9, 110.3, 125.3, 111.7]` |
| `F16 Q2 g128 2048x512` (vs sub) | `125.9 us` | **`93.2 us`** | **`1.35x`** | 3/4 | 2 | `[123.4, 122.0, 128.5, 133.5]` | `[98.8, 125.1, 82.8, 87.6]` |
| `F16 Q2 g128 2048x1536` (vs sub) | `215.6 us` | **`126.7 us`** | **`1.70x`** | 4/4 | 1 | `[204.7, 219.4, 211.9, 220.9]` | `[107.6, 120.9, 154.0, 132.6]` |

### GPU 2 — Apple M2 Max (G14C B1, Borealis / Honeykrisp)

| Shape | Pre-PR fallback median | **`GatherQmmWord2` median** | **Speedup** | Pairs | `max_ulp` | Raw old (us) | Raw new (us) |
|---|---:|---:|---:|---:|---:|---|---|
| `BF16 Q2 g32 2048x512` (vs scalar) | `2128.6 us` | **`58.0 us`** | **`36.72x`** | 4/4 | 0 | `[2102.2, 2159.5, 2053.6, 2155.0]` | `[51.2, 66.7, 64.7, 50.2]` |
| `BF16 Q2 g32 2048x1536` (vs scalar) | `5656.1 us` | **`86.9 us`** | **`65.07x`** | 4/4 | 0 | `[5628.3, 6335.6, 5683.9, 5552.6]` | `[86.7, 90.3, 84.0, 87.2]` |
| `F16 Q2 g32 2048x512` (vs scalar) | `2089.6 us` | **`50.1 us`** | **`41.71x`** | 4/4 | 2 | `[1987.4, 2086.1, 2093.1, 2094.1]` | `[63.6, 50.5, 49.7, 48.6]` |
| `F16 Q2 g32 2048x1536` (vs scalar) | `5663.4 us` | **`89.9 us`** | **`63.02x`** | 4/4 | 1 | `[5828.7, 5451.0, 5498.1, 5848.8]` | `[88.6, 82.0, 92.8, 91.1]` |
| `F16 Q2 g64 2048x512` (vs sub) | `91.3 us` | **`53.8 us`** | **`1.70x`** | 4/4 | 1 | `[90.2, 88.4, 101.2, 92.3]` | `[58.4, 53.9, 52.2, 53.7]` |
| `F16 Q2 g64 2048x1536` (vs sub) | `200.2 us` | **`87.2 us`** | **`2.30x`** | 4/4 | 1 | `[199.7, 198.7, 201.1, 200.7]` | `[82.7, 87.3, 87.1, 94.0]` |
| `F16 Q2 g128 2048x512` (vs sub) | `94.9 us` | **`58.5 us`** | **`1.62x`** | 4/4 | 2 | `[91.2, 101.2, 97.1, 92.7]` | `[58.1, 48.3, 58.9, 62.4]` |
| `F16 Q2 g128 2048x1536` (vs sub) | `204.2 us` | **`83.6 us`** | **`2.44x`** | 4/4 | 1 | `[204.6, 203.0, 204.2, 204.2]` | `[83.7, 83.6, 84.7, 80.3]` |

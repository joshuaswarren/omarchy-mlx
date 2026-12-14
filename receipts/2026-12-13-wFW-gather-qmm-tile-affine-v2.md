# Sorted-Expert Affine Coopmat16 V2 (F16 + BF16, Q4 + Q8) — Verification Receipt

- **Date:** 2026-12-13
- **Measured exact-head wheel:** `mlx-omarchy 0.32.4.dev202612140057+2a4ee61` (`core.cpython-314-aarch64-linux-gnu.so=sha256:bb56eabc4725e0fe`, `libmlx.so=sha256:56b442e151683f2e`, `verified=match`)
- **Origin/main comparison wheel:** `mlx-omarchy 0.32.4.dev202612132354+12e845d` (merged `#2345`, pre-`GatherQmmTileAffineV2`)
- **Hardware / Driver:** AMD Radeon RX 9070 (RADV GFX1201), Mesa `26.3.1-arch1.3`
- **Commit delta after measured wheel `2a4ee61`:** Receipt clarifications + BF16-only unfused `precise float wv = sc * float(q) + bi;` fix in `dequant_affine_bf16` to match V1 (`gather_qmm_tile_affine_coopmat16_bf16.comp:220`) bit-for-bit across all BF16 rounding boundaries (all 4 FP16 SPIR-V binaries verified byte-identical via `cmp` vs `+2a4ee61`; all 4 BF16 SPIR-V binaries verified `NoContraction` unfused `FMul`+`FAdd` with `spirv-val` rc=0).

## 1. Root Cause

`use_tile_affine_coopmat16_f16` (FP16) and BF16 `use_tile_coopmat16` (affine branch) dispatched `GatherQmmTileAffineCoopmat16{F16,BF16}` (V1: 128 lanes = 4 subgroups, 64x64x32 tile, 12.5 KiB shared, scalar 2-byte input_x/input_w staging with `k0 / group_size` per-K integer division, per-16-weights `sW` bank-conflicting transpose, and `n_m`-conditional accumulator loads). The FP-sibling V2 pattern (`gather_qmm_tile_fp_coopmat16_v2_bf16.comp`, 256 lanes = 8 subgroups, 128x128x32 tile, padded 24 KiB shared, vectorized `bf16vec4` / `uvec2` / `uvec4` staging, zero shared transpose, shift-based group index, hoisted `sLhs` / per-thread row pointer) had **no affine twin** — the highest-traffic MoE prefill family (Qwen1.5-MoE, Qwen4-35B-A3B, Qwen3-30B-A3B, Mixtral).

## 2. Shader

New `overlay/mlx/backend/omarchy/shaders/gather_qmm_tile_affine_coopmat16_v2.comp` compiles cleanly under all 8 specializations (`-DUSE_FP16=1|∅ × -DQMM_BITS=4|8 × -DTILE_M=64|128`, `TILE_K=32`) via `glslc -V --target-env vulkan1.3` + `spirv-val` (`rc=0`). Key properties:
- **`DEQUANT_AFFINE`** uses `float16_t(fma(float(q), sc, bi))` (F16, matching F16 V1) and unfused `precise float wv = sc * float(q) + bi;` + RNE `bf16_store(wv)` (BF16, matching BF16 V1 `gather_qmm_tile_affine_coopmat16_bf16.comp:220`) — absolute **0-ULP BF16 and F16 parity** with V1 (verified live below).
- Padded `sX[TILE_M][40]` / column-major `sW[128][40]` staging: zero shared-memory transpose, zero bank conflicts.
- Hoisted `sLhs` and per-thread `x_row_v4` activation pointer (zero `sLhs` reads inside the K-loop); shift-based group index (`group_size in {32, 64, 128}`) with `g = k0 >> group_shift` (no per-K division); 1 scale/bias load per 16 weights (each `TILE_K=32` step never crosses a group boundary because `group_size >= TK`).
- Vectorized `uvec2` (Q4) / `uvec4` (Q8) `input_w` loads and `ELEM_VEC4` `input_x` loads.
- Per-thread `TILE_K/2` = 16 weights per `sW` write with exact same `k=0,16,32,...` 16x16x16 NAX accumulation order and 2-phase `sDrain` reuse.
- Out-of-bounds rows / ragged `N` padding match V1 (`ELEM(0.0)` zeros, guarded output stores), preserving V1's exact bit-exact semantics.

## 3. Dispatch (`primitives.cpp`)

Mirrors the FP-sibling V2 gate inside both `use_tile_affine_coopmat16_f16` and the BF16 affine branch of `use_tile_coopmat16`:
- `MLX_OMARCHY_NAX_V2` default ON, `=0` kill switch.
- `MLX_OMARCHY_GATHER_AFFINE_V2_TM` override (unset default: `M64K32` when `mean_rows = index_count / tile_experts < 32`, `M128K32` otherwise — measured crossover, see §5).
- Shared-memory floor `20,480u` (`M64`) / `26,624u` (`M128`), `wg >= 256u`, `lhs_offset % 4 == 0`, `rhs_offset % 2 == 0` (Q4) / `% 4 == 0` (Q8), `capsim::require_backed("GatherQmmTileAffineCoopmat16V2{F16,BF16}", ...)`.
- 4 FP16 kernels registered unconditionally in `CMakeLists.txt` (outside `OMARCHY_BF16_DIRECT`) and 4 BF16 kernels registered under `if(OMARCHY_BF16_DIRECT)`, pinned to `256u` in `kernel_subgroup32_workgroup`, wired in `shader_bytes` + `#ifdef MLX_OMARCHY_BF16_DIRECT` `#else` stub fallback. Zero `device.h` edits.

## 4. Live Unit / Dispatch / 0-ULP Parity Suite (`tests/test_gather_qmm_tile_affine_v2.py`)

Command (against `+2a4ee61` wheel on AMD Radeon RX 9070):
```bash
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
  python -m unittest -v tests/test_gather_qmm_tile_affine_v2.py
```
Result: **3/3 PASS** (`Ran 3 tests in 1.893s`, `OK`):
- Verified exact V2 kernel dispatch (`M64K32` for mean `16 < 32`, `M128K32` for mean `64 >= 32`) and `MLX_OMARCHY_NAX_V2=0` V1 fallback for F16 Q4/Q8 **and** BF16 Q4/Q8.
- Verified genuine zero-copy `rhs_offset=1` V1 fallback (never dispatches V2 with unaligned `uvec2` / `uvec4` weight reads).
- Verified **0-ULP bit-exact parity** vs V1 across all 9 F16 + BF16 Q4/Q8/g32/g64/g128/ragged-N cases.

## 5. Measured `32 * tile_experts` Crossover (`M64K32` vs `M128K32`, `+188177a` build)

| Regime | V1 ms | M64 ms | M128 ms |
|---|---:|---:|---:|
| mean `(512*4)/60 = 34.1` rows/expert (`Qwen1.5-MoE M512`) | `2.35` | `1.21` (`1.94x`) | `1.05` (`2.24x`) |
| mean `(2048*4)/60 = 136.5` rows/expert (`Qwen1.5-MoE M2048`) | `6.52` | `1.69` (`3.85x`) | `1.67` (`3.90x`) |
| mean `(512*8)/256 = 16.0` rows/expert (`Qwen4 M512`) | `3.90` | `1.52` (`2.56x`) | `1.96` (`1.99x`) |
| mean `(2048*8)/256 = 64.0` rows/expert (`Qwen4 M2048`) | `7.28` | `1.90` (`3.83x`) | `1.83` (`3.99x`) |

`M128` wins at `mean >= 32` rows/expert (`34.1`, `64.0`, `136.5`); `M64` wins at `mean < 32` (`16.0`, avoiding idle `sg_m = 1` subgroups on short runs). Default threshold `index_count >= 32 * tile_experts` picks the measured winner in both regimes.

## 6. Op-Level Dense F16/BF16 Q4/Q8 Prefill 4-Pair ABBA (`MLX_OMARCHY_NAX_V2=0` V1 vs Unset Default V2)

Every pair runs interleaved in fresh subprocesses (`old->new` on even pairs, `new->old` on odd pairs) with 3 warmups and 15 reps (`rows <= 4096`) / 8 reps (`M2048`), real `right_sorted=True` `(rows, 1, K)` activations. **All 7 shapes verified 0-ULP SHA-256 bit-identical** between V1 and V2 across every leg:

| Shape | V1 `NAX_V2=0` median | **V2 default median** | **Speedup** | Pairs | 0-ULP | Raw old legs (ms) | Raw new legs (ms) |
|---|---:|---:|---:|---:|---|---|---|
| `Qwen1.5MoE F16 Q4 M512 (E60, tk4, N1408, K2048, g64)` | `2.55 ms` | **`1.03 ms`** | **`2.482x` (`+148.2%`)** | 4/4 | True | `[2.37, 2.57, 2.54, 2.56]` | `[1.04, 1.02, 1.01, 1.03]` |
| `Qwen1.5MoE F16 Q4 M2048` | `6.64 ms` | **`1.70 ms`** | **`3.896x` (`+289.6%`)** | 4/4 | True | `[6.61, 6.64, 6.64, 6.66]` | `[1.71, 1.70, 1.72, 1.70]` |
| `Qwen4-35B BF16 Q4 M512 (E256, tk8, N512, K2048, g64)` | `3.99 ms` | **`1.77 ms`** | **`2.252x` (`+125.2%`)** | 4/4 | True | `[3.99, 3.97, 3.99, 3.99]` | `[1.77, 1.76, 1.78, 1.77]` |
| `Qwen4-35B BF16 Q4 M2048` | `7.28 ms` | **`2.39 ms`** | **`3.048x` (`+204.8%`)** | 4/4 | True | `[7.47, 7.51, 6.51, 7.10]` | `[2.42, 2.39, 2.39, 2.20]` |
| `Qwen4-35B BF16 Q4 M2048 down (N2048, K512)` | `6.39 ms` | **`2.32 ms`** | **`2.755x` (`+175.5%`)** | 4/4 | True | `[6.24, 6.00, 7.19, 6.54]` | `[2.15, 2.17, 2.47, 2.49]` |
| `DenseMoE F16 Q8 M1024 (E8, tk2, N2048, K2048, g64)` | `2.53 ms` | **`0.73 ms`** | **`3.482x` (`+248.2%`)** | 4/4 | True | `[2.51, 2.57, 2.49, 2.54]` | `[0.74, 0.71, 0.71, 0.81]` |
| `DenseMoE BF16 Q8 M1024` | `3.00 ms` | **`0.94 ms`** | **`3.171x` (`+217.1%`)** | 4/4 | True | `[2.99, 2.98, 3.00, 3.02]` | `[0.95, 0.95, 0.94, 0.94]` |

## 7. Real End-to-End `Qwen1.5-MoE-A2.7B-Chat-4bit` (`float16`) Prefill 2-Wheel 4-Pair ABBA

Unset default dispatch trace (`pf512`, `+2a4ee61`):
- `GatherQmmTileAffineQ4Coopmat16V2M128K32F16` (`1559`): **72** (100% of routed expert projections)
- `GatherQmmTileAffineCoopmat16F16` V1 (`987`): **0**
- `QmmPrefillQ4Coopmat16NaxV2M128K32F16` (`1555`): **217** (dense F16 Q4 projections, `#2345` intact)

Interleaved 2-wheel 4-pair ABBA (`origin/main +12e845d` vs `+2a4ee61`, both wheels via `PYTHONPATH`, fresh subprocess per leg, `p512 = range(100, 612)`, `p2048 = range(100, 2148)`):
- **`pf512`:**
  - `main` (`+12e845d`): `[260.9, 170.5, 170.4, 168.5]` ms -> median **`170.5 ms` (`3,003.7 tok/s`)**, greedy next token `72` (4/4)
  - `new` (`+2a4ee61`): `[115.4, 117.6, 116.7, 113.0]` ms -> median **`116.0 ms` (`4,412.9 tok/s`)**, greedy next token `72` (4/4)
  - **Result:** **`1.469x` (`+46.92%` end-to-end prefill)**, **4/4 unanimous zero-overlap pairs**, 8/8 identical greedy next token `72`
- **`pf2048`:**
  - `main` (`+12e845d`): `[622.7, 495.7, 496.4, 493.4]` ms -> median **`496.0 ms` (`4,128.8 tok/s`)**, greedy next token `75620` (4/4)
  - `new` (`+2a4ee61`): `[291.7, 297.6, 288.0, 297.0]` ms -> median **`294.3 ms` (`6,957.9 tok/s`)**, greedy next token `75620` (4/4)
  - **Result:** **`1.685x` (`+68.52%` end-to-end prefill)**, **4/4 unanimous zero-overlap pairs**, 8/8 identical greedy next token `75620`.

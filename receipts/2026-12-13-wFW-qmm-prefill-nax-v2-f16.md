# FP16 NAX V2 M128K32 Q4/Q8 Dense QMM Prefill — Verification Receipt

- **Date:** 2026-12-13
- **Measured exact-head wheel:** `mlx-omarchy 0.32.4.dev202612132354+12e845d` (`core.cpython-314-aarch64-linux-gnu.so=sha256:bb56eabc4725e0fe`, `libmlx.so=sha256:04201a004cab58e7`, `verified=match`)
- **Hardware / Driver:** AMD Radeon RX 9070 (RADV GFX1201), Mesa `26.3.1-arch1.3`
- **Commit delta after measured wheel `12e845d`:** Test-only + receipt commit (`tests/test_qmm_prefill_nax_v2_f16.py` updated to verify genuine zero-copy `rhs_offset=1` V1 fallback and re-run live against wheel `+12e845d` with 3/3 PASS; zero shader/C++ delta vs measured wheel `+12e845d`).

## 1. Shader Compile & BF16 Non-Regression Proof

- `qmm_prefill_coopmat16_nax_v2_bf16.comp` compiled with `-DUSE_FP16=1 -DQMM_BITS=4 -DTILE_M=128 -DTILE_K=32` and `-DUSE_FP16=1 -DQMM_BITS=8 -DTILE_M=128 -DTILE_K=32` and validated with `spirv-val --target-env vulkan1.3` (`rc=0`).
- Existing BF16 V2 targets (`-DQMM_BITS=4` and `-DQMM_BITS=8` without `-DUSE_FP16=1`) verified **byte-identical SPIR-V** (`cmp` rc=0) against `origin/main`.

## 2. Live Unit, Dispatch & 0-ULP Parity Suite (`tests/test_qmm_prefill_nax_v2_f16.py`)

Command (against `+12e845d` wheel on AMD Radeon RX 9070):
```bash
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
  python -m unittest -v tests/test_qmm_prefill_nax_v2_f16.py
```
Result: **3/3 PASS** (`Ran 3 tests in 1.271s`, `OK`):
- Verified exact kernel-ID dispatch under default unset env: `QmmPrefillQ4Coopmat16NaxV2M128K32F16` (`1555`) for Q4, `QmmPrefillQ8Coopmat16NaxV2M128K32F16` (`1556`) for Q8.
- Verified `MLX_OMARCHY_NAX_V2=0` kill switch falls back cleanly to `QmmPrefillCoopmat16NaxF16` (`988`) for both Q4 and Q8.
- Verified misaligned weight slice (`rhs_offset == 1`, zero-copy) falls back cleanly to V1 (`988`) without invoking V2.
- Verified **0-ULP bit-exact parity** vs V1 (`MLX_OMARCHY_NAX_V2=0`) AND independent float64 dequant reference (`max_abs < 0.05`) across all 9 shapes: Q4 & Q8, `group_size in {32, 64, 128}`, ragged `M in {65, 129, 257}`, ragged `N in {192, 256, 512}`, 3D batched `[2, 130, 128]`, and misaligned `rhs_offset=1`.

## 3. Op-Level Dense F16 Q4 & Q8 Prefill 4-Pair ABBA (`MLX_OMARCHY_NAX_V2=0` vs Unset Default)

Every pair runs interleaved in fresh subprocesses (`old->new` on even pairs, `new->old` on odd pairs) with 3 warmups and 20 reps (`M <= 512`) or 8 reps (`M = 2048`). All 8 shapes verified **0-ULP SHA-256 bit-identical** between V1 and V2 across every leg:

| Shape | V1 `NAX_V2=0` median | **V2 M128K32 F16 median** | **Speedup** | Pairs | 0-ULP | Raw old legs (ms) | Raw new legs (ms) |
|---|---:|---:|---:|---:|---|---|---|
| `F16 Q4 g64 M128 4096x12288` | `1.65 ms` (`7.82 TF`) | **`0.50 ms` (`25.72 TF`)** | **`3.288x` (`+228.8%`)** | 4/4 | True | `[1.64, 1.65, 1.64, 1.67]` | `[0.50, 0.50, 0.50, 0.50]` |
| `F16 Q4 g64 M512 4096x12288` | `4.65 ms` (`11.08 TF`) | **`1.25 ms` (`41.09 TF`)** | **`3.709x` (`+270.9%`)** | 4/4 | True | `[4.66, 4.64, 4.66, 4.65]` | `[1.25, 1.27, 1.26, 1.24]` |
| `F16 Q4 g64 M2048 4096x12288` | `16.73 ms` (`12.32 TF`) | **`4.08 ms` (`50.57 TF`)** | **`4.104x` (`+310.4%`)** | 4/4 | True | `[16.73, 16.75, 16.74, 16.70]` | `[4.08, 4.06, 4.08, 4.10]` |
| `F16 Q8 g64 M128 4096x12288` | `1.67 ms` (`7.72 TF`) | **`0.56 ms` (`22.95 TF`)** | **`2.971x` (`+197.1%`)** | 4/4 | True | `[1.66, 1.67, 1.67, 1.68]` | `[0.56, 0.57, 0.65, 0.54]` |
| `F16 Q8 g64 M512 4096x12288` | `4.91 ms` (`10.50 TF`) | **`1.39 ms` (`37.04 TF`)** | **`3.528x` (`+252.8%`)** | 4/4 | True | `[4.91, 4.94, 4.89, 4.91]` | `[1.42, 1.39, 1.39, 1.38]` |
| `F16 Q8 g64 M2048 4096x12288` | `16.98 ms` (`12.14 TF`) | **`4.17 ms` (`49.40 TF`)** | **`4.068x` (`+306.8%`)** | 4/4 | True | `[17.00, 16.96, 16.93, 17.06]` | `[4.27, 4.17, 4.18, 4.16]` |
| `F16 Q4 g64 M512 2048x2048` | `0.55 ms` (`7.81 TF`) | **`0.35 ms` (`12.26 TF`)** | **`1.570x` (`+57.0%`)** | 4/4 | True | `[0.75, 0.55, 0.55, 0.55]` | `[0.36, 0.35, 0.35, 0.34]` |
| `F16 Q4 g64 M2048 2048x2048` | `1.60 ms` (`10.71 TF`) | **`0.59 ms` (`29.24 TF`)** | **`2.731x` (`+173.1%`)** | 4/4 | True | `[1.61, 1.60, 1.61, 1.60]` | `[0.59, 0.59, 0.58, 0.60]` |

## 4. Real End-to-End `Qwen1.5-MoE-A2.7B-Chat-4bit` (`float16`) Prefill 4-Pair ABBA & Trace

Unset default dispatch trace (`pf512`):
- `QmmPrefillQ4Coopmat16NaxV2M128K32F16` (`1555`): **217** (100% of dense F16 Q4 projections)
- `QmmPrefillCoopmat16NaxF16` V1 (`988`): **0**
- `GatherQmmTileAffineCoopmat16F16` (`987`): **72** (all `24 x 3` routed expert projections)

Interleaved 4-pair ABBA (`MLX_OMARCHY_NAX_V2=0` vs unset default, fresh subprocess per leg, `p512 = range(100, 612)`, `p2048 = range(100, 2148)`):
- **`pf512`:**
  - `old` (`NAX_V2=0`): `[227.0, 228.4, 227.6, 228.2]` ms -> median **`227.9 ms` (`2,246.8 tok/s`)**, greedy next token `72` (4/4)
  - `new` (unset default): `[169.9, 170.8, 171.9, 256.8]` ms -> median **`171.3 ms` (`2,988.1 tok/s`)**, greedy next token `72` (4/4)
  - **Result:** **`1.330x` (`+32.99%` end-to-end prefill)**, 3/4 pairs (pair3 `new` had a single transient spike; 8/8 identical greedy next token `72`)
- **`pf2048`:**
  - `old` (`NAX_V2=0`): `[715.5, 713.0, 710.1, 710.1]` ms -> median **`711.6 ms` (`2,878.1 tok/s`)**, greedy next token `75620` (4/4)
  - `new` (unset default): `[496.5, 497.4, 493.3, 632.4]` ms -> median **`497.0 ms` (`4,121.1 tok/s`)**, greedy next token `75620` (4/4)
  - **Result:** **`1.432x` (`+43.19%` end-to-end prefill)**, **4/4 unanimous zero-overlap pairs**, 8/8 identical greedy next token `75620`.

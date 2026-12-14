# Coalesced `uvec2` 4-Bit Group-32 / Group-128 MoE Decode (`GatherQmmQ4W2R4S8{BF16,F16}`) — Dual-GPU Verification Receipt

- **Date:** 2026-12-13
- **Measured exact-head wheel:** `mlx-omarchy 0.32.4.dev202612140404+460c13d` (`core.cpython-314-aarch64-linux-gnu.so=sha256:bb56eabc4725e0fe`, `libmlx.so=sha256:73af91ae49c9913c`, `verified=match`)
- **Dual hardware / drivers:**
  - **GPU 1:** AMD Radeon RX 9070 (RADV GFX1201), Mesa `26.3.1-arch1.3`
  - **GPU 2:** Apple M2 Max (G14C B1), Mesa `26.3.0-devel` (Borealis / Honeykrisp)
- **Commit delta after measured wheel `460c13d`:** Receipt-only commit (zero shader, C++, or test delta vs measured wheel `+460c13d`).

## 1. Root Cause

`GatherQmm::eval_gpu` (`overlay/mlx/backend/omarchy/primitives.cpp`) only admitted `bits == 4 && group_size == 64` to `GatherQmmQ4W2R4S8{BF16,F16}` (`shaders/gather_qmm_q4_w2.comp`, which hardcoded `groups_per_row = k >> 6u`, `g0 = lane >> 2u`, `sp += 8u`). Every 4-bit `group_size == 32` and `group_size == 128` affine MoE decode and unsorted MTP verify call fell through to the scalar 1-thread-per-output `GatherQmm{BF16,F16}` kernel (`20x–73x` slower).

## 2. Live Unit, Dispatch & Non-Regression Suites (`+460c13d`)

- **AMD Radeon RX 9070:**
  - `tests/test_gather_qmm_q4_group_w2.py`: **3/3 PASS** (`8.602s`) — verifies default `GatherQmmQ4W2R4S8{BF16,F16}` dispatch across `g32`/`g128` BF16+F16, ragged `N` (`19, 37, 100, 130, 512, 1408`), non-512 `K` (`128, 256, 1408, 2048`), `M=1` & `M=4`, `MLX_OMARCHY_GATHER_QMM_Q4_GROUP_W2=0` & `rhs_offset=1` scalar fallbacks, `g64` non-regression, and independent float64 + `<=1 ULP` parity.
  - `tests/test_gather_q4_wsum.py`: **10/10 PASS** (`3.516s`) — verifies zero regression on existing `g64` fused `GatherQmmWsumFold` (BF16 & F16, Form A & Form B).
- **Apple M2 Max (G14C B1):**
  - `tests/test_gather_qmm_q4_group_w2.py`: **3/3 PASS** (`3.665s`).

## 3. Dual-GPU 4-Pair Interleaved ABBA (`MLX_OMARCHY_GATHER_QMM_Q4_GROUP_W2=0` vs Unset Default, `+460c13d`)

Every pair runs interleaved in fresh subprocesses (`old->new` even pairs, `new->old` odd pairs), 3 warmups, 16 batched eval reps cycling across 16 random expert-routing tables. **18/18 shape-GPU cells, 72/72 unanimous zero-overlap pairs, 18/18 `max_ulp = 0` on the sampled output prefix:**

### GPU 1 — AMD Radeon RX 9070 (RADV GFX1201, Mesa `26.3.1-arch1.3`)

| Shape | Scalar (`=0`) median | **`Q4W2R4S8` median** | **Speedup** | Pairs | `max_ulp` | Raw old (us) | Raw new (us) |
|---|---:|---:|---:|---:|---:|---|---|
| `Qwen4 BF16 Q4 g32 M1 gate (E128, tk8, K2048, N512)` | `2137.6 us` | **`103.9 us`** | **`20.58x`** | 4/4 | 0 | `[2112.7, 2146.5, 2145.2, 2130.1]` | `[98.2, 109.6, 92.7, 118.7]` |
| `Qwen4 BF16 Q4 g128 M1 gate` | `1259.8 us` | **`108.1 us`** | **`11.65x`** | 4/4 | 0 | `[1263.7, 1256.0, 1243.9, 1276.6]` | `[109.6, 97.0, 109.3, 106.9]` |
| `Qwen4 BF16 Q4 g32 M1 down (K512, N2048)` | `873.4 us` | **`113.2 us`** | **`7.72x`** | 4/4 | 0 | `[873.2, 874.2, 858.1, 873.5]` | `[112.9, 121.0, 113.5, 93.4]` |
| `Qwen4 BF16 Q4 g128 M1 down` | `672.9 us` | **`108.3 us`** | **`6.21x`** | 4/4 | 0 | `[665.9, 679.8, 729.2, 655.6]` | `[100.4, 121.4, 104.2, 112.3]` |
| `Qwen4 BF16 Q4 g32 M4 verify` | `7104.7 us` | **`131.9 us`** | **`53.86x`** | 4/4 | 0 | `[7112.4, 7124.8, 7097.0, 7073.3]` | `[116.6, 133.0, 130.9, 133.6]` |
| `Qwen4 BF16 Q4 g128 M4 verify` | `3962.2 us` | **`134.0 us`** | **`29.56x`** | 4/4 | 0 | `[3954.8, 3975.4, 3963.6, 3960.9]` | `[131.4, 139.2, 115.8, 136.7]` |
| `Qwen1.5 F16 Q4 g32 M1 gate (E60, tk4, K2048, N1408)` | `2898.5 us` | **`63.8 us`** | **`45.45x`** | 4/4 | 0 | `[2889.3, 2909.8, 2907.7, 2867.1]` | `[63.9, 59.6, 63.7, 65.5]` |
| `Qwen1.5 F16 Q4 g128 M1 gate` | `1685.6 us` | **`59.6 us`** | **`28.30x`** | 4/4 | 0 | `[1674.4, 1702.0, 1681.8, 1689.5]` | `[62.5, 51.4, 56.6, 64.0]` |
| `Qwen1.5 F16 Q4 g32 M4 verify` | `9733.9 us` | **`132.5 us`** | **`73.46x`** | 4/4 | 0 | `[9735.4, 9750.0, 9714.3, 9732.4]` | `[148.2, 121.2, 126.5, 138.5]` |

### GPU 2 — Apple M2 Max (G14C B1, Borealis / Honeykrisp)

| Shape | Scalar (`=0`) median | **`Q4W2R4S8` median** | **Speedup** | Pairs | `max_ulp` | Raw old (us) | Raw new (us) |
|---|---:|---:|---:|---:|---:|---|---|
| `Qwen4 BF16 Q4 g32 M1 gate` | `3043.6 us` | **`60.8 us`** | **`50.10x`** | 4/4 | 0 | `[2917.6, 3024.2, 3215.0, 3063.1]` | `[54.2, 60.7, 62.3, 60.8]` |
| `Qwen4 BF16 Q4 g128 M1 gate` | `1245.0 us` | **`61.1 us`** | **`20.39x`** | 4/4 | 0 | `[1245.1, 1239.3, 1245.0, 1403.3]` | `[58.2, 64.6, 63.9, 53.9]` |
| `Qwen4 BF16 Q4 g32 M1 down` | `2624.2 us` | **`61.2 us`** | **`42.91x`** | 4/4 | 0 | `[2934.4, 2634.9, 2596.4, 2613.5]` | `[61.6, 62.4, 60.8, 58.3]` |
| `Qwen4 BF16 Q4 g128 M1 down` | `959.4 us` | **`62.3 us`** | **`15.40x`** | 4/4 | 0 | `[956.8, 963.8, 954.3, 962.1]` | `[62.9, 64.0, 60.1, 61.7]` |
| `Qwen4 BF16 Q4 g32 M4 verify` | `5213.4 us` | **`97.7 us`** | **`53.36x`** | 4/4 | 0 | `[5091.3, 5226.8, 5297.7, 5200.0]` | `[99.2, 96.2, 94.2, 108.3]` |
| `Qwen4 BF16 Q4 g128 M4 verify` | `2733.2 us` | **`95.8 us`** | **`28.52x`** | 4/4 | 0 | `[2716.1, 2750.3, 2691.2, 2775.5]` | `[93.3, 98.3, 92.4, 99.7]` |
| `Qwen1.5 F16 Q4 g32 M1 gate` | `3675.2 us` | **`69.9 us`** | **`52.55x`** | 4/4 | 0 | `[4064.9, 3675.7, 3674.7, 3578.4]` | `[68.8, 63.1, 71.0, 78.4]` |
| `Qwen1.5 F16 Q4 g128 M1 gate` | `1531.7 us` | **`66.7 us`** | **`22.97x`** | 4/4 | 0 | `[1525.5, 1537.9, 1466.9, 1606.5]` | `[66.1, 63.8, 67.3, 72.6]` |
| `Qwen1.5 F16 Q4 g32 M4 verify` | `6955.9 us` | **`131.8 us`** | **`52.79x`** | 4/4 | 0 | `[6702.9, 6678.2, 7209.0, 7259.3]` | `[130.4, 131.5, 145.0, 132.0]` |

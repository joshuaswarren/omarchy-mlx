# Coalesced `uvec4` 8-Bit Affine MoE Decode (`GatherQmmQ8W4R4S8{BF16,F16}`) — Dual-GPU Verification Receipt

- **Date:** 2026-12-13
- **Measured exact-head wheel:** `mlx-omarchy 0.32.4.dev202612140217+75d5ada` (`core.cpython-314-aarch64-linux-gnu.so=sha256:bb56eabc4725e0fe`, `libmlx.so=sha256:d5f383ccbfe74597`, `verified=match`)
- **Dual hardware / drivers:**
  - **GPU 1:** AMD Radeon RX 9070 (RADV GFX1201), Mesa `26.3.1-arch1.3`
  - **GPU 2:** Apple M2 Max (G14C B1), Mesa `26.3.0-devel` (Borealis / Honeykrisp)
- **Commit delta after measured wheel `75d5ada`:** Test-only + receipt commit (`tests/test_gather_qmm_q8_w4.py` tightened to check `max_ulp <= 1` for `|v| >= 1e-3` plus absolute tolerance vs scalar & independent `float64`, re-run live on both GPUs with 3/3 PASS each; zero shader/C++ delta vs measured wheel `+75d5ada`).

## 1. Root Cause

`GatherQmm::eval_gpu` (`overlay/mlx/backend/omarchy/primitives.cpp`) only admitted `bits == 4 && group_size == 64` and `bits == 2 && group_size in {64, 128}` to the subgroup/word-stream decode paths (`use_sub` / `GatherQmmQ4W2R4S8`). Every 8-bit affine MoE decode and unsorted MTP verify call (`Qwen4-35B-A3B-8bit`, `Qwen1.5-MoE-8bit`, `Qwen3-30B-A3B-8bit`, `Mixtral-8bit`) fell through to the scalar `GatherQmm{BF16,F16}` kernel (1 thread per output, launching as few as 16 workgroups on a 56-CU GPU, saturating at `~6–12 GB/s`).

## 2. Live Unit, Dispatch & Parity Suite (`tests/test_gather_qmm_q8_w4.py`)

- **AMD Radeon RX 9070:** **3/3 PASS** (`4.549s`)
- **Apple M2 Max (G14C B1):** **3/3 PASS** (`2.459s`)
- Verified exact default dispatch (`GatherQmmQ8W4R4S8BF16` / `GatherQmmQ8W4R4S8F16`) across `group_size in {32, 64, 128}`, `K` non-multiples of 512 (`128, 256, 1408, 2048`), ragged `N` (`19, 37, 100, 130, 512, 1408`), `M=1` decode & `M=4` unsorted verify; verified clean fallback to scalar `GatherQmm{BF16,F16}` on `MLX_OMARCHY_GATHER_QMM_Q8_W4=0` and zero-copy misaligned `rhs_offset=1`.
- Independent `float64` reference parity on `bf16_g64_m1_k2048_n512`: `ON vs f64` `max_abs = 1.426e-02`, `OFF vs f64` `max_abs = 1.426e-02`, `ON vs OFF` `max_abs = 2.384e-07`, `mean_abs = 1.164e-10`.

## 3. Dual-GPU 4-Pair Interleaved ABBA (`MLX_OMARCHY_GATHER_QMM_Q8_W4=0` vs Unset Default, `+75d5ada`)

Every pair runs interleaved in fresh subprocesses (`old->new` even pairs, `new->old` odd pairs), 3 warmups, 16 batched eval reps cycling across 16 random expert-routing tables. **16/16 shape-GPU cells, 64/64 unanimous zero-overlap pairs:**

### GPU 1 — AMD Radeon RX 9070 (RADV GFX1201, Mesa `26.3.1-arch1.3`)

| Shape | Scalar (`=0`) median | **`Q8W4R4S8` median** | **Speedup** | Pairs | Raw old (us) | Raw new (us) |
|---|---:|---:|---:|---:|---|---|
| `Qwen4 BF16 Q8 g64 M1 gate (E128, tk8, K2048, N512)` | `1426.7 us` | **`116.9 us`** | **`12.20x`** | 4/4 | `[1421.1, 1437.7, 1400.7, 1432.3]` | `[121.8, 119.9, 100.9, 113.9]` |
| `Qwen4 BF16 Q8 g64 M1 down (K512, N2048)` | `752.2 us` | **`106.5 us`** | **`7.06x`** | 4/4 | `[742.7, 790.4, 746.6, 757.9]` | `[116.2, 99.8, 113.2, 96.7]` |
| `Qwen4 BF16 Q8 g64 M4 verify` | `4928.8 us` | **`125.5 us`** | **`39.27x`** | 4/4 | `[4936.4, 4891.7, 4921.1, 4938.0]` | `[130.8, 141.7, 112.9, 120.2]` |
| `Qwen4 BF16 Q8 g32 M1 gate` | `1993.0 us` | **`111.8 us`** | **`17.83x`** | 4/4 | `[1983.3, 1983.4, 2002.5, 2014.5]` | `[110.9, 93.3, 112.6, 115.4]` |
| `Qwen4 BF16 Q8 g128 M1 gate` | `1100.0 us` | **`110.1 us`** | **`9.99x`** | 4/4 | `[1131.6, 1101.8, 1084.7, 1098.2]` | `[109.1, 111.1, 111.3, 90.2]` |
| `Qwen1.5 F16 Q8 g64 M1 gate (E60, tk4, K2048, N1408)` | `1871.0 us` | **`64.7 us`** | **`28.93x`** | 4/4 | `[1859.4, 1872.5, 1885.8, 1869.5]` | `[63.9, 61.4, 65.4, 67.8]` |
| `Qwen1.5 F16 Q8 g64 M1 down (K1408, N2048)` | `1227.8 us` | **`68.6 us`** | **`17.90x`** | 4/4 | `[1220.9, 1234.7, 1251.7, 1209.5]` | `[65.5, 68.3, 68.9, 74.3]` |
| `Qwen1.5 F16 Q8 g64 M4 verify` | `6686.0 us` | **`162.1 us`** | **`41.25x`** | 4/4 | `[6682.3, 6713.6, 6661.5, 6689.7]` | `[164.9, 159.3, 149.1, 165.3]` |

### GPU 2 — Apple M2 Max (G14C B1, Borealis / Honeykrisp)

| Shape | Scalar (`=0`) median | **`Q8W4R4S8` median** | **Speedup** | Pairs | Raw old (us) | Raw new (us) |
|---|---:|---:|---:|---:|---|---|
| `Qwen4 BF16 Q8 g64 M1 gate` | `2091.3 us` | **`72.5 us`** | **`28.86x`** | 4/4 | `[2085.0, 2097.6, 2078.8, 2230.8]` | `[84.7, 71.4, 73.5, 68.5]` |
| `Qwen4 BF16 Q8 g64 M1 down` | `1508.9 us` | **`75.8 us`** | **`19.90x`** | 4/4 | `[1488.5, 1509.4, 1676.9, 1508.4]` | `[77.6, 72.7, 80.9, 74.0]` |
| `Qwen4 BF16 Q8 g64 M4 verify` | `4189.1 us` | **`146.6 us`** | **`28.57x`** | 4/4 | `[4211.9, 4252.2, 4166.4, 4142.6]` | `[145.1, 145.2, 148.0, 153.8]` |
| `Qwen4 BF16 Q8 g32 M1 gate` | `2991.8 us` | **`72.8 us`** | **`41.10x`** | 4/4 | `[2910.9, 3016.0, 2967.5, 3286.7]` | `[73.1, 72.5, 72.3, 74.7]` |
| `Qwen4 BF16 Q8 g128 M1 gate` | `1227.5 us` | **`74.6 us`** | **`16.45x`** | 4/4 | `[1200.4, 1254.6, 1190.0, 1274.9]` | `[74.7, 67.8, 74.6, 75.1]` |
| `Qwen1.5 F16 Q8 g64 M1 gate` | `2520.0 us` | **`87.9 us`** | **`28.67x`** | 4/4 | `[2509.7, 2513.9, 2526.0, 2548.2]` | `[88.5, 88.5, 84.3, 87.3]` |
| `Qwen1.5 F16 Q8 g64 M1 down` | `2226.8 us` | **`87.5 us`** | **`25.44x`** | 4/4 | `[2274.4, 2244.9, 2208.7, 2204.5]` | `[90.7, 82.3, 85.5, 89.6]` |
| `Qwen1.5 F16 Q8 g64 M4 verify` | `5534.8 us` | **`210.1 us`** | **`26.34x`** | 4/4 | `[5546.7, 5522.9, 5502.1, 5855.6]` | `[214.6, 208.8, 211.5, 205.1]` |

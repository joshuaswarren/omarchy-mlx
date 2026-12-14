# RADV GFX1201 Admission for `InklingRelAttentionPrefillCoopmat16BF16` — Verification Receipt

- **Date:** 2026-12-13
- **Hardware / Driver:** AMD Radeon RX 9070 (RADV GFX1201), Mesa `26.3.1-arch1.3`
- **Measured runtime:** Env-proxied A/B (`MLX_OMARCHY_INKLING_REL_ATTN=0` vs `MLX_OMARCHY_INKLING_REL_ATTN=1`) on `mlx-omarchy 0.32.4.dev202612132354+12e845d` (`origin/main` post-`#2345`; zero shader/dispatch changes in this PR — only the `device.h` default-part admission predicate changes).

## 1. Existing Suite & Dispatch Trace (`tests/test_inkling_rel_attn_coopmat8.py`)

Command:
```bash
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
  python -m unittest -v tests/test_inkling_rel_attn_coopmat8.py
```
Result: **5/5 PASS** (`Ran 5 tests in 0.191s`, `OK`) — `test_cpu_stream_falls_back`, `test_dispatch_fires`, `test_full_causal_shapes`, `test_sliding_window_and_kv_prefix`, `test_small_l_uses_fallback`.

Under `MLX_OMARCHY_INKLING_REL_ATTN=1` with `MLX_OMARCHY_TRACE_DISPATCH=1`, all 8 parity shapes dispatched `k=937` (`InklingRelAttentionPrefillCoopmat16BF16`, 8/8 dispatches).

## 2. Numerical Parity (`MLX_OMARCHY_INKLING_REL_ATTN=0` Composed f32 vs `=1` Coopmat16 BF16)

All 8 Inkling-2-Mini shapes verified `nonfinite=0`, `max_abs <= 3.91e-3` (<= 1 BF16 ULP), `mean_abs <= 5.17e-4`:

| Shape | Non-finite | `max_abs` | `mean_abs` | `rms_diff` |
|---|---:|---:|---:|---:|
| `L128_causal` (`H18, KV6, R64`) | 0 | `3.9062e-03` | `3.2949e-04` | `6.1707e-06` |
| `L256_causal` (`H18, KV6, R64`) | 0 | `3.9062e-03` | `3.3158e-04` | `3.6098e-06` |
| `L512_causal` (`H18, KV6, R64`) | 0 | `3.9062e-03` | `3.4750e-04` | `2.7909e-06` |
| `L1024_win512` (`H18, KV6, R64`) | 0 | `3.9062e-03` | `4.5907e-04` | `3.3068e-07` |
| `L257_ragged` (`H18, KV6, R64`) | 0 | `3.9062e-03` | `4.0567e-04` | `2.7390e-06` |
| `L256_chunk_ks` (`S768, win512, ks512`) | 0 | `3.9062e-03` | `5.1719e-04` | `3.3699e-06` |
| `L512_H24_R16` (`H24, KV8, R16`) | 0 | `1.9531e-03` | `1.4234e-04` | `2.7453e-06` |
| `L2048_win1024` (`H18, KV6, R64`) | 0 | `3.9062e-03` | `2.8649e-04` | `2.5469e-07` |

## 3. Op-Level 4-Pair Interleaved ABBA (`MLX_OMARCHY_INKLING_REL_ATTN=0` vs `=1`)

Fresh subprocess per leg (`off->on` even pairs, `on->off` odd pairs), 3 warmups, 15 reps (`L <= 512`) or 6 reps (`L >= 1024`). **7/7 shapes, 28/28 unanimous zero-overlap pairs:**

| Shape | Default (`=0`) median | **Coopmat16 (`=1`) median** | **Speedup** | Pairs | Raw off legs (ms) | Raw on legs (ms) |
|---|---:|---:|---:|---:|---|---|
| `Inkling H18 KV6 L256 R64 causal` | `1.148 ms` | **`0.344 ms`** | **`3.336x` (`+233.6%`)** | 4/4 | `[1.134, 1.156, 1.149, 1.147]` | `[0.342, 0.338, 0.349, 0.346]` |
| `Inkling H18 KV6 L512 R64 causal` | `2.764 ms` | **`0.617 ms`** | **`4.476x` (`+347.6%`)** | 4/4 | `[2.822, 2.770, 2.758, 2.757]` | `[0.617, 0.625, 0.608, 0.617]` |
| `Inkling H18 KV6 L1024 R64 causal` | `7.951 ms` | **`1.410 ms`** | **`5.638x` (`+463.8%`)** | 4/4 | `[8.029, 8.016, 7.814, 7.885]` | `[1.387, 1.449, 1.373, 1.434]` |
| `Inkling H18 KV6 L2048 R64 causal` | `24.623 ms` | **`4.143 ms`** | **`5.944x` (`+494.4%`)** | 4/4 | `[24.592, 24.654, 24.655, 24.437]` | `[4.131, 4.146, 4.140, 4.170]` |
| `Inkling H18 KV6 L2048 R64 win1024` | `24.325 ms` | **`2.906 ms`** | **`8.372x` (`+737.2%`)** | 4/4 | `[24.219, 24.432, 23.282, 24.859]` | `[2.730, 3.081, 2.468, 3.119]` |
| `Inkling H18 KV6 L512 S1536 win1024 ks1024` | `5.971 ms` | **`0.619 ms`** | **`9.643x` (`+864.3%`)** | 4/4 | `[5.959, 5.850, 5.982, 6.084]` | `[0.620, 0.615, 0.619, 0.631]` |
| `Inkling H24 KV8 L2048 R64 causal` | `31.957 ms` | **`5.201 ms`** | **`6.144x` (`+514.4%`)** | 4/4 | `[32.093, 31.842, 31.597, 32.073]` | `[5.231, 5.172, 4.470, 5.289]` |

## 4. Falsified RADV GFX1201 Candidates (Kept Default-Off)

Screened live on the same AMD Radeon RX 9070 (Mesa `26.3.1-arch1.3`) and intentionally **not** admitted:
- `SdpaCausalFlashCoopmat16NaxBF16` (`MLX_OMARCHY_SDPA_FLASH_NAX_BF16=1`): `0.10x–0.14x` vs RADV wave64 flash (`L=512: 0.242 -> 1.779 ms`; `L=2048: 1.460 -> 14.808 ms`).
- `SdpaFlashCoopmat16NaxF16` (`MLX_OMARCHY_SDPA_FLASH_NAX_F16=1`): `0.10x–0.19x` vs RADV wave64 flash (`L=512: 0.229 -> 1.195 ms`; `L=2048: 0.802 -> 8.032 ms`).
- `MatmulBF16Coopmat16Nax` (`MLX_OMARCHY_MATMUL_NAX_BF16=1`): `0.24x` (`2.539 -> 10.662 ms` at `2048x4096x4096`).
- `MatmulF16Coopmat16Nax` (`MLX_OMARCHY_MATMUL_NAX_F16=1`): `0.26x` (`2.808 -> 10.737 ms` at `2048x4096x4096`).

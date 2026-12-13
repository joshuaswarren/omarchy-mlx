# RADV GFX1201 (AMD Radeon RX 9070) — Maskless GDN Prefill `recur32` Mode 1 Admission

- **Date:** 2026-12-13
- **Hardware:** AMD Radeon RX 9070 (`RADV GFX1201`, external GPU over USB4/PCIe)
- **Software stack:** Linux `7.3.0-6-1-egpu-ARCH`, Mesa `26.3.1-arch1.3` (`radeon_icd.json`), Vulkan API `1.4.363`
- **Measured wheel:** `mlx-omarchy 0.32.4.dev202612131234+d5bf103` (`core.cpython-314-aarch64-linux-gnu.so=sha256:4bf1787fcc230cef`, `libmlx.so=sha256:88f3b3093615b104`, built from diverged branch `d5bf103` whose GDN prefill shaders and `gdn_recur32_default_mode` routing are byte-identical to `origin/main` `18053f9ec70`; env-proxied via `MLX_OMARCHY_GDN_RECUR32=0` vs `=1` on the same wheel).
- **Model:** `Qwen3.8-9B-mlx-4Bit` (`qwen3_5`, 24 GDN + 8 full-attention `hd=256` layers)
- **GPU idle check before run:** `gpu_busy_percent = 0`

## 1. Mode Screen (`0` vs `1` vs `2`, `pf512` / `pf2048` / `pf4096`, 32 decode tokens)

`MLX_OMARCHY_GDN_RECUR32=1` outperformed both `0` (stock chunked scan) and `2` across all three context lengths with identical greedy token digests:

| Prompt Length | Mode 0 (tok/s, ms) | Mode 1 (tok/s, ms) | Mode 2 (tok/s, ms) | Mode 1 vs 0 | Greedy SHA256[:16] (all modes) |
|---:|---:|---:|---:|---:|---|
| 512 | `969.44` (528.14) | **`1149.72`** (445.33) | `1065.53` (480.51) | **+18.60%** | `0e1ad951f5ff2cfc` |
| 2048 | `1938.61` (1056.43) | **`2118.01`** (966.94) | `2077.61` (985.75) | **+9.25%** | `7e7402c399767478` |
| 4096 | `1990.42` (2057.86) | **`2249.87`** (1820.55) | `2193.25` (1867.55) | **+13.03%** | `5cada07f8120eb67` |

## 2. Matched 4-Pair Interleaved ABBA (`MLX_OMARCHY_GDN_RECUR32=0` vs `=1`)

Each leg reloads the model in a fresh process, runs a 0.35s `2048x2048` BF16 matmul clock anchor + 64-token pipeline warmup, then times maskless prefill + 4 warmup + 32 steady-state greedy decode tokens (36-token SHA256 digest). Pair order alternates `(0, 1)`, `(1, 0)`, `(0, 1)`, `(1, 0)`.

### `pf2048` (4/4 unanimous pairs, zero overlap: `min(mode=1) = 2064.10 > max(mode=0) = 1965.14`)
- **Median:** `1932.28 -> 2095.84 tok/s` (**+8.46%**)
- **Full 36-token greedy SHA256 digest (8/8 legs identical):**
  `7e7402c399767478070e20ecdc2acae043e3a4b54d97a024d017728e1e20058a`

| Pair | Mode 0 (tok/s, ms) | Mode 1 (tok/s, ms) | Pair Delta | Decode 0 / 1 (tok/s) |
|---:|---:|---:|---:|---:|
| 0 (`0 -> 1`) | `1924.90` (1063.95) | `2072.31` (988.27) | **+7.66%** | `79.19 / 70.68` |
| 1 (`1 -> 0`) | `1866.24` (1097.39) | `2137.24` (958.25) | **+14.52%** | `69.44 / 79.41` |
| 2 (`0 -> 1`) | `1939.66` (1055.86) | `2064.10` (992.20) | **+6.42%** | `78.91 / 69.21` |
| 3 (`1 -> 0`) | `1965.14` (1042.17) | `2119.36` (966.33) | **+7.85%** | `73.44 / 78.90` |

### `pf512` (3/4 pairs faster, +4.91% median)
- **Median:** `1049.19 -> 1100.76 tok/s` (**+4.91%**)
- **Full 36-token greedy SHA256 digest (8/8 legs identical):**
  `0e1ad951f5ff2cfcce360f71704a32a29c9c38dd9db87ef07c933223b42719f1`

| Pair | Mode 0 (tok/s, ms) | Mode 1 (tok/s, ms) | Pair Delta | Decode 0 / 1 (tok/s) |
|---:|---:|---:|---:|---:|
| 0 (`0 -> 1`) | `1103.61` (463.93) | `1058.35` (483.77) | -4.10% | `78.82 / 71.51` |
| 1 (`1 -> 0`) | `1058.35` (483.77) | `1109.35` (461.53) | **+4.82%** | `71.34 / 81.63` |
| 2 (`0 -> 1`) | `1040.04` (492.29) | `1159.36` (441.62) | **+11.47%** | `71.85 / 81.65` |
| 3 (`1 -> 0`) | `954.07` (536.65) | `1092.16` (468.80) | **+14.47%** | `77.13 / 71.33` |

## 3. Multi-Prompt Greedy Digest Parity (2 Additional Prompts × `{pf512, pf2048}`)

| Prompt | Length | Mode 0 (tok/s) | Mode 1 (tok/s) | Delta | Digest Match (SHA256[:16]) |
|---|---:|---:|---:|---:|---|
| Prompt 1 (systems/bandwidth) | 512 | `998.51` | `1167.73` | **+16.95%** | **Match** (`ccf7ed88ca905952`) |
| Prompt 1 (systems/bandwidth) | 2048 | `1889.40` | `2102.52` | **+11.28%** | **Match** (`70428e9f8b43d0e7`) |
| Prompt 2 (sqrt(2) proof) | 512 | `1131.11` | `1115.02` | -1.42% | **Match** (`c9c80954196120f6`) |
| Prompt 2 (sqrt(2) proof) | 2048 | `1920.88` | `2071.67` | **+7.85%** | **Match** (`cf03ae8306ff77eb`) |

## Scope & Kill Switch
- Admits `RADV GFX1201` strictly for maskless GDN prefill (`!has_mask`, `!coopmat_gdn_disabled`) to `mode 1`.
- Masked prefill and unmeasured RADV parts (e.g., `RADV NAVI31`) stay at `mode 0`.
- `MLX_OMARCHY_GDN_RECUR32=0` restores `mode 0`.

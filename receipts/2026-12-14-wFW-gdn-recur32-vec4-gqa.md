# Vectorized Native-GQA `GatedDeltaPrefillRecur32Vec4BF16` + Mode 2 Receipt

- **Date:** 2026-12-14
- **Author-Model:** `google-ai-ultra/gemini-4-neon`
- **Measured Wheel:** `mlx_omarchy-0.32.4.dev202612141511+547bf5c-cp314-cp314-linux_aarch64.whl`. Post-measurement review tightening narrows default `GatedDeltaPrefillRecur32Vec4BF16` admission strictly to the measured-winning `(device, T)` domains (`RADV GFX1201`: `Hk != Hv, T = 2..127`; `G14C`: `Hk != Hv, T <= 16`; other parts opt-in via `MLX_OMARCHY_GDN_RECUR32_VEC4=1`) and adds the matching `hf` `% 4 == 0` guard in `use_recur32_vec4`; shader binary and arithmetic are byte-identical to `+547bf5c`.
- **Devices Tested:**
  - AMD Radeon RX 9070 (RADV GFX1201)
  - Apple M2 Max (G14C B1, Honeykrisp)

## Kernel IDs & Dispatch Verification (`MLX_OMARCHY_TRACE_DISPATCH=1`)

- Default-ON (`Hk != Hv`, `T = 2..127`): single dispatch `GatedDeltaPrefillRecur32Vec4BF16` (`1644`), **zero `CopyGeneralU128` (`1128`) Q/K head-expansion dispatches** (`-2` dispatches, `-2` temporary allocations, and `-2` barriers per linear-attention layer = `-48` dispatches/step on Qwen3.8-9B).
- Default-ON (`Hk == Hv`, `T = 2..127`): single dispatch `GatedDeltaPrefillRecur32BF16` (`466`).
- Kill-switch (`MLX_OMARCHY_GDN_RECUR32_VEC4=0`): falls back to `CopyGeneralU128` (`1128`) x 2 + `GatedDeltaPrefillRecur32BF16` (`466`), never dispatching `1644`.
- **Unit suite (`tests/test_gdn_recur32_vec4_gqa.py`):** `3/3 PASS` on AMD RX 9070 (`0.92s`) and `3/3 PASS` on Apple M2 Max (`0.76s`).
- **Strict `0-ULP` parity vs scalar `GatedDeltaPrefillRecur32BF16`:** `BIT_EXACT_VS_SCALAR_RECUR32=True` — identical SHA-256 of both `y` (`uint16`) and `hf` (`uint32`) across all 10 shapes (`T in {2, 4, 8, 16, 32, 64}`, `Hk in {16}`, `Hv in {16, 32}`, `g in {float32, bfloat16}`, non-zero `h0`) on **both** GPUs.

## Matched 4-Pair ABBA (`A B B A A B B A`, clock-warmed legs, 16x/8x chained GPU reps)

### 1. AMD Radeon RX 9070 (RADV GFX1201)

#### Stock Baseline (`mode 1 + scalar`) vs Default-ON (`mode 2 + Vec4GQA`)
All `9/9` changed shapes win unanimously (`36/36` pairs, **`1.09x–4.27x`**); `eq_2b_t64_f32g` executes the identical kernel `466` on both arms (`0.99x` control):

| Case (`Dk=Dv=128`) | Stock (`us`) | Default-ON (`us`) | Speedup | Pairs Won |
|---|---:|---:|---:|---:|
| `gqa_9b_t2_f32g` (`T=2, 16->32`) | `67.3` | `36.2` | `1.86x` | `4/4` |
| `gqa_9b_t4_f32g` (`T=4, 16->32`) | `78.9` | `36.8` | `2.14x` | `4/4` |
| `gqa_9b_t8_f32g` (`T=8, 16->32`) | `108.4` | `44.3` | `2.45x` | `4/4` |
| `gqa_9b_t16_f32g` (`T=16, 16->32`) | `172.2` | `60.6` | `2.84x` | `4/4` |
| `gqa_9b_t32_f32g` (`T=32, 16->32`) | `299.2` | `93.1` | `3.21x` | `4/4` |
| `gqa_9b_t64_f32g` (`T=64, 16->32`) | `207.6` | `190.2` | `1.09x` | `4/4` |
| `eq_2b_t4_f32g` (`T=4, 16->16`) | `64.8` | `30.5` | `2.12x` | `4/4` |
| `eq_2b_t8_bf16g` (`T=8, 16->16`) | `95.3` | `35.7` | `2.67x` | `4/4` |
| `eq_2b_t32_f32g` (`T=32, 16->16`) | `283.4` | `66.4` | `4.27x` | `4/4` |
| `eq_2b_t64_f32g` (`T=64, control`) | `140.7` | `142.5` | `0.99x` | `1/4` |

#### Pure `0-ULP` Native-GQA `Vec4` vs Scalar `Recur32` (`mode 2` on both arms, `Hk=16, Hv=32`) — `6/6` wins (`23/24` pairs)

| Case | Scalar `Recur32` + 2x `CopyGeneral` (`us`) | `Recur32Vec4` (`us`) | Speedup | Pairs Won |
|---|---:|---:|---:|---:|
| `gqa_9b_t2_f32g` | `45.2` | `37.8` | `1.20x` | `3/4` |
| `gqa_9b_t4_f32g` | `46.9` | `37.9` | `1.24x` | `4/4` |
| `gqa_9b_t8_f32g` | `49.9` | `43.7` | `1.14x` | `4/4` |
| `gqa_9b_t16_f32g` | `66.7` | `60.3` | `1.11x` | `4/4` |
| `gqa_9b_t32_f32g` | `99.0` | `92.3` | `1.07x` | `4/4` |
| `gqa_9b_t64_f32g` | `208.1` | `189.9` | `1.10x` | `4/4` |

#### End-to-End `Qwen3.8-9B-mlx-4Bit` Real-Prompt Short-Prompt TTFT (RX 9070)
- `p8` (`T=9`): `60.52 -> 59.83 ms` (`1.01x`), 16-tok greedy `eq_r32=True` (vs `mode 1` `eq_base=False` due to known scan vs subgroup-tree rounding at `T<64`).
- `p16` (`T=16`): `53.55 -> 49.21 ms` (**`1.09x`**), `eq_r32=True`, `eq_base=True`.
- `p32` (`T=33`): `67.14 -> 57.57 ms` (**`1.17x`**), `eq_r32=True`, `eq_base=False`.

### 2. Apple M2 Max (G14C B1)

#### Stock Baseline (`mode 1 + scalar`) vs Default-ON (`mode 2 + Vec4GQA`)
All `8/8` `T = 2..32` shapes win unanimously (`32/32` pairs, **`1.98x–6.53x`**). At `T = 64`, note the identical-kernel control `eq_2b_t64_f32g` (kernel `466` on both arms) shows `0.86x` (`161.0` vs `186.3 us`) due to higher M2 Max DVFS P-state carry-over immediately following the heavy `700 us` `GatedDeltaPrefillBF16` pass in the `mode 1` leg:

| Case (`Dk=Dv=128`) | Stock (`us`) | Default-ON (`us`) | Speedup | Pairs Won |
|---|---:|---:|---:|---:|
| `gqa_9b_t2_f32g` (`T=2, 16->32`) | `134.6` | `67.9` | `1.98x` | `4/4` |
| `gqa_9b_t4_f32g` (`T=4, 16->32`) | `203.1` | `86.0` | `2.36x` | `4/4` |
| `gqa_9b_t8_f32g` (`T=8, 16->32`) | `311.9` | `115.1` | `2.71x` | `4/4` |
| `gqa_9b_t16_f32g` (`T=16, 16->32`) | `396.5` | `181.8` | `2.18x` | `4/4` |
| `gqa_9b_t32_f32g` (`T=32, 16->32`) | `700.1` | `197.6` | `3.54x` | `4/4` |
| `gqa_9b_t64_f32g` (`T=64, 16->32`) | `245.1` | `330.2` | `0.74x` (DVFS) | `0/4` |
| `eq_2b_t4_f32g` (`T=4, 16->16`) | `122.7` | `43.9` | `2.79x` | `4/4` |
| `eq_2b_t8_bf16g` (`T=8, 16->16`) | `200.4` | `51.9` | `3.86x` | `4/4` |
| `eq_2b_t32_f32g` (`T=32, 16->16`) | `673.2` | `103.1` | `6.53x` | `4/4` |
| `eq_2b_t64_f32g` (`T=64, control`) | `161.0` | `186.3` | `0.86x` (DVFS) | `0/4` |

#### Pure `0-ULP` Native-GQA `Vec4` vs Scalar `Recur32` (`mode 2` on both arms, `Hk=16, Hv=32`) — `4/4` wins at `T = 2..16` (`1.20x–1.49x`)

| Case | Scalar `Recur32` + 2x `CopyGeneral` (`us`) | `Recur32Vec4` (`us`) | Speedup | Pairs Won |
|---|---:|---:|---:|---:|
| `gqa_9b_t2_f32g` | `86.1` | `57.6` | `1.49x` | `4/4` |
| `gqa_9b_t4_f32g` | `99.2` | `82.4` | `1.20x` | `4/4` |
| `gqa_9b_t8_f32g` | `128.8` | `104.9` | `1.23x` | `3/4` |
| `gqa_9b_t16_f32g` | `208.7` | `162.0` | `1.29x` | `4/4` |
| `gqa_9b_t32_f32g` | `212.5` | `244.5` | `0.87x` | `1/4` |
| `gqa_9b_t64_f32g` | `340.8` | `364.0` | `0.94x` | `1/4` |

#### End-to-End `Qwen3.8-9B-mlx-4Bit` Real-Prompt Short-Prompt TTFT (Apple M2 Max)
All 3 prompts produce **100% identical 16-token greedy continuations** against both scalar `Recur32` (`eq_r32=True`) AND stock `mode 1` (`eq_base=True`):
- `p8` (`T=9`): `115.57 -> 110.77 ms` (**`1.04x`**), `eq_r32=True`, `eq_base=True`.
- `p16` (`T=16`): `122.95 -> 115.35 ms` (**`1.07x`**), `eq_r32=True`, `eq_base=True`.
- `p32` (`T=33`): `220.34 -> 205.41 ms` (**`1.07x`**), `eq_r32=True`, `eq_base=True`.

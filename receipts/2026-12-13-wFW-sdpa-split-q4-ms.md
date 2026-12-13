# Split-K Affine-Q4 KV Decode/Verify SDPA (`SdpaDecodeSplitQ4MsP1R{1,2,3,4,8}BF16Hd128`) — Verification Receipt

- **Date:** 2026-12-13
- **Measured exact-head wheel:** `mlx-omarchy 0.32.4.dev202612131955+502566c` (`core.cpython-314-aarch64-linux-gnu.so=sha256:bb56eabc4725e0fe`, `libmlx.so=sha256:5471c7d767b47364`; subsequent commit only updates `tests/test_sdpa_split_q4_ms.py` trace regex and adds this receipt — shader/C++/patch payload byte-identical to `502566c`).
- **Hardware / Driver:** AMD Radeon RX 9070 (`RADV GFX1201`), Mesa `26.3.1-arch1.3`, Vulkan `1.4.363`, `/usr/share/vulkan/icd.d/radeon_icd.json`.
- **Change:** Parameterized `shaders/sdpa_decode_split_q8_ms_p1.comp` with `-DSPLIT_BITS=4` (default `8`, leaving all 5 Q8 SPIR-V binaries byte-identical) using constant-shift nibble extraction (`odd_lane ? (w >> 16u) : w`, zero dynamic shifts), registered `SdpaDecodeSplitQ4MsP1R{1,2,3,4,8}BF16Hd128` (pinned to 32-lane subgroup / 128-thread WG), wired `bits_ == 4` into Split-K P1 + existing `SdpaDecodeSplitMsP2BF16Hd128` in `QuantizedSdpaDecode::eval_gpu` (`k_len >= 1024 || q_len >= 2`, kill/force switch `MLX_OMARCHY_SDPA_SPLIT_Q4=0/1`), and enabled `q_len in [2, 8]` for `bits == 4` in `patches/mlx-fast-quantized-sdpa-decode.patch` (unless `MLX_OMARCHY_SDPA_SPLIT_Q4=0`). Zero `device.h` edits.

## 1. Live Correctness & Regression Verification (RX 9070)

- **Live C++ test (`omarchy_sdpa_split_tests --test-case="*q4*"`):** **1/1 test case, 47,196/47,196 assertions PASS, 0 failed** (covers `keys` 1..1024, sliced caches, broadcast/per-head/all-`-inf` masks, sinks, `gs=32` refusal, `keys=1024` 2-dispatch Split-K P2 check, and `MLX_OMARCHY_SDPA_SPLIT_Q4=0` 1-dispatch online Q4 fallback).
- **Live Python float64 NumPy parity + dispatch trace (`tests/test_sdpa_split_q4_ms.py --require-runtime --expected-rev 502566c`):**
  - **10/10 float64 NumPy parity cases PASS** covering every `SPLIT_R in {1, 2, 3, 4, 8}`, `q_len in {1, 2, 3, 4, 8}`, sliced caches, broadcast/per-head/all-`-inf` masks, and 1D/2D attention sinks (equal or tighter max-abs error than baseline on every case; `0.0` on all-masked).
  - **Exact kernel-ID traces PASS:**
    - Default unset `L=1, S=1024`: `[1538, 1014]` (`SdpaDecodeSplitQ4MsP1R4BF16Hd128`, `SdpaDecodeSplitMsP2BF16Hd128`)
    - Kill switch `MLX_OMARCHY_SDPA_SPLIT_Q4=0`, `L=1, S=1024`: `[1486]` (`SdpaDecodeOnlineQ4MaskSinksSg32BF16Hd128`)
    - Default unset `L=4, S=1024`: `[1538, 1014]` (`SdpaDecodeSplitQ4MsP1R4BF16Hd128`, `SdpaDecodeSplitMsP2BF16Hd128`)
- **Live Python Q8 regression test (`tests/test_sdpa_split_q8_ms.py --require-runtime`):** **`ALL_SDPA_SPLIT_Q8_MS_RUNTIME_PARITY_PASS`**.

## 2. 4-Pair Interleaved ABBA (`MLX_OMARCHY_SDPA_SPLIT_Q4=0` vs Unset Default, `Hq=32, Hkv=8, D=128`, `group_size=64`, `bits=4`, RX 9070, `+502566c`)

Fresh subprocess + 300ms BF16 GEMM clock anchor per leg, 12x batched (`S <= 4096`) or 8x batched (`S >= 8192`) × 4 iters after 2 warmups. **8/8 shapes, 32/32 matched pairs won, zero overlap on every shape:**

| Shape | `=0` legs (med, us) | Unset Default legs (med, us) | Speedup | Pairs |
|---|---:|---:|---:|---|
| `L=1, S=1024` (decode) | `53.2, 52.6, 51.1, 55.7` (`52.9`) | `31.1, 30.9, 31.8, 31.6` (**`31.3`**) | **1.69x (+68.8%)** | **4/4** |
| `L=1, S=2048` (decode) | `72.2, 71.1, 68.6, 71.9` (`71.5`) | `38.8, 39.9, 40.4, 40.8` (**`40.2`**) | **1.78x (+78.1%)** | **4/4** |
| `L=1, S=4096` (decode) | `120.3, 111.2, 114.2, 111.9` (`113.1`) | `56.1, 55.2, 58.1, 57.5` (**`56.8`**) | **1.99x (+99.1%)** | **4/4** |
| `L=1, S=8192` (decode) | `203.7, 205.4, 204.9, 208.2` (`205.1`) | `99.5, 104.6, 101.5, 103.9` (**`102.7`**) | **2.00x (+99.7%)** | **4/4** |
| `L=1, S=16384` (decode) | `384.7, 379.9, 377.5, 381.4` (`380.7`) | `171.0, 169.6, 169.8, 171.6` (**`170.4`**) | **2.23x (+123.4%)** | **4/4** |
| `L=4, S=1024` (verify) | `194.0, 194.8, 191.9, 192.6` (`193.3`) | `57.7, 60.1, 58.4, 60.2` (**`59.2`**) | **3.26x (+226.3%)** | **4/4** |
| `L=4, S=4096` (verify) | `751.5, 748.2, 735.5, 747.2` (`747.7`) | `155.5, 161.0, 151.2, 159.7` (**`157.6`**) | **4.74x (+374.4%)** | **4/4** |
| `L=4, S=8192` (verify) | `1715.7, 1705.5, 1648.8, 1713.3` (`1709.4`) | `299.3, 300.3, 289.0, 303.3` (**`299.8`**) | **5.70x (+470.2%)** | **4/4** |

*(Forced `MLX_OMARCHY_SDPA_SPLIT_Q4=1` also won `L=1, S=512`: `36.2 -> 28.6 us`, `1.26x / +26.3%`, 4/4 pairs; default threshold stays `k_len >= 1024` to mirror `SdpaDecodeSplitQ8Ms`.)*

# Wave64 `16x16x16` Causal Flash Prefill SDPA: BF16 `hd=256` & FP16 `hd=64/128/256` — Verification Receipt

- **Date:** 2026-12-13
- **Measured exact-head wheel (pre-rebase):** `mlx-omarchy 0.32.4.dev202612132130+2962d00` (`core.cpython-314-aarch64-linux-gnu.so=sha256:bb56eabc4725e0fe`, `libmlx.so=sha256:b1fe244f5e826e4e`). Rebased cleanly onto post-`#2339` `main` (appending the 4 `SdpaCausalFlashCoopmat16*` enums after `GatherQmmQ4W2R2S8Wsum{BF16,F16}`, shifting their IDs by +2: `1541..1544 -> 1543..1546`; shader and dispatch logic byte-identical to `2962d00`).
- **Hardware / Driver:** AMD Radeon RX 9070 (`RADV GFX1201`), Mesa `26.3.1-arch1.3`, Vulkan `1.4.363`, `/usr/share/vulkan/icd.d/radeon_icd.json`.
- **Change:** Parameterized `shaders/sdpa_prefill_flash_causal_coopmat16.comp` with `-DHEAD_DIM={64u,128u,256u}` and `-DUSE_FP16=1` (existing BF16 `hd=128` SPIR-V byte-identical; 5,120 B shared memory independent of `HEAD_DIM`; native two-part `float16_t` probability split under `USE_FP16`), registered `SdpaCausalFlashCoopmat16BF16Hd256` (under `BF16_DIRECT`) and `SdpaCausalFlashCoopmat16F16{Hd64,,Hd256}` (unconditional, supporting FP16-only WMMA drivers too), pinned all 4 to wave64 in `compute.cpp`, and wired aligned + ragged-padded dispatch in `primitives.cpp` (`MLX_OMARCHY_SDPA_CAUSAL_FLASH=0` kill switch, `MLX_OMARCHY_SDPA_CAUSAL_FLASH_PAD=0` for ragged pad). Zero `device.h` edits.

## 1. Live Correctness, Determinism & Exact Kernel-ID Traces (RX 9070, `+2962d00`)

- Command: `VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json python tests/test_sdpa_causal_flash_coopmat16_ext.py --require-runtime --expected-rev 2962d00`
- **10/10 float64 NumPy parity + run-to-run bit-determinism cases PASS:** BF16 `hd=256` aligned/KV-prefix/ragged (`73x137`), F16 `hd=128` aligned/GQA+prefix/ragged (`77x133`, `max_abs=7.27e-05`), F16 `hd=64` aligned/ragged, F16 `hd=256` aligned/ragged (`max_abs=1.10e-04`).
- **8/8 exact kernel-ID traces PASS (measured on `+2962d00`; post-`#2339` rebased `compute.h` IDs shift +2 to `1543/1544/1545/1546`):** `bf16_hd256_aligned/ragged: [1541]` (`1543` post-rebase), `f16_hd64_aligned: [1542]` (`1544`), `f16_hd128_aligned/ragged: [1543]` (`1545`), `f16_hd256_aligned: [1544]` (`1546`), `bf16_hd256_kill: [26, 1203, 26]`, `f16_hd128_kill: [419, 1202, 419]`.

## 2. Op-Level 12-Shape 4-Pair Interleaved ABBA (`MLX_OMARCHY_SDPA_CAUSAL_FLASH=0` vs Unset Default, RX 9070, `+2962d00`)

Fresh subprocess + 300ms BF16 GEMM clock anchor per leg. **12/12 shapes won, 47/48 matched pairs:**

| Shape | `=0` legs (med, ms) | Unset Default legs (med, ms) | Speedup | Pairs |
|---|---:|---:|---:|---|
| `BF16 hd=256 (16/4) S=512` | `2.04, 2.30, 2.44, 2.21` (`2.26`) | `0.41, 0.52, 1.22, 0.36` (**`0.46`**) | **4.88x (+388.4%)** | **4/4** |
| `BF16 hd=256 (16/4) S=777` (ragged) | `4.06, 4.65, 4.93, 4.61` (`4.63`) | `1.12, 1.53, 0.99, 0.62` (**`1.06`**) | **4.38x (+337.5%)** | **4/4** |
| `BF16 hd=256 (16/4) S=2048` | `22.85, 29.64, 30.55, 29.47` (`29.55`) | `1.47, 1.67, 2.04, 2.24` (**`1.86`**) | **15.89x (+1488.9%)** | **4/4** |
| `BF16 hd=256 (16/4) S=4096` | `70.64, 92.45, 94.40, 87.11` (`89.78`) | `4.34, 5.39, 5.77, 5.35` (**`5.37`**) | **16.71x (+1570.9%)** | **4/4** |
| `F16 hd=128 (16/16) S=512` | `0.56, 1.57, 0.78, 0.60` (`0.69`) | `0.26, 0.28, 0.73, 0.89` (**`0.50`**) | **1.36x (+36.1%)** | **3/4** |
| `F16 hd=128 (16/16) S=777` (ragged) | `0.89, 1.05, 2.77, 0.94` (`0.99`) | `0.58, 0.53, 0.58, 0.50` (**`0.55`**) | **1.79x (+79.3%)** | **4/4** |
| `F16 hd=128 (16/16) S=2048` | `3.32, 4.45, 4.01, 3.91` (`3.96`) | `0.71, 0.82, 0.84, 1.77` (**`0.83`**) | **4.77x (+377.3%)** | **4/4** |
| `F16 hd=128 (16/16) S=4096` | `10.66, 13.72, 13.56, 12.16` (`12.86`) | `1.92, 2.31, 2.47, 2.34` (**`2.33`**) | **5.53x (+453.1%)** | **4/4** |
| `F16 hd=64 (16/8) S=1024` | `0.89, 1.21, 1.78, 0.95` (`1.08`) | `0.28, 0.32, 0.39, 0.31` (**`0.31`**) | **3.47x (+247.2%)** | **4/4** |
| `F16 hd=64 (16/8) S=2048` | `2.02, 3.33, 2.54, 2.21` (`2.37`) | `0.53, 0.62, 0.63, 0.63` (**`0.62`**) | **3.79x (+279.4%)** | **4/4** |
| `F16 hd=256 (16/4) S=1024` | `1.73, 2.24, 2.17, 2.06` (`2.11`) | `0.57, 0.71, 0.62, 0.68` (**`0.65`**) | **3.23x (+223.0%)** | **4/4** |
| `F16 hd=256 (16/4) S=2048` | `5.10, 7.18, 6.70, 6.07` (`6.39`) | `1.52, 1.69, 2.40, 1.79` (**`1.74`**) | **3.67x (+266.7%)** | **4/4** |

## 3. Real End-to-End Model Prefill 4-Pair ABBA (`pf2048`, RX 9070, `+2962d00`)

- **`Qwen3.8-9B-mlx-4Bit` (`BF16 hd=256`) `pf2048`:**
  - `=0` legs: `812.0, 821.5, 816.8, 828.0 ms` → median **`819.2 ms` (`2,500.1 tok/s`)**, next token `13224` (4/4)
  - Unset default legs: `679.0, 688.4, 686.1, 680.5 ms` → median **`683.3 ms` (`2,997.0 tok/s`)**, next token `13224` (4/4)
  - **Result:** **`1.199x` (+19.88% end-to-end prefill)**, **4/4 unanimous zero-overlap pairs**, 8/8 identical greedy next token `13224`.
- **`Qwen1.5-MoE-A2.7B-Chat-4bit` (`F16 hd=128`) `pf2048`:**
  - `=0` legs: `1294.8, 1293.7, 1296.5, 1286.1 ms` → median **`1,294.2 ms` (`1,582.4 tok/s`)**, next token `13617` (4/4)
  - Unset default legs: `1218.1, 1243.2, 1216.7, 1206.8 ms` → median **`1,217.4 ms` (`1,682.3 tok/s`)**, next token `13617` (4/4)
  - **Result:** **`1.063x` (+6.31% end-to-end prefill)**, **4/4 unanimous zero-overlap pairs**, 8/8 identical greedy next token `13617`.

## 4. Falsified Arm (Logged Honestly)

- Admitting Apple M5 NAX single-subgroup 32-lane flash kernels (`MLX_OMARCHY_SDPA_FLASH_NAX_F16=1`, `MLX_OMARCHY_SDPA_FLASH_NAX_BF16=1`) on RADV GFX1201 measured **1.3x–10x slower** across every tested `F16` and `BF16` shape (`F16 hd=128 S=2048`: `5.40 ms` vs `0.83 ms` wave64; `BF16 hd=256 S=4096`: `107.64 ms` vs `5.37 ms` wave64) and was rejected.

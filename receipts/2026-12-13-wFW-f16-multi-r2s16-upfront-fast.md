# Float16 Multi-Weight Q4 Decode GEMV (`QmmVecQ4MultiSubgroupF16R2S16W2UpfrontFast` & `UpfrontFast3M`) — Verification Receipt

- **Date:** 2026-12-13
- **Measured exact-head wheel:** `mlx-omarchy 0.32.4.dev202612131813+4286360` (`core.cpython-314-aarch64-linux-gnu.so=sha256:bb56eabc4725e0fe`, `libmlx.so=sha256:b5017ac26c481513`; code byte-identical to PR head).
- **Hardware / Driver:** AMD Radeon RX 9070 (`RADV GFX1201`), Mesa `26.3.1-arch1.3`, Vulkan `1.4.363`, `/usr/share/vulkan/icd.d/radeon_icd.json`.
- **Change:** Added two float16 SPIR-V builds of existing `shaders/qmm_vec.comp` (zero `.comp` edits, zero `device.h` edits, 0-ULP bit-exact):
  - `QmmVecQ4MultiSubgroupF16R2S16W2UpfrontFast` (`k=1533`, `-DSLOTS_PER_GROUP=16 -DQMM_W2_UPFRONT=1 -DQMM_FAST_ONLY=1 -DQMM_VEC_NO_SWIGLU=1`, pinned to `512u`): covers fused multi-weight F16 Q4 g64 GEMV groups with addend/bias/residual or `>3` members when `K % 512 == 0` and all `N % 8 == 0`.
  - `QmmVecQ4MultiSubgroupF16R2S16W2UpfrontFast3M` (`k=1534`, same flags + `-DQMM_MULTI_3M_PLAIN=1`, pinned to `512u`): covers plain addend-free `<= 3`-member groups (`GateUp`, bias-free `QKV`), shrinking RADV GFX1201 code size from `27,436` bytes (`4,995` insns, `333` branches) in `QmmVecQ4MultiSubgroupF16R2S8W2` (`k=1481`) down to `6,532` bytes (`1,189` insns, `40` branches).
  - Kill switch: `MLX_OMARCHY_MULTI_F16_R2S16=0`.

## 1. Live C++ 0-ULP Bit-Exact Differential Verification (`omarchy_fused_chain_tests`, exact-head `4286360`, RX 9070)

- Command: `VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json omarchy_fused_chain_tests --test-case="*eager q4 f16 decode gemv*"`
- Result: **4/4 test cases passed, 4,119/4,119 assertions passed, 0 failed**, verifying 0-ULP bit-exact output (`expect_bit_exact`) and exact kernel dispatch for both `QmmVecQ4MultiSubgroupF16R2S16W2UpfrontFast3M` (plain 3-member QKV) and `QmmVecQ4MultiSubgroupF16R2S16W2UpfrontFast` (bias/addend 3-member QKV), plus preserving `gemv-f16-multi-r2s8w2` and `gemv-f16-multi-r2s4w2`.

## 2. Op-Level 4-Pair Interleaved ABBA (`MLX_OMARCHY_MULTI_F16_R2S16=0` vs default ON, distinct `x` per call × 16 reps × 5 iters, fresh subprocess + 300ms clock anchor per leg, `+4286360`, RX 9070)

**5/5 shapes, 20/20 matched pairs won:**

| Shape | Kernel | `=0` legs (med, us) | Default ON legs (med, us) | Speedup | Pairs |
|---|---|---:|---:|---:|---|
| `QKV_2048x3` | `UpfrontFast3M` (`1534`) | `36.9, 39.4, 40.0, 39.7` (`39.54`) | `30.7, 31.2, 31.0, 30.8` (**`30.89`**) | **1.280x (+28.0%)** | **4/4** |
| `GateUp_5632x2` | `UpfrontFast3M` (`1534`) | `46.1, 50.6, 51.7, 51.8` (`51.16`) | `38.4, 40.8, 41.2, 41.5` (**`40.99`**) | **1.248x (+24.8%)** | **4/4** |
| `OutRes_2048_add` | `UpfrontFast` (`1533`) | `27.0, 27.8, 28.7, 27.1` (`27.47`) | `20.6, 23.0, 22.4, 23.3` (**`22.71`**) | **1.210x (+21.0%)** | **4/4** |
| `GateUp_9728x2` | `UpfrontFast3M` (`1534`) | `62.9, 75.4, 77.9, 76.7` (`76.03`) | `58.4, 63.8, 64.2, 64.7` (**`64.00`**) | **1.188x (+18.8%)** | **4/4** |
| `QKV_2048x3_bias` | `UpfrontFast` (`1533`) | `41.5, 44.4, 44.7, 43.0` (`43.70`) | `35.8, 39.8, 38.5, 39.2` (**`38.87`**) | **1.124x (+12.4%)** | **4/4** |

## 3. End-to-End `Qwen1.5-MoE-A2.7B-Chat-4bit` (`FP16`) Dispatch Trace & 4-Pair Interleaved ABBA (`+4286360`, RX 9070)

- **Dispatch trace (`ctx=512`, default unset env):** `435` total dispatches; `QmmVecQ4MultiSubgroupF16R2S16W2UpfrontFast` (`k=1533`) fires `48` times per decode token (replacing `48` of the `96` `k=1481` `R2S8W2` dispatches; the remaining `48` have `K % 512 != 0` or fused SwiGLU).
- **4-pair interleaved ABBA (`A, B, B, A, A, B, B, A`, `ctx=512`, `WARM=4, N=48` tokens, fresh subprocess + 300ms clock anchor per leg):**
  - `A` (`MLX_OMARCHY_MULTI_F16_R2S16=0`): `60.76, 52.48, 62.96, 49.57 tok/s` → median **`56.62 tok/s`**
  - `B` (default ON): `72.39, 58.02, 71.78, 61.23 tok/s` → median **`66.50 tok/s`**
  - **Matched pairs:** Pair 1 `+19.1%` (`60.76 -> 72.39`), Pair 2 `+10.6%` (`52.48 -> 58.02`), Pair 3 `+14.0%` (`62.96 -> 71.78`), Pair 4 `+23.5%` (`49.57 -> 61.23`).
  - **Result:** **`1.174x` (+17.45%)**, **4/4 unanimous matched pairs won**, **8/8 identical 52-token greedy SHA256 digest `b8c4c2eb7610a43e`**.

## 4. Falsified Single-Weight F16 Probe Arms (Omitted From PR)

Built and ABBA-tested on RX 9070 on probe branch `wFW/radv-f16-q4-gemv` (`0b2aeae`) and omitted from this PR because they did not beat shipped `QmmVecQ4WordSubgroupF16R2S4W2`:
- `QmmVecQ4WordSubgroupF16R2S4W2FastB1` with `QMM_F16_NO_MIX` (reduced RADV `v_fma_mix_f32` and grew `v_dual_fmac_f32` from `0 -> 63` / code size `2644 -> 1668` B): `SW_2048` `-0.5%`, `SW_5632` `-0.9%`, `SW_9728` `-0.2%` (existing `R2S4W2` is already memory-latency/BW-bound on RDNA4).
- `QmmVecQ4WordSubgroupF16R2S32W2FastB1` (LM head `N=151936`): `336.83 -> 354.78 us` (`-5.1%`, 1/4 pairs — 1024-thread WG loses to 128-thread `R2S4W2` on RX 9070).

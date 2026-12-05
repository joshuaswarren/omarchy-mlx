# M4 Pro (G16S): Boolean-Mask Flash Prefill for `head_dim=256` (`SdpaMaskFlashCoopmatBF16SteelHd256`)

- **Date**: 2026-12-05
- **Hardware**: Apple M4 Pro (G16S, 20 GPU cores, 48 GB unified memory, Arch Linux ARM64, Honeykrisp Vulkan ICD)
- **Base commit**: `origin/main` (`96d93ee6`)
- **Kernel**: `SdpaMaskFlashCoopmatBF16SteelHd256` (`shaders/sdpa_prefill_flash_steel_hd256_mask.comp`)
- **Env override**: `MLX_OMARCHY_SDPA_FLASH_STEEL_MASK=0|1` (default ON on G16S / Steel-eligible parts)

## Design Summary

1. **`ScaledDotProductAttention::supports_bool_mask()` enabled (`true`)**:
   - Prevents `mlx/fast.cpp` from materializing 3 full `(B, H, Lq, Lk)` bf16 buffers per layer (`full_like(0)`, `full_like(min)`, `where`) on every boolean-mask SDPA call (e.g. 29 sliding-window layers in Gemma-3-4B).
   - Non-flash routes (`Wave 5D/6C/9H`, decode mask, composed bf16/f16/f32) use a lazy `get_additive_mask` helper that collapses `stride==0` broadcast axes before running `Select`, then re-broadcasts with `stride=0`, preserving 0-ULP bit-identical output across all fallback routes (`bf16` HD=128 prefill/decode, `bf16` HD=256 decode, `f16`, `f32`).
2. **`SdpaMaskFlashCoopmatBF16SteelHd256` (256 threads, 8 subgroups, 64 query rows/WG, `KT=16`, `PAD=0`)**:
   - Separate `s_k[16*256]` + `s_v[16*256]` bf16 shared buffers (`16,384 B` total, 2 WGs/core on 32 KiB LDS).
   - Streams `Q` from L1 and cooperatively stages `K`/`V` tiles.
   - Reads boolean masks directly as packed 32-bit words (`uint m[]`, no 8-bit storage extension required).
   - Fast empty-tile skip: each subgroup scans its exact `8 x 16` mask rectangle (1 packed `u32` load per lane on 4-byte aligned runs) and writes 1 bf16 flag into `s_k[(t & 1) * 8 + sub]` (zero extra shared memory). Fully masked 64x16 tiles skip K/V staging and all 64 MMAs (~75% of tiles at `L=4096, W=1024`); active tiles also skip MMAs for individually masked subgroups.
   - Guards `exp2(sv - mnew)` when `sv <= NEGINF * 0.5` and `inv_l = (l_run > 0.0) ? (1.0 / l_run) : 0.0` (exact `0.0` for all-false rows, zero NaN).
   - Supports arbitrary 2D/3D/4D boolean masks broadcast to `(B, H, Lq, Lk)` with `strides[3] == 1`, ragged `Lq`/`Lk`, GQA, and fused `(1, H, Lq, 256) -> (1, Lq, H*256)` transpose output.

## Isolated Benchmark (`H=8, Hkv=4, HD=256, W=1024`, sliding-window bool mask)

Single-build comparison (`MLX_OMARCHY_SDPA_FLASH_STEEL_MASK=0` vs `=1`, median of 6 runs after 2 warmups):

| Shape (`L`, `W`) | `STEEL_MASK=0` | `STEEL_MASK=1` | Speedup | Peak VRAM `=0` | Peak VRAM `=1` | VRAM Delta |
|---|---:|---:|---:|---:|---:|---:|
| `L=1024, W=1024` | 5.25 ms | **1.65 ms** | **3.18x** | 118.5 MB | **13.6 MB** | **-88.5%** |
| `L=2048, W=1024` | 19.83 ms | **4.29 ms** | **4.62x** | 448.8 MB | **29.4 MB** | **-93.4%** |
| `L=4096, W=1024` | 75.61 ms | **10.08 ms** | **7.50x** | 1,744.9 MB | **67.1 MB** | **-96.2%** |

## End-to-End 3-Pair Interleaved ABBA (`gemma-3-4b-it-qat-4bit`, `A = STEEL_MASK=0`, `B = default`)

Full `model(prompt)` prefill on `README.md` prose tokens (3 timed runs/leg after warmup, interleaved `A B B A A B`):

| Context | `A` (`STEEL_MASK=0`) tok/s | `B` (default) tok/s | Median Delta | Range Disjoint | Peak VRAM (`A` -> `B`) |
|---|---:|---:|---:|---|---:|
| `PP=2048` | 624.01, 624.33, 624.16 (med **624.16**) | 728.32, 728.74, 728.69 (med **728.69**) | **+16.75%** (-470.7 ms) | **3/3 disjoint** | 8,237.5 -> 7,751.0 MB (-486.5 MB) |
| `PP=4096` | 535.49, 536.75, 536.57 (med **536.57**) | 706.76, 712.14, 718.61 (med **712.14**) | **+32.72%** (-1,882.0 ms) | **3/3 disjoint** | 12,308.0 -> 11,335.1 MB (-972.9 MB) |

(Note: Gemma-3-4B also has 5 global causal HD=256 layers per forward pass; on `origin/main` without causal HD=256 flash, those 5 layers still allocate composed scores, which accounts for the remaining peak VRAM.)

## Numerical Parity & Verification

- **Unit tests (`tests/test_sdpa_mask_hd256.py`)**: 8/8 passed on GPU (sliding window 2D, sliding window 1024 with transpose fold, causal bool mask, document block-diagonal, ragged `Lq=137, Lk=211`, per-batch/per-head 4D mask, all-false rows & empty tiles, scalar `False` fallback). All within `max_abs < 0.03`, `rel_rms < 0.005` vs FP64 reference, zero NaN/Inf, bit-deterministic.
- **Fallback 0-ULP parity**: Exact `max_diff = 0.0` vs explicit additive `where` mask across `bf16` HD=128 prefill, `bf16` HD=128 decode (`Lq=1`), `bf16` HD=256 decode (`Lq=1`), `f16` HD=128, and `f32` HD=128.
- **Real-prose `README.md` NLL parity (`gemma-3-4b-it-qat-4bit`)**:
  - `L=2048`: `2.859371` (`=0`) vs `2.860006` (default), delta `+0.000635` nats, `top1=236772` exact, `det=True`.
  - `L=4096`: `2.501710` (`=0`) vs `2.501769` (default), delta `+0.000059` nats, `top1=107` exact, `det=True`.
- **Wiring & host tests**: `scripts/check_compute_kernel_wiring.py` OK; `tests/test_g18g_fast_decode.py` 12/12 OK; `tests/test_sdpa_mask_hd256.py` skips cleanly on mlx-less runners.

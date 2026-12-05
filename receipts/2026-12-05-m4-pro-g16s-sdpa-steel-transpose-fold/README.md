# M4 Pro (G16S): fold SDPA out-transpose directly into SdpaCausalFlashCoopmatBF16Steel + fix fold handle retention

## Summary

1. **Direct `(1, S, H*D)` output store in `SdpaCausalFlashCoopmatBF16Steel`**:
   - Adds a 1-line `o_headstride` override (`params.out_strides[1]`) to `sdpa_prefill_flash_steel.comp` so `SdpaCausalFlashCoopmatBF16Steel` can write `(1, S, H*D)` directly into the planned `Reshape(Transpose(SDPA, {0,2,1,3}), {1, S, H*D})` buffer without allocating SDPA's intermediate `(1, H, S, D)` buffer and without running `CopyGeneralBF16`.
   - Zero new shader variants, zero `ComputeKernel` enum additions, **0-ULP bit-identical** (`0` logit bit diffs).
2. **Fixes `SdpaTransposeFold` handle retention (`+1,152 MB` -> `+0.1 MB` peak VRAM at 4k prefill)**:
   - `commit_sdpa_transpose_out()` previously left `fold.reshape` and `fold.chain` pinned inside `EagerFusionState` until `~EagerFusionScope()` at end of eval, pinning all 36 layers' `(1, S, H*D)` buffers simultaneously (`+288 MB` at 1k, `+1,152 MB` at 4k). Releasing `fold.reshape` and `fold.chain` immediately upon commit eliminates the retention bloat (`+1,152 MB -> +0.1 MB`) and nearly triples the end-to-end 4k prefill gain (`-9.7 ms -> -28.1 ms`).
3. **Planner cache & prescan fixes in `fused_chain.cpp`**:
   - Adds `MLX_OMARCHY_SDPA_TRANSPOSE` to `mix_env` so toggling the flag inside a process invalidates the fold plan template cache.
   - Adds `fast::ScaledDotProductAttention` to the prescan anchor gate so standalone `SDPA -> Transpose -> Reshape` tapes enter the fold planner.

## Hardware & Environment

- Device: Apple M4 Pro (G16S, 20 GPU cores, 48 GB unified memory)
- OS / Driver: Arch Linux ARM64, Honeykrisp Vulkan ICD
- Base commit: `ea0f9775`

## Isolated Microbenchmark (`SDPA(Steel) -> Transpose -> Reshape`, 32Q+8K, D=128, bf16, 15-run median)

| Context | Unfolded (`MLX_OMARCHY_SDPA_TRANSPOSE=0`) | Folded (`=1`) | Speedup | Delta |
|---|---:|---:|---:|---:|
| `T=512` | `0.627 ms` | `0.560 ms` | **1.119x** | `-0.067 ms` (`-10.6%`) |
| `T=1024` | `1.806 ms` | `1.657 ms` | **1.090x** | `-0.149 ms` (`-8.3%`) |
| `T=2048` | `6.293 ms` | `5.941 ms` | **1.059x** | `-0.353 ms` (`-5.6%`) |
| `T=4096` | `23.574 ms` | `22.841 ms` | **1.032x** | `-0.734 ms` (`-3.1%`) |

## End-to-End 3-Pair Interleaved ABBA (`Qwen3-8B-4bit`, single build, `A B B A A B`)

| Context | Unfolded (`=0`) median `[min..max]` | Folded (`=1`) median `[min..max]` | Delta | Peak VRAM | Disjoint | Logit bit diffs |
|---|---:|---:|---:|---:|:---:|---:|
| `PP=1024` | `475.78 [475.37..475.95]` (`2152.3 ms`) | `476.85 [476.81..476.88]` (`2147.4 ms`) | **+0.23%** (`-4.9 ms`) | `5854.9 -> 5855.0 MB` (`+0.1 MB`) | Yes | `0` |
| `PP=4096` | `454.12 [454.00..454.29]` (`9019.6 ms`) | `455.54 [455.48..455.59]` (`8991.6 ms`) | **+0.31%** (`-28.1 ms`) | `10078.9 -> 10079.0 MB` (`+0.1 MB`) | Yes | `0` |

*(Before the `commit_sdpa_transpose_out` retention fix, peak VRAM was `+288.0 MB` at 1k and `+1,152.0 MB` at 4k, and `PP=4096` delta was only `-9.7 ms`.)*

## Verification

- `omarchy_fused_chain_tests` (`-tc="*SdpaCausalFlashCoopmatBF16Steel*"`, aligned `q_len=128` + ragged `q_len=131`): 1/1 test case, 265,224/265,224 bit-exact assertions PASS (`n_ref=2 -> n_got=1`).
- `python3 scripts/check_compute_kernel_wiring.py`: PASS.
- `python3 -m unittest tests/test_g18g_fast_decode.py`: 12/12 PASS.

# Apple M4 Pro (G16S) HD=256 causal flash prefill (`SdpaCausalFlashCoopmatBF16SteelHd256`)

Date: 2026-12-05. Hardware: Apple M4 Pro (`Apple M4 Pro (G16S)`, 20 GPU cores, 48 GB unified memory), Linux `7.3.0-1-41-ARCH`, Mesa `26.3.0-devel (git-c3fd4e7df6)` (Honeykrisp Vulkan ICD). All benchmarks executed exclusively one-at-a-time under an exclusive GPU lock on an idle host with `MLX_DISABLE_COMPILE=1`.

## Summary

`SdpaCausalFlashCoopmatBF16Steel` (`#1739`, `#1758`) handled `head_dim == 128`, leaving `head_dim == 256` full-attention layers in hybrid models (`Qwen3.5-4B-MLX-4bit`, `Qwen3.6-35B-A3B-4bit`, `Gemma3-4B`) on the composed `MatmulQk + Softmax + MatmulPv` path, which materializes O(L^2) attention score matrices (`1.06 GB`–`2.12 GB` per attention op at `L=4096`) and runs at ~`2.05 TFLOPS`.

`SdpaCausalFlashCoopmatBF16SteelHd256` (`shaders/sdpa_prefill_flash_steel_hd256.comp`) extends the G16S Steel flash-prefill path to `head_dim == 256`:
- 256 threads (8 subgroups of 32 lanes = 64 query rows per workgroup).
- Streams `Q` 8x8 tiles from L1 instead of pinning 32 `Q` tiles in registers.
- Cooperatively stages 16-key `K` and `V` tiles into separate `16 x 256` bf16 shared buffers (`8,192 B + 8,192 B = 16,384 B` total, fitting two workgroups per 32 KiB core LDS with only two workgroup barriers per tile).
- Register-resident online softmax (`exp2`), bf16 `P*V` accumulation in f32 (`acc[32]`), causal ragged `k_len` support, chunked KV (`k_len >= q_len`), and zero-copy post-SDPA transpose fold (`(1, H, S, 256) -> (1, S, H*256)`).
- Selected when `steel_selected && head_dim == 256 && max_compute_shared_memory_size >= 16384` (`MLX_OMARCHY_SDPA_FLASH_STEEL=0` kill switch).

## 1. Isolated Causal SDPA Microbenchmark (`head_dim=256`, bf16)

| Shape | `STEEL=0` (composed) | `STEEL=1` (`SteelHd256`) | Speedup | Peak VRAM (`STEEL=0 -> 1`) |
|---|---:|---:|---:|---:|
| `H=8/2`, `L=512` | — | `0.518 ms` (`2.07 TFLOPS`) | — | — |
| `H=8/2`, `L=1024` | — | `1.335 ms` (`3.22 TFLOPS`) | — | — |
| `H=8/2`, `L=2048` | — | `4.468 ms` (`3.84 TFLOPS`) | — | — |
| `H=8/2`, `L=4096` | `33.656 ms` (`2.04 TFLOPS`) | `16.266 ms` (`4.22 TFLOPS`) | **`2.07x`** | `1064.0 -> 40.0 MB` (**`-96.2%`**) |
| `H=16/2`, `L=512` | — | `0.818 ms` (`2.63 TFLOPS`) | — | — |
| `H=16/2`, `L=1024` | — | `2.320 ms` (`3.70 TFLOPS`) | — | — |
| `H=16/2`, `L=2048` | — | `8.303 ms` (`4.14 TFLOPS`) | — | — |
| `H=16/2`, `L=4096` | `66.233 ms` (`2.08 TFLOPS`) | `32.132 ms` (`4.28 TFLOPS`) | **`2.06x`** | `2120.0 -> 72.0 MB` (**`-96.6%`**) |

## 2. End-to-End Single-Build 3-Pair Interleaved ABBA (`A = STEEL=0`, `B = default`)

Base commit: `origin/main` `96d93ee6`. Models: `mlx-community/Qwen3.5-4B-MLX-4bit` (`32f3e8ecf65426fc3306969496342d504bfa13f3`), `mlx-community/Qwen3.6-35B-A3B-4bit` (`38740b847e4cb78f352aba30aa41c76e08e6eb46`).

| Model / Prompt | A (`STEEL=0`) median [runs] | B (default `SteelHd256`) median [runs] | Delta | Peak VRAM (`A -> B`) |
|---|---:|---:|---:|---:|
| `Qwen3.5-4B` `PP=1024` | `732.27` `[732.01, 732.49, 732.27]` tok/s | `746.78` `[746.78, 747.10, 746.66]` tok/s | **`+1.98%`** (`3/3` disjoint) | `3758.1 -> 3586.1 MB` (`-172.0 MB`) |
| `Qwen3.5-4B` `PP=2048` | `735.87` `[735.87, 735.71, 736.06]` tok/s | `757.56` `[757.63, 757.35, 757.56]` tok/s | **`+2.95%`** (`3/3` disjoint) | `5375.1 -> 4775.1 MB` (`-600.0 MB`) |
| `Qwen3.5-4B` `PP=4096` | `712.49` `[712.49, 712.70, 712.15]` tok/s | `750.36` `[750.18, 750.71, 750.36]` tok/s | **`+5.32%`** (`3/3` disjoint) | `9377.1 -> 7153.2 MB` (**`-2223.9 MB`**) |
| `Qwen3.6-35B` `PP=1024` | `411.84` `[398.09, 411.94, 411.84]` tok/s | `412.78` `[404.70, 412.78, 417.48]` tok/s | `+0.23%` | `20188.9 -> 19960.5 MB` (`-228.4 MB`) |
| `Qwen3.6-35B` `PP=2048` | `441.95` `[442.46, 432.86, 441.95]` tok/s | `451.66` `[452.09, 450.71, 451.66]` tok/s | **`+2.20%`** (`3/3` disjoint) | `21936.9 -> 21217.0 MB` (`-719.9 MB`) |

## 3. Numerics & Correctness

- `tests/test_sdpa_steel_hd256.py`: 2/2 pass against fp64 causal SDPA reference (`max_abs < 0.03`, `rel_rms < 0.005`) covering aligned & ragged lengths (`64, 71, 128, 137, 256, 300`), chunked KV (`Lq < Lk`), GQA (`H=8/2`, `H=16/2`, `B=2`), transpose fold (`(1, H, Lq, 256) -> (1, Lq, H*256)`), and run-to-run bit-determinism; cleanly skips on mlx-less runners.
- Teacher-forced NLL on 511 tokens of repo `README.md` (`STEEL=0 -> STEEL=1`):
  - `Qwen3.5-4B`: `2.408995 -> 2.407924` (`-0.001071` nats), `top1 = 13928` (exact match), bit-deterministic across repeats.
  - `Qwen3.6-35B`: `2.270186 -> 2.273599` (`+0.003413` nats), `top1 = 13928` (exact match), bit-deterministic across repeats.

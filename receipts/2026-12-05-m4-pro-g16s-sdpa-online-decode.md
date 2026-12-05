# Apple M4 Pro (G16S) — Short-Context `SdpaDecodeOnline` / `SdpaDecodeOnlineRope` Decode Defaults

- **Date**: 2026-12-05
- **Hardware**: Apple M4 Pro (G16S B1, 20 GPU cores, 48 GB unified memory), Arch Linux aarch64
- **Driver**: Honeykrisp Vulkan ICD (Mesa 26.3.0-devel)
- **Base commit**: `ed6750c9` (`origin/main`)
- **Change**: `overlay/mlx/backend/omarchy/device.h`
  - `sdpa_online_max_keys("G16S", head_dim)`: `319u` for `head_dim == 128`, `767u` for `head_dim == 256` (strictly below `sdpa_split_min_keys("G16S") == 320` and `sdpa_split_wide_min_keys("G16S") == 768`).
  - `sdpa_online_rope_max_keys("G16S", head_dim == 256, has_outgate == false)`: `767u` (retains existing `768u` when `has_outgate == true`, and `0u` for `head_dim == 128`).

## Interleaved 3-Pair ABBA (`A B B A A B`, Single Build, Idle GPU)

- **Arm A (off)**: `MLX_OMARCHY_SDPA_ONLINE_MAX_KEYS=0` (and `MLX_OMARCHY_SDPA_ONLINE_ROPE_MAX_KEYS=0` for models without output gates)
- **Arm B (default)**: compiled G16S defaults active
- **Metric**: greedy `stream_generate` decode throughput (`tok/s`), median of 3 interleaved reps per arm, full greedy token ID SHA-256 comparison, and `mx.get_peak_memory()`.

| Model | Context / Gen | Arm A (med tok/s) | Arm B (med tok/s) | Delta | Disjoint | Greedy IDs | Peak Mem (A / B) |
|---|---|---:|---:|---:|---|---|---|
| `gemma-3-4b-it-qat-4bit` (`HD=256`, no outgate) | `ctx=32`, `TG=128` | 79.52 | **84.63** | **+6.43%** | Yes (3/3) | Identical (`det=True`) | 2623.3 / 2623.3 MB |
| `gemma-3-4b-it-qat-4bit` (`HD=256`, no outgate) | `ctx=256`, `TG=128` | 74.07 | **83.10** | **+12.19%** | Yes (3/3) | Identical (`det=True`) | 2992.8 / 2992.8 MB |
| `gemma-3-4b-it-qat-4bit` (`HD=256`, no outgate) | `ctx=512`, `TG=128` | 68.30 | **81.34** | **+19.09%** | Yes (3/3) | Identical (`det=True`) | 3404.4 / 3404.4 MB |
| `gemma-3-4b-it-qat-4bit` (`HD=256`, handoff) | `ctx=1024`, `TG=128` | 75.40 | 75.38 | -0.03% | Split-K handoff | Identical (`det=True`) | 4214.4 / 4214.4 MB |
| `Qwen3-8B-4bit` (`HD=128`) | `ctx=32`, `TG=128` | 54.11 | **55.30** | **+2.20%** | Yes (3/3) | Identical (`det=True`) | 4555.1 / 4555.1 MB |
| `Qwen3-8B-4bit` (`HD=128`) | `ctx=128`, `TG=128` | 53.21 | **54.82** | **+3.03%** | Yes (3/3) | Identical (`det=True`) | 4695.4 / 4695.4 MB |
| `Qwen3-8B-4bit` (`HD=128`) | `ctx=256`, `TG=64` | 56.38 | **58.94** | **+4.54%** | Yes (3/3) | Identical (`det=True`) | 4938.3 / 4938.3 MB |
| `Qwen3-8B-4bit` (`HD=128`, handoff) | `ctx=512`, `TG=128` | 54.34 | 54.33 | -0.02% | Split-K handoff | Identical (`det=True`) | 5382.3 / 5382.3 MB |
| `Qwen3.5-4B-MLX-4bit` (`HD=256`, outgate) | `ctx=512`, `TG=128` | 85.66 | 85.83 | +0.20% | Parity | Identical (`det=True`) | 3287.6 / 3287.6 MB |
| `Qwen3.5-4B-MLX-4bit` (`HD=256`, handoff) | `ctx=1024`, `TG=128` | 85.85 | 85.86 | +0.01% | Split-K handoff | Identical (`det=True`) | 3921.1 / 3921.1 MB |

## Notes

- For `HD=128` (`Qwen3-8B`), Split-K already outperforms `SdpaDecodeOnline` at `k_len >= 320` (`sdpa_split_min_keys("G16S") == 320`), and `SdpaDecodeOnline` outperforms `SdpaDecodeOnlineRope` across `ctx=32..256`. Capping `sdpa_online_max_keys("G16S", 128) = 319u` and keeping `sdpa_online_rope_max_keys("G16S", 128) = 0u` captures the full `+2.2%..+4.5%` gain below 320 keys with zero regression above.
- For `HD=256`, Split-K takes over at `k_len >= 768` (`sdpa_split_wide_min_keys("G16S") == 768`). Setting `sdpa_online_max_keys("G16S", 256) = 767u` and `sdpa_online_rope_max_keys("G16S", 256, false) = 767u` eliminates the slow native HD=256 decode fallback below 768 keys (`+6.4%..+19.1%` on `gemma-3-4b-it-qat-4bit`) while preserving Split-K at `ctx >= 1024` across all models.

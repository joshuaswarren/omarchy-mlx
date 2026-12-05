# M4 Pro (G16S): FastRopeNormPairSg128BF16 zero-barrier bit-exact paired prefill RMSNorm+RoPE

## Summary

Adds `FastRopeNormPairSg128BF16` (`fast_rope_norm_pair_sg128_bf16.comp`), a zero-barrier, zero-shared-memory 64-thread (`2 x subgroup-32`, `requiredSubgroupSize = 32`) paired bf16 `RMSNorm + RoPE` kernel for `head_dim == 128` (`dims == 128`, `half_dims == 64`, non-traditional, non-passthrough, even offsets and strides), and defaults `MLX_OMARCHY_ROPE_NORM_PAIR` on for prefill sequences (`T >= 16`) on M4 Pro (G16S).

### Why

- Uses an exact 128-element butterfly sum-of-squares reduction via `subgroupShuffleXor` (strides `64 -> 32 -> 16 -> 8 -> 4 -> 2 -> 1` with `precise` ops), matching the shared-memory binary tree of `FastRopeNormBF16W128` / `FastRopeNormPairBF16W64` with **0 ULP / 0 bit diffs** while eliminating all barriers and shared memory.
- At prefill sequence lengths (`T >= 16`), each 32-lane subgroup owns one `(b, t)` position, computes `(cos, sin)` **once**, and transforms all `heads_q` query heads and all `heads_k` key heads at that position — cutting trig ALU by `heads_q + heads_k` (40x on 32Q+8K GQA) and collapsing 2 per-layer dispatches (`Q` and `K`) into 1.
- Decode (`T < 16`) keeps the solo path by default on G16S so decode throughput is unchanged (`0.00%` delta). Controllable via `MLX_OMARCHY_ROPE_NORM_PAIR=0|1` and `MLX_OMARCHY_ROPE_NORM_PAIR_SG128=0|1`.

## Hardware & Environment

- Device: Apple M4 Pro (G16S, 20 GPU cores, 48 GB unified memory)
- OS / Driver: Arch Linux ARM64, Honeykrisp Vulkan ICD
- Base commit: `5051e158`

## Isolated Prefill Microbenchmark (`rms_norm -> transpose -> rope`, 32Q + 8K, D=128, bf16, 25-run median)

| Sequence Length | Solo (`MLX_OMARCHY_ROPE_NORM_PAIR=0`) | `FastRopeNormPairSg128BF16` (`=1`) | Speedup | Delta |
|---|---:|---:|---:|---:|
| `T=512` | `0.444 ms` | `0.202 ms` | **2.20x** | `-54.6%` |
| `T=1024` | `0.741 ms` | `0.250 ms` | **2.96x** | `-66.3%` |
| `T=2048` | `1.464 ms` | `0.356 ms` | **4.12x** | `-75.7%` |
| `T=4096` | `2.651 ms` | `0.529 ms` | **5.01x** | `-80.1%` |

## End-to-End 3-Pair Interleaved ABBA (`Qwen3-8B-4bit`, single build, `A B B A A B`)

| Context | Solo (`=0`) median `[min..max]` | `FastRopeNormPairSg128BF16` (`=1`) median `[min..max]` | Delta | Disjoint | Logit bit diffs |
|---|---:|---:|---:|:---:|---:|
| `PP=1024` | `471.03 [470.90..471.41]` (`2174.0 ms`) | `474.86 [474.79..474.98]` (`2156.4 ms`) | **+0.81%** (`-17.5 ms`) | Yes | `0` |
| `PP=4096` | `438.74 [438.69..438.96]` (`9335.9 ms`) | `442.83 [442.59..442.97]` (`9249.5 ms`) | **+0.93%** (`-86.4 ms`) | Yes | `0` |

## Verification

- Bit-exact parity (`0` bit diffs across all 12 Q/K cases at `T={1, 16, 128}`, contiguous & head/seq-transposed).
- `omarchy_fused_chain_tests` (`-tc="*rope norm pair*,*FastRopeNormPairSg128BF16*"`): 3/3 test cases, 339,220/339,220 bit-exact assertions PASS.
- `python3 scripts/check_compute_kernel_wiring.py`: PASS.
- `python3 -m unittest tests/test_g18g_fast_decode.py`: 12/12 PASS.

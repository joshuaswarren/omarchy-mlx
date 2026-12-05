# M4 Pro (G16S): FastAddRmsNormBF16Vec4 prefill residual-add + RMSNorm fusion

## Summary

Adds `FastAddRmsNormBF16Vec4` (`fast_add_rms_norm_bf16_vec4.comp`), a 256-thread (`local_size_x = 256`, `requiredSubgroupSize = 32`, 8 subgroups per row) `uvec4`-vectorized fused residual-add + RMSNorm kernel for bf16 prefill (`rows > 64`, `row_length >= 32`, `row_length % 8 == 0`, contiguous inputs/outputs), enabled by default on M4 Pro (G16S) and controllable via `MLX_OMARCHY_ADD_NORM_BF16_VEC4=0|1`.

### Motivation

The existing `dispatch_add_norm_pair` only fused small row counts (`rows <= 64`, decode) through `FastAddRmsNormAppleBF16`. At prefill row counts (`rows > 64`), every transformer layer's two residual-add + RMSNorm pairs fell back to two separate dispatches (`BinaryVecBF16(Add)` + `FastRmsNorm*`), performing an extra DRAM write+read round-trip of the residual tensor (`2 * T * D * 2` bytes per pair; 72 pairs per prefill pass on Qwen3-8B).

`FastAddRmsNormBF16Vec4`:
- Reads `uvec4` (8 bf16 values = 16 bytes) per thread per stride from `a` and `b`, computes the exact round-to-nearest-even bf16 residual sum (`float_to_bf16_bits`, bit-identical to `BinaryVecBF16`), writes `out_sum` once, and caches the exact bf16 sum values in registers (`uint s_cache[8]` for up to 32 `uvec4` chunks = `row_length <= 8192`).
- Performs a 2-barrier `subgroupAdd` reduction across the 8 subgroups, then normalizes from registers (zero DRAM re-read of `out_sum` for `row_length <= 8192`; falls back to reading `out_sum` for `row_length > 8192`).
- Compiles on Honeykrisp / AGX (G16S) to 79 half-GPRs, 1024 threads, 0 spills, 0 fills.

## Hardware & Environment

- Device: Apple M4 Pro (G16S, 20 GPU cores, 48 GB unified memory)
- OS / Driver: Arch Linux ARM64, Honeykrisp Vulkan ICD
- Base commit: `c57bf8b0`

## Isolated Microbenchmark (`add(a, b)` + `fast.rms_norm(s, w, 1e-6)`, bf16, 25-run median)

| Shape | Baseline (`MLX_OMARCHY_ADD_NORM_BF16_VEC4=0`) | `FastAddRmsNormBF16Vec4=1` | Speedup | Delta | Eff. BW |
|---|---:|---:|---:|---:|---:|
| `1024 x 4096` | `0.385 ms` (`87.2 GB/s`) | `0.291 ms` (`115.4 GB/s`) | **1.32x** | `-24.5%` | `115.4 GB/s` |
| `2048 x 4096` | `0.645 ms` (`104.1 GB/s`) | `0.429 ms` (`156.4 GB/s`) | **1.50x** | `-33.5%` | `156.4 GB/s` |
| `4096 x 4096` | `1.244 ms` (`107.9 GB/s`) | `0.699 ms` (`192.1 GB/s`) | **1.78x** | `-43.8%` | `192.1 GB/s` |
| `4096 x 2560` | `0.786 ms` (`106.7 GB/s`) | `0.495 ms` (`169.4 GB/s`) | **1.59x** | `-37.0%` | `169.4 GB/s` |
| `4096 x 2048` | `0.669 ms` (`100.4 GB/s`) | `0.429 ms` (`156.4 GB/s`) | **1.56x** | `-35.8%` | `156.4 GB/s` |
| `128 x 12288` | `0.224 ms` (`56.1 GB/s`) | `0.183 ms` (`68.7 GB/s`) | **1.22x** | `-18.3%` | `68.7 GB/s` |

## Numerical Parity (`rows=128`, vs composed `BinaryVecBF16(Add)` + `FastRmsNorm`)

| Width | Residual sum bit diffs | Norm (vector weight) max ULP | Norm (weightless) max ULP | Rel L2 |
|---:|---:|---:|---:|---:|
| `256` | `0` | `0` | `0` | `0.00e+00` |
| `2048` | `0` | `1` | `0` | `7.59e-06` |
| `2560` | `0` | `0` | `0` | `0.00e+00` |
| `4096` | `0` | `1` | `0` | `1.35e-05` |
| `8192` | `0` | `1` | `1` | `1.25e-05` |
| `12288` | `0` | `1` | `0` | `3.86e-06` |

## End-to-End 3-Pair Interleaved ABBA (`Qwen3-8B-4bit`, single build, `A B B A A B`)

| Context | Baseline (`=0`) median `[min..max]` | Enabled (`=1`) median `[min..max]` | Delta | Disjoint | Top-1 token |
|---|---:|---:|---:|:---:|:---:|
| `PP=1024` | `469.70 tok/s [469.39..470.12]` | `471.14 tok/s [471.11..471.28]` | **+0.31%** (`-6.7 ms`) | Yes | `1000` (identical) |
| `PP=4096` (5s cool between legs) | `437.85 tok/s [437.80..438.16]` (`9354.9 ms`) | `439.69 tok/s [439.23..439.70]` (`9315.6 ms`) | **+0.42%** (`-39.3 ms`) | Yes | `198` (identical) |

## Long-Context Real-Prose NLL (`Qwen3-8B-4bit`, 4096 tokens)

- Baseline (`=0`): `2.297222` nats
- Enabled (`=1`): `2.296695` nats (`-0.000527` nats)
- Top-1 token agreement: `4025 / 4096` (`98.27%`)

## Verification

- `python3 scripts/check_compute_kernel_wiring.py`: PASS
- `python3 -m unittest tests/test_g18g_fast_decode.py`: 12/12 PASS
- `omarchy_fast_regression_tests` (includes new `FastAddRmsNormBF16Vec4` test across widths `{256, 2048, 2560, 4096, 8192, 12288}`): 3/3 test cases, 46/46 assertions PASS

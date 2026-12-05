# CopyGeneralU128 and SliceUpdatePairU128: 16-byte vectorized strided copy & KV slice-update

## Summary

Adds `CopyGeneralU128` (`copy_general.comp -DUSE_U128=1`) and `SliceUpdatePairU128` (`slice_update_pair.comp -DUSE_U128=1`), using core GLSL 460 `uvec4` (16-byte) raw-bit transport whenever a same-dtype strided copy or paired bf16/f16 `SliceUpdatePair` has:
- innermost stride `1` on both input(s) and output(s),
- innermost extent divisible by `16 / itemsize` (`16` for 1-byte, `8` for 2-byte, `4` for 4-byte, `2` for 8-byte dtypes),
- base item offsets and all outer strides divisible by `16 / itemsize`.

Enabled by default across all Vulkan devices and controllable via `MLX_OMARCHY_COPY_U128=0|1`. Requires no extra Vulkan extensions beyond core GLSL 460 std430 and is 0-ULP bit-identical to the scalar per-element kernels.

### Motivation

Previously, `CopyGeneral*` and `SliceUpdatePair*` executed one scalar element per thread (`uint16_t` for bf16/f16) with full per-element axis unravel (`%` / `/`) per thread. For attention transposes (`(1, H, T, 128) -> (1, T, H*128)`) and KV-cache slice updates (`(1, H_kv, T, 128)`), the innermost head dimension (`128` or `256` elements = 256 or 512 bytes) is contiguous and 16-byte aligned. Vectorizing to `uvec4` cuts thread count and index-unravel ALU by 8x for 2-byte dtypes (4x for 4-byte, 16x for 1-byte, 2x for 8-byte) and issues coalesced 128-bit loads/stores, bringing 4D SDPA output transposes to 98.8% of raw `vkCmdCopyBuffer` bandwidth.

## Hardware & Environment

- Device: Apple M4 Pro (G16S, 20 GPU cores, 48 GB unified memory)
- OS / Driver: Arch Linux ARM64, Honeykrisp Vulkan ICD
- Base commit: `c57bf8b0`
- Raw contiguous copy ceiling (`33.55 MB` = `1x32x4096x128` bf16): `0.393 ms` (`170.7 GB/s`)

## Isolated Microbenchmarks (25-run median)

| Workload | Baseline (`MLX_OMARCHY_COPY_U128=0`) | Enabled (`=1`) | Speedup | Delta |
|---|---:|---:|---:|---:|
| SDPA output transpose `(1,32,4096,128)->(1,4096,4096)` bf16 | `0.882 ms` (`76.1 GB/s`) | `0.398 ms` (`168.6 GB/s`) | **2.22x** | `-54.9%` |
| SDPA output transpose `(1,32,1024,128)->(1,1024,4096)` bf16 | `0.293 ms` (`57.2 GB/s`) | `0.170 ms` (`98.7 GB/s`) | **1.72x** | `-42.0%` |
| Q/K/V transpose `(1,4096,32,128)->(1,32,4096*128)` bf16 | `0.913 ms` (`73.5 GB/s`) | `0.417 ms` (`160.8 GB/s`) | **2.19x** | `-54.3%` |
| SDPA output transpose `(1,32,2048,128)->(1,2048,4096)` f32 | `0.556 ms` (`120.7 GB/s`) | `0.407 ms` (`165.1 GB/s`) | **1.37x** | `-26.9%` |
| Paired KV `slice_update` `[1,8,4096,128]` into `[1,8,4352,128]` bf16 (incl. base copy) | `0.704 ms` | `0.567 ms` | **1.24x** | `-19.5%` |

## End-to-End 3-Pair Interleaved ABBA (`Qwen3-8B-4bit`, single build, `A B B A A B`)

| Workload | Baseline (`=0`) median `[min..max]` | Enabled (`=1`) median `[min..max]` | Delta | Disjoint | Logit bit diffs |
|---|---:|---:|---:|:---:|---:|
| `PP=1024` | `470.95 [470.68..471.28]` (`2174.3 ms`) | `472.22 [471.52..472.38]` (`2168.5 ms`) | **+0.27%** (`-5.9 ms`) | Yes | `0` |
| `PP=4096` (chunked `step=2048`) | `433.78 [433.66..433.94]` (`9442.6 ms`) | `434.88 [434.70..434.94]` (`9418.6 ms`) | **+0.26%** (`-24.1 ms`) | Yes | `0` |

## Correctness & Verification

- Bit-exact byte parity (`0` byte diffs across all 18 cases): 4D transposes across `bf16, f16, f32, bool, u8, i8, u16, i16, u32, i32, u64, i64, complex64`, negative outer stride flip (`bf16`), rank-5 transpose (`axis_metadata`), unaligned width fallback (`width=12`), and paired KV `slice_update` (contiguous + transposed).
- `python3 scripts/check_compute_kernel_wiring.py`: PASS.
- `python3 -m unittest tests/test_g18g_fast_decode.py`: 12/12 PASS.
- `omarchy_copy_offset_tests` (includes new `CopyGeneralU128` + `SliceUpdatePairU128` test): 32/32 test cases, 131,735/131,735 assertions PASS.

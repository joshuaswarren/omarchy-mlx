# M2 Max (G14C): split-K attention at 8 query heads per key-value head and width 256, 1.37x to 1.66x per call from 768 to 2048 keys, bit-identical

Date: 2026-12-27 01:03 to 01:06 UTC. Author-Model: anthropic/claude-opus-5-6

**The host was not quiet.** The one-minute load average was 1.30 to 1.77 over the run (`load.txt`, one sample every 10 s, 12 CPU cores). Both arms
alternate in one process beside a null arm, and a gain counts only outside the null range. This is not a quiet-host ABBA.

## Change

Pass 1 of the split-K decode attention gave one workgroup all 8 query heads of a key-value head for 128 keys. Qwen4-35B has 2 such key-value heads, so
768 keys ran 12 workgroups on 38 GPU cores. The same shader now also builds with 4, 2 or 1 query heads a workgroup, which gives 2, 4 or 8 times the
workgroups. A head's arithmetic does not depend on the others, so the bits stay.

Default on G14C: 4 workgroups share the heads up to 2048 keys, 2 up to 4096, 1 above. Other parts keep 1. `MLX_OMARCHY_SDPA_SPLIT_SHARE` overrides it.

## One attention call

16 query and 2 key-value heads, width 256, bf16, batch 1, one query token. A leg is 40 chained calls, both passes included. Six blocks of old, new, new,
old. Median of the paired ratios, worst block in brackets.

| Keys | Old, us | 2 share | 4 share | 8 share | Null arm |
|---:|---:|---:|---:|---:|---|
| 512 | 86.1 | 1.32 (1.19) | 1.60 (1.38) | 1.90 (1.63) | 0.884 to 1.137 |
| 768 | 81.6 | 1.39 (1.30) | **1.65 (1.20)** | 1.72 (1.44) | 0.999 to 1.022 |
| 1024 | 81.8 | 1.40 (1.39) | **1.66 (1.64)** | 1.53 (1.51) | 0.995 to 1.008 |
| 1408 | 83.5 | 1.31 (1.14) | **1.50 (1.39)** | 1.24 (1.10) | 0.993 to 1.000 |
| 1536 | 82.7 | 1.31 (1.28) | **1.49 (1.49)** | 1.23 (1.19) | 0.995 to 1.022 |
| 2048 | 82.5 | 1.31 (1.29) | **1.37 (1.36)** | 0.86 (0.85) | 0.993 to 1.010 |
| 3072 | 88.1 | **1.23 (1.17)** | 1.11 (1.09) | 0.76 (0.75) | 0.975 to 1.046 |
| 4096 | 90.2 | **1.17 (1.03)** | 0.99 (0.97) | 0.58 (0.58) | 0.977 to 1.044 |
| 8192 | 114.1 | 0.88 (0.87) | 0.73 (0.73) | 0.46 (0.46) | 0.998 to 1.009 |

Bold is the new default. The split-K route starts at 768 keys on this part, so the 512 row and the 129 row in `sweep.ndjson` were forced.

## Whole decode

An 8-layer cut of mlx-community/Qwen4-35B-A3B-4bit (revision 8f55c017, 6 linear and 2 full attention layers, the model's 3:1 mix), 4 workgroups sharing, 96
greedy tokens, five blocks. Token IDs are identical in every leg. The cut writes meaningless text and is not a full-model result.

| Prompt | Old, tok/s | New, tok/s | Median ratio | Null range |
|---:|---:|---:|---:|---|
| 800 | 177.63 | 177.70 | 1.002, inside the null range | 0.993 to 1.009 |
| 1400 | 176.02 | 176.53 | **1.009** | 0.998 to 1.003 |
| 1900 | 175.16 | 177.01 | **1.009** | 0.994 to 1.005 |

Two such calls are about 3 percent of a decode step here, which bounds the gain. Qwen4 leaves this route above 2048 cached keys, where its indexed attention starts.

## Bits

`omarchy_sdpa_split_tests -tc='*sharing out 8 query heads*'`: 240 of 240 assertions pass, for 1, 2 and 3 key-value heads at 1 to 4097 keys. A build with two head
groups swapped fails 63 of the 240. Every timed leg was also compared byte for byte with the old route. The dispatch trace at 768 keys shows kernels 1728, 1729 and 1730
with 4x6, 8x6 and 16x6 workgroups against 2x6 for kernel 662. All 30 earlier builds of the shader keep their SPIR-V byte for byte.

## Provenance

- Apple M2 Max, 38 GPU cores (G14C B1). Kernel 7.3.0-2-20261110.1-lab-ARCH. Driver vulkan-aurora 1:26.3.0_devel.20261207.236187.ea19aab59df4-3,
  libvulkan_asahi.so sha256 d85408e6e7fbcb6a01d2ad1ed265412304dd0f3e26ed997f3378d109824767b0. Firmware identity: not captured.
- Wheel 0.34.0.dev202612262000+lab.471aef67, commit 471aef67b0, sha256 1ed99f9b37d0e6c1a50861920bccbfbe6551197f98d3746082c57031066c6609, provenance match.
  That commit had the switch off by default. The branch was then rebased onto main and got the G14C default (`sdpa_split_share_select.h`), its test and the
  docs. The three shared shaders and today's shader compile to the same SPIR-V before and after.
- Cut model.safetensors sha256 f447e4b2152a6292024273d99885b10ae31bd52bccb88cf1b89bedcca85a88d7, made by `cut_qwen4.py`.
- GPU timeouts 0, foreign GPU use 0. Temperature: not captured.

    python share_bench.py sweep.ndjson 6 129,512,768,1024,1408,1536,2048,3072,4096,8192
    python model_bench.py qwen4-cut8 model.ndjson 4 5 800,1400,1900

## Not checked

- A quiet host.
- The full Qwen4-35B, and any other part. The M5 Max also starts this route at 768 keys and keeps the old grid until it is timed.

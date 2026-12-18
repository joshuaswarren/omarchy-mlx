# B60 Qwen3.8-9B-4bit prefill profile on current main: no single remaining kernel above the 3% gate except the Q4 prefill qmm (profile only, no code change)

Receipts and raw numbers only. **No code is changed and no speedup is claimed.** Purpose:
record where the 9B hybrid (24 GDN + 8 full-attention layers) prefill time goes on the
Arc Pro B60 after #2576 (wide softmax), #2578/#2583 (allocator scratch reuse) and #2564
(single-pass GDN prefill), so the next kernel lever is chosen from data.

## Setup

Intel Arc Pro B60 (BMG G21, `xe`, Mesa ANV), Intel ICD pinned by exact path, every record's
`device` is `Intel(R) Arc(tm) Pro B60 Graphics (BMG G21)`. Diagnostics wheel built from
`65e32a8b55` (`MLX_OMARCHY_GPU_PROFILE`), patched mlx-lm (1024-row prefill chunks, 16-row
tail alignment), `prefill_bench.py --step 0 --tokens 1 --warm 0`, Qwen3.8-9B-mlx-4Bit,
one run per N. The profiling wheel adds a per-dispatch cost, so the GPU is "busy" only
6.6% (N=2048) and 2.5% (N=512) of the trace window: **shares below are shares of summed
dispatch time, not wall-clock milliseconds**, and no timing claim is made.

## 1. Where the time goes (`top16-n2048.txt`, `top16-n512.txt`, `xray-9b-prefill-n*.json`)

Share of summed dispatch time:

| kernel | N=2048 | N=512 |
|---|---:|---:|
| `QmmPrefillIntelBF16T256` (Q4 qmm, 256-row tile) | 61.3% | 47.6% |
| `GatedDeltaPrefillBF16` (GDN prefill scan) | 10.5% | 8.3% |
| `QmmPrefillIntelBF16S16` (ragged-row tail) | 3.4% | 9.8% |
| `BinaryVecBF16` (all shapes) | 3.3% | 3.4% |
| `QmmPrefillIntelBF16M32` | 2.6% | 2.9% |
| `QmmVecQ4WordSubgroupBF16R2S16` | 2.4% | 6.8% |
| `MatmulBF16CoopmatXe16T256` (attention) | 2.0% | not in top 14 |
| `FastNormGated*` (2 kernels summed) | 2.9% | 1.5% |

Only 8 of 32 layers have attention, so the attention matmul (15.2% on the 4B model, see
`2026-12-17-b60-prefill-xray`, #2585) is 2.0% here; softmax is below the top 16.

## 2. What this says about the next lever

- **No second kernel reaches the 3% default-ON gate on its own.** After the Q4 qmm and the
  GDN scan, every item is at or below 3.4%, and each is a distinct elementwise or norm
  kernel (`small-kernel-shapes-n2048.txt`).
- **The GDN scan is already at its measured bound** (#2544, #2564; the software-pipelined
  variant was slower, `2026-12-17-b60-gdn-scan-pipeline.md`).
- **The Q4 prefill qmm is the only large target.** From the profile, the MLP gate/up shape
  (grid 96 x 4 tiles of 128 columns x 256 rows: N=12288, 1024 rows, K=4096 assumed from
  the model config) runs 3019 us per call, i.e. about 34 TFLOP/s of the bf16 XMX rate
  (modeled; peak not measured on this card). That is headroom, but the tile-structure
  attempts already recorded (double buffer, wide accumulator, direct-A, big tiles in #2542)
  either spilled or were slower, and the two 1024-wide shaders already use the full
  128-register file (`2026-12-17-b60-prefill-xray`).
- **The small kernels sum to roughly 11%** (Binary 3.3, norm-gated 2.9, conv1d 1.3,
  elementwise 1.2, copy 1.4, fused chain 1.0) but each fusion that removes one of them is
  worth about 1%, below the gate by itself. A fusion planned as one change across the GDN
  elementwise tail (norm-gated + elementwise + binary) is the only way to reach 3% from
  this group and is not attempted here.

## 3. Bandwidth-excess bound on the small kernels (`bandwidth_excess.py`, `bandwidth-excess-n2048.txt`)

For every dispatch outside the Q4 qmm, GDN scan and attention-matmul families, the
excess over a 456 GB/s model (sum of the distinct buffer sizes in the record, divided by
the spec rate; buffer sizes can overstate bytes actually touched, so the excess is a lower
bound on the real excess for small shapes and an upper bound where a buffer is only partly
read). Result at N=2048: **all those kernels together carry 12.4% of busy time as excess,
and the largest single (kernel, shape) group is 0.7%** (`FastNormGatedBF16`, 48 calls);
`ConvDw1dBF16` is 0.4% per shape (95 GB/s effective, 2-byte scalar loads), `SwigluBF16`
0.2%. Making every one of them bandwidth-bound would need 25% of that pool to be removed
for a 3% prefill gain, across a dozen kernels and shapes; no single-kernel change can
reach the default-ON gate. The many-calls-of-a-few-microseconds shapes (`op32`
elementwise, 4-32 element `FusedChainF32`, 480-element `BinaryVecBF16`) are dispatch
cost, not bandwidth.

## Limits

- One profiling run per N: shares are stable to a point or two between runs, not further.
- The K dimension of the shapes in section 2 comes from the model config, not from the
  profile record (it carries buffer sizes, not K).
- `QmmVecQ4WordSubgroupBF16R2S16` shows 498 single-row calls in the profile: those are the
  one-token decode step that follows the prefill, not prefill work.
- No timing, no ABBA, no bit-identity test: nothing here is a candidate for default-ON.

Author-Model: anthropic/claude-sonnet-5-5

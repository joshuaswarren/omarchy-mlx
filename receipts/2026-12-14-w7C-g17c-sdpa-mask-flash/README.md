# G17C (M5 Max) default for the boolean-mask flash prefill

Qwen4-35B-A3B-4bit chat on an M5 Max fails when a prompt passes about
16K tokens:

    ValueError: [omarchy] ScaledDotProductAttention compute dispatch binds
    2147483648 bytes at storage-buffer binding 2; this device's
    maxStorageBufferRange is 2147483647 bytes.

Without the Metal sparse-attention kernel, qwen4_exp prefills every chunk
below `sparse_prefill_min_context` (32768) as a dense SDPA with a bool mask
`[B, 1, S, K]` (`_key_mask`). The composed route stores f32 scores
`[B, 16, rows, K]` in one buffer. The allocator rounds that buffer to one
of 8 sizes per power of two (`round_size`). As a result, a 2048-row chunk
past 15,360 keys binds 2 GiB, one byte over the Borealis limit.

`SdpaMaskFlashCoopmatBF16SteelHd256` (#1778) takes exactly these calls
without materializing scores. Until now it defaulted on only where the
Steel route is selected (G16S). This change adds G17C.

Setup:
- Part and driver: Apple M5 Max (G17C B1), Borealis (Mesa 26.3.0-devel d4ad4a4dce).
- Wheel: `mlx_omarchy-0.32.4.dev202612120451+34387a232` (aarch64, cp314), the
  `w7s-g17s-kit` release asset. It was unpacked onto `PYTHONPATH` by
  `kitrun.sh`, not installed.
- The route's host block in `primitives.cpp` (166 lines) and
  `shaders/sdpa_prefill_flash_steel_hd256_mask.comp` are byte-identical to
  main `77a4c54f3`.

The two settings compared:
- Off: `MLX_OMARCHY_SDPA_FLASH_STEEL_MASK` unset, which is the composed route G17C took before this change.
- On: `=1`, the route this change selects by default.

## Qwen4 prefill shapes (`sdpa_kit.py`, `sdpa_kit.out`)

16 heads, 2 kv heads, head_dim 256, 2048 query rows. The mask is
indexer-like: 512 blocks of 4 keys per query, causal. Times are for the
second call.

| B | K | density | off | on | max abs diff | mean abs diff |
|---|---:|---:|---|---:|---:|---:|
| 1 | 8192 | 0.242 | 0.071 s | 0.033 s | 1.95e-3 | 4.48e-5 |
| 2 | 4096 | 0.464 | 0.068 s | 0.030 s | 1.95e-3 | 4.61e-5 |
| 1 | 16384 | 0.124 | refused, 2147483648-byte scores | 0.071 s | | |
| 2 | 8192 | 0.243 | refused, 2147483648-byte scores | 0.068 s | | |
| 1 | 32768 | 0.062 | refused, 4294967296-byte scores | 0.133 s | | |

The mean |output| is 2.96e-2. Every "on" output was finite.

## Other masked head_dim 256 shapes (`sdpa_sweep.py`, `sdpa_sweep.out`)

16 heads, 8 kv heads. Each time is the median of 5 warm calls. The two
masks:
- causal+pad: a bool causal mask with 37 left-padded keys on the second
  batch row.
- window1024: a causal sliding window.

The diff covers rows that have at least one key.

| shape | mask | off ms | on ms | speedup | max abs diff |
|---|---|---:|---:|---:|---:|
| B=2 Lq=64 K=64 | causal+pad | 0.28 | 0.19 | 1.44x | 1.56e-2 |
| B=2 Lq=64 K=64 | window1024 | 0.27 | 0.20 | 1.40x | 1.56e-2 |
| B=2 Lq=512 K=512 | causal+pad | 2.33 | 0.91 | 2.56x | 1.56e-2 |
| B=2 Lq=512 K=512 | window1024 | 2.30 | 0.91 | 2.52x | 1.56e-2 |
| B=2 Lq=2048 K=2048 | causal+pad | 32.51 | 9.71 | 3.35x | 1.56e-2 |
| B=2 Lq=2048 K=2048 | window1024 | 31.86 | 7.73 | 4.12x | 1.56e-2 |
| B=2 Lq=512 K=4608 | causal+pad | 19.86 | 11.41 | 1.74x | 9.77e-4 |
| B=2 Lq=512 K=4608 | window1024 | 19.90 | 3.13 | 6.36x | 1.95e-3 |
| B=1 Lq=2048 K=2048 | causal+pad | 16.53 | 5.27 | 3.14x | 1.56e-2 |
| B=1 Lq=2048 K=2048 | window1024 | 16.58 | 4.10 | 4.04x | 1.56e-2 |
| B=1 Lq=2048 K=8192 | causal+pad | 70.44 | 33.42 | 2.11x | 4.88e-4 |
| B=1 Lq=2048 K=8192 | window1024 | 70.31 | 6.09 | 11.54x | 1.95e-3 |

1.56e-2 is one bf16 step for outputs between 2 and 4: rows with a single
key return that key's value row.

Fully masked rows (the padding) are filler that the two routes define
differently: composed returns the mean of v under the finite floor, flash
returns zeros. G16S already behaves this way, and mlx-lm never reads
those rows.

## Qwen4-35B-A3B-4bit end to end (`q4kit.py`, `q4kit.out`)

mlx-lm BatchGenerator, prefill step 2048, 16 greedy tokens. The prompt is
the CPython LICENSE text, tokenized and repeated to the prompt length. The
model loads `strict=False`, as the serving launcher does.

| prompt tokens | off | on |
|---:|---|---|
| 14,000 (ABBA) | 16.9 s, 19.2 s | 13.5 s, 14.0 s |
| 18,300 | refused (shapes above) | 19.6 s |
| 30,000 | refused (shapes above) | 33.3 s |

At 14,000 tokens the generated tokens are identical (16/16), and so is
the first-step top-1. The first-step logprobs differ by at most 1.0 over
the top-20 tokens and 1.25 over the whole vocabulary, at a token with
logprob -24.1.

## Not covered

- Other M5 parts. G17S keeps the Steel rule.
- A wheel built from this branch. The change only flips the default; the
  `=1` runs above take the same route through the same code.
- Kill switches are unchanged: `MLX_OMARCHY_SDPA_FLASH_STEEL_MASK=0` and
  `MLX_OMARCHY_SDPA_CAUSAL_FLASH=0`.

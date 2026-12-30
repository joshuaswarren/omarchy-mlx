# 13-inch M1 (G13G): causal prefill attention with plain K and V reads, kernel +36% to +45%, whole prompts up to +13%, bit-identical

Date: 2026-12-23. Author-Model: anthropic/claude-opus-5-6

## Change

The one-KV-head `Q_CHUNK=8` causal flash kernels get `PLAIN_KV` twins that read K and V with plain indexing instead of
`coopMatLoad`:

- **Why it helps.** From a buffer, `coopMatLoad` redoes 64-bit address math on every load. The twins need fewer
  instructions and registers, so more threads run at once. The M1's default kernel goes from 2483 to 2221 instructions
  and from 384 to 512 threads.
- **K on the left.** In the shared-memory softmax form, K is the left operand and the scores accumulate transposed. A
  lane then reads two neighbouring values of one key instead of one value from each of two keys. The register softmax
  form needs the scores by query row and keeps K on the right.

The products and their order do not change, so the output is bit-identical. On by default on G13G only.
`MLX_OMARCHY_SDPA_FLASH_PLAIN_KV=0` restores the old kernels and `1` turns the twins on for any part.

## Kernel speed

`kernels.log`: old and new interleaved, 8 rounds forwards and backwards, two passes, random inputs, 32 query heads and
8 KV heads. In the log, `rs`, `rs_tail`, `shipped` and `tail` are the old kernels and `f_...` the new ones.

| Kernel | Queries, keys | Old | New | Gain, pass 1 / 2 |
|---|---|---:|---:|---:|
| register softmax (M1 default) | 2048, 2048 | 50.21 ms | 34.57 ms | +45.2% / +44.9% |
| register softmax | 512, 512 | 3.62 ms | 2.62 ms | +38.4% / +40.9% |
| register softmax | 2048, 4096 | 148.78 ms | 102.42 ms | +45.3% / +45.3% |
| register softmax, ragged keys | 2101, 2101 | 53.56 ms | 38.91 ms | +37.7% / +36.5% |
| register softmax, ragged keys | 1000, 1027 | 13.46 ms | 9.88 ms | +36.2% / +37.2% |
| shared-memory softmax | 2048, 2048 | 56.30 ms | 40.88 ms | +37.7% / +37.7% |
| shared-memory softmax, ragged keys | 2101, 2101 | 62.19 ms | 44.70 ms | +39.1% / +39.3% |
| shared-memory softmax, ragged keys | 65, 135 | 0.54 ms | 0.47 ms | +16.0% / +13.6% |

## Whole prompts

`prompts.log`: tokens per second, median of 6 rounds, switch off and on interleaved in one process.

| Model | Tokens | Old | New | Gain | Rounds won |
|---|---:|---:|---:|---:|---:|
| mlx-community/Qwen3-1.7B-4bit | 512 | 599.1 | 610.5 | +1.9% | 6/6 |
| mlx-community/Qwen3-1.7B-4bit | 2048 | 524.0 | 553.7 | +5.7% | 6/6 |
| mlx-community/Qwen3-1.7B-4bit | 2101 | 503.4 | 526.2 | +4.5% | 6/6 |
| mlx-community/Qwen3-0.6B-4bit | 512 | 1514.0 | 1583.5 | +4.6% | 6/6 |
| mlx-community/Qwen3-0.6B-4bit | 2048 | 1146.6 | 1297.5 | +13.2% | 6/6 |
| mlx-community/Qwen3-0.6B-4bit | 2101 | 1092.9 | 1221.8 | +11.8% | 6/6 |

## Exactness

- Kernels: all 26 comparisons in `kernels.log` match bit for bit. Two kernels broken on purpose, with a wrong layout
  check and a wrong key, both differ.
- Whole prompts: the final logits and every cache array have the same hash in all legs (`bit_exact: true`).
- `doctests.log`: the new doctest finds 0 differences in 10 cases (`prompts.log` has the case lines). In the whole
  prefill attention test binary 23 of 24 cases pass, with the switch on and off. The one failure is the same both times:
  a test of the refusal of a 128 GiB score matrix, which runs out of memory on this 16 GB machine.
- The 10 other builds of this shader compile to byte-identical SPIR-V before and after.

## The lane-layout check

Plain indexing needs to know which matrix cells each lane holds, and that is the driver's choice. Each subgroup loads a
matrix of cell numbers once and expects two neighbouring cells of one row. If that is not so, the output is NaN, not a
wrong number.

An early version wrote those cell numbers into the score tile of another subgroup, which could already be in use. Then
2% to 3% of the outputs differed. The check now uses the subgroup's own tile.

## What did not help

- Two row blocks per subgroup, which halves the K and V reads: 11% to 14% slower with `coopMatLoad`, and no
  faster than the one-block twin with plain reads.
- Workgroups of 32 lanes: 4% to 8% slower. Workgroups of 64: no gain worth a change.
- Asking for the next block before the current multiplies: the same speed. The compiler already moves the loads.

These come from `screen.log`, an earlier run on the same machine. In it `r2` marks two row blocks, `s1` and `s2` are
workgroups of 32 and 64 lanes, `k1`, `k2` and `v1` are the plain K and V reads, and `a` asks one block ahead. The source of
the variants that lost is not kept.

## How it was run

- Apple M1 (G13G B1), 8 GPU cores, 16 GB, kernel 7.3.0-6-1-ARCH, mesa-aurora 26.3.0_devel.20261201, under the
  exclusive GPU lock. The host was not quiet (load 2 to 4), which is why the arms are interleaved.
- Wheel `0.33.0.dev202612232112+810d71456`. That commit had the same shader; the twins were also on by default for
  the M1 Max. After the rebase `kernels.sh` builds the same SPIR-V as the measured run, byte for byte.

```sh
bash kernels.sh
MLX_DISABLE_COMPILE=1 python prefill_abba.py MODEL --tokens 512 2048 2101 --rounds 6
omarchy_sdpa_prefill_flash_tests
```

## Not checked

- The M1 Max. It uses the shared-memory softmax kernels, which gain on the M1 too, but it is not timed yet.
- M2 and later parts.
- Models over 1.7B on the M1, and decode speed, which does not use these kernels.

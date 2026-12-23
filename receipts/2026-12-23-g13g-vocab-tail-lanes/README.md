# G13G: LogSumExp and ArgMax over the logits row, bit-identical on all GPU cores

2026-12-23. Apple M1 (G13G B1), 16 GB, kernel 7.3.0-6-1-ARCH, vulkan-aurora
1:27.0.0_devel.20261216.243640.bd50f401232-1, glslc 2026.4. Base `a6bf5c168`,
candidate `0dc011fd5`.

## Problem

The last step of every token reduces the logits row twice: LogSumExp, then
ArgMax. On G13G each ran as one workgroup, so on one of eight GPU cores. In the
census of `receipts/2026-12-18-w82-g13g-chain-census-f77c0e7` they take 111 and
76 us per token on Qwen3.8-2B, whatever the size of the model. Every other part
already used the chunked routes. G13G was left out after one Qwen3-4B run at
16.8 tok/s, printed to 0.1 tok/s. The two kernels are about 0.2 percent of that
token, below what the print can show.

The chunked LogSumExp adds the same float32 values in another order. On this
part its f32 result differs from the single-workgroup kernel on 9 of 54 rows
without NaN. On bf16 rows only NaN payloads differed.

## Change

`logsumexp_lanes.comp` splits the work by lane instead of by chunk. The
single-workgroup kernel is 256 serial chains (lane `l` adds elements `l`,
`l + 256`, ...) and two 256-leaf trees. The new kernel gives eight whole chains
to each 32-lane subgroup, over eight workgroups. Four segments of a chain load
and exponentiate at once. The partial sum passes from segment to segment with a
subgroup shuffle, so the additions stay in order. A merge pass runs the same
trees. The result has the same bits by construction.

ArgMax and ArgMin take the existing chunked route, whose index is exact.

On G13G both start at 32000 columns. Below that the extra dispatches cost more
than they save.

## Kernel timing

GPU timestamps, bf16, one row, 20 dependent repeats per sample, palindromic
order, fresh process per line. Raw samples: `results.json`.

| Columns | Stock | New | Paired median | Pairs faster |
|---:|---:|---:|---:|---:|
| 248320, run 1 | 243.7 us | 108.5 us | -55.3% | 80/80 |
| 248320, run 2 | 199.5 us | 95.8 us | -52.8% | 80/80 |
| 151936 | 115.7 us | 62.1 us | -46.7% | 40/40 |
| 128256 | 133.9 us | 66.0 us | -49.9% | 40/40 |
| 65536 | 86.6 us | 52.9 us | -39.5% | 40/40 |
| 32000 | 97.0 us | 66.1 us | -33.5% | 40/40 |
| 16384 | 62.2 us | 57.4 us | -7.0% | 36/40 |
| 8192 | 20.1 us | 26.0 us | +26.7% | 0/40 |

The GPU clock moves between processes, so compare the paired column, not
microseconds across lines.

A first version put each load behind `index < n ? load : x`. That compiles to a
branch per load, and 16 loads then wait for memory one after another. It cut
LogSumExp by 17.5 percent. Plain loads with a clamped index cut it by 45 to 48.

## Model decode

Registered bar, written before any run: on the 0.8B a paired median gain of at
least 1.0 percent with at least 80 percent of pairs faster. **Not met**:
+0.87 percent, 57 of 80 pairs (71 percent).

Enabled by default on G13G from 32000 columns despite that miss, for the 52.8 to
55.3 percent kernel win at 248320 columns. The project's coordinating agent
decided this under the standing default-on policy for verified bit-exact
speedups. The commit message of a1031bdf5 (#2713) says "decided by the
maintainer"; that is wrong. Opt out with `MLX_OMARCHY_LSE_LANES=0` (LogSumExp)
and `MLX_OMARCHY_ARGREDUCE_CHUNKED=0` (ArgMax).

Greedy decode, 4-bit models, one process, same wheel and weights, 144 tokens per
leg. Blocks A B B A (A = stock kernels, B = new), alternated with null blocks in
which all four legs are stock. Greedy ids are identical in every leg.

| Model | Stock ms/token | New ms/token | Paired median | Pairs faster | Block mean, 95% interval | Null blocks |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3.5-0.8B | 9.276 | 9.195 | +0.87% | 57/80 | +1.05% [+0.42, +1.66] | -0.32% [-1.20, +0.54] |
| Qwen3-0.6B | 7.463 | 7.353 | +1.79% | 40/60 | +1.22% [+0.31, +2.03] | +0.73% [-0.54, +2.00] |
| Qwen3.8-2B | 19.298 | 19.006 | +1.27% | 20/28 | +1.39% [+0.51, +2.20] | +2.51% [+1.50, +3.41] |

The block columns were chosen after the run.

- 0.8B: about 1 percent. The kernel timing predicts 104 to 135 us per token, 1.1
  to 1.5 percent. The block mean is 94 us, and the null blocks center on zero.
- 0.6B: not separable from the null blocks.
- 2B: no result. The null blocks alone read +2.5 percent. The inner legs of a
  block run faster than the outer ones there, and B always sits inside. A run
  that also uses B A A B blocks is needed.

## Bits

- Lane-split LogSumExp against the single-workgroup kernel: 0 of 3600 rows
  differ. bf16, f16 and f32, five widths from 8192 to 248320, one and three
  rows, six seeds, ten input classes including NaN payloads, infinities, signed
  zeros and all -inf.
- Chunked ArgMax: 0 of 5040 index differences, same classes, seven widths.
- Negative control: a build that adds each 16-step run in reverse order differs
  on 4 of 80 f32 rows. All four have a row maximum of exactly 0 and a sum in
  (1, 2). On ordinary logits `max + log(sum)` rounds the difference away, so a
  check on ordinary logits alone accepts the wrong kernel.
- `omarchy_vocab_tail_tests` on the M1: 21 of 21 cases, 8655 assertions. The new
  case compares raw output bytes and includes those rows.

## Files

`tail_bench.c`, `arms.sh`, `time.sh`: kernel bits and timing, as run.
`decode_abba.py`: decode A/B in one process. `shaderdb.log`: compiler stats, all
at 1024 threads without spills. `results.json`: raw samples.

Author-Model: anthropic/claude-opus-5-6

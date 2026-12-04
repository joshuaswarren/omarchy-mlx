# G16S: pad small-M bf16 Q4 qmm rows to a fast tile count

On G16S the single-kernel cooperative-matrix qmm route (the one below the
two-pass bf16w row rule) is much slower for row counts that leave a partial
tile than for the next multiple of 16/32/64: 9 to 15 rows cost about what 31
rows cost, and 255 rows cost a third more than 256. This change copies x into a
zero-padded [padded_m, k] temporary, runs the same kernel at the padded row
count and returns a view of the first m rows. Padded rows are zeros and never
reach the output, so the visible rows are bit-identical to the unpadded kernel
at the padded size.

Rule (`omarchy::qmm_pad_rows_for`): 9..255 rows round up to the next of
16, 32, 64, 96, 128, 192, 256. 1..8 rows (the decode routes) and 256+ rows are
untouched. Gate: transposed, 4-bit, group 64, bf16 x and output, 2D weight,
scales and biases, a single batch and row-contiguous x. Default on for G16S
only; `MLX_OMARCHY_QMM_PAD_ROWS=0` turns it off, any other value turns it on
for other parts.

## Setup

- Apple M4 Pro (G16S), kernel 7.3.0-1-41-ARCH, Aurora Mesa.
- One build; arms differ only in `MLX_OMARCHY_QMM_PAD_ROWS`.
- Runtime env in every arm: `MLX_OMARCHY_WAVE_SCHED=1 MLX_OMARCHY_BATCH_WORK=40000
  MLX_OMARCHY_CPU_UCLAMP=0`. No progress callback, no cool-down waits.

## Isolated layer qmm (`tools/qmm_layer.py`, `data/qmm-layer.txt`)

Qwen3-8B layer shapes (q, o, gate, up, down, k, v), sum per layer.

| rows | off ms | on ms | change |
| --- | --- | --- | --- |
| 9 | 4.61 | 2.97 | -36 % |
| 12 | 4.67 | 2.98 | -36 % |
| 24 | 6.42 | 3.86 | -40 % |
| 31 | 7.13 | 3.89 | -45 % |
| 40 | 8.03 | 6.30 | -22 % |
| 80 | 9.78 | 8.45 | -14 % |
| 100 | 11.88 | 10.46 | -12 % |
| 160 | 17.32 | 14.36 | -17 % |
| 200 | 20.13 | 18.53 | -8 % |
| 255 | 24.53 | 18.56 | -24 % |
| 8, 256, 1023 | unchanged | unchanged | |

Max relative error against a float32 reference stays at 2.8e-3 to 4.2e-3 in
both arms. The pad sizes come from `tools/qmm_pad_sweep.py`
(`data/qmm-pad-sweep.txt`): padding helps up to 255 rows and is neutral or
worse from 300 rows on (600 rows: 38.3 vs 40.4 ms padded to 640), so the rule
stops at 256.

## End to end (`tools/prefill_probe.py`, `data/prefill-abba.txt`)

Qwen3-8B-4bit, exact prompt lengths (mlx-lm prefills `prompt[:-1]`, so T
tokens give a T-1 row chunk), A B B A, three runs per arm visit, the first of
each visit dropped as warm-up. Median prompt tok/s.

| prompt tokens (rows) | off | on | change |
| --- | --- | --- | --- |
| 13 (12) | 89.2 | 110.5 | **+24 %** |
| 25 (24) | 113.5 | 153.1 | **+35 %** |
| 101 (100) | 208.4 | 220.8 | +6 % |
| 201 (200) | 258.6 | 267.7 | +3.5 % |
| 17 (16), 33 (32) | 165 / 216 | 165 / 218 | unchanged (already a fast count) |

Prompts of 1024 tokens and more do not reach the rule (chunks of 1023 or 2048
rows).

## Tests

`overlay/tests/omarchy/test_matmul_family.cpp` "bf16 Q4 small-M row padding:
rule, default and padded rows" covers the rule, the G16S default and `=0`, and
checks the padded route bit for bit against the kernel run on a manually
zero-padded x for 9, 24, 40, 80, 100, 160 and 200 rows. The full
`omarchy_matmul_family_tests` binary on G16S has the same 7 failing cases on
main and on this branch (pre-existing, unrelated routes); the new case passes.

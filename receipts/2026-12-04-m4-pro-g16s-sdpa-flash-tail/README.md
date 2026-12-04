# G16S: causal flash prefill for ragged k_len by default

mlx-lm prefills `prompt[:-1]`, so the chunk that reaches SDPA is ragged for
almost every real prompt (1024 tokens -> 1023, 2048 -> 2047, the last chunk of
4096 -> k_len 4095). On G16S those shapes refused the causal flash route and ran
the composed attention. This change turns the existing `TAIL_K=1` twins on by
default on G16S at any k_len (`omarchy::sdpa_causal_flash_tail_default`).
`MLX_OMARCHY_SDPA_CAUSAL_FLASH_TAIL=0` restores the aligned-only gate.

## Setup

- Apple M4 Pro (G16S B1), kernel 7.3.0-1-41-ARCH, Aurora Mesa c3fd4e7d.
- omarchy-mlx main fbaf0fe, one build; arms differ only in
  `MLX_OMARCHY_SDPA_CAUSAL_FLASH_TAIL` (unset on main = off on G16S, `1` = this
  change's default).
- Runtime env in every arm: `MLX_OMARCHY_WAVE_SCHED=1 MLX_OMARCHY_BATCH_WORK=40000
  MLX_OMARCHY_CPU_UCLAMP=0`.
- No progress callback and no cool-down waits between runs.

## Isolated attention (`tools/sdpa_isolated.py`, `data/sdpa-isolated.txt`)

| L (q_len = k_len) | main ms | this change ms | change |
| --- | --- | --- | --- |
| 1023 | 6.29 | 2.77 | -56 % |
| 2047 | 21.44 | 10.30 | -52 % |
| 4095 | 81.31 | 40.90 | -50 % |

Max abs error against a float32 reference stays at the composed route's level
(7.6e-3 to 7.8e-3 in both arms).

## End to end (`tools/prefill_probe.py`, `data/prefill-abba.txt`)

Qwen3-8B-4bit, exact prompt lengths, A B B A, two runs per arm visit.

| prompt tokens | main tok/s | this change tok/s | change (median) |
| --- | --- | --- | --- |
| 1024 | 401.8 / 402.5 / 411.3 / 412.1 | 422.0 / 424.0 / 433.9 / 434.3 | **+5.5 %, ranges disjoint** |
| 2048 | 405.2 / 405.7 / 406.1 / 406.4 | 441.2 / 441.5 / 441.6 / 442.3 | **+8.8 %, ranges disjoint** |
| 4096 | 370.7 / 370.8 / 372.1 / 373.0 | 409.1 / 409.1 / 409.7 / 410.1 | **+10.2 %, ranges disjoint** |

Prompts whose chunks are all multiples of 8 (2060 and 4104 tokens) are
unchanged (same kernels in both arms).

## Accuracy (`data/accuracy.txt`)

Teacher-forced NLL over 4096 tokens prefilled in 1023-token chunks, so every
chunk after the first has a ragged k_len: 2.29726 (main) vs 2.29701 (this
change); top-1 agreement 98.46 %. Changing only the chunk size on main (1023
vs 2048) moves top-1 agreement by the same amount (98.66 %).

## Tests

`overlay/tests/omarchy/test_sdpa_prefill_select.cpp` covers the new G16S
default (k_len 511 / 1023 / 2047 / 4095 on, `=0` off) and keeps the G13C/G14C
k_len <= 1024 rule and the off-by-default parts; it builds standalone and
returns 0.

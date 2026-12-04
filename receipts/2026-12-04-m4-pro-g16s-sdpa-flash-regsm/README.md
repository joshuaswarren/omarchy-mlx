# G16S: register-resident softmax for the Q_CHUNK=8 causal flash kernels

The `Q_CHUNK=8` causal flash kernels write each 8x8 score block to shared
memory and read it back for the softmax. They also split P into bf16 hi/lo
halves for the PV product. The register twins (`-DREGSM=1`) keep the scores,
the running max and sum, and P in the cooperative-matrix registers. They do
the row reductions with two xor shuffles and feed P to PV as an f32 operand.
The max over all key blocks is computed first. Each key block then goes
exp -> P -> PV, so only one P block per head is live at a time.

Four twins are added (`Qchunk8Rs`, `Qchunk8Heads2Rs`, `Qchunk8RsTail`,
`Qchunk8Heads2RsTail`). They are selected wherever the shared-memory
`Q_CHUNK=8` twin was already selected. The default is on for G16S (Apple M4
Pro). `MLX_OMARCHY_SDPA_FLASH_REGSM=0` keeps the shared-memory softmax. `1`
forces the twins on other Apple parts with the f32 8x8 shape. The SPIR-V of
the existing kernels is unchanged.

## Setup

- Apple M4 Pro (G16S B1), kernel 7.3.0-1-41-ARCH, Aurora Mesa c3fd4e7d.
- omarchy-mlx main fbaf0fe with #1722 (tail twins for ragged k_len on G16S) and
  this change in one build. The arms differ only in
  `MLX_OMARCHY_SDPA_FLASH_REGSM`.
- Runtime env in every arm: `MLX_OMARCHY_WAVE_SCHED=1 MLX_OMARCHY_BATCH_WORK=40000
  MLX_OMARCHY_CPU_UCLAMP=0`.
- No progress callback and no cool-down waits between runs.

## Isolated attention (`tools/sdpa_isolated.py`, `data/sdpa-isolated.txt`)

32 query heads, 8 KV heads, head_dim 128, bf16, q_len = k_len = L.

| L | KV_HEADS=2 shared ms | KV_HEADS=2 register ms | change | KV_HEADS=1 shared ms | KV_HEADS=1 register ms | change |
| --- | --- | --- | --- | --- | --- | --- |
| 1023 | 2.76 | 2.17 | -21 % | 3.12 | 2.30 | -26 % |
| 2047 | 10.30 | 7.87 | -24 % | 11.96 | 8.80 | -26 % |
| 2048 | 10.09 | 7.71 | -24 % | 11.96 | 8.57 | -28 % |
| 4095 | 41.36 | 31.42 | -24 % | 47.50 | 35.62 | -25 % |
| 4096 | 40.81 | 30.84 | -24 % | 47.72 | 34.59 | -28 % |
| 8192 | 167.62 | 124.05 | -26 % | 194.97 | 145.78 | -25 % |

Max abs error against a float32 reference is the same in every arm
(7.6e-3 to 7.8e-3).

## End to end (`tools/prefill_probe.py`, `data/prefill-abba.txt`)

Qwen3-8B-4bit, exact prompt lengths, A B B A, two runs per arm visit. A =
`MLX_OMARCHY_SDPA_FLASH_REGSM=0`, B = this change.

| prompt tokens | A tok/s | B tok/s | change (median) |
| --- | --- | --- | --- |
| 1024 | 420.9 / 423.0 / 428.2 / 430.0 | 424.0 / 424.2 / 431.1 / 435.1 | +0.5 %, ranges overlap |
| 2048 | 432.5 / 437.3 / 438.5 / 438.6 | 440.2 / 441.2 / 447.8 / 448.0 | **+1.5 %, ranges disjoint** |
| 4096 | 399.2 / 400.7 / 405.7 / 407.2 | 416.2 / 418.1 / 421.1 / 422.0 | **+4.1 %, ranges disjoint** |

The gain grows with context because the attention share of prefill grows.
In the same run, main without #1722 measured 404.1 / 402.3 / 368.9 tok/s
(medians), so the two changes together give +5.8 / +10.5 / +13.7 % at
1024 / 2048 / 4096.

## Accuracy (`data/accuracy.txt`)

Teacher-forced NLL over 4096 tokens. Chunk 2048: 2.29745 (shared) vs 2.29722
(register), top-1 agreement 98.54 %. Chunk 1023: 2.29701 vs 2.29746, top-1
98.24 %. For comparison, changing only the chunk size on main gives 98.66 %
top-1 agreement. NLL moves by up to 0.0005 between arms and chunkings in both
directions.

## Tests

- `test_sdpa_prefill_select.cpp` covers
  `sdpa_causal_flash_regsm_requested`: the G16S default, `=0`, `=1` on another
  Apple part with and without the f32 8x8 shape, and non-Apple parts.
- `test_sdpa_prefill_flash.cpp` adds "causal flash register-softmax twins
  match the shared-memory twins". It checks the dispatched kernel (aligned and
  tail), that the KV_HEADS=2 register twin matches KV_HEADS=1 bit for bit, and
  that the register twin's max-abs and rel-L2 error against a float64
  reference stay within 5 % / 3 % of the shared-memory twin's. The existing
  Q_CHUNK=8 parity tests pin `MLX_OMARCHY_SDPA_FLASH_REGSM=0`.

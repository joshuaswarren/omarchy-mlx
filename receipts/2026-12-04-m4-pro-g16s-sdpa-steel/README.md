# G16S: shared-KV 256-thread causal flash prefill (`SdpaCausalFlashCoopmatBF16Steel`)

The `Q_CHUNK=8` register-softmax causal flash twins (`Qchunk8Heads2Rs` /
`Qchunk8Heads2RsTail`) compile to 2,790 instructions with 168 B scratch and
91:84 register spills:fills on G16S, and execute the `P * V` product as an
fp32 cooperative matrix multiply.

`SdpaCausalFlashCoopmatBF16Steel` (`shaders/sdpa_prefill_flash_steel.comp`)
uses eight 32-lane subgroups (256 threads) covering 64 query rows per
workgroup. All eight subgroups cooperatively stage 24-key bf16 `K` and `V`
tiles into 13,056 B of padded shared memory (`stride = 136`), keep `Q` and
online softmax (`exp2` with `alpha * log2(e)`) in registers, and execute both
`Q * K^T` and `P * V` on the bf16 8x8x8 cooperative-matrix unit with fp32
accumulators. A single kernel handles both aligned and ragged `k_len` as well
as any GQA repeat count (including MHA), compiling to 1,189 instructions, 191
half-gprs, 0 B scratch, and 0:0 spills:fills on G16S.

Default is on for G16S (Apple M4 Pro) when no legacy flash twin flag
(`MLX_OMARCHY_SDPA_FLASH_QCHUNK`, `MLX_OMARCHY_SDPA_FLASH_KV`,
`MLX_OMARCHY_SDPA_FLASH_REGSM`) is explicitly set.
`MLX_OMARCHY_SDPA_FLASH_STEEL=0` restores the `Q_CHUNK=8` twins; `1` forces
the kernel on other Apple parts meeting the 8x8 coopmat, 256-thread workgroup,
and 13,056 B shared-memory bounds.

## Setup

- Apple M4 Pro (G16S B1), kernel 7.3.0-1-41-ARCH, Aurora Mesa c3fd4e7d.
- Single build of `origin/main` (`453603a5`) + this change. Arms differ only
  in `MLX_OMARCHY_SDPA_FLASH_STEEL`.
- Runtime env in every arm: `MLX_OMARCHY_WAVE_SCHED=1 MLX_OMARCHY_BATCH_WORK=40000
  MLX_OMARCHY_CPU_UCLAMP=0 MLX_OMARCHY_NORM_APPLE_4096=1`.

## Isolated attention (`tools/sdpa_isolated.py`, `data/sdpa-isolated.txt`)

32 query heads, 8 KV heads, head_dim 128, bf16, `q_len = k_len = L`, causal.

| L | `Heads2Rs` (`STEEL=0`) ms | `Steel` (`STEEL=1`) ms | change | `Steel` TFLOP/s | max err vs f32 |
| --- | --- | --- | --- | --- | --- |
| 512 | 0.71 | 0.54 | -23.9 % | 4.00 | 8.92e-3 |
| 1023 | 2.17 | 1.66 | -23.5 % | 5.18 | 9.08e-3 |
| 2047 | 7.94 | 6.01 | -24.3 % | 5.71 | 8.31e-3 |
| 2048 | 7.69 | 6.03 | -21.6 % | 5.70 | 7.77e-3 |
| 4095 | 30.49 | 23.01 | -24.5 % | 5.97 | 7.81e-3 |
| 4096 | 30.15 | 22.96 | -23.8 % | 5.99 | 7.49e-3 |
| 8192 | 124.83 | 90.41 | -27.6 % | 6.08 | — |

## End-to-end prefill (`tools/prefill_probe.py`, `data/prefill-abba.txt`)

Qwen3-8B-4bit, exact prompt lengths, A B B A, two runs per arm visit.
A = `MLX_OMARCHY_SDPA_FLASH_STEEL=0` (`Heads2Rs`), B = `MLX_OMARCHY_SDPA_FLASH_STEEL=1` (`Steel`).

| prompt tokens | A tok/s | B tok/s | change (median) |
| --- | --- | --- | --- |
| 1024 | 448.5 / 448.8 / 450.2 / 450.4 (med 449.5) | 451.2 / 452.0 / 454.4 / 454.6 (med 453.2) | **+0.8 %, ranges disjoint** |
| 2048 | 454.7 / 454.9 / 455.0 / 456.2 (med 455.0) | 459.1 / 461.4 / 461.9 / 462.3 (med 461.7) | **+1.5 %, ranges disjoint** |
| 4096 | 428.9 / 429.0 / 429.1 / 430.2 (med 429.1) | 437.1 / 438.0 / 438.8 / 439.5 (med 438.4) | **+2.2 %, ranges disjoint** |

## Accuracy (`data/accuracy.txt`)

4096-token teacher-forced NLL on Qwen3-8B-4bit (two 2048-token chunks):

- `STEEL=0` (`Heads2Rs`): NLL mean `2.29722` (ppl `9.9465`), first2k `2.52573`, last2k `2.06872`
- `STEEL=1` (`Steel`): NLL mean `2.29731` (ppl `9.9474`), first2k `2.52607`, last2k `2.06855`
- Top-1 token agreement: `4034 / 4096` (`98.49 %`), matching the existing `REGSM` vs composed spread.

## Device tests

`omarchy_sdpa_prefill_flash_tests -tc="causal flash*"` on G16S:
4/4 test cases, 179/179 assertions passed. All 12 normal and outlier cases
(min `q_len=64`, square, ragged `k_len`, prefix offset `k_len > q_len`, MHA
`repeats=1`, GQA `repeats=2/4`) stay within `max abs <= 0.0031` and
`rel-L2 <= 0.0023` against the float64 reference.

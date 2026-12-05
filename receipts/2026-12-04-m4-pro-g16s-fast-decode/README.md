# G16S: fast-only ResNormVec4 R2S16W2 (`D2048/D4096`) and Word `R2S4W2FastB1` decode defaults

On Apple M4 Pro (G16S, 20 GPU cores), four existing 0-ULP bit-identical Q4
decode routes were previously gated to other Apple parts (`G14C`, `G13G`,
`G16G`, `G17C`, `G18G`) while leaving G16S on the generic fallback kernels:

- `qmm_g14c_fast_only_default_part`: selects fast-tile-only upfront variants
  (`-DQMM_W2_UPFRONT=1 -DQMM_FAST_ONLY=1`) and enables dead `output0` elision
  on `ResNormVec4` when the QMM output feeds only `ResidualAdd`.
- `qmm_word_r2s4_default`: routes single-output Q4 GEMV (`N >= 2048`, batch 1)
  to 128-thread `QmmVecQ4WordSubgroupBF16R2S4W2FastB1`.
- `qmm_resnorm_vec4_default(device_name, row_length)`: enables 512-thread
  coalesced `uvec4` `ResNormVec4 R2S16W2` strictly at `row_length in {2048,
  4096}` (leaving `D=2560` on `geom.resnorm` and keeping 1024-thread `R2S32W2`
  off on G16S).
- `qmm_resnorm_r2s16_spec_default`: enables compile-time `D2048`/`D4096`
  specialization (`QmmVecQ4ResNormVec4BF16R2S16W2FastD2048`/`D4096`) on G16S
  (`MLX_OMARCHY_RESNORM_SPEC=0/1` overrides on any part).

No shaders or `ComputeKernel` enum entries are added or modified.

## Setup

- Apple M4 Pro (G16S B1), kernel 7.3.0-1-41-ARCH, Aurora Mesa c3fd4e7d.
- Single build of `origin/main` (`453603a5`) + this change.
- Arm A disables all four gates (`MLX_OMARCHY_G14C_FAST_ONLY=0
  MLX_OMARCHY_WORD_R2S4=0 MLX_OMARCHY_RESNORM_VEC4=0
  MLX_OMARCHY_RESNORM_SPEC=0`). Arm B leaves them unset (the new G16S
  defaults).
- Runtime env in every arm: `MLX_OMARCHY_WAVE_SCHED=1 MLX_OMARCHY_BATCH_WORK=40000
  MLX_OMARCHY_CPU_UCLAMP=0 MLX_OMARCHY_NORM_APPLE_4096=1`.

## End-to-end decode ABBA (`tools/decode_abba.py`, `data/decode-abba.txt`)

128 greedy tokens (`temp=0.0`), interleaved `A B B A` per model.

| Model | Context | A tok/s | B tok/s | change (median) | Greedy 128-tok SHA1 |
| --- | --- | --- | --- | --- | --- |
| `Qwen3-8B-4bit` (`D=4096`) | 1024 | 51.76 / 51.74 (med 51.75) | 52.73 / 52.67 (med 52.70) | **+1.84 %, disjoint** | `534cd1309bf5` (identical) |
| `Qwen3-8B-4bit` (`D=4096`) | 4096 | 47.36 / 47.32 (med 47.34) | 48.22 / 48.17 (med 48.20) | **+1.82 %, disjoint** | `fffd60f18187` (identical) |
| `Qwen3.5-4B-MLX-4bit` (`D=2560`) | 1024 | 78.22 / 78.32 (med 78.27) | 79.75 / 79.88 (med 79.82) | **+1.98 %, disjoint** | `ecb23fb0af92` (identical) |
| `gemma-3-4b-it-qat-4bit` (`D=2560`) | 1024 | 73.31 / 73.31 (med 73.31) | 74.84 / 75.24 (med 75.04) | **+2.36 %, disjoint** | `baa1bd0b2d3c` (identical) |

Every arm across all three model architectures (dense attention `D=4096`,
hybrid GDN `D=2560`, and logit-softcapped `D=2560`) is 0-ULP bit-identical in
greedy token output with disjoint ABBA ranges.

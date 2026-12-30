# M1 Max (G13C): one `or` per half-word for Q4 weight exponents, bit-identical, confirmation run failed on the 9B, off by default

Date: 2026-12-23. Author-Model: anthropic/claude

## Verdict

- **Off by default on every part.** The run that was to turn it on passed on Qwen3-4B and failed on Qwen3.8-9B.
- **M1 Max kernel time:** vocabulary head -8.9% and -5.5%, SwiGLU -1.7% and -1.5%. The SwiGLU bar set before measuring was 2%, so it missed.
- **M1:** no effect.

## Change

`Q4_NIB` adds a constant exponent to each 4-bit weight. The four exponents of a half-word (150, 146, 142, 138) are bit subsets of 158.
With `-DQMM_NIB_OR=1`, `p | (158 << 23)` runs once per half-word and one `and` per weight keeps the weight and its own exponent.
The 32-bit words and all float operations are the same.

- `MLX_OMARCHY_LM_NIB_OR=1`: `QmmVecQ4WordSubgroupBF16R2S32W2FastB1` runs as its `Nor` twin.
- `MLX_OMARCHY_SWIGLU_NIB_OR=1`: `QmmVecQ4SwigluBF16R2S8W2Fast`, `R2S16W2Fast` and `R2S19W2Fast` run as their `Nor` twins.
- `identity.py`: all 171 existing `qmm_vec.comp` builds compile to the same bytes from main 2eb63325f and from this branch.

## Profile (`shaderdb.log`, driver build of the M1, read with `scripts/ci/shaderstats.py`)

| Build | Instructions | Registers | Threads | Spills |
|---|---:|---:|---:|---:|
| SwiGLU R2S8 | 713 to 665 | 89 to 91 | 1024 | 0 |
| SwiGLU R2S19 | 712 to 664 | 89 to 91 | 1024 | 0 |
| Vocabulary head R2S32 | 265 to 241 | 65 to 67 | 1024 | 0 |

## Exactness (`raw/g13c-bits.log`, `raw/g13g-bits.log`, `raw/g13c-check.log`)

300 inputs per shape, with zero, tiny, wide, infinite and NaN values: 0 of 52.2 million outputs differ on the M1 Max, 0 of 50.3 million on the M1.
Two wrong kernels (one exponent bit, reversed product order) were caught at every shape. The unit test passes on the M1 Max with all four base
tiles running. In CI the software driver runs only the head tile.

## Kernel time (`pool.py raw/*.ndjson`; 6 processes x 20 rounds, 120 pairs)

| Part | Kernel | Shape | New | Pairs faster | Old against itself |
|---|---|---|---:|---:|---:|
| M1 Max | SwiGLU | 9728x2560 | -1.69% | 113 | -0.03% |
| M1 Max | SwiGLU | 12288x4096 | -1.53% | 117 | -0.04% |
| M1 Max | Head | 151936x2560 | -8.90% | 120 | +0.01% |
| M1 Max | Head | 248320x4096 | -5.52% | 120 | +0.00% |
| M1 | SwiGLU | 9728x2560 | +0.15% | 59 | +0.07% |
| M1 | SwiGLU | 6144x2048 | -0.19% | 65 | -0.23% |
| M1 | Head | 151936x2560 | -1.15% | 69 | -0.66% |

`raw/g13c-kernel-onecopy-discarded.ndjson` is the first M1 Max run. It read one set of weights again and again, which fits the 48 MB system
cache, and showed -17% for SwiGLU. A decode never sees that. `sw_bench.c` now reads 16 sets in turn (2 for the head).

## Decode on the M1 Max

Bar for default-on, set before the confirmation run: identical tokens, and the 95% interval of the mean block gain above zero on both models.

| Run | Model | Kernels | Base tok/s | Median | Pairs faster | Null median | Mean, 95% interval | Bar |
|---|---|---|---:|---:|---:|---:|---|---|
| First | Qwen3-4B-4bit | both | 111.29 | +1.97% | 32/32 | -0.03% | +2.17% | not the deciding run |
| Confirmation | Qwen3-4B-4bit | both | 111.36 | +1.77% | 79/80 | -0.01% | +1.73% [+1.61, +1.84] | pass |
| Confirmation | Qwen3.8-9B-mlx-4Bit | both | 63.82 | +1.40% | 46/48 | -0.09% | -1.00% [-5.93, +2.02] | **fail** |
| Confirmation | Qwen3-4B-4bit | head | 111.22 | +0.72% | 31/32 | +0.03% | +0.94% [+0.64, +1.31] | pass |
| Confirmation | Qwen3.8-9B-mlx-4Bit | head | 63.84 | +0.65% | 31/32 | +0.00% | -0.32% [-3.81, +2.13] | **fail** |

Tokens are identical in every leg. GPU timeouts 0, other GPU work 0.

**Slow stretches.** 15 of the 240 9B legs ran about 3.4 times slower, in two unbroken stretches (7 and 8 legs), with the old and the new kernel
alike and in null legs too. None of the 320 confirmation legs on the 4B did. A low GPU clock would explain it. The clock was not recorded.

**Quiet check.** The confirmation run started without the lab's quiet-machine check (load 1.13, limit 0.5) because the job was labelled wrongly.
This holds for all four confirmation rows. The first 4B run passed the check.

## How it was run

- M1 Max (G13C C0): kernel 7.3.0-6-2-egpu-ARCH, vulkan-aurora 26.3.0_devel.20261207 (ea19aab59df4), library sha256 `d85408e6e7fbcb6a`.
- M1 (G13G B1): kernel 7.3.0-6-1-ARCH, vulkan-aurora 27.0.0_devel.20261216 (bd50f401232), library sha256 `c45a3a686a8b8009`.
- Wheels, checked against their RECORD: `0.33.0.dev202612231502+lab.2d30c981` (first run), `0.33.0.dev202612231555+lab.cfacb1b9` (confirmation).
  Both predate the merges with main; the shader bytes are the same.
- 128 greedy tokens a leg, the first 16 skipped, blocks alternating old-new-new-old and new-old-old-new in one process.

```sh
bash build_arms.sh                                   # SPIR-V arms, wrong kernels, bench
bash sw_run.sh HOST bits                             # exactness
bash sw_run.sh HOST time TAG 6 20                    # kernel time
bash nor_model.sh HOST check MODEL PAIRS             # route and tokens
bash nor_chain.sh                                    # confirmation run
```

## Not checked

- GPU clock and temperature during the 9B run.
- M1 Pro, M1 Ultra, M2 and later parts. The switches are off there.
- The other Q4 decode tiles. Compiled only: the multi-output tile drops from 1283 to 1187 instructions, but the width-2560 norm tile grows
  from 1641 to 1842, so each tile needs its own test.

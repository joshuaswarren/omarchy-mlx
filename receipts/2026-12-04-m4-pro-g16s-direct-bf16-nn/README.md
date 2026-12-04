# G16S: direct bf16 NN cooperative-matrix matmul with K_UNROLL=6 and SWIZZLE_ROWS=8

`kDirectMatmulRows` in `overlay/mlx/backend/omarchy/matmul_direct_select.h` already
routes G16S `bfloat16` transposed-rhs (`a @ b.T`) products to `MatmulDirectBF16NtK4S8`
(`K_UNROLL=4, SWIZZLE_ROWS=8`) and transposed-lhs (`a.T @ b`) products to
`MatmulDirectBF16TnWS8`, while plain `bfloat16` non-transposed (`a @ b`, NN) products
kept the un-unrolled, un-swizzled `MatmulDirectBF16Nn` (`K_UNROLL=1, SWIZZLE_ROWS=1`).

This change adds `MatmulDirectBF16NnK6S8` (`shaders/matmul_coopmat_direct.comp`
compiled with `-DUSE_BF16=1 -DK_UNROLL=6 -DSWIZZLE_ROWS=8`) and routes G16S
`bfloat16` NN matmuls with `m >= 512` and `n >= 1024` to it. Every output element
accumulates in the same ascending-k f32 order as `MatmulDirectBF16Nn`, so outputs
are bit-identical.

On G16S (Aurora Mesa `shaderdb`), `MatmulDirectBF16NnK6S8` uses 183 half-gprs with
0:0 spills:fills (vs 153 gprs for `K_UNROLL=4` and 95 gprs for `K_UNROLL=1`; `K_UNROLL=8`
spills and regresses).

## Setup

- Apple M4 Pro (G16S), kernel 7.3.0-1-41-ARCH, Aurora Mesa.
- Single build from this branch; ABBA arms differ only in `MLX_OMARCHY_DIRECT_MATMUL`
  (`0` = `MatmulDirectBF16Nn`, `1` = `MatmulDirectBF16NnK6S8`).
- `MESA_SHADER_CACHE_DISABLE=true`.

## Dense layer sweep (`tools/nn_bench.py`, `data/nn-sweep.txt`)

Sum over the Qwen3-8B projection shapes (`2x 4096x1024`, `2x 4096x4096`,
`2x 4096x12288`, `1x 12288x4096`), ABBA (0, 1, 1, 0), milliseconds:

| rows | `MatmulDirectBF16Nn` (ms) | `MatmulDirectBF16NnK6S8` (ms) | change | bit-equal |
| --- | --- | --- | --- | --- |
| 256 (below floor) | 15.60 / 15.68 | 15.71 / 15.51 | unchanged | true |
| 512 | 29.05 / 28.95 | 28.23 / 28.16 | **-2.8 %** | true |
| 768 | 42.04 / 42.32 | 41.35 / 41.24 | **-2.1 %** | true |
| 1023 | 55.49 / 55.49 | 54.21 / 54.13 | **-2.4 %** | true |
| 2048 | 108.12 / 108.38 | 105.96 / 106.05 | **-2.1 %** | true |

At 2048 rows (`790.3 GFLOP` per layer), `106.0 ms` is `7.46 TFLOP/s`.

Variant screen at 2048 rows (same shapes, single pass, all bit-identical):
`MatmulDirectBF16Nn` 108.44 ms, `S8` 108.31 ms, `K2S8` 107.13 ms, `K4S8` 106.37 ms,
`K4S4` 106.46 ms, `K4S16` 106.39 ms, `K6S8` 105.91 ms, `K8S8` 107.90 ms,
`WS8` 107.72 ms, `WK2S8` 107.49 ms, `WK4S8` 112.34 ms.

## Tests

- `overlay/tests/omarchy/test_matmul_family.cpp`:
  - `direct matmul route: every row starts at its measured m floor`: adds the G16S
    `bfloat16` NN row (`m=512, n=1024 -> MatmulDirectBF16NnK6S8`).
  - `direct bf16 NN K_UNROLL=6 SWIZZLE_ROWS=8 matches the base direct kernel bit for bit`:
    verifies dispatch and bit-identical output against `MatmulDirectBF16Nn` at `k=384`
    (multiple of 48) and `k=400` (non-multiple tail).
- All 6 `direct*` cases in `omarchy_matmul_family_tests` pass on G16S (210/210 assertions).

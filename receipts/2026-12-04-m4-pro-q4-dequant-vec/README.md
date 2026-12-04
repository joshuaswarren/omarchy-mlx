# Vectorized 4-bit/group-64 dequantize to bf16

On G16S the bf16 Q4 prefill route (`MLX_OMARCHY_QMM_BF16W`) dequantizes each
weight to bf16 before the dense matmul. The scalar Dequant kernel spends
4.15 ms per Qwen3-8B layer on that (about 483 MB moved, ~115 GB/s), 3.6 % of
the layer's qmm time at 2048 rows. One invocation handles one 32-bit word and
writes 8 bf16 values as 16-bit stores.

`DequantQ4BF16V` (`shaders/dequant_q4_bf16_v.comp`) has each invocation read
one `uvec4` of codes (32 consecutive values of one row, half a group), load
its scale and bias once and write four `uvec4` of packed bf16. The arithmetic
(`code * scale + bias` in f32) and the round-to-nearest-even packing are
the scalar kernel's, so the output is bit-identical.

Gate (`dispatch_affine_dequantize`): affine, 4 bits, group 64, bf16 output,
scales and biases; whole-`uvec4` weight rows; `uvec4`-aligned weight and
output offsets. Anything else runs the scalar kernel. `MLX_OMARCHY_DEQUANT_VEC`
is read live: unset or any value but `0` selects the vectorized kernel, `0`
keeps the scalar one.

## Setup

- Apple M4 Pro (G16S), kernel 7.3.0-1-41-ARCH, Aurora Mesa.
- One build per comparison; arms differ only in `MLX_OMARCHY_DEQUANT_VEC`.
- Runtime env in every arm: `MLX_OMARCHY_WAVE_SCHED=1 MLX_OMARCHY_BATCH_WORK=40000
  MLX_OMARCHY_CPU_UCLAMP=0`. No progress callback, no cool-down waits.

## Dequantize per layer (`tools/dequant_layer.py`, `data/dequant-layer.txt`)

Sum over the Qwen3-8B projections (q, k, v, o, gate, up, down), ms.

| run | scalar | vectorized | change |
| --- | --- | --- | --- |
| 1 | 4.15 | 3.07 | -26 % |
| 2 | 4.18 | 3.13 | -25 % |

`bit_equal=True` over all shapes.

## Layer qmm on the two-pass route (`data/qmm-layer.txt`)

With this change the two-pass layer is 58.8 ms at 1023 rows and 113.1-113.3 ms
at 2048 rows, against 60.0 and 114.5 ms with the scalar kernel
(`receipts/2026-12-04-m4-pro-g16s-qmm-fused-q4/data/qmm-layer.txt`).

## End to end (`tools/prefill_probe.py`, `data/prefill-abba.txt`)

Qwen3-8B-4bit, exact prompt lengths (2048 and 4096 tokens prefill chunks of
2048 and 2047 rows, which take the two-pass route). Median of the last two of
three reps per visit, two visits per arm per run.

| prompt tokens | run | scalar tok/s | vectorized tok/s | change |
| --- | --- | --- | --- | --- |
| 2048 | V B B V | 451.3 / 450.4 | 454.4 / 454.4 | +0.8 % |
| 2048 | B V V B | 450.9 / 450.4 | 454.1 / 454.5 | +0.8 % |
| 4096 | V B B V | 426.0 / 424.9 | 428.2 / 428.4 | +0.6 % |
| 4096 | B V V B | 425.9 / 425.5 | 426.9 / 428.0 | +0.5 % |

Every vectorized visit is above every scalar visit at 2048 tokens. An earlier
B V V B run in the same file had both V visits drop to 380-410 tok/s while
the closing B visit was back at 451; that slow state did not reproduce in the
two runs above.

## Accuracy

The output is bit-identical to the scalar kernel, so logits and tokens are
unchanged.

## Tests

`overlay/tests/omarchy/test_primitives.cpp` "bf16 Q4 group-64 dequantize: the
vectorized kernel equals the scalar kernel" dispatches both kernels on the
device for a [96, 4096], a batched [2, 40, 512] and a [7, 64] weight, checks
which kernel ran and that the outputs are equal, and checks a column-sliced
weight view against the scalar kernel.

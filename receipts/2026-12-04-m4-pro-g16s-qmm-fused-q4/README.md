# G16S: one-pass dequantize + matmul for bf16 Q4 prefill below 1536 rows

The two-pass bf16w route (affine Dequant of the whole weight to bf16, then the
dense bf16 matmul) spends about 4.2 ms per Qwen3-8B layer on the dequantize
pass, 7 % of the layer's qmm time at 1023 rows. This change adds a one-pass
kernel (`shaders/qmm_coopmat_direct_q4.comp`) that dequantizes each 64(n) x
32(k) weight panel into a double-buffered shared panel inside the
cooperative-matrix matmul and contracts it straight away. Each weight element
is rounded to bf16 exactly as the Dequant kernel does and the f32 accumulation
order is the dense kernel's, so the output is bit-identical to the two-pass
route.

Shape of the kernel: 256 lanes per 128(m) x 64(n) output tile, each subgroup a
32 x 32 quarter as 4 x 4 8x8 f32 accumulators; x tiles load straight from
global memory; the panel is written as packed `uvec4` (16 nibbles per lane
step). The 128-row tile dequantizes each panel once for 128 rows, which is
what makes it pay: a 64-row tile with 128 lanes is slower than two-pass.

Rule (`omarchy::qmm_fused_q4_use`): inside the two-pass gate, unset selects
the one-pass kernel on G16S below 1536 rows; `MLX_OMARCHY_QMM_FUSED_Q4=0`
keeps two-pass everywhere; any other value selects one-pass at every row
count the two-pass gate admits. Also needs n and k multiples of 64,
row-contiguous x and bf16 scales and biases.

## Setup

- Apple M4 Pro (G16S), kernel 7.3.0-1-41-ARCH, Aurora Mesa.
- One build per comparison; arms differ only in `MLX_OMARCHY_QMM_FUSED_Q4`.
- Runtime env in every arm: `MLX_OMARCHY_WAVE_SCHED=1 MLX_OMARCHY_BATCH_WORK=40000
  MLX_OMARCHY_CPU_UCLAMP=0`. No progress callback, no cool-down waits.

## Layer qmm (`tools/qmm_layer.py`, `data/qmm-layer.txt`)

Sum over the Qwen3-8B projections, ms, two runs per arm.

| rows | two-pass | one-pass | change |
| --- | --- | --- | --- |
| 512 | 32.7 | 30.7 | -6 % |
| 768 | 46.7 | 44.8 | -4 % |
| 1023 | 60.0 | 58.6 | -2.4 % |
| 1280 | 74.1 | 73.2 | -1.3 % |
| 1536 | 87.4 | 87.1 | -0.3 % |
| 1792 | 101.2 | 102.1 | +0.9 % |
| 2048 | 114.5 | 115.3 | +0.7 % |

Hence the 1536-row cut. Dense matmul alone is 56.9 ms at 1023 rows and the
dequantize pass alone 4.2 ms: the one-pass kernel recovers about a third of
the dequantize cost at 1023 rows and loses it to the tile's lower matmul
efficiency at 1792 rows and more. Rejected variants are in the same file:
128 lanes with a 64-row tile (k 32: 60.7 ms, k 64: 64.4 ms at 1023 rows,
packed stores alone 60.3 ms) and the 128-row tile with k 64 (66.8 ms).

## End to end (`tools/prefill_probe.py`, `data/prefill-abba.txt`)

Qwen3-8B-4bit, exact prompt lengths (1024 tokens prefill one 1023-row chunk,
2048 and 4096 tokens chunks of 2048 and 2047 rows, which stay on two-pass).

| prompt tokens | two-pass tok/s | this change tok/s | change |
| --- | --- | --- | --- |
| 1024 | 436.3 - 442.7 (median 437.3) | 446.4 - 453.6 (median 449.0) | **+2.7 %, ranges disjoint** |
| 2048 | 445.9 - 451.2 | 446.0 - 450.9 | unchanged |
| 4096 | 424.4 - 426.4 | 424.0 - 426.7 | unchanged |

(1024: runs 2-4 of each visit of the F B B F run; 2048 and 4096: the F B B F
runs.) The first A B B A run in the file also shows +2.7 % at 1024 tokens but
-1.5 % at 2048 and 4096 in the middle arms, where both arms run the same
kernels; that did not reproduce in two F B B F reruns and is order noise.

## Accuracy (`data/accuracy.txt`)

Teacher-forced NLL over 4096 tokens in 1023-token chunks: 2.29746 in both
arms, top-1 agreement 100 % (the outputs are bit-identical).

## Tests

`overlay/tests/omarchy/test_matmul_family.cpp` "bf16 Q4 one-pass prefill:
rule, kernel and bit-equal to the two-pass route" covers the rule (G16S
default and its 1536-row cut, other parts off, `=0`, `=1`) and checks on the
device that the one-pass kernel is dispatched and is bit-equal to the two-pass
route at 520, 600 and 1023 rows and for a batched {2, 300} x. The two-pass
tests pin `MLX_OMARCHY_QMM_FUSED_Q4=0`. The full `omarchy_matmul_family_tests`
binary on G16S fails the same 7 pre-existing cases on main and on this
branch.

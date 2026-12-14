# Arc Pro B60 word GEMV: the 82 vs 323 GB/s gap is row count

Hardware falsifier for `QmmVecQ4WordSubgroupBF16R2S8W2`. No kernel change
ships. The same shader already reaches the high bandwidth once one
dispatch has enough output rows. Shortening K to buy more workgroups
does not.

## Device

Intel Arc Pro B60 (BMG G21), xe, Mesa ANV. Activations bf16. Group-64
Q4. One dispatch, 32 or 64 repeats, launch amortized. Wheel
`0.32.4.dev202612141041+diag.9b96feb`. The pipe numbers used a local
build of that tree, not a shipped kernel.

## Bandwidth vs output rows, K=2560, serial kernel

| N | workgroups | GB/s |
|---|---|---|
| 2560 | 160 | 68.7 |
| 8192 | 512 | 164.5 |
| 32768 | 2048 | 320.9 |

Qwen3-4B attention projections are N=2560. That is the ~80 GB/s side.
The ~323 GB/s figure is the same shader at N=32768, not a different
memory path.

## What does not close it

- `MLX_OMARCHY_QMM_FAST_ONLY=1` (CFG trim, 0-ULP on K%512==0): the f16
  curve was unchanged (73.4 vs 75.9 GB/s at N=2560).
- K-split proxy, same packed bytes, serial kernel: N=2560 K=2560 is
  83.0 GB/s; N=10240 K=640 is 69.5 GB/s. More groups with a shorter K
  loop are not faster.
- Pipelined loads (`QMM_W2_PIPE` + `QMM_FAST_ONLY`, same fma order).
  Dispatch confirmed: kernel 736 off, kernel 1617 on, both gx=160.
  N=2560 moved 68.7 to 76.3 GB/s. Not shipped.

K-contiguous loads are already excluded. `shaders/qmm_vec.comp` states
they change the fp32 per-lane sum order at K>=1024, so they are not a
0-ULP fix.

## Decode context

Greedy Qwen3-4B-4bit, raw prompt, `MLX_DISABLE_COMPILE=1`: 15.91
ms/token median before the host loaded up. The GPU profile on that
wheel put this word kernel at 50.1% of GPU time, mean 42.6 us.
`GEMV_BALANCED_QKV=1` kept the same tokens and ran at 78.7 ms/token.

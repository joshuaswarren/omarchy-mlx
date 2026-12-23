# B60 (BMG G21): Int8MatmulCoopI8Op default-on promotion

Follow-through of #1980's opt-in `MLX_OMARCHY_INT8_COOP_I8` route, matching
upstream llama.cpp#35560's Xe2 int8 coopmat path. Re-measured on the live
Arc Pro B60 (ANV, kernel 7.3.0 lab-ARCH) on 2026-12-22.

## Bit-exactness (sha256 of bf16 outputs, 8 cases)

`MLX_OMARCHY_INT8_NAIVE=1` vs `INT8_COOP_I8=1` vs `INT8_COOP_I8=2`:
identical digest `0885d39275107144bbbac24ce129218936e1dfe0bb629a6eeb9c1ffbe05c1b0a`
for all three arms — 0-ULP across m 16-2048, groups 64/128, ragged m/n.

## Perf (median of 8 reps, ms)

| m x n x k (group) | previous default | coop-i8 v1 | speedup | v2 |
|---|---:|---:|---:|---:|
| 16x512x4096 (64) | 1.967 | 0.767 | 2.6x | 0.803 |
| 32x2304x4096 (64) | 2.402 | 0.776 | 3.1x | 0.993 |
| 64x2304x4096 (128) | 2.991 | 0.768 | 3.9x | 1.441 |
| 256x4096x4096 (64) | 16.107 | 1.596 | 10.1x | 5.043 |
| 512x4096x4096 (64) | 28.814 | 2.504 | 11.5x | 9.507 |
| 2048x4096x4096 (64) | 488.448 | 7.996 | 61.1x | 35.589 |
| 33x1040x2048 (64) | 1.679 | 0.706 | 2.4x | 0.800 |
| 128x16x64 (64) | 0.715 | 0.552 | 1.3x | 0.840 |

v1 wins every case, so v1 is the default arm; =2 remains the opt-in for
the wider-tile variant (it loses to v1 on this card above m=16).

## Gate

Default-on only where `device_name` contains "BMG" AND
`cooperative_matrix_s8_m8n16k32` is advertised AND subgroup size is 32.
`MLX_OMARCHY_INT8_COOP_I8=0` kills the route; =1/=2 force an arm on any
part advertising the shape. Decode (m <= 8) still lands in the GEMV
routes first; this arm sees m >= 16 traffic (and m 1-8 shapes the GEMV
gates don't take).

## Live regression (patched build, B60)

`tests/test_int8_matmul_coop_i8.py` run against an incremental rebuild
of the omarchy backend containing this change: 3/3 pass. Trace dispatch
confirms `Int8MatmulCoopI8Op` fires with the env unset (default), the
output digest equals `MLX_OMARCHY_INT8_NAIVE=1`, and `=0` removes the
kernel from the dispatch set.

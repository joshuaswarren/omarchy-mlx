# G17C dense Q4 NAX prefill qmm: 64-row tile at 128 rows or fewer

Date: 2026-12-17. Machine: M5 Max (G17C B1), Honeykrisp AGX, Omarchy Linux.
Model: Inkling-2-Mini-4bit. Legs ran on the M5 Max test machine.

## Why

The step-64 and step-128 prefill GPU profiles on main (`5994386f6b`) put
`QmmPrefillQ4Coopmat16NaxV2M128K32BF16` at 21.8 and 19.8 percent of prefill GPU
time. AGX shaderdb says it sits on the same edge the nvfp4 gather tile did: 239
GPRs, 384 threads per core (one 256-lane workgroup per core), 4:4 spills, 16 B
scratch. At M = 64 rows it also computes a 128-row tile with half the rows
empty. The shader already carries a `TILE_M=64` build.

## Shader stats (AGX shaderdb)

| Build | instrs | GPRs | threads per core | workgroups per core | spills (spill:fill) | scratch |
|---|---|---|---|---|---|---|
| `QmmPrefillQ4Coopmat16NaxV2M128K32BF16` | 2214 | 239 | 384 | 1 | 4:4 | 16 B |
| `QmmPrefillQ4Coopmat16NaxV2M64K32BF16` (new) | 1991 | 199 | 512 | 2 | 0:0 | 0 |

## Micro, dense Q4 prefill qmm

Median of 20 synchronized calls, four separate processes per cell (A B B A).
Output bitwise identical in every cell (same K order per cell). 64-row time over
128-row time:

| N x K | M = 64 | M = 128 | M = 256 | M = 512 |
|---|---|---|---|---|
| 384 x 2304 | 0.914 | 0.836 | 0.835 | 0.826 |
| 1024 x 2304 | 0.889 | 0.857 | 0.835 | 0.805 |
| 2304 x 3072 | 0.887 | 0.832 | 0.834 | 1.235 |
| 3072 x 2304 | 0.916 | 0.825 | 0.978 | 0.998 |

Calls sit near 300 us, which is close to the synchronization floor, so the
kernel-level gain is larger than these ratios. The 64-row tile loses at M = 512
on the 2304 x 3072 shape, and the end-to-end result at step 256 is neutral, so
the default stops at 128 rows.

## Prefill, one wheel, A default vs B pinned 64-row

`MLX_OMARCHY_QMM_PREFILL_TILE_M=64` pins it on at any row count, `=128` off.
A B B A twice per step, 2048-token prompt, 64 generated tokens, all legs clean.

| Step | A tok/s | B tok/s | B / A | 2048-prompt ids | haiku decode ids |
|---|---|---|---|---|---|
| 128 | 318.30 (sd 0.81) | 330.03 (sd 0.51) | 1.0368 | `ec44480c149eac42` (equal) | `f310dfc6130b8d54` |
| 256 | 512.56 (sd 2.11) | 516.61 (sd 2.59) | 1.0079 | `ab11aef4911c8dd2` (equal) | `f310dfc6130b8d54` |

At step 64 the dense tile alone (router floor pinned to main) measured 210.61 vs
208.89 tok/s (1.008x, one A B B A pass). Decode stayed between 73.7 and 74.7
tok/s in every arm; allocator peak moved by under 0.07 GB.

## Change

`QmmPrefillQ4Coopmat16NaxV2M64K32BF16` (CMake shader line, enum before `Count`,
blob and lists in `compute.cpp`), selected for bits == 4 when
`qmm_prefill_q4_tile_m64_part` is true (`gather_tile_policy.h`: G17C at 128 rows
or fewer; the env pin overrides on any part). Row groups become rows / 64.

## Not measured

Step 512 and above end to end (the default stops at 128 rows, so they do not
run the tile). The f16 and 8-bit dense builds (untouched).

# Wave 8B runtime check: each batch token against its own N == 1 call

Date: 2026-12-09. Machine: 16-inch M1 Max MacBook Pro (G13C), kernel `7.3.0-2-20261110.1-lab-ARCH`
(`linux-aurora 7.3.0.aurora6-1`), boot `29d59f27-2815-48b5-b3a6-52fa71241dd3`. Firmware: OS 13.5, system 26.6.2, m1n1
stage 2 `1.0.0b18-g3f0fcc9d`. Vulkan device `Apple M1 Max (G13C C0)`, Borealis, API 1.4.363, on the system driver
`vulkan-aurora 1:26.3.0_devel.20261207.236187.ea19aab59df4-3` (driverInfo `Mesa 26.3.0-devel, Borealis, derived from
Honeykrisp`). Wheel: main 6ae77c7 (`mlx_omarchy-0.32.4.dev202612092129+6ae77c7`, provenance `verified=match`).

## Problem

`tests/test_wave8b_mg_router_batch8.py --require-runtime` failed on main (`old-test-main.log`):

```
AssertionError: 0-ULP mismatch on post_N2_2304
```

The check compared two environment-forced paths: the batch kernels, and a "row" path with
`MLX_OMARCHY_MG_POST_BATCH=0`. Since #1717 the N == 1 MessageGatePost kernel is `InklingMessageGatePostR64Vec2Sg32F32`,
and the batch kernels give its bits. With the batch path forced off, an N >= 2 post takes
`InklingMessageGatePostSg32F32`, which sums in another order. So the reference was no longer the N == 1 kernel, and
the check stopped at its first case.

## Change

The runtime check now runs the default dispatch for each batch (N = 2, 5, 6, 7 and 8; Inkling-2 shapes, unaligned
D/R/E, strided h/msg slices) and compares every token with its own N == 1 call, for MessageGatePost,
MessageGatePreDown and MoeRouter (indices and weights). It reports every case that differs. The float64 reference for
`post_N5_2304` stays.

## Result

`w8-test.log`, main 6ae77c7 wheel:

- As written: `PASS every token of 13 MessageGatePost/PreDown/MoeRouter N=2..8 batches matches its N == 1 bits`.
- Negative control: a copy that keeps `MLX_OMARCHY_MG_POST_BATCH=0` in its child fails as expected:
  `post_N2_2304: 818 of 4608 values differ`, and the same for N = 5, 6 and 8. The R = 67 case takes the same
  kernel both ways and matches.
- After the run, `vulkaninfo --summary` in a new process opened the device: exit 0, `Apple M1 Max (G13C C0)`
  (`w8-reopen.log`).

## Dispatch trace

`mg_trace.py` (with `MLX_OMARCHY_TRACE_DISPATCH=1` and the batch selectors unset) records the kernels of each batch
call and of its first token's N == 1 call, named from the `ComputeKernel` enum of this tree (`w8-test.log`). Each
call is one dispatch unless the table says otherwise:

| Case | Batch call | N == 1 call |
|---|---|---|
| post, R = 64 (N = 2, 5, 6, 8) | `InklingMessageGatePostBatch4R64Vec2Sg32F32` | `InklingMessageGatePostR64Vec2Sg32F32` |
| post, D = 259, R = 67 (N = 7) | `InklingMessageGatePostBatchSg32F32` | `InklingMessageGatePostSg32F32` |
| pre-down, D = 2304 (N = 2, 5, 8) | `InklingMessageGatePreDownR2Vec4Sg32BF16` | `InklingMessageGatePreDownR2Vec4Sg32BF16` |
| pre-down, D = 259 (N = 7) | `InklingMessageGatePreDownBatchSg32BF16` | `InklingMessageGatePreDownBF16` |
| router, E = 128, N = 2 | `InklingMoeRouterScoresBatch4Vec4Sg32F32` + `InklingMoeRouterTopKSg32F32` | `InklingMoeRouterFusedVec4Sg32F32` |
| router, E = 128, N = 5 and 8 | `InklingMoeRouterScoresBatch8Vec4Sg32F32` + `InklingMoeRouterTopKSg32F32` | `InklingMoeRouterFusedVec4Sg32F32` |
| router, E = 67, D = 259 (N = 7) | `InklingMoeRouterSg32F32` | `InklingMoeRouterSg32F32` |

So the post and router checks compare different batch and N == 1 kernels. The D = 2304 pre-down batch runs the
row-invariant N == 1 kernel over all tokens, which gives the same bits by construction; the unaligned pre-down
compares two kernels.

## Files

- `w8-test.sh`: the runner; it reads the work directory from `WORK`, and the logs show it as `<work>`.
- `mg_trace.py`: the dispatch trace.
- `w8-test.log`, `w8-reopen.log`: this run. `old-test-main.log`: the old check on the same wheel.

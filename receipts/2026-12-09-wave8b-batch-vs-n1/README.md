# Wave 8B runtime check: each batch token against its own N == 1 call

Date: 2026-12-09. Machine: 16-inch M1 Max MacBook Pro (G13C), kernel `7.3.0-2-20261110.1-lab-ARCH`, boot
`29d59f27-2815-48b5-b3a6-52fa71241dd3`, Vulkan device `Apple M1 Max (G13C C0)` on the system Borealis driver. Wheel:
main 6ae77c7 (`mlx_omarchy-0.32.4.dev202612092129+6ae77c7`, provenance `verified=match`).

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

## Files

- `w8-test.sh`: the runner; it reads the work directory from `WORK`, and the logs show it as `<work>`.
- `w8-test.log`, `w8-reopen.log`: this run. `old-test-main.log`: the old check on the same wheel.

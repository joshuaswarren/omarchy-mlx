# Apple M6 G18G decode profile (Qwen3.8-9B-4Bit): lm_head affine-q4 GEMV runs at ~52 GB/s (15-17% of every token); route pins do not move it

Date: 2026-12-17 (UTC). Hosts: an Apple M6 Mac mini (integrated Apple M6 G18G
B1 GPU) and an M1 Max Linux host (G13G) for the cross-check. Wheels built on a
separate build host in clean detached worktrees of `origin/main`
(`b17bef9a5` diag, `9fe37e0c0` perf). No kernel, driver, module, or boot
change; the mini held >= 17G disk free throughout.

Order: the RX 7600 idle-debt ask, re-targeted to the internal Apple GPU after
the Navi 33 foreign-ICD hang
(`receipts/2026-12-17-navi33-usb4-egpu-foreignicd-watchdog-reset.md`). This
receipt covers the G18G profile run, the one measurable decode inefficiency it
surfaced, and the route-pin falsification around it.

## Baseline decode (G18G B1, Apple GPU, default ICD)

`scripts/bench_decode.py`, 64/96 tokens, greedy, `MLX_DISABLE_COMPILE=1`,
staged 4-bit dense checkpoint, diag wheels of both commits:

    # scripts/bench_decode.py --tokens 64 --seed 0 --temp 0
    # 25.26 / 25.41 / 24.80 tok/s decode, prefill 57.3-58.3 tok/s
    # generated_ids sha256:745bacce4525d6bb (64 tok) / 15ee3b67874afed4 (96 tok)
    # provenance verified=match every leg

Route pins (96 tokens each): default 25.265, `MLX_OMARCHY_GATHER_QMM_WORD=0`
25.216, `MLX_OMARCHY_NORM_F32_VEC4=0` 25.239, `MLX_OMARCHY_MATMUL_SPLITK_F32=0`
25.513 - all legs `ids_sha256_16` 15ee3b67874afed4. No route pin moves G18G
decode outside noise.

## Submit structure (buffer-mode profile; the board carries no per-submission timestamps)

`MLX_OMARCHY_GPU_PROFILE=<path>` over the 64-token run. The profile meta
reports `valid_bits: 0` on this board, so the stream carries host/queue spans
only - per-kernel GPU attribution is impossible on the mini directly:

- 64 decode tokens in 63 submits: **1 submit per token** (dispatch-count
  reduction has nothing to remove).
- Decode-window GPU busy 2351.5 ms of 2439.6 ms wall = **96.4% busy**; host
  gaps total 3.6%. Decode on G18G is GPU-bound, not host/dispatch-bound.

## The lever: lm_head quantized GEMV (M=1, K=4096, N=151936, affine q4 g64, bf16 out)

A timing probe over that exact shape (weights as shape-only zero tensors,
`mx.quantized_matmul`, 100 timed iterations after warm-up):

    # lm_head GEMV 6.812 ms  (45.7 GB/s weight-stream)

Byte basis: the probe timer covers **311.2 MB** (296.7 MiB) per matmul — packed
4-bit weights for K×N only (K×N/2 = 151936×4096/2 = 311,164,928 bytes; what
the shape-only timing harness attributes). Full affine-q4 g64 storage including
per-group scales would be **350.1 MB** (333.8 MiB); re-scaling the same
latencies to that footprint yields **~51–58 GB/s** on the route-pin table
below. Every **GB/s figure in this section divides by 311.2 MB** unless noted.

The lm_head timed stream is therefore **311.2 MB** per token and lands at
**6.0-6.8 ms = 15-17% of the 39.6 ms token** (default baseline **25.265 tok/s**
from the table above) while the rest of the token (excluding lm_head's 311.2 MB
stream, **~4.2 GB** of other 4-bit layer weights per decode step — ≈(9.0B−0.62B
parameters)×0.5 B/param — in **~32.8 ms**, i.e. 39.6 ms minus 6.8 ms lm_head)
sustains **~120 GB/s on the same byte-accounting basis**. Every route pin lands in the same
band on G18G (45-52 GB/s):

    MLX_OMARCHY_GATHER_QMM_WORD=0        6.491 ms   47.9 GB/s
    MLX_OMARCHY_GATHER_QMM_WORD=1        5.998 ms   51.9 GB/s
    MLX_OMARCHY_GATHER_Q4_ROWS=1         6.675 ms   46.6 GB/s
    MLX_OMARCHY_GATHER_QMM_ROWS=4        6.234 ms   49.9 GB/s
    MLX_OMARCHY_GATHER_QMM_COOPMAT16=0   6.477 ms   48.0 GB/s
    MLX_OMARCHY_GATHER_QMM_DIRECT=1      6.669 ms   46.7 GB/s
    MLX_OMARCHY_GATHER_QMM_Q4_GROUP_W2=1 6.515 ms   47.8 GB/s
    MLX_OMARCHY_GATHER_QMM_Q8_W4=1       6.380 ms   48.8 GB/s
    MLX_OMARCHY_GATHER_QMM_FP4_LUT=1     6.701 ms   46.4 GB/s
    MLX_OMARCHY_GATHER_QMM_MROWS=0/1     6.130/6.579 ms

It is not board-specific: the identical probe on the M1 Max host gives
**6.05-6.14 ms (50.7-51.4 GB/s)** - the same plateau on a 400 GB/s-peak part.
The kernel-level profile on G13G (diag wheel, per-dispatch profiler on)
attributes it to a single dispatch: **grid gx=2374 = 151936/64 outputs per
workgroup, 5.74 ms per call**, stable across route pins.

## Reading and fix direction

The affine-q4 word/GEMV routes converge on ~52 GB/s for this shape on both
boards while the rest of decode sustains ~120 GB/s. If the lm_head shape
reached even 100 GB/s the token drops ~3.5 ms (~+9% decode on every Apple
GPU; lm_head is per-token on dense-4bit models). Root cause needs kernel-side
work by the QMM owners (per-kernel attribution shows one dispatch, grid
2374, but not which shader binary serves it - the profile's op table names
stock kernels and the omarchy kernel ids need the omarchy-side name table).
Candidates: the word route's one-element-per-lane mapping for
N=151936-scale grids, or the coopmat16 tile path's M=1 waste. Falsified
first: route pins (above) and dispatch-count (1/token) do not explain it.

## What would re-open this lane

1. The QMM owner identifies the serving shader for affine-q4 M=1 GEMV at this
   grid and re-times after a targeted change; the bar is this lane's RSI-1
   default-on gate: **>= +2.0%** on a matched **12-leg interleaved ABBA**
   with `ids_sha256_16` verified (same bar as other decode levers on main,
   e.g. receipts backing #2488 / #2506; probe digest `33cef5b854cfd18c`).
2. Per-dispatch timestamps on the M6 board (valid_bits > 0) would let this
   lane do the attribution on the mini directly instead of via the M1 Max
   host.

## Hygiene

Userspace only: Vulkan loader untouched (default ICD for the Apple legs; the
RADV override was confined to the Navi 33 receipt and not retried). Staged
venvs (~450 MB on the mini, a /tmp venv on the M1 Max host) documented here;
the build host kept its own scratch.

# G13C/G14C one-dispatch subgroup decode SDPA (issue #985) — correctness and 5-pair ABBA

Date: 2026-11-29. Receipt for branch `w82/sdpa-one-dispatch` (omarchy-mlx#985).

## Hosts and provenance

- G14C: Apple M2 Max (G14C B1), Linux aarch64, Vulkan driver Honeykrisp
  (`/usr/lib/omarchy-mlx/vulkan/honeykrisp_icd.aarch64.json`, package mesa-git
  in that directory). Wheel `mlx-omarchy 0.32.4.dev202611300227+91dba46a` built
  from branch head `91dba46a` (kernel/route code identical to PR head `05e079f4`;
  the later commit only touched the test file).
- G13C: 16-inch MacBook Pro, Apple M1 Max (G13C C0), Linux aarch64, same
  Honeykrisp package path, same wheel copied from the G14C build.
- Model: `mlx-community/Qwen3-4B-Instruct-2507-4bit`, snapshot
  `50d427756c6b1b2fe0c0a10f67fbda1fc8e82c1b`. Decode legs: prompt 512 tokens,
  8 warmup, 64 greedy tokens; k_len during decode ~520..584, inside the
  kernel's 512..640 window for every generated token.
- Every leg ran as one `gpu-turn` ticket on each host's GPU queue.

## Correctness (C++ suite on both chips)

`omarchy_sdpa_split_tests` under `VK_ICD_FILENAMES=<honeykrisp>` on each host:

- G14C: 19/19 test cases, 240,944/240,944 assertions.
- G13C: 19/19 test cases, 240,944/240,944 assertions.
- `MLX_OMARCHY_TRACE_DISPATCH=1` shows `kernel=659 count=4096 gx=32`
  (SdpaDecodeOnedispBF16Hd128) firing 13x per host inside the gate and
  72x across a real 12-step model decode leg on G13C under
  `MLX_OMARCHY_SDPA_ONEDISP=1`. Zero Workgroup storage / barriers /
  atomics in the SPIR-V; one OpGroupNonUniformFAdd per key per lane.

## ABBA results (5 pairs per cell, ABBA-interleaved, ids_sha per leg)

All four cells produced identical token streams:
`ids_sha=b92d5a709624db78` on every leg on both hosts.

### Cell 1: B=`MLX_OMARCHY_SDPA_ONEDISP=1` vs A=default route

| host | A median ms/tok | B median ms/tok | delta | wins |
|---|---|---|---|---|
| G14C | 9.832 | 9.811 | -0.2% | 3/5 (noise) |
| G13C | 10.343 | 10.348 | +0.05% | 2/5 (noise) |

The default at ctx512/hd128 on both chips is already a one-dispatch kernel
(the online-softmax route, `sdpa_online_default`): onedisp matches it at
model granularity within noise. SDPA is a small share of the decode step at
512 keys.

### Cell 2: B=`MLX_OMARCHY_SDPA_ONEDISP=1` vs A=forced split-K (`DECODE_SPLIT=1,PV=1,BK64=1`, the issue's original control)

| host | A median ms/tok | B median ms/tok | delta | wins |
|---|---|---|---|---|
| G14C | 11.172 | 9.786 | -1.39 ms/tok, ~+14.2% tok/s | 5/5 |
| G13C | 11.836 | 10.350 | -1.49 ms/tok, ~+14.4% tok/s | 5/5 |

The issue's >=0.50 ms/tok gate vs the split-K control is cleared on both
target chips with 5/5 pair wins and bit-identical greedy output.

## Raw data

Per-leg medians (`RESULT` lines) and per-token windows (`*.ndjson`) are on
the hosts: `~/scratch/w82-985-out*` (G14C) and `~/scratch/w82-985-out-jw16`,
`~/scratch/w82-985-out-split` (G13C); run logs `/tmp/w82-985-*.log`.

# IO read batches — sub-32 MiB weight reads on the shared pread pool

`ParallelFileReader::read(data, n, offset)` splits reads ≥ `batch_size_`
into parallel `pread` batches on a shared thread pool. `batch_size_` was
32 MiB (`1 << 25`), so every smaller tensor read serially on the eval
thread. On `SiddhJagani/Qwen3.8-2B-mlx-4Bit`, 711 MB of the 1059 MB of
weight bytes sits in the 2–16 MiB band. Lowering the bound to 2 MiB
(`1 << 21`) puts those reads on the existing batch pool (`n_cores/2`
workers); reads < 2 MiB keep the same serial path. Bit-identical by
construction — same bytes, same reader contract, scheduling only.

## Environment

- Host: <m2-max-host> (Apple M2 Max, G14C)
- Driver: Borealis (Honeykrisp-derived)
- Model: `SiddhJagani/Qwen3.8-2B-mlx-4Bit` (1059 MB weight bytes,
  694 `Load` prim evals inside `mlx_lm.load()`)
- Arms: base wheel stamped `db0859f` (the PR's merge-base `db0859f75`)
  vs rb wheel stamped `2d9fb8c` (this head `2d9fb8c32`), provenance
  asserted per run
- Harness: interleaved fresh processes; `mlx_lm.load()` wall time,
  median of 3 per arm; rep0-prefill ABBA for the NULL prediction

## Results

load() wall time, median of 3 interleaved fresh processes:

| arm | load() ms |
|---|---|
| base `db0859f` | 1571 |
| rb `2d9fb8c` | 1399 |

**−172 ms (−11%)** on a 1 GB model; larger models gain more (more bytes
in the newly-batched band).

rep0 prefill ABBA: NULL by construction (~731 vs ~742 ms — reads all
complete inside `load()`, before generate starts). Greedy-decode token
ids identical across arms: `3eb8025d80c0`.

Step-timeline check on the rb arm (`MLX_OMARCHY_STEP_TIMELINE`):
`Load` prim_eval total 377 → 293 ms; load window 0.313 → 0.243 s —
the wall win lands where the patch scopes it.

Microbench (serial pread vs batched on the shared pool, mid-size
tensors): ~2.3 GB/s serial vs ~9–10.5 GB/s batched.

## Provenance note

Measured by the branch's author lane on the M2 Max host at head
`2d9fb8c32`; the lane was OOM-killed before committing this file, and
its harness logs were on the bench host only. Every number above is
transcribed verbatim from the completed PR-body table at that head —
not re-measured. Fields that did not survive the lane (kernel version,
Mesa build, exact harness path, thermal procedure) are deliberately
omitted rather than reconstructed.

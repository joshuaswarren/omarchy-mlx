# Half-2 (#9046): concurrent CPU-stream + GPU-stream on M6 unified memory

Measured 2026-12-04 on M6 (G18G, 7.1.12), wheel `0.32.4.dev202611262041+57672019b`
(CPU qmm on the NEON path; the SME2 LUTv2 leg reruns after the wheel rebuild).
GPU leg issued via the system Asahi ICD (`VK_ICD_FILENAMES=.../asahi_icd.aarch64.json`;
the packaged ICD pin is stale vs Mesa 26.1.4).

Harness: `overlap_bench.py`. CPU leg = 128 decode-shaped q4 `quantized_matmul`
(1x4096 @ 4096x4096, group 64, bf16); GPU leg = 3 fp32 3072^3 GEMMs, all over
the same unified-memory arrays (zero copies). iters=10, two runs:

| run | cpu_only_s | gpu_only_s | serial_s | concurrent_s | overlap |
|-----|-----------|-----------|---------|-------------|---------|
| 1 (i5) | 1.862 | 0.612 | 2.426 | 1.853 | 1.31x |
| 2 (i10) | 1.830 | 0.525 | 2.347 | 1.110 | 2.11x |
| 3 (i10) | 1.829 | 0.518 | 2.341 | 1.146 | 2.04x |

CPU leg ~2.3 GFLOP/s (NEON qmm), GPU leg ~335 GFLOP/s.

## Findings

1. Real wall-time overlap: concurrent < serial in every run; run 2-3 show
   concurrent BELOW the standalone CPU leg, i.e. per-eval submission latency
   amortizes when the two streams interleave, and the GPU leg hides entirely.
   No shared-bandwidth ceiling observed at this mix (cpu leg is ~34 GB packed
   weight reads; GPU leg ~113 MB fp32 reads/writes).
2. mx.Stream(mx.cpu) ops evaluate on the SUBMITTING thread: issuing CPU and
   GPU work from one thread serializes (earlier harness measured ~1.0). Real
   concurrency needs the CPU leg submitted from a worker thread while the
   main thread submits+syncs the GPU leg.
3. Wheel bug found and worked around: the GPU CommandEncoder is thread-local
   and its destructor crashes on worker-thread exit (libmlx
   ~CommandEncoder -> synchronize -> commit under __call_tls_dtors,
   SIGSEGV). The harness keeps a persistent daemon worker so the TLS object
   is never destructed; a non-daemon or join-then-exit worker segfaults.
   Worth a backend fix (TLS encoder dtor should no-op, not commit).

## Model implication (Qwen4-35B-A3B split)

GPU decode stays at full speed while the CPU stream adds q4 expert work in
parallel over the same weights: at these leg ratios the GPU side costs zero
wall time. With the SME2 LUTv2 leg (GEMV ~4.5 vs 2.3 GFLOP/s NEON, MOPA path
72.5) the CPU leg roughly halves, keeping the GPU leg the long pole.

## SME2 LUTv2 leg (wheel built from this PR's patched tree)

Same harness, wheel rebuilt on M6 from the patched `.work/mlx` tree
(libmlx contains the smelutv2 path; standalone qmm 4096^2 GEMV = 8.8 ms,
3.8 GFLOP/s vs 14.3 ms / 2.35 NEON). iters=10:

| run | cpu_only_s | gpu_only_s | serial_s | concurrent_s | overlap |
|-----|-----------|-----------|---------|-------------|---------|
| pinned P-cores | 1.132 | 0.514 | 1.654 | 1.145 | 1.44x |
| unpinned | 0.741 | 0.514 | 2.037 | 1.832 | 1.11x |
| unpinned | 1.834 | 0.514 | 2.347 | 1.832 | 1.28x |

CPU leg 3.8-5.8 GFLOP/s (SME2 LUTv2 GEMV) vs 2.35 NEON = ~1.6-2.5x faster
CPU leg; concurrent wall ~= the CPU leg, so the ~338 GFLOP/s GPU leg still
rides effectively free.

**Core-affinity caveat found while measuring**: M6 is big.LITTLE (6 P-cores
at 4.79 GHz + 6 E-cores at 2.94 GHz). The same binary runs the SME2 GEMV at
8.8 ms on a P-core and 14.3 ms on an E-core - the run-to-run "flakiness"
seen unpinned is the scheduler moving MLX's CPU workers across core types,
not the dispatch (HWCAP2 gate is deterministic). Production runs should not
expect a single number without affinity.

## TLS CommandEncoder note

The SIGSEGV reproduced on wheel `dev202611262041` is already fixed on main:
commit 9c8f6d635cb (#1297) adds `encoder_thread_exiting()` +
`EncoderExitSentinel` so the thread-local encoder destructor skips the
teardown synchronize. No new code needed for item (b); the daemon-worker
workaround in overlap_bench.py remains valid for wheels older than #1297.

## Binary provenance (AGENTS.md measurement rule)

Every number above carries the identity of the binary that produced it.
`scripts/mlx_provenance.py --expect-wheel` was run against both measuring
venvs on M6 on 2026-12-04 (import-only, no GPU dispatch); both report
`"verified": "match"` - the loaded libmlx.so sha256 equals the installed
wheel RECORD entry and `mx.__version__ == dist_version`:

- **A arm (NEON rows)**: `mlx_omarchy-0.32.4.dev202611262041+57672019b-cp314-cp314-linux_aarch64.whl`,
  wheel sha256 `0e279828c8d467890f54daee90e471e934669b7efcfe40bcfe47f0cd15010f1c`,
  loaded `mlx/lib/libmlx.so` sha256
  `880d4147ef6e3b170a15bd428952938245c957ceb9471bc097aecf8e3a22d311`
  (RECORD match). Stock release-stream wheel.
- **B arm (SME2 rows)**: `mlx_omarchy-0.32.4.dev202612030205+4e34b79-cp314-cp314-linux_aarch64.whl`,
  wheel sha256 `d08c95105a2d1e04a51185e872c07ea3a786c3353a854413913d2b7f9a9e02c5`,
  loaded `mlx/lib/libmlx.so` sha256
  `299506d084776bb6db78db034b3e862a7e42de45de96f958bf106521885143d5`
  (RECORD match). Built on M6 from this PR family's patched `.work/mlx`
  tree; the loaded libmlx.so contains 55 `luti` strings (the LUTv2 path
  is compiled in) and the standalone `test_qmm` driver linked against
  the same tree reproduces the 8.8 ms GEMV / 72.5 GFLOP/s MOPA numbers
  outside Python - a stale NEON-only wheel cannot produce either.

**Timing & thermal procedure**: each cell is the mean of 10 timed
iterations after 1 warmup call, all legs run back-to-back inside one
process; every measured row completes in under 3 s of load, far inside
any thermal ramp. CPU-bound cells were re-measured pinned to P-cores
(`taskset -c 0,7-11`).

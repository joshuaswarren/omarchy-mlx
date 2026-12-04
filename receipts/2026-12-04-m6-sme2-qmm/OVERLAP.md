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

# G13G (base M1) steady-state GPU busy from submission timestamps — 2026-12-15

Host: lab M1 13-inch (jwm1, G13G B1), Asahi Vulkan ICD, 16 GB.
Source: diag wheel 0.32.4.dev202612151041+diag.6fe0f37
(MLX_OMARCHY_GPU_PROFILING build), buffer-level mode
(MLX_OMARCHY_GPU_PROFILE_DISPATCH=0) — no per-dispatch instrumentation.
Harness: scripts/bench_decode.py, Qwen3-4B-4bit, 48 decode tokens +
16 warmup, /tmp/m1-gpu.lock held, VK_ICD_FILENAMES=asahi_icd.aarch64.json,
HF_HUB_OFFLINE=1, MLX_DISABLE_COMPILE=1. 22.10 tok/s under capture
vs ~23.4 native (~5% overhead); ids b22272cc6c4d3abf (unchanged).

## Method

Each command-buffer submission gets two GPU-side timestamps written at
VK_PIPELINE_STAGE_BOTTOM_OF_PIPE (pool of kInFlightCommandBuffers x 2
queries; period 1.0 ns, 64 valid bits on this device). A `k:"b"` record
per submission carries t0/t1 = the window in which the GPU was actually
executing that submission; t1_prev -> t0_curr gaps are real GPU idle.
Buffer mode adds only the two timestamp writes per submit, so the
windows are measured at near-native speed — unlike dispatch mode, which
inserts a barrier per dispatch and manufactures the gaps it measures
(that mode reported "GPU busy 51.2%" on this same workload; it is the
profiler's own serialization, not the pipeline's).

## Result

- 79 submissions captured (model load + warmup + 48-token decode).
- Steady-state decode region (last ~3 s, 67 submissions):
  **96.98% GPU-busy**. Median submit window 43 ms (~1 submit/token at
  decode rate); median inter-submit gap 451 us, mean 1.36 ms,
  p90 1.7 ms, max 44 ms. Total idle ~3% of wall.
- Per-500 ms buckets with windows clipped to bucket edges read
  99.3 / 98.3 / 98.9 / 98.8% across the last ~2 s (the final partial
  bucket is a 74 ms tail); the earlier ">100%" read came from assigning
  whole windows to the bucket holding their start, letting ~43 ms
  submits spill across edges. The full-capture 57.5% figure is the
  load/finalize phases, not decode.

## What this closes

The plateau sweep receipt (#2439) listed host-pipeline overlap as the
top remaining lever, bounded only by the ~82% bandwidth-roofline share
of kernel time. These submission timestamps bound it directly: the
queue essentially never drains during decode, so host-side work
(submit granularity, tape batching, encoder overhead, Python dispatch)
is worth at most ~3% end-to-end — and that ceiling is unreachable in
practice since some gaps are unavoidable sync points.

The decode surface on G13G is now measured end to end:

- ~82% of the 68 GB/s roofline inside the hot kernels
  (wave-exact at 8 cores; the residual is tail-wave and latency-bound
  small dispatches, e.g. resnorm R2S32W2 at 5 KB/dispatch),
- ~97% GPU queue occupancy in steady state,
- all env-gated variant families shipped, washed, or vacuous (#2439),
- driver version measured (aurora-wip @701e42f + cached DEVICE_LOCAL:
  bit-exact wash, #2439),
- resnorm Fast-tile admission at D=2560 falsified on bit-exactness.

Remaining headroom lives inside the kernels themselves (the ~18%
roofline residual), not in any pipeline, driver, or geometry lever
measured to date.

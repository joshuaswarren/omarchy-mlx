# Mixed-precision projection decode on Apple M1 Max — oQ3e near-parity, STQ-4 much slower at batch 1

2026-12-29, lane g24/squawk-230c175f. This receipt covers the first
Apple Silicon run of the mixed-precision ABBA harness added in this
branch. It answers only the operator question: for one real Qwen4 expert
projection and one token row per call, how do BF16, oQ3e affine, and
STQ-4 decode compare?

**This is not end-to-end model serving tok/s.** Every timed call is a
Python-level `Plan.matmul` plus `mx.eval` for one row through one
projection. Python and evaluation overhead are included. The STQ path
reconstructs the matrix inside each call, so batch-1 decode does not
amortize that reconstruction across tokens or experts.

## Provenance

- Host: `jw16-linux`, MacBook Pro 16-inch M1 Max, kernel
  `7.3.0-6-2-egpu-ARCH`, boot ID
  `c554f3b6-1c8e-4eff-898e-957d4f617029`.
- Device selected by omarchy-mlx: `Apple M1 Max (G13C C0)`, Borealis,
  Vulkan API 1.4.363, driver info `Mesa 26.3.0-devel, Borealis, derived
  from Honeykrisp`, 32 GPU cores. The device was reopened successfully
  by separate smoke, untraced, traced, and final benchmark processes.
- Wheel: `mlx_omarchy-0.34.0.dev202612290624+6f4d295-cp314-cp314-linux_aarch64.whl`,
  sha256 `ec8cd44c4ae9da21e4c627fe68ebcbcfea142a726c84909fdc7883735e20bf89`.
  The loaded `mlx.core`/`libmlx.so` hashes matched the installed wheel;
  the harness printed `verified=match` before emitting numbers.
- Source base: commit `6f4d295ca257922ace16874647bab95d5e1db70f`
  (contains PR #3048 STQ routing). The wheel build was made from a git
  archive, so the build script's embedded source-stamp line says
  `unknown`; the release-local version segment `+6f4d295` is the source
  identifier used here.
- Fixture: Qwen4-35B-A3B layer 0, expert 0, gate/up/down projections.
  Pinned revisions: BF16 `c93e56b88723044caa5fb44d752795e41f7a0cc8`,
  oQ3e `95e250a45e26d247056b33964ccea908bc3ac1cf`, STQ-4
  `745622434e431d40274477276306ffb9f7295651`. Cached fixture sha256
  `0db9f27a5709440ec1e43781e351d430f59f62c5a80e57ca3f89dd6050590d60`;
  the fixture contains the exact projection byte ranges and seeded input
  rows used by the measurement.
- Command: `flock /tmp/m1-gpu.lock .../mixed_precision_abba.py --cycles 5
  --tokens 128 --bootstrap 10000`; result artifact sha256
  `7f18d91ddb431044873cb2f275f5dc07b401fb0a9a1999537bde739c6b5ac89a`.
- Timing procedure: five ABBA cycles per pair, 128 one-row calls per leg,
  percentile bootstrap over the ten leg rates per arm. The final run began
  2026-12-29T06:58:10Z and exited 0 at 06:58:36Z.
- Thermal procedure: `/sys/class/thermal` was read immediately before and
  after the final run. CPU zones were already hot because of unrelated
  host work: before 81.735-94.098 degC, after 93.237-105.545 degC;
  battery sensor stayed 33.4 degC. These are CPU-zone readings, not a
  controlled GPU temperature or quiet-machine procedure.
- Host conditions: load average 7.65 before the first run and 8.11 after.
  Heavy CPU processes were running, including llama-server instances and
  an RSI Python process. `vulkaninfo` enumerates the llama.cpp `--device
  Vulkan0` target as the Intel Arc Pro B60 eGPU, while omarchy-mlx
  selected the Apple M1 Max device; no cooperating benchmark held the
  independent `/tmp/m1-gpu.lock` during the measurement. CPU and thermal
  contention still widens the dense/affine confidence intervals.
- Dispatch trace: `dispatch-trace.stdout` records `[rtmod] DISPATCH`
  compute submissions from a separate one-token gate-projection probe.
  In that trace the BF16 path dispatches the dense matmul kernel, while
  each STQ row shows the STQ reconstruction dispatch followed by the
  matmul dispatch. The trace probe is separate so tracing overhead is
  not included in the reported timings.

## Results

Each pair used ABBA leg order, five cycles, 128 tokens per leg, and a
percentile bootstrap over leg rates. `B/A` is the bootstrap ratio of
mean leg rates.

| projection | comparison | BF16 mean tok/s [95% CI] | quantized mean tok/s [95% CI] | B/A [95% CI] | quality vs BF16 |
|---|---:|---:|---:|---:|---|
| gate | oQ3e | 2704.5 [2302.9, 3130.2] | 2819.9 [2304.8, 3349.0] | 1.043x [0.810, 1.326] | cosine 0.983390, rel-RMSE 0.1815 |
| up | oQ3e | 2848.4 [2474.0, 3247.3] | 3062.0 [2568.1, 3547.4] | 1.075x [0.867, 1.325] | cosine 0.980801, rel-RMSE 0.1955 |
| down | oQ3e | 3093.0 [2668.5, 3530.8] | 2578.4 [2304.1, 2890.6] | 0.834x [0.699, 1.005] | cosine 0.984435, rel-RMSE 0.1757 |
| gate | STQ-4 | 3852.6 [2987.2, 4781.3] | 258.3 [253.6, 263.2] | 0.067x [0.054, 0.087] | cosine 0.996515, rel-RMSE 0.0855 |
| up | STQ-4 | 3426.0 [2969.2, 3772.8] | 254.7 [247.5, 261.0] | 0.074x [0.067, 0.086] | cosine 0.995878, rel-RMSE 0.0913 |
| down | STQ-4 | 3173.5 [2545.6, 3939.2] | 262.3 [256.1, 268.9] | 0.083x [0.066, 0.103] | cosine 0.996507, rel-RMSE 0.0847 |

A prior untraced run with the same command completed immediately before
the thermal-instrumented run. Its point estimates had the same ordering:
oQ3e ratios 0.940-1.013x and STQ-4 ratios 0.060-0.073x. The run-to-run
dense/affine variation is consistent with the recorded CPU and thermal
contention.

## Interpretation

- oQ3e is near BF16 in this batch-1 operator measurement. Gate/up ratio
  intervals comfortably include 1.0; down is lower in the final run but
  its interval still reaches 1.005. This is parity evidence, not a proof
  of zero cost on a quiet host.
- STQ-4 is numerically close on this probe (cosine about 0.996) but is
  about 12-15x slower than BF16 for the same single-row projection call.
  The STQ intervals are tight because the shader/decode cost dominates;
  the dense baseline varies with host CPU and thermal contention.
- STQ extraction order was validated by the output quality, not assumed:
  a wrong trellis tile order would not produce cosine about 0.996.
- These quality metrics are projection-output agreement for one seeded
  input vector. They are useful parity evidence, but they are not
  perplexity, downstream-task quality, or end-to-end generation quality.

## Artifacts

- `result.json` — complete measurements, legs, bootstrap intervals,
  quality metrics, device data, and provenance.
- `full-run.stdout` — exact combined stdout/stderr from the final
  thermal-instrumented benchmark.
- `dispatch-trace.stdout` — separate Vulkan dispatch trace probe.
- Harness self-test and unit tests before the run:
  `python3 scripts/mixed_precision_abba.py --self-test` and
  `python3 -m pytest -q tests/test_mixed_precision_abba.py`, 9 passed.

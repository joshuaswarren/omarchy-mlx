# Historical v1: prompt-inclusive speculative + layerwise-quantized generation — matched ABBA (G24)

2026-12-29, lane cez/047e20b0. First Apple Silicon run of `scripts/spec_quant_abba.py`,
the original harness that times plain decode (arm A) against the combined path (arm B) in
matched ABBA legs and scores B's parity against A.

**These are `spec-quant-abba/1` results, not v2 decode rates.** Each leg includes
the seven-token prompt and first token. The v1 JSON calls arm A `bf16_target`,
but the harness used the initializer's default dtype without setting or recording
it. It ran the neural DFlash2 block and prompt copy, not the attached suffix
model that v2 measures. The target is the random-init micro Inkling-2 from
`tests/test_mlx_lm_inkling2_load.py` (hidden 64, 24 layers, vocab 128).

Host and boot identifiers, local paths and process listings are redacted.
`SHA256SUMS` covers the redacted files. The timing, parity and counter values
are unchanged.

## What each arm is

- **A — plain baseline:** `stream_generate(plain_target, prompt, max_tokens)`, greedy, no drafter.
- **B — combined:** the same weights (one seed, equality asserted before quantization),
  `nn.quantize` with the `exercise_g24` predicate (4-bit dominant, 8-bit on `lm_head` and
  the k/v projections, message gates native; 177 `QuantizedLinear`, group 64), decoded by
  **one** `stream_generate` call carrying the DFlash2 drafter, its 32-entry draft shortlist
  and prompt-copy proposals. The harness refuses numbers unless the drafter ran inside
  every B leg and never inside an A leg.

Parity scores: the free-running prefix before B first diverges from
A's reference, teacher-forced greedy top-1 agreement over the reference (A's own
teacher-forced agreement is the ceiling), and mean logit cosine.

## Provenance

- MacBook Pro 16-inch M1 Max, kernel `7.3.0-6-2-egpu-ARCH` (the same boot as `receipts/2026-12-29-g24-mixed-precision-abba`).
- Device: `Apple M1 Max (G13C C0)`, Mesa 26.3.0-devel Borealis/Honeykrisp, ICD
  `/usr/lib/omarchy-mlx/vulkan/honeykrisp_icd.aarch64.json` (probe transcript in the lane notebook).
- Wheel (artifact A): `mlx_omarchy-0.32.4.dev202611221646+60ed498-cp314-cp314-linux_aarch64.whl`,
  sha256 `19ff8998be619efcb5b07776ccda121c141c5bbb4c0d8ed6acbf98ed90e70d23`. The harness printed
  `verified=match` (`core.cpython-314-aarch64-linux-gnu.so=sha256:615f0eb19f8f7d17`,
  `libmlx.so=sha256:a5eb3d78b29089d9`) before emitting numbers.
- mlx-lm `0.31.3` with this tree's `patches/` series applied by `scripts/apply-mlx-lm-patches.sh`;
  harness, `omarchy_mlx` and patch series from commit `9b65ac143b` (exported with `git archive`).
- **DFlash2 custom kernels: OFF** (`MLX_OMARCHY_DFLASH2_KERNELS=0`). The Nov 22 wheel's
  MSL-subset compiler rejects the Dec 19 DFlash2 kernel source at runtime
  (`'static_cast' : undeclared identifier` — `run-kernels-refused.stdout`), so arm B ran on the
  documented upstream-kernel fallback.
- Competing load throughout. CPU zones 69-79 degC before,
  76-89 degC after.
- Command: `flock /tmp/m1-gpu.lock venv-q/bin/python scripts/spec_quant_abba.py --cycles 5
  --tokens 128 --bootstrap 10000`; began 2026-12-29T14:41:03Z, exited 0 at 14:44:27Z.

## Artifact A — qualify wheel, DFlash2 kernels off

Ten legs per arm in A,B,B,A order (tok/s):

| Cycle | A | B | B | A |
|---|---:|---:|---:|---:|
| 1 | 17.45 | 10.68 | 11.72 | 18.54 |
| 2 | 20.59 | 10.86 | 11.70 | 17.82 |
| 3 | 19.85 | 10.72 | 11.84 | 17.90 |
| 4 | 20.69 | 10.74 | 11.77 | 17.65 |
| 5 | 19.87 | 10.78 | 11.93 | 17.96 |

Percentile bootstrap over the ten leg rates per arm, 10000 resamples, seed 0:

| Arm | mean tok/s | 95 percent CI |
|---|---:|---|
| A — plain | 18.83 | [18.10, 19.60] |
| B — combined | 11.28 | [10.96, 11.60] |
| B / A | **0.599** | [0.571, 0.629] |

Drafter: 112 `draft_block` calls per B leg (128 tokens); 9 of 128 tokens came from drafts in
every B leg (7 percent); 0 calls in every A leg.

Parity of B against A's 128-token reference:

| Score | Value |
|---|---:|
| Free-running prefix match | 0 of 128 tokens (first token differs) |
| Teacher-forced greedy top-1 agreement | 0.78125 (100 of 128) |
| Same score for A against its own reference (ceiling) | 1.000 |
| Mean logit cosine | 0.97792 |

Redacted result JSON sha256 `e88da01313ca909a5d697ae699ba9efe5c11bb731e35ee32d6afada7b5f1c4c8`.

## Artifacts B and C — fresh wheel from this branch, drift-contaminated

A wheel built from this branch’s tree (`mlx_omarchy-0.34.0.dev202612291453+2de145dafb-cp314-cp314-linux_aarch64.whl`,
sha256 `fb3ea04692f47e36755b8d0a4a27ce2a5ed318c9156a1990ea93b8ae63be2ca0`, bundle gate passed, `verified=match`)
runs arm B with the **DFlash2 custom kernels ON** (117 drafter calls per B leg, 8 of 128 tokens from drafts) and
reproduces artifact A's parity (teacher-forced top-1 0.750, logit cosine 0.98102, prefix match 6 of 128).

**Its absolute rates are not valid.** In both arms the legs decay monotonically by about 40 percent over the
eight-minute run, and arm A's first leg is already half of artifact A's rate:

| Cycle | A | B | B | A |
|---|---:|---:|---:|---:|
| kernels on | 8.80 | 7.80, 7.66 | | 7.74 |
| | 7.70 | 6.49, 6.27 | | 7.04 |
| | 6.82 | 5.41, 5.20 | | 6.21 |
| | 6.06 | 4.63, 4.49 | | 5.51 |
| | 5.44 | 4.03, 3.93 | | 5.13 |
| kernels off (discriminator) | 8.94 | 7.75, 7.60 | | 8.03 |
| | 7.73 | 6.56, 6.27 | | 7.14 |
| | 7.12 | 5.63, 5.20 | | 6.28 |
| | 6.28 | 4.56, 4.51 | | 5.45 |
| | 5.49 | 3.98, 3.86 | | 5.13 |

CPU zones were 69-84 degC. The kernels-off run on the same wheel reproduces the
decay. The two wheels also used different ICDs, so these runs do not isolate
the cause. Kernels on B/A 0.842 [0.701, 1.007], kernels off B/A 0.827. The
bootstrap CIs assume independent legs and do not cover this drift.

## Reading it

On this random target artifact A's combined rate is about 40 percent lower while only 7 percent
of tokens come from drafts: a random drafter and prompt-copy rarely hit, so B pays draft plus
verify for little gain. That is a property of random weights, not of DFlash2 on a trained
checkpoint. The 4-bit dominant weights change the greedy argmax at 22 percent of teacher-forced
positions on this random model (cosine 0.978). A's legs that follow a B leg read 1.5-3 tok/s
lower than A's legs that follow an A leg in every cycle; the ABBA order balances that across
arms. All of this is inference from one run on a loaded host.

## Files

- `result-qualify-wheel.json` — artifact A, the full harness output.
- `run-qualify-wheel.stdout` — artifact A transcript (pre-flight, thermal zones, legs, rc).
- `run-kernels-refused.stdout` — the kernels-on refusal on the same wheel.
- `result-fresh-wheel-kernels-on.json`, `run-fresh-wheel-kernels-on.stdout` — artifact B.
- `result-fresh-wheel-kernels-off.json`, `run-fresh-wheel-kernels-off.stdout` — artifact C, the discriminator.
- `SHA256SUMS`.

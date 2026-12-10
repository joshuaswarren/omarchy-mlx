# G13C greedy top-1 head takes the composed head GEMV and a top-1 pass over its logits

Date: 2026-12-10. Machine: 16-inch M1 Max MacBook Pro (G13C), kernel `7.3.0-6-1-ARCH` (`linux-aurora
7.3.0.aurora6-1`), one boot (`84712e44-2961-4294-a0e6-7a5bc02386f7`), firmware OS 13.5, system firmware 26.6.2, m1n1
1.0.0b18-g3f0fcc9d. Vulkan driver: `vulkan-aurora 1:26.3.0_devel.20261207.236187.ea19aab59df4-3` (Borealis, API
1.4.363). Model: `mlx-community/Inkling-2-Mini-4bit` (untied 4-bit vocabulary head: N 201024, K 2304, softcap 30,
200058 live rows).

## Change

Greedy decode of this model takes `mx.fast.qmm_q4_top1`. On G13C a one-row call now dispatches the head GEMV that
`QuantizedMatmul` picks for the same weights (R2S32W2) into a bf16 logits scratch, then `QmmVecQ4Top1LogitsBF16` (a
256-lane pass over 4096 logits per workgroup with the fused pass's softcap, live-row cut and tie rules), then the
existing merge. Before, it ran the fused `QmmVecQ4Top1S16BF16` pass and the merge.

## Builds

Both wheels were built on a 13-inch M1 MacBook Pro running the same Omarchy toolchain (gcc 16.1.1, cmake 4.5.1,
shaderc 2026.4, glslang 1.4.363, Python 3.14.10) with `rb-build.sh` (`rb-t2-ab.log`), then installed into two venvs on
the 16-inch with `t2-venv.sh` and `venv1.sh`.

| Side | Commit | Wheel |
|---|---|---|
| main | 9387401b | `mlx_omarchy-0.32.4.dev202612100825+9387401` (`2f4c33445ce6e3b6`) |
| change | f3208155 (9387401b + the change) | `mlx_omarchy-0.32.4.dev202612100834+f320815` (`04b06c117da24688`) |

The first copy of the change wheel on the 16-inch was cut short when that host went down, and `t2-venv.sh` refused it
(`t2-venv.log`: "is invalid"). The wheel was copied again, its sha256 checked, and `venv1.sh` built that venv
(`t2xh-venv.log`). The PR head is the change rebased on main 65f7181f: it adds and removes the same library and test
lines as f3208155 adds to 9387401b (the new enum entry now follows main's newer entries in `compute.h`), plus the
measured numbers in a `device.h` comment and these receipts. It also adds `qmm_q4_top1_gemv_grid_fits`: when the head
GEMV or the top-1 pass would dispatch more than 65535 workgroups along X, the call keeps the fused route. This head
dispatches 3141 and 49, so the measured route is the same.

## Results

`t2-test.sh` ran in one guard row (`t2x-test.log`):

- Runtime tests, `tests/test_wave8d_qmm_q4_top1.py --require-runtime` on the change (`t2-runtime-tests.log`): token
  parity with `quantized_matmul` + softcap + unpadded slice + argmax, the tie, cut and saturation edges, and the
  0-ULP logit bracket (6 shapes, two with N >= 4096) pass for the default, GEMV-forced, S16-forced, S8-forced and
  fallback arms, and the float64 NumPy reference token matches.
- Kernels of one top-1 call on the head shape (`t2-kernel-*.log`, `MLX_OMARCHY_TRACE_DISPATCH=1`): main runs
  `QmmVecQ4Top1S16BF16` and `QmmVecQ4Top1Merge`; the change runs `QmmVecQ4WordSubgroupBF16R2S32W2`,
  `QmmVecQ4Top1LogitsBF16` and `QmmVecQ4Top1Merge`.
- Wall time per head call, `lmh_bench.py top1`, 40 calls, three rounds in rotating order, same token 191464 in every
  run: main 1.392 / 1.414 / 1.404 ms, change 1.165 / 1.169 / 1.155 ms, change with `MLX_OMARCHY_Q4_TOP1_GEMV=0`
  1.544 / 1.399 / 1.397 ms.

Decode timing: `decode_steady.py`, one process per run in the order main, change, change, main, main, change, change,
main; three prompts, 8 warm-up tokens and then 3 rounds of 64 tokens per prompt; before each process the run waits up
to 240 s for the SoC die to cool to 80 C. Medians of the four processes per side, in ms per token (`t2-i-*.log`):

| Prompt | main | change | change / main |
|---|---|---|---|
| chat | 18.704 | 18.444 | 0.9861 |
| code | 18.707 | 18.433 | 0.9853 |
| eng | 18.732 | 18.463 | 0.9857 |

Every process of the change ran faster than every process of main (change 18.406 to 18.493, main 18.661 to 18.844).
`check_digests.py --across` found one token digest per prompt across all eight processes. Both venvs passed the
provenance check (`verified=match`), and the Vulkan device reopened after the run (`t2-reopen.log`).

## X-grid check

`t2v-test.sh` ran on a 13-inch M1 MacBook Pro (G13G, kernel `7.3.0-6-1-ARCH`, boot
`3bc94128-6c7c-4544-94c1-c7f7c065db0d`, `vulkan-aurora 1:26.3.0_devel.20261207.236187.ea19aab59df4-3`) with the
release wheels of the PR head 4c65cb1b (`9fd397b9e0e5f8c9`) and of the change before the check, f3208155
(`04b06c117da24688`), both built with `rb-build.sh` (`t2v-test.log`):

- `tests/test_wave8d_qmm_q4_top1.py --require-runtime` at 4c65cb1b passed: parity, edges and the 0-ULP bracket
  for all five arms, the float64 reference, and the X-grid case (`t2v-runtime-tests.log`).
- `grid_probe.py` is that X-grid case alone: N 600000, K 64, the 2x4 geometry with R2S32 and R2S16 off, the GEMV
  route forced. Row 599000 holds the answer (logit 960); the next best row is 179737 (40.42). One top-1 call per
  softcap with a dispatch trace (`t2v-grid-venv-t2v.log`, `t2v-grid-venv-t2o.log`):

| Build | Kernels per call (workgroups asked for) | Token, softcap 0 / 30 |
|---|---|---|
| 4c65cb1b | QmmVecQ4Top1S16BF16 (18750), merge (1) | 599000 / 599000 |
| f3208155 | QmmVecQ4WordSubgroupBF16 (75000), QmmVecQ4Top1LogitsBF16 (147), merge (1) | 179737 / 179737 |

Before the check, the head GEMV asked for 75000 workgroups. The encoder then clamped every grid dimension to 65535
before it recorded the dispatch (the `[rtmod] DISPATCH` trace prints the count asked for), so the rows past 524280
stayed unwritten and the call returned row 179737, the best of the 524280 rows that 65535 eight-column workgroups
cover. The PR head keeps the fused route for this shape and returns row 599000. The encoder now refuses such a grid
for a kernel that never reads `gl_NumWorkGroups`, and this word GEMV is one (`docs/chip-portability.md`, F-12).

## Helpers

`lmh_bench.py`, `t2v-test.sh` and `grid_probe.py` are here. `decode_steady.py` (38c3a99a) and `check_digests.py`
(56d23246) are the copies in `receipts/2026-12-10-inkling-moe-combine-conv-res-fold/`; `grid_census.py` (91ebdb3d) is
in `receipts/2026-12-10-g13c-word-r2s4/`; `mlx_provenance.py` is `scripts/mlx_provenance.py`.

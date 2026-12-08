# Row-invariant message-gate batches: G13C A/B

- Hardware: 16-inch M1 Max MacBook Pro (Apple M1 Max, G13C C0, 32-core GPU), 64 GB.
- Kernel: 7.3.0-2-20261110.1-lab-ARCH.
- Driver: Borealis, Mesa 26.3.0-devel (git-a47a8a6766), system ICD
  (`VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/asahi_icd.aarch64.json`).
- Command, from the branch checkout:
  `VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/asahi_icd.aarch64.json flock /tmp/m1-gpu.lock python3 receipts/2026-12-07-mg-rowinv-ab/mg_rowinv_ab.py`
- Procedure: one process, both arms from the same wheel. Arm A sets
  `MLX_OMARCHY_INKLING_MG_ROWINV=0` (the earlier routes), arm B unsets it.
  The variable is read at dispatch, so the arms alternate per sample: one
  warmup sample, then 7 samples per arm, each timing 300 back-to-back calls
  with `mx.eval` after every call. Medians below. D = 2304, R = 64 (the
  Inkling-2-Mini message gate), messages passed as the strided
  `messages[..., 3, :]` view the model uses. The arms alternate inside one
  process, so thermal or load drift reaches both alike; the host GPU lock
  was held for the run.
- Row invariance: 200 random batches at scales 0.1 to 30; for each N, the
  rows whose bits differ from the same row run alone (N = 1).
- Wheel: built from `0eb8e3ca4ab`; the harness ran from `1825585` (receipt
  change only). Provenance line printed before any number:

      provenance: mlx-omarchy 0.32.4.dev202612072043+0eb8e3ca4ab mx=0.32.4.dev202612072043+0eb8e3ca4ab verified=match harness=1825585 core.cpython-314-aarch64-linux-gnu.so=sha256:8f82f3d3900a206a libmlx.so=sha256:7f3575a81d7b3a62

- Thermal: hwmon before max 64.7 C, mean 45.1 C over 62 sensors, load
  0.48 1.17 1.95; after max 66.6 C, mean 46.9 C over 66 sensors, load
  0.86 1.22 1.96.

## Time per call (median microseconds, includes the per-call eval and sync)

| N | pre-down A | pre-down B | B/A | post A | post B | B/A |
|---|---|---|---|---|---|---|
| 1 | 201.22 | 199.90 | 0.993 | 182.89 | 182.85 | 1.000 |
| 2 | 224.52 | 208.46 | 0.928 | 196.83 | 196.45 | 0.998 |
| 3 | 228.40 | 206.37 | 0.904 | 200.51 | 201.12 | 1.003 |
| 4 | 236.51 | 205.08 | 0.867 | 202.00 | 202.05 | 1.000 |
| 5 | 276.46 | 198.79 | 0.719 | 199.01 | 190.13 | 0.955 |
| 6 | 295.85 | 207.78 | 0.702 | 210.09 | 202.47 | 0.964 |
| 7 | 318.51 | 213.56 | 0.670 | 217.35 | 216.35 | 0.995 |
| 8 | 319.69 | 208.61 | 0.653 | 217.59 | 212.46 | 0.976 |

N = 1 takes the same kernels in both arms.

## Rows whose bits differ from the same row run alone (200 random batches)

| N | rows | A pre-down | A post | B pre-down | B post |
|---|---|---|---|---|---|
| 2 | 400 | 1 | 0 | 0 | 0 |
| 3 | 600 | 1 | 0 | 0 | 0 |
| 4 | 800 | 2 | 0 | 0 | 0 |
| 5 | 1000 | 20 | 0 | 0 | 0 |
| 6 | 1200 | 27 | 0 | 0 | 0 |
| 7 | 1400 | 33 | 0 | 0 | 0 |
| 8 | 1600 | 40 | 0 | 0 | 0 |

## Dispatch trace (one N = 6 pre-down and post per arm, `MLX_OMARCHY_TRACE_DISPATCH=1`)

| arm | dispatches | pre-down | post |
|---|---|---|---|
| A | 2 | kernel 1052, grid (64, 1, 1) | kernel 1046, grid (288, 1, 1) |
| B | 2 | kernel 1075, grid (192, 1, 1) | kernel 1078, grid (288, 2, 1) |

Vulkan device reopen, a fresh process after the run:
`REOPEN_OK mx=0.32.4.dev202612072043+0eb8e3ca4ab val=64.0`.

## Whole-model row invariance (Inkling-2-Mini-4bit)

One forward with L new tokens against the same L tokens decoded one at a
time (`mlx-community/Inkling-2-Mini-4bit` @ `9c0e296`, 55-token prompt, 8
greedy tokens; every decoder layer, attention, depth attention, message
input, message gate, router and MoE output, the message-gate ops and their
inputs, plus the logits, compared bit for bit per row). Command:
`HF_HUB_OFFLINE=1 VK_ICD_FILENAMES=... flock /tmp/m1-gpu.lock python3 rowinv_census.py`
(this directory), in the venv the A/B above verified (`+0eb8e3ca4ab`,
`verified=match`); the script's own provenance gate was added after this
run. The system wheel `+6d50a472c` (before this change) differs
at every L, 680 to 4111 of the same module outputs and every logit row,
and the first differing op is always a message-gate pre-down whose inputs
match. This wheel differs nowhere:

| L | module outputs compared | differing | logit rows bit-exact |
|---|---|---|---|
| 2 | 1680 | 0 | 2 of 2 |
| 3 | 2520 | 0 | 3 of 3 |
| 4 | 3360 | 0 | 4 of 4 |
| 5 | 4200 | 0 | 5 of 5 |
| 6 | 5040 | 0 | 6 of 6 |
| 7 | 5880 | 0 | 7 of 7 |
| 8 | 6720 | 0 | 8 of 8 |

## Whole-model forward time (Inkling-2-Mini-4bit)

One forward with L new tokens after a 55-token prefill, a fresh cache per
sample. Arms A (`MLX_OMARCHY_INKLING_MG_ROWINV=0`) and B (unset) alternate
ABBA in one process, 8 samples each after a warmup pair; median ms. Command:
`HF_HUB_OFFLINE=1 VK_ICD_FILENAMES=... flock /tmp/m1-gpu.lock python3 forward_rows_ab.py`
(this directory; the run used a copy that differs only in the
`mlx_provenance` import path). Same wheel and provenance line as above,
2026-12-07T21:16:46Z to 21:18:03Z, GPU lock held. hwmon maximum 74.3 C
before and 104.4 C at the end of the run; SoC die 87.2 C 13 s later. Device
reopen in a fresh process afterwards:
`REOPEN_OK mx=0.32.4.dev202612072043+0eb8e3ca4ab val=64.0`.

| L | A ms | B ms | B/A |
|---|---|---|---|
| 1 | 34.04 | 33.87 | 0.995 |
| 2 | 43.26 | 42.92 | 0.992 |
| 3 | 50.14 | 49.36 | 0.985 |
| 4 | 56.75 | 56.24 | 0.991 |
| 6 | 74.14 | 71.03 | 0.958 |
| 8 | 87.90 | 84.83 | 0.965 |

These are first-forward times, not steady decode times. The harness evaluates only
the prefill logits, so the timed forward also runs the prefill's lazy conv-state
gathers, and it runs the KV caches' first 256-slot grow. In a G13C GPU profile of the
same procedure at L = 1 that is 432 of 1632 dispatches. Both arms carry the same extra
work, so the B/A column stands. Steady decode after an evaluated prefill is 23.13 ms
per token (system wheel `0.32.4.dev202612052121+6d50a472c`,
`receipts/2026-12-08-inkling-rel-view`).

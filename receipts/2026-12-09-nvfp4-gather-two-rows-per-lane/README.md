# NVFP4 lanes-8 gather: 2 rows per lane from 6 index rows

Date: 2026-12-09. Machine: 16-inch M1 Max MacBook Pro (G13C), kernel `7.3.0-2-20261110.1-lab-ARCH`
(`linux-aurora 7.3.0.aurora6-1`), one boot (`29d59f27-2815-48b5-b3a6-52fa71241dd3`). Firmware: OS 13.5, system
26.6.2, m1n1 stage 2 `1.0.0b18-g3f0fcc9d`. Vulkan device `Apple M1 Max (G13C C0)`, Borealis, API 1.4.363, on the
system driver `vulkan-aurora 1:26.3.0_devel.20261207.236187.ea19aab59df4-3` (driverInfo `Mesa 26.3.0-devel, Borealis,
derived from Honeykrisp`). Model: `mlx-community/Inkling-2-Mini-4bit`, snapshot
`9c0e2960609ba7cb40daf92c6f7bf8ed56e1dd62`. mlx-lm 0.32.0 with the repository's patch series.

## Change

In `GatherQmmNvfp4L8S8BF16` every lane owns one output row, so each lane loads its x slice once per row. The new
`GatherQmmNvfp4L8S8R2BF16` (`gather_qmm_nvfp4_lanes.comp` with `ROWS_PER_LANE=2`) gives each lane two adjacent rows: a
gate/up pair stays in one lane, one x load per iteration feeds both rows, and a workgroup covers 64 rows instead of
32. Each row keeps the one-row kernel's per-lane order, reduction and stores, so its bits do not change. Both lanes-8
dispatch sites (the direct gather and the fused SwiGLU gather) take it from 6 index rows. Below 6 the one-row kernel
stays. The one-row and lanes-16 builds compile to the same SPIR-V as before.

Inkling-2-Mini decode runs 88 of these gathers per token with 8 index rows each.

## Bits

`probe_gbits.py dump` hashes the output bits of `mx.gather_qmm` (nvfp4) on Inkling-2-Mini shapes (gate_up
2304 x 2304, down 2304 x 1152), k = 1, 2 and 8 experts, with and without a per-expert global scale, on the lanes-8 and
lanes-16 kernels (24 cases), then the Inkling-2-Mini logits of the chat prompt's prefill and 24 greedy decode steps.
Main 6ae77c7 and this change (1035e23) each wrote a dump (`g2-bits-m.json`, `g2-bits-h.json`); `probe_gbits.py
compare` finds 0 of 24 op cases and 0 of 25 logits steps different, and the same tokens (`g2-test.log`).

## Speed

Each build's wheel is in its own venv. `decode_steady.py` (3 prompts, 8 warm tokens, 3 rounds of 64 greedy tokens)
runs as one process per build, in the order main, head, head, main. Median ms/token per process:

| Build | chat | code | eng |
|---|---|---|---|
| main 6ae77c7 | 19.943 / 19.921 | 19.946 / 19.937 | 19.946 / 19.946 |
| 1035e23 | 19.365 / 19.366 | 19.339 / 19.364 | 19.361 / 19.393 |

Every pairing of a head process with a main process gives 0.970-0.972 of the main time per token.
`check_digests.py --across` passes on the four logs: every process emitted the same tokens for each prompt. Both
builds dispatch 1142 kernels per token in 1 submission; the 88 gathers change kernel id, nothing else does.

## Experiment

The experiment wheel 4bc7a92 had three variants behind `MLX_OMARCHY_GATHER_NVFP4_RPL`: 2 rows per lane with 8
subgroups (`2s8`, the shipped kernel), 2 rows with 4 subgroups (`2s4`), and 4 rows with 4 subgroups (`4s4`).

Decode in one process, 5 rounds, arms rotating (`gr-decode.log`), median ms/token and ratio to the default:

| Arm | chat | code | eng |
|---|---|---|---|
| default | 19.920 | 19.915 | 19.931 |
| 2s8 | 19.282 (0.9680) | 19.329 (0.9706) | 19.263 (0.9665) |
| 2s4 | 19.618 (0.9849) | 19.632 (0.9858) | 19.663 (0.9865) |
| 4s4 | 19.761 (0.9920) | 19.769 (0.9927) | 19.779 (0.9924) |

Every arm gave the same tokens, and `probe_flag.py` found 0 differing logits over the prefill and 24 decode steps
for each variant (`gr-test.log`).

Chains of 64 dependent gathers (`gqmm_arms.py`, `gr2-test.log`), microseconds per gather and ratio to the
one-row kernel. Output bits were the same in every arm. At 16 index rows the Group4 route runs, so no arm changes it.

| index rows | gate_up 2s8 | gate_up 2s4 | down 2s8 | down 2s4 |
|---|---|---|---|---|
| 1 | 26.5 (1.0836) | 26.9 (1.0995) | 19.9 (1.0467) | 19.6 (1.0312) |
| 2 | 35.6 (0.9994) | 31.6 (0.8878) | 23.8 (0.9594) | 22.5 (0.9099) |
| 3 | 43.5 (0.9958) | 40.5 (0.9261) | 27.9 (0.9645) | 26.4 (0.9118) |
| 4 | 55.2 (1.0292) | 49.4 (0.9197) | 34.9 (0.9916) | 30.8 (0.8736) |
| 6 | 67.3 (0.8874) | 67.7 (0.8926) | 41.5 (0.8452) | 42.7 (0.8693) |
| 8 | 84.7 (0.9025) | 88.6 (0.9449) | 49.6 (0.8873) | 51.0 (0.9125) |
| 12 | 124.5 (0.9332) | 121.6 (0.9116) | 67.6 (0.8890) | 66.9 (0.8795) |

The shipped rule takes 2s8 from 6 index rows, where it wins at both shapes. `gr-test.sh` ran `gqmm_arms.py` before
its `GQMM_KS` variable existed; with the variable unset the script is the same run (k = 1 and 8).

## Timing and thermal procedure

- The run is one guard row that holds the host GPU lock, so no other guard row ran GPU work during it.
- Each process loads the model, discards the first 8 decode intervals of every generation, and reports the median
  interval over 3 rounds of 64 tokens per prompt. The builds run as separate processes in the order main, head,
  head, main.
- The SoC die temperature (SMC `SoC Die Temperature`, the hottest SMC sensor at every reading) before and after each
  process: main 74.6 -> 88.4 C, head 88.4 -> 93.8 C, head 93.8 -> 98.0 C, main 98.0 -> 96.1 C. The last main process,
  which started hottest, ran as fast as the first, so the timings show no thermal slowdown.
- The load average read 2 to 3 during the run.

## Device reopen

After the run, `vulkaninfo --summary` in a new process opened the device again: exit 0, `deviceName = Apple M1 Max
(G13C C0)` (`g2-test.log`, `g2-reopen.log`). Every test, probe and decode process also opened and closed the device
and exited 0.

## Tests

At 1035e23 on the 16-inch M1 Max (`g2-test.log`):

- `omarchy_matmul_family_tests -tc='gather*'`: 32 cases, 112607 assertions pass (`g2-doctest.log`). The nvfp4 decode
  case runs 8 index rows, so it checks the new kernel against the scalar kernel and a host reference, and checks that
  the dispatch picks it.
- `pytest tests/test_gather_fp_swiglu.py tests/test_gather_nvfp4_lanes_default.py`: 9 passed, including the
  lanes-8 fused SwiGLU gather (top-k 8) at 0 ULP against the unfused path (`g2-pytest.log`).

The test helpers that name the kernel a decode-band gather dispatches (`expected_fp4_word_kernel`) and the Group4
default guard still listed nvfp4 lanes-8 on G17C, which takes the W2 path since the 2026-12-08 M5 Max A/B, and missed
G13D. They now follow the direct site: nvfp4 lanes-8 on G13C and G13D (the new kernel from 6 index rows), mxfp4
lanes-16 on G17C, G13C, G13D and G13G, the W2 R2S8 build for aligned nvfp4 on the other fast parts, and W2 R4S8 on
G17C and G13G; the Group4 nvfp4 default is lanes-8 on G13G, G13C and G13D. Test binary at 78b8fa7
(`g4-test.log`):

- On the M1 Max's own admissions: 32 cases, 112607 assertions pass.
- With `MLX_OMARCHY_CAPS_SIM=m5-g17c` (the M5 Max device name and capabilities on this GPU): every decode and
  Group4 case passes. The 9 failures are tile-route cases built on 16x16x16 cooperative matrices, which this GPU
  does not have: 8 fail on evaluation and 1 on its cooperative-matrix kernel choice (`g4-doctest-m5-g17c.log`).
  None of them uses the expectations this change edits. Without the tile cases: 19 cases, 112444 assertions pass
  (`g4-doctest-m5-notile.log`).

## Files

- `g2-build.sh`, `g2-build.log`: the head wheel, its venv and the test binary; the main side is the main 6ae77c7
  wheel from an earlier row. `g2-test.sh`, `g2-test.log`, `g2-[1-4]-*.log`, `g2-doctest.log`, `g2-pytest.log`,
  `g2-bits-*.json`, `g2-reopen.log`: identity, tests, bits, speed, temperatures and the device reopen.
- `g4-build.sh`, `g4-build.log`, `g4-test.sh`, `g4-test.log`, `g4-doctest-m5-*.log`: the test binary at 78b8fa7 on
  the M1 Max's own admissions and under the M5 Max simulation.
- `gr-build.sh`, `gr-build.log`, `gr-test.sh`, `gr-test.log`, `gr-decode.log`, `gr2-test.sh`, `gr2-test.log`,
  `gqmm_arms.py`, `probe_flag.py`: the experiment wheel's chains, sweep, bits and A/B.
- `probe_gbits.py`, `decode_steady.py`, `check_digests.py`. The runners read the work directory from `WORK`; the
  logs show it as `<work>`.

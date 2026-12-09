# NVFP4 lanes gather: the next weight and scale words load before the current math

Date: 2026-12-09. Machine: 16-inch M1 Max MacBook Pro (G13C), kernel `7.3.0-2-20261110.1-lab-ARCH`
(`linux-aurora 7.3.0.aurora6-1`), one boot (`29d59f27-2815-48b5-b3a6-52fa71241dd3`). Firmware: OS 13.5, system
26.6.2, m1n1 stage 2 `1.0.0b18-g3f0fcc9d`. Vulkan device `Apple M1 Max (G13C C0)`, Borealis, API 1.4.363, on the
system driver `vulkan-aurora 1:26.3.0_devel.20261207.236187.ea19aab59df4-3` (driverInfo `Mesa 26.3.0-devel,
Borealis, derived from Honeykrisp`). Model: `mlx-community/Inkling-2-Mini-4bit`, snapshot
`9c0e2960609ba7cb40daf92c6f7bf8ed56e1dd62`. mlx-lm 0.32.0 with the repository's patch series.

## Change

`GatherQmmNvfp4L8S8BF16` and `GatherQmmNvfp4L16S8BF16` (`gather_qmm_nvfp4_lanes.comp`) run one loop iteration per
16 weight codes of a row. Each iteration loaded its weight and scale words and used them at once, so every
iteration waited on memory. Now the loop loads the next iteration's words before the current iteration's math;
the last iteration reloads its own words. The math and its order do not change. On G13C the expert gathers of
Inkling-2-Mini decode take this kernel by default (88 dispatches per token); other parts take it only when
`MLX_OMARCHY_GATHER_NVFP4_LANES` selects it.

## Bits

`probe_gbits.py dump` hashes the output bits of `mx.gather_qmm` (nvfp4) on Inkling-2-Mini shapes (gate_up
2304 x 2304, down 2304 x 1152), k = 1, 2 and 8 experts, with and without a per-expert global scale, on the lanes-8
and lanes-16 kernels (24 cases), then the Inkling-2-Mini logits of the chat prompt's prefill and 24 greedy decode
steps. Main 740cc11 and this change (a558b8d) each wrote a dump (`pd-bits-m.json`, `pd-bits-h.json`);
`probe_gbits.py compare` finds 0 of 24 op cases and 0 of 25 logits steps different, and the same tokens
(`pd-test.log`).

## Speed

Each build's wheel is in its own new venv. `decode_steady.py` (3 prompts, 8 warm tokens, 3 rounds of 64 greedy
tokens) runs as one process per build, in the order main, head, head, main. Median ms/token per process:

| Build | chat | code | eng |
|---|---|---|---|
| main 740cc11 | 20.350 / 20.294 | 20.350 / 20.310 | 20.359 / 20.321 |
| a558b8d | 20.235 / 20.238 | 20.232 / 20.237 | 20.273 / 20.246 |

Every pairing of a head process with a main process gives 0.994-0.998 of the main time per token; the medians of
the six rounds per build give 0.9949 (chat), 0.9953 (code) and 0.9957 (eng). `check_digests.py --across` passes on
the four logs: every process emitted the same tokens for each prompt. Both builds dispatch the same kernels, 1142
per token in 1 submission.

An earlier A/B inside one experiment wheel (cdb585e, an environment variable selected the new loop; 5 rounds,
rotating arms) gave 0.9926 (chat), 0.9921 (code) and 0.9925 (eng) with identical tokens and identical logits bits
(`pf-test.log`, `pf-decode.log`). Its chains of 64 dependent gathers (`gqmm_ab.py`, wall clock, same bits in both
arms) took 0.959 (gate_up) and 0.968 (down) of the old time per gather at k = 1, and 0.992 and 1.003 at k = 8: the
new loop helps most where few workgroups run.

## Timing and thermal procedure

- The run is one guard row that holds the host GPU lock, so no other guard row ran GPU work during it.
- Each process loads the model, discards the first 8 decode intervals of every generation, and reports the median
  interval over 3 rounds of 64 tokens per prompt. The builds run as separate processes in the order main, head,
  head, main.
- The SoC die temperature (SMC `SoC Die Temperature`, the hottest SMC sensor at every reading) before and after each
  process: main 75.8 -> 89.6 C, head 89.6 -> 94.6 C, head 94.6 -> 98.7 C, main 98.7 -> 95.5 C. The last main
  process, which started hottest, ran 0.19-0.28% faster than the first, so the timings show no thermal slowdown.
- The load average read 9 to 11 during the run. It came from processes in uninterruptible sleep on an unresponsive
  NFS mount (a `find`, two `ls` and a `df`, none of them this run's), with no CPU use; both builds ran under it.

## Device reopen

After the run, `vulkaninfo --summary` in a new process opened the device again: exit 0, `deviceName = Apple M1 Max
(G13C C0)` (`pd-test.log`, `pd-reopen.log`). Every test, probe and decode process also opened and closed the device
and exited 0.

## Tests

At a558b8d on the 16-inch M1 Max (`pd-test.log`):

- `omarchy_matmul_family_tests`, the cases `gather_qmm nvfp4 and mxfp8 decode: the subgroup kernel matches the
  scalar kernel and a host reference` and `gather_qmm fp4 Group4 lanes kernels match a host reference in the 16-128
  index band`: 2 cases, 1206 assertions pass (`pd-doctest.log`).
- `pytest tests/test_gather_fp_swiglu.py tests/test_gather_nvfp4_lanes_default.py`: 9 passed, including the
  lanes-8 and lanes-16 fused SwiGLU gathers at 0 ULP against the unfused path (`pd-pytest.log`).

## Files

- `pd-build.sh`, `pd-build.log`: the two wheels, the venvs and the test binary. `pd-test.sh`, `pd-test.log`,
  `pd-[1-4]-*.log`, `pd-doctest.log`, `pd-pytest.log`, `pd-bits-*.json`, `pd-reopen.log`: identity, tests, bits,
  speed, temperatures and the device reopen.
- `pf-build.sh`, `pf-build.log`, `pf-test.sh`, `pf-test.log`, `pf-decode.log`, `gqmm_ab.py`, `probe_flag.py`: the
  experiment wheel's chains, bits and A/B.
- `probe_gbits.py`, `decode_steady.py`, `check_digests.py`. The runners read the work directory from `WORK`; the
  logs show it as `<work>`.

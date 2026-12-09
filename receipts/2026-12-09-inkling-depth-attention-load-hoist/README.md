# Depth attention vec4 kernels: every load of an iteration before its first use

Date: 2026-12-09. Machine: 16-inch M1 Max MacBook Pro (G13C), kernel `7.3.0-2-20261110.1-lab-ARCH`
(`linux-aurora 7.3.0.aurora6-1`), one boot (`29d59f27-2815-48b5-b3a6-52fa71241dd3`). Firmware: OS 13.5, system
26.6.2, m1n1 stage 2 `1.0.0b18-g3f0fcc9d`. Vulkan device `Apple M1 Max (G13C C0)`, Borealis, API 1.4.363, on the
system driver `vulkan-aurora 1:26.3.0_devel.20261207.236187.ea19aab59df4-3` (driverInfo `Mesa 26.3.0-devel,
Borealis, derived from Honeykrisp`). Model: `mlx-community/Inkling-2-Mini-4bit`, snapshot
`9c0e2960609ba7cb40daf92c6f7bf8ed56e1dd62`. mlx-lm 0.32.0 with the repository's patch series.

## Change

`DepthAttentionVec4Sg32F32` (72 dispatches per Inkling-2-Mini decode token) and `DepthAttentionNormVec4Sg32BF16`
(48 per token) take 4 depth states per loop iteration. Each lane loaded a vec4 inside `if (a0)`, `if (a1)` and
`if (a2)` (lane in range), so the loads of one iteration waited behind those branches. Now each lane clamps its
vec4 index to the last one in range, issues all loads of the iteration first, and drops the values it does not
own. The arithmetic and its order do not change. The norm kernel keeps its norm-weight loads after the RMS
reduction: an experiment that issued them before it changed the output by 1 ulp in 88 of 432 cases.

## Bits

`probe_bits.py dump` hashes the output bits of `fast::depth_attention` and `fast::depth_attention_norm` over 432
cases (N in {1, 5, 33}, Q in {1, 3, 4}, K in 1..12, norm weights (D,) bf16, (Q, D) bf16 and (D,) f32, D = 2304,
fixed seed), then the Inkling-2-Mini logits of the chat prompt's prefill and 24 greedy decode steps. Main 3accd06
and this change (4035d3d) each wrote a dump (`dhd-bits-m.json`, `dhd-bits-h.json`); `probe_bits.py compare` finds
0 of 432 op cases and 0 of 25 logits steps different, and the same tokens (`dhd-test.log`).

## Speed

Each build's wheel is in its own new venv. `decode_steady.py` (3 prompts, 8 warm tokens, 3 rounds of 64 greedy
tokens) runs as one process per build, in the order main, head, head, main. Two runs, median ms/token per process:

| Run | Build | chat | code | eng |
|---|---|---|---|---|
| 1 (`dhd-test.sh`) | main 3accd06 | 20.691 / 20.729 | 20.682 / 20.695 | 20.693 / 20.767 |
| 1 | 4035d3d | 20.463 / 20.440 | 20.463 / 20.423 | 20.476 / 20.457 |
| 2 (`dhd-ab2.sh`) | main 3accd06 | 20.723 / 20.698 | 20.743 / 20.714 | 20.754 / 20.718 |
| 2 | 4035d3d | 20.437 / 20.447 | 20.453 / 20.484 | 20.444 / 20.455 |

Every pairing of a head process with a main process of the same run gives 0.985-0.990 of the main time per token
(run 1: 0.9851-0.9895, run 2: 0.9851-0.9889). In each run, `check_digests.py --across` passes on the four logs:
every process emitted the same tokens for each prompt. Both builds dispatch the same kernels, 1142 per token in 3
submissions (these wheels predate the 160000 MoE decode budget of #2001).

An earlier A/B inside one experiment wheel (fddf786, an environment variable selected the hoisted body; 5 rounds,
rotating arms) gave 0.9871, 0.9860 and 0.9874 with identical tokens (`dh-test3.log`, `dh3-decode.log`); its probe
(`probe_hoist2.py`) found 0 of 432 op cases and 0 of 25 logits steps different. That run used `decode_steady.py`
d983e7ba; the committed copy differs only in a 300 s bound on the trace child.

## Timing and thermal procedure

- Each run is one guard row that holds the host GPU lock, so no other guard row ran GPU work during it.
- Each process loads the model, discards the first 8 decode intervals of every generation, and reports the median
  interval over 3 rounds of 64 tokens per prompt. The A/B arms are separate processes in the order main, head,
  head, main, so the two builds see the same mean position in the run.
- Run 2 read the SoC die temperature (SMC `SoC Die Temperature`, the hottest SMC sensor at every reading) before
  and after each process: main 69.2 -> 84.3 C, head 84.3 -> 89.6 C, head 89.6 -> 93.5 C, main 93.5 -> 95.9 C. The
  last main process, at the highest temperatures, ran 0.12-0.17% faster than the first, so the timings show no
  thermal slowdown over that range.

## Device reopen

After run 2, `vulkaninfo --summary` in a new process opened the device again: exit 0, `deviceName = Apple M1 Max
(G13C C0)` (`dhd-ab2.log`, `dhd2-reopen.log`). Every decode, probe and test process in both runs also opened and
closed the device and exited 0.

## Tests

`omarchy_sdpa_split_tests` built at 4035d3d passes on the 16-inch M1 Max: 37 cases, 379370 assertions
(`dhd-sdpa.log`). It holds the depth attention cases: the fused shaders against the fallback (eight shapes, K from
1 to 31, D from 128 to 2304) and the q-major grid against the (N, Q) grid byte for byte (four shapes up to N = 33,
Q = 8 and D = 3072, with and without the norm).

## Files

- `dhd-build.sh`, `dhd-build.log`: the two wheels and the test binary. `dhd-test.sh`, `dhd-test.log`,
  `dhd-[1-4]-*.log`, `dhd-sdpa.log`, `dhd-bits-*.json`: tests, bits and run 1.
- `dhd-ab2.sh`, `dhd-ab2.log`, `dhd2-[1-4]-*.log`, `dhd2-reopen.log`: firmware and device identity, run 2 with
  temperatures, and the device reopen.
- `dh-test3.sh`, `dh-test3.log`, `dh3-decode.log`, `probe_hoist2.py`: the experiment wheel's probe and A/B.
- `probe_bits.py`, `decode_steady.py`, `check_digests.py`. The runners read the work directory from `WORK`; the
  logs show it as `<work>`.

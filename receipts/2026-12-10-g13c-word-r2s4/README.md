# G13C takes Word R2S4W2 decode GEMVs and the R2S32W2 vocabulary head

Date: 2026-12-10. Machine: 16-inch M1 Max MacBook Pro (G13C), kernel `7.3.0-2-20261110.1-lab-ARCH`
(`linux-aurora 7.3.0.aurora6-1`), one boot (`29d59f27-2815-48b5-b3a6-52fa71241dd3`), firmware OS 13.5, system
firmware 26.6.2, m1n1 1.0.0b18-g3f0fcc9d. Vulkan driver: `vulkan-aurora 1:26.3.0_devel.20261207.236187.ea19aab59df4-3`
(Borealis, API 1.4.363). Models: `mlx-community/Inkling-2-Mini-4bit` and `mlx-community/Qwen3-4B-Instruct-2507-4bit`.

## Change

G13C now takes the 128-thread Word R2S4W2 decode GEMV for single-output projections with N >= 2048, as G13G, G14C,
G16G and G16S do. R2S4W2 alone would also take Inkling-2-Mini's non-greedy vocabulary head (N 201024) as 25128
workgroups and split each decode token into two submissions. Both lm_head sites (`QuantizedMatmul` and
`GreedyQuantizedArgmax`) therefore make the same picks, and G13C takes R2S32W2 there: 3141 workgroups and one
submission per token.

## Builds

| Side | Commit | Wheel |
|---|---|---|
| main | 07508f38 | `mlx_omarchy-0.32.4.dev202612100034+07508f3` (`fc7e925f18d86536`) |
| change | 1337b7d0 (07508f38 + the change) | `mlx_omarchy-0.32.4.dev202612100047+1337b7d` (`bd45ebebe94b934e`) |

The capability-simulation and geometry tests ran at d7590af6 (378d1940 + the same change) and at main 378d1940. The PR
head adds and removes the same library code lines as 1337b7d0 adds to 07508f38.

## Results

Decode timing (`r4c-test.sh`, `r4d.log`, `r4c-i-*.log`, `r4c-q-*.log`): one process per run, three prompts, 8 warm-up
tokens and then 3 rounds of 64 tokens per prompt. Before each process the run waits up to 240 s for the SoC die to cool
to 80 C. Inkling-2-Mini ran 8 processes (main, change, change, main, main, change, change, main), Qwen3-4B ran 4 (main,
change, change, main). Medians in ms per token:

| Model | Prompt | main | change | change / main |
|---|---|---|---|---|
| Inkling-2-Mini-4bit | chat | 19.348 | 19.011 | 0.9826 |
| Inkling-2-Mini-4bit | code | 19.346 | 19.015 | 0.9829 |
| Inkling-2-Mini-4bit | eng | 19.367 | 19.027 | 0.9825 |
| Qwen3-4B-Instruct-2507-4bit | chat | 10.003 | 10.015 | 1.0012 |
| Qwen3-4B-Instruct-2507-4bit | code | 10.005 | 10.004 | 0.9999 |
| Qwen3-4B-Instruct-2507-4bit | eng | 10.012 | 10.011 | 1.0000 |

Every Inkling-2-Mini process of the change ran faster than every process of main. Each prompt produced one token
digest across all processes of both sides. The trace processes count 1142.0 dispatches and 1.00 submissions per
Inkling-2-Mini decode token and 185.0 and 1.00 for Qwen3-4B on both sides (`r4c-trace-*.log`). The Vulkan device
reopened after the run (`r4c-reopen.log`).

Bits and kernels (`r4b-test.sh`, `r4b-test.log`):

- `probe_gbits.py`: 0 of 24 op cases and 0 of 25 logits steps (prefill and 24 decode steps) differ, and the greedy
  tokens are equal (`r4b-bits-m.json`, `r4b-bits-h.json`).
- `grid_census.py` runs `decode_steady.py`'s trace child, which takes the logits and then `mx.argmax`, so the
  vocabulary head runs as a plain `QuantizedMatmul`. Inkling-2-Mini GEMVs per decode token: main runs 28 x 410 and
  20 x 538 workgroups on R2S8W2, 48 x 144 on R2S8W2Fast, and the vocabulary head as 12564 R2S8W2 workgroups. The
  change runs 28 x 819, 20 x 1075 and 48 x 288 on R2S4W2 and the vocabulary head as 3141 R2S32W2 workgroups. The 56
  and 16 GEMVs with N < 2048 stay on R2S8W2.
- `r4b-test.sh` also started a decode timing. Its first process ran beside 7 compiler processes, and its trace child
  stopped at model load with `VK_ERROR_OUT_OF_DEVICE_MEMORY` (`r4b-i-1-m.log`), so `r4c-test.sh` took the timing.

Environment screen before the change (`ev-test.sh`, `ev-test.log`, one main wheel): with `MLX_OMARCHY_WORD_R2S4=1`
alone the trace process ran 2.00 submissions per decode token; with `MLX_OMARCHY_LM_R2S32=1` added it ran 1.00, and
decode took 18.988 to 19.093 ms per token against 19.357 to 19.400 for the default. `dq-test.sh` ran the same pair
on Qwen3-4B (`dq-test.log`).

Tests: `r4-geom.sh` ran the d7590af6 test binaries (`r4-geom.log`, `r4g-*.log`) and `r4m-val.sh` the main 378d1940
binaries that `r4m-build.sh` built (`r4m-val.log`, `r4m-geom.log`, `r4m-capsim-*.log`).

- `omarchy_qmm_geometry_tests` fails one case at the change, at the change with main's picks forced by environment,
  and at main: `2x16kcont k768 differed from 2x4 where strided/fallback must match (diffs=10 max_ulp=19)`
  (`r4g-geom-head.log`, `r4g-geom-mainpicks.log`, `r4m-geom.log`).
- `omarchy_capability_sim_tests`, 19 profiles: main and the change fail the same cases on m5-g17c (the cmat16 and
  the two q4 g64 prefill routes), m6-g18g and min-storage-buffer-range (the capability report), no-16bit-storage
  (the two Apple norm width cases) and nvidia-c16-coopmat (bf16 q4 g64 prefill). Every other failure is the case
  `split-p2 dynamic fold matches the composed route per profile`, with 1 or 2 differing elements: main fails it on 5
  profiles and the change on 7, 2 of them on both sides. That case draws q, k and v from MLX's default key sequence,
  which `mlx/random.h` seeds from the wall clock, so each run tests new inputs.

## Helpers

`decode_steady.py` (the revision `r4d.log` ran; earlier logs print the hash of the revision they ran) and
`grid_census.py` are here. `probe_flag.py` (`cb8c291a`) and `check_digests.py` are the copies in
`receipts/2026-12-09-nvfp4-gather-two-rows-per-lane/`; `mlx_provenance.py` is `scripts/mlx_provenance.py`.
`r4b-test.sh` ran `probe_gbits.py` `71971e93`, the copy in that directory. A replay takes
`receipts/2026-12-10-inkling-moe-combine-conv-res-fold/probe_gbits.py`, which records each dump's build and refuses to
compare two dumps of one `libmlx.so`. `r4b-test.sh` and `ev-test.sh` stop with exit 1 when a dump, probe or compare
fails; the recorded runs logged exit 0 for each.

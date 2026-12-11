# R82 M6 (G18G) roofline receipt, 2026-12-11

One command: `bash ~/src/omarchy-mlx/tools/q4-bw-bench/run-roof-g18g.sh` on m6 —
takes `/tmp/m6-gpu.lock` itself, pins the stock asahi ICD, guards `Apple M6` +
`subgroupSize=32`, builds `bench.cpp`, runs roof passes A and B. Port of
`run-roof-m1.sh` (commit df318594b, branch w7Z/r82-roof-g18g).

## Measured 2026-12-11T19:43Z (host m6, kernel 7.3.0-m6-union+, Mesa 26.3.0-devel Borealis)

| arm | pass A med GB/s | pass A min GB/s | pass B med GB/s | pass B min GB/s |
|---|---|---|---|---|
| peak copy (512 MB) | 67.86 | 94.80 | 87.32 | 106.65 |
| peak read (256 MB) | 76.71 | 82.07 | 79.50 | 85.39 |
| pattern sweep top | pat_w2_r8 41.59 | — | pat_w2_r8 42.37 | — |
| pattern sweep floor | 35.44 | — | 35.76 | — |

Wall-clock medians (same arms, enqueue-to-complete): copy 41.9/71.5 GB/s,
read 55.3/52.9 GB/s — wall numbers carry submit overhead by design.

## Kernel arm status

`kernel_arm=blocked` on both passes: `vkCreateComputePipelines` returns
VK_ERROR_UNKNOWN for the ~103 KB SPIR-V qmm kernel on this experimental
G18G Mesa path (`MESA: error: hk: vkCreateComputePipelines refused pipeline`,
stock and coop ICDs, subgroup and tree defines). Same refusal as the first
recorded run 2026-11-29 and the 2026-12-09 session — the driver has not yet
grown the kernel path. The script records roof arms as measured and the
kernel arm status per pass; when the driver accepts the pipeline the same
command upgrades itself (q4wall lines appear).

## Provenance

- Frozen base `qmm_vec_base.comp` differs from production
  `overlay/mlx/backend/omarchy/shaders/qmm_vec.comp` at this head (production
  moved after the last freeze) — recorded as drift, the roofline anchors the
  frozen M1-window kernel. Shader sha256s in the session log.
- Session log + NDJSON: `tools/q4-bw-bench/out/roof-session-20261211T194314Z.txt`,
  `roof-a-20261211T194314Z.ndjson`, `roof-b-20261211T194314Z.ndjson`.
- Prior sessions: 2026-11-29 (4 runs), 2026-12-09 — same kernel-arm block.

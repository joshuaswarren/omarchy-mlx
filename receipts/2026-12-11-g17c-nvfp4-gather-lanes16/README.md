# G17C NVFP4 gather-QMM decode: lanes-16 default at the direct site

Date: 2026-12-11. Machine: M5 Max (G17C B1), Borealis Mesa driver, Omarchy Linux.
Model: `mlx-community/Inkling-2-Mini-4bit`, snapshot
`9c0e2960609ba7cb40daf92c6f7bf8ed56e1dd62`. mlx-lm 0.32.0 with the
repository's patch series, `MLX_DISABLE_COMPILE=1`, greedy decode
(temp 0), 128 tokens per leg, `flock /tmp/m5-gpu.lock`.

## Question

`GatherQmmNvfp4W2R4S8BF16` is the largest single decode kernel on G17C
(~4.64 ms/token, ~25% of decode busy, ~90 dispatches/token at ~51.5 us
each). At n=2304/k=2304 and n=2304/k=1152 with index_count=8 (top-8 of
128 routed experts, expert intermediate 1152) each dispatch reads ~3.3
MB of nvfp4 weights in ~51.5 us — ~64 GB/s, roughly a tenth of the
part's DRAM bandwidth, so the kernel is latency-bound, not bandwidth-
bound. Three alternate kernels already exist behind `fp4_lanes_mode` /
`MLX_OMARCHY_GATHER_FP4_R2`; the 2026-12-08 G17C sweep had pinned the W2
path, but that predated the `moe_decode_budget=60000` calibration
(receipts/2026-12-11-g17c-moe-decode-budget-60000) and used different
shapes. Which kernel wins now?

## Change

`fp4_lanes_mode` defaults to 16 on Apple G17C at the direct gather-QMM
site only (was 32 = W2), so decode gathers dispatch
`GatherQmmNvfp4L16S8BF16` (16 lanes/row) instead of
`GatherQmmNvfp4W2R4S8BF16` (32 cols/WG, word-per-lane). The Group4 site
(`fp4_g4_lanes_mode`, index_count 16..128) is pinned at 32 on G17C when
`MLX_OMARCHY_GATHER_NVFP4_LANES` is unset, so index_count>=16 batches
keep `GatherQmmNvfp4W2Group4BF16` while an env-forced lanes mode still
reaches the site for A/B runs; the fused-SwiGLU and combine sites keep
G17C on the W2 path — none of those shapes were re-measured. `MLX_OMARCHY_GATHER_NVFP4_LANES=8/16/0/32`
still overrides every site, and `MLX_OMARCHY_GATHER_NVFP4_GROUP4_LANES`
still steers Group4 independently.

## Results

Wheel: `mlx_omarchy 0.32.4.dev202612110308+411fdc351`
(provenance `verified: match`; same wheel every arm —
`MLX_OMARCHY_GATHER_NVFP4_LANES` / `MLX_OMARCHY_GATHER_FP4_R2` are
process settings, so each arm is its own process).

Prompt: "What is the capital of France?" (22 prompt tokens), 128
greedy tokens.

| Arm | decode tok/s | ids_sha256_16 |
|---|---|---|
| W2 default | 84.45, 84.37, 83.31, 84.47, 84.44 | acd8e11094e21822 |
| lanes-8 | 84.36 | acd8e11094e21822 |
| lanes-16 | 86.67, 86.66, 85.66 | acd8e11094e21822 |
| W2R2 | 83.80 | acd8e11094e21822 |

Leg order: a kernel sweep (lanes-8 -> lanes-16 -> W2R2) then the ABBA
pairs (A1 default -> B1 lanes-16 -> A2 default -> B2 lanes-16); the
third default leg (83.31) ran inside an unrelated arm earlier on the
same wheel and prompt. Every lanes-16 leg (86.67 / 86.66 / 85.66)
exceeds every default leg (84.47 / 84.45 / 84.44 / 84.37 / 83.31) and
every lanes-8 / W2R2 leg, so the ranking does not depend on ordering
or thermal drift within the run.

Median lanes-16: 86.66 vs 84.45 W2 — **+2.6% on medians, +2.5% on
means** (86.33 vs 84.21) — and every arm emitted the identical 128
token ids (`ids_sha256_16=acd8e11094e21822`).
The win is consistent with the kernel shape: 16 lanes per row doubles
the rows in flight per subgroup and halves the per-row tail latency on
a latency-bound kernel, while the 32-lane W2 fetch was never bandwidth-
limited at ~10% of peak.

## Tests

`tests/test_gather_nvfp4_lanes_default.py` pins the per-part defaults
at all three `fp4_lanes_mode` sites: the direct site must name G17C
(lanes-16), the fused-SwiGLU and combine sites must not, every site
keeps G13C, and `MLX_OMARCHY_GATHER_NVFP4_LANES` must remain within 500
chars of each site (env override intact).

## Files

- `overlay/mlx/backend/omarchy/primitives.cpp`: G17C -> 16 at the
  direct `fp4_lanes_mode` site; G17C pinned to 32 at
  `fp4_g4_lanes_mode`; updated comments.
- `tests/test_gather_nvfp4_lanes_default.py`: per-site pins.
- Harness: `~/scratch/w7x-abba/scripts/bench_decode.py` on the bench
  host (provenance-stamped, `--wheel` asserts the loaded libmlx.so
  hash against the claimed wheel).

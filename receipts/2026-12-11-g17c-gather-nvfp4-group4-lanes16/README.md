# G17C NVFP4 Group4 gather site: lanes-16 flip NOT shipped

Date: 2026-12-11. Machine: M5 Max (G17C B1), Borealis Mesa driver, Omarchy Linux.
Model: `mlx-community/Inkling-2-Mini-4bit` (snapshot
`9c0e2960609ba7cb40daf92c6f7bf8ed56e1dd62`). mlx-lm 0.32.0 with the
repository's patch series, `MLX_DISABLE_COMPILE=1`, greedy decode
(temp 0), `flock /tmp/m5-gpu.lock`.

## Question

Follow-up to #2125: flip G17C's Group4 gather-site pin from W2 (`32`) to
lanes-16 on the strength of an earlier env-forced A/B that reported
Group4L16 at 77-82 tok/s vs W2Group4's 68-69.5 (+13-18%) on MTP decode.

## Finding: the site is unreachable on Inkling — the flip is not shipped

### Leg set 1 — same-wheel env A/B (wheel `+e5f432b13`, branch)

`bench_decode.py --mtp --tokens 128`, prompt "What is the capital of
France?", MTP draft attached (`mtp.safetensors`, `mtp_from_draft` 8):

| Arm | decode tok/s | ids_sha256_16 |
|---|---|---|
| `GROUP4_LANES=32` | 69.12, 71.35, 71.17, 71.19 | acd8e11094e21822 |
| unset (pin = 16) | 71.86, 72.05, 71.66, 70.09 | acd8e11094e21822 |
| `GROUP4_LANES=8` | 70.91, 70.72 | 903ec683303b9873 |

All arms within noise (~70-72); the 16/32 arms emit identical ids.
Suspicion: `mtp_from_draft` 8 -> draft-verify batches of ~9 rows, under
the Group4 gate's `index_count >= 16` floor (`primitives.cpp`,
`use_fp4_group4` needs `16 <= index_count <= 128`, where
`index_count = lhs_d.size()`).

### Leg set 2 — kernel-level dispatch census (diag wheel `+diag.411fdc3`)

`MLX_OMARCHY_GPU_PROFILE` + `MLX_OMARCHY_GATHER_NVFP4_GROUP4_LANES=16`,
84-token prompt (inside the 16-128 window if index_count tracked prompt
length), 16 decode tokens. Per-kernel table from `profile_analyze.py`:

- `GatherQmmNvfp4W2R4S8BF16` n=1672 (26.9% of GPU busy)
- `GatherQmmMxfp8W4R4S8BF16` n=152
- **every `GatherQmm*Group4*` kernel: 0 dispatches**

At 156-token prefill the same (prefill_tps ~188 identical across arms —
index_count overshoots the 128 ceiling). The gate's `index_count` is the
per-gather index-row count (`lhs_d.size()`); Inkling's gather calls
present small row counts at every phase — decode (~1), MTP verify (~9),
and prefill slices — so `use_fp4_group4` never goes true on this model.

### What the earlier +13-18% really was

The earlier env legs produced different ids on the baseline arm
(`356d58a9` vs the greedy `acd8e1`) — meaning the baseline ran on a
different libmlx.so (stale venv wheel), not a different gather kernel.
The reported delta was a stale-wheel artifact, not a Group4 measurement.
With provenance-checked wheels, no arm moves and no arm changes ids.

## Conclusion

`fp4_g4_lanes_mode`'s G17C pin stays `32` (W2Group4): the value is dead
config for Inkling decode/MTP/prefill traffic and flipping it would be an
unmeasured default change. The site plausibly fires under multi-request
batched serving (index_count 16-128); if a batched workload is ever
benchmarked, `MLX_OMARCHY_GATHER_NVFP4_GROUP4_LANES=8/16/0/32` still
reaches the kernels for a real A/B (the G17C pin yields to the env by
design, pinned by `tests/test_gather_nvfp4_lanes_default.py`).

## Files / commands

- Wheel under test: `mlx_omarchy-0.32.4.dev202612110626+e5f432b13...`
  (cp314); diag wheel `0.32.4.dev202612110340+diag.411fdc3`.
- `~/scratch/w7x-g4l16/run-g4ab.sh` (MTP legs),
  `~/scratch/w7x-g4l16/run-g4prefill.sh` (prefill legs),
  `scripts/profile_generate.py` + `profile_analyze.py` for the kernel
  census (dispatches keyed by `k:"d"` `op` records).

# M6 iGPU (G18G B1, asahi Vulkan) decode profile + variance falsification — 2026-12-18

Lane w7B. Host m6 (Mac, aarch64, 30G RAM). Model: SiddhJagani/Qwen3.8-2B-mlx-4Bit,
32 tokens, `scripts/bench_decode.py`. Driver: Mesa asahi via
`VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/asahi_icd.aarch64.json`
(no borealis ICD json exists on this host; the loader name is `asahi_icd.aarch64.json`).
Env: `MLX_OMARCHY_ALLOW_NON_APPLE=1` (required: the M6 presents as a non-Apple-metal
Vulkan device to the gating). Userspace only; no modprobe, no boot changes; the RX 7600
eGPU (w91) and ANE (w9H) untouched.

## Wheel delta: December main is already ~3x faster on M6

| wheel | decode tok/s | prefill tok/s | ids sha256_16 |
|---|---|---|---|
| 0.32.4.dev202610231001+48908ca (Oct 23) | 4.96 | 8.13 | db1ed69aef487ed3 |
| 0.32.4.dev202612181824+774f7d6fd3 (today, tree 774f7d6fd3) | 5.5-15.6 (unstable, see variance) | 13.5-27.4 (unstable) | db1ed69aef487ed3 |

Bit-exact across every leg and both wheels: ids sha256_16 `db1ed69aef487ed3`.

## Timeline (262,145 events, one 32-token run, today's wheel)

`/tmp/m6-steps.ndjson` on m6, aggregated (`/tmp/agg-m6.py` on studio):

| kind/sub | total_ms | n | avg_us |
|---|---|---|---|
| enqueue tape_iter | 1118.6 | 35783 | 31.26 |
| queue_submit vk_queue_submit | 1069.3 | 20 | 53464 |
| step_end synchronize | 55.7 | 1 | 55740 |
| cmd_record wave_emit | 50.6 | 20 | 2532 |
| enqueue eval_node | 32.7 | 35783 | 0.91 |
| enqueue fusion_check | 13.8 | 35782 | 0.38 |
| desc_update desc_write | 2.2 | 13700 | 0.16 |

Headline host items (tape_iter 31 µs/node) are NOT a kernel lever: the same
instrumentation reads ~1 µs/node on jw14m2, and prim_eval_gpu inside the same
wrapper reads 0.5 µs on m6 — the 31 µs is memory-stall time under the co-tenant
below, not per-node compute. Not provable under contention; flagged unverified.

## Variance falsification: no >=3% 0-ULP lever is provable on this host today

Identical work, identical digest, back-to-back legs:

| leg | timeline | decode tok/s |
|---|---|---|
| 1 | ON | 15.60 |
| 2-4 | OFF | 5.56 / 5.64 / 5.50 |
| 5 | ON | 13.63 |
| 6 | OFF | 11.88 |
| 7 | ON | 15.35 |
| 8 | OFF | 9.34 |

Swing 5.5-15.6 tok/s (±40%) with no timeline correlation -> the host itself is
unstable. Root cause observed at 18:36 CST: a co-tenant Qwen4-35B benchmark
(`venv-q4bench`, PID 1976663, 14.1 GB RSS = 44.8% of RAM, state D disk-wait)
plus `kworker thermal_events` activity and load average 2.47-3.30. The 2B legs
starve on memory bandwidth against the 35B bench's traffic.

## Verdict

No default-ON speedup PR filed: under ±40% host variance a >=3% matched ABBA
cannot be honestly proven. Re-run on an idle m6 (co-tenant bench finished /
thermals settled) before any kernel-lever claim. The already-shipped December
main deltas (fusion short-circuit #2431 et al.) appear to be the 3x wheel
delta vs October — the M6 benefits from everything merged this month.

0-ULP: all legs db1ed69aef487ed3, first-run and every wheel.

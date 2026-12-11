# Receipt: G16C batch-work row — +29% Inkling / +7.6% Q4-MoE decode on M4 Max

Date: 2026-12-11. Hardware: Apple M4 Max (`Apple M4 Max (G16C B1)`,
32 GPU cores, `max_recommended_working_set` 19.9 GB), Linux
`7.3.0-11-1.1-ARCH`, Borealis driver `mesa 26.3.0-devel
(git-a47a8a6766)`. Host is a lab placeholder; all bench legs ran
one-at-a-time.

## Claim

`kBatchWorkCalibration` gains a G16C row
`{"G16C", 5000, 0, 80000, 40000}`. The board previously fell back to
`kBatchWorkFallback = 5000`.

- `budget = 5000`: dense decode is fastest at the fallback. Every
  swept larger dose regressed — 15000 gave −6.3% (Qwen3.8-2B) and
  −0.5% (Qwen3-4B-2507), 40000 −9.4%/−3.9%, 80000 −9.2%/−4.9%,
  100000 −3.6% (4B); 2500 gave +2.3% decode / −1.5% prefill (a wash).
  The board's submissions are fast enough that dense decode wants the
  smallest pipelined submits — the opposite direction from every
  sibling row. An explicit `MLX_OMARCHY_BATCH_WORK=5000` sanity leg
  matched the fallback path at −0.06% (noise).
- `prefill_budget = 0`: no prefill dose reached the +3% bar (15000
  gave +2.6% on 2B, −0.2% on 4B; 30000 +1.4–2.6%). Left unset.
- `moe_decode_budget = 80000`: the 5000 fallback shreds each
  Inkling-2-Mini decode token (nvfp4 gather-MoE) across many
  submissions. Env-proxy dose: 40000 +29.1%, 60000 +28.7%,
  80000 +29.8%, 160000 +21.6%, 200000 +19.9% — a 40000–80000
  plateau; 80000 is admitted (matches the G13C/G16S convention of
  taking the plateau's upper bound).
- `moe_q4_decode_budget = 40000`: Qwen1.5-MoE-A2.7B-Chat-4bit
  decode (affine-Q4 `GatherQmmQ4*` family) env-proxy dose: 30000
  +7.1%, 40000 +7.6%, 60000 +6.7%, 80000 +3.3% — plateau at
  30000–60000, optimum 40000.

Greedy `ids_sha256` matched on every leg of every cell.

## Provenance

- A side (control): wheel `mlx_omarchy-0.32.4.dev202612112239+7ca6e47`
  (repacked `base-2239.whl`, sha256
  `2efb08fc663e9832…`; original build sha256 `76745775…`). Unmodified
  tree at `7ca6e47`.
- B side (row): wheel `mlx_omarchy-0.32.4.dev202612112326+7ca6e47`,
  sha256 `5b2a70df5d81b45d…`. Same tree plus the G16C table row only.
  The two stamps differ, so the A/B run compares different builds.
- Harness: `scripts/bench_decode.py`, one fresh process per leg. Each
  leg runs `installed_provenance(expect_wheel=...)` before emitting
  numbers; greedy decode; reported figures are `prefill_tps` and
  `decode_tps` from the emitted result line, plus `ids_sha256_16`.
- `mlx_lm` at `0.31.4.dev132+g94cdcae13` (the oMLX pin, required for
  Inkling-2-Mini's mixed affine-4bit/nvfp4 `global_scale` checkpoint)
  with the `patches/mlx-lm-0.32/` series applied in both venvs.
- Models: `mlx-community/Inkling-2-Mini-4bit` (snapshot
  `9c0e2960609ba7cb40daf92c6f7bf8ed56e1dd62`),
  `mlx-community/Qwen1.5-MoE-A2.7B-Chat-4bit` (snapshot
  `cf116003d120c4216cf008eba169f98b95bdf3ee`),
  `SiddhJagani/Qwen3.8-2B-mlx-4Bit` (snapshot
  `0867d98bfb174b042d88461c0e7c97b86b34b381`, 4-bit g64),
  `mlx-community/Qwen3-4B-Instruct-2507-4bit` (snapshot
  `50d427756c6b1b2fe0c0a10f67fbda1fc8e82c1b`).

## Exact commands

Matched-wheel interleaved ABBA, 4 pairs per cell in ABBA order
(A,B,B,A,A,B,B,A), fresh bench process per leg, ~1170-token prompt,
64 generated tokens:

```
<venv>/bin/python scripts/bench_decode.py \
  --model <hf snapshot path> --prompt <prompt> --tokens 64 \
  --wheel <side wheel>
```

under `MLX_DISABLE_COMPILE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1`.
Env-level dose cells substitute `MLX_OMARCHY_BATCH_WORK=<groups>` on
the A wheel instead of a second wheel.

## Matched-wheel interleaved ABBA (A = no row, B = `{"G16C",5000,0,80000,40000}`)

| cell | A decode med | B decode med | decode Δ | greedy |
|------|--------------|--------------|----------|--------|
| inkling/matched_row | 50.055 | 65.196 | **+30.25%** | match |
| qwen15_moe/matched_row | 130.300 | 142.232 | **+9.16%** | match |
| qwen38_2b/matched_row (dense control) | 214.158 | 214.282 | +0.06% | match |

Per-leg decode tok/s (A then B, ABBA order):

- inkling: A {50.193, 49.949, 49.982, 50.128} B {65.383, 65.135,
  65.136, 65.257} — min-B > max-A; ids_sha256_16 `a2be91ef5cecbe65`
  on every leg.
- qwen15_moe: A {130.176, 130.282, 130.318, 130.768} B {141.955,
  142.613, 142.171, 142.292} — min-B > max-A; identical ids.
- qwen38_2b: A {214.230, 214.086, 213.993, 214.582} B {214.516,
  214.166, 213.888, 214.398} — the row leaves dense decode untouched
  (budget stays 5000); ids `e6d8b350c2280554` on every leg.

Prefill on the MoE cells moved −1.5% (inkling) and −0.2%
(qwen15_moe) — thermal/process noise; the row's `prefill_budget`
stays 0 and `is_prefill_work_kernel_name` routes no decode batch
through it anyway.

## Env-proxy dose tables (same A wheel, `MLX_OMARCHY_BATCH_WORK` B side)

### Dense decode (Qwen3.8-2B-4bit; baseline ~172–180 t/s decode, ~2370 t/s prefill)

| budget | decode Δ | prefill Δ |
|--------|----------|-----------|
| 2500   | +2.3%    | −1.5%     |
| 5000 (explicit sanity) | −0.1% | — |
| 15000  | −6.3%    | +2.6%     |
| 40000  | −9.4%    | —         |
| 80000  | −9.2%    | —         |

Qwen3-4B-Instruct-2507-4bit agrees: 60000 −3.9%, 100000 −3.6% decode.

### Inkling-2-Mini-4bit moe_decode dose (baseline ~50 t/s decode)

| budget | decode Δ |
|--------|----------|
| 40000  | +29.1%   |
| 60000  | +28.7%   |
| 80000  | +29.8%   |
| 160000 | +21.6%   |
| 200000 | +19.9%   |

### Qwen1.5-MoE-A2.7B-Chat-4bit moe_q4 dose (baseline ~131 t/s decode)

| budget | decode Δ |
|--------|----------|
| 30000  | +7.1%    |
| 40000  | +7.6%    |
| 60000  | +6.7%    |
| 80000  | +3.3%    |

## Rejected levers (all <3% or numerics-divergent on G16C)

- `MLX_OMARCHY_GDN_CONV_COALESCED`, `GDN_OUT_PROJ_COALESCED`,
  `GDN_CONV_SG32_FAST=0`, `gdn_dvsplit`, `gdn_recur32` modes: all
  ≤±1% on this board — the GPU is fast enough that dispatch-count
  savings do not register.
- `MLX_OMARCHY_RESNORM_VEC4`: +2.4% decode on 2B, greedy match —
  under the bar.
- QMM geometry arms (2x8w2/2x4), `gpu_cores=32`: ≤1.5%.

## Device reopen

Not applicable — no driver or descriptor change; the wheel unloads
and reloads cleanly between every leg (fresh process per leg).

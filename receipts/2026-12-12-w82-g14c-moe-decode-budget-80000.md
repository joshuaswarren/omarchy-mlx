# Receipt: G14C moe_decode_budget = 80000 — +4.2% Inkling-2-Mini decode on M2 Max

Date: 2026-12-12. Hardware: Apple M2 Max (`Apple M2 Max (G14C B1)`,
96 GB unified memory), Linux `7.3.0-6-1-egpu-ARCH`, Borealis driver
`mesa-aurora 1:26.3.0_devel.20261201.234660.a47a8a6766b-1` (Mesa
26.3.0-devel git-a47a8a6766b, `asahi_icd.aarch64.json`). Host is a lab
placeholder; the Apple GPU ran under the host GPU lock while a second
device on the same host ran unrelated work on a different vendor ICD —
all bench legs ran one-at-a-time and each records per-leg greedy ids.

## Claim

`kBatchWorkCalibration` G14C row becomes `{200000, 50000, 80000}` —
the `moe_decode_budget` field moves off the inherited dense 200000,
which had never been swept on this board.

- `moe_decode_budget = 80000`: env-proxied dose sweep + interleaved
  replication on Inkling-2-Mini-4bit (`mlx-community/Inkling-2-Mini-4bit`,
  nvfp4 gather-MoE, ~24 ms/token decode), 64-token decode, 512-token
  prompt, one fresh process per leg. Leg tok/s:
    - inherited (200000, unset): 16.09, 16.57, 16.56 → median 16.56
    - 40000: 17.08 (+3.1%)
    - 60000: 17.15 (+3.6%)
    - 80000: 17.19, 17.34, 17.25 → median 17.25 (**+4.2%** vs median,
      min-B 17.19 > max-A 16.57)
    - 100000: 17.20
    - 120000: 16.66 — off the plateau
    - 160000: 16.68 — off the plateau
  Greedy `toksha` `31a4f8d33d7cdc76` identical on every leg — the
  dose splits scheduling only, the same one-submit-per-token shape
  the G13C/G16C/G17C MoE rows record.
- `moe_q4_decode_budget` left 0 (inherits the 80000): the affine-Q4
  `GatherQmmQ4*` family measured flat on this board.
  Qwen1.5-MoE-A2.7B-Chat-4bit, same leg shape, leg tok/s:
    - inherited (200000): 38.53
    - 20000: 38.61 | 30000: 39.19 | 40000: 38.46 | 60000: 38.96 |
      80000: 38.62 | 120000: 38.58
  Every dose inside ±1.7% of base (run-to-run noise ~±1%), so no
  separate q4 dose is justified; inheriting 80000 lands inside the
  measured-flat band (38.62, +0.2%). Greedy `toksha`
  `e8340de374a11908` identical on every leg.
- `budget = 200000` and `prefill_budget = 50000` unchanged — both
  carry prior receipts and were not re-swept.

## Provenance

- Wheel: `mlx 0.32.4.dev202612102027+a69305b` (same wheel on every
  leg; the env proxy doses the same constexpr the row sets, so a
  wheel pair differs only in that constant).
- `MLX_OMARCHY_BATCH_WORK=<n>` env-proxy: `batch_work_budget()`
  (encoder.h) short-circuits on the env and returns `n` for every
  batch class before the per-class dispatch — each MoE leg arms the
  whole table, and the decode stream only records gather-MoE batches,
  so the leg reads `moe_decode` (Inkling, nvfp4) or `moe_q4`
  (Qwen1.5-MoE, affine Q4) plus `budget` (dense kernels sharing the
  token). Same convention as the G16G calibration receipt.
- Harness: `g13c-bench.py` (`generate_step` + prompt cache, greedy
  ids), `--tokens 64 --prompt-tokens 512`,
  `VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/asahi_icd.aarch64.json`,
  `~/scratch/w82-g14c-dose{,2}.sh` + `w82-g14c-rep.sh`, raw per-leg
  JSONL at `~/scratch/w82-g14c-dose.jsonl` on the bench host.
- Named env arms requested in the task (`GREEDY_WORD`, GDN recur32)
  were checked against device.h before benching: `GREEDY_WORD` is
  already default-on for G14C (+8.08% landed earlier) and GDN
  recur32 maskless mode-1 is already the G14C default — no open
  lever remained there; the unadmitted `SiddhJagani` 2B model
  directory on the host was empty, so those arms had no live model
  to run against and the dose cells carried the sweep instead.

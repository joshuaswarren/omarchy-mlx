# Receipt: G16G moe_q4_decode_budget = 40000 — G16C dose transfers to M4 (+2.7% Qwen1.5-MoE decode)

Date: 2026-12-11. Hardware: Apple M4 (`Apple M4 (G16G B0)`, T8132,
MacBook Pro 14-inch Mac16,1, 16 GB unified memory), Linux
`7.3.0-11-1-ARCH #1 SMP PREEMPT_DYNAMIC`, Borealis driver `mesa-aurora
1:26.3.0_devel.20261208.236031.78d870ebcc3-1` (Mesa 26.3.0-devel
git-78d870ebcc3, asahi_icd.aarch64.json). Host is a lab placeholder;
all bench legs ran one-at-a-time.

## Claim

`kBatchWorkCalibration` G16G row becomes `{60000, 15000, 0, 40000}` —
the G16C `moe_q4_decode_budget` dose (#2182) transfers; the dense and
nvfp4-MoE doses do not / cannot be measured on this board.

- `moe_q4_decode_budget = 40000` (was inherited 60000): env-proxied
  4-pair ABBA on Qwen1.5-MoE-A2.7B-Chat-4bit (affine-Q4
  `GatherQmmQ4*` family), 64-token decode, one fresh process per leg,
  `HK_SYSMEM=12884901888` (stock MemTotal/2 heap ≈7.8 GB cannot hold
  the 8.5 GB weights; kernel `client_limit` is 0, so the override is
  legal). Leg tok/s, run order:
    - 40000: 67.53, 70.03, 69.91, 69.78 → median 69.85
    - 60000: 68.17, 67.98, 68.05, 67.84 → median 68.01
  Median +2.7% for 40000; per-pair deltas −0.9% / +3.0% / +2.7% /
  +2.9% (three of four pairs in the same direction as the G16C
  dose-response, where 40000 sat above 60000 on the plateau).
  Row-built-in check on the B wheel (no env): 69.71, 69.62, 69.38,
  69.63 → median 69.63, +2.4% over the 60000 arm — the built row
  reproduces the proxied arm. Greedy `ids_sha256_16`
  `9cf41c3842e5ec0f` identical on all 12 legs.
- `budget = 60000` stays: the G16C dense dose 5000 does NOT transfer.
  Same-wheel ABBA on Qwen3.8-2B-mlx-4Bit, flat env override:
    - 60000: 90.68, 91.57, 91.50, 91.45 → median 91.48
    - 5000: 90.44, 90.40, 90.31, 90.51 → median 90.42
  60000 wins +1.2% and matches the board's calibrated row
  (receipts/2026-11-24-m4-g16g-batch-work). Greedy
  `ids_sha256_16` `c5e14963e85862bd` identical on all 8 legs; the
  row-built-in wheel gives 90.58 / 90.80 with the same ids.
- `moe_decode_budget` left 0 (inherits 60000): unmeasured —
  Inkling-2-Mini-4bit (snapshot
  `9c0e2960609ba7cb40daf92c6f7bf8ed56e1dd62`, ~17.3 GB of nvfp4/affine
  weights across four shards) cannot be resident on a 16 GB unified-
  memory board; load aborts with `VK_ERROR_OUT_OF_DEVICE_MEMORY` at
  ~10.3 GB active even under `HK_SYSMEM=12884901888`. The G16C 80000
  dose needs a larger G16G host or another board's measurement before
  this field moves.

## Provenance

- Wheel A (screen): `mlx_omarchy-0.32.4.dev202612120109+f7c556d`,
  built on-box from unmodified main `f7c556d`, provenance
  `verified=match` on every leg (libmlx sha256 `bfb42af99af35642`).
- Wheel B (row): `mlx_omarchy-0.32.4.dev202612120152+f7c556d`, same
  tree plus the `{60000, 15000, 0, 40000}` row only (harness
  `f7c556d-dirty`, libmlx sha256 `a90efc678b77271d`), provenance
  `verified=match`.
- `MLX_OMARCHY_BATCH_WORK=<n>` env-proxy: the flat override returns
  `n` for every batch class, so each leg arms the whole table — the
  MoE legs therefore exercise `moe_q4=40000` vs `moe_q4=60000` for a
  decode stream that only records `GatherQmmQ4*` batches, and the 2B
  legs exercise `budget=5000` vs `budget=60000` for a dense stream.
- `mlx_lm` `0.32.4.dev` from the oMLX pin
  `94cdcae13b266c337bcaca09b97b9c5a9c0e2cde` with the
  `patches/mlx-lm-0.32/` series applied (needed for the Inkling model
  classes; the leg failures it hit are memory, not load-path).
- Harness: `scripts/bench_decode.py`, `MLX_DISABLE_COMPILE=1`,
  `--tokens 64 --warmup-tokens 8`, prompt "What is the capital of
  France?", EOS suppressed. Models:
  `mlx-community/Qwen1.5-MoE-A2.7B-Chat-4bit` (snapshot
  `cf116003d120c4216cf008eba169f98b95bdf3ee`) and
  `SiddhJagani/Qwen3.8-2B-mlx-4Bit` (snapshot
  `0867d98bfb174b042d88461c0e7c97b86b34b381`).
- Splitting is scheduling-only: every submission waits on this
  stream's previous completion, so greedy ids stay bit-identical —
  verified above on every arm.

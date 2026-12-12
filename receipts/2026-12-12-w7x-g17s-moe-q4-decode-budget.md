# Receipt: G17S batch-work row — moe_q4_decode_budget=30000 on M5 Pro 14

Date: 2026-12-12. Hardware: Apple M5 Pro 14-inch (`G17S`, T6050),
21 GB unified memory, Linux `7.3.0-17.v272-28-ARCH`, Borealis
driver. Host is a lab placeholder; all bench legs ran
one-at-a-time.

## Claim

`kBatchWorkCalibration`'s G17S row becomes
`{"G17S", 5000, 0, 0, 30000}`.

- `budget = 5000` (unchanged): w80's Round-3 calibration
  measured every dense and synthetic-gather dose flat on this
  board — its submit cost is low enough that over-splitting does
  not register (contrast B60 +48%, G17C −14% at 5000). The 5000
  row also keeps the smallest submissions for the issue-19
  stutter cap
  (receipts/2026-12-11-w80-g17s-batch-work-5000.md).
- `prefill_budget = 0` (inherits 5000): w80's pf512 sweep was
  flat across 5000/15000/40000/100000.
- `moe_decode_budget = 0` (unmeasured): Inkling-2-Mini-4bit
  (17.3 GB weights) does not fit this board's 21 GB unified
  memory beside the runtime heap; nvfp4 gathers inherit
  `budget`.
- `moe_q4_decode_budget = 30000`: real Qwen1.5-MoE-A2.7B-Chat-4bit
  (affine-Q4 `GatherQmmQ4*` family — a real MoE model w80's
  synthetic `mx.gather_qmm` census could not stand in for)
  env-proxied dose sweep decode medians vs the 5000 fallback:
  20000 +1.1%, 30000 +2.1% (peak), 40000 +1.0%, 60000 −0.3%,
  80000 −5.5%. A dedicated 5-pair warm interleaved ABBA confirms
  the peak: B median 141.88 vs A 139.17 tok/s (+1.9%),
  min-B 141.64 > max-A 139.59 across all 10 legs, greedy
  `ids_sha` identical (`58d99afd6ac58d90`) on every leg. The
  effect is small for the same reason every G17S dose is small —
  the board's submit cost is low — but the separation is clean
  and the direction matches the sibling boards that measured the
  same model (G15S +6.9% at 30000, G16C +9.2% at 40000,
  G16G +2.7% at 40000).

## Measurement detail

- Env sweep: `MLX_OMARCHY_BATCH_WORK=<dose>` on the release
  wheel `0.32.4.dev202612120111+diag.f7c556d`, pf512 gen64,
  prompt `hist`, 2 reps per dose + 4 baseline reps
  (`/root/calib/out/moeq4-sweep.jsonl` on-device).
- Confirm: `abba.py --env-a "" --env-b MLX_OMARCHY_BATCH_WORK=30000
  --pairs 5`, same wheel and model
  (`/root/calib/out/moeq4-confirm.jsonl`). Full leg table:

  | arm | gen_tps legs (sorted) | med |
  |-----|-----------------------|-----|
  | A (base) | 138.44, 138.78, 138.90, 139.10, 139.11, 139.17, 139.17, 139.17, 139.17, 139.59 | 139.17 |
  | B (30000) | 141.64, 141.67, 141.69, 141.79, 141.80, 141.95, 141.97, 142.06, 142.10, 142.26 | 141.88 |

- The env arm forces every budget kind to the dose; on this
  board prefill did not collapse under the env (pp med ~467 both
  arms) because 30000 stays under the board's prefill knee, but
  the row field only reaches gather-flagged decode batches
  regardless (`has_prefill` and the pure-prefill latch route
  real prefill to `prefill_budget` — #2196).

## Matched-wheel verification

TBD — wheel A (main) vs wheel B (main + this row) interleaved
ABBA on the same model, plus a dense decode control.

## Kernel/driver identity

- Vulkan device: `Apple M5 Pro (G17S)` (Borealis driver)
- Kernel: `7.3.0-17.v272-28-ARCH`
- Wheel A provenance: `mlx-omarchy 0.32.4.dev…+<main>` (verified
  `match` via `mlx_provenance.py`)
- Wheel B provenance: `mlx-omarchy 0.32.4.dev…+<pr head>`

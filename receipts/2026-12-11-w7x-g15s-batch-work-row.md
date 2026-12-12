# Receipt: G15S batch-work row — moe_q4_decode_budget=30000 on M3 Pro (18-core bin)

Date: 2026-12-11. Hardware: Apple M3 Pro 14-inch
(`Apple M3 Pro (G15S B1)`, deviceID `0x6030`, 18 GPU cores — the
top M3 Pro bin; the November G15S calibration ran on the 14-core
bin), 18 GB unified memory, Linux `7.3.0-11-1-ARCH`, Borealis
driver `mesa 26.3.0-devel (git-a47a8a6766)`, `vulkan-aurora`
package. Host is a lab placeholder; all bench legs ran
one-at-a-time.

## Claim

`kBatchWorkCalibration`'s G15S row becomes
`{"G15S", 15000, 0, 0, 30000}`.

- `budget = 15000` (unchanged): the device-name row cannot split
  M3 Pro bins and the bins disagree. The November 14-core receipt
  measured 15000 > 5000 by +6.6% (Qwen3.8-2B) / +5.3%
  (Qwen3-4B-2507). On this 18-core box the direction flips — a
  dedicated 5-pair interleaved ABBA gave `MLX_OMARCHY_BATCH_WORK=5000`
  +3.42% decode (87.90 vs 84.99 tok/s median, ids_sha identical),
  and the dose sweep agrees (5000 +3.43%, 8000 +2.09%, 25000 −1.38%,
  40000 −1.79%). Keeping 15000 is the min-regret shared value:
  it costs the 18-core bin ~3.4% decode while switching to 5000
  would cost the 14-core bin ~6.6%. A deviceID-keyed row split
  (0x6030 vs the 14-core part's ID) is the follow-up that would
  admit 5000 on this bin only.
- `prefill_budget = 0` (inherits 15000): every env dose measured
  worse or flat against the 15000 baseline — pf512: 8000 −0.60%,
  25000 −2.24%, 40000 −7.73%, 80000 −8.24%; pf2048: 8000 −1.51%,
  25000 −0.03%, 40000 −8.77%, 80000 −10.04%.
- `moe_decode_budget = 0` (unmeasured): `Inkling-2-Mini-4bit`
  (19 GB) cannot load on this 18 GB part — every attempt fails
  `VK_ERROR_OUT_OF_DEVICE_MEMORY` at ~8.8 GB active, before the
  first leg produces a number. nvfp4 gathers inherit `budget`.
- `moe_q4_decode_budget = 30000`: Qwen1.5-MoE-A2.7B-Chat-4bit
  (affine-Q4 `GatherQmmQ4*` family) env-proxied dose sweep vs the
  inherited-15000 baseline: 20000 +1.67%, 30000 +6.86% (peak),
  40000 +4.69%, 60000 +3.23%, 80000 −2.37%, and 5000 −6.60% —
  inheriting a hypothetical dense-5000 would have regressed MoE
  decode; the split field exists for exactly this. A same-dose
  sanity arm (env=15000) matched baseline at −0.03%, confirming
  the env arm is a clean proxy.

Greedy `ids_sha256_16` matched on every leg of every cell.

Note on the env proxy: `MLX_OMARCHY_BATCH_WORK` forces every
budget kind to the dose, so the dose arms' prefill columns
(e.g. −70.7% at 30000) show the dose applied to prefill batches
too. The row fields route by batch flags; see the routing fix
below for why the flag path needed a change before any
`moe_*_budget` could reach this model.

## Routing fix: gather flags outrank a stray prefill flag

The first matched-wheel ABBA (wheel A `+f7c556d0e` vs wheel B
`+08ff17932`, row-only change) came back **flat**: MoE decode
−0.4% (med ~73.2 tok/s both sides), prefill ~302 tok/s both
sides, ids identical. `MLX_OMARCHY_TRACE_DISPATCH` explained it:

- Kernel id 991 (`GatherQmmQ4W2R4S8F16`, the `ComputeKernel`
  enum ordinal) fires 858× per decode eval — the
  `has_moe_gather_q4` flag sets.
- Kernel ids 445/414 (`QmmPrefillCoopmatM16F16` family —
  Qwen1.5-MoE's shared-expert/router tiled GEMM) appear inside
  *decode* submissions 13–117. `is_prefill_work_kernel_name`
  matches them, `g_prefill_latch` (eval.cpp) sets, and under the
  old priority every subsequent decode batch routed
  `prefill_budget` — 15000 in both wheels, masking `moe_q4`
  entirely.
- Submit census: env=30000 → 81 submits per eval; wheel B → 153,
  identical to wheel A. The row's moe_q4 never engaged.

Fix (same commit): `batch_work_budget()` now checks
`has_moe_gather_q4` → `has_moe_gather` → `has_prefill` — a batch
holding a 1-token gather decode kernel is decode work by the
predicate's own definition. MoE *prefill* is unaffected: it
routes through `GatherQmmTile*` kernels, which both gather
predicates exclude. The per-dispatch pre-check in encoder.cpp
now also passes `batch_has_moe_gather_q4_` so it budgets
identically to the node-level flush. This reverses the
previously documented "prefill flag wins" contract; the
justification is that every MoE dose on every board was
env-calibrated (all-forced), i.e. the calibrated optimum assumes
gather-containing batches see the MoE budget.

## Provenance

- Wheel A (control): `mlx_omarchy-0.32.4.dev202612120109+f7c556d0e…`
  built from unmodified `origin/main` `f7c556d0e`, sha256
  `86ba5177…`, installed in `/root/omx/vm`;
  `scripts/mlx_provenance.py` `verified=match`.
- Wheel B (row): built from `f7c556d0e` plus the G15S row edit
  and the flag-priority fix (commit `88f670732`; the flat-run
  wheel was `08ff17932`), installed in `/root/omx/vm2`. The two
  stamps differ, so the A/B run compares different builds.
- Harness: `scripts/bench_decode.py` + `abba.sh`, interleaved
  warm legs, one fresh process per leg, greedy decode; reported
  figures are `decode_tps` / `prefill_tps` medians plus
  `ids_sha256_16`.
- `mlx-lm 0.31.3` with the `patches/mlx-lm-0.32/` series applied
  (includes `inkling2_loop` → `inkling2` MODEL_REMAPPING).
- Models: `SiddhJagani/Qwen3.8-2B-mlx-4Bit`,
  `mlx-community/Qwen1.5-MoE-A2.7B-Chat-4bit`,
  `mlx-community/Inkling-2-Mini-4bit` (load attempted, OOMs).

## Matched-wheel verification

First wheel B (`+08ff17932`, row-only): interleaved A/B legs on
Qwen1.5-MoE-A2.7B-Chat-4bit gave decode −0.4% and prefill flat
(~302 tok/s) — the masking bug above, ids identical. Re-run with
the routing-fix wheel (`+88f670732`): expected MoE decode ≈ +7%,
MoE prefill flat ~302 tok/s, Qwen3.8-2B dense control ≈ 0%, ids
identical everywhere. Result: filled in after the ABBA completes.

## recur32 status (unchanged, confirmed opt-in)

Reproduced the w80 audit finding on this wheel: recur32=2 gives
pf512 +4.14% with 8/8 identical ids (`58e937738f9aa89f`) but
pf2048 +4.20% with a diverging digest (`add2d203` vs `cbf1315e`,
same digests w80 recorded). Stays opt-in.

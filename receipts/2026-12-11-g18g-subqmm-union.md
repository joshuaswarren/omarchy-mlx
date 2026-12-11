# G18G gather_qmm subgroup route re-verified on Borealis git-3f330c9770 (union+)

Lab host: M6 Mini, kernel `7.3.0-m6-union+`, boot_id `c730869a-71db-4de0-ad1a-e27c23e8a1d3`.
GPU1 = `Apple M6 (G18G B1)`, driverName Borealis, apiVersion 1.4.363,
`driverInfo = Mesa 26.3.0-devel (git-3f330c9770), Borealis, derived from Honeykrisp`.

## Gate state before

`gather_qmm_sub_driver_fixed` admitted only `6f9c4c547a` (the post-#1688
aurora-wip build measured in the comment above the gate). The union+ build
`3f330c9770` is unlisted, so every routed-expert affine gather decode on
G18G fell back to the scalar kernel — the fail-closed branch.

## Measurement

ABBA harness `g18g_4b_abba.py` (subprocess-isolated arms, alternating
pair order, per-context token-id sha16 parity check), model
`mlx-community/Qwen1.5-MoE-A2.7B-Chat-4bit` — the same model the
`6f9c4c547a` admission used. Three pairs, ctx 512, 32 decode tokens,
greedy.

- Arm A: `MLX_OMARCHY_GATHER_QMM_SUB=1` (subgroup route forced on)
- Arm B: `MLX_OMARCHY_GATHER_QMM_SUB=0` (scalar route)

Result: all 3 pairs `match=True` (tokhash `2723557e9d754b9c` both arms).
Median gen: **15.723 tok/s (A) vs 1.404 tok/s (B), +1019.9%**.
Median pp: 151.2 vs 133.5 t/s (+13.3%). GPU-TIMEOUTS delta 0, no foreign
GPU processes during the window.

Log: m6 `~/scratch/w8G-m6-gpu/logs/w95-g18g-moe-m6-c730869a.{log,json}`
(ticket `lane=lab-w95`, cap 25, appended to `m6-gpu.queue` at position 5).

## Change

`3f330c9770` joins the `gather_qmm_sub_driver_fixed` prefix set, so
G18G admits the affine (bits 4/2, group 64/128) and 3-bit subgroup
gather-decode routes on this build. The fp-mode route keeps its own
gate (`gather_qmm_sub_fp_driver_fixed`): the #655 fp failure was a
distinct defect signature and needs its own end-to-end measurement
before any sha joins that set.

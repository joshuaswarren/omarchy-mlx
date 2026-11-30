# DEC-03 — GDN in_proj_a/b fold: measured negative on M2 Max G14C

Claim: w7Z DEC-03 2026-11-30. Mechanism: PR #1053 (50fb2560) folds the two
N=16 in_proj_a/b Q4 GEMVs plus their gate-prep elementwise chain into
GatedDeltaDecodeConvNormBaBF16Sg32 on idle subgroups (sg12/sg13), planner
contract in overlay/mlx/backend/omarchy/fused_chain.cpp
(gdn_ba_folds / replay_gdn_inproj_ba_fold). Shipped opt-in behind
MLX_OMARCHY_GDN_INPROJ_BA_FOLD.

## Hardware evidence

w71 ticket-protocol ABBA (~/scratch/w71-dec03, 5 interleaved pairs per ctx,
decode-128 greedy, DEFER=0, compile off, HF offline; model
SiddhJagani/Qwen3.8-2B-mlx-4Bit since the ticket's mlx-community 2B repo is
gone; wheel post-#1053, installed 2026-11-28/29):

| ctx | base tok/s | fold tok/s | delta | digests |
|---|---|---|---|---|
| 512 | 100.2 | 97.5 | -2.65% | identical all 5 pairs + warmup |
| 2048 | 65.0 | 63.9 | -1.72% | identical |

Every candidate run lands at ~97.5 (ctx512) — a consistent structural cost,
not noise.

w7Z confirmation on the current-main wheel (0.32.4.dev202611301016+83eb870,
same venv both arms, only the env differs, decode_barriers.py trace
counters, 64-token runs): greedy ids_sha256 identical
(a1650247475eb967), vk dispatches 12640 -> 9130 per run (~-55/token:
the two a/b QMVs plus the gate-prep chain per GDN layer, 18 layers).

## Disposition

Keep the fold opt-in. The in-kernel a/b GEMVs on sg12/sg13 serialize
against the wide GDN work where the separate 1-WG QMV dispatches
overlapped; dispatch-count savings do not recover the lost overlap on
G14C. Policy comment pinned at gdn_inproj_ba_fold_enabled(); revisit only
with a subgroup assignment that restores the overlap (e.g. an idle-sg
schedule that does not extend the kernel critical path).

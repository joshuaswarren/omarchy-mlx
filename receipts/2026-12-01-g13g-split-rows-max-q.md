# G13G split-rows verify cap at 8 (omarchy-mlx#1365, spec arm)

> **Amendment (2026-11-30, PR #1410):** the G13G 8-row cap described below
> was lifted to a uniform 16. w7W's arbitration on #1365 closed the 9-row
> divergence as bf16 kernel-family dispatch divergence on a knife-edge
> trajectory — two valid GPU accumulation orders, not a defect — and a
> same-wheel `MLX_OMARCHY_SDPA_SPLIT_ROWS_MAX_Q` override probe on jwm1
> showed cap 16 emits bit-identical token streams to cap 8 while running
> 5 to 17 percent faster in spec decode at k~200, k~1050 and k~2400.
> `sdpa_split_rows_max_q` now returns 16 on every part; the claim and
> change sections below describe the state before the lift.

## Claim
On G13G (jwm1) the split-K verify route (`split_rows_route`,
`sdpa_decode_split*` per-row p1/p2 pairs) corrupts the KV stream when the
verify pass runs 9 rows. `sdpa_split_rows_max_q` caps the route at 8 rows
on G13G only; the composed route it falls back to emits the correct
stream. Explicit `MLX_OMARCHY_SDPA_SPLIT_ROWS_MAX_Q` overrides on any part.

## Evidence
- Reproducer: `tests`-adjacent jwm1 probe — `test_1365.py` (qwen3-4b-4bit,
  P34 prompt, `speculative_generate_step` num_draft_tokens=8, ngram
  lookup): `spec pos46=198` expected 1887, deterministic.
- `num_draft_tokens` 1..7 (verify rows <= 8): clean through pos48.
  8 (rows=9): corrupt, under default tree fanout and
  `MLX_OMARCHY_SPEC_TREE_FANOUT=1`.
- Healers: `MLX_OMARCHY_SDPA_SPLIT_ROWS=0`, `MLX_OMARCHY_SDPA_SPLIT_MIN_KEYS=4096`,
  `MLX_OMARCHY_NO_COOPMAT=1`; non-healers: `MLX_OMARCHY_KV_DIRECT=0`,
  `MLX_OMARCHY_SDPA_ONLINE_ROPE=0` (that env heals only the seq arm).
- Onset is at decode index 46 independent of `max_tokens` (48 and 64),
  so the KV reserve boundary is not the mechanism.
- Cache forensics: after the spec loop reaches ctx 164, its K/V differs
  from a same-token sequential cache in every layer >= 17 and every
  decode slot >= 119 — small at slot 119 (~0.16), garbage by slot ~160.
- Seq arm at q_len=1 forced onto split (`SPLIT_MIN_KEYS=1`) stays clean:
  the single-token split pair is not the defective surface.
- Wheel under test: `0.32.4.dev202611271621+aeb462a`, jwm1 G13G,
  honeykrisp ICD.

## Change
- `overlay/mlx/backend/omarchy/device.h`: `sdpa_split_rows_max_q`
  (env `MLX_OMARCHY_SDPA_SPLIT_ROWS_MAX_Q`; G13G 8, else 16).
- `overlay/mlx/backend/omarchy/primitives.cpp`: `split_rows_route`
  requires `q_len <= sdpa_split_rows_max_q(device_name)`.
- `overlay/tests/omarchy/test_sdpa_split.cpp`: part-rule pins
  (G13G 8; G13C/G14C/default 16).
- `docs/kernel-flags.md`: `MLX_OMARCHY_SDPA_SPLIT_ROWS_MAX_Q` row.

## Followups
- Kernel-level mechanism inside the rows>=9 verify path is open on
  omarchy-mlx#1365 for the route owner; this change only removes G13G's
  exposure.

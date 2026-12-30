# G14C multi-matvec: R1S8W2Fast3w (256-thr, 8 cols/WG) — FALSIFIED

Date: 2026-12-22. Lane w7W. Host: M2 Max (asahi_icd, AGX G14C-class part).

New kernel `qmm_vec_q4_multi_subgroup_bf16_r1s8w2_fast_3w` — the last
unmeasured direction on the G14C multi-matvec card: every existing bf16
multi build is ROWS_PER_SLOT=2. R1 halves per-lane register state and
doubles the WG grid (8 vs 16 cols/WG, 256 threads both ways). Same
UPFIFO+MULTI_3W code path and in-slot per-column reduction tree as
R2S8W2Fast3w, so bit-identical by construction.

## Build

`omarchy_shader(... -DROWS_PER_SLOT=1 -DSLOTS_PER_GROUP=8 -DQMM_W2=1
-DQMM_VEC_NO_SWIGLU=1 -DQMM_FAST_ONLY=1 -DQMM_W2_UPFIFO=1
-DQMM_MULTI_3W=1)` + `QmmVecQ4MultiSubgroupBF16R1S8W2Fast3w` enum,
256-thread lane-count entry, blob-map entry, env-gated pick
`MLX_OMARCHY_MULTI_3W_R1S8` (never default) recomputing the joint grid
at ceil-per-member /8. Wheel: `0.33.0.dev202612211702+w7w.r1s8`
(diagnostics build; profiling harness env-gated off).

## Correctness

`check-qmm-multi-3w-r1s8-exact.py` — 24 randomized qkv trials
(K=2560, N=4096+1024+1024): off arm gx=384 x24, on arm gx=768 x24,
**0 bit diffs over 147456 bf16 elements** (uint16 compare).

## Decode ABBA (Qwen3.8-2B-mlx-4Bit, greedy 32 tok, flock, ids all
`d2911863770a7bee`)

Sibling ABBA, both legs under the reaching envs
(`MULTI_R2S16=0 Q4_UPFRONT=0 QMM_FAST_ONLY=1`), only
`MULTI_3W_R1S8` differs — `abba-sibling.log`:

- A (R2S8W2Fast3w) median **162.48** tok/s, B (R1S8W2Fast3w) median
  **159.79** tok/s -> **-1.66%**, 8/10 pairs B<A (range -5.4% to +1.7%).

Context, arm vs shipped default `R2S16W2UpfrontFast3M`
(`default-vs-r1s8.log`, 4 pairs): default ~161.6 vs arm ~159.6 ->
about -1.2%.

## Verdict

FALSIFIED on G14C. The direction closes the mechanism: MORE per-lane
state loses to the register/occupancy cliff (UPFAST_P2 -4.2%, R4S8,
S32), and now LESS per-lane state also loses (-1.66%): R1 leaves one
weight-load chain in flight per slot, so the latency-bound per-iter
chain loses the only per-lane MLP the R2 pair provided. R2 (two rows
per slot) is the sweet spot. Code lands env-gated for other parts
(`MLX_OMARCHY_MULTI_3W_R1S8=1`); default off.

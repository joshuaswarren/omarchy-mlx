# G13C (Apple M1 Max) Split-K Decode Merge: Vectorized In-Dispatch Finisher (M1MD-4)

Date: 2026-11-29
Device: 16-inch Apple M1 Max (G13C C0, 32 GPU cores, Honeykrisp / Mesa 26.3.0-devel git-1650fc1a33, kernel 7.1.12-2-20261103.2-lab-ARCH)
Model: `mlx-community/Qwen3-4B-Instruct-2507-4bit`
Wheel under test: `mlx_omarchy-0.32.4.dev202611290717+diag.514e793` (built from the shader head `514e7937f`; the two later commits touch the test and the bench script only, not wheel contents).

## Change

`overlay/mlx/backend/omarchy/shaders/sdpa_decode_split_p1m.comp`: the single-dispatch split-K merge
(`MLX_OMARCHY_SDPA_SPLIT_MERGE`, `SdpaDecodeSplitP1MR4BF16Hd128`) still ran the pre-vectorized serial
fold in its finisher workgroup — thread `t` walked all `nblocks` with three scalar `atomicOr` reads
per block for one output element, per query head. The finisher now runs the same cooperative fold
`sdpa_decode_split_p2.comp` uses in its own dispatch: strided subgroup max/denominator partials, then
32 uvec4 dim lanes times 4 block-walking lane groups gathering vec4 partials in shared memory for the
first 32 threads to fold. Scratch reads switch from scalar `atomicOr` to plain 16-byte loads through
the already-`coherent` buffer, published by the existing arrive/publish handshake. The route stays
opt-in; `sdpa_split_merge_max_keys` still returns 0.

`overlay/tests/omarchy/test_sdpa_split.cpp`: the merge-shape bit pin now compares against the
value-phase route with `MLX_OMARCHY_SDPA_SPLIT_BK64=0` — the merge's pass 1 always runs 128-key
blocks, and the plain run takes the 64-key default on short caches (different pass-1 fold).

## Correctness

- `omarchy_sdpa_split_tests` on the G13C device at `aa306b15b`: PASS (18/18 cases, 6.33 s). f64
  parity gates hold; the merge shape launches one dispatch; two calls on one stream reproduce
  identical bits (counter-pool self-cleaning).
- Both ABBA runs: identical greedy token ID digest across all 20 legs; last-token logits
  `maxabs = 0.0` (bit-identical), argmax and top-10 equal.

## ABBA — 5 pairs, same wheel, `scripts/sdpa_merge_ab_bench.py`

Arm A = `MLX_OMARCHY_SDPA_DECODE_SPLIT=1` (two-dispatch split route). Arm B adds
`MLX_OMARCHY_SDPA_SPLIT_MERGE=1` (single-dispatch merge). On G13C the fused online decode kernel is
the default at these cache lengths, so the split force is required on both arms to exercise the
route; at ctx 2048 the G13C value-phase default ends at 1152 keys, so `MLX_OMARCHY_SDPA_SPLIT_PV=1`
was exported for both arms to keep the same pass-1 shape under test.

| ctx | decode tok/s A (median) | B (median) | delta | P2 events A | P2 events B | P1M events B |
|-----|------------------------:|-----------:|------:|------------:|------------:|-------------:|
| 512 | 91.58 | 91.48 | -0.11% | 72 (SdpaDecodeSplitP2Bk64BF16Hd128) | 0 | 72 |
| 2048 | 86.04 | 86.09 | +0.07% | 72 (SdpaDecodeSplitP2BF16Hd128) | 0 | 72 |

Dispatch census (traced pair-1 legs): every merge-arm leg replaces its P2 dispatches one for one with
merge-kernel dispatches — the second per-call dispatch is gone (−36 dispatches/token for the
36-layer model's 36 split sdpa calls). Decode tok/s is a tie inside the run-to-run band at both
cache lengths; the win is the eliminated dispatch, not a measured speedup. The route therefore stays
behind `MLX_OMARCHY_SDPA_SPLIT_MERGE` rather than defaulting on.

## Provenance

- Harness output: `abba-ctx512/summary.json`, `abba-ctx2048-pv/summary.json` (worktree
  `~/scratch/w99-m1md4` on the bench host).
- `TEST_RC=0` ctest log: `omarchy_sdpa_split_tests` on the same worktree's `.work/build-tests`.

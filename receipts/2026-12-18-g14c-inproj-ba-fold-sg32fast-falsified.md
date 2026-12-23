# M2 Max (G14C) decode: in_proj a/b fold with Sg32Fast schedule — measured and not shipped

Receipts-only. Nothing here changes code on main; the variant kernel exists
on branch `w7W/g14c-ba-sg32fast-fold` @ `166b9c6a9` for reproduction. This is
the code-level follow-up to the DEC-03 receipt
(`receipts/2026-11-30-dec03-gdn-inproj-ba-fold-negative.md`), which measured
`MLX_OMARCHY_GDN_INPROJ_BA_FOLD=1` at −2.65% on G14C and prescribed "a
subgroup assignment that does not extend the critical path" as the recovery
direction.

Same decode harness as the sibling sweep receipt: `SiddhJagani/Qwen3.8-2B-mlx-4Bit`
(snapshot `0867d98b`), raw prompt "What is the capital of France?", greedy 32
tokens, `flock -w 600` on the GPU lock, `MLX_DISABLE_COMPILE=1`, release wheel
`+166b9c6` built from the branch. Every leg produced greedy `ids_sha256_16`
`d2911863770a7bee` — bit-identical on all arms.

## Root cause read of the original −2.65%

The existing fold kernel `GatedDeltaDecodeConvNormBaBF16Sg32` builds
*without* `GDN_SG32_FAST`, so opting into the fold gives back every Sg32Fast
phase-1 win (fused conv channel+state, hoisted `sv` loads, register
tree-reduce, idle-subgroup state prefetch) on top of paying the sg12/sg13
GEMV cost. The measured −2.65% was that combined penalty, not the fold's
isolated cost.

## Change under test (branch `w7W/g14c-ba-sg32fast-fold`)

`GatedDeltaDecodeConvNormBaBF16Sg32Fast` — the 18-binding a/b fold with the
full FAST schedule: sg12/sg13 run the a/b GEMVs then still issue their
w0–w3 state prefetch, and sg14/sg15 keep the plain prefetch `else`, so
every `tid ≥ 384` subgroup loads its state rows before the Phase-1 barrier
exactly as in the non-Ba FAST kernel. Dispatch picks it under the same
eligibility as the non-Ba Sg32Fast pick (`B==1`, `operation==4`,
`lhs_size==3`, pow2 GQA, vec4-aligned shapes, `MLX_OMARCHY_GDN_SG32_FAST`
gate); the fold itself stays opt-in via `MLX_OMARCHY_GDN_INPROJ_BA_FOLD`.

## Measurement

Three arms, interleaved (A B C C B A per round) on the same wheel:

| Arm | Median decode tok/s | vs A |
|---|---|---|
| A `GDN_INPROJ_BA_FOLD=0` (fold off) | 165.0 | — |
| B `GDN_INPROJ_BA_FOLD=1` (Ba Sg32Fast) | 160.7 | −2.5% |
| C `GDN_INPROJ_BA_FOLD=1` + `GDN_SG32_FAST=0` (Ba, plain schedule) | 160.4 | −2.7% |

Preceding 9-pair ABBA on the same wheel agrees: A median 166.0, B median
161.4 (−2.7%). B and C are statistically indistinguishable — restoring the
FAST schedule bought back ~0.4 tok/s at most, inside noise.

## Verdict

**Loses.** The fold costs ~2.4–2.8% regardless of the Phase-1 schedule.
The critical path through the barrier is the sg12/sg13 GEMV latency itself,
not the conv work the other subgroups run — the FAST optimizations speed
the conv subgroups, which no longer matter once two subgroups sit on
DRAM-latency-bound weight reads for the a/b projections. Removing the
~28 in_proj tail dispatches/token (~14 Multi2 + companions) does not pay
for extending the ConvNorm kernel by ~12 µs/layer.

## What would actually have to change

The fold is only reachable if the a/b GEMV weight reads overlap the conv
work instead of serializing Phase 1 on two subgroups: spread the GEMV
across more subgroups (cross-subgroup reduction + extra barrier), or hoist
the weight prefetch into the preceding layer's kernel. Both are structural
redesigns, not schedule tweaks. Until one lands, `MLX_OMARCHY_GDN_INPROJ_BA_FOLD`
stays opt-in and default-off.

## Reproduce

- Branch `w7W/g14c-ba-sg32fast-fold` @ `166b9c6a9` carries the variant
  (CMake `gated_delta_decode_conv_norm_ba_bf16_sg32_fast`, enum appended
  before `Count`, dispatch gate in `primitives.cpp`). All 45
  `scripts/check_gdn_variants.sh` entries compile; `spirv-val` clean.
- ABBA script shape matches `receipts/2026-12-18-g14c-decode-variant-sweep-falsified.md`;
  arms A/B/C as in the table above.
- Note the measurement host was rebooted by the lab into
  `7.3.0-2-20261110.1-lab-ARCH` mid-session; all reported legs ran on that
  kernel with identical userspace and both arms interleaved, so arm deltas
  are unaffected.

# DEC-29: paired 128-half-workgroup RMSNorm fold — ships correct, default off on G14C

Receipt for `w7Z/dec29-norm-pair128` (head `355b64344`). DEC-29 asked for a
fresh decode-dispatch profile on the 2B model and an attack on whatever the
top non-QMV kernels were.

## Profile finding (diag wheel `+diag.9a33055`, Qwen3.8-2B-4bit ctx512)

457 dispatches/token steady-state, ~22 ms GPU per token. The top non-QMV
kernel was `FastRmsNormBF16|n=2048`: 54 calls/token ≈ 2.3 ms/token. Dispatch
inspection showed `gx=16` grids: these are the GDN per-head q/k norms —
`[16,128]` bf16 `fast::RMSNorm` nodes (`gated_delta.py::normalize_qk` calls
`mx.fast.rms_norm(q, None, eps)` / `(k, None, eps)` with a scalar weight),
54/token = 3 per GDN layer × 18 layers. The generic 256-lane kernel wastes
half its lanes on a 128-wide row, and none of the existing pair folds cover
norm→norm.

## Change

`FastRmsNormPair128BF16` — one 256-lane workgroup where lanes 0–127 reduce
the first member's row and lanes 128–255 the second's. Bit-identical to the
two solo dispatches (the solo kernel's stride-128 tree step only ever adds
zeros for a 128-row). Planner scan pairs adjacent same-shape same-eps bf16
`fast::RMSNorm` nodes with row_length ≤ 128; eval intercept fires one
dispatch at the first member's eval and marks the second done; any runtime
refusal un-plans the pair and both nodes take the ordinary path.
`MLX_OMARCHY_NORM_PAIR128=1/0` overrides on any part.

New test `fused rmsnorm+rmsnorm pair128 matches solo dispatches bit-exactly`
(shapes {1,16,128}, {2,64}, {4,128}): asserts the pair saves exactly one
dispatch under the env=1 override and bit-exactness vs solo.

## Why the fold was silent — five separate bugs found and fixed

The first ABBA measured a perfectly neutral result because the fold never
fired in the real model. Debugging chain (each commit a distinct bug):

1. **`5d8a795` prescan anchor gate.** `EagerFusionScope` early-returns on
   tapes with no anchor op (QMM/Matmul/SliceUpdate/Sigmoid/RoPE/Quantize).
   The decode step evals two scopes; the GDN-side tape (~912 nodes:
   ConvDw/GatedDeltaDecode/norms/copies) has zero anchors, so its 54 norms
   were never planned. `fast::RMSNorm` is now an anchor.
2. **`0d905ed` pooled-state lifecycle.** `norm_norm_roles` was never
   `prepare()`d and `norm_norm_pairs` never `reset()` — OOB write on first
   `put_if_absent` plus stale handles on pool reuse (SIGSEGV in the test).
3. **`a7a4c79` null-deref on leaf inputs.** The scan called
   `inputs()[0].primitive()` — evaluated/leaf inputs have no primitive.
4. **`4c267a2` plan-cache env key.** `MLX_OMARCHY_NORM_PAIR128` was missing
   from `hash_fold_config`, so an env=0 eval poisoned env=1 evals of the
   same tape shape.
5. **`8fb8b35` `whole_dense` rejected views.** The model's norm inputs are
   reshape views at nonzero storage offsets; the solo path takes them via
   `ensure_dense` + element offsets (which the pair shader already honors).
   `NORM_PAIR_TRACE`: 18 pairs planned, 504/504 dispatch refusals before
   this fix, 504/504 fired=1 after.

## Fold-engagement evidence (diag wheel `+diag.8fb8b35`, 2B ctx512 decode)

- `plan tape=912` now runs the GDN-side passes; `norm-norms=18` planned.
- `FastRmsNormPair128BF16` dispatches: 18/token (126 in the profile window);
  `FastRmsNormBF16` solo dropped correspondingly.
- **`dispatches_per_token_median`: 457 → 439.**
- 18 of 54 eligible norms stay solo: strict-adjacency pairing leaves
  eps-mismatched neighbors unpaired (72 scan refusals, all `eps`).

## 5-pair ABBA on G14C (venvA `+8f1dd5b` vs venvB `+8fb8b35`, stock mlx-lm,
greedy, 64-token decode, A,B,B,A per pair, `id_match=True` all sweeps)

| sweep | A (med) | B (med) | delta | wins |
|---|---|---|---|---|
| 2B ctx512 | 147.47 tok/s | 146.70 tok/s | **−0.52%** | 0/5 |
| 2B ctx2048 | 144.93 tok/s | 144.49 tok/s | **−0.31%** | 0/5 |
| 4B ctx512 | 96.19 tok/s | 96.38 tok/s | **+0.20%** | 5/5 |
| 4B ctx2048 | 79.25 tok/s | 79.21 tok/s | **−0.05%** | 2/5 |

IDs identical on every leg — output is bit-identical, as designed.

## Verdict

**Default off.** The fold works — bit-exact, 18 fewer dispatches/token —
but the saved launches were not the decode bottleneck on G14C: consistently
negative on 2B (0/5 wins both ctx), mixed on 4B. Per the measured-parts
convention `norm_pair128_default_part` admits no device;
`MLX_OMARCHY_NORM_PAIR128=1` keeps it for future parts (and for profiling
norm-fold headroom on anchor-less tapes, which the anchor fix now lets
plan at all).

## fused_chain suite (G14C, head `355b64344`)

73 cases: 70 pass, 3 fail — all three are stale pre-existing G14C
expectations, proven identical with `MLX_OMARCHY_NORM_PAIR128=0` and `=1`
before any of my fixes landed:

- `eager q4 decode gemv group` — `per_node` 5 vs expected 6 (balanced-pair
  dispatch count, stale since the #952-era merge).
- `sdpa online rope norm` — last-kernel 796 vs expected 763 (G13C variant
  admitted on G14C since #1277/#1059-era gates).
- `sdpa outgate hd256` — 808 vs expected 778, same class.

The `blocked softmax` ULP 2-vs-1 case is a pre-existing flake (passes in
~2/3 runs, unrelated to this change).

## Provenance

- Wheel A `0.32.4.dev202611281748+8f1dd5b` (base), wheel B
  `0.32.4.dev202611281900+8fb8b35`, diag `+diag.8fb8b35`; `mlx_provenance`
  `version_match: true` on all arms.
- Host: G14C (Apple-Silicon-class Vulkan part, Omarchy). Mesa/kernel ids in
  the ABBA ndjson meta records under `abba-out/*/`.

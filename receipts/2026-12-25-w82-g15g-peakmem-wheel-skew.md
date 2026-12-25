# M3-PM1: issue #1385 G15G peak-memory delta — root cause

**Claim row:** M3-PM1. **Verdict: ours, but not chip-gated and not driver-side.** The delta is
**wheel vintage skew**: the reporter ran v0.7.55 (`d75a3d0a9`); every published row ran a wheel
at or before v0.7.49 (`bf5631d`, Nov-21). The +0.6 GB is a real, architectural cost of the
`EagerFusionScope` plan families that went default-on for all parts in the Nov-21→27 window.

## Reported delta (issue #1385)

- Base M3 (G15G, t8122/J613), wheel v0.7.55, mesa-aurora 26.3.0, `max_recommended_working_set_size` 11.6 GB
- 2B: peak 1.70 GB vs 1.49 GB published rows (+14%)
- 4B: peak 3.15 GB vs 2.54 GB published rows (+24%)
- Reporter decode digest `066e4ac7f1a9` — reproduced bit-identical on m5max (same procedure).

## Baseline confound (why it looked chip-specific)

- All four published rows are Linux/Vulkan, identical collector, same allocator:
  1.49/2.54 GB flat across G13S/G14G/G16S/G17P. Driver-side accounting excluded — same path.
- Newest published wheel = v0.7.49 (M3 Pro G15S receipt, Nov-21).
  **No published row ever ran v0.7.55.**
- Weight accounting is comparable across vintages: pre-`inference_weight`-flag wheels count
  weight buffers as ordinary `active`; `peak = max(active + weight)` covers the same buffers.
  `collect_deep.py`/`score_bench.py` identical between wheel commits.

## Reproduction on a non-G15G chip (m5max, G17C, aurora ICD)

Same machine, same snapshot `mlx-community/Qwen3-4B-Instruct-2507-4bit`, published bench
flags (`--warmup 2 --decode-new 64 --decode-limit 5 --decode-passes 2 --pf-tokens 512 --pf-reps 5`):

| wheel | full bench peak | pf512 peak |
|---|---|---|
| v0.7.49 | 2.67 GB | 2.460925952 GB |
| v0.7.55 | 3.14 GB | 3.1404 GB |

+0.63..0.68 GB on G17C — the reporter's +0.61 GB almost exactly. **Wheel skew, not G15G.**

## Phase + depth attribution (v0.7.55, G17C)

- Post-forward `active_memory` identical on both wheels (2.2879 GB): **transient in-pass
  overlap, not retained state, not a leak**.
- All of it inside the 36 trunk layers; linear at **+16.5 MB/layer**
  (layers[:1] = 2.3655 → [:8] = 2.427 → [:36] = 2.662 GB on v0.7.55; flat 2.3655 on v0.7.49).

## Mechanism (file:line)

`EagerFusionScope` plans claim per-layer nodes and hold **`array` copies** in
`EagerFusionState` for the whole eval pass:

- `overlay/mlx/backend/omarchy/fused_chain.cpp:3063-3066` —
  `add_norm_pairs.push_back(AddNormPair{{node, *norm}})` (bf16 pairs, ~2.6 MB each on 4B).
- `overlay/mlx/backend/omarchy/fused_chain.h:142-147` — `KvDirectWindow{array node; array base;}`.
- `overlay/mlx/backend/omarchy/fused_chain.h:179-188` — `GemvFusionMember{node, epilogue,
  addend, sum_window{node,base}, out_view{parent}}`.
- Design intent stated at `fused_chain.h:163-164`: *"Every member output and every Add
  output is materialized, so retained references stay valid."*
- `reset()` (fused_chain.cpp ~985) drops them only at scope end: *"drops every array
  reference the plans held so buffers can be reused between evals."*

The tape erases consumed nodes mid-pass; the plan refs are the last impl holder, so each
claimed node's buffer stays live (and counted in `active_memory_`) until scope teardown —
K layers ⇒ K x per-layer bytes at the peak moment. Physical pinning is identical on both
wheels (`add_temporary` marks `VulkanBuffer*` into the open batch, `encoder.h:344`); on
v0.7.49 the same buffers were freed mid-pass into quarantine (not counted) and recycled
after submit. The v0.7.55 peak is the same bytes still pinned — now kept *live* by plan refs.

Compounding side effect: live-retained bytes never reach `pending_quarantine_bytes_`, so the
`batch_limit()/16` flush at `eval.cpp:205` no longer sees them — the documented bound
*"a long graph cannot pin unbounded temporaries behind one open command buffer"* (eval.cpp:183)
does not cover plan-retained transients.

## Bisection (v0.7.55, G17C, pf512)

| env | peak GB |
|---|---|
| none | 3.1404 |
| `MLX_OMARCHY_FUSED_CHAIN=0` (master off, fused_chain.cpp:36) | **2.460925952 = v0.7.49 exactly** |
| `ADD_NORM_FUSE=0` **or** `ROPE_NORM_FOLD=0` **or** `Q4_UPFRONT=0` | 2.76 (each breaks one link of the fused group) |
| all three off | 2.76 (+8.2 MB/layer residual from un-gated families) |
| `WAVE_SCHED=0`, `SDPA_ONLINE_ROPE_SPLIT=0`, `SDPA_SPLIT_P1KV=0`, `MULTI_R2S16=0`, `SDPA_HD256_FAST=0` | 3.1404 (no-ops) |

`wave_sched_default_part` did go default-on for all parts in v0.7.55 (device.h:1108) —
but WAVE_SCHED=0 was a no-op; not the mechanism.

Landed in the v0.7.49→v0.7.55 window (Nov-21→27):
- #673 `d39f48545` (Nov-22) rope-norm fold — `MLX_OMARCHY_ROPE_NORM_FOLD`
- #944 `535a75895` (Nov-26) fused residual Add+RMSNorm — `MLX_OMARCHY_ADD_NORM_FUSE`
- #1062 `1a08f04b4` (Nov-27) Q4 upfront restore — `MLX_OMARCHY_Q4_UPFRONT`
- ~30 `fused_chain.cpp` commits total in the window; the families generalized past their
  original G13C/G14C gates onto all parts incl. G17C/G15G.

## G15G-gated allocations audit

`overlay/mlx/backend/omarchy/` `G15G` gates at head: `qmm_prefill_select.h` (tile variants
only), dispatch batching, tile choice — none sizes a +0.6 GB buffer. `make_weight_buffer`
requests are near-exact; device-local activation routing is discrete-GPU-only (G15G
integrated defaults off). The chip contributes nothing; the ~5% residual between
v0.7.49@G17C (2.67) and the published 2.54 is ordinary chip/env spread.

## Fix

Delta is ours → fix PR on joshuaswarren/omarchy-mlx: release fused-plan `array` refs at
fire time (the `state == done` early-return at fused_chain.cpp:4967+ / 4873+ proves the
retained nodes are never re-read after fire; buffer objects stay pinned by
`batch_buffers_`/quarantine until submit, so mid-pass release only drops the live count and
re-arms the `pending_quarantine_bytes_` flush bound). Landing limbs: AddNormPair + RopePair
first (the flag-gated ~0.38 GB), residual un-gated families after per-family audit.

NOT CHECKED: reporter's exact 2B/4B measured on real G15G silicon (no G15G in fleet —
reproduced on G17C which shares the code path; the linear-per-layer shape and killswitch
identity make chip specificity impossible).

## Fix verification (jw16, G13C M1 Max, same pf512 harness)

| build | pf512 peak GB |
|---|---|
| v0.7.55 baseline | 3.276 |
| `MLX_OMARCHY_FUSED_CHAIN=0` control | 2.292 |
| `c178c4e33` v1 (release plan-state array refs at fire) | 3.163 (−0.113) |
| `e7d059752` v2 (+ detach claimed-member inputs) | **crash** — `vector::_M_range_check` in `fast::RMSNorm::eval_gpu` at T≥96 |
| `3ec53b364` v3 (member-input release gated on member's own dispatch) | **3.163** (−0.113, no crash) |

v2 lesson: `member_claimed` nodes are excluded from settle-path detach *and still dispatch
on the tape* — their `inputs()` are read by their own `gpu::eval` (fused_chain.cpp:16480),
so a terminal plan may not clear them. v3 releases member inputs in place only once
`status() != unscheduled`; undispatched members are recorded in `detachable_members` and
detached by the settle loop right after their own dispatch.

Net verified fix: **−0.113 GB** (3.276 → 3.163) on 4B pf512. The remaining ~0.87 GB above
the chain-off control is *not* a stale reference: producer intermediates freed by
member-input release stay live anyway because unclaimed consumers hold them, and every
fused member output is materialized at fold-fire while consumed at its original tape
position — inherent liveness of the fused design, only removable by dispatch-order
changes (out of this fix's scope). `elem_chains`/`chains` self-release at
`evaluate_tail`+`reset_for_eval` and are not retainers.

Branch: `w82-m3pm1-planref-release` on joshuaswarren/omarchy-mlx (c178c4e33 + e7d059752
[superseded] + 3ec53b364).

**PR**: https://github.com/joshuaswarren/omarchy-mlx/pull/2830 (head `3ec53b364`, 3 commits over merge-base `e2cff0291`, +415 lines all in `fused_chain.cpp`). Companion P18 drain fix: https://github.com/joshuaswarren/omarchy-mlx/pull/2831 (`dda3dcef3`).

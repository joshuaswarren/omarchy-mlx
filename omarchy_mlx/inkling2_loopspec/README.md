# Inkling2 LoopSpec + FlashLoop prototype (WIP — design of record)

Status 2026-12-13, lane wG1 (Joshua #12074 via Main): LoopSpec / LoopCache /
FlashLoop / AlphaQ for `inkling2_loop` (Inkling-2-Mini: 6 Prelude + 12 Looped
Core x3 + 6 Coda, MoE 128e k8, NVFP4, 512K ctx).

## What already exists (do not rebuild)

- `mlx_lm/models/inkling2/` (patch series `patches/mlx-lm-inkling2-loop.patch`):
  the full looped model — visits = prelude(6) + core(12)xR + coda(6); the
  cross-loop message bank re-enters each pass from the prelude output
  (`TextModel._run_loop`).
- `patches/mlx-lm-inkling2-loopahead.patch`: training-free pipelined decode
  (early-exit drafts via coda+head on pass-1/2 states, per-visit rollback,
  greedy-exact). **Runs rows serially today — no speedup yet.** LoopSpec's
  batched traversal is the missing piece and this prototype's core.
- `omlx/omlx/patches/inkling2/`: the oMLX engine variant (custom fused kernels,
  DSpark trained MTP drafter, LoopCD, verification harnesses). omlx
  `cache.py::_join` = the proven left-padded per-row cache join (reference for
  any cache-level batching).
- ABBA pattern: `scripts/inkling2_mtp_abba.py` (alternating A/B legs,
  `ids_sha256_16` divergence check, per-arm medians). Prior verified runs on
  the 16-inch M1 Max ("G13C") = **jw16** with
  `mlx-community/Inkling-2-Mini-4bit` (snapshot `9c0e2960…`, in jw16's HF
  cache) inside lane venvs (`~/.venvs/<lane>/…`, python 3.14).

## Upstream checks (2026-12-13, live gh API)

- `search/code q=inkling repo:ml-explore/mlx-lm` → 0
- `search/code q=FlashLoop repo:ml-explore/mlx` → 0; `q=loopspec
  repo:ml-explore/mlx-lm` → 0; `org:ml-explore` LoopSpec/FlashLoop issues → 0
- `q=loopspec|flashloop repo:ashhart/TensorFold` → 0/0
- `q=self speculative looped repo:jundot/omlx` → 5, all the local files above
  (dspark trained MTP — not LoopSpec)
- Reference repos are the papers' own PyTorch trees (FlashLoop pushed
  2026-09-28, LoopSpec 2026-09-24).

## The exactness architecture (why the batch is bit-safe)

- Rows never interact inside a core traversal: pass p>=1 re-enters from the
  row's own prelude output + its own message bank. Stacking rows on the batch
  axis is pure weight-streaming amortization.
- `SparseMoeBlock` (128e k8 — the bandwidth cost) is per-row independent:
  routing, dispatch, combine all take [B, n, H]. A [M,1,H] MoE call returns
  exactly what M separate [1,1,H] calls return.
- **Constraint discovered**: the fused single-dispatch quantized QKV decode
  path guards `hidden_states.shape[0] == 1` (layers.py). Stacking rows would
  drop the fused path and entangle per-row visit caches → attention stays
  per-row; only the MoE pass is deferred and batched. This is the
  measured-bottleneck trade LoopSpec's own SGLang build makes.
- Greedy losslessness: yielded tokens always come from the oldest row's
  full-depth head; drafts only decide which speculative rows exist. Gated d2
  (pass-2 early exit) re-reads the draft and redirects the young row for one
  pass of work instead of a full stall.

## Remaining work (in order)

1. `DecoderLayer` deferred-MoE mode: run the existing per-row
   attention/conv/norm code unchanged, defer the `self.mlp` call into one
   stacked call per core layer per step. The layer's mid-section
   (post-attn conv, block-boundary concat, norms) runs per row; only the MoE
   call is hoisted. ~120 careful lines inside the existing fused paths.
2. `_BatchedEngine.advance_batch` (drafted in `loopspec.py` here): per-row
   prelude serially, then the batched core traversal, then readouts
   (d1 draft, gated d2), then the oldest row's head/accept/rollback — the
   LoopAhead step loop with batching.
3. Tests: tiny synthetic looped model (2 prelude + 2 core x3 + 1 coda, random
   weights, CPU): batched == serial token-for-token; cascade unit math;
   identity-config parity for FlashLoop.
4. FlashLoop: pass-3 token-sparse prefill (top-k by normalized delta +
   forced last token), loop-aware sparse attention on L11/L17 (top columns +
   cached global mass), INT4 cross-loop KV-residual codec (group 64, K
   per-channel, V per-token, 64-token BF16 tail) — quality-measured bucket,
   NOT bit-exact; verify with identity-config parity + PPL deltas.
5. LoopCache: cyclic prefix-KV for the global core visits (approximate
   bucket, long-context mode).
6. ABBA on jw16: `scripts/inkling2_loopspec_abba.py` mirroring the MTP
   harness; arms greedy vs LoopSpec; exact ids required.
7. AlphaQ: standalone HT-SR spectral bit-allocation pass over the 128 experts
   (offline tool; no decode-path change).

## Status 2026-12-13 (end of first implementation pass)

**VERIFIED, on the 16-inch M1 Max (jw16) Apple GPU, real weights
(`mlx-community/Inkling-2-Mini-oQ4e-mtp` snapshot `3eea0427…`,
venv `~/.venvs/w98-b60`):**

- Tiny-model exactness soak: **20/20 configurations bit-identical**
  (5 model seeds x 4 prompt/gen lengths) — `test_loopspec_exact.py`.
- Real model, 256-token greedy decode: **token stream bit-identical to plain
  greedy** (`exact=True`); coherent text ("the movement of the Earth's crust…").
  The exactness claim here is limited to the LoopSpec runs above; this receipt
  does not establish LoopAhead's behavior on the same checkpoint.

**Speed: 21.3 vs 25.3 tok/s plain (0.84x) after the one-exit readout tuning** (the first pass measured 20.0/25.9 = 0.77x with two exits per step; a single deepest-exit draft per step is exact and ~11% faster — each draft costs a 6-layer coda pass, and the second draft bought a lower hit rate than it cost). The mechanism
works (346 batched steps for 256 tokens = 2.2x fewer core weight streams than
plain's 3-per-token), but the savings do not cover the extra per-row work.
The paper's 3.4x comes from a CUDA-graph-compiled step.

**Measured since (2026-12-15, jw16, same harness, `realbench2.py` arms):**

- Reproduced the 0.84x at head; a second prompt reads 0.76x and the same
  harness under host load reads 0.96x — the ratio is prompt- and
  contention-sensitive but never exceeds 1.0x.
- `mx.compile(layer.mlp)` on the stacked [M,1,H] expert call: **no gain**
  (0.83x, exact=True). The MoE call is already one dispatch per layer; the
  remaining cost is real per-row GPU work (attention/conv/norm bodies plus
  ~2 serial 6-layer coda/head passes and a serial prelude per step), not
  graph-dispatch overhead as first hypothesized.
- Drafting only from stage>=2 exits (deeper exits, fewer coda passes):
  0.92x **but `exact=False`** — the first divergence at token 54 replays an
  earlier phrase, a cache-window contamination signature. The shipped
  schedule stays exact on both prompts tested, but this arm shows the
  engine's exactness is schedule-fragile: the contamination channel (per-row
  visit windows vs the shared coda visits) is a known-open correctness item,
  named below.
- Restoring the `_LAST_NORMED` memo across the layer-major traversal (seed
  `row.normed` before each row's generator resume) also diverges: the fused
  `inkling_post_mlp_conv_res` `next_normed` is not bit-identical to a
  standalone `unweighted_rms_norm`, so the memo is a numerics-changing
  shortcut, not a cache. Leave the memo row-local as shipped.

**Measured since (2026-12-21, jw16, same harness):**

- **Token-54 fork root-caused and fixed.** The divergence was NOT cache-window
  contamination: it was a prefill-convention artifact. `generate_step` and
  the old `loopspec_generate_step` prefill `prompt[:-1]` then step the last
  token alone; the bench's raw-greedy reference prefills the whole prompt in
  one `model()` call. The different seq-dim tiling flips a near-tie argmax at
  token 54 (both candidates < `unpadded_vocab_size`; verified that the fused
  `qmm_q4_top1` head, the padded-vocab argmax, and `next_normed` were all
  ruled out). `loopspec_generate_step` now prefills the whole prompt
  (chunked at 2048) and seeds the first token from the prefill head:
  **drafts-on arm 256/256 exact, no-draft (pure serial) arm 128/128 exact**
  vs the raw-greedy reference — both arms now share the gate's convention.
- No-draft arm (`_pick_draft` disabled): **0.99x, exact** — the batch
  machinery itself is net-zero overhead at B=1 occupancy; the entire
  remaining deficit is draft cost vs hit savings.
- Draft economics measured: each non-emit guess costs a serial 6-layer
  coda+head (~10-17 ms) plus a serial 6-layer prelude per spawned child.
  Break-even hit rate ~0.63 vs observed ~0.55-0.83 depending on schedule.
- Multi-draft ride-along (every eligible mid-core row rides the emit's
  `coda_batched`, guesses reconciled shallow-to-deep): hit rate rose to 83%
  but 0.66x — deeper chains lose more per miss than the extra hits recover.
  Rejected.
- Seed-only drafting (`_readouts` only when no chain exists): 0.85x — even
  near-free guesses lose to per-row visit cost on this host.
- Shallow-coda drafts (K<6 coda layers): hit rate collapses (32 vs 69) —
  the full coda is what makes guesses good. Rejected.
- B=1 fast path (singleton batches run the plain `_run_layers` visits
  without spec/generator scaffolding): 0.987x — wash; MLX lazy eval already
  overlaps the Python dispatch with GPU work. Not shipped.
- Native `Inkling2MTP` head (`mtp_generate_step` standalone, gamma=7,
  taps at target_layer_ids [5,23,41,48]): **0.96x** — even the purpose-built
  trained speculator is unprofitable here; the weight stream, not draft
  quality, is the bottleneck.
- `qmm_q4_top1` fused head vs full-vocab logits+argmax: ~0.02 ms — dead end
  (lm_head is 8-bit; the stream is bandwidth-bound anyway).
- Structural accounting (256-token run): ~72 row-visits/token vs plain's
  48; MoE streams cut to ~38.6 vs 48, but ~50% of row-visits are dropped
  draft rows, and every in-flight row still pays serial non-MoE work per
  visit.
- `from . import layers`/`from ... import generate` could not resolve under
  `omarchy_mlx.` (no sibling layers.py, no omarchy_mlx.generate): imports
  now point at `mlx_lm` so the in-tree copy runs its own bench.

Named follow-ups:

1. A fused/compiled step kernel with explicit cache-state passing — the
   lever the paper's 3.4x rests on, and the only remaining path that cuts
   per-row work rather than MoE streams. **Contract scoped 2026-12-22
   (lane w7Y, source-read on `overlay/mlx/backend/omarchy/`):**

   - `dispatch_qkvr_norm` computes `N = q_in.size()/(Hq*Dq)` — all
     leading dims flatten to rows. `inkling_qkvr_conv_norm` (sg32
     `QKVR_KV_CONV` path) requires `N<=16` and is NOT B-safe today:
     `read_kv_tap` uses a fixed state base `sb` for every workgroup,
     `pos>=3` reads raw rows `t-3+pos` (cross-row bleed when t is a row
     index), and the new conv state is written only at `t==N-1`.
   - B-decode variant (L=1 per row): row r's window is
     `[state_r[0..2], x_r]` — no raw-row taps at all. Change is
     `sb_r = sb + t*3*C4` / `nb_r = nb + t*3*C4` (stack states
     `[B,3,C]`), taps read state rows 0..2 only, new state written for
     every `t` (drop the `t+1==count` gate), plus a params flag bit for
     the mode. Norms/q/k/v/r per-`t` reads already row-independent.
     Host side: `kv_direct_eligible` single-window pairing must not
     claim stacked `ko`/`vo` (check `claim_qkvr_kv_windows` returns
     nullptr → falls back to allocate_kv).
   - Python side: in `_iter_call_rows` group `attention_input` rows by
     identical `k_state`/`v_state`/kv shapes, stack
     q4/k4/v4/r4 `[B,1,H,D]` + states `[B,3,C]`, un-gate
     `hidden_states.shape[0]==1` → N=B<=16.
   - ~~Same contract then extends to `inkling_conv_sdpa_decode`~~
     corrected 2026-12-22i (instrumented on jw16): `_conv_sdpa_decode`
     never fires in this workload — all ~665 calls/run return None on
     `gate-none`/`sinks-none` because `packed` is false (no
     `packed_qrgs`). The per-row floor is the generic
     `mx.fast.scaled_dot_product_attention` single-ms outgate route
     (kernel 1072) plus `inkling_rel_logits_mask_norm` (1439) inside
     `Attention._attend`'s L==1 arm. Probed on jw16: B-stacked sdpa is
     NOT bitwise-equal (max abs diff 9.5e-7 — different kernel route/
     accumulation), and stacking decode rows on L is semantically wrong
     (the mask kernel couples L rows causally). So pure-Python
     batching of the sdpa pair is dead; the surviving design is a
     shader variant of `SdpaDecodeSingleMsOutgateBF16Hd128` —
     `...RowsBF16Hd128`: `gy=B`, push-constant Params carry row-0 bases
     unchanged, new binding = readonly `RowMeta` buffer `{u32 nrows;
     u32 stride[N_OPERANDS]; struct {pk_off,pv_off,S} rows[]}`, each
     operand read gains `row*stride[i]`, `matrix_k` reads `rows[row].S`,
     `mask`/`sinks`/`gate` gain per-row element offsets. Bitwise-equal
     by construction (each row's serial reduction is unchanged — only
     its buffer bases vary). The KV pool comes from
     `BatchRotatingKVCache` ([B,Hkv,L,D] keys/values, one
     `update_and_fetch` per step) — the row engine hands it a
     per-shape-group instance instead of per-row `RotatingKVCache`s.
     Same-stage rows share `S` so `matrix_k` stays uniform per group.
     A sibling `InklingRelLogitsMaskRows` variant (per-row
     `end`/`rot_idx`/`S` in the same RowMeta block, `gy=B*Hq`) batches
     the 1439 half on the same plumbing. Verify the same way
     (test_loopspec_exact CPU, then realbench2 exact=True on a wheel
     build).
     Census 2026-12-22h (16 tokens, post-0b9c2151b): kernel ids are
     `ComputeKernel` enum ordinals — 934 QmmVecWordSubgroupBF16Q8G64R2S16W2
     (3482), 613 QmmVecWordSubgroupBF16Q8G64 (1825), 1128 CopyGeneralU128
     (1720), 1274 QmmVecQ8G64Batch2BF16 (1080), 1439
     InklingRelLogitsMask2DNormBF16 (1061), 1072
     SdpaDecodeSingleMsOutgateBF16Hd128 (1061 — the scoped target),
     1077 InklingMessageGatePreDownR2Vec4Sg32BF16 (1008), 1062
     InklingRmsNormCastVec4Sg32BF16 (1008). Note 1439 dispatches
     gy=Hq*L and reads r by (row,head) strides — already row-aware —
     but its L axis is causally coupled, so decode rows cannot stack
     there (probed 2026-12-22i: stacked-L masks differ bitwise and are
     semantically wrong). SdpaDecodeRowsBF16Hd128 (enum 531) is a
     verify-row kernel (gy=q_len, one shared KV), not a per-row-KV
     batch kernel.
     ~~`depth_attention*`~~ DONE 2026-12-22f: the kernel's
     `blocks` arg was already `(K,N,D)` per-row-bank aware — pure Python
     stacking. ~~fp32 message-gate Linears not bit-stable~~ corrected
     same day: the fused `pre_down`/`post_norm` paths are bitwise-equal
     batched; the unfused fallback isn't, and `forward_norm_stacked`
     gates on it.
   - Verify each variant: tiny-model `test_loopspec_exact.py` (CPU,
     bit-exact) then realbench2 `exact=True` before any ratio claim.
   - **Implemented 2026-12-22 (lane w7Y, `inkling_qkvr_conv_norm` row
     mode):** the sg32 kernel gained flags bit 3 — `sb += t*3*C4` /
     `nb += t*3*C4`, taps read the row's own state block (positions
     0..2 only, no raw-row taps), the shifted state stores per row
     (not just `t+1==count`). `dispatch_qkvr_norm` detects row mode
     (`conv != nullptr && q_in.shape(0) > 1`), sets the flag and keeps
     `kv_direct_eligible` off stacked outputs. The `fast.cpp` gate
     (in `patches/mlx-fast-inkling-kv-conv-norm.patch`) relaxes to
     `B*L <= 16`, `B > 1 => L == 1 && !transpose_qkv`, states
     `{B, 3, C}`. `_iter_call_rows` runs the fused call once per
     uniform group on stacked `q4/k4/v4/r4 [B,1,H,D]` + states
     `[B,3,C]`; sdpa/KV write-back/o_proj stay per-row in order.
     CPU-fallback verification PASS: per-row `_iter_call` vs batched
     `_iter_call_rows` bitwise-identical on hidden, conv states and
     KV cache contents (the `(2,1,4,16)` batched dispatch fired).
     GPU-kernel verification still open — needs a wheel built with
     the patched shader/host code, then `test_loopspec_exact.py` and
     realbench2 `exact=True`.
2. ~~Root-cause the schedule-fragile contamination~~ DONE (2026-12-21):
   prefill-convention artifact, fixed by whole-prompt prefill — see above.
3. FlashLoop (token-sparse pass-3 prefill + sparse global attention + INT4
   KV residual) — attacks attention/KV, complementary.
4. LoopCache cyclic KV — the long-context leg.
5. AlphaQ — offline HT-SR expert bit allocation (no decode path change).

**Merge gate:** this PR stays draft until a matched before/after on the
same harness shows `ratio >= 1.0x` with `exact=True`; the prototype is
self-contained under `omarchy_mlx/inkling2_loopspec/` and touches none of
main's decode path.

**Status 2026-12-22 (lane w7Y, substrate catch-up):** the in-tree engine
now carries the iterated batched-rows form that was parked in the lab
deploy area — `_iter_call_rows` runs the row-independent projections,
norms and fused conv passes once per uniform shape-group (rows partition
by messages/hidden/block_states shape); `coda_batched` stacks the coda
MoE calls the same way with per-visit KV/conv snapshots replayed in row
order; `advance_batch` keeps a single-row serial fast path. The token-54
fork fix ships inline: `_iter_call_rows` never reuses the fused kernel's
stacked `next_normed` (it is not bitwise-equal to a per-row
`unweighted_rms_norm`), and `loopspec.py` binds `_layers` to
`mlx_lm.models.inkling2.layers` — the module the model executes — so the
`_LAST_NORMED` memo cannot go dead. Re-verified after the in-tree copy:
`test_loopspec_exact.py` PASS (24 tokens, plain == loopahead ==
loopspec); prior receipts for this exact engine state: 256/256
bit-identical real-checkpoint stream, realbench2 ~0.75x — the merge
gate is still unmet; only the named fused/compiled step kernel cuts the
remaining per-row work.

**Status 2026-12-22b (lane w7Y, qkvr row-mode kernel on GPU):** the
`inkling_qkvr_conv_norm` row-mode variant (shader flag bit 3; per-row
conv-state bases `sb + t*3*C4`, state write per row, kv-direct pairing
gated off under row mode) landed via `patches/mlx-fast-inkling-kv-conv-norm.patch`
+ `primitives.cpp` + `layers-w98-split.py::_iter_call_rows` batched branch.
Verified on jw16 (16" M1 Max, honeykrisp Vulkan) inside wheel
`mlx-omarchy-0.32.4.dev202612220612+diag.0ad001b`: `test_loopspec_exact.py`
PASS; realbench2 128-token on `Inkling-2-Mini-oQ4e-mtp` — plain 24.99 tok/s,
loopspec 20.36 tok/s, **ratio 0.81x, exact=True** (stats: steps=193,
exits=161, hits=95, dropped=64, batched_steps=193 — the fused path fired
every step). Up from ~0.75x on the un-fused batched engine but still under
the 1.0x gate: the per-row dispatch floor that remains is `attention_input`
/`mlp_input` (`depth_attention*` banks can't stack across different
block_states shapes), `_conv_sdpa_decode` per row, and the fp32 message
gates — plus the unchanged draft economics (~64 dropped draft rows of 193
visits). Next lever candidates, cheapest first: batch `attention_input`
within same-shape groups only where block_states shapes match (they don't,
by stage); a fused depth_attention+conv mega-step (the multi-day kernel);
or draft-schedule economics (the hit/cost math above, unchanged by this
kernel).

**Status 2026-12-22c (lane w7Y, message-gate batching — pure Python):**
dispatch telemetry (`MLX_OMARCHY_TRACE_DISPATCH=1`, 32-token realbench2)
puts the engine in the ~2000-dispatch/token class — Python-dispatch-bound.
The "fp32 message gates are NOT bit-stable across batch" note is true only
for the *unfused* path: the fused `inkling_message_gate_pre_down` /
`post_norm` kernels flatten leading dims into N with per-row workgroups and
measure **bitwise-equal** at B=2..8 on jw16 (bf16 model, strided message
slices; B=9+ is NOT equal — past the Batch4R64Vec2Sg32/BatchSg32 N bound —
and `MLX_OMARCHY_MG_POST_BATCH=0` forces the generic kernel, so
`forward_norm_stacked` gates on all of it and falls back per row
otherwise). `_iter_call_rows` now batches the q/k/v/mlp gate calls across
rows in one dispatch each — 720/720 eligible calls batched on a 16-token
run; gate dispatches drop ~33% (5136 vs ~7008 for the same work; the
remaining `count=1` calls are serial exit/dropped-row handling, not
batch-eligible groups). Verified: `test_loopspec_exact.py` PASS (fp32
fallback), MessageGate unit bitwise test PASS at B=1..16 on GPU,
realbench2 128-token **exact=True** (ratio read is contention-noisy —
plain moved 24.99→27.20 between runs while the loopspec arm improved
20.36→20.98 tok/s). Remaining named pieces: `depth_attention*` per-row
`block_states` banks and `inkling_conv_sdpa_decode` per-row KV bases —
both need new shader signatures (multi-day).

**Status 2026-12-22d (lane w7Y, gate-weight repack kill — pure Python):**
the CopyGeneralF32 dispatch floor (2064 copies, ~65/token, dominant
single shape `count=147456` = one `[2304,64]` f32 weight) traced to
`eval_gpu` calling `materialize_batched_matrix` on `wf`/`wm` **per call**
— the checkpoint's `.weight` tensors are non-row-contiguous (transposed
layout), and the fused `post`/`post_norm`/`pre_down` primitives repack
them every invocation. `MessageGate` now lazily caches one
`mx.contiguous` materialization per weight, keyed on weight identity so
a swapped parameter invalidates the entry (stored on `__dict__`, never
registered as a param). Census after the change: `kernel=55` dispatches
2064 → **144**, and the remaining 144 are exactly the one-time cache
fills themselves (12 looped layers × 4 gates × 3 weights) — steady-state
weight repack is zero. Verified: `test_loopspec_exact.py` PASS,
realbench2 128-token **exact=True**, loopspec arm 20.98→22.19 tok/s
(+5.8%; ratio still contention-noisy at 0.77x — plain moved again).

**Status 2026-12-22e (lane w7Y, fused conv+norm row batching — pure
Python):** `inkling_post_attn_conv_norm` and `inkling_post_mlp_conv_res`
are already B-native in the host dispatch (batch/row strides); the row
engine called them once per row. When all conv states share a shape and
no row needs `mtp_capture`, one stacked call replaces B dispatches plus
two output concats — bitwise-equal at B≤8 on jw16 (both kernels, both
boundary modes). Census: PostAttnConvNormSplit 1013 → 743 (remaining
`count=1` are true B=1 groups), NormApply 1188 → 648, total 28378 →
27209. `test_loopspec_exact` PASS; realbench2 128 **exact=True**,
loopspec arm 22.19 → 23.03 tok/s (0.83x). `depth_attention` stays
per-row: the kernel shares one blocks list across flattened N — batching
it needs per-row block bases in the shader (superseded — see
2026-12-22f). `conv_sdpa_decode` needs pooled KV buffers (per-row
`RotatingKVCache` objects today) — superseded 2026-12-22i: that path is
dead in this workload; the real target is the generic sdpa decode
kernel, see the corrected scope above.

**Status 2026-12-22f (lane w7Y, depth-attention row batching — pure
Python):** the previous note was wrong — the `depth_attention` /
`depth_attention_norm` `blocks` arg is already `(K, N, D)` and the
shader indexes banks per row (`b4_stride = N * D4`), so stacking same-
shaped banks along dim 1 is exactly the per-row calls. Added
`BlockAttentionResidual.forward_stacked` + `MessageInput.forward_stacked`
(gated by `_banks_stackable`: non-None, same shape, per-row row-dim × B
== stacked partial rows); the spec loop groups rows by bank shape and
`_iter_call` stacks `attention_input`/`mlp_input`. Bitwise-equal at B≤8
on jw16. Census (16-token arm): DepthAttentionVec4Sg32F32 1238 → 698,
DepthAttentionNormVec4Sg32BF16 halved, NormApplyFold halved; bank
concats add ~1k CopyGeneralU128 but net GPU work falls.
`test_loopspec_exact` PASS; realbench2 128 **exact=True**, loopspec arm
23.03 → 23.28 tok/s (0.98x this run; ratio contention-noisy). Remaining
per-row floor: `conv_sdpa_decode` (per-row `RotatingKVCache` — needs
pooled KV buffers, the scoped shader work) and true B=1 groups.

**Status 2026-12-22g (lane w7Y, stacked normed_residual):** the per-row
`unweighted_rms_norm(hidden.astype(f32))` loop ran B casts + B norms per
layer-step; all row-local ops, so one stacked [B,1,D] call is bitwise-
equal (verified at B≤8 on jw16). Census: CastBF16F32 849 → 607, total
27450 → 26938. A stacked-`o_proj` variant was measured and reverted:
dispatch-neutral (the raw path rarely fires). `test_loopspec_exact`
PASS; realbench2 128 **exact=True**, loopspec arm 23.28 → 23.88 tok/s
(0.81x; plain arm swung 23.7–29.5 across runs — ratio noise band is
~±0.15, loopspec absolute is the stable signal: 20.36 → 23.88 across
this session's five landings, +17%).

**Status 2026-12-22i (lane w7Y, sdpa-pair instrumentation — scope
correction):** instrumented `_conv_sdpa_decode` on jw16 — all ~665
calls/run return None (`packed` false → `gate`/`sinks` kwargs empty),
so the fused conv+sdpa path is dead in this workload and the earlier
pooled-KV design was aimed at a cold path. The real per-row floor is
`Attention._attend`'s L==1 arm: `inkling_rel_logits_mask_norm` (1439)
+ `mx.fast.scaled_dot_product_attention` single-ms outgate (1072).
Probed both batch routes on jw16: B-stacked sdpa is not bitwise-equal
(max abs 9.5e-7, different kernel route); L-stacked masks are
semantically causal (wrong for decode rows). Pure-Python batching of
the pair is disproved — the RowMeta shader-variant design above
(retargeted at `SdpaDecodeSingleMsOutgateBF16Hd128` +
`InklingRelLogitsMask*Rows`) is the remaining exact path.

**Status 2026-12-22j (lane w7Y, SdpaDecodeSingleMs*Rows shader landed —
inert until dispatch):** `sdpa_decode_single_ms_bf16_hd128.comp`
gained `-DSDPA_ROWS=1`: gy carries the row index (decode q_len==1),
per-row operand bases come from `batch_strides[7]` appended to the
non-selfnorm Params ([0]=q [1]=k [2]=v [3]=mask [4]=sinks [5]=gate
[6]=out). The RowMeta-buffer design above was simplified to uniform
per-row strides since same-stage rows share S — `matrix_k` stays a
scalar. 4 kernels registered (Rows/OutgateRows + ShuffleP twins),
`glslangValidator` clean on all define combos. Remaining for the
vertical slice: (b) `BatchRotatingKVCache` in the row engine's
per-shape groups instead of per-row RotatingKVCache, with the
grouped (end,rot_idx,S) rows calling it once; (c) sibling Rows
variant of InklingRelLogitsMaskNorm; (d) wheel build + bitwise
verify on jw16.

**Status 2026-12-22j (lane w7Y, SDPA_ROWS host dispatch — a404ed460):**
step (a) landed inside the existing
`ScaledDotProductAttention::eval_gpu` single-ms block instead of a
new primitive — a `batch > 1 && q_len == 1` call now dispatches the
Rows kernels when `MLX_OMARCHY_SDPA_SINGLE_MS_ROWS=1` (opt-in,
default-off). The 7 batch strides ride `ComputeParams`
lhs_gap..q_headstride (u32 30–36, exactly where the shader's
`batch_strides[7]` sits in the pushed struct). The outgate resolver
admits batched tail [B,*] + gate [B,1,H,D]/contiguous and returns a
`gate_batch_stride`; `sinks_rows` admits a per-row [B,Hq] table
(shared [1,Hq]/[Hq] broadcast via stride 0). Split-ms and the
generic fallback were re-pinned to `batch == 1` so the relaxed
outer gate cannot leak batched calls into non-rows arms. Sibling
arm ordering verified: the batched decode_batch_ok native route
(`!has_sinks_` only) and the online-rope arm (`inputs.size()==3`)
sit before/behind without interception. (b) landed 2026-12-22k:
`Attention._attend_rows` + the `batched_conv` row loop now defer
rows that miss `_conv_sdpa_decode` into one batched sdpa per
post-update `k_len` group (S uniform per group — the Rows kernel's
`matrix_k` is shared). Design differs from the earlier sketch:
per-row `update_and_fetch` keeps the independent RotatingKVCaches
(no pooling needed — cache state stays per-row), per-row
`inkling_rel_logits_mask_norm` on `rel_raw` (rot_idx/end/S per
row), then stacked q/k/v/mask/sinks into one sdpa dispatch and a
batched `inkling_gated_mul` + `o_proj`. `parts[2]`/`parts[3]`
supply the already-stacked gate/sink projections so no per-row
recompute. `loopspec_generate_step` sets
`MLX_OMARCHY_SDPA_SINGLE_MS_ROWS=1` via setdefault (explicit 0
stays a kill switch); without the host dispatch a B>1 sdpa call
takes the generic batched route, so the env gates both ends.
Remaining: (c) the 1439 mask Rows sibling; (d) wheel build +
`test_loopspec_exact` + realbench2 exact=True on jw16 (build in
flight on `wG1/loopspec-flashloop` head).

**Status 2026-12-22l (lane w7Y, ordering fix + uniform-S batching —
b5040d038/f64414c92):** the deferred `_attend_rows` was proven
bitwise-exact in isolation but the engine diverged at token 6 —
`on_next(k)` in loopspec.py snapshots the shared sibling cache's
`entry[0].offset` mid-loop, and deferring `update_and_fetch` past it
recorded the pre-update offset into `coda_saved`, so settle/drop
trimmed one committed token too far and the cache rewound every
call. Fix: `update_and_fetch` now runs in-loop at exactly the point
`_attend` performs it, carrying (kk, vv, S, end, rot_idx, is_rot)
captured at update time — post-loop re-reads would see later
siblings' updates on a shared cache. With ordering fixed, S
differed by 1 across every sibling pair so S-grouping never
batched: `_attend_rows` now pads K/V to S_max and pads the
additive rel-logits mask with -inf columns (exp(-inf)=0 → the
padded keys contribute exactly zero — bitwise-safe), collapsing
every deferred group into one B=G sdpa dispatch. The binding
gained a third sinks case admitting (B, n_q_heads) per-row sinks
on batched decode (B>1, L_q==1 -> (B, n_q_heads, 1, 1)) in
patches/mlx-fast-inkling-wave3.patch. Verified on m2 (tiny bf16
inkling2, 10 _attend_rows calls all G=2, serial-sdpa shim):
env=1 emits a bit-identical token stream. Remaining: rebuild
wheel (in flight), re-verify exact on the real Rows kernel, then
ratio re-measure.

**Status 2026-12-22n (lane w7Y, w7C review pass):** (a) the two
SdpaDecodeSingleMs*OutgateRows variants are REMOVED — the fused-chain
planner only yields batch==1 outgate plans (fused_chain.cpp rejects the
batched InklingGatedMul tail and batched SDPA input), so the Rows fused
kernels could never dispatch and failed fused_parity.json coverage;
enums, blob cases, shader-variant lines and the dead resolver/dispatch
arms are gone (plain Rows + ShuffleP twin remain live). (b)
loopspec_generate_step no longer `setdefault`s
MLX_OMARCHY_SDPA_SINGLE_MS_ROWS — the opt-in moved to the realbench
launchers so an unrelated decode in the same process never inherits it.
(c) test_sdpa_outgate_multitoken:146 now evaluates the two preprocessed
shader layouts (legacy q_row stride vs batched batch_strides[5] gate)
with a small #if evaluator — 4/4 pass. (d) merged origin/main
(256c11003); only conflict was the primitives.cpp pin digest, re-pinned
to the merged sha.

**Status 2026-12-22p (lane w7Y, confidence-gated drafts +
m2 exactness caveat):** `MLX_OMARCHY_LOOPSPEC_DRAFT_TAU` (nats) gates
each early-exit guess on the draft head's own logprob — guesses only
choose which speculative rows exist (the emit head verifies), so
gating is exactness-safe by construction. On m2/N=64: tau=-1.0 cuts
dropped rows 32->10 while holding hits ~49 and reads +3-6% tok/s
(inside the contention noise band); tau=-0.8/-0.5/-0.2 over-gate
(hits 39/33/25) and net slower. Opt-in only — default off.
**Verification caveat found this session:** on m2's Vulkan backend
the stream diverges from plain greedy at index 54 — the README's
known near-tie argmax — under EVERY arm (fused off, KV_CONV_NORM off,
tau off): deterministic, same tokens each config. MoE, projections
and norms probed bitwise row-independent; fused argmax not in play
(_greedy_head returns None on this checkpoint). Reads as a
platform-ulp near-tie flip, not a code regression — jw16 remains the
exactness-verdict host (256/256 exact there); use m2 for speed only.

**Status 2026-12-22o (lane w7Y, draft economics + MTP baseline):**
Re-measured at head c9feb94c9 on m2 (Inkling-2-Mini-oQ4e-mtp,
w7y-realbench-m2.py): plain 20.92 tok/s; loopspec env=0 19.48
(0.93x), env=1 18.76 (0.90x), exact=True both. Fused conv_sdpa A/B
at real scale: 19.56 vs 19.60 tok/s (neutral — kill switch
MLX_OMARCHY_INKLING_CONV_SDPA stays available). Draft economics on
64 tokens: 97 steps, 81 guesses, 47 hits (58%), 32 drops, 0.66
tok/step, d2_redirects 0. The guess oracle is the shared LM head on
an early-exit hidden — guesses only affect speed (the real head
verifies every emit), so a better oracle is exactness-safe by
construction. **MTP baseline:** the shadow mlx_lm carries
`inkling2/mtp.py` (DSpark Markov head + draft/verify, block_size 8,
target_layer_ids [5,23,41,48]); `mtp_generate_step` on the same
checkpoint measures **28.69-32.18 tok/s vs plain 24.32, exact=True
(~1.2-1.3x)** — the checkpoint supports >1.0x speculation; the
loopspec deficit is draft cost-vs-hit, not the mechanism ceiling.
An MTP-oracle or MTP-draft+loopspec-batched-verify hybrid is the
remaining unpriced lever before the fused-step kernel.

**Status 2026-12-22m (lane w7Y, real-model measurement on m2):** wheel
`+f64414c` (SDPA_ROWS kernel + [B,Hq] sinks + uniform-S padding)
verified **EXACT: True on the real `Inkling-2-Mini-oQ4e-mtp`
checkpoint** (loaded from the lab NAS, m2/Asahi, N=48, prompt
"plate tectonics"): both env arms emit the identical token stream
as plain greedy. Throughput: plain 21.55, loopspec env=0 19.16,
env=1 18.88 tok/s — SDPA_ROWS reads ~-1.5% (noise-level) at the
observed group sizes; concat+pad dispatches offset the launches
saved. `parts[2]/parts[3]` (stacked gate/sink projections) now
feed `_conv_sdpa_decode` unconditionally (ff10189f2): the fused
arm was proven bit-identical (maxdiff 0.0) and fires on ~50% of
real-model rows (1410 fused / 1425 deferred in one 48-token run);
on the tiny bf16 model it reads -3% because the fused kernel
costs more than the launches it saves at toy scale — kill switch
`MLX_OMARCHY_INKLING_CONV_SDPA=0`. Honest reading: SDPA_ROWS +
fused conv_sdpa are correctness-complete but do not move the
ratio — the row-path profile on the real model shows draft+coda
~24% and the remainder spread across per-row layer compute,
matching the earlier conclusion that the >=1.0x gate needs a
fused whole-visit/step kernel, not finer row batching.

## Files

- `loopspec.py` — the verified batched engine (`loopspec_generate_step`).
- `layers-w98-split.py` — the generator-split `DecoderLayer` (`_iter_call` +
  thin `__call__`) against the loopahead-era layers.py; the PR packages this
  as a series patch.
- `test_loopspec_exact.py` — tiny-model exactness test (run anywhere mlx
  imports; 20/20 with the soak loop in the receipt).
- `realbench.py` / `realbench2.py` — real-model exactness + perf harness.

## AlphaQ allocator (2026-12-13, second pass)

`alphaq_alloc.py`: calibration-free HT-SR expert bit allocation. Loads the
stacked-NVFP4 oQ4e checkpoint, decodes each expert projection (mx.dequantize
mode=nvfp4, group 16, E4M3 scales + global scale), random-projection sketch
(192 cols, CPU SVD - the Vulkan backend has no SVD kernel), OLS log-log fit of
the singular-value head, and snaps bits from {2,3,4,6,8} onto a budget.

Demonstrated on the oQ4e checkpoint, 2 layers: 512 projections scored,
allocation JSON written (`alphaq-allocation-sample.json`, achieved 3.03 bits
against a 3.5 budget). Caveat found: the per-expert alpha spread on the
DEQUANTIZED q4 weights is narrow (0.045..0.083) because quantization noise
flattens the spectra - the paper's discrimination needs the bf16 base
checkpoint (`thinkingmachines/Inkling-2-Mini-Base`), which is not cached on
the host. Follow-ups: (a) run the sweep against the base checkpoint for real
per-expert discrimination, (b) the requantization pass that consumes the
allocation JSON, (c) the full-model sweep is compute-bound (~17 min per 2
layers at sketch 192 on CPU; a batched GPU SVD arrives with the Vulkan SVD
kernel).

## FlashLoop re-scope finding (2026-12-13, end of pass)

Implementing the pass-3 token-sparse prefill on the mlx-lm side hit a hard
structural requirement: each active token must attend the full prompt prefix
under its OWN causal position while writing its own KV slot — per-row cache
joins with left-padding and row masks. The oMLX engine already implements
exactly that (`omlx/patches/inkling2/cache.py`: "ArraysCache of a sliding
visit, joinable across rows" + `_join` + row-ends), and carries the fused
kernels the sparse path needs. The mlx-lm patch series has no row-join cache.

Decision: FlashLoop (pass-sparse prefill, loop-aware sparse attention, INT4
KV-residual) belongs on the oMLX engine, where the machinery exists; the
mlx-lm series keeps LoopSpec (which needs no joins — its rows run whole
visits on their own caches). The pass-3 positional KV merge + conv-window
carry-through design sketched here moves with it. LoopCache likewise
(cyclic KV is cache-layer work).

**Status 2026-12-22p (lane w7Y, MTP acceptance measured):** priced the
"MTP-oracle" lever named above — `mtp_stats2.py` on m2, same checkpoint,
N=128, `_DraftLength.update` wrapped to log (drafted, accepted) per round.
mtp_generate_step vs plain greedy, all exact=True:

| prompt | plain tok/s | MTP adapt | MTP fixed7 | MTP nogate |
|---|---|---|---|---|
| code   | 24.70 | 1.66x | 1.64x | 1.70x |
| facts  | 19.22 | 1.17x | 1.02x | 1.02x |
| story  | 26.27 | 1.05x | 0.93x | 0.93x |

story/adapt logged 42% per-position acceptance (14 rounds); loopspec's
early-exit oracle hits 58% on the same text family. MTP's margin is
prompt-predictability, matching the 2026-12-09 G13C receipt (code won,
7/8 lost). **Consequence for the hybrid:** on story-class text an MTP
oracle would draft WORSE than the current early-exit head — the two
oracles are complementary per-prompt, not dominant. A dispatch on
predictability (run whichever oracle is hitting) inherits the same
selection problem MTP's own gate solves crudely. Net: the oracle swap
alone does not clear a uniform >=1.0x gate; the fused whole-visit kernel
remains the load-bearing path, with MTP as a prompt-conditional
accelerant where it already wins standalone.

**Status 2026-12-22q (lane w7Y, dispatch census — ceiling estimate):**
`mlx_omarchy_trace_snapshot` (ctypes on libmlx.so) around 63 decode
tokens on m2, same checkpoint/prompt: plain 74,687 dispatches
(1,186/token, 36.2 ms/token, ~30.5 us/dispatch) vs loopspec 90,578
(1,438/token, 50.2 ms/token, ~34.9 us/dispatch), barriers ~43.8k both.
Arithmetic: fusing away ALL 252 extra dispatches/token (~8.8 ms) still
leaves ~41 ms/token vs plain's 36.2 — if each removed dispatch saved
the observed mean elapsed time and everything else stayed unchanged, a
perfect whole-visit fused kernel would cap the ratio at ~0.88x. That
is an estimate, not a bound: mean time per dispatch includes compute,
and dispatch counts alone do not measure overhead or bound what fusion
can save. The residual ~5 ms/token is real GPU
work on dropped speculative rows (0.66 tok/step at 47% waste), which
no kernel structure removes. **The row-batched LoopSpec direction is
saturated below 1.0x on this model/backend** — the fused-step kernel
from the earlier notes cannot pay; the remaining upside is
prompt-conditional (MTP on code-class text) or a better guess oracle
than either candidate.

**Status 2026-12-22r (lane w7Y, oracle sweep — n-gram dead end):**
offline replay of greedy streams (128 tokens, prompt included as
history): k-gram oracle hits 51-60% on code/facts with 25-37%
coverage, 38% on story with 10% coverage — worse than the early-exit
oracle's 58% at 100% coverage on every axis. Combined with the census
estimate (~0.88x fully-fused) and the MTP prompt-conditional result,
every cheap lever is now priced: the loopspec deficit decomposes as
~8.8 ms/token dispatch overhead (252 extra dispatches) + ~5 ms/token
real GPU work on the 47% of speculative rows that get dropped. Raising
the 58% hit rate is the only lever that shrinks BOTH terms (fewer
dropped rows AND deeper chains -> bigger verify batches), and no
available oracle (early-exit 58%, MTP 42% story/strong code, n-gram
<=60% sparse) clears it on this model.

**Status 2026-12-22s (lane w7Y, prompt sweep — direction closed):**
loopspec vs plain greedy across 4 prompt classes on m2 (N=96): story
0.75x (57% hits), code 0.74x (63%), facts 0.80x (70%), json 0.70x
(61%). No prompt class rescues the ratio — even 70% hits leave 0.80x,
consistent with the census estimate (~0.88x fully-fused, unproven bound). The row-batch
LoopSpec direction is closed on this model/backend: it needs both a
materially better oracle than any measured candidate AND deeper verify
batches; neither exists in the shipped machinery. The PR now carries
the full negative-result ledger (2026-12-22o..s) plus the verified
correctness machinery (SDPA_ROWS, fused arm, tau gate) as a receipt.

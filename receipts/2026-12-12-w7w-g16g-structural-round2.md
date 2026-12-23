# w7W: G16G structural round 2 — dispatch census + FUSED_GEMV forced-on check (regressive, bit-exact)

## Claim

Post-FENCE_CAP, G16G's remaining decode headroom is not an env-route
admission: the multi-weight fused GEMV route (which carries the
SwiGLU and KV-direct folds) is measured **regressive when forced on**
— its `fused_gemv_off_default_part` exclusion is correct — and every
remaining dispatch-cell candidate is a kernel-level change, not a
knob.

## Evidence

- Board: m4base14 (Apple M4 G16G B0), wheel `+f7c556d` release +
  `+diag.2041b25` profiling wheel built on-box.
- Profile (`/root/prof/p.jsonl`, 9,270 dispatches, ~34-token decode):
  GPU busy 36.79% of span; ~272 dispatches/token in two submissions
  (241+19). Top kernels all on admitted-best variants (R2S4W2 GEMV
  44%, ResNormVec4-fused GEMV 20%, R2S32W2 vocab head 17%).
- Named-cell census: `SliceUpdatePairU128` 204 (~6/token, all
  barrier'd — KV-window producer-direct misses), `CopyGeneralU128`
  64, `SwigluBF16` 815 (~24/token, ~9% of dispatches — the
  fused_gemv swiglu fold that would delete them is off because G16G
  is in `fused_gemv_off_default_part`).
- `MLX_OMARCHY_FUSED_GEMV=1` vs default, 3 ABBA pairs, Qwen3.8-2B
  pf128/gen32: 93.22/93.28/93.36 vs 94.38/94.21/94.19 tok/s =
  **~−1.0% regressive**, `sha b8f731fe2f5488c0` identical all legs.
  The fold fires but costs more than it saves on the M4 — the
  de-admission stands.
- The resnorm-GEMV barrier chain (bar=1552/1584) is the layer RAW
  hazard chain under wave scheduling — genuine dependencies, not
  prunable. The gated-barrier layer already skips 38.8%.

## Verdict

No >10% cell on G16G from this round either — consistent with
#2244's exhaustion finding. The next G16G win needs a fused-kernel
implementation (resnorm-in-GEMV epilogue widening, KV-direct contract
fixes for the 204 missed windows), i.e. new shader work, not
calibration.

Author-Model: devin/swe-2

## Round 2b — Main's two named cells, taken to mechanism level

- **resnorm-in-GEMV epilogue widening**: nothing left to widen — the
  dispatch census shows zero standalone ResNorm dispatches; every resnorm
  already rides `QmmVecQ4ResNormVec4` (1584 dispatches, 98% barrier'd by
  genuine layer RAW hazards, not prunable under wave sched).
- **204 `SliceUpdatePairU128`**: root-caused — they are NOT contract
  misses. The 2B has 6 `full_attention` + 18 `linear_attention` layers;
  204 ≈ 6/token = one merged K+V slice-update per attention layer. At
  B=1 with fused QKV, `plan_values_window` cannot bind: the V update is
  a slice of the shared QKV GEMV output, not a dense-GEMV group member,
  so `pair.direct` never sets. The B>1 keys-only fallback is gated on
  `update->shape(0) > 1` and — even if widened — saves nothing at B=1,
  because K and V share one dispatch; the V member still needs it.
  Closing this cell needs QKV-GEMV output-scatter (write the V column
  range into strided cache rows) — new kernel capability, not a gate.
- **SwiGLU fold via balanced-QKV** (`MLX_OMARCHY_GEMV_BALANCED_QKV=1`,
  4 pairs pf128/gen64): −1.0% AND divergent (`sha 1b71bcd9` vs
  `bc2c3a84`) — the fold route is not bit-exact on this path; dead.
- **Rope+norm pairing** (`MLX_OMARCHY_ROPE_NORM_PAIR=1`, 4 pairs):
  −0.1% flat, sha identical — the 12→6 dispatch/token cut doesn't pay on
  M4's fast submit path (the +1% RTX win rode Thunderbolt host-emit).
  Matches the G14C NORM_PAIR128 neutral finding.

## Verdict (updated)

G16G on this model at B=1 has no remaining dispatch-reduction cell that
is both bit-exact and positive. GPU busy 36.79% of profile span is
dominated by prefill/generation boundaries; within-decode the GPU gaps
are ~292ns p50 — the board emits dispatches at the rate the GPU drains
them. The only >10%-class item left is new-kernel work (QKV
output-scatter for V-direct windows; a wider vocab-head split), each
with a measured ceiling under ~4% wall.

## Round 2c — B=4 batched decode profile (Main's pivot, m4base14)

`batch_generate` B=4 pf128: baseline **140.1 agg tok/s** vs ~92.8 B=1
(~1.5x scaling on 4x batch). Diag profile `/root/prof/pb4.jsonl`
(14,808 dispatches, gen32): GPU busy **61.05%** (vs 36.8% at B=1),
416 dispatches per decode step in 2 submissions (413+3).

### Cell census at B=4

- `QmmPrefillCoopmatBF16Xbf16FullN` 145 dispatches, **39.6% GPU**
  (mean 3.67ms vs B=1's M16 build at 204µs — ~4.5x worse per row).
  Batched prefill does NOT route through the M16 pick, and
  `MLX_OMARCHY_QMM_COOPMAT_ROWS={128,64,32}` does not move the wall
  (identical 0.87s) — the batched path picks its kernel elsewhere.
  Highest-value cell but needs the batched-prefill select path, not a
  gate.
- `QmmVecQ4Batch4W2InlineS8BF16` 6171 dispatches, 38.5% — the
  specialized batched GEMV already handles decode matmuls correctly.
- `CopyGeneralU128` 64 → **2547** (~17% of dispatches): 594 sit between
  `GdnConvDecode`→`GatedDeltaDecodePfWide` (one per GDN layer per
  step — the conv-state handoff copies instead of passing in place),
  ~200 on the attention path, ~1700 bulk in prefill setup.
- `FastAddRmsNormAppleBF16` 1584 (~49/step): the resnorm+residual
  epilogue fold is B=1-only (flat-x contract); at B=4 it unfuses.
- `SwigluBF16` 815 (~25/step): same fold-off as B=1.
- `SliceUpdatePairU128` → **0**: the B>1 keys-only KV-direct path
  works as designed — the B=1 residue was the fused-QKV case.
- `dependency proxy`: only 17.3% of consecutive pairs disjoint at B=4
  (vs 33.8% at B=1) — the batch tape is denser, fewer prunable
  barriers.

### Verdict

B=4's >10% wall is real but it is **kernel selection + missing batched
folds**, not an admission: (1) route batched prefill through the M16
coopmat pick (worth ~35% of the prefill GPU time, ~14% of decode span),
(2) GDN conv-state in-place handoff (~18 disp+barriers/step),
(3) batched-x resnorm epilogue contract (~49/step). Each is real
fused-chain work, ordered by measured weight. No bit-exact env lever
moves B=4 on G16G today — falsified `COOPMAT_ROWS` ladder above.

## Round 2d — prefer-16 patch built and falsified (m4base14)

Built `+diag.2041b25` (dev202612121047) on-box with
`QMM_COOPMAT_ROWS=16|32` env arms + `qmm_coopmat_pref16_part` in the
coopmat_tile_rows tail, and ran the matched same-wheel B=4 ABBA:

- `ROWS=16` verifiably switches the pick (profile: 145 dispatches land
  on `QmmPrefillCoopmatM16BF16Xbf16FullN`) and stays **bit-exact**
  (sha `8691241b`/`701f7b7a` identical across arms).
- But the M16 build at the real batched matrix_m is **not faster**:
  profile GPU totals — M16 594.2ms vs the default 32-row pick's
  531.8ms (plus M16X32 23.9 vs 38.0). 4-pair ABBA wall identical
  (1.35s, agg_tps 94.6-95.1 both arms).
- Conclusion: the 39.6% prefill share is genuine 4x work at ~1.04us/row
  on BOTH tiles vs B=1's 232ns/row -- the per-row slowdown lives in the
  batched prefill path (x layout / staging / cache pattern), not the
  tile pick. The arm is reverted; G16G keeps the default tail.

Remaining B=4 cells ranked by measured weight: GDN conv-state
CopyGeneralU128 handoff (594, ~18/step), resnorm epilogue unfused at
B=4 (1584), SwiGLU fold-off (815). All need fused-chain kernel work
with ceilings under ~4% wall each.

## Round 2e — batched-prefill mechanism (gy-folded batch, weight re-read)

Dispatch-parameter comparison (diag profile, same QuantizedMatmul op):

- B=1: `QmmPrefillCoopmatM16BF16Xbf16FullN` gx=192 gy=1, 430us.
- B=4: `QmmPrefillCoopmatBF16Xbf16FullN` gx=192 **gy=4**, 9300us —
  21.6x the time for 4x the workgroups (~5.4x per-WG).
- The batch axis folds into grid-Y; each y-slice re-walks the shared
  weight tile, and at these K x N sizes the weight read dominates
  kernel time — so B=4 pays ~4x weight traffic plus contention instead
  of amortizing one read across packed M rows. The fix direction is
  pack-batch-into-M (one gy, 512 contiguous rows, one weight walk) or a
  batched-x shared-weight tile; a tile-name change cannot reach it
  (prefer-16 falsified in r2d).

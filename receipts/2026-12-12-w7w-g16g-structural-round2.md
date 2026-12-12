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

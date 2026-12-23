# w9S: RADV GFX1201 equal-head GDN decode -> Sg32Fast (PfWide gate lifted)

## Claim

`gdn_conv_coalesced_default` admitted RADV GFX1201 only when `hk != hv`
(GQA); equal-head shapes stayed on the Pf path because the equal-head
config was unmeasured ("Equal-head RADV configs are unmeasured and stay
on the Pf path"). Qwen3.8-2B-mlx-4Bit has hk = hv = 16 in every linear
layer, so its decode GDN dispatched `GatedDeltaDecodeConvNormBF16PfWide`.

Measured on this part: equal-head picks `Sg32Fast`, the same kernel the
gate already admits for RADV GQA and the same kernel the eager conv fold
dispatches unconditionally (pow2 heads) on the unpatched mlx-lm route.

## Numbers (RX 9070, radeon_icd.json, patched mlx-lm route)

GPU-side per-dispatch ticks (MLX_OMARCHY_GPU_PROFILE, decode steps):

| kernel                          | avg us | n/step | tot/6 steps |
|---------------------------------|--------|--------|-------------|
| PfWide (old equal-head default) | 116.0  | 18     | 12.5 ms     |
| Sg32Fast (new default)          | 37.8   | 18     |  4.1 ms     |

GPU-busy 44.8 -> 34.0 ms per 6 steps (-24%) in the same session;
41-53 us on later captures under varying host load, still ~2-3x below
PfWide.

ABBA tok/s (lm() decode, ctx512, greedy, 4 interleaved legs/arm, one
session, final head 4d7a363+fold-scope fix):

| leg | sg32 (default) | pf (GDN_COALESCED=0) |
|-----|----------------|----------------------|
| 1   | 133.3          | 108.7                |
| 2   | 134.7          | 103.8                |
| 3   | 134.3          | 103.8                |
| 4   | 133.8          | 91.9                 |

median 134.0 vs 103.8 -> +29% e2e (kernel is ~28% of GPU-busy, and this
host is partly host-bound). Earlier sessions ranged +23% to +35%; the
kernel-side -67% and GPU-busy -24% are the load-bearing numbers.

## Parity

- ids_sha identical between default (now Sg32Fast) and env-forced
  Sg32Fast: 6ef70cad0212 (64 tok, ctx512) - sanity that the default
  dispatches the intended kernel.
- vs PfWide (previous default): 128-token greedy run on the history
  prompt: zero divergence. On the essay prompt: first divergence at
  step 17 - a 17.5-vs-17.5 near-tie argmax flip (PfWide top2 both
  17.5; Sg32 17.5/17.375). Max |dlogit| ~0.19, same magnitude as
  PfWide-vs-composed (0.219). Neither fused arm is bitwise vs the
  composed route on RADV; the GQA admission was accepted under the same
  numeric class (identical greedy digest on its sample). The eager
  fold already ran this kernel unconditionally for equal-head shapes on
  the stock mlx-lm path, so its numerics are not new to RADV users.

## Change

- device.h: drop `hk != hv` from the RADV GFX1201 clause of
  `gdn_conv_coalesced_default`; comment updated with measurements.
- test_capability_simulation.cpp: equal-head pin `8,8` flips false->true;
  GQA pins unchanged (16,32 and 8,4 stay true).

## Effect surface

`gdn_conv_coalesced_default` also feeds the `gdn_inproj_ba_fold`
admission check. That fold keeps the prior hk != hv condition on RADV
at its call site (fused_chain.cpp gdn_coal_want) - the equal-head fold
is unmeasured and stays opt-in via the env until measured.

Env escape hatch unchanged: MLX_OMARCHY_GDN_COALESCED=0 restores PfWide.

## Verification commands

- dispatch: MLX_OMARCHY_TRACE_DISPATCH=1 (kernel=805 Sg32Fast x18/step,
  zero CopyGeneralU128 on patched route)
- ids: /tmp/idsctx.py fused 512 under default / GDN_COALESCED=0/1
- GPU ticks: MLX_OMARCHY_GPU_PROFILE=/tmp/gp_final.ndjson + kn table
- ABBA: /tmp/perfab2.py 512 <label> interleaved per arm

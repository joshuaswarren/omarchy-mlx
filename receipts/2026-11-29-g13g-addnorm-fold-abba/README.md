# R65 follow-up: the Add+RMSNorm fold ABBA on G13G — live on main, digest-matched on 4B, ids diverge on 2B

Date: 2026-11-29. Host: jwm1 (13-inch M1, G13G). A = `MLX_OMARCHY_NORM_APPLE=0`
(the fold OFF), B = unset (the fold ON — the default on main). 5 alternating
AB/BA pairs per cell (2B and 4B, ctx512, 64 greedy tokens, `bench_decode.py`,
temp 0), interleaved A B B A / B A A B. Wheels: the installed system wheel
`0.32.4.dev202611271621+aeb462a`, libmlx sha16 `5005f5ccf32dafb5`.

## Headline

**Fusion candidate 1 is already live on G13C/G13G/G14C by default** — the
probe: `MLX_OMARCHY_NORM_APPLE=0` raises the 2B decode from 124 to **172
dispatches/token** (+48 = the two add+norm pairs per layer x 24 layers), and
the default drops them to 124. The R65 chain table's candidate 1 was already
built, landed, and default-on; this ABBA measures it and finds a digested
split.

## Numbers

| Cell | ids A (fold off) | ids B (fold on) | medians A / B | B/A | digest |
|---|---|---|---|---|---|
| Qwen3.8-2B ctx512 | `6d73d6c05e4f30e8` all 5 | `804a0d624dc845ec` all 5 | 47.56 / 47.65 tok/s | +0.2% | **DIVERGE** |
| Qwen3-4B ctx512 | `30ddc7bb600afec5` all 5 | `30ddc7bb600afec5` all 5 | 25.27 / 26.54 tok/s | +5.1% | matched |

- 4B: digest-matched on all 10 legs, the fold +5.1% (the fused kernel wins
  the dispatch saving with zero output change).
- 2B (Qwen3.5 arch, hidden 2048, head_dim 256): **the greedy token ids
  differ between the fold-off and fold-on arms** - the fused
  FastAddRmsNormAppleBF16 is NOT bit-identical to the composed
  add -> rms_norm sequence for this shape class, despite the kernel
  header's bit-exactness argument. Speed is noise-level (+0.2%), so the
  only finding is the numeric divergence.

## Consequence

Main's digest gate (identical tokens required) fails on the 2B cell: the
fold as shipped is a bit-exactness hazard for the Qwen3.5 shape class,
and it is default-on there today. Until the kernel is bit-exact for the
class or the admission is shape-gated, every digest-referencing receipt
run on a Qwen3.5-arch model is measuring a different numeric path when
the apple-norm gate is in its default state.

## Required follow-ups

1. The add-norm pair admission needs a shape-class gate that excludes the
   diverging class (or the kernel fixed to be bit-exact for it) - the same
   treatment the qmm geometry refusals get for non-bit-exact overrides.
2. A digest-matched re-run of this ABBA on the 2B cell after the gate.
3. The per-kernel GPU-time split (the diag-wheel row) is moot for the
   divergence question but still owed for the R65 table's time split.

Raw legs: `/tmp/w7q-r65f-abba/*.out` on jwm1 (20 files, one per leg, the
full bench JSON per leg).

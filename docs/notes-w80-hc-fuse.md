# w80/hc-residual-fuse — fused Qwen4 hyper-connection GatedResidual

Main GO (05:32 CST): fuse the ~80/step GatedResidual chain to cut ~400-480
dispatches/step on Qwen4-35B-A3B-oQ4e-mtp decode. Falsified cheap folds first
(norm fold ~0, compiled gate ~0, env bisect all noise — step is ~1900 small
serial kernels ~5-10us each; only bulk fusion pays).

## Model semantics (mlx_lm qwen4_exp/layers.py GatedResidual)

```
normed = RMSNorm(hyper, weight, eps, group=d)      # [*,hc*d] f32 math, bf16 out
down   = qmm(normed, w_d, s_d, b_d, T, g64, 8bit)  # [*,lowrank+hc]
u      = silu(down[...,:lowrank]/hc)               # [*,lowrank]
up     = qmm(u, w_u, s_u, b_u, T, g64, 8bit)       # [*,hc*d]
mixed  = (sigmoid(up.reshape(hc,d))*normed.reshape(hc,d)).mean(-2)  # [*,d]
inject = 2*sigmoid(down[...,lowrank:]/hc)          # [*,hc]
# caller: hyper = _inject4(hyper.reshape(hc,d), x, inject)
```

Shapes on 35B: d=2048, hc=4, lowrank=256, hc_dim=8192.
Weights: Q8 affine group64, uint32-packed 4xint8/word.
w_d [260, 4096] u32, s/b [260, 128]; w_u [8192, 64] u32, s/b [8192, 4].

## New fast op: mx.fast.hc_residual_mix

`hc_residual_mix(hyper, norm_w, wd, sd, bd, wu, su, bu, lowrank, hc, eps)`
-> (mixed [*,d] bf16, inject [*,hc] bf16)

- patch file patches/mlx-hc-residual-mix.patch: fast.h decl, fast.cpp fn +
  fallback composition, fast_primitives.h class HcResidualMix: Custom,
  python/src/fast.cpp m.def. Applied in scripts/prepare-mlx.sh after
  mlx-gdn-conv-delta.patch.
- eval_gpu in overlay/mlx/backend/omarchy/primitives.cpp — 2 dispatches:
  K1 hc_mix_down_gate.comp then K2 hc_mix_up_combine.comp (Split4 pattern).
- use_fallback: cpu stream or bf16/uint32/Q8g64/affine checks fail, or
  lowrank%64 or d%... grid constraints fail -> compose ops (reference math).

## K1 hc_mix_down_gate.comp — norm + Q8 GEMV + gate epilogue, 1 dispatch

In: hyper[hc*d] bf16, norm_w[hc*d] bf16, wd u32, sd/bd, params{d,hc,lowrank,eps}
Out: normed[hc*d] bf16, u[lowrank] bf16, inject[hc] bf16
Grid: every WG redundantly computes the hc group rsqrt values (reads 16KB,
cheap); writes its slice of normed; computes its share of the lowrank+hc dot
products (each 8192 MACs over Q8 g64 rows); epilogue: o<lowrank ->
u=silu(d/hc); o>=lowrank -> inject=2*sigmoid(d/hc).

## K2 hc_mix_up_combine.comp — Q8 GEMV + combine, 1 dispatch

In: u[lowrank] bf16 (shared), normed[hc*d] bf16, wu u32, su/bu, params{d,hc}
Out: mixed[d] bf16
Grid: each subgroup owns one i in [0,d); computes up[c*d+i] for c in 0..hc-1
(each 256-MAC Q8 g64 dot, lane-parallel over 256 inputs = 8/lane at sg32);
mixed[i] = (1/hc) * sum_c sigmoid(up_c) * normed[c*d+i].

## mlx-lm patch: mlx-lm-qwen4-hc-mix (patches/mlx-lm-0.32 series only
applies to f8160ea4b envs — qwen4_exp exists only there; NOAPPLY elsewhere)

GatedResidual.__call__ -> fast op when QuantizedLinear weights are Q8 g64
affine bf16 and shapes match; else stock path.

## Receipts needed

- doctest: fallback-vs-fused numerical match (see
  overlay/tests/omarchy/test_gdn_conv_delta.cpp pattern)
- jw16: ABBA tok/s + token-ids parity on 35B, wheel provenance
- shader compile: glslc present on this box AND jwm1 wheel build

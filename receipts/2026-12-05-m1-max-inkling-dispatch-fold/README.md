# M1 Max (G13C): fold Inkling NormApply tail + router topk into upstream dispatches

## Summary

`w85-inkling-dispatch-fold` adds three fused kernels that elect a last
workgroup via `atomicAdd` on a ticket and run the downstream pass in-kernel:
`InklingPostAttnConvNormSplitApplySg32BF16` and `InklingPostMlpConvResSplitApplySg32BF16`
fold the NormApply tail, `InklingMoeRouterFusedVec4Sg32F32` folds the router
TopK pass. Default on; `MLX_OMARCHY_INKLING_CONVRES_FUSED=0` and
`MLX_OMARCHY_INKLING_ROUTER_FUSED=0` veto each fold independently.

Correctness fix `909c1b259`: buffers the elected workgroup reads
cross-workgroup (`part_data`, `onorm`/`nn_data`, `scores_data`, `ticket`)
are declared `coherent` — the documented G13 requirement (qmm_vec.comp:
an unqualified declaration produces stale reads).

## Hardware & Environment

- Device: Apple M1 Max (G13C C0), asahi Mesa Vulkan ICD (`asahi_icd.aarch64.json`)
- Kernel: `7.3.0-2-20261110.1-lab-ARCH`
- Wheel: `mlx_omarchy-0.32.4.dev202612050953+fdcdf7643` (sha256 `b7f534521d86...`)
- `scripts/mlx_provenance.py`: `"verified": "match"`
- Model: `~/scratch/w85-xbf16/inkling-mini-trimmed` (Inkling-2-Mini xbf16 graft)

## Commands

```
python -m mlx_lm generate --model ~/scratch/w85-xbf16/inkling-mini-trimmed \
  --prompt "The capital of France is" --max-tokens 128          # fused (default)
MLX_OMARCHY_INKLING_CONVRES_FUSED=0 MLX_OMARCHY_INKLING_ROUTER_FUSED=0 \
  python -m mlx_lm generate ... --max-tokens 128                 # unfused
```

## Result

- Fused vs unfused output is **token-identical** over the generated span
  (generation stopped at 66 tokens on EOS; byte-identical text).
- Kernel dispatches on a 24-token run: fused 39,787 vs unfused 43,387
  (**−8.3%**).
- Decode tokens/sec (single run): fused 46.27 vs unfused 47.12 — parity;
  the fold removes dispatches without regressing speed.

## Notes

- Both veto env vars verified to restore the unfused path with identical output.
- Diagnostic instrumentation used during the bisect (per-kernel reflection
  overrides, fall-through probes) was reverted and is not in this wheel.

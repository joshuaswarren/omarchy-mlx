# w9d: Qwen3.8-2B post-FENCE_CAP dispatch census on G15S - two falsifications, and where the wall actually is

## Claim

Post-FENCE_CAP (`receipts/2026-12-12-w9d-g15s-fence-cap.md`), the
remaining Qwen3.8-2B-4bit cost on G15S (M3 Pro) is dense matvec/GEMM
work, not a foldable state-write or sort cluster. Two named suspects
were measured and falsified cleanly:

- `MLX_OMARCHY_RADIX_ARGSORT=0` (bitonic merge path): pf2048 ABBA
  legs 1173.7/1172.9 vs 1173.4/1172.9 pp tps - 0.0% delta, sha
  `cb47e3f407fe8083` identical on all 4 legs. ArgSortRadixWideBF16 is
  ~20% of prefill *dispatch count* (1064 at pf512, 4256 at pf2048,
  linear in chunks) but immaterial in GPU time.
- `MLX_OMARCHY_KV_DIRECT_MULTITOKEN=1` (producer-direct multi-token
  KV window writes): 1180.7/1172.7 off vs 1184.6/1171.4 on - 0.0%
  delta, sha identical. The CopyGeneralU128/SliceUpdatePairU128
  cluster is already ~1.7% of prefill dispatches (48+30+18 of 5680
  at pf512) because KV_DIRECT covers the decode window and the
  multi-token path is not where time goes either. The comment in
  fused_chain.cpp ("pending combined GPU parity + ABBA") now has its
  ABBA: flat.

## Decode census (per-token, pf32 warm, steps12 - steps4 over 8 steps)

148 dispatches/token on this model at this wheel:

    48.0  QmmVecQ4WordSubgroupBF16R2S16        dense Q4 GEMV projections
    42.0  QmmVecQ4MultiSubgroupBF16R2S16KCONT  dense Q4 GEMV (multi-sg)
    18.0  GatedDeltaDecodeConvNormBF16Pf       GDN conv+norm fused
    12.0  FastNormGatedOnlyAppleBF16           gated norms
     8.0  SdpaDecodeNativeBF16Hd256            decode attention
     6.0  GdnConvDecodeBF16                    GDN short conv
     6.0  SdpaCausalFlashCoopmatBF16Steel      (attention variant)
     6.0  QmmVecQ4ResNormBF16                  fused res+norm GEMV
     1.0  GatherDequantF16 + SdpaVjpReduceBF16 + misc

Q4 dense matvecs = 90/148 (61%) of decode dispatches. Decode is
matvec-bound; the next decode win is a faster dense Q4 GEMV (the
dense coopmat-for-decode-shape work), not a fold.

## Prefill census (pf512 steps=1: 5680 dispatches = 8 FENCE chunks)

    1064  ArgSortRadixWideBF16        router sort   (falsified above)
     576  UnaryVecBF16 \
     465  CastBF16F32    | elementwise soup, ~24% of dispatch count
     184  BinaryVecBF16  | (elementwise gates already screened flat
     146  ElementwiseBF16/            on G15G/G15S env sweeps)
     524  SdpaCausalFlashCoopmatBF16Steel   attention prefill
     288  QmmPrefillCoopmatBF16X32 \
      96  QmmPrefillCoopmatBF16Xbf16FullN | dense coopmat GEMMs
     126+126 GatedDeltaPrefillCoopmat{Hoist,SplitPrep}BF16 |
     288  GatedDeltaPrefillRecur32BF16     GDN chunked recurrence
     ~96  CopyGeneral{BF16,F32,U128}       state writes (small)

Per-chunk count is linear: pf2048 = 21751 ≈ 3.83x pf512. The
coopmat+SDPA+GDN-recurrence block is ~1160/5680 (~20%) of dispatches
and, by elimination of the falsified clusters, where prefill GPU time
concentrates.

## Environment

- Board: Apple M3 Pro (`device_name`: `Apple M3 Pro (G15S B1)`),
  MacLab V2 host (m3pro14), heap 9124708352
- Kernel: 7.3.0-14-1-ARCH, Mesa Borealis 78d870ebcc
- Wheel: `mlx_omarchy-0.32.4.dev202612112302+51ee0bd3c5`, vendored
  patched mlx-lm 0.31.3
- Model: SiddhJagani/Qwen3.8-2B-mlx-4Bit snapshot
  `0867d98bfb174b042d88461c0e7c97b86b34b381`
- Harness: `MLX_OMARCHY_TRACE_DISPATCH=1` + `MLX_DISABLE_COMPILE=1`,
  fd-2 capture counted per run; decode attribution by N-vs-M step
  differencing (the [rtmod] trace flushes at exit, so per-token
  markers do not interleave - noted for future census runs).
- Timing legs: same `run_leg.py` as the fence-cap ladders, cap 512.

## Boundaries

- These are dispatch counts plus end-to-end ABBA falsifications, not
  per-kernel GPU times: the canonical wheel lacks the
  MLX_OMARCHY_GPU_PROFILING build. A timed profile would firm up the
  prefill attribution; the ABBA results stand on their own.
- Counts are for this model/part/wheel only.

## Conclusion

No env-level >10% remains on G15S post-FENCE_CAP. The next structural
wall is the dense coopmat GEMV/kernel path itself (61% of decode
dispatches; the dominant prefill compute block) - a kernel project,
not an admission.

# w9d: Qwen3.8-2B post-FENCE_CAP dispatch census on G15S - falsifications, and where the wall actually is

## Claim

Post-FENCE_CAP (`receipts/2026-12-12-w9d-g15s-fence-cap.md`), the
remaining Qwen3.8-2B-4bit cost on G15S (M3 Pro) is dense Q4
matvec/coopmat work, not a foldable state-write or elementwise
cluster. Three named suspects measured:

- `MLX_OMARCHY_RADIX_ARGSORT=0` (bitonic merge path): pf2048 ABBA
  legs 1173.7/1172.9 vs 1173.4/1172.9 pp tps - 0.0% delta, sha
  `cb47e3f407fe8083` identical on all 4 legs. Flat.
- `MLX_OMARCHY_KV_DIRECT_MULTITOKEN=1` (producer-direct multi-token
  KV window writes): 1180.7/1172.7 off vs 1184.6/1171.4 on - 0.0%
  delta, sha identical. The CopyGeneralU128/SliceUpdatePairU128
  cluster is 10.1% of prefill *dispatch count* (524+48 of 5680 at
  pf512), but the multi-token direct path moves no wall time. The
  comment in fused_chain.cpp ("pending combined GPU parity + ABBA")
  now has its ABBA: flat.
- `MLX_OMARCHY_QMM_GEOM` decode geometry screen (pf128/gen128
  4-pair ABBA, all legs sha `2d3400e59af62864` identical):
    - default (`2x16`): gen_tps 99.3/99.4/102.1/102.1, median 100.75
    - `2x8w2`:          gen_tps 103.6/104.6/104.5/104.6, median 104.55
      = **+3.8% decode, bit-exact** - real direction, under the 5%
      admission bar
    - `2x16w2`, `2x16kcont` (2-leg screen, gen64): +3.3%, +0.7% -
      also under bar
  No alternative geometry clears the bar on G15S; the default is
  within ~4% of the best variant measured.

## Decode census (per-token, pf32 warm, steps12 - steps4 over 8 steps)

148 dispatches/token on this model at this wheel:

    48.0  QmmVecQ4MultiSubgroupBF16R2S16   dense Q4 GEMV projections
    42.0  QmmVecQ4ResNormBF16              fused res+norm Q4 GEMV
    18.0  GatedDeltaDecodeConvNormBF16PfWide  GDN conv+norm fused
    12.0  FastRopeNormAppleBF16            rope+norm
     8.0  QmmVecGreedyBF16                 sampling GEMV
     6.0  CopyGeneralU128                  KV/state writes
     6.0  SdpaDecodeNativeBF16Hd256        decode attention
     6.0  QmmVecQ4OutgateResNormBF16       outgate fused GEMV
     1.0  GatherDequantBF16 + FastRmsNormAppleBF16

Q4 dense matvecs = 104/148 (70.3%) of decode dispatches
(MultiSg 48 + ResNorm 42 + Greedy 8 + OutgateResNorm 6). Decode is
matvec-bound; the next decode win is a faster dense Q4 GEMV, not a
fold and not a geometry swap.

## Prefill census (pf512 steps=1: 5680 dispatches = 8 FENCE chunks)

    1064  QmmPrefillCoopmatBF16Xbf16FullN   dense coopmat GEMM (18.7%)
     524  CopyGeneralU128 \                  KV/GDN state writes,
      48  SliceUpdatePairU128/               10.1% of count, ABBA flat
     288  QmmPrefillCoopmatM16BF16X32 \
      96  QmmPrefillCoopmatM16BF16Xbf16FullN | dense coopmat GEMMs:
      40  MatmulF32CoopmatQkBF16             | 1528/5680 = 26.9%
      40  MatmulF32CoopmatPvBF16            /
     126+126 GatedDeltaPrefillCoopmatSplit{Prep,Walk}BF16  GDN split
     576  ElementwiseLiteF32 \
     465  CastBF16F32         |
     368  FastAddRmsNormAppleBF16 |
     288  FastNormGatedBF16   | elementwise/cast/norm soup,
     184x3 Binary/Unary/SwigluBF16 | ~46% of dispatch count
     146  ElementwiseBF16      | (elementwise env gates already
     144x3 ConvDw1d/Silu/FastNormGatedOnlyBF16 | screened flat)
     112  FastRopeNormAppleBF16/
      96  QmmVecQ4MultiSubgroupBF16R2S16 + 84 QmmVecQ4ResNormBF16
         (single-row Q4 paths inside prefill)

Per-chunk count is linear: pf2048 = 21751 ≈ 3.83x pf512. The dense
coopmat GEMM block is ~27% of dispatches and the state-write block
~10%; everything else is small-kernel soup whose env gates are
already screened.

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
- Kernel-name map decoded against the wheel's own
  `include/mlx/backend/omarchy/compute.h` enum (the worktree header
  differs - an earlier draft of this receipt mislabeled the top
  prefill dispatcher and the decode pair from the stale map).
- Timing legs: same `run_leg.py` as the fence-cap ladders, cap 512.

## Boundaries

- These are dispatch counts plus end-to-end ABBA falsifications, not
  per-kernel GPU times: the canonical wheel lacks the
  MLX_OMARCHY_GPU_PROFILING build. A timed profile would firm up the
  prefill attribution; the ABBA results stand on their own.
- Counts are for this model/part/wheel only.
- The `tools/q4-bw-bench` standalone harness cannot reproduce the
  production pipelines on this driver: `vkCreateComputePipelines`
  returns VK_ERROR_UNKNOWN for the same SPIR-V production runs,
  even with bf16/16-bit-storage/int8/scalar-block-layout features
  chained and the trimmed 16-binding layout. Per-shape GPU-time
  attribution needs the in-tree profiling build.

## Conclusion

No env-level >10% remains on G15S post-FENCE_CAP. Decode is ~70%
dense Q4 matvec by dispatch count and the best measured geometry
variant (2x8w2) is +3.8% bit-exact - under bar. The next structural
wall is the dense Q4 GEMV/coopmat kernel implementation itself -
a kernel project, not an admission or a geometry swap.

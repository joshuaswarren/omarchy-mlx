# w80: decode CastBF16F32 elimination (Main task, 2026-12-06)

## Profile (jw16, Qwen4-35B-A3B-oQ4e-mtp, ~700 ctx, MTP verify S=4)
- ~61 CastBF16F32 + ~11 CastF32BF16 per tok; ~1728 dispatches/tok total.
- Dominant: ~38-40 QmmPrefillCoopmat*X_F32 dispatches/tok, each preceded by
  an INTERNAL cast pass: eval_gpu casts bf16 x -> f32 buffer, then runs
  X_F32 coopmat kernel. Bit-identical X_BF16 twins exist in shader and
  are ALREADY BUILT: qmm_coopmat_xbf16_fn*, m16_xbf16_fn*, CMAT16 family.
- MoE combine `sm(bf16) * w(f32) .sum(-2) .astype(bf16)` = ~43/tok
  CastBF16F32 + f32 mul + f32 sum + CastF32BF16 (~170 dispatches/tok).
  `mx.fast.inkling_moe_combine` exists; kernel used fma (skipped product
  rounding) -> 9/1.3M word diffs vs composed chain. FIXED in shader:
  precise mul + separate add (stock sum is sequential over k, verified).
- Tail: Add-cast ~16/tok (f32 HC-stream residual adds), Divide/Negative
  ~8/tok, MatmulDirectF32Nn 3.2/tok (QSA indexer f32 matmul).

## Plan
1. inkling_moe_combine precise fix + mlx-lm patcher for SparseMoeBlock.
2. QmmPrefillCoopmat: route bf16 x to xbf16 blobs, skip cast pass.

## Implemented (branch w80/decode-cast-elim, head d8353555c on merged main)
- 12 staged-x Q8 coopmat twins in CMake (X_BF16 + OUT_BF16, QBITS=8,
  QGROUP 64/32/128, plain+m16, fn+non-fn). glslc+glslang clean.
- compute.cpp: includes + blob cases for the 12.
- primitives.cpp: xbf16_staged admits bits_==8 (groups 32/64/128,
  full_n or not); staged pick extended to select the Q8 twins.
  Kill switch unchanged: MLX_OMARCHY_QMM_XBF16=0 -> cast+direct route.
- inkling_moe_combine.comp: precise mul + separate add in both loops
  (stock multiply->sequential-sum rounds each product to f32 first;
  fma skipped that rounding -> 9/1.3M word diffs, now 0 expected).
- scripts/patch-mlx-lm-qwen4-moe-combine.py wired into
  apply-mlx-lm-patches.sh; applied to jw16 venv (kill switch
  MLX_OMARCHY_MOE_COMBINE=0).
- verify script: ~/scratch/w80/verify_cast_elim.py -> jw16:/tmp/.
- jwm1 DOWN (another lane rebooted it); wheel building natively on
  jw16 worktree ~/scratch/w80-cast-elim (10 cores, tmux w80castbuild,
  log /tmp/w80-ce-wheel.log).

## Still open after this round
- Masked-SDPA composed f32 path: ~35+ dispatches/tok at short context
  (fused HD256 split-K only engages k_len>=320; below that the masked
  route composes f32 matmul+softmax). Needs its own kernel family.
- Add-cast ~16/tok (f32 HC residual adds), Divide/Negative ~8/tok,
  MatmulDirectF32Nn ~3/tok (QSA indexer) — smaller families.

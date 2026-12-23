# RTX 5060 Ti dispatch-fusion / host-submission screen — all candidates negative

Date: 2026-12-12. Lane: w7Z. Host: jw16 (Linux, NVIDIA GeForce RTX 5060 Ti 16 GB eGPU
over Thunderbolt, driver 620.73.04, nvidia ICD pinned via VK_DRIVER_FILES +
MLX_OMARCHY_FOREIGN_ICD, MLX_DISABLE_COMPILE=1).
Wheel: 0.32.2.dev202612120154+diag.ea2d663be built on-box at main ea2d663be
(provenance `verified=match` on every leg). Coordination: /tmp/m1-gpu-5060.lock
(Arc B60 on renderD129 runs its own lock/device; legs interleave through the
5060 lock only).

## Premise and census

PR #2213 (+37.4% decode / +59.5% prefill) found 2B decode ~44% host-bound over
TB4. Steady-state dispatch census on the +diag.ea2d663be wheel (28-token window,
tools/profile_decode_driver.py + analyze_decode_profile.py):
wall 8.47 ms/tok, GPU 3.71 ms/tok, gpu_busy 0.443, **148 dispatches/token,
2 submits/token** (post-#2213 batch-work row). ~30 µs host emit per dispatch
is the residual bottleneck; the remaining small-op chains are:

| chain | disp/tok | note |
|---|---|---|
| QmmVecQ4OutgateResNormBF16R2S8W2 | 42 | already fused (outgate+resnorm+QMV) |
| QmmVecQ4 WordSubgroup/Multi GEMVs | 42 | weight GEMVs, already fast kernels |
| QmmVecGreedyBF16 stages 0-7 | 7-8 | lm_head argmax; stage1 alone ~0.83 ms |
| GatedDeltaDecodeState + Conv | 24 | 3.3 µs / 0.7 µs each — tiny GPU, ~30 µs emit |
| FastRopeNormApple x2 | 12 | per-layer rope+norm |
| SdpaDecodeOnlineRope + Native | 12 | Hd256 gated-attention pair |
| SliceUpdatePairU128 | 6 | KV write |

## Screens (all 4-pair ABBA decode on Qwen3.8-2B-4bit, greedy ids_sha256_16
`a1650247475eb967` identical on every arm of every screen)

| screen | arm | median tok/s | verdict |
|---|---|---|---|
| MLX_OMARCHY_GREEDY_FUSE 1 vs 0 | ~160 vs ~207 | **-22%** — fused 3-stage argmax serializes GPU-side (merged stage's last WG runs the epilogue inline = implicit grid barrier); emit savings lose to GPU serialization on Blackwell |
| MLX_OMARCHY_GDN_DECODE_COALESCED 1 vs 0 | ~206.9 vs ~206.9 | wash — coalesced Sg32 GDN decode (default on Apple parts, +6.4% stacked on RADV GFX1201) is a no-op or parity on the 2B's PfGqa route |
| MLX_OMARCHY_SDPA_ONLINE_ROPE_SPLIT 4 vs 1 | ~206.4 vs ~207.0 | wash — SDPA online-rope is ~4% of GPU time; split-K can't move host-bound decode |
| MLX_OMARCHY_SDPA_OUTGATE 1 vs 0 | ~199.0 vs ~206.8 | **-3.5%** — the fused outgate epilogue engages (ids identical) but loses on Blackwell where RADV GFX1201 measured +9.0% |
| MLX_OMARCHY_QMM_FAST_ONLY 1 vs 0 | ~205.8 vs ~206.8 | wash |
| MLX_OMARCHY_VOCAB_TAIL_CHUNKED 1 vs 0 | ~205.5 vs ~205.9 | wash |

Earlier same-session screens (full context in
receipts/2026-12-12-w7z-rtx-5060ti-batch-work-20000.md): SDPA_FLASH_NAX (Hd256
flash already the default route — arming the env forced Hd128 which refused on
caps and fell back to composed Matmul+Softmax), GATHER_QMM_COOPMAT16 -56%,
GATHER_MM_COOPMAT16 / MATMUL_NAX_BF16 wash, GREEDY_WORD wash, MULTI_R2S32
(known-defective build) skipped, SWIGLU_R2S32 ~+2% noisy, RESNORM_VEC4
inconclusive under contention.

## Conclusion

The 148-dispatch/token census is already dominated by fused kernels; the
remaining fusable surface needs NEW kernels (a fused GDN conv+state decode
kernel would cut ~24 dispatches/token; a single-pass argmax over computed
logits would cut the 7-stage greedy chain) or driver-level emit reduction
(command-buffer reuse / indirect dispatch), not route screens. Every
pre-existing fusion knob screened negative or flat on Blackwell — the
per-dispatch host emit, not dispatch count alone, is the binding term, so
partial fusions that add GPU-side serialization lose.

Bit-exactness held on every leg (greedy ids_sha256_16 identical arms vs arms).
No code change survives the screen; this receipt records the evidence against
re-screening the same knobs on this part.

## Appendix — steady-state per-layer dispatch sequence (submit 926, +diag.ea2d663be)

The 2B decode super-period repeats every ~23 dispatches: 3 GDN layers + 1
gated-attention layer; 24 layers total = 18 GDN + 6 attention + lm_head chain.

GDN layer (x18, 5 dispatches):

    QmmVecQ4MultiSubgroupBF16R2S16W2UpfrontFast3M   (qkv in-proj GEMV)
    GatedDeltaDecodeStateBF16                      (bf16-state delta step —
        it IS the main kernel: h0 bf16 swaps the variant in at
        primitives.cpp:26330 switch, not a companion dispatch)
    QmmVecQ4OutgateResNormBF16R2S8W2               (fused outgate+resnorm QMV)
    QmmVecQ4WordSubgroupBF16R2S16W2FastMidsbB1     (o_proj GEMV)
    QmmVecQ4OutgateResNormBF16R2S8W2               (second fused QMV)

Attention layer (x6, 6 dispatches):

    SdpaDecodeOnlineRopeSg32BF16Hd256Fast          (fused online-rope SDPA)
    FastRopeNormAppleBF16 n=2                      (k norm+rope)
    FastRopeNormAppleBF16 n=8                      (q norm+rope)
    SliceUpdatePairU128                            (KV cache write)
    SdpaDecodeNativeBF16Hd256                      (native tail)
    GatedDeltaDecodeConvBF16PfGqa                  (qk causal-conv for the
        gated-attention path — NOT a GDN-state consumer)

Correction to the "fuse conv+state" premise: on this model the Conv and State
kernels live on DIFFERENT layer types — there is no per-layer conv+state pair
to merge. The fusable same-layer surfaces that remain are:
  (a) the two OutgateResNorm QMVs + WordSubgroup GEMV sandwich in the GDN
      block (three separate n<=192 QMV dispatches on adjacent inputs),
  (b) the FastRopeNorm n=2 + n=8 pair in the attention block (same kernel,
      two sizes, sequential on the same stream),
  (c) State+Multi inside one dispatch (different op classes — hard).

## Additional geometry/route screens (same wheel, ids identical all arms)

| screen | arm med vs base | verdict |
|---|---|---|
| MLX_OMARCHY_GDN_SG32_FAST=1 | ~206 vs ~206 | wash — BMG's 103->50.7us conv+norm kernel gated off by the 2B's non-pow2 GQA shape |
| MLX_OMARCHY_GDN_DVSPLIT=1 | ~206 vs ~206 | wash |
| MLX_OMARCHY_QMM_GEOM=2x16w2 | ~145 vs ~206 | **-30%** — halves QMV dispatch count (~-45/tok) yet LOSES: wider workgroups add GPU time while the GPU already idles 56%. Definitive evidence that on this host-bound part, per-dispatch GPU cost — not count — dominates the residual wall time |

The 2x16w2 negative closes the loop: with the batch-work row landing, GPU-side
efficiency — not dispatch count — is what limits further gains on Blackwell;
fusions that buy dispatches at the price of GPU serialization lose.

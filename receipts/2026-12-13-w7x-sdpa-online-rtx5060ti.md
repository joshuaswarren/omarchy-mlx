# RTX 5060 Ti: enable SdpaDecodeOnline (dense-KV decode SDPA) — +45% to ~3x e2e

Date: 2026-12-13. Lane: w7X. Part: NVIDIA GeForce RTX 5060 Ti
(proprietary driver 620.73.04, Blackwell, eGPU over Thunderbolt on a
16-inch M1 Max host). Model: Qwen3.8-9B-mlx-4Bit (hybrid: 24 GDN + 8
full-attention layers, head_dim 128, bf16 activations, dense KV).

## Finding

`GPU_PROFILE` per-dispatch capture (diag wheel `+diag.58debd3c`,
`tools/profile_decode_driver.py` + `tools/analyze_decode_profile.py`,
24-token window at ctx 8192) shows dense-KV decode SDPA decomposed to
scalar `MatmulF32` gemv on NVIDIA:

| kernel | disp/token | GPU ms/token | GB/s |
|--------|-----------:|-------------:|-----:|
| MatmulF32 (ScaledDotProductAttention prim) | ~16 | ~7.0 | 87 |
| CopyGeneralU128 | ~26 | ~5.2 | — |
| QmmVecQ4SwigluBF16R2S16W2Fast | ~32 | ~4.2 | 193 |
| QmmVecQ4ResNormVec4BF16R2S16W2Fast | ~56 | ~3.1 | 326 |

The 16 F32 matmuls/token are the 8 full-attention layers' QK^T
(score-matrix `n` ≈ 131,072–131,456 elems, growing +16/token with
k_len) and PV (n=4096). The `SdpaDecodeOnline` one-dispatch
online-softmax kernel exists and satisfies every device gate on this
part (subgroup 32, 1024-thread wg, 16.6 KB shared) — it was simply
never defaulted: `sdpa_online_max_keys()` had no NVIDIA entry
(returns 0).

## ABBA (e2e `sealkv_e2e.py`, bf16, greedy temp=0, 4 warm + 32 timed)

Interleaved legs, `MLX_OMARCHY_SDPA_ONLINE=1` vs unset, diag wheel
`+diag.58debd3c` (profiling inert — `MLX_OMARCHY_GPU_PROFILE` unset;
matched arms on one binary). RTX pinned via
`VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json` +
`MLX_OMARCHY_ALLOW_NON_APPLE=1` (unpinned picks packaged Borealis /
M1 Max iGPU — measured that trap earlier this session).

| ctx | dflt tok/s | online tok/s | Δ | token digest |
|----:|-----------:|-------------:|--:|:------------|
| 2048 | 53.69 / 53.71 | 77.88 / 78.15 | +45.3% | `e45271c689f6` |
| 8192 | 35.53 / 22.27* | 74.06 / 73.54 | +108% | `fbb9f471a202` |
| 16384 | 17.13 / 23.09 | 68.71 / 53.88 | ~3x | `53b2749f7239` |

All digests byte-identical across arms at each ctx, and identical to
the digests recorded by the SealKV Phase-2B legs earlier today — the
online route is greedy token-exact on this part.

\* dflt leg 2 @8K (22.27) sampled a transient ~22.5 tok/s mode this
host has shown twice today (once traced to a co-tenant B60 bench
sharing the Thunderbolt chain, once with no visible co-tenant). Both
online legs exceed every uncontended dflt leg; the conclusion does
not depend on the outlier.

The win grows with k_len (the decomposed path is O(k_len) F32 gemv;
online is one coalesced pass): no crossover inside the measured
range. Cap 17408 = 16K ctx + 1K generation headroom; extend after
measuring longer contexts. HD=256 unmeasured on this part (cap 0).

## Correctness

Same digest on both arms at all three depths; the kernel is already
gated against a float64 reference in `test_sdpa_split.cpp` per the
route's comments, and is the default on BMG below 3071 keys and
multiple Apple parts. This change only admits `"RTX 5060 Ti"` to the
same route below 17408 keys.

## Files

- `overlay/mlx/backend/omarchy/device.h` — `sdpa_online_max_keys`:
  add `RTX 5060 Ti` → HD=128 cap 17408.
- `tests/test_rtx5060ti_sdpa_online.py` — selector regression test
  (same source-inspection pattern as `test_g16s_sdpa_online.py`).

## Not done / follow-ups

- No release-wheel rebuild + rerun of the branch head (the measured
  forcing env `MLX_OMARCHY_SDPA_ONLINE=1` exercises the identical
  dispatch; the patch only changes the default `max_keys` lookup, and
  `MLX_OMARCHY_SDPA_ONLINE_MAX_KEYS` remains as a live override).
- CopyGeneralU128 (~26 copies/token, ~5.2 ms GPU/token) is the next
  ranked target on this part.
- The transient ~22.5 tok/s mode deserves its own look (recurs on
  multi-minute timescales, not thermal, not link — Gen4 under load
  confirmed).

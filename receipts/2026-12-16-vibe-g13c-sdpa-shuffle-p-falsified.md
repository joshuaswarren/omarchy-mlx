# G13C (16-inch M1 Max): SDPA_SHUFFLE_P twin (#2473) falsified — wash at ctx512, −2.8% at ctx≤256; NOT enabled on G13C

Lane: vibe-jw16-m1max (RSI-1 #12799). Host: jw16mbp1-linux (Apple M1 Max, G13C C0, 32 GPU cores, 64 GB), Borealis/asahi ICD (packaged `honeykrisp_icd.aarch64.json`, mesa git `a47a8a6766`), Linux `7.3.0-6-2-egpu-ARCH`. All runs under `flock /tmp/m1-gpu.lock`, `MLX_DISABLE_COMPILE=1`, model `mlx-community/Inkling-2-Mini-4bit` @ snapshot `9c0e2960609ba7cb40daf92c6f7bf8ed56e1dd62`, greedy.

Source: origin/main `d368394407` (post-#2473/#2474). Wheels built on jw16 from a detached worktree `~/wt-g13c-p0`:
- release `mlx_omarchy-0.32.4.dev202612160912+d368394-cp314-cp314-linux_aarch64.whl` (sha256 from build receipt)
- diagnostics `mlx_omarchy-0.32.4.dev202612160910+diag.d368394-...whl`
- venv `~/.venvs/g13c-p0` (mlx-lm 0.31.3 + `scripts/apply-mlx-lm-patches.sh` RECORD-OK; pytest added)

## Mandatory first profile (diag wheel, `MLX_OMARCHY_GPU_PROFILE` + `AGX_MESA_DEBUG=shaders,shaderdb` compile stats)

`scripts/profile_generate.py` 128 tokens @ prompt 506 tok, and `tools/profile_decode_driver.py` 64 tokens + `tools/analyze_decode_profile.py`. Decode window: 113,937 dispatches / 127 inter-token intervals, steady wall 36.225 ms/tok, GPU busy 0.958 (diag barriers inflate; shares are the signal).

Top decode kernels (ms/tok, diag, non-gather non-word): InklingMessageGatePreDownR2Vec4Sg32BF16 2.33, SdpaDecodeSplitMsP1R3BF16Hd128 2.13, InklingRmsNormCastVec4Sg32BF16 1.95, InklingMoeRouterFusedVec4Sg32F32 1.88, InklingMessageGatePostR64Vec2Sg32F32 1.88, DepthAttentionNormVec4ApplyFoldRecomputeSg32BF16 1.38, DepthAttentionVec4ApplyFoldRecomputeSg32F32 1.27, SdpaDecodeSplitMsP2BF16Hd128 1.19, InklingQkvrNormSg32KvConvBF16 1.12, DepthAttentionVec4Sg32F32 0.77. Excluded per lane rules: GatherQmmNvfp4 cluster 8.3 ms/tok (#2468 local optimum), QmmVecQ4Word* cluster ~4.4 ms/tok (#2472 wash).

**Zero `SdpaDecodeSingleMs*` dispatches at ctx 506+128** (k_len 634 > 256): the entire SDPA decode runs `SdpaDecodeSplitMsP1R3BF16Hd128` + `SdpaDecodeSplitMsP2BF16Hd128`, so the #2473 `SDPA_SHUFFLE_P` twins never fire at the standard ctx512 protocol. `SdpaDecodeSingleMsSelfNormBF16Hd128` fires only at short ctx (~200-token prompt: 960 dispatches / 6 tokens).

AGX `CS shader:` stats (compile order == first-dispatch order, all 0:0 spills:fills): SdpaDecodeSplitMsP1R3 1646 instrs / 111 gprs / 896 thr / 11.9 KB; InklingMoeRouterFusedVec4Sg32F32 818 / 127 / 832; DepthAttention* 175 gprs / 576 thr; InklingMessageGatePreDownR2Vec4 599 / 95 / 1024; SdpaDecodeSplitMsP2 692 / 75 / 1024; InklingRmsNormCastVec4 not in top-45 by code. No spill/occupancy cliff to attack.

## ABBA 1 — standard ctx512 protocol (release wheel, 8-leg interleaved ABBAABBA, 128 tokens, 506-token raw prompt)

A = default (no env), B = `MLX_OMARCHY_SDPA_SHUFFLE_P=1`, via `scripts/bench_decode.py --wheel <release wheel>`:

| leg | A tok/s | B tok/s |
|----|--------|--------|
| 1/2 | 49.7637 | 49.7695 |
| 3/4 | 49.3340 | 49.8233 |
| 5/6 | 49.7470 | 49.7655 |
| 7/8 | 49.7982 | 49.4786 |

A median 49.756 / mean 49.634; B median 49.768 / mean 49.709 → **wash (+0.02% median, inside noise)**. Every leg `ids_sha256_16 = 19cf612720c223e5` → 0-ULP. Wash is expected: no SingleMs kernel dispatches at k_len 634, so both arms run identical kernels.

## ABBA 2 — short ctx where SingleMs fires (~200-token prompt, 48 tokens, k_len ≤ 248)

| leg | A tok/s | B tok/s |
|----|--------|--------|
| 1/2 | 51.1142 | 48.6514 |
| 3/4 | 51.3164 | 50.0474 |
| 5/6 | 52.0389 | 50.1478 |
| 7/8 | 50.3511 | 49.5799 |

A median 51.224 / mean 51.180; B median 49.817 / mean 49.607 → **B slower −2.8% median, 4/4 legs A > B**. Every leg `ids_sha256_16 = 67e39cec7867e88b` → 0-ULP (the shuffle twin is bit-exact on G13C, as on BMG).

## Verdict

`MLX_OMARCHY_SDPA_SHUFFLE_P=1` does **not** win on G13C Honeykrisp: wash at the ctx512 protocol (kernel never dispatched) and a −2.8% e2e loss where it does fire (subgroupShuffle costs more than the s_p shared array + barrier on AGX — the opposite of BMG's +1.0% in #2473). `sdpa_shuffle_p_default_part()` therefore keeps G13C **off**; the llvmpipe / `subgroup_size != 32` refusal is untouched. No code change in this PR — receipt only. Next-lever hunt on this profile: every remaining SDPA/GDN/ROUTER/RESNORM kernel is already at its default-on measured optimum on G13C (gdn_*_coalesced/f32a/sg32fast, resnorm vec4, router fused topk, message-gate R2Vec4/R64Vec2 all default-on for G13C; `sdpa_split_qrope` measured negative on G13C, `MLX_OMARCHY_MG_PREDOWN=pair` −30.4% per w85) — no default-on 0-ULP win found this round.

## Gates (clean origin/main d368394 tree, jw16 venv)

- `python3 proofs/verify_pin.py` → `11 source pins match`
- `python3 scripts/ci/fused_parity_gate.py check` → exit 0 (`51 gated kernels, 4 tolerances, 151 unverified`)
- `python3 -m pytest tests/test_fused_parity_gate.py tests/test_omarchy_syntax_check.py -q` → 30 passed
- `python3 -m pytest tests/test_inkling_conv_sdpa_decode.py tests/test_inkling_moe_router_fused_batch.py tests/test_inkling_mg_post_norm_r64_vec2.py tests/test_inkling_qkvr_conv_norm_verify.py -q` → 17 passed
- `python3 -m pytest tests/test_mlx_lm_inkling2_mtp.py tests/test_mlx_lm_inkling2_load.py -q` → 13 passed, 1 failed (`test_mtp_fused_conv_multi_round_rewind_identical_to_greedy`: "fused conv inkling_short_conv was not invoked for L>1 MTP verify" — dispatch-count assertion; pre-existing on the untouched tree in this venv, unrelated to this receipt)

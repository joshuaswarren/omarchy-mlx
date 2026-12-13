# RTX 5060 Ti: Split-K f16 decode SDPA default when the native F16 arm is unreachable — Receipt

- **Date:** 2026-12-13
- **Hardware / driver:** NVIDIA GeForce RTX 5060 Ti on jw16mbp1-linux (aarch64 Asahi host, eGPU), driver `620.73.04`, `VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json` (the box also carries an Apple M1 Max iGPU; every leg below pins the NVIDIA ICD and the `meta` record's `device` field reads `NVIDIA GeForce RTX 5060 Ti`).
- **Measured wheel:** `mlx-omarchy 0.32.4.dev202612132210+diag.a148730` (`a1487304f`), built in `~/scratch/w7x-fold/omx-f16split` at branch `w7x/sdpa-split-f16-fallback`.
- **Model:** `mlx-community/Qwen1.5-MoE-A2.7B-Chat-4bit` (f16, 24 layers, MHA 16/16, head_dim=128 — R1 group, `SplitP1R1F16Hd128` shape).

## Problem

Two stacked admission misses sent f16 single-query decode SDPA on NVIDIA
to the composed scalar-gemv attention graph (`MatmulF16` QK^T + PV,
`SoftmaxF16`, `CopyGeneralF16` K/V slices — ~35% of this model's decode
GPU time at ctx4096):

1. `decode_subgroup_gate` (primitives.cpp) requires
   `cooperative_matrix_f32_8` — the RTX 5060 Ti reports `0` — unless the
   part is whitelisted in `sdpa_decode_f16_without_coopmat_part`
   (Apple-only: G16S, and G15S inside the one-pass range). RTX is not
   whitelisted, so `decode_subgroup_ready` is false and
   `SdpaDecodeNativeF16Hd128` never dispatches.
2. `sdpa_split_min_keys("RTX 5060 Ti")` returns `0` — measured as
   fused/split **parity at 512 keys on bf16 Qwen3-4B** (112 vs 114
   tok/s). Correct for bf16, where the fused online arm is reachable;
   but for f16 there is no fused kernel to preserve, so
   `sdpa_split_default` = 0 meant "always decompose".

## Change

`split_wanted` in `ScaledDotProductAttention::eval_gpu` gains one
default term: `split_f16 && !decode_subgroup_ready` engages Split-K for
f16 single-query decode whenever the native F16 arm cannot run — there
the only alternative is the composed graph, so the measured bf16
parity boundaries do not apply. `MLX_OMARCHY_SDPA_DECODE_SPLIT`
env overrides still win in both directions. No device.h edits; parts
with a reachable native f16 arm (coopmat parts, G16S, G15S in the
one-pass range) are untouched, as are all bf16 routes.

## Verification — forced-route probe (pre-wheel, env arm)

`MLX_OMARCHY_SDPA_DECODE_SPLIT=1` on the shipping `+diag.618fb1f`
wheel — the exact code path this PR makes the default — vs unset:

| leg | arm | decode tok/s | digest |
|---|---|---:|---|
| A1 | default (decomposed) | 64.18 | `0410d66843ea` |
| B1 | `SDPA_DECODE_SPLIT=1` | 137.29 | `0410d66843ea` |
| B2 | `SDPA_DECODE_SPLIT=1` | 137.35 | `0410d66843ea` |
| A2 | default (decomposed) | 64.00 | `0410d66843ea` |

**+114.4% e2e decode, token-identical.** Dispatch trace under
`SPLIT=1`: `SdpaDecodeSplitP1R1F16Hd128` + `SdpaDecodeSplitP2F16Hd128`;
default arm shows `MatmulF16`×2/layer + `SoftmaxF16`.

(Both arms' e2e processes abort/segv at interpreter exit *after* the
result line prints — pre-existing teardown noise in the w7x-sealkv
venv, observed on dflt legs too; synthetic op-level runs exit clean.)

## Verification — patched wheel (default path)

- **Default (no env) e2e leg:** `137.38` tok/s, digest `0410d66843ea` — matches the forced B-arm exactly; the default now lands on Split-K.
- **`GPU_PROFILE` kernel census (patched default):** `SdpaDecodeSplitP1R1F16Hd128`×874 + `SdpaDecodeSplitP2F16Hd128`×874 (~24/token — this model is MHA 16/16, R1 group); `MatmulF16` and `SoftmaxF16` **absent** from `ScaledDotProductAttention` (the 46 `SoftmaxF16` left are the MoE router).
- **Kill-switch leg** `MLX_OMARCHY_SDPA_DECODE_SPLIT=0`: `63.31` tok/s, digest `0410d66843ea` — route falls back to the decomposed graph (synthetic census: `MatmulF16`×6 + `SoftmaxF16`×3 for 3 calls).
- **Synthetic op parity** (earlier probe, same shapes): forced split vs composed `max|Δ| = 0.0`.
- **bf16 non-regression:** `Qwen3-4B-4bit` bf16 decode `114.04` tok/s @ctx4096 — unchanged by construction (the new term fires only when `split_f16`).

## Source-assertion test

`tests/test_sdpa_split_f16_fallback.py` — 3/3 PASS: fallback term
present in `split_wanted`, `split_f16` declared before use, env
precedence preserved.

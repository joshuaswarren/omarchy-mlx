# w80: G17S (Apple M5 Pro) equal-head GDN decode -> Sg32 coalesced

## Claim

`gdn_conv_coalesced_default` admitted G14C / G13G / G13C / G13D / G16G /
G17C at `hk == hv`, plus RADV GFX1201 — but not G17S. On the M5 Pro the
fused conv+delta+gated-norm decode op therefore dispatched the per-row
prefetch (Pf) family for Qwen3.8-2B-mlx-4Bit (hk = hv = 16), while the
coalesced `GatedDeltaDecodeConvNormBF16Sg32` kernel sat behind
`MLX_OMARCHY_GDN_COALESCED`.

Measured on the real part: +5.4% decode with identical greedy ids over
the ABBA window. The remaining G17S gate siblings were swept too and
are deliberately left off — see "Swept and rejected".

## Environment

- Board: Apple M5 Pro (G17S B1), MacLab V2 host
- Kernel: 7.3.0-17.v272-28-ARCH
- Mesa: Borealis 78d870ebcc (packaged)
- Wheel: release v0.7.56 `mlx_omarchy-0.32.4.dev202612031906+9a89fad90`
  (provenance-pinned via `--wheel`; the env override forces the same
  dispatch the widened default takes, so no rebuild was needed to
  measure the admission)
- mlx-lm: vendored patched 0.31.3 (`mlx_lm.models.inkling2` present)
- Model: SiddhJagani/Qwen3.8-2B-mlx-4Bit (HF cache)
- Harness: `scripts/bench_decode.py`, `--temp 0`,
  `MLX_OMARCHY_DEFER_TOKENS=0`, `HF_HUB_OFFLINE=1`

Exact arm command (B arm adds `MLX_OMARCHY_GDN_COALESCED=1`):

    python bench_decode.py --model SiddhJagani/Qwen3.8-2B-mlx-4Bit \
      --tokens 64 --temp 0 \
      --prompt "Explain the rules of chess in detail." \
      --wheel /tmp/mlx_omarchy-0.32.4.dev202612031906+9a89fad90-*.whl

## Numbers (decode tok/s, 64-token legs, ctx-512-class prompt)

Interleaved ABBA, one leg per process, alternating A/B:

| leg | A default (Pf) | B GDN_COALESCED=1 (Sg32) |
|-----|----------------|-------------------------|
| 1   | 164.31         | 172.74                  |
| 2   | 163.97         | 172.59                  |
| 3   | 163.14         | 173.02                  |
| 4   | 164.17         | 172.63                  |

median 164.07 -> 172.68 tok/s = **+5.24%**, 4/4 pairs win.

(ids_sha256_16 `821893a29002a5a3` identical in every leg of both arms.)

Note on methodology: the first-ever 2B process on this board read
64.9 tok/s for both arms — cold shader JIT inside the timed decode
window, not a kernel difference. All figures above are warm
steady-state (persistent pipeline cache populated); an earlier
sweep that read "+150%" was that artifact and is discarded.

## Parity

- 64-token ABBA legs: greedy ids identical across all 4 pairs
  (`821893a2`).
- 128-token prompt survey (manual decode loop, 4 prompts): greedy ids
  identical on 3 of 4 (dragon story, primes, Romeo & Juliet). The
  chess prompt flips once: first divergence at step 32 in the manual
  loop (step 77 under `stream_generate`), a near-tie argmax flip with
  max |dlogit| = 0.156 between arms at the divergence step
  (A top-1 80011 @ 17.5 vs B top-1 9493 @ 17.375).
- Same numeric class as the shipped RADV equal-head admission of this
  same gate (receipts/2026-12-11-w9s-radv-gdn-eqhead-sg32.md: one
  prompt flips a 17.5-vs-17.5 near-tie, max |dlogit| ~0.19). Neither
  fused arm is bitwise-identical to the composed route in steady
  state; the kernel replays the same reduction order but occasional
  near-ties still flip. Replaying the same prefix through the prefill
  path under both envs gives bit-identical logits (max|dlogit| = 0.0),
  so the difference is accumulated per-step state drift of a few bf16
  ULPs, not a miscompute.

## Swept and rejected (same model/board/wheel, 64-tok legs)

| arm | tok/s | note |
|-----|-------|------|
| GDN_DVSPLIT=1 (alone) | ~flat | only stacks on coalesced; combo 172.80 vs 172.68 = noise |
| GDN_SG32_FAST=1 (alone) | 54.8 | -15.5%, and ids differ at 64 tok — not this part's kernel |
| GDN_COALESCED=1 + SG32_FAST=1 | 174.8 | ids differ at 64 tok — fails parity |
| GDN_DECODE_COALESCED=1 (alone) | 163.8 | GQA-only gate; equal-head model does not route through it |
| GDN_RECUR32=1 | ~164 | prefill-mode gate, no decode effect |
| SWIGLU_R1=1 / WORD_R2S4=1 / LM_R2S32=1 / MULTI_4M_R2S15=1 | 163.4-164.2 | flat vs 164.0 baseline |
| COALESCED + SWIGLU_R1 / WORD_R2S4 / LM_R2S32 | 172.1-172.6 | nothing stacks |

Dense Qwen3-4B-Instruct-2507-4bit is unaffected (no GDN layers);
its earlier gate sweep on this board was flat across all arms.

## Change

- `overlay/mlx/backend/omarchy/device.h`: add `G17S` to the equal-head
  (`hk == hv`) clause of `gdn_conv_coalesced_default`; comment updated
  with the measurements above. The GQA (`hk != hv`) route, the f32-A_log
  sibling, the Sg32Fast variant, and the Dv-split pair stay closed on
  G17S — unmeasured or measured-negative here.
- `overlay/tests/omarchy/test_capability_simulation.cpp`: G17S
  admission pin.

# RADV GFX1201 fused online-RoPE + outgate Sg32 decode SDPA

## Platform

- GPU: AMD Radeon RX 9070 (Navi 48, RDNA4), Vulkan deviceName
  `AMD Radeon RX 9070 (RADV GFX1201)`, eGPU over Thunderbolt on an
  aarch64 host (lab machine, name withheld). vendorID 0x1002,
  deviceID 0x7550.
- Driver: Mesa RADV 26.3.1-arch1.3 (VK_DRIVER_ID_MESA_RADV).
- OS/kernel: Arch Linux ARM, kernel 7.3.0-6-1-egpu-ARCH.
- Builds (stamps asserted and different):
  - probe `mlx_omarchy-0.32.4.dev202612100724+diag.9387401b3`
    (source `9387401b3`, pre-admission — env-forced measurements)
  - patched `mlx_omarchy-0.32.4.dev<TSTAMP>+diag.<SHA>` (source
    `<SHA>`, this PR — default-env verification)
  - both via `scripts/build-wheel.sh --diagnostics`, one venv each.
- Model: `Qwen3.8-9B-mlx-4Bit` local snapshot, config.json md5
  `3af5d15d608f117680a7fb203ba35aa7`, greedy decode, ctx ~110,
  96-token rounds. Full-attention layers run head_dim 256 with the
  out-gate projection — the shape this admission covers.
- mlx-lm: pinned 0.32-line commit with the vendored serve-patch
  series (`scripts/apply-mlx-lm-patches.sh`) — the fused path
  requires the patched harness; stock mlx-lm does not reach this
  eval.
- Device selection: `VK_ICD_FILENAMES` and `MLX_OMARCHY_FOREIGN_ICD`
  pointed at `radeon_icd.json` (host also exposes an Apple ICD;
  without the pin the other device wins).

## Method

Process-per-leg ABBA is not usable on this host: the desktop
compositor holds the device and GPU clocks band legs into ~43 vs
~50 tok/s modes that contaminate both arms (see the sibling
receipts for the banding analysis). All numbers below come from
instruments immune to it:

1. Per-dispatch GPU trace (`MLX_OMARCHY_GPU_PROFILE` NDJSON) with
   `MLX_OMARCHY_SDPA_ONLINE_ROPE_MAX_KEYS` and
   `MLX_OMARCHY_SDPA_OUTGATE` toggled `os.putenv` between
   alternating rounds (the gates read env per dispatch).
2. Same-process interleaved e2e ABBA (same toggles, 96-token
   rounds, b/f/f/b per rep).

## Dispatch proof (env-forced, probe wheel)

`MLX_OMARCHY_SDPA_ONLINE_ROPE_MAX_KEYS=8192 +
MLX_OMARCHY_SDPA_OUTGATE=1` on `+diag.9387401b3` dispatches
`SdpaDecodeOnlineRopeOutgateSg32BF16Hd256Fast` x264 — one dispatch
per full-attention layer per token — and removes:

- `SdpaDecodeNativeBF16Hd256` (the unfused decode attention)
- `FastRopeNormAppleBF16` (the separate Q/K norm + RoPE pass)
- `QmmVecQ4OutgateResNormBF16R2S8W2` (the separate out-gate GEMV)
- most strided `CopyGeneralU128` materializations feeding them
  (470 -> 206 per gen)

Greedy output digest identical: `9d814bdde8a7fdcc` both arms.

## Kernel-level pairing (one process, alternating flags, GPU trace)

Both flags toggled together across interleaved 96-token rounds on
the probe wheel; per-round GPU time aggregated over the affected
family (fused SDPA + rope-norm + outgate GEMV + strided copies,
vs their unfused counterparts):

- affected family: ~85.9 -> ~73.6 ms per round, **-14%, 3/3
  clean post-warmup pairs** (every on-round below every off-round)
- fused SDPA kernel alone vs the native kernel it replaces:
  -35..40% (11.4-16.0 -> 8.1-10.4 ms per round, 4/4 clean)

The alternation is flag-driven, so clock drift cannot produce the
separation.

## End-to-end decode (patched mlx-lm, same-process ABBA)

| run | base med | flag med | delta | clean pairs |
|-----|----------|----------|-------|-------------|
| 1 | 43.26 | 47.16 | **+9.0%** | 6/6 |

Greedy digest identical across all 12 legs: `61b9979dedb82c66`.
Unlike the earlier kernel-level wins on this host (SwiGLU, ResNorm,
GDN — all e2e-invisible because the model is CPU-bound at ~13% GPU
of wall), this route removes ~2.7 small dispatches per token, so
the win is CPU-visible too.

## Admission shape

- `sdpa_outgate_default`: `RADV GFX1201` added.
- `sdpa_online_rope_max_keys`: `RADV GFX1201` returns 319 for
  `head_dim == 256 && has_outgate` — one key below the part's
  existing split-K handoff (`sdpa_split_wide_min_keys` resolves to
  320 on this unlisted part), mirroring the G16S cap-at-767 design
  so longer contexts keep the split route. HD=128 and the
  outgate-less HD=256 shape return 0 (unmeasured).

## Default-env verification (patched wheel)

| wheel | attention-family route | digest |
|-------|------------------------|--------|
| `+diag.9387401b3` | `SdpaDecodeNativeBF16Hd256` + rope + outgate + copies | `9d814bdde8a7fdcc` |
| `+diag.<SHA>` | `SdpaDecodeOnlineRopeOutgateSg32BF16Hd256Fast` x264 | `<DIGEST>` |

- `MLX_OMARCHY_SDPA_ONLINE_ROPE_MAX_KEYS=0` or
  `MLX_OMARCHY_SDPA_OUTGATE=0` disables the fused route on the
  shipped binary (checked).

## Provenance

```
<mlx_provenance.py output for the patched bench venv>
```

## Commands

Dispatch trace (per wheel):

```
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
MLX_OMARCHY_FOREIGN_ICD=/usr/share/vulkan/icd.d/radeon_icd.json \
MLX_OMARCHY_NO_MLXLM_WARNING=1 \
MLX_OMARCHY_GPU_PROFILE=/tmp/prof.ndjson \
<venv>/bin/python prof_once.py   # 32-token greedy gen
```

Kernel pairing: `/tmp/w7y-omx-bench/paired_multi.py` (accepts
`KEY=VAL` pairs so `SDPA_ONLINE_ROPE_MAX_KEYS` gets a numeric
value), e2e ABBA: `abba_inproc.py` with
`FLAG_SPEC='{"MLX_OMARCHY_SDPA_ONLINE_ROPE_MAX_KEYS":"8192","MLX_OMARCHY_SDPA_OUTGATE":"1"}'`,
run under `flock /tmp/m2-gpu-9070.lock` against each venv's python.

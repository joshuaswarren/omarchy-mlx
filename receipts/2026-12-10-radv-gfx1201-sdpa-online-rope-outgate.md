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
  - patched `mlx_omarchy-0.32.4.dev202612100758+diag.bc46f46b4`
    (source `bc46f46b4`, this PR — default-env verification)
  - both via `scripts/build-wheel.sh --diagnostics`, one venv each.
  - the PR head was later rebased onto `027ac2a6a` (as `a19126413`,
    pulling in #2074 and #2065/#2068/#2071/#2076). #2074 changes the
    RADV GDN route on this device (a different kernel family) and
    #2065 touches `fast_rms_norm_*_sg` shaders, not the
    online-rope-outgate kernel or its gates — the verification
    ports to the rebased head.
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

- `sdpa_outgate_default`: `RADV GFX1201` added, scoped by the new
  `sdpa_outgate_head_dim_ok(device_name, head_dim)` bound — on this
  part the default fires only at `head_dim == 256`. Every outgate
  consumer consults it through `sdpa_outgate_route_enabled`: the
  GEMV outgate-fold suppression (which now unwinds the tail's view
  chain to the SDPA node before deferring), both plan scanners,
  and `resolve_sdpa_outgate` at eval. HD=128 decode and tails that
  do not reach an admitted SDPA keep their pre-admission routes —
  the `QmmVecQ4OutgateResNorm` fold included. An explicit
  `MLX_OMARCHY_SDPA_OUTGATE` env keeps device-wide reach (it is
  how the route was measured).
- `sdpa_online_rope_max_keys`: `RADV GFX1201` returns 319 for
  `head_dim == 256 && has_outgate` — the measured regime. Split-K
  requires a native 32-lane subgroup and never runs on this wave64
  part, so k_len >= 320 falls to the one-pass native arm, which
  still keeps the outgate epilogue via `SdpaDecode*Outgate`
  (verified below). HD=128 and the outgate-less HD=256 shape
  return 0 (unmeasured).

## Default-env verification (patched wheel `+diag.bc46f46b4`)

| env | attention-family route | digest |
|-----|------------------------|--------|
| default | `SdpaDecodeOnlineRopeOutgateSg32BF16Hd256Fast` x264; `SdpaDecodeNativeBF16Hd256`, `QmmVecQ4OutgateResNormBF16R2S8W2` gone; `FastRopeNormAppleBF16` 543 -> 15 (prefill only); `CopyGeneralU128` 470 -> 206 | `9d814bdde8a7fdcc` |
| `SDPA_ONLINE_ROPE_MAX_KEYS=0` | `SdpaDecodeNativeOutgateBF16Hd256` x264 (the k>=320 fallback arm, outgate epilogue retained) | `9d814bdde8a7fdcc` |
| `SDPA_OUTGATE=0` | `SdpaDecodeNativeBF16Hd256` + `QmmVecQ4OutgateResNormBF16R2S8W2` + `FastRopeNormAppleBF16` x543 — full old route restored | `9d814bdde8a7fdcc` |

## Provenance

`scripts/mlx_provenance.py` in the patched bench venv (wheel
`+diag.bc46f46b4` installed from `dist/` of the build tree):

```json
{
  "dist": "mlx-omarchy",
  "verified": "match",
  "mismatch": null,
  "files": [
    {
      "path": "mlx/core.cpython-314-aarch64-linux-gnu.so",
      "label": "mlx.core extension",
      "sha256": "4e5f6d1e2d7036ab82c19ce0ac07396860f30fc3984ce829b619f168f0b89e17",
      "record_sha256": "4e5f6d1e2d7036ab82c19ce0ac07396860f30fc3984ce829b619f168f0b89e17",
      "match": true
    },
    {
      "path": "mlx/lib/libmlx.so",
      "label": "mlx/lib/libmlx.so",
      "sha256": "92d3b6027e9d21864e2a68d93849a7b5c76c9da5d4b900e67358851c56e2c52b",
      "record_sha256": "92d3b6027e9d21864e2a68d93849a7b5c76c9da5d4b900e67358851c56e2c52b",
      "match": true
    }
  ],
  "dist_version": "0.32.4.dev202612100758+diag.bc46f46b4",
  "mx_version": "0.32.4.dev202612100758+diag.bc46f46b4",
  "version_match": true
}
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

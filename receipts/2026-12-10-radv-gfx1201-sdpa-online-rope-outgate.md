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
    (source `9387401b3`, pre-admission — env-forced discovery only;
    its timing numbers below are superseded by the same-wheel
    re-measurement and kept for history)
  - `mlx_omarchy-0.32.4.dev202612100844+diag.fd8b41d`
    (source `fd8b41db2`, this PR head — HD256-scoped admission plus
    the `60d474822` build fix cherry-picked from the sibling lane).
    Every claim in this receipt — provenance, default-env dispatch,
    disable arms, paired kernel timing, and the e2e ABBA — is
    anchored on this one wheel.
  - an intermediate `+diag.bc46f46b4` verified the pre-scoping
    default-env dispatch and is superseded.
  - all via `scripts/build-wheel.sh --diagnostics`.
- Model: `Qwen3.8-9B-mlx-4Bit` local snapshot (single-shard MLX
  4-bit), greedy decode, ctx ~110, 96-token rounds. Full-attention
  layers run head_dim 256 with the out-gate projection — the shape
  this admission covers. Artifact hashes:
  - `config.json` sha256
    `96eb65adc3846c87e175e2ad3bc97dea4337fc31dc8a6ad5aea6e5ee3d6d509b`
    (md5 `3af5d15d608f117680a7fb203ba35aa7`)
  - `model.safetensors` (5,038,161,163 bytes) sha256
    `b2c47ca5681b0e641852e5ca2ea5a5fb87d82d6329de7469d3cd42c3ad03ea15`
  - `model.safetensors.index.json` sha256
    `215f9abadc1cea4d465b01c036dffcac5a84c2fb2386777863eff6928b91ed0b`
  - `tokenizer.json` sha256
    `87a7830d63fcf43bf241c3c5242e96e62dd3fdc29224ca26fed8ea333db72de4`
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
   `MLX_OMARCHY_SDPA_OUTGATE` toggled `os.putenv` between
   alternating rounds on the verified wheel (the gate reads env
   per dispatch). The probe-wheel discovery run additionally
   toggled `MLX_OMARCHY_SDPA_ONLINE_ROPE_MAX_KEYS`.
2. Same-process interleaved e2e ABBA (`SDPA_OUTGATE` `1`/`0`,
   96-token rounds, b/f/f/b per rep).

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

## Kernel-level pairing (verified wheel, one process, alternating flags)

`MLX_OMARCHY_SDPA_OUTGATE` toggled `os.putenv` between alternating
96-token rounds on `+diag.fd8b41d` (the gate reads env per
dispatch). Per-round GPU time over the affected family
(decode SDPA + rope-norm + outgate GEMV + strided copies):

| rep | off (ms) | on (ms) |
|-----|----------|---------|
| 0 | 36.48 | 10.96 |
| 1 | 35.29 | 13.86 |
| 2 | 36.16 | 13.62 |
| 3 | 35.87 | 14.09 |

- affected family: ~36.0 -> ~13.7 ms per round, **-62%, 4/4
  clean pairs** (every on-round below every off-round)
- fused kernel `SdpaDecodeOnlineRopeOutgateSg32BF16Hd256Fast`
  vs the native kernel it replaces: 15.7 -> ~9.7 ms, -38%
- dispatch counts per on-round: fused x776,
  `FastRopeNormAppleBF16` 1469 -> 113 (prefill only),
  `QmmVecQ4OutgateResNormBF16R2S8W2` 727 -> 49,
  `SdpaDecodeNativeBF16Hd256` 727 -> 49 — residual HD256
  dispatches (that kernel name only emits for head_dim 256);
  cause not attributed here

The alternation is flag-driven inside one process, so clock drift
cannot produce the separation.

## End-to-end decode (patched mlx-lm, same-process ABBA)

| wheel | base med | flag med | delta | clean pairs |
|-------|----------|----------|-------|-------------|
| `+diag.fd8b41d` | 48.05 | 52.82 | **+9.9%** | 6/6 |

**This +9.9% was measured on the override arm**: the on-legs set
`MLX_OMARCHY_SDPA_OUTGATE=1` explicitly, which admits outgate for
every head_dim, not just the shipped-default HD256 scope. For this
workload the two are equivalent — the model's only outgate tails
reach HD256 SDPAs (the on-arm trace shows fused HD256 dispatches
only, no HD128), so `SDPA_OUTGATE=1` and the shipped default admit
exactly the same route here. The off-legs set `SDPA_OUTGATE=0`
(the verified old-route arm above). A literal unset-env-vs-`0`
ABBA was not rerun: the +9.9% stands as the override-arm
measurement, and the default-env dispatch row above is the
shipped-default admission proof.

Greedy digest identical across all 12 legs: `2ef391aeb6ce9a42`.
An earlier probe-wheel run with the env-forced pair measured
+9.0% (43.26 -> 47.16, 6/6, digest `61b9979dedb82c66`) —
consistent, now superseded by the same-wheel number above.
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

## Default-env verification (verified wheel `+diag.fd8b41d`)

| env | attention-family route | digest |
|-----|------------------------|--------|
| default | `SdpaDecodeOnlineRopeOutgateSg32BF16Hd256Fast` x264; `SdpaDecodeNativeBF16Hd256`, `QmmVecQ4OutgateResNormBF16R2S8W2` gone; `FastRopeNormAppleBF16` prefill-only residue; `CopyGeneralU128` reduced | `9d814bdde8a7fdcc` |
| `SDPA_ONLINE_ROPE_MAX_KEYS=0` | `SdpaDecodeNativeOutgateBF16Hd256` x264 (the k>=320 fallback arm, outgate epilogue retained) | `9d814bdde8a7fdcc` |
| `SDPA_OUTGATE=0` | `SdpaDecodeNativeBF16Hd256` + `QmmVecQ4OutgateResNormBF16R2S8W2` + `FastRopeNormAppleBF16` — full old route restored | `9d814bdde8a7fdcc` |

## Provenance

`scripts/mlx_provenance.py` in the bench venv (wheel
`+diag.fd8b41d` installed from `dist/` of the build tree — the
same wheel that produced every number above):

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
      "sha256": "57dab4aed946481fbae866dc58c64658fe66d507469e4e945e22d5cea334e8e8",
      "record_sha256": "57dab4aed946481fbae866dc58c64658fe66d507469e4e945e22d5cea334e8e8",
      "match": true
    }
  ],
  "dist_version": "0.32.4.dev202612100844+diag.fd8b41d",
  "mx_version": "0.32.4.dev202612100844+diag.fd8b41d",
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

Kernel pairing on `+diag.fd8b41d`: `/tmp/w7y-omx-bench/paired_multi.py`
with `MLX_OMARCHY_SDPA_OUTGATE` toggled `"1"/"0"` between rounds.
e2e ABBA on `+diag.fd8b41d`: `abba_inproc.py` with
`FLAG_SPEC='{"MLX_OMARCHY_SDPA_OUTGATE":"1"}'` (on-legs get the
explicit env, off-legs `"0"`), run under
`flock /tmp/m2-gpu-9070.lock` against the bench venv's python.
The earlier probe-wheel run used the two-env form
`{"MLX_OMARCHY_SDPA_ONLINE_ROPE_MAX_KEYS":"8192","MLX_OMARCHY_SDPA_OUTGATE":"1"}`.

# RADV GFX1201 fast-decode defaults (PR #2041)

## Platform

- GPU: AMD Radeon RX 9070 (Navi 48, RDNA4), Vulkan deviceName
  `AMD Radeon RX 9070 (RADV GFX1201)`, eGPU over Thunderbolt on an
  aarch64 host (lab machine, name withheld).
- Driver: Mesa RADV 26.3.1-arch1.3 (VK_DRIVER_ID_MESA_RADV).
- OS/kernel: Arch Linux ARM, kernel 7.3.0-6-1-egpu-ARCH.
- Build: `mlx_omarchy-0.32.4.dev202612100041+3795c0a`
  (`scripts/build-wheel.sh`, provenance verified=match against RECORD).
- Model: `Qwen3.8-9B-mlx-4Bit` local snapshot (config.json md5
  3af5d15d608f1176), greedy decode, ctx ~110, warmup + 4 x 96-token
  rounds per process.
- Device selection: `VK_ICD_FILENAMES` and
  `MLX_OMARCHY_FOREIGN_ICD` pointed at `radeon_icd.json` (host also
  exposes a second ICD; without the pin the other device wins).

## Method

Same-binary env-forced A/B: the gate functions read the env live, so
one wheel supplies both arms. Arms interleaved process-per-leg in
ABBA order (base / QMM_FAST_ONLY=1 / combo / combo / QMM_FAST_ONLY=1
/ base, 3 pairs). Each leg = median of 4 x 96-token rounds.

## Numbers (decode tok/s)

| arm | median | legs |
|-----|--------|------|
| base (RADV defaults before this PR) | 36.48 | 36.2 36.5 36.8 |
| `MLX_OMARCHY_QMM_FAST_ONLY=1` | 38.55 | 38.4 38.6 38.7 |
| `QMM_FAST_ONLY + SDPA_HD256_FAST` | 40.2 | 40.0 40.2 40.5 |

QMM_FAST_ONLY alone: +5.7%. Combo: +10.2%. Every fast leg sits above
every base leg.

Correctness: greedy token digest identical between all three arms
(bit-exact — the R2S8W2Fast/VecFast variants and the HD256
SdpaOnlineRope fast path are documented 0-ULP on the parts they were
measured on, and the digest equality held on this part).

Prefill sanity: 520 tok/s on a ~9.5k-token prompt on the same wheel.

## Gate scoping note

The gate matches `RADV GFX1201` in deviceName. Mesa RADV composes
deviceName as `<board name> (RADV GFXnnnn)`; AMDVLK and the
proprietary driver report the board name without the RADV token, so
the name match alone scopes the default to the measured driver.
`AMD Radeon RX 9070` without the token correctly returns false in
the unit test.

## What this does not claim

- No second RDNA4 part measured. GFX1200 (RX 9060 XT) and other
  Navi 48/44 SKUs are not admitted; same-name-driver scoping would
  admit them only if RADV embeds the same token for that SKU — it
  does not (the token is per-arch).
- The other knobs swept on this part were falsified and stay off:
  `MULTI_R2S16` (-7%), `RESNORM_VEC` (-8%), `SWIGLU_R2S16` (-7%),
  `PROLOGUE_NORM` (-3% e2e).
- Numbers are env-forced on wheel 3795c0a; the default-on routing
  lands identically through the same gate functions this PR edits.

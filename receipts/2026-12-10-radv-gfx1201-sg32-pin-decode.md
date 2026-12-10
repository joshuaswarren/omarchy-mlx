# RADV GFX1201 sg32-pinned wide-subgroup decode tiles

## Platform

- GPU: AMD Radeon RX 9070 (Navi 48, RDNA4), Vulkan deviceName
  `AMD Radeon RX 9070 (RADV GFX1201)`, eGPU over Thunderbolt on an
  aarch64 host (lab machine, name withheld). vendorID 0x1002,
  deviceID 0x7550.
- Driver: Mesa RADV 26.3.1-arch1.3 (VK_DRIVER_ID_MESA_RADV).
  `subgroup_size = 64` (wave64), `subgroup_size_32_admitted_max_wg =
  1024` — `requiredSubgroupSize = 32` pins up to 1024 lanes
  (capsim `rdna4-radv-coopmat16`, same bound the merged GDN Sg32Fast
  route already dispatches under).
- OS/kernel: Arch Linux ARM, kernel 7.3.0-6-1-egpu-ARCH.
- Builds (the A/B's two sides, stamps asserted and different):
  - base `mlx_omarchy-0.32.4.dev+diag.ab39d344a`
    (source `ab39d344a`, post-#2078 main)
  - patched `mlx_omarchy-0.32.4.dev202612101030+diag.660f746aa`
    (source `660f746aa`, this PR; `libmlx.so` sha256
    `3e896059fba3cbb3c9d347f3b8e4a315988f53a62d1b4f47fd4819a3811d270b`,
    RECORD-verified — `mlx_provenance.py` prints `version_match:
    true` on the unzipped wheel)
  - both via `scripts/build-wheel.sh --diagnostics` on the same
    prepared tree; the verified `libmlx.so` is the wheel RECORD
    member (sha256 recorded below).
- Model: `Qwen3.8-9B-mlx-4Bit` local snapshot, config.json md5
  `3af5d15d608f117680a7fb203ba35aa7`, model.safetensors sha256
  `b2c47ca5681b0e641852e5ca2ea5a5fb87d82d6329de7469d3cd42c3ad03ea15`,
  index sha256 `215f9abadc1cea4d465b01c036dffcac5a84c2fb2386777863eff6928b91ed0b`,
  tokenizer.json sha256
  `87a7830d63fcf43bf241c3c5242e96e62dd3fdc29224ca26fed8ea333db72de4`,
  greedy decode, ctx ~110, 96-token rounds. Hybrid model: 24
  linear-attention + 8 full-attention layers; the 3-member multi
  trim group is the full-attn QKV fused GEMV at
  total_n = 8192+1024+1024 = 10240.
- Device selection: `VK_ICD_FILENAMES` and `MLX_OMARCHY_FOREIGN_ICD`
  pointed at `radeon_icd.json`.

## Change

The wide-subgroup tile gates in
`QuantizedMatmul::eval_gpu`/`dispatch_quantized_gemv_group` checked
`hardware_capabilities().subgroup_size == 32` (native). On RADV the
native width is 64, but `requiredSubgroupSize = 32` is admitted up
to `subgroup_size_32_admitted_max_wg == 1024` lanes — the same pin
the 512-lane `Sg32Fast` GDN kernel already dispatches under. Six
gate sites now admit `subgroup_size_32_admitted_max_wg >= <lanes>`:

1. lm_head `sg32` split into a 512-lane bool (midsb pick) and a
   1024-lane bool (R2S32W2 pick) — no pick loses admission.
2. ResNormVec4 R2S32W2 (1024 lanes).
3. Multi 3-member trims: R2S31 (992), R4S8 (1024), R2S32 (1024).
4. ResNormVec4 D4096 R2S31T512 (992) — inside the R2S32W2 spec path.

Defaults flipped for this part (measured winners only):

- `qmm_resnorm_r2s32_default(dev, row_length)` admits RADV at
  row_length == 4096 → `...R2S32W2FastD4096` (1024 lanes pinned).
- `qmm_g14c_multi_r2s16_default_part` admits RADV →
  `R2S16W2UpfrontFast` (512 lanes, no pin needed) + trim machinery.
- `qmm_g13c_multi_3m_r2s32_default_part` admits RADV strictly at
  `total_n == 10240` (the measured shape) →
  `R2S32W2UpfrontFast3M` (1024 lanes pinned).

Not shipped: `qmm_lm_r2s32_default` (vocab-head R2S32W2 paired
neutral, below); `qmm_swiglu_r2s19_default_part` (+30% slower);
`R2S31`/`R4S8` trims (equal or slower than R2S32); D2560 R2S19/R2S20
(native-only gates stay — nested inside a `qmm_fast_only`/G14C block
unreachable on this part; env levers unchanged).

## Dispatch proof (patched wheel, default env vs flags-0)

Same-process profiled legs, `MLX_OMARCHY_GPU_PROFILE` NDJSON:

| leg | ResNormVec4 | Multi main | Multi 3M | vocab head |
|-----|-------------|------------|----------|------------|
| default | `R2S32W2FastD4096` x24832 | `R2S16W2UpfrontFast` x9312 | `R2S32W2UpfrontFast3M` x3104 | `WordR2S4W2` x388 |
| all-flags-0 | `R2S16W2FastD4096` x24832 | `R2S8W2Fast` x9312 | `R2S8W2Fast3w` x3104 | `WordR2S4W2` x388 |

Greedy digest identical: `2ef391aeb6ce9a42` both legs.

## Kernel-level pairing (one process, alternating flag, GPU trace)

`os.putenv` toggles per 96-token round, 8 rounds each family
(odd rounds = flag on). Per-round GPU ms:

ResNormVec4 (`MLX_OMARCHY_RESNORM_R2S32`):

| rep | flag | ms/round | kernel |
|-----|------|----------|--------|
| 0 | off | 45.11 | R2S16W2FastD4096 |
| 1 | on  | 40.03 | R2S32W2FastD4096 |
| 2 | off | 47.45 | R2S16W2FastD4096 |
| 3 | on  | 42.95 | R2S32W2FastD4096 |
| 4 | off | 48.10 | R2S16W2FastD4096 |
| 5 | on  | 43.36 | R2S32W2FastD4096 |
| 6 | off | 47.96 | R2S16W2FastD4096 |
| 7 | on  | 43.24 | R2S32W2FastD4096 |

Median 47.7 -> 43.1 ms/round, **-9.7% on the ResNormVec4 GEMV**, 4/4
separation.

Multi (`MLX_OMARCHY_MULTI_R2S16` + `MULTI_3M_R2S32` together, the
trim is nested under the R2S16 gate):

| rep | flag | ms/round | kernels |
|-----|------|----------|---------|
| 0 | off | 42.65 | R2S8W2Fast x2328 + R2S8W2Fast3w x776 |
| 1 | on  | 33.02 | R2S16W2UpfrontFast x2328 + R2S32W2UpfrontFast3M x776 |
| 2 | off | 44.72 | (as rep 0) |
| 3 | on  | 38.47 | (as rep 1) |
| 4 | off | 44.45 | (as rep 0) |
| 5 | on  | 39.17 | (as rep 1) |
| 6 | off | 44.16 | (as rep 0) |
| 7 | on  | 38.07 | (as rep 1) |

Median 44.3 -> 38.3 ms/round, **-13.6% on the Multi family**, 4/4
separation.

Vocab head (`MLX_OMARCHY_LM_R2S32`):

| rep | flag | ms/round | kernel |
|-----|------|----------|--------|
| 0..7 even | off | 11.29/11.29/11.28/11.28 | WordR2S4W2 |
| 0..7 odd  | on  | 11.26/11.26/11.27/11.27 | WordR2S32W2 |

Paired neutral (within 0.3%): the single-leg sweep's apparent -19%
was clock-band noise. Not shipped.

## End-to-end decode (same-process ABBA)

`abba_inproc.py`, 96-token rounds, b/f/f/b per rep, FLAG_SPEC =
`RESNORM_R2S32=1 MULTI_R2S16=1 MULTI_3M_R2S32=1` (off-reps force 0 =
old path):

| base med | flag med | delta | clean pairs | digest |
|----------|----------|-------|-------------|--------|
| 54.37 | 55.45 | +2.0% | 5/6 | `2ef391aeb6ce9a42` |

(rep0's base round ran an anomalous 60.70 tok/s; the other five
reps separate cleanly. A second ABBA including the unshipped
`LM_R2S32` lever measured +3.0% 6/6 — the stack's e2e residual is
~+2-3%, consistent with the ~23 ms/round GPU reduction above.)

## Falsified on this device

- `MLX_OMARCHY_SWIGLU_R2S19` (pin-admitted, dispatched
  `SwigluBF16R2S19W2Fast`): 204.7 vs ~155 ms per 4 legs, ~+30%
  slower. Stays off.
- `MLX_OMARCHY_LM_R2S32`: paired neutral (above). Stays off.
- `MLX_OMARCHY_MULTI_3M_R2S31`: 30.2 vs R2S32's 29.7 ms — marginally
  slower. Opt-in only.
- `MLX_OMARCHY_MULTI_3M_R4S8`: 36.6 ms — slower. Opt-in only.
- `MLX_OMARCHY_LM_R2S16_MIDSB`: 44.6 vs ~45 ms — neutral.

## Notes for the next lane

- Every env lever in the decode space was already swept
  (`dead-ends.jsonl`, 24 entries); this PR is the source-level gate
  fix that made the remaining variants reachable at all. Earlier
  "falsified - no dispatch" entries for `LM_R2S32`,
  `MULTI_3M_R2S32`, `RESNORM_R2S32`/`D4096_R2S31` were silent
  native-sg32 vetoes, not measurements.
- Sequential process-per-leg sweeps on this host remain
  untrustworthy (compositor clock banding): the lm_r2s32 leg showed
  +8.7% e2e and -19% kernel that paired reps proved was noise.
- The pin-admitted wide tiles are bit-identical: digest
  `2ef391aeb6ce9a42` across every arm of every run.

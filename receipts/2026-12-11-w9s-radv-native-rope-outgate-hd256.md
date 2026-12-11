# RADV GFX1201 — SdpaDecodeNativeRopeOutgateBF16Hd256 (composition-exact fused rope+SDPA), cap 319->2048

2026-12-11, lane w9S. New kernel
`SdpaDecodeNativeRopeOutgateBF16Hd256`
(`shaders/sdpa_decode_native_rope.comp`, 256-lane workgroup, 9 bindings)
fuses the per-step rope_rms_norm + K-cache write into the
**composition-exact** SDPA arm: it reproduces
`FastRopeNormAppleBF16` x2 + `SdpaDecodeNativeOutgateBF16Hd256`
bit-identically, unlike the online-softmax fused kernel
(`SdpaDecodeOnlineRopeOutgateSg32BF16Hd256*`), whose ~1-2 bf16-ULP
reduction deltas flip near-tie argmax past k_len ~540 and held it to a
319-key cap.

Dispatch: `primitives.cpp` prefers the new kernel for HD=256+outgate when
`rp.matrix_k <= 7168` (shared-array bound) and
`sdpa_native_rope_hd256_part(device)` — default-on for `RADV GFX1201`,
`MLX_OMARCHY_SDPA_NATIVE_ROPE=0/1` overrides. `device.h` raises the fold
admission cap `sdpa_online_rope_max_keys` for that shape 319 -> 2048,
coupled to the same part gate: `NATIVE_ROPE=0` restores the
online-softmax regime's 319 bound (the `matrix_k <= 7168` bound is
k_len itself, vacuous under any cap below 7168).
Split-K stays off: `sdpa_online_rope_split_default` returns 1u on
GFX1201 (no native 32-lane subgroup on wave64), so the raised cap never
engages the non-exact split path.

## Bit-exactness root cause (the two fixes)

1. **NIR `exp` reassociation.** The standalone `fast_rope_norm.comp`
   emits `exp(-float(i) * beta)` with no `precise`, so radv/NIR lowers it
   as `fexp2(-(i*log2e)*beta)` — log2e folded inside the multiply. The
   fused kernel's identical-looking `exp()` kept
   `fexp2((-i*beta)*log2e)` because `NoContraction` propagates backward
   from the `precise` return of `omarchy_trig_reduce` through `theta`.
   Net: +3 f32-ULP on inv_freq (measured 0x3e61f838 vs 0x3e61f835),
   enough to flip `cos` across a bf16 boundary on rare positions.
   Fix: spell the reassociated form literally —
   `exp2(-(float(thread) * OMARCHY_LOG2E * params.beta))` with
   `OMARCHY_LOG2E = 1.4426950408889634` — pinning the bit pattern
   regardless of decoration. Verified by numerically emulating both
   lowerings and by writing `params.beta`/`position`/`inv`/`theta` words
   out of both kernels (all host-pushed fields bit-identical).
2. **Dropped norm multiply** (real defect found mid-verification): the
   apple-norm branch stored raw `value` into `s_rounded` instead of
   `rope_round(value * weight_norm)`, leaving roped K rows ~0.5x scaled
   and exploding logits at the first read-back step.

## Environment

- Host: RX 9070 eGPU bench host (aarch64 Omarchy)
- Device: `AMD Radeon RX 9070 (RADV GFX1201)`, Mesa 26.3.1, Vulkan
- Model: `SiddhJagani/Qwen3.8-2B-mlx-4Bit` (head_dim 256, rope_dims 64,
  rot_half 32, 6 attention layers)
- Harness: greedy decode, `VK_ICD_FILENAMES=radeon_icd.json`,
  `MLX_OMARCHY_ALLOW_NON_APPLE=1`; unfused arm via
  `MLX_OMARCHY_SDPA_ONLINE_ROPE_MAX_KEYS=0`

## Verification (first build, then re-verified on regenerated tree)

- K-cache row dumps: **0 diffs** across L3/L7/L11/L15/L19/L23, all heads,
  slots 512-519.
- Greedy decode, essay prompt ctx512: **0 differing logits over 40
  steps**; token ids identical at ctx 64/256/512/1024/1792.
- After `scripts/prepare-mlx.sh` regenerated `.work/mlx` from the
  current overlay (the PR state, newer overlay base) and a full
  `setup.py build_ext --inplace`: `ids_sha=97a194e1b57d` identical
  between `ONLINE_ROPE_MAX_KEYS=0` (unfused triple) and default env
  (fused kernel dispatched) at NTOK=64, ctx512.

## Matched ABBA (same build, alternating reps, 96-tok timed run)

ctx512, tok/s:

| rep | unfused (cap=0) | fused (default) |
|---|---|---|
| 1 | 100.1 | 109.8 |
| 2 | 91.3 | 110.4 |

Earlier build measured ~103.2 -> ~111.5 at ctx512 (+8%) and ~98.8 ->
~106.9 at ctx1792 (+8.2%). The eGPU host drifts +-10% session to
session; the fused arm's margin is consistent across both builds.

## Gates

- `scripts/ci/fused_parity_gate.py check` passes. The kernel joins
  `unverified` (cap 150 -> 151): it is GFX1201-gated, pinned to 32-lane
  subgroups, and llvmpipe executes compute at most 16 lanes wide — the
  same reason the online-softmax family sits there. Its bit-exactness
  is a radv/NIR-lowering property, so a g14c gate would not be an
  honest check either.
- `scripts/check_compute_kernel_wiring.py` ok.
- Shader compiles under `glslc -O --target-env=vulkan1.3` and passes
  `spirv-val`.

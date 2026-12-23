# f16 pack/convert rounding audit + G18G verification (Apple M6)

## Summary

Audit of every `packHalf2x16`, `uint16_t`, and bare `float16_t`/`OpFConvert`
store path in `mlx/backend/omarchy/shaders/` after the G13G root cause
(PACK-lowering truncates f32->f16 on Mesa 26.x Borealis; only an
`OpFConvert` fused into an `OpStore` rounds to nearest). Three live sites
relied on implementation-defined rounding and are fixed here by routing
through the shared integer helpers in `omarchy_half.h`:

- `matmul_vec_batch_f16.comp` — `f16_store` packed every computed output
  through `packHalf2x16`. On Borealis each non-exactly-representable
  accumulator stored one f16 ULP toward zero. `MatmulVecBatch{1..8}F16`
  affected.
- `exl3_slc_hot_gemm.comp` — the `dx_batch` epilogue packed four computed
  products the same way.
- `qmm_vec.comp` — the `QMM_BATCH_EXACT` `s_xstage` staging pack converted
  bf16 pairs to f16 via `packHalf2x16`; exact for in-range values, but
  f16-subnormal and overflow edges diverge under a truncating lowering.
  Now `omarchy_pack_f16x2_rne` (bit-identical on drivers that already
  round; fixes the edges on drivers that truncate).

Audit-clean (unchanged): every `unpackHalf2x16` (widening is exact), all
bf16 `(bits + 0x7FFF + ((bits>>16)&1)) >> 16` integer RNE sites, all
`omarchy_f16_bits_rne` users, store-fused `float16_t` writes
(`STORE_VALUE`/`STORE_VAL` macros and `out.values[i] = float16_t(v)` —
FConvert+Store is the RTNE path), and `float16_t(f16v(bits))` decode
roundtrips (value already f16-exact). The remaining
`float(float16_t(x))` register roundtrips in `fast_rope.comp` (rope_round),
`fast_trio.comp` (TRIO_ROPE_PAIR rope_round), `fast_rms_norm_f16_sg.comp`
(flags&2 rn) and `fast_add_rms_norm_f16_sg.comp` (self-shuffle-guarded)
depend on bare-`OpFConvert` rounding and the f2f32 algebraic fold; the
gate cases covering those kernels pass bit-exact today, so they are left
unchanged and noted for the next driver bump.

## Hardware evidence (Apple M6, G18G B1, renderD128)

Defect confirmed live, then eliminated:

- `MatmulVecBatch4F16` (`kernel=1333` dispatched, `mlx.matmul` f16
  4x128 @ 128x128^T) on the pre-fix lib: **223/512 outputs differ from a
  host-numpy-RTNE reference, max 0.03125**; every diff's sign matches
  trunc-toward-zero (new>=old for +, new<=old for -).
- Post-fix lib: **3/512 residuals, max 0.001953125** — accumulation-order
  boundary flips vs the f32 reference, not rounding error. Old-vs-new:
  224 diffs, all in the trunc->RTNE direction.

f16 MoE router fold (PR #2149) verified on G18G: `kernel=1471`
(`MoeRegTopkRenormF16`) dispatched; inds + scores **bit-exact** vs the
replay arm (`MLX_OMARCHY_MOE_ROUTER_FUSE=0`) over a 360-case sweep
(6 seeds x E{40,60,93,128,256} x K{4,8,16} x B{2,3,5,7}), digest
`7fd4cd24d2141781` both arms.

4-pair ABBA timing (200-iter `4x256 @ 4096x256^T` f16 batch matmul,
alternating pre/post libs, `/tmp/m1-gpu.lock` held): median 3.90 ms
pre vs 3.92 ms post — perf-neutral.

## Software evidence (lavapipe, x86 dev box)

- `scripts/ci/fused_parity_gate.py run --runner lavapipe`: **23/23 ok**
  including `moe-router-f16-neg-partition`.
- `omarchy_f16_rne_tests`: 4/4 cases, 12408 assertions.
- `omarchy_exl3_slc_route_order_tests`: 5/5; `omarchy_exl3_decode_tests`:
  4/4.
- `omarchy_exl3_slc_deq_lavapipe_tests` SIGABRTs deterministically at
  teardown on this box's Mesa (38/38 assertions pass; the test embeds
  `exl3_slc_deq`, a shader this change does not touch — pre-existing
  environment flake).

## Environment

- source commit: w95/g18g-moe-router-f16 @ 87c4723c9 + this audit diff
- device: Apple M6 (G18G B1), renderD128 — `device_name: Apple M6 (G18G
  B1)`, deviceID 0x8152, vendorID 0x10005, INTEGRATED_GPU
- kernel: 7.3.0-m6-union+, boot_id 8dbd8723-5199-4f2c-bac6-0c9c39cebf70
- driver: `Mesa 26.3.0-devel (git-3f330c9770), Borealis, derived from
  Honeykrisp`, driverVersion 26.2.99, api 1.4.363
- device pin: `VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/asahi_icd.aarch64.json`
  (system ICD; also isolates the run from the discrete card)
- host: m6; python 3.14, venv `~/scratch/w95-sweep-venv` with libmlx.so
  built at `.work` head (probes `/tmp/w95_probe_rf16.py`,
  `/tmp/w95_sweep_rf16.py`, `/tmp/w95_probe_mvb.py`, `/tmp/w95_abba_mvb.py`)
- GPU exclusivity: `/tmp/m1-gpu.lock` flock around every run

## Commands

```
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/asahi_icd.aarch64.json \
  MLX_OMARCHY_TRACE_DISPATCH=1 $V/bin/python /tmp/w95_probe_rf16.py
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/asahi_icd.aarch64.json \
  MLX_OMARCHY_MOE_ROUTER_FUSE=0 $V/bin/python /tmp/w95_sweep_rf16.py
# A/B: swap venv libmlx.so pre/post fix, rerun /tmp/w95_probe_mvb.py
```

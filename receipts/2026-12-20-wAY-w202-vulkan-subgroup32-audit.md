# wAY Workbook #202 — Vulkan/Honeykrisp/RADV shader audit (RSI-1 P1)

Clean-room audit of the omarchy Vulkan backend's subgroup-size, bank-conflict
and batched-causality guards. Host facts: RX 9070 = "AMD Radeon RX 9070
(RADV GFX1201)", native `subgroupSize = 64`, `minSubgroupSize = 32`,
`maxSubgroupSize = 64`, `subgroupSizeControl = true`
(`vulkaninfo --summary` on the AMD RX 9070 host, 2026-12-20).

## (1) Wave32 / VK_EXT_subgroup_size_control guards — DEFECT FOUND, FIXED

Mechanism: `kernel_subgroup32_workgroup` (compute.cpp) returns the workgroup
size for which `create_pipeline` pins `requiredSubgroupSize = 32`
(VK_EXT_subgroup_size_control) when `subgroup_size_32_admitted_max_wg`
covers it; dispatch gates must independently refuse the route when neither
native-32 nor an admitted pin exists, otherwise pipeline creation either
throws (fail-closed) or — worse — runs the shader unpinned on a 64-lane
device.

Coverage statement (narrowed per PR #2666 review): every entry of the pin
table (`kernel_subgroup32_workgroup` in compute.cpp) was checked against
its kernel's shader source for hardcoded 32-lane assumptions (`tid >> 5`,
`tid & 31`, `gl_SubgroupID` quarter maps, `gl_SubgroupInvocationID` with
fixed trees, `#error SUBGROUPS!=32`). An independent enumeration run from
the tree (review on this PR) counts 113 shaders using subgroup operations
/ 555 CMake builds: 309 builds map to in-table kernels, 55 builds map to
14 out-of-table shaders (resolved below), and 191 builds in 31 sources
cannot be attributed without the kernel-to-build map. Each of the 14
out-of-table shaders was read; all are safe:

Defects fixed:

- `FastAddLayerNormF32Sg` (fast_add_layer_norm_f32_sg.comp): 128 threads =
  four 32-lane subgroups; `lane = gl_SubgroupInvocationID` and a
  `subgroupShuffleXor(16..1)` tree assume 32. Its dispatch gate already
  required `subgroup_size == 32 || admitted >= 128`, but the kernel was
  missing from `kernel_subgroup32_workgroup`, so on RADV GFX1201 (native
  64, pin legal) the route ran UNPINNED with 64-lane subgroups — two
  subgroups per workgroup, half the row map unwritten. Added to the
  128-lane table block; the pin now supplies the intended geometry.
- `Int8MatmulF32CoopOp` (int8_matmul_f32coop.comp): 128 threads, four
  32-lane subgroups each owning a 32x32 quarter (`gl_SubgroupID` 0..3,
  cooperative-matrix scope subgroup). Its `coop_f32_base` /
  `coop_f32_direct` gates had NO subgroup clause at all — on any
  non-native-32 device the route dispatched unpinned (or threw at
  pipeline creation for kernels in the table). Added the table entry and
  the `(subgroup_size == 32u || subgroup_size_32_admitted_max_wg >= 128u)`
  clause to `coop_f32_base`, `coop_f32_direct`, `coop_s8_16_base`, and
  the gather `use_nax_s8` / `use_coop` routes (the latter three already
  had table entries but lacked the admission clause, so pin-illegal
  devices hit the fail-closed throw instead of falling back).

The 14 out-of-table shaders (55 builds), each resolved by reading:

- `fast_norm_gated.comp`, `fast_rope_norm.comp`,
  `fast_rope_norm_pair.comp`, `gdn_conv_decode.comp`: the subgroup tree
  is compiled only under `APPLE_REDUCTION`; the plain builds reduce
  through shared memory, and the Apple and Sg128 builds are in the table.
- `matmul_coopmat_direct.comp` (the builds without `CMAT16`),
  `matmul_coopmat_xe16.comp`, `matmul_coopmat_xe16_big.comp`,
  `gated_delta_prefill_coopmat.comp`,
  `gated_delta_prefill_coopmat_hoist.comp`,
  `gated_delta_prefill_kktqkt.comp`, `qmm_coopmat_direct_q4.comp`: the
  dispatch needs a native `subgroup_size == 32u` (primitives.cpp), so
  they never reach a pin.
- `sdpa_decode_native.comp` with `BF16_IO`: no subgroup operation is
  compiled in; the arm is gated on workgroup, shared memory and device
  name, and the F16 builds are in the table.
- `sealkv_seal_blocks_bf16.comp`: subgroup-width agnostic by its own
  header.
- `matmul_vec.comp` F16 and F32: declared, no dispatch site.

Test: `tests/test_subgroup32_pin_coverage.py` (6 tests) pins the table
entries and regex-parses the five gate sites in primitives.cpp for the
admission clause. `scripts/check_compute_kernel_wiring.py` ok.

## (2) WG-uniform K%2048 bank-conflict phase swizzle — NO DEFECT

The RDNA/RX 9070 bank-conflict mitigations are compile-time-constant LDS
stride padding, uniform by construction for every lane and workgroup and
independent of K:

- `gather_qmm_tile_affine_coopmat16_v2_radv.comp` (RADV GFX1201 default
  ON): `SX_STRIDE = SW_STRIDE = TK + 4` → 18-dword (36-byte) rows,
  `gcd(18, 32) = 2` → documented 2-way LDS peak, 15,872/20,480 B LDS for
  3-4 WGs/CU. Stride is a `const uint`, not K-dependent, so K % 2048 == 0
  shapes (64 K-tiles of 32) see identical padding on every tile phase.
- `qmm_prefill_coopmat16_nax_v2_radv.comp`: same 20,480 B / stride-36
  scheme.
- `gather_qmm_tile_affine_coopmat16_v2.comp` (generic): `TK + 8` stride.
- `qmm_coopmat.comp` `LDS_PAD`: pads the `w_s` B-tile row stride only.
- DEC-44 flag-bit-19 WG remap in `qmm_vec.comp` is a bijection-guarded
  permutation (bit-identical), opt-in, unrelated to K phase.

No K-phase-dependent swizzle exists or is needed: padding is per-row,
not per-K-iteration, so there is no phase that can align badly when
K % 2048 == 0.

## (3) SWA_RING_PAD batched causality guard — NO DEFECT (guard exists)

The rotating/sliding-window ring attention path (Inkling-2
`RotatingKVCache`/`BatchRotatingKVCache`, mlx-lm-inkling2-loop.patch)
keeps batched causality correct at all three layers:

- `inkling_rel_mask` (unfused mask): `inkling_rel_mask.comp` applies the
  ring unwrap `k = (s - rot_idx) mod S` for every query row and computes
  `kpos` as the slot's absolute position, so `dist = qpos - kpos` is
  correct for L > 1; the wave3 fallback computes the identical
  expression — shader and fallback agree for all L.
- `inkling_rel_logits_mask` (fused logits+mask): both the 1-D and 2-D
  shaders apply rotation only when `L == 1`, and the factory
  (mlx-fast-inkling-wave4.patch) refuses `is_rotating && L > 1`,
  downgrading the fallback call to `is_rotating && L == 1`. Guard and
  shader predicate match.
- `InklingRelLogitsMaskNorm` (relmask-norm patch): factory guard
  `!(is_rotating && rel_states.shape(0) > 1)` → fallback. Match.

No unguarded rotating+batched path found.

## Parity / ABBA statement

On RX 9070 (native 64, pin legal for 128-lane WGs) the new admission
clauses evaluate true, so dispatch sets are unchanged; the two newly
tabled kernels now receive the `requiredSubgroupSize = 32` pin they were
written for — previously they ran unpinned with 64-lane subgroups, which
under-computes `int8_matmul_f32coop` (two of four 32x32 quarters) and
mis-maps `fast_add_layer_norm_f32_sg` rows. The fix is wrong→right, not
a perf delta; timing is expected neutral. On pin-illegal devices the new
clauses fail closed to the existing fallback routes instead of throwing
at pipeline creation. No device-side ABBA was run (no RX 9070 build
host available to this lane within the window); coverage is the wiring
gate + the new python pin tests + CI.

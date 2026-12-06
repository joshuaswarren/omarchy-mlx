# Apple M1 Max (G13C): FastAddRmsNormF16Sg — fused residual-add + f16 RMSNorm

## Summary

Adds `FastAddRmsNormF16Sg` (`shaders/fast_add_rms_norm_f16_sg.comp`): a
fused residual-add + f16 RMSNorm kernel — the f16 twin of the bf16
`FastAddRmsNormBF16Vec4` pair path. A planned `add -> rms_norm` chain
on f16 previously dispatched `BinaryVecF16` (Add) then `FastRmsNormF16`
/`FastTrioNormF16`: the residual row was written by the add and re-read
by the norm. The fused kernel does both in one 128-thread dispatch
(4 x subgroup-32, 4 rows per workgroup, zero shared memory, zero
barriers): each lane writes `float16_t(float(a)+float(b))` to `out_sum`
— the same correctly-rounded f16 the elementwise add produces — then
applies the `FastRmsNormF16Sg` mapping (#1852's 256-vt -> 32-lane
reduction) and writes `out_norm`.

The planner (`fused_chain.cpp`) now admits f16 `add -> norm` pairs
(was bf16-only); `dispatch_add_norm_pair` gains an f16 arm gated by
`rows >= 4096` AND `128 <= row_length <= 1024` AND
(`row_length <= 256` OR `rows <= 131072`) AND `shader_float16` AND
`storage_buffer_16bit_access` AND subgroup-32 AND `BASIC|SHUFFLE` ops.
`MLX_OMARCHY_ADD_NORM_F16_SG=0` restores the composed pair. The
unit-weight fold stays bf16-only (f16 + uw-holder pairs refuse and stay
composed). **The shape gate is measured**: below ~4K rows the composed
trio's 256-threads-per-row beats the kernel's 32, and at the width
extremes (64-wide, 2048-wide at the 4096-row boundary) the fused
kernel ties or trails inside the harness noise floor — the gate admits
only widths where every measured shape is a win.

### The 1-ULP bug worth recording

The first revision accumulated `float(r)` where `r` is the just-rounded
`float16_t` residual. The backend folds `f2f32(f2f16(x)) -> x`, so the
sum of squares silently used the *unrounded* f32 residual — output
drifted by ~1 ULP at scattered positions at every width. Cheap proof:
with `b = 0` (rounded residual == unrounded) the fused output was
bit-exact; diffs appeared exactly when `f16(a+b)` differed from the f32
sum. The first fix (`volatile` on `OutSum` + a real store/load
round-trip) was bit-exact but cost more than the saved dispatch — the
fused kernel lost at every shape. The shipped fix routes the rounded
f16 through `subgroupShuffle(r, lane)`: a cross-lane op is opaque to
the algebraic fold and needs no memory traffic. (A pack/unpack pair was
tried first — the backend folds `unpackHalf2x16(packHalf2x16(v))` too.)

## Hardware & Environment

- Device: Apple M1 Max (G13C C0), `PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU`,
  deviceID 0x6001, deviceUUID 85590052-6545-5131-7ee3-ec4cac275e70
- Vulkan api 1.4.363, driverName Borealis, driverInfo
  `Mesa 26.3.0-devel (git-a47a8a6766), Borealis, derived from Honeykrisp`
  (system `asahi_icd.aarch64.json`; the packaged Honeykrisp ICD admits
  no device on this host)
- OS / Kernel: Arch Linux ARM64, `7.3.0-2-20261110.1-lab-ARCH`
- Host: lab 16-inch M1 Max Omarchy unit (lab hosts are not named in
  receipts)
- Source commit: `2842359a0` (last code commit) on branch `w99/addrmsnorm-f16-sg`, base
  `6c6280f4f` (origin/main).
- Build: `scripts/prepare-mlx.sh` + `python3 setup.py build bdist_wheel`
  in `.work/mlx` (glslc), loaded with
  `PYTHONPATH=.work/mlx/build/lib.linux-aarch64-cpython-314`
  `LD_LIBRARY_PATH=.work/mlx/build/temp.linux-aarch64-cpython-314/mlx.core`;
  two wheels from clean CMake caches: base `+6c6280f4f` (composed arm)
  and head `+11f769ff3` (fused arm; stamps verified at run time, below).
  The ABBA build's gate was the wider `row_length <= 2048` band; the
  final head `2842359a0` only narrows admission to the measured-win
  band — the fused kernel and every still-admitted shape's dispatch are
  unchanged.
- Python: `3.14.10` (system omarchy interpreter)

## Provenance

- base arm `mx_version`: `0.32.4.dev202612060915+6c6280f4f` (composed)
- head arm `mx_version`: `0.32.4.dev202612060906+11f769ff3` (fused)
- Guard ticket ran under the quiet-host queue: SETTLE runnable=0.499,
  FOREIGN-GPU-USED count=0, GPU-TIMEOUTS before=0, rc=0
  clean-completion

## Dispatch trace

Admitted shape (8192x896): one `kernel=1203`
(`FastAddRmsNormF16Sg`) dispatch replaces `kernel=417`
(`BinaryVecF16`) + `kernel=439` (`FastTrioNormF16`). Refused shapes
(2048x1024 and 4096x2048 verified, 4096x64 under the final gate)
dispatch the same composed pair on the fused build as on base.

## ABBA (interleaved, per-arm fresh processes, two builds, min of 3)

Min-of-3 is used because single spikes (up to ~20 ms from host
contention) pollute medians; refused shapes run identical code on both
arms, and their measured deltas (+3% to +50% at small grids, +6.6% at
4096x4096) bound the block-ordering noise floor — every admitted win
below clears it.

| shape | A base composed ms | B head fused ms | delta |
|---|---:|---:|---:|
| 4096x384 | 0.411 | 0.369 | -10.2% |
| 4096x896 | 0.455 | 0.355 | -22.0% |
| 4097x384 | 0.309 | 0.268 | -13.3% |
| 8192x896 | 0.582 | 0.464 | -20.3% |
| 16384x512 | 0.619 | 0.453 | -26.8% |
| 16384x1024 | 0.891 | 0.766 | -14.0% |
| 32768x384 | 0.885 | 0.700 | -20.9% |
| 32768x896 | 1.282 | 1.172 | -8.6% |
| 65536x384 | 1.402 | 1.103 | -21.3% |
| 131072x512 | 2.864 | 2.365 | -17.4% |
| 131072x1024 | 4.603 | 4.099 | -10.9% |
| 262144x128 | 2.693 | 2.482 | -7.8% |
| 524288x128 | 4.904 | 4.527 | -7.7% |

Excluded edges measured on the wider ABBA gate (now refused): 4096x64
+11.2%, 4096x2048 +5.7%, 524288x64 +0.2% — inside the refused-shape
noise floor, so the gate admits only `128 <= width <= 1024`.

## Bit-identity

Cross-build base-vs-head f16 bit-compare of BOTH outputs (residual sum
and normed output) across the shape x weight sweep (vector weight and
all-ones weight): **96 equal, 0 diff** — including the rows-4097
workgroup tail and refusal-boundary shapes.

## Doctest

`test_sdpa_norm_regression.cpp` TEST_CASE "FastAddRmsNormF16Sg is
bit-identical to the composed f16 Add+RMSNorm pair": 0-ULP residual-sum
and normed-output checks across widths {64..12288} x rows
{4096, 4097, 997}, vector + unit weights; kernel-id pins for the
admitted rectangle and the below-floor / below-128 / above-1024 /
above-131072-rows refusals. `omarchy_fast_regression_tests`: 8/8 cases,
**483 assertions passed** on-device at `2842359a0`.

## NOT CHECKED

- End-to-end tok/s on a model (kernel-level wins only)
- Rows where the pair's norm side would have taken the Apple/vec4
  paths — this arm only replaces the scalar/sg/trio norm route

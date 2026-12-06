# Apple M1 Max (G13C): FastRmsNormBF16Sg — zero-barrier subgroup-32 RMSNorm, any row_length

## Summary

Adds `FastRmsNormBF16Sg` (`shaders/fast_rms_norm_bf16_sg.comp`): a
128-thread workgroup = 4 x subgroup-32, 4 rows per workgroup, zero
shared memory, zero barriers. The scalar `FastRmsNormBF16`
(`fast_norm.comp -DUSE_BF16`) runs 256 threads per row through a
9-barrier shared-memory tree; the sg kernel maps its 256 virtual
threads onto 32 physical lanes (8 virtual lanes each, `vt = lane +
32*k`), so tree strides 128/64/32 become register ops and
`subgroupShuffleXor(16,8,4,2,1)` covers strides 16..1 — the same
binary tree, bit-identical by construction.

Admitted for `RMSNorm::eval_gpu` bf16 when neither the Apple kernel
nor `FastRmsNormBF16Vec4` is selected AND `row_length <= 512` AND
(`row_length <= 256` OR `output_size <= 131072`) AND
`storage_buffer_16bit_access` AND subgroup-32 (native or pinned,
`pin32_wg >= 128`) AND `BASIC|SHUFFLE` subgroup ops.
`MLX_OMARCHY_NORM_BF16_SG=0` restores the scalar kernel.

## Hardware & Environment

- Device: Apple M1 Max (G13C C0), `PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU`,
  deviceID 0x6001, deviceUUID 85590052-6545-5131-7ee3-ec4cac275e70
- Vulkan api 1.4.363, driverName Borealis, driverInfo
  `Mesa 26.3.0-devel (git-a47a8a6766), Borealis, derived from Honeykrisp`
  (system `asahi_icd.aarch64.json`; the packaged Honeykrisp ICD admits
  no device on this host). A second device, Intel Arc Pro B60
  (Mesa 26.3.1), is enumerated but omarchy selects the Apple GPU.
- OS / Kernel: Arch Linux ARM64, `7.3.0-2-20261110.1-lab-ARCH`
- Host: lab 16-inch M1 Max Omarchy unit (placeholder; lab hosts are not
  named in receipts)
- Source commit: `efe8652e3` on branch `w94/rmsnorm-sg`, base
  `891a9d0c4` (main at work start)
- Build: dev-built `libmlx.so` + `core.cpython-314` extension via
  incremental `cmake --build .work/mlx/build/temp.linux-aarch64-cpython-314/mlx.core`
  after rsyncing the overlay delta into `.work/mlx` (glslc);
  loaded with
  `PYTHONPATH=.work/mlx/build/lib.linux-aarch64-cpython-314`
  `LD_LIBRARY_PATH=.work/mlx/build/temp.linux-aarch64-cpython-314/mlx.core`
- Python: `3.14.10` (system omarchy venv interpreter)

## Backend dispatch trace

`MLX_OMARCHY_TRACE_DISPATCH=1`, one `fast::rms_norm` on
`(524288, 128)` bf16, default env (same build):

```
[rtmod] DISPATCH kernel=1157 count=67108864 gx=65535 gy=1 gz=1
```

`kernel=1157` is `FastRmsNormBF16Sg` in this build's enum (values shift
on rebase; read names from the loaded binary). `gx=65535` is the
dispatch cap; the shader's grid-stride covers `output_size/4 = 131072`
logical workgroups. With `MLX_OMARCHY_NORM_BF16_SG=0` the same call
dispatches `kernel=234` (`FastRmsNormBF16`).

## Bit-identity (cross-process, SG=0 vs SG=1, VEC4=0)

Two processes wrote bf16 bit patterns for `fast::rms_norm` across
{524288x512, 524288x384, 524288x320, 65536x512, 997x512, 2048x128,
524288x192, 524288x64, 1000x96, 513x256, 8192x320} with vector,
scalar (weightless), and unit-offset weights — **22/22 arrays
bit-exact** (`np.array_equal` on raw bf16 bit patterns, dumped to
`.npy` per process and compared host-side).

## Interleaved ABBA x3 (medians, GB/s, `=0` vs `=1`, same build)

| shape | scalar | sg | delta |
|---|---:|---:|---:|
| 524288x512 | 144.4 | 125.9 (scalar kept by gate) | — |
| 524288x384 | 120.0 | 114.0 (scalar kept by gate) | — |
| 524288x320 | 105.0 | 104.6 (scalar kept by gate) | — |
| 524288x128 | 52.5 | **59.4** | **+13%** |
| 524288x192 | 73.9 | **78.4** | **+6%** |
| 524288x64  | 27.8 | **33.4** | **+20%** |
| 65536x512  | 93.0 | **104.1** | **+12%** |
| 65536x384  | 74.3 | **92.2** | **+24%** |
| 131072x320 | 82.6 | **91.6** | **+11%** |
| 8192x512   | 49.7 | **51.8** | **+4%** |
| 2048x128   | 4.8 | **5.8** | **+21%** |

Row counts above ~128K at widths 257..512 keep the scalar kernel —
its 256-lane rows batch better once the grid is large; measured losses
of 5-13% there forced the two-axis gate.

## Exact command

Per arm (separate process per arm, arms interleaved ABBA under the
host GPU lock):

```bash
export PYTHONPATH=$PWD/.work/mlx/build/lib.linux-aarch64-cpython-314
export LD_LIBRARY_PATH=$PWD/.work/mlx/build/temp.linux-aarch64-cpython-314/mlx.core
# arm: MLX_OMARCHY_NORM_BF16_SG={0,1}
exec 9>/tmp/m1-gpu.lock && flock 9
MLX_OMARCHY_NORM_BF16_SG=1 python3 rms_final.py
```

`rms_final.py`: for each (rows, cols) pair, `x = mx.random.normal
((rows, cols)).astype(mx.bfloat16)`, `w = mx.ones((cols,), bf16)`,
`mx.eval(x, w)`, 3 warmup + 15 timed evals of
`mx.fast.rms_norm(x, w, 1e-6)`, prints `rows*cols*4/t` GB/s
(2 bytes read + 2 bytes written per element; the norm's weight row
is negligible).

## Timing and thermal procedure

- Interleaved ABBA, 3 rounds; each arm is a fresh process (device
  open + warmup + measure + close), alternating `=0`/`=1` to cancel
  drift and any other-lane GPU load; the GPU lock serializes each arm.
- The M1 Max unit ran no other GPU work during the measured arms
  (w8Y's RN2304 runs were observed earlier corrupting a first-pass
  sweep; the reported numbers are from quiescent arms).
- ~0.4 s per measured shape; no sustained thermal load. Ambient
  monitoring via linux `thermal_zone*/temp` (no GPU zone on this
  driver); CPU zones sat in the 45-60 C band, flat across arms.

## Device reopen result

Vulkan device open/close verified clean on this build: each ABBA arm
and each bit-identity dump process opened and closed the device
(~40 process launches total across the measured runs) with zero
Vulkan errors and identical results per arm pair. In-process
`mx.eval` re-entry after repeated `SG=0`/`SG=1` setenv toggling also
returned identical bits (env knobs are cached per-eval-boundary;
cross-process runs were used for the reported numbers regardless).

## Notes

- The 2026-12-05 G13C elementwise-chain audit's 7.6 GB/s rms-norm row
  was measured on a different host and did not reproduce here:
  the scalar kernel uncontended reaches 28-145 GB/s at the audited
  shapes on this unit. The sg kernel's wins above are real but modest.
- Width 128 is the decode-relevant case (per-row qk-norm head_dim):
  +13% at prefill-sized grids, and sg also wins at small grids
  (2048x128: 4.8 -> 5.8 GB/s, +21%).
- `FastNormGatedSg128BF16`/`FastNormGatedOnlySg128BF16` are listed in
  the `kernel_subgroup32_workgroup` 256-lane group despite a 128-lane
  `local_size_x` — over-strict pin admission on non-native-32 parts.
  Not fixed here; flagged for follow-up.

## Verification

- Doctest `FastRmsNormBF16Sg is bit-identical to FastRmsNormBF16
  across widths` in `tests/omarchy/test_sdpa_norm_regression.cpp`:
  0-ULP vs the env-forced scalar path across widths
  {64,96,128,192,320,384,512,1024} x rows {128,997}, three weight
  forms; pins kernel selection (`FastRmsNormBF16Sg` at admitted
  shapes, `FastRmsNormBF16` at width 1024 and at 131073x384).
- Shader compiles under `glslc` (the M1 toolchain; the dev box also
  carries `glslangValidator`).

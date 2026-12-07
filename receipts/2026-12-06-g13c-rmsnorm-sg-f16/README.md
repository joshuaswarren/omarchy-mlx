# Apple M1 Max (G13C): FastRmsNormF16Sg — zero-barrier subgroup-32 f16 RMSNorm

## Summary

Adds `FastRmsNormF16Sg` (`shaders/fast_rms_norm_f16_sg.comp`): the f16
twin of `FastRmsNormBF16Sg` (#1838). A 128-thread workgroup = 4 x
subgroup-32, 4 rows per workgroup, zero shared memory, zero barriers.
The scalar `FastRmsNormF16` and the trio's `TRIO_NORM` body both run
256 threads per row through a 9-barrier shared-memory tree; the sg
kernel maps the 256 virtual threads onto 32 physical lanes (8 virtual
lanes each, `vt = lane + 32*k`), so tree strides 128/64/32 become
register ops and `subgroupShuffleXor(16,8,4,2,1)` covers strides
16..1 — the same binary tree, bit-identical by construction.

f16 decode models (Qwen2.5-0.5B/1.5B, gemma-3-1b) route every block's
pre-norm through `FastTrioNormF16` or `FastRmsNormF16`; #1838 covered
bf16 only. Admitted for `RMSNorm::eval_gpu` f16 when the selected
kernel is `FastTrioNormF16` or `FastRmsNormF16` AND `row_length <= 384`
AND (`row_length <= 256` OR `output_size <= 131072`) AND
`shader_float16` AND `storage_buffer_16bit_access` AND subgroup-32
(native or pinned, `pin32_wg >= 128`) AND `BASIC|SHUFFLE` subgroup
ops. `MLX_OMARCHY_NORM_F16_SG=0` restores the previous kernel. The
width cap was set by measurement: width-512 rows lose 1-6% to the
scalar kernel on this device (table below), so 512+ stays on it.

## Hardware & Environment

- Device: Apple M1 Max (G13C C0), `PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU`,
  deviceID 0x6001, deviceUUID 85590052-6545-5131-7ee3-ec4cac275e70
- Vulkan api 1.4.363, driverName Borealis, driverInfo
  `Mesa 26.3.0-devel (git-a47a8a6766), Borealis, derived from Honeykrisp`
  (system `asahi_icd.aarch64.json`; the packaged Honeykrisp ICD admits
  no device on this host)
- OS / Kernel: Arch Linux ARM64, `7.3.0-2-20261110.1-lab-ARCH`
- Host: lab 16-inch M1 Max Omarchy unit (placeholder; lab hosts are not
  named in receipts)
- Source commit: `d042ccead` on branch `w99/rmsnorm-f16-sg`, base
  `241f230f1` (origin/main after the #1840/#1846/#1847/#1849 merges).
  The measured head build was stamped `+c00470bf8`, the pre-rebase
  same-diff head — the rebase moved the branch across #1840/#1849
  without changing this change's diff.
- Build: `scripts/prepare-mlx.sh` + `python3 setup.py build bdist_wheel`
  in `.work/mlx` (glslc), loaded with
  `PYTHONPATH=.work/mlx/build/lib.linux-aarch64-cpython-314`
  `LD_LIBRARY_PATH=.work/mlx/build/temp.linux-aarch64-cpython-314/mlx.core`;
  two wheels from clean CMake caches: base `+55e336bee` (scalar arm)
  and head `+c00470bf8` (sg arm; stamps verified at run time, below)
- Python: `3.14.10` (system omarchy interpreter)

## Provenance

`scripts/mlx_provenance.py` output (verbatim) on each arm's build —
source trees, so no wheel RECORD to verify; the embedded version
stamp carries the source commit. The two stamps differ and match the
commits each arm was meant to be, per the A/B rule:

Arm A (base, scalar kernel):

```json
{
  "dist": "mlx-omarchy",
  "verified": "no-metadata",
  "mismatch": "no mlx-omarchy distribution metadata: mlx appears to be a source install, so installed-binary provenance cannot be checked here. Record the source commit instead.",
  "files": [],
  "dist_version": null,
  "mx_version": "0.32.4.dev202612060707+55e336bee",
  "version_match": null
}
```

Arm B (head, sg kernel admitted):

```json
{
  "dist": "mlx-omarchy",
  "verified": "no-metadata",
  "mismatch": "no mlx-omarchy distribution metadata: mlx appears to be a source install, so installed-binary provenance cannot be checked here. Record the source commit instead.",
  "files": [],
  "dist_version": null,
  "mx_version": "0.32.4.dev202612060707+c00470bf8",
  "version_match": null
}
```

## Backend dispatch trace

`MLX_OMARCHY_TRACE_DISPATCH=1`, one `fast::rms_norm` on
`(524288, 128)` f16, head build `+c00470bf8`, default env vs
`MLX_OMARCHY_NORM_F16_SG=0` (last DISPATCH lines each; kernel 8
is `random.normal`, kernel 1180 `FastRmsNormF16Sg`, kernel 438 the
previous `FastRmsNormF16`/`FastTrioNormF16` body — enum values are
build-local; #1846/#1847 appended kernels since the pre-rebase run):

```
SG=1: [rtmod] DISPATCH kernel=8 count=67108864 gx=65535 gy=1 gz=1
      [rtmod] DISPATCH kernel=1180 count=67108864 gx=65535 gy=1 gz=1
SG=0: [rtmod] DISPATCH kernel=8 count=67108864 gx=65535 gy=1 gz=1
      [rtmod] DISPATCH kernel=438 count=67108864 gx=65535 gy=1 gz=1
```

## Bit-identity (cross-build, base vs head)

Two separate wheel builds wrote f16 bit patterns for `fast::rms_norm`
across {524288x512, 524288x384, 524288x320, 65536x512, 997x512,
2048x128, 524288x192, 524288x64, 1000x96, 513x256, 8192x320} with
vector, scalar (weightless), and unit-offset weights — **33/33 arrays
bit-exact** (`np.array_equal` on raw uint16 bit views, dumped to
`.npy` per build and compared host-side). Base build `+55e336bee`
(scalar kernel only) vs head build `+c00470bf8` (sg kernel admitted).

## Interleaved ABBA x3 (medians of 6 runs/arm, GB/s)

Per AGENTS.md the A/B sides are two independent builds with different
source stamps and clean CMake caches: **arm A** = wheel built at merge
base `55e336bee` (`+55e336bee` stamp, previous scalar kernel),
**arm B** = wheel built at PR head `c00470bf8` (`+c00470bf8` stamp,
`FastRmsNormF16Sg` admitted). Each arm is a fresh process with
`PYTHONPATH`/`LD_LIBRARY_PATH` pointed at its own build output; the two
version stamps were asserted to differ and to match their intended
commits before any number was recorded.

Runs 1–2 (earlier same-build env-flip ABBA, kept for the record — they
informed the `<= 384` gate cap):

Run 1 (v1 admission gate `row_length <= 512`; the evidence that set
the final `<= 384` cap):

| shape | scalar (`=0`) | sg (`=1`) | delta | note |
|---|---:|---:|---:|---|
| 524288x64 | 34.5 | 39.5 | **+14.5%** | admitted |
| 65536x384 | 95.1 | 107.9 | **+13.5%** | admitted |
| 524288x128 | 66.5 | 71.2 | **+7.1%** | admitted |
| 131072x320 | 105.3 | 109.7 | **+4.2%** | admitted |
| 2048x128 | 5.4 | 5.4 | +0.9% | admitted (wash) |
| 524288x192 | 95.9 | 95.5 | -0.4% | admitted (wash) |
| 65536x512 | 122.2 | 120.4 | **-1.5%** | excluded by final gate |
| 8192x512 | 58.5 | 55.0 | **-6.0%** | excluded by final gate |
| 524288x512 | 199.5 | 199.7 | +0.1% | gate-excluded both arms |
| 524288x384 | 16.8 | 17.1 | +1.8% | gate-excluded both arms |
| 524288x320 | 15.4 | 16.3 | +5.8% | gate-excluded both arms |

"Gate-excluded both arms" = `output_size > 131072` at
`row_length > 256`, so `=1` ran the same scalar kernel; the deltas
are repeat-run noise. The ~17 GB/s rows show a pre-existing scalar
cliff at very large grids (200 GB/s at 512-wide vs 17 at 384/320-wide
x 524288 rows) that affects both kernels identically and is outside
this change's scope.

Run 2 (final gate `row_length <= 384`, same-build env-flip on the
pre-rebase commit `67e9b47ac`; superseded for the A/B comparison by
run 3 below, kept for the record). Some mid-run arms show both-side
drift (a transient CPU load burst passed the guard's settle check);
medians over 6 runs/arm:

| shape | scalar (`=0`) | sg (`=1`) | delta | note |
|---|---:|---:|---:|---|
| 524288x64 | 34.15 | 38.2 | **+11.9%** | admitted |
| 65536x384 | 94.05 | 104.65 | **+11.3%** | admitted |
| 524288x128 | 66.3 | 68.9 | **+3.9%** | admitted |
| 131072x320 | 102.85 | 104.5 | **+1.6%** | admitted |
| 2048x128 | 5.05 | 5.1 | +1.0% | admitted (wash) |
| 524288x192 | 95.45 | 92.7 | -2.9% | admitted (wash) |
| 65536x512 | 119.4 | 116.9 | -2.1% | gate-excluded both arms |
| 8192x512 | 56.75 | 54.55 | -3.9% | gate-excluded both arms |
| 524288x512 | 197.6 | 196.55 | -0.5% | gate-excluded both arms |
| 524288x384 | 18.85 | 18.4 | -2.4% | gate-excluded both arms |
| 524288x320 | 16.45 | 16.5 | +0.3% | gate-excluded both arms |

With the final gate every 512-wide and every >131072-row shape runs
the identical scalar kernel on both arms — the deltas there are pure
run-to-run noise and confirm the exclusion is live. Admitted shapes
repeat the run-1 wins (+4..+14% in run 1's quieter window, +2..+12%
here); 192-wide is a wash in both runs.

Run 3 — **final two-build ABBA** (base `+55e336bee` vs head
`+c00470bf8`, clean CMake caches; this run's provenance/trace/bits
blocks above):

| shape | base GB/s | head GB/s | delta | note |
|---|---:|---:|---:|---|
| 524288x64 | 34.50 | 39.65 | **+14.9%** | admitted |
| 65536x384 | 95.05 | 107.55 | **+13.2%** | admitted |
| 524288x128 | 66.40 | 71.30 | **+7.4%** | admitted |
| 131072x320 | 105.90 | 109.80 | **+3.7%** | admitted |
| 2048x128 | 5.40 | 5.45 | +0.9% | admitted (wash) |
| 524288x192 | 95.80 | 95.75 | -0.1% | admitted (wash) |
| 65536x512 | 120.55 | 119.65 | -0.7% | gate-excluded both arms |
| 8192x512 | 57.65 | 57.00 | -1.1% | gate-excluded both arms |
| 524288x512 | 200.60 | 200.60 | +0.0% | gate-excluded both arms |
| 524288x384 | 17.50 | 17.55 | +0.3% | gate-excluded both arms |
| 524288x320 | 16.40 | 16.20 | -1.2% | gate-excluded both arms |

The two-build comparison reproduces the env-flip results with
independent binaries: +14.9%, +13.2%, +7.4%, +3.7% on the admitted
shapes, and every gate-excluded shape within ~1% between the two
builds (run-to-run noise — the base build can only run the scalar
kernel, so identical medians there also confirm the gate keeps 512+
and huge-grid rows on it).

## Exact command

Ran as one idle-guard GPU ticket (`class=perf timed quiet-host` on the
M1 Max lab host — `quiet-host` holds admission until the host is idle,
so the job starts inside a settled window); each arm is a fresh
process under the ticket's lock:

```bash
# Each arm in its own worktree with its own clean-cache build:
#   arm A: ~/scratch/w99-f16sg-base  (+55e336bee, scalar only)
#   arm B: ~/scratch/w99-f16sg       (+c00470bf8, sg admitted)
export PYTHONPATH=$PWD/.work/mlx/build/lib.linux-aarch64-cpython-314
export LD_LIBRARY_PATH=$PWD/.work/mlx/build/temp.linux-aarch64-cpython-314/mlx.core
python3 rms_f16_final.py
```

`rms_f16_final.py`: for each (rows, cols) pair, `x =
mx.random.normal((rows, cols)).astype(mx.float16)`, `w =
mx.ones((cols,), f16)`, `mx.eval(x, w)`, 3 warmup + 15 timed evals of
`mx.fast.rms_norm(x, w, 1e-6)`, prints `rows*cols*4/t` GB/s (2 bytes
read + 2 bytes written per element; the norm's weight row is
negligible).

## Timing and thermal procedure

- Interleaved ABBA, 3 rounds; each arm is a fresh process (device
  open + warmup + measure + close), alternating base/head builds to
  cancel drift and any other-lane GPU load; the guard ticket
  serializes the whole sweep behind `/tmp/m1-gpu.lock`.
- The M1 Max unit ran no other GPU work during the measured arms.
  The guard job's start/end scans found zero foreign GPU handles and
  zero GPU-cycles consumers across the run (counts and verdicts only,
  per the receipt rules — no raw `ps` output):

  ```
  SETTLE runnable=0.2200 SETTLED
  GPU-TIMEOUTS before=0 boot=f01f6a61-316a-4487-8252-fddb2719752e
  FOREIGN-GPU-START 2026-12-06T07:27:23Z count=0
  FOREIGN-GPU-USED count=0
  GPU-TIMEOUTS after=0 delta=0
  ```
- ~0.4 s per measured shape; no sustained thermal load.

## Device reopen result

Vulkan device open/close verified clean on this build: each ABBA arm
and each bit-identity dump process opened and closed the device
(18 process launches) with zero Vulkan errors.

## Notes

- Width 128 is the decode-relevant case (per-row qk-norm head_dim);
  decode widths 64-256 are where the f16 trio fires per block.
- The gate mirrors the bf16 sg kernel's measured two-axis form,
  tightened one width step by this run: `row_length <= 384 AND
  (row_length <= 256 OR output_size <= 131072)`. Wide-row losses at
  large grids are the reason the second axis exists; the width cap is
  set by the width-512 losses in the run-1 table (a v1 gate at
  `<= 512` measured those before the cap moved to 384).

## Verification

- Doctest `FastRmsNormF16Sg is bit-identical to the f16 norm across
  widths` in `tests/omarchy/test_sdpa_norm_regression.cpp`: 0-ULP vs
  the env-forced scalar/trio paths across widths {64,96,128,192,
  320,384,512,1024} x rows {128,997}, vector/scalar/offset weights,
  trio and standalone routes; pins kernel selection
  (`FastRmsNormF16Sg` at admitted widths <=384, the previous kernel
  at widths 512 and 1024).
  Run on-device (M1 Max): 6 test cases, 228 assertions, all passed.
- Shader compiles under `glslc` on the M1 toolchain.

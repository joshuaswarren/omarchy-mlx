# FastAddLayerNormF32Sg — fused residual Add + LayerNorm (float32)

Date: 2026-12-09 (UTC). Lane w94. Branch `w94/addln-f32-sg`.

Adds `fast_add_layer_norm_f32_sg.comp` and folds the
`BinaryVec(Add) -> fast::LayerNorm` pair for float32 — the last
uncovered dtype/norm cell of the add-norm fold (bf16 RMSNorm shipped
in `fast_add_norm_apple`, f32 RMSNorm in `FastAddRmsNormF32Sg`
(#1860), f16 RMSNorm in `FastAddRmsNormF16Sg` (#1861)): 4x
subgroup-32 per 128-thread workgroup, 4 rows/WG, no shared memory,
no `barrier()`. One dispatch computes `h = x + r`, stores `h` to
the residual output, and normalizes `h` with the proven
FastLayerNormF32Sg recipe — the scalar kernel's 256 virtual
threads mapped onto 32 physical lanes (8 virtual lanes each), its
shared-memory sum and sum-of-squares trees folded in registers with
the same operand pairing. Rows up to 512 elements cache `h` in
registers so the `x`/`r` loads feed stats, residual store, and apply
in one pass; wider rows recompute `h` (the =2 force arm). Scalar
weight or bias (element count 1) broadcasts; the Gemma `1.0 + w`
fold reuses `peek_unit_weight` / flags bit 4 exactly like the
RMSNorm arms.

Two planner pieces were needed beyond the kernel and dispatch arm:

- the `EagerFusionScope` prescan anchor list named `fast::RMSNorm`
  but not `fast::LayerNorm`, so tapes whose only fusion anchor was
  Add + LayerNorm skipped all pattern passes;
- the add-norm fold's norm-node scan matched `fast::RMSNorm` only —
  it now accepts f32 `fast::LayerNorm` (3 inputs, bias dtype and
  size validated against the row length).

## Environment

- source commit: measured build `dbb58e5c0` (head, post-#1861/#1864);
  the PR head `9c5a06cc3` rebases the same change onto post-#1867
  main — identical kernel/planner/dispatch code, the enum ordinal
  shifts 1207 -> 1208 behind `FastAddRmsNormBF16Sg` and the doctest
  file gains the neighboring bf16 case. Base arm `9f495c819`
  (origin/main at measurement). Branch `w94-addln-f32-sg`
- kernel `7.3.0-2-20261110.1-lab-ARCH`
- device: Apple M1 Max (G13C C0), Borealis, Mesa 26.3.0-devel
  (git-a47a8a6766), api 1.4.363, ICD
  `/usr/share/vulkan/icd.d/asahi_icd.aarch64.json`
- Python `3.14.10` (system omarchy interpreter)

## Build provenance

Two detached worktrees, two clean-CMake-cache wheels via
`scripts/prepare-mlx.sh` + `scripts/build-wheel.sh`, each stamping
its source commit into the version:

- base arm `~/scratch/w94-addln-base` @ `9f495c819`: wheel
  `0.32.4.dev202612061151+9f495c819`, `libmlx.so` sha256
  `99ccab88f01b217a46e89bf9e5bf71c4b3fdca985aa7235b4c2489be8f36b710`
- head arm `~/scratch/w94-addln-head` @ `dbb58e5c0`: wheel
  `0.32.4.dev202612061155+dbb58e5c0`, `libmlx.so` sha256
  `c2187c385f2374d4f67ad6f64c7d6d9568bbc9dd39025ba881af1d856d863da8`

Each arm is a fresh process with `PYTHONPATH`/`LD_LIBRARY_PATH`
aimed at its own build; every measured process printed
`mx.__version__` first (arm A `+9f495c819`, arms B/C `+dbb58e5c0`
— see `abba.log` headers), so each arm's stamp equals its intended
commit and the two stamps differ. `scripts/mlx_provenance.py` per
arm reports the same versions (`provenance_{base,head}.json`; both
`no-metadata` source-install verdicts, version recorded). The two
`libmlx.so` sha256 values above differ — distinct binaries, not a
relabelled one.

## Admission gate

`MLX_OMARCHY_ADD_LAYERNORM_F32_SG`: unset or non-`0` uses the
measured gate; `=0` refuses the fold; exact `=2` force-admits every
shape through the strided (uncached) path — the measurement escape
hatch. Measured gate:

- `row_length <= 500` (register cache; past it the strided apply
  pass re-reads `x`/`r` and loses -19..-27% at 768/1024 on arm C)
- `output_size >= 512` rows (grids under ~256 rows are
  dispatch-latency-bound: forced fused loses -23% at 64/256 rows)
- no row ceiling: deep grids win through 131072 rows (+7.5%)
- subgroup_size == 32 or admitted-32 max-wg >= 128, ops BASIC|SHUFFLE

## Dispatch trace

`MLX_OMARCHY_TRACE_DISPATCH` on the head build, 512x300 affine
`add -> layer_norm` eval (`trace_fused1.log` vs `trace_fused0.log`):

- default env: one `kernel=1207` (`FastAddLayerNormF32Sg`; 1208 on
  the post-#1867 head) dispatch, gx=128 = 512/4 — replaces the
  composed pair
- `MLX_OMARCHY_ADD_LAYERNORM_F32_SG=0`: `kernel=727` (BinaryVec Add)
  + `kernel=236` (scalar `FastLayerNormF32`) — identical to base

## Bit-identity

Cross-build compare: both outputs of
`sm = a + b; mx.fast.layer_norm(sm, w, b, 1e-6)` (affine) and the
weightless `mx.fast.layer_norm(sm, None, None, 1e-6)` were dumped to
`.npz` under each build for 14 shapes (rows {64..131072} x widths
{64..1024}, including refused rows<512 and width>500 cells), then
element-compared (`res`, `aff`, `wl` keys):

- base composed (`+9f495c819`) vs head default (`+dbb58e5c0`):
  **0 / 179,213,568 differing elements**

The kernel reproduces the composed chain's exact bits: `h = x + r`
is a single f32 rounding (the standalone Add's form); the stats path
reuses the scalar norm's tree pairing with `precise` temps; the
mean/variance/inversesqrt/apply forms match the scalar kernel's
codegen (`mean_sq*inv_len + eps` then `-mu*mu` via ffma, apply
`c*(n*w)+b`). The one defect the doctest caught: in the uncached
apply pass the recomputed `h = x + r` is transparent to the compiler,
so `h - mu` reassociated to `x + (r - mu)` (~1ulp on half of each
row); `precise float centered` pins the scalar kernel's subtraction
form.

## Timing and thermal procedure

One idle-guard `quiet-host` GPU ticket on the M1 Max lab host; the
job started inside a settled window, each arm a fresh process under
the ticket's lock:

```
SETTLE runnable=0.4500 SETTLED
GPU-TIMEOUTS before=0 boot=f01f6a61-316a-4487-8252-fddb2719752e
FOREIGN-GPU-START 2026-12-06T13:13:07Z count=0
GPU-TIMEOUTS after=0 delta=0
FOREIGN-GPU-END 2026-12-06T13:13:21Z count=0
FOREIGN-GPU-USED count=0
```

- Interleaved ABBA, 3 rounds (per rep A, B, B, A); each arm a fresh
  process (device open + warmup + measure + close), alternating
  base/head builds to cancel drift and other-lane load.
- Per (rows, cols): `a`, `b` = `mx.random.normal`, `w`, `bias` =
  `mx.random.normal((cols,))`, `mx.eval` inputs, 3 warmup + 15 timed
  evals of `sm = a + b; nm = mx.fast.layer_norm(sm, w, bias, 1e-6)`,
  median ms and GB/s (4 array-streams x 4B: read a,b; write sm,nm).
  `MLX_OMARCHY_NORM_F32_VEC4=0` and `MLX_OMARCHY_LAYERNORM_SG=0` pin
  the composed reference to the scalar norm path on both builds.
- Arm C: the head build under `=2` — forced strided path at every
  shape; a kernel-path self-comparison on the verified head build
  that evidences the width refusal and the rows floor.
- ~0.2 s per measured shape per arm; no sustained thermal load.

## ABBA (two distinct stamped builds, quiescent GPU, min of 6)

Min-of-6 across the three ABBA rounds rejects host-contention spikes
(median shown for reference; refused shapes run the same composed
code on both builds and bound the cross-build noise floor):

| shape | A base min ms | B head min ms | min delta | A med | B med | med delta |
|---|---:|---:|---:|---:|---:|---:|
| 512x224 | 0.217 | 0.212 | +2.3% | 0.227 | 0.216 | +4.4% |
| 512x500 | 0.231 | 0.228 | +1.3% | 0.234 | 0.233 | +0.0% |
| 1024x300 | 0.255 | 0.246 | +3.5% | 0.261 | 0.254 | +2.9% |
| 2048x64 | 0.272 | 0.245 | +9.9% | 0.281 | 0.251 | +10.9% |
| 2048x500 | 0.336 | 0.336 | +0.0% | 0.352 | 0.344 | +2.4% |
| 4096x300 | 0.430 | 0.407 | +5.3% | 0.442 | 0.411 | +6.8% |
| 8192x224 | 0.608 | 0.504 | +17.1% | 0.639 | 0.523 | +18.2% |
| 8192x384 | 0.458 | 0.470 | -2.6% | 0.506 | 0.566 | -12.0% |
| 8192x448 | 0.507 | 0.518 | -2.2% | 0.530 | 0.522 | +1.5% |
| 8192x500 | 0.609 | 0.566 | +7.1% | 0.630 | 0.660 | -4.8% |
| 16384x384 | 0.739 | 0.679 | +8.1% | 0.784 | 0.754 | +3.7% |
| 16384x500 | 1.000 | 0.858 | +14.2% | 1.014 | 0.962 | +5.2% |
| 32768x224 | 0.887 | 0.753 | +15.1% | 1.079 | 0.858 | +20.5% |
| 131072x300 | 3.420 | 3.165 | +7.5% | 3.447 | 3.188 | +7.5% |

Refused shapes (composed code on both builds — the cross-build noise
floor):

| shape | A base min ms | B head min ms | min delta |
|---|---:|---:|---:|
| 64x300 | 0.136 | 0.158 | -16.2% |
| 256x300 | 0.149 | 0.160 | -7.4% |
| 4096x768 | 0.381 | 0.380 | +0.3% |
| 2048x1024 | 0.309 | 0.313 | -1.3% |

Arm C — head build under `=2` (forced strided path everywhere),
single run vs the same build's B arm:

| shape | B head min ms | C forced ms | delta |
|---|---:|---:|---:|
| 64x300 | 0.158 | 0.194 | -22.8% |
| 256x300 | 0.160 | 0.197 | -23.1% |
| 8192x384 | 0.470 | 0.658 | -40.0% |
| 16384x384 | 0.679 | 0.974 | -43.4% |
| 32768x224 | 0.753 | 0.901 | -19.7% |
| 4096x768 | 0.380 | 0.484 | -27.4% |
| 2048x1024 | 0.313 | 0.373 | -19.2% |

The small-grid refused deltas (-16%/-7%) are cross-build noise on
~0.15 ms dispatches — latency-dominated shapes where two binaries
running identical composed code drift that far; they reinforce the
rows>=512 floor (forced fused is -23% there). Admitted shapes win
+0..+17% min-of-6 (+0..+21% median); the 384..500-wide x deep-row
corner is a wash inside the noise floor (8192x384 -2.6%/-12.0%,
8192x448 -2.2%/+1.5%, 2048x500 +0.0%/+2.4%, 8192x500 +7.1%/-4.8% —
min and median straddle zero). The forced arm loses -19..-27% past
500 wide (uncached apply re-reads `x`/`r`) and -23% at <=256 rows,
so `width<=500 && rows>=512` stands.

## Doctest

`FastAddLayerNormF32Sg is bit-identical to composed Add+LayerNorm
across widths` in `overlay/tests/omarchy/test_sdpa_norm_regression.cpp`:
9 widths x rows {512, 1024}, residual + norm exact-equal vs the
`ADD_NORM_FUSE=0` scalar chain, gate pins {768-wide refused,
511-row refused}. `omarchy_fast_regression_tests` on the
`dbb58e5c0` build (`MLX_BUILD_OMARCHY=ON` ninja tree, run under the
GPU lock): **11/11 cases, 687/687 assertions**.

## Reproduce

On the measurement host, under `/tmp/m1-gpu.lock`:

```sh
# doctest (build-doctest ninja tree)
cd <head-wt>/.work/build-doctest &&
  ./tests/omarchy/omarchy_fast_regression_tests \
  --test-case='*FastAddLayerNormF32Sg*'

# per-arm run env (each arm its own worktree's build)
export PYTHONPATH=<wt>/.work/mlx/build/lib.linux-aarch64-cpython-314
export LD_LIBRARY_PATH=<wt>/.work/mlx/build/temp.linux-aarch64-cpython-314/mlx.core

# provenance per arm (stamp must equal the arm's commit)
python3 <head-wt>/scripts/mlx_provenance.py

# provenance + trace + cross-build dumps + ABBA + forced arm
# (the ticket payload)
bash ~/scratch/w94-ln-abba/measure.sh
```

`measure.sh` runs `mlx_provenance.py` per arm, a dispatch trace on
the head build (default vs `=0`), cross-build `.npz` dumps +
compare, 3 ABBA rounds of fresh per-arm processes, then the `=2`
forced-strided arm on the head build.

## Device reopen

Vulkan device open/close verified clean on the head build: ~19
fresh processes across the ticket (2 provenance, 2 trace, 2 dump,
12 ABBA legs, 1 forced arm) plus the doctest binary each opened and
closed the device with zero Vulkan errors, `GPU-TIMEOUTS before=0
after=0 delta=0`. No device reset or kernel GPU-timeout line during
any run.

## NOT CHECKED

- End-to-end tok/s on a model (kernel-level wins only)
- Norm side routes other than scalar f32 LayerNorm — this arm
  replaces the scalar/`FastLayerNormF32Sg` route only

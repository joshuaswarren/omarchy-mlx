# FastAddLayerNormF32Sg — fused residual Add + LayerNorm (float32)

Date: 2026-12-09 (UTC). Lane w94. Branch `w94/addln-f32-sg`.

Adds `fast_add_layer_norm_f32_sg.comp` and folds the
`BinaryVec(Add) -> fast::LayerNorm` pair for float32 — the last
uncovered dtype/norm cell of the add-norm fold (bf16 RMSNorm shipped
in `fast_add_norm_apple`, f32 RMSNorm in `FastAddRmsNormF32Sg`, f16
RMSNorm is a separate open PR): 4x subgroup-32 per 128-thread
workgroup, 4 rows/WG, no shared memory, no `barrier()`. One dispatch
computes `h = x + r`, stores `h` to the residual output, and
normalizes `h` with the proven FastLayerNormF32Sg recipe — the
scalar kernel's 256 virtual threads mapped onto 32 physical lanes
(8 virtual lanes each), its shared-memory sum and sum-of-squares
trees folded in registers with the same operand pairing. Rows up to
512 elements cache `h` in registers so the `x`/`r` loads feed stats,
residual store, and apply in one pass; wider rows recompute `h`
(the =2 force arm). Scalar weight or bias (element count 1)
broadcasts; the Gemma `1.0 + w` fold reuses `peek_unit_weight` /
flags bit 4 exactly like the RMSNorm arm.

Two planner pieces were needed beyond the kernel and dispatch arm:

- the `EagerFusionScope` prescan anchor list named `fast::RMSNorm`
  but not `fast::LayerNorm`, so tapes whose only fusion anchor was
  Add + LayerNorm skipped all pattern passes;
- the add-norm fold's norm-node scan matched `fast::RMSNorm` only —
  it now accepts f32 `fast::LayerNorm` (3 inputs, bias dtype and
  size validated against the row length).

## Environment

- source: `w94/addln-f32-sg` head; measured build stamped
  `0.32.4.dev202612060628+d5fd1f6f3` — the `.work` tree was prepared
  before #1860 merged, then re-synced with the post-#1860 overlay plus
  this change's diff (merged `FastAddRmsNormF32Sg` = kernel 1204 and
  this kernel = 1206 both observed in dispatch traces)
- loaded `libmlx.so` sha256 `7ff2e7dd8acee6ed71ff5dca7259bd407ad1d3d4e031feb61b3a1233f0c84ace`,
  `mlx.core` ext sha256 `20314432a2768d737a87538e43224c2faa22d1a07558eeec4b864236a7af2250`
- kernel `7.3.0-2-20261110.1-lab-ARCH`
- device: Apple M1 Max (G13C C0), Borealis, Mesa 26.3.0-devel
  (git-a47a8a6766), api 1.4.363, ICD
  `/usr/share/vulkan/icd.d/asahi_icd.aarch64.json`

Build provenance: the ABBA arms and bit-identity dumps run on ONE
build — `libmlx.so` sha256 above, `mx.__version__`
`0.32.4.dev202612060628+d5fd1f6f3` equals the worktree commit at
configure time plus the re-synced overlay (post-#1860 main content
plus this change's diff; now committed as the PR head). The arms
differ by env dispatch toggles (`MLX_OMARCHY_ADD_NORM_FUSE`,
`MLX_OMARCHY_ADD_LAYERNORM_F32_SG`, `MLX_OMARCHY_LAYERNORM_SG`,
`MLX_OMARCHY_NORM_F32_VEC4`), not by binary, so the distinct-stamp
A/B rule does not apply; the single stamp is asserted against the
source commit here.

## Admission gate

`MLX_OMARCHY_ADD_LAYERNORM_F32_SG`: unset or non-`0` uses the
measured gate; `=0` refuses the fold; exact `=2` force-admits every
shape (measurement escape hatch). Measured gate:

- `row_length <= 500` (register cache; past it the strided apply
  pass re-reads `x`/`r` and loses -17..-18% at 768/1024 on the =2
  arm)
- `output_size >= 512` rows (grids under ~256 rows are
  dispatch-latency-bound: -3..-12% on the boundary recheck)
- no row ceiling: deep grids win through 131072 rows (+10%)
- subgroup_size == 32 or admitted-32 max-wg >= 128, ops BASIC|SHUFFLE

## Bit-identity

Same-process arm-toggle compare (the planner reads the fuse env per
eval), composed arm `ADD_NORM_FUSE=0` (add + scalar `FastLayerNormF32`
with `LAYERNORM_SG=0`, `VEC4=0`) vs forced arm `SG=2`, 24 shapes
rows{512..32768} x widths{64..2048}, residual + norm outputs, affine
and weightless:

- fused vs composed: **0 / 108,756,992 differing elements**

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

## Dispatch trace

`MLX_OMARCHY_TRACE_DISPATCH` on the gated build:

- `512x300`  -> `FastAddLayerNormF32Sg` (kernel 1206, gx=128 = 512/4)
- `511x300`  -> BinaryVec Add + `FastLayerNormF32` scalar (below the
  row floor, fold refused)
- `2048x768` default -> composed (width > 500); `=2` -> fused,
  gx=512 = 2048/4 (strided force arm)

## ABBA (quiescent GPU, idle-guard ticket)

Interleaved max-of-3 GB/s, `FUSE=0` composed vs `SG=1` gate vs
`SG=2` forced, 40 timed iterations after 15 warmup, min-of-40 per
rep; GB/s = 4-array essential traffic (x,r reads + res,norm writes)
/ t on both arms. Run under idle-guard `quiet-host` (runnable < 0.5
settle). Run audit: `FOREIGN-GPU-USED count=0`, zero CPU delta on
every fd holder.

| shape | composed | fused | delta | forced | forced-d |
|---|---:|---:|---:|---:|---:|
| 1x224 | 0.0 | 0.0 | +3% | 0.0 | -9% |
| 1x2048 | 0.2 | 0.2 | -3% | 0.1 | -44% |
| 8x300 | 0.2 | 0.2 | -1% | 0.2 | -15% |
| 32x224 | 0.6 | 0.7 | +12% | 0.6 | -9% |
| 64x500 | 2.9 | 3.2 | +10% | 2.5 | -13% |
| 512x96 | 3.9 | 4.4 | +11% | 4.3 | +9% |
| 512x224 | 8.7 | 9.0 | +4% | 9.0 | +3% |
| 1024x300 | 18.5 | 19.8 | +7% | 19.5 | +5% |
| 2048x64 | 7.6 | 8.9 | +18% | 8.9 | +17% |
| 2048x500 | 49.5 | 51.0 | +3% | 51.1 | +3% |
| 4096x300 | 45.1 | 48.3 | +7% | 49.2 | +9% |
| 8192x224 | 55.1 | 66.0 | +20% | 63.9 | +16% |
| 8192x500 | 131.7 | 127.8 | -3% | 127.3 | -3% |
| 16384x384 | 151.3 | 166.3 | +10% | 165.8 | +10% |
| 32768x224 | 135.2 | 171.8 | +27% | 174.4 | +29% |
| 4096x768 | 107.5 | 107.4 | -0% | 88.1 | -18% |
| 2048x1024 | 75.9 | 77.4 | +2% | 62.8 | -17% |
| 131072x300 | 183.3 | 201.2 | +10% | 201.1 | +10% |

Boundary recheck (second quiet run, `FOREIGN-GPU-USED count=0`):

| shape | composed | fused | delta |
|---|---:|---:|---:|
| 8192x500 | 111.3 / 132.9 | 112.8 / 134.1 | +1% / +1% |
| 16384x500 | 177.2 | 170.7 | -4% |
| 4096x500 | 66.0 | 64.6 | -2% |
| 8192x384 | 103.5 | 109.1 | +5% |
| 8192x448 | 114.4 | 127.0 | +11% |
| 32x300 | 1.1 | 1.0 | -12% |
| 64x300 | 1.5 | 1.5 | -3% |
| 128x300 | 3.0 | 2.9 | -3% |
| 256x300 | 6.0 | 5.8 | -4% |
| 128x224 | 2.2 | 2.3 | +1% |
| 256x224 | 4.6 | 4.6 | -1% |

Admitted shapes (width <=500, rows >=512) win +3..+29%; the
500-wide x deep-row corner is a +-4% wash (8192x500 measured -3%
then +1%/+1%). Rows under 512 lose -3..-12% (latency-bound) ->
floor=512. The =2 forced arm loses -17..-18% past 500 wide (the
uncached apply pass re-reads x and r) -> width<=500 stands.

## Doctest

`FastAddLayerNormF32Sg is bit-identical to composed Add+LayerNorm
across widths` in `overlay/tests/omarchy/test_sdpa_norm_regression.cpp`:
9 widths x rows {512, 1024}, residual + norm exact-equal vs the
`ADD_NORM_FUSE=0` scalar chain, gate pins {768-wide refused,
511-row refused}. `omarchy_fast_regression_tests`: 10/10 cases,
530/530 assertions on the receipt build.

## Reproduce

On the measurement host, under `/tmp/m1-gpu.lock`:

```sh
# doctest (build-doctest ninja tree)
cd <worktree>/.work/build-doctest &&
  ./tests/omarchy/omarchy_fast_regression_tests \
  --test-case='*FastAddLayerNormF32Sg*'

# bit-identity sweep
cd <worktree>/.work/mlx &&
  PYTHONPATH=$PWD/python MLX_OMARCHY_NORM_F32_VEC4=0 \
  MLX_OMARCHY_LAYERNORM_SG=0 python3 ~/w94_addln_bitexact.py

# ABBA (quiet-host ticket payload)
cd <worktree>/.work/mlx &&
  PYTHONPATH=$PWD/python python3 ~/addln_abba.py

# device reopen (fresh process opens GPU; matmul + 4-bit
# quantized_matmul vs the CPU stream)
PYTHONPATH=$PWD/python python3 ~/w94_reopen.py
```

## Device reopen

Fresh-process reopen after the timing runs: `device: Device(gpu, 0)`,
`device_name: Apple M1 Max (G13C C0)`, matmul max|gpu-cpu|=0.00e+00,
4-bit qmm max|gpu-cpu|=1.34e-05, `REOPEN_OK`. No device reset or
kernel GPU-timeout line during any run.

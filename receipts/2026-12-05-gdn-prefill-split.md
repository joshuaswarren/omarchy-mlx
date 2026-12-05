# GDN prefill two-dispatch Prep+Walk split

## Claim

`fast::gated_delta_update` prefill on the coopmat batch route (T >= 64, below
the kkt/qkt hoist boundary at T >= 512) now dispatches
`GatedDeltaPrefillCoopmatSplitPrepBF16` (heads x chunks) +
`GatedDeltaPrefillCoopmatSplitWalkBF16` (heads x Dv/32) instead of the single
`GatedDeltaPrefillCoopmatBatchBF16` when `MLX_OMARCHY_GDN_SPLIT` is unset or
nonzero. `=0` restores the single-dispatch route.

- Outputs are **bit-identical** to the batch kernel: the Prep pass computes
  each chunk's state-independent tiles (K.K^T, Q.K^T, N rescale, the (I+N)^-1
  Neumann series, QKt_tri, diag(beta)V) with the same staging loads, the same
  cooperative-matrix operand roles, and the same accumulation order; the Walk
  pass replays the serial recurrence (gamma/beta prefix, (gamma beta K).S and
  (gamma Q).S over kk, delta = Tinv . (bV - m2), y rows, 4-wave state update)
  verbatim. The serial path sheds the chunk-local matmuls it recomputed per
  Dv-slice workgroup.
- Scratch: `Hv x ceil(T/8) x 1152` f32 per call (4.7 MB at T=512, Hv=16).
- Measured: ~13% faster on the isolated op (3.27 ms -> 2.83 ms at T=360,
  Hv=16) and ~13% on matched model prefill (Qwen3.5-2B-4bit, 360-token
  prefill, ABBA: 364 ms -> 317 ms wall).

## Environment

- Host: a lab Linux aarch64 box, GPU `Intel(R) Arc(tm) Pro B60
  Graphics (BMG G21)` (`vulkaninfo --summary` deviceName).
- OS/kernel: `7.3.0-2-20261110.1-lab-ARCH`.
- Vulkan driver: Intel open-source Mesa `26.3.1`
  (DRIVER_ID_INTEL_OPEN_SOURCE_MESA).
- Wheel: `mlx_omarchy-0.32.4.dev202612051727+db0859f75-cp314-cp314-linux_aarch64.whl`
  (built from `db0859f75` plus the PR working-tree changes; shaders compiled
  with `glslc --target-env=vulkan1.3`).
- Binary provenance (`scripts/mlx_provenance.py` against the loaded
  `libmlx.so`): `verified: match`, `dist_version ==
  0.32.4.dev202612051727+db0859f75 == mx.__version__`,
  `version_match: true`, all RECORD entries match.
- Model: `mlx-community/Qwen3.5-2B-4bit` (HF snapshot, 4-bit group-64 affine)
  via `mlx_lm` `0.1.dev986+gb568d00c1`.

## Correctness

Python check (`~/scratch/w7t-split-verify.py`): for T in {96, 100, 352, 360},
Hv in {16, 32}, seeds {10, 20}, `MLX_OMARCHY_GDN_SPLIT=0` vs `=1` outputs
compare byte-identical on y (bf16) and final_state (f32) - 16/16 combos,
`BIT_IDENTICAL: True`.

New doctest `GDN coopmat split pair is bit-identical to the batch kernel` in
`test_gdn_maskless_correctness.cpp` asserts the same byte equality for
T in {96, 100, 352} x rep {1, 2} (non-zero initial state) plus the dispatched
kernel ids: `GatedDeltaPrefillCoopmatBatchBF16` under SPLIT=0,
`GatedDeltaPrefillCoopmatSplitWalkBF16` under SPLIT=1.

Suite result on hardware: `omarchy_gdn_maskless_correctness_tests`
9/9 cases, 1658/1658 assertions - every pre-existing fp64-tolerance case now
runs through the split pair (it is the default route).

## Performance

Isolated op (`mx.fast.gated_delta_update`, T=360, Hv=16, median of 30):
SPLIT=0 3269.2 us, SPLIT=1 2828.4 us (min 3069.3 -> 2764.1).

Model prefill (Qwen3.5-2B-4bit, fixed 360-token prompt, `model(prompt)`,
ABBA reps 0/1/0/1/0/1, median of per-rep medians):
SPLIT=0 364.35 ms, SPLIT=1 317.18 ms.

The gain exceeds the raw serial-loop savings because the Prep dispatch also
removes the per-workgroup redundancy the batch kernel paid (each of the four
Dv-slice workgroups recomputed the full chunk tile algebra) and overlaps
tile work across heads and chunks.

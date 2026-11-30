# mlx upstream drift audit — 2026-11-29

Probe: upstream main `c23a35c9e6f4b26a2b851dda8c9e0630d13069ad` vs our 53-patch series
(`tools/upstream-compat-check.sh probe c23a35c9...`) — result: **33/53 patches fail**
to apply. Classification below: every failed patch's added lines were grepped against
the upstream tree at the same commit; a patch whose every added line already exists
upstream is a **no-op** (absorbed), anything else is **drifted** and needs rework.

## No-op — absorbed by upstream main (19)

| patch | absorbed lines |
|---|---|
| mlx-view-offset.patch | 12/12 |
| mlx-eval-cleanup-deadlock.patch | 30/30 |
| mlx-shared-buffer-reshape-contiguity.patch | 16/16 |
| mlx-view-last-axis-stride.patch | 13/13 |
| mlx-view-contiguity-flags.patch | 25/25 |
| mlx-multioptimizer-empty-group.patch | 29/29 |
| mlx-as-strided-contiguity.patch | 39/39 |
| mlx-vmap-scatter-axis.patch | 45/45 |
| mlx-logcumsumexp-float-promote.patch | 5/5 |
| mlx-reduce-large-offsets.patch | 17/17 |
| mlx-sort-collapse-unsorted-axes.patch | 12/12 |
| mlx-fft-vmap-odd-irfft.patch | 41/41 |
| mlx-cpu-compile-cache-race.patch | 23/23 |
| mlx-slice-noncontig-start-cpu.patch | 8/8 |
| mlx-clip-grad-norm-fp16.patch | 14/14 |
| mlx-pickle-bf16-strides.patch | 5/5 |
| mlx-python-dtype-narrowing.patch | 18/18 |
| mlx-npy-shape-validate.patch | 33/33 |
| mlx-floor-divide.patch | 164/164 |

## Drifted — needs rework (14)

| patch | absorbed / total added lines | drift signal |
|---|---|---|
| mlx-rope-settle-tape.patch | 17/64 | mostly missing from upstream |
| mlx-io-device.patch | 40/138 | mostly missing from upstream |
| mlx-gated-delta-mask.patch | 0/9 | fully gone from upstream |
| mlx-fast-bool-mask-floor.patch | 3/11 | mostly missing from upstream |
| mlx-omarchy-metal-kernel.patch | 4/10 | mostly missing from upstream |
| mlx-gated-delta-raw-gates.patch | 115/200 | context moved around a partially-absorbed change |
| mlx-gdn-conv-decode.patch | 51/216 | mostly missing from upstream |
| mlx-fast-int8-matmul.patch | 74/197 | mostly missing from upstream |
| mlx-fast-exl3-decode.patch | 165/544 | mostly missing from upstream |
| mlx-fast-exl3-moe.patch | 75/308 | mostly missing from upstream |
| mlx-aligned-array-pointer.patch | 14/15 | context moved around a partially-absorbed change |
| mlx-cpu-qmm-fp32-accum.patch | 19/63 | mostly missing from upstream |
| mlx-compile-scalar-output.patch | 25/27 | context moved around a partially-absorbed change |
| mlx-gdn-conv-delta.patch | 56/234 | mostly missing from upstream |

## Clean applies (20)

mlx-build.patch, mlx-no-silent-cpu-fallback.patch, mlx-eager-fusion.patch, mlx-rope-rms-norm.patch, mlx-python-package.patch, mlx-export-dense-constants.patch, mlx-linalg-gpu.patch, mlx-python-buffer.patch, mlx-shadow-export.patch, mlx-omarchy-quantize-errors.patch, mlx-gated-delta-prefill-rows.patch, mlx-omarchy-gdn-pyinit-route.patch, mlx-omarchy-ssm-pyinit-route.patch, mlx-version-time.patch, mlx-fast-rms-norm-gated.patch, mlx-fast-greedy-argmax.patch, mlx-fast-bonsai-qmv.patch, mlx-cpu-distributed-hold-output.patch, mlx-load-scalar-publish.patch, mlx-scalar-load-publish-test.patch.


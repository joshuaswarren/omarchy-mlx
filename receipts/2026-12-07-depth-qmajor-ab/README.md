# Q-major vec4 depth-attention grid: G13C A/B

- Hardware: 16-inch M1 Max MacBook Pro (Apple M1 Max, G13C C0, 32-core GPU), 64 GB.
- Kernel: 7.3.0-2-20261110.1-lab-ARCH.
- Driver: Borealis, Mesa 26.3.0-devel (git-a47a8a6766), system ICD
  (`VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/asahi_icd.aarch64.json`, so the
  Apple GPU is the only device the process sees).
- Wheel: built from this branch at `ee341825226` (the kernel code is identical
  to the PR head). Provenance line the harness printed before any number:

      provenance: mlx-omarchy 0.32.4.dev202612071716+ee341825226 mx=0.32.4.dev202612071716+ee341825226 verified=match harness=ee34182 core.cpython-314-aarch64-linux-gnu.so=sha256:8f82f3d3900a206a libmlx.so=sha256:8b7b71c171090485

- Command, from the branch checkout (exit 0):
  `VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/asahi_icd.aarch64.json flock /tmp/m1-gpu.lock python3 receipts/2026-12-07-depth-qmajor-ab/depth_qmajor_ab.py`
- Procedure: one process, both arms from the same wheel. Arm A sets
  `MLX_OMARCHY_INKLING_DEPTH_QMAJOR=0` (the old `(N, Q, 1)` grid), arm B
  unsets it (the `(N * Q, 1, 1)` q-major default). The variable is read at
  dispatch, so the arms alternate per sample: one warmup sample per arm, then
  7 samples per arm; each sample times `reps` back-to-back calls with
  `mx.eval` after every call (200 reps for N <= 8, 20 for N <= 2048, 5 above).
  Medians below. D = 2304, f32 block bank `(K, 1, N, D)`, `norm` =
  `fast.depth_attention_norm` with per-query bf16 weights, `plain` =
  `fast.depth_attention`.
- Thermal procedure: the arms alternate inside one process, so thermal or
  load drift reaches both arms alike. The host GPU lock was held for the run.
  hwmon and load average before: max 65.9 C, mean 51.9 C over 62 sensors,
  load 0.79 1.47 2.01. After: max 80.7 C, mean 57.3 C over 66 sensors,
  load 0.75 1.44 2.00.
- Parity: SHA-256 of the output bytes (bf16 viewed as uint16) per arm.

| op | K | N | Q | A (N,Q) ms | B q-major ms | B/A | digest A | digest B | match |
|---|---|---|---|---|---|---|---|---|---|
| norm | 8 | 1 | 3 | 0.2107 | 0.2087 | 0.990 | 65bef231e63d1a35 | 65bef231e63d1a35 | SAME |
| norm | 8 | 8 | 3 | 0.2206 | 0.2167 | 0.983 | 2ea74484c846c23b | 2ea74484c846c23b | SAME |
| norm | 4 | 512 | 3 | 0.6595 | 0.4523 | 0.686 | 16d48c8048b41beb | 16d48c8048b41beb | SAME |
| norm | 8 | 512 | 3 | 0.9864 | 0.6046 | 0.613 | 9e803de7dd9976e7 | 9e803de7dd9976e7 | SAME |
| norm | 4 | 2048 | 3 | 1.9482 | 0.9772 | 0.502 | 0264b1c84b626d04 | 0264b1c84b626d04 | SAME |
| norm | 8 | 2048 | 3 | 3.2920 | 1.9277 | 0.586 | beac05e9e7ef5839 | beac05e9e7ef5839 | SAME |
| norm | 8 | 8192 | 3 | 12.4784 | 7.4432 | 0.596 | 78f680f6ace9aed4 | 78f680f6ace9aed4 | SAME |
| plain | 8 | 2048 | 4 | 4.4219 | 1.6607 | 0.376 | cf06a2b578edc4f0 | cf06a2b578edc4f0 | SAME |
| plain | 8 | 8192 | 4 | 16.9693 | 5.8817 | 0.347 | 0bce58395efec699 | 0bce58395efec699 | SAME |

N = 1 and Q = 1 dispatch the same grid as before, so decode is unchanged
(0.990). The N = 8 verify shape is neutral (0.983). An earlier run of the
same kernel code (wheel `+153f8cef63f`) gave the same nine digests and ratios
within 0.08 of these.

Dispatch trace: one call per arm in a child process under
`MLX_OMARCHY_TRACE_DISPATCH=1`, inputs evaluated before the bracketed call.
Each call is one GPU dispatch; the env pin moves only the grid.

| call | arm | GPU dispatches | kernel (enum) | grid |
|---|---|---|---|---|
| norm K=8 N=2048 Q=3 | A | 1 | DepthAttentionNormVec4Sg32BF16 (1059) | (2048, 3, 1) |
| norm K=8 N=2048 Q=3 | B | 1 | DepthAttentionNormVec4Sg32BF16 (1059) | (6144, 1, 1) |
| plain K=8 N=2048 Q=4 | A | 1 | DepthAttentionVec4Sg32F32 (1058) | (2048, 4, 1) |
| plain K=8 N=2048 Q=4 | B | 1 | DepthAttentionVec4Sg32F32 (1058) | (8192, 1, 1) |

Vulkan device reopen, a fresh process after the run:
`REOPEN_OK mx=0.32.4.dev202612071716+ee341825226 val=64.0`.

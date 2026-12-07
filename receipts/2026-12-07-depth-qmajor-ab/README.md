# Q-major vec4 depth-attention grid: G13C A/B

- Hardware: 16-inch M1 Max MacBook Pro (Apple M1 Max, G13C C0, 32-core GPU), 64 GB.
- Kernel: 7.3.0-2-20261110.1-lab-ARCH.
- Driver: Borealis, Mesa 26.3.0-devel (git-a47a8a6766), system ICD
  (`VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/asahi_icd.aarch64.json`, the
  Apple GPU is the only device the process sees).
- Wheel: `0.32.4.dev202612071552+153f8cef63f` (clean build of this branch's
  code; `scripts/mlx_provenance.py`: loaded `libmlx.so` matches the wheel
  RECORD, version_match true).
- Command: `python3 depth_qmajor_ab.py` (this directory), run under the
  host's GPU lock.
- Procedure: one process, both arms from the same wheel. Arm A sets
  `MLX_OMARCHY_INKLING_DEPTH_QMAJOR=0` (the old `(N, Q, 1)` grid), arm B
  unsets it (the `(N * Q, 1, 1)` q-major default). The variable is read at
  dispatch, so the arms alternate per sample: one warmup sample per arm, then
  7 samples per arm; each sample times `reps` back-to-back calls with
  `mx.eval` after every call (200 reps for N <= 8, 20 for N <= 2048, 5 above).
  Medians below. D = 2304, f32 block bank `(K, 1, N, D)`, `norm` =
  `fast.depth_attention_norm` with per-query bf16 weights, `plain` =
  `fast.depth_attention`.
- Parity: SHA-256 of the output bytes (bf16 viewed as uint16) per arm.

| op | K | N | Q | A (N,Q) ms | B q-major ms | B/A | digest A | digest B | match |
|---|---|---|---|---|---|---|---|---|---|
| norm | 8 | 1 | 3 | 0.2031 | 0.2030 | 0.999 | 65bef231e63d1a35 | 65bef231e63d1a35 | SAME |
| norm | 8 | 8 | 3 | 0.2086 | 0.2050 | 0.983 | 2ea74484c846c23b | 2ea74484c846c23b | SAME |
| norm | 4 | 512 | 3 | 0.6130 | 0.3746 | 0.611 | 16d48c8048b41beb | 16d48c8048b41beb | SAME |
| norm | 8 | 512 | 3 | 0.9585 | 0.5862 | 0.612 | 9e803de7dd9976e7 | 9e803de7dd9976e7 | SAME |
| norm | 4 | 2048 | 3 | 1.9227 | 0.9559 | 0.497 | 0264b1c84b626d04 | 0264b1c84b626d04 | SAME |
| norm | 8 | 2048 | 3 | 3.3417 | 1.9131 | 0.573 | beac05e9e7ef5839 | beac05e9e7ef5839 | SAME |
| norm | 8 | 8192 | 3 | 12.4667 | 7.3925 | 0.593 | 78f680f6ace9aed4 | 78f680f6ace9aed4 | SAME |
| plain | 8 | 2048 | 4 | 4.4178 | 1.6569 | 0.375 | cf06a2b578edc4f0 | cf06a2b578edc4f0 | SAME |
| plain | 8 | 8192 | 4 | 16.9590 | 5.8717 | 0.346 | 0bce58395efec699 | 0bce58395efec699 | SAME |

N = 1 and Q = 1 dispatch the same grid as before, so decode is unchanged
(0.999). The N = 8 verify shape is neutral (0.983).

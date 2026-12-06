
## On-device result after the gate fix (RX 7600, boot a7dbe071, renderD129)

ABBA arms on the same prompts (Qwen3-4B-4bit, 32-token decode, RADV pin):
new wheel 0.32.4.dev202612061233+6befc88 (route enabled) vs the installed
pre-fix system build.

| ctx | prefill tok/s NEW | prefill tok/s OLD | ratio |
|-----|-------------------|-------------------|-------|
| ~130 | 101.9 (cold, SPIR-V compile in-window) | 121.0 | — |
| ~530 | 229.8 | 234.8 | ~1.0 |
| ~2060 | **476.2** | 219.4 | **2.17x** |

Decode at ctx 2060: 39.62 (new) vs 39.49 (old) — unchanged, as expected
(the route is prefill-only). The pp512-class tie says the route's win
grows with context; the pp2048-class 2.17x is the headline. Gap to
llama.cpp's 1232 tok/s remains (their kernels keep more of the machine
busy) — the route fires, the rest is kernel quality.

Parity: greedy text hashes differ between the arms (different fp32
accumulation order: coopmat tile chain vs scalar FMA). Same class of
numeric drift the NVIDIA CMAT16 route introduces vs its FMA fallback;
deterministic per arm. A fp32-reference drift quantification is the
follow-up (the route's per-output ascending-k fp32 chain is the shipped
CMAT16 numerics, not a new accumulator order).

## Two-stamp receipt after the w7M review fixes (commit ff84c900)

Wheel stamps: base = installed system build
`0.32.4.dev202611300127+399b30372196ba8dc0345eebe881ef91a22656b2`
(provenance script: verified=match against its RECORD); head =
`0.32.4.dev202612061309+ff84c90` (this branch, built on the m6,
aarch64). Provenance: scripts/mlx_provenance.py verified=match on the
base install; the head wheel carries its source stamp in the version.

Platform: M6 Mac mini, kernel 7.3.0-m6-union+ + graft-v6.dtb, RADV
2026.4 (DRIVER_ID_MESA_RADV), glslc (Vulkan SDK headers 1.4.363),
renderD129 only, no /dev/accel handles. Model: Qwen3-4B-Instruct-2507-4bit
snapshot 50d42775, index sha256 388d811b. Commands: /tmp/w7g_abba_arm.py
per arm (stream_generate, 32-token decode, fixed prompts), ABBA order
new / old / new2 across the three wheels, thermals: wall-clock rates
within +-5% across repeats, no recovery events.

| ctx | head (ff84c90) | base (399b303) | ratio |
|-----|----------------|----------------|-------|
| ~130 | 126.0 (cold) | 121.0 | — |
| ~530 | 237.2 | 234.8 | ~1.0 (crossover: below 1024 the FMA route serves both) |
| ~2060 | **441.8** | 219.4 | **2.01x** |

Fix-1 verification: the M128/M64/K* CMAT16 tile kernels now pin 32-lane
subgroups (kernel_subgroup32_workgroup), the pin map is exported and
unit-tested (CMAT16 tile builds pin 32-lane subgroups on wave64 drivers),
and the definition moved out of the anonymous namespace so the exported
declaration is the single candidate.

Fix-2 verification: the predicate admits native-32 (NVIDIA), native-64
(RADV, via the pin), and pin-admitted parts — NVIDIA keeps its CMAT16
selection and qmm_fma_reachable is not suppressed.

Fix-3 verification: the ctx ~530 arm now ties (237.2 vs 234.8) instead
of straddling the crossover; MLX_OMARCHY_QMM_CMAT16_MIN_M overrides.

Digest shift: greedy hashes differ across accumulation orders (documented
in docs/kernel-flags.md KNOWN-ISSUES row; deterministic per arm).

## Final head receipt after the CHANGES crossover-mirror fix (1e63f1c)

Head stamp `0.32.4.dev202612061351+1e63f1c` (built on the m6, dist
cleaned+rebuilt after the tmpfs wipe), same base. The mirrored floor in
action on RADV:

| ctx | head (1e63f1c) | route served | base (399b303) |
|-----|----------------|--------------|----------------|
| ~130 | 116.3 (cold) | FMA (sub-floor) | 121.0 |
| ~530 | 229.8 | FMA (sub-floor — the mirrored suppression holds) | 234.8 |
| ~2060 | **434.3** | CMAT16 fp16 (in-floor) | 219.4 → **1.98x** |

Decode unchanged (37.7-46.3 across all rows). No generic-tile
fall-through in any arm: sub-floor and in-floor both land on a
measured route.

## FINAL receipt: rebased onto 3ac04ff40b (#1866), head 53afc3fd9af

Wheel 0.32.4.dev202612061450+53afc3f (built in the dedicated m6 worktree
~/scratch/w7g-mlx-wt — the main checkout carries another lane's live
Borealis edits). Same base 399b303. The wB1 alignment fix verified
on-device: ctx_actual ~2055 is unaligned (m % 16 != 0) and the arm
serves it — the dropped-alignment fix works where the pre-fix arm
would have skipped.

| ctx | head (53afc3f) | route | base (399b303) |
|-----|----------------|-------|----------------|
| ~130 | 118.2 (cold) | FMA | 121.0 |
| ~530 | 232.3 | FMA (sub-floor, mirrored suppression) | 234.8 |
| ~2055 (unaligned m) | **436.8** | CMAT16 fp16 (zero-fill, in-floor) | 219.4 → **1.99x** |

Decode unchanged (38.9-46.9). Greedy hashes per arm (deterministic;
documented digest shift). MERGEABLE ancestor-check clean against
origin/main 3ac04ff40b.

# w9c jw16 B60 MessageGatePreDown plain-vec4 default — per-leg receipt

Host: jw16, Intel(R) Arc(tm) Pro B60 Graphics (BMG G21) via
`VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/intel_icd.json` +
`MLX_OMARCHY_FOREIGN_ICD=intel_icd.json`. Model:
mlx-community/Inkling-2-Mini-4bit, 64-token greedy decode
(prompt "What is the capital of France?", 4 warmup tokens).
Logs: `~/scratch/vibe-b60/prof/mgvec4-abba.log` (run 1) and
`~/scratch/vibe-b60/prof/final-abba.log` (run 2), driven by
`prof/abba-mgvec4.sh` / `prof/abba-final.sh`.

## Arm semantics (both runs are the diag wheel)

Both runs set `MLX_DISABLE_COMPILE=1` (precompiled-shader diag wheel on the
Intel ICD); no separate release-wheel arm was taken. Within each run the
arms differ only by env, not by binary:

- Run 1 (`mgvec4-abba.log`, venv `~/.venvs/wB2-diag`, pattern `A B B A A B B A`):
  arm A = `MLX_OMARCHY_MG_PREDOWN` unset (R2 vec4 default), arm B =
  `MLX_OMARCHY_MG_PREDOWN=vec4` (plain vec4 pinned).
- Run 2 (`final-abba.log`, venv `~/.venvs/vibe-b60-after`, same pattern):
  arm A = `MLX_OMARCHY_INKLING_MG_PREDOWN_R2=1` forced (the pre-change R2
  behavior), arm B = unset (on this branch's wheel, unset is the new
  plain-vec4 default). Run 1 exercises the pre-existing
  `MLX_OMARCHY_MG_PREDOWN` selector; only run 2 exercises the new
  `MLX_OMARCHY_INKLING_MG_PREDOWN_R2` resolver.

## Per-leg decode tok/s (63 tokens each, EOS suppressed)

Run 1 — arm A (R2 vec4, unset selector):
16.97, 17.00, 17.01, 16.91 → median 16.99, mean 16.97

Run 1 — arm B (plain vec4, pinned selector):
17.13, 17.43, 17.41, 17.43 → median 17.42, mean 17.35

Run 2 — arm A (R2 forced =1): 17.22, 16.76, 16.96, 17.22 → median 17.09, mean 17.04
Run 2 — arm B (unset, new plain-vec4 default): 17.39, 17.42, 17.41, 17.42 → median 17.42, mean 17.41

Deltas (run 1): +2.5% median (17.42 / 16.99), +2.3% mean (17.35 / 16.97).
Deltas (run 2): +1.9% median (17.42 / 17.09), +2.2% mean (17.41 / 17.04).
Exact leg ranges per arm — run 1: A 16.91–17.01, B 17.13–17.43; run 2:
A 16.76–17.22, B 17.39–17.42 tok/s. The run-1 arm medians are separated by
~0.43 tok/s, beyond the within-arm spread.

## Token parity

All 16 legs across both runs (8 + 8) produced identical generated ids:
sha256 e355a1047c579e97, n=64, first=200001,200008,371,
last=151451,149879,151194.

## Profiling

Decode profile on the same host (PR body): InklingMessageGatePreDownR2Vec4Sg32BF16
at 6.1% of decode GPU time — the kernel this change keeps off BMG by default.

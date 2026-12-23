# Intel prefill M32 tail coverage (m%16==0, m>=32) - B60 ABBA receipt (w86, 2026-12-15)

Branch w86/intel-prefill-m32-any-m16 @ e5739d2ed4 (on #2447). Two changes:
- dispatch gate widened: matrix_m % 32 == 0 -> matrix_m % 16 == 0 && matrix_m >= 32.
- shader A-load clamp: min(row, matrix_m - 1) -> min(row, matrix_m - MAT_M), so a
  partial tail tile's 8-row coopMatLoad stays inside x (clamped rows duplicate real
  rows; their stores are guarded by out_row < matrix_m). No-op on %32==0 shapes.

## Environment
jw16 (Linux, ANV/xe, Intel Arc Pro B60). Wheel diag.e5739d2ed4 in ~/.venvs/w86-any
(mlx-lm 0.32.0, patches applied). GPU lock /tmp/m1-gpu-b60.lock; model
~/models/Qwen3.8-9B-mlx-4Bit, 16 toks/leg, ABBA.

## Arms
- A: MLX_OMARCHY_QMM_INTEL_M32=0 (M16 everywhere - old behavior)
- B: unset (new gate: %16 && m>=32)

## Results
- prompt 560 (m%32==16 -> B uses M32, 18 tiles; A uses M16, 35 tiles):
  first-token clean legs B 2163/2168 ms vs A 2635/2637 ms -> -18%.
  Stalled legs excluded (foreign GPU traffic): p1B 8219, p2A 8493, p3A 6901.
  Token stream sha fc0c66b5cc identical all 8 legs -> 0-ULP incl. tail rows.
- prompt 512 (m%32==0, unchanged path): B 2009/2009, A 2409/2411 (opt-out M16);
  sha d9ae916329 identical -> gate widening does not touch %32==0.
- Profile total valid-op GPU ns: B 73.6 vs A 94.7 on the same 29790 dispatches.

## Pins
tests/test_qmm_intel_prefill_m32.py updated (4/4): %16 gate, >=32 floor, env
opt-out, MAT_M clamp; both builds glslc --target-env=vulkan1.3 clean.

## MLX_OMARCHY_QMM_INTEL_ANY (env opt-in, gated m%8==0)

Extends the Intel route to %8-aligned m outside %16 (default off; m%8!=0
keeps the prior route - the MAT_M clamp would misalign real out rows for
a partial inner block, w71 review 7745807947).

- prompt 536 (m%16==8): 4-pair ABBA, first-token A 1789/2042/2137/2180
  vs B(ANY) 1717/2114/2149/2246 ms -> parity within drift; decode med
  23.2ms both. Token sha 2ebd72d286 identical all legs -> 0-ULP. The m%8
  fallback is not weight-bound here, so no part takes ANY by default;
  it stays opt-in for shapes where the route does win.

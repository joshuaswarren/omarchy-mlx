# wG3: RADV GFX1201 default-on prologue_norm + greedy_word

GFX1201 admits fused GatherDequantNorm prologue and greedy-word tail;
wheel-pair ABBA on jw14m2 pending.

## Wheel-pair ABBA (jw14m2, 2026-12-18)

Baseline `rx9070-main` (+diag.fe957bca4c) vs built-in fusion wheel
`0.32.4.dev202612182058+4e7da20c8`, Qwen3.8-9B-mlx-4Bit, 128 tok, 12-leg
B A A B x3, flock m1-gpu.lock, ids `8ca0538fe0323f1b` 0-ULP.

- base_med=68.8298 new_med=68.1658 **ratio=0.9904 (-0.96%)**, wins 3/6
- **FAIL** fleet >=1.05x gate — **do not merge** as default-ON

(batch_work 100k wheel-pair same session: ratio 0.9665 -3.35% — abandoned.)

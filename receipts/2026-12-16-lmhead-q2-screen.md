# lmhead_q2_screen — design receipt (2026-12-16)

Ported concept: ROCm/plasm `k_head_screen_2bit` (arch/gfx1201/engines/
qwen4-exl3/kernels/k_head_screen_2bit_b8.asm). One lane per vocab row
streams its 2-bit codes once; per 128-code group one f32 scale; dequant
(c - 1.5) * s, c in {0..3} (Lloyd-Max Gaussian levels).

## What plasm actually does (source read)

- 1 lane = 1 vocab row. ZERO DPP reductions, ZERO ds_permute, ZERO LDS
  in the K loop. x_q8 blocks are uniform across lanes (SMEM broadcast).
- Codes: u32x4 = 64 codes per lane-row chunk, transposed 128x16 tile.
- Its "screen" is genuinely a SCREEN: top-256 rows survive, then an
  exact Q4_0 top-16 pass rescues the argmax candidates. The 2-bit pass
  alone is *not* exact and plasm never claims it is.

## Measured containment on the real Inkling-2-Mini head (jw16, B60)

Scripts: /tmp/wg1-headscreen-eval.py, /tmp/wg1-headscreen-cert.py
(Model mlx-community/Inkling-2-Mini-4bit, lm_head V=201024 K=2304,
512 real hidden states, W2 from fp32 dequant, group-64 Lloyd-Max scale.)

- **Heuristic top-K screening is NOT 0-ULP**: at K_CAND=256 the true
  argmax missed 1/512 (screen-rank 16361, a catastrophic miss — not a
  near-miss); at K=16384: 0/512; at K=32768: 0/512. Top-16 misses
  1640/8192 (20%) — plasm's exact second pass is *load-bearing*.
- **Certified-exact pruning is vacuous**: provable bound
  s2_i + ||h||*err_i >= s2_argmax kept ~201024/201024 rows (err_i dwarfs
  score spread at K=2304). No free early-out exists for this shape.
- Bandwidth math: W2 = 12.6 MB + 0.7 MB scales vs 100.6 MB fp16 head —
  a ~7.5x row-read cut for the screen pass.

Consequence: `fast::lmhead_q2_screen` is opt-in only. Its contract is
screening scores -> caller top-K -> exact rescore (plasm's own shape).
Nothing in production routes to it by default.

## Kernel portability decisions

- vs plasm's asm: no DP4A (ANV advertises the feature bit but has no
  sdot lowering — documented in int8_matmul.comp), no wave32 regs, no
  KFD barriers. GLSL scalar loop, uvec4 code loads, vec4 x loads.
- Lane-per-row mirrors int8_matmul_gemv_i8 — measured fastest on B60
  for exactly this "one lane per output column streams W once" shape.
- K % 128 == 0 validated at the API edge; V unbounded (grid.y = batch).
- use_fallback = Device::cpu only; the composed CPU fallback (chunked
  dequant+GEMV in fast.cpp) is the reference and the CPU answer.

## LSP1 adapter contract (neuralsplice ls_plasm.c)

plasm serves OpenAI /v1/completions only — no residual-stream or
tensor I/O. The adapter therefore serves parts=7 (lm_head, argmax via
temperature-0) + draft (max_tokens=k) and refuses by name:
SEND_LOGITS (top-N logprobs never fill a V-wide wire), embed/attn/mlp/
norm stages, KV export/import. Managed spawn: LS_PLASM_SPAWN fork+exec
+ /health gate + close() kill/reap.

## Live verification (m6 RX 7600, 2026-12-16)

- Wheel mlx_omarchy-0.32.4.dev202612161848+d0ede5326, cp314 aarch64-linux,
  built on m6 from branch head; 0 patch failures in prepare-mlx.
- tests/test_lmhead_q2_screen.py: 2/2 PASS on real GPU —
  gpu_maxerr and cpu_maxerr both < 5e-3 vs the f64 packed reference
  across B=1/4/2, V=300/513/128, K=2304/1024/256; validation refusals pass.
- Two GPU-path fixes found and fixed by the live test: push-constant
  layout now mirrors ComputeParams verbatim (4e6410f2b), x reads offset
  by x_base for B>1 (d0ede5326d).

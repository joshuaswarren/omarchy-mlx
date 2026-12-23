# G13C Q4 batch-5/6/7 W2-inline decode kernels

Date: 2026-12-11. Lane: w94. Author-Model: devin/swe-2-high.

## Change

The `qmm_vec_q4_batch_w2` kernel family covered batch rows 2/3/4 and 8;
rows 5-7 fell back to `QmmVecQ4WordSubgroupBatch{5,6,7}R2S8BF16`. This
change instantiates the same shader for rows 5/6/7
(`QmmVecQ4Batch{5,6,7}W2InlineS8BF16`, `-DBATCH_ROWS={5,6,7}
-DINLINE_B4=1`) and arms them under the existing
`MLX_OMARCHY_QMV_Q4_B8_W2` policy (G13C default-on, same eligibility
checks as batch-8: bf16, fast_2w, lhs_offset%8==0, rhs_offset%2==0,
in_stride0%8==0, 16-bit storage + int16 + subgroup arithmetic,
subgroup32 wg>=256).

## Evidence

Device: Apple M1 Max (G13C C0), Honeykrisp, /tmp/m1-gpu.lock held.
Model: ~/models/Qwen3.8-9B-mlx-4Bit. Bench: scripts/bench_decode.py,
prompt "What is the capital of France?", --raw-prompt --tokens 128
--temp 0.

- Route: GPU-tick profile shows 486 dispatches of
  QmmVecQ4Batch6W2InlineS8BF16 replacing Batch6R2S8; med ~170us vs
  ~237us per dispatch (~28% faster on-kernel).
- Built-vs-built 4-pair ABBA (A = stock wheel lib, B = patched lib in a
  stamped venv): A legs 54.85-55.02 (med 54.92), B legs 56.14-56.88
  (med 56.72) = **+3.3% decode**, every B leg above every A leg.
- Bit-exact: ids_sha256 a9f180e4240b9dca identical on all 16 legs and
  vs the stock baseline.

Env opt-out: MLX_OMARCHY_QMV_Q4_B8_W2=0 restores the R2S8 routes.

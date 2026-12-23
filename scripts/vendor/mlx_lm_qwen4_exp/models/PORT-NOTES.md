# Vendored qwen4 model packages

Source: ml-explore/mlx-lm at ba37bdb78c9990b248a22a3b9994eb30722ace08
(MIT), fetched verbatim except for the deviations listed here. The
packages install into `mlx_lm/models/` of the packaged venv, which
pins mlx-lm 0.31.3 (pre-refactor layout).

## qwen4_exp

- `layers.py`: `mlx_lm.layers.attention` imports moved to
  `mlx_lm.models.base`; `SwitchGLU` to `mlx_lm.models.switch_layers`;
  `gated_delta_update` to `mlx_lm.models.gated_delta`; `normalize_qk`
  is vendored from `mlx_lm/layers/recurrent.py` into this file; the
  sparse-attention kernel imports vendored `_sparse_attention`;
  one-token sparse decode of one sequence runs
  `mx.fast.indexed_attention` when the wheel has it.
- `model.py`: mask helpers moved to `mlx_lm.models.base`.
- `_sparse_attention.py`: `mlx_lm/kernels/sparse_attention.py` and
  `kernels/common.py` merged; `mx.metal` gated through
  `_metal_available()` (Linux mlx has no `mx.metal`).

## qwen4_moe

Re-export of the qwen4_exp implementation. Qwen4-35B-A3B checkpoints
declare `model_type: qwen4_moe` with the same trunk fields inside
`text_config`, which upstream `ModelArgs` already consumes; upstream
has no `qwen4_moe` module, so the packaged venv could not resolve the
model type before this vendoring.

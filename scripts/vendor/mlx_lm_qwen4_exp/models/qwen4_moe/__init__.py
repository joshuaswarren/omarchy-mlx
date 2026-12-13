# Copyright © 2026 Apple Inc.
#
# Qwen4-35B-A3B support for the omarchy packaged venv (mlx-lm 0.31.3).
#
# Qwen4-35B checkpoints declare `model_type: "qwen4_moe"` with the
# qwen4_exp trunk fields inside `text_config`. Upstream mlx-lm has a
# `qwen4_exp` module but no `qwen4_moe` one, so the loader could not
# resolve the model type; this package resolves it to the same
# implementation. See ../PORT-NOTES.md.

from mlx_lm.models.qwen4_exp.config import ModelArgs
from mlx_lm.models.qwen4_exp.model import Model

__all__ = [
    "Model",
    "ModelArgs",
]

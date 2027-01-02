# SPDX-License-Identifier: Apache-2.0
"""Mistral Large 5 (NemoChonk): hybrid GDP linear attention, DSA sparse MQA
and a 512-expert latent shortcut MoE with clamped squared-ReLU activations.

Vendored text model for the G25 two-device expert-sharding prototype; the
portable math mirrors jundot/omlx (Apache-2.0)."""

from mlx_lm.models.mistral_large5.config import ModelArgs
from mlx_lm.models.mistral_large5.model import Model

__all__ = [
    "Model",
    "ModelArgs",
]

# SPDX-License-Identifier: Apache-2.0
"""Mistral Large 5 (NemoChonk) text configuration for mlx-lm.

Vendored for the G25 two-device expert-sharding prototype. Portable mlx.core
only: the math mirrors jundot/omlx `omlx/patches/mistral_large5` (Apache-2.0)
without its Metal kernels, MTP, compaction and offload paths.
"""

from dataclasses import dataclass, field
from typing import Any

from mlx_lm.models.base import BaseModelArgs

_HYBRID_MIXER_SYMBOLS = {
    "M": "linear_attention",
    "*": "full_attention",
}
_HYBRID_FFN_SYMBOLS = {
    "-": "dense",
    "E": "moe",
}


def parse_hybrid_layer_pattern(pattern: str) -> tuple[list[str], list[str]]:
    """Split a Mistral Large 5 hybrid_layer_pattern into mixer and FFN lists per block."""
    mixers: list[str] = []
    ffns: list[str] = []
    for index, symbol in enumerate(pattern):
        if symbol in _HYBRID_MIXER_SYMBOLS:
            mixers.append(_HYBRID_MIXER_SYMBOLS[symbol])
            ffns.append("none")
        elif symbol in _HYBRID_FFN_SYMBOLS and ffns and ffns[-1] == "none":
            ffns[-1] = _HYBRID_FFN_SYMBOLS[symbol]
        else:
            raise ValueError(
                f"Unexpected {symbol!r} at position {index} of hybrid_layer_pattern "
                f"{pattern!r}: blocks are a mixer (M or *) and at most one FFN (- or E)."
            )
    return mixers, ffns


@dataclass
class MistralLarge5LayerSpec:
    """Architecture spec of one Mistral Large 5 decoder block."""

    layer_idx: int
    mixer_type: str
    ffn_type: str
    use_sparse: bool
    has_indexer: bool

    @property
    def is_linear_attention(self) -> bool:
        return self.mixer_type == "linear_attention"

    @property
    def is_moe(self) -> bool:
        return self.ffn_type == "moe"

    @property
    def has_ffn(self) -> bool:
        return self.ffn_type != "none"


@dataclass
class TextArgs(BaseModelArgs):
    model_type: str = "mistral_large5"
    vocab_size: int = 262144
    hidden_size: int = 3072
    num_hidden_layers: int = 40
    num_attention_heads: int = 16
    num_key_value_heads: int = 1
    head_dim: int = 256
    v_head_dim: int | None = None
    intermediate_size: int = 12288
    rms_norm_eps: float = 1e-5
    max_position_embeddings: int = 1048576
    tie_word_embeddings: bool = False
    hybrid_layer_pattern: str = ""
    layer_types: list[str] = field(default_factory=list)
    ffn_layer_types: list[str] = field(default_factory=list)
    index_topk_pattern: list[str] = field(default_factory=list)
    activation_tanh_clamp_scale: float = 16.0
    num_residual_streams: int = 3
    wide_residual_max_forget: float = 0.1
    linear_num_key_heads: int = 24
    linear_num_value_heads: int = 24
    linear_key_head_dim: int = 128
    linear_value_head_dim: int = 64
    linear_conv_kernel_dim: int = 4
    linear_num_householder: int = 3
    linear_decay_lower_bound: float | None = None
    n_routed_experts: int = 512
    num_experts_per_tok: int = 10
    moe_intermediate_size: int = 4096
    moe_latent_size: int = 768
    n_shared_experts: int = 1
    routed_scaling_factor: float = 3.16
    use_load_balancing_bias: bool = True
    router_bias_space: str = "score"
    scoring_func: str = "sigmoid"
    norm_topk_prob: bool = True
    index_topk: int | None = 2048
    index_n_heads: int = 4
    index_head_dim: int = 128
    indexer_norm_eps: float = 1e-6
    unemb_logits_in_fp32: bool = True
    eos_token_id: int = 2
    bos_token_id: int = 1

    def __post_init__(self) -> None:
        if not self.layer_types or not self.ffn_layer_types:
            if not self.hybrid_layer_pattern:
                raise ValueError(
                    "Mistral Large 5 config requires hybrid_layer_pattern "
                    "or layer_types/ffn_layer_types"
                )
            self.layer_types, self.ffn_layer_types = parse_hybrid_layer_pattern(
                self.hybrid_layer_pattern
            )
            self.num_hidden_layers = len(self.layer_types)
        if not self.index_topk_pattern and self.index_topk is not None:
            self.index_topk_pattern = [
                "F" if lt == "full_attention" else "D" for lt in self.layer_types
            ]
        if self.v_head_dim is None:
            self.v_head_dim = self.head_dim

    def layer_specs(self) -> list[MistralLarge5LayerSpec]:
        use_dsa = self.index_topk is not None
        specs: list[MistralLarge5LayerSpec] = []
        for idx in range(self.num_hidden_layers):
            mixer = self.layer_types[idx]
            if not use_dsa or mixer != "full_attention":
                is_sparse = False
                has_indexer = False
            elif idx < len(self.index_topk_pattern):
                mode = self.index_topk_pattern[idx]
                is_sparse = mode in ("F", "S")
                has_indexer = mode == "F"
            else:
                is_sparse = True
                has_indexer = True
            specs.append(
                MistralLarge5LayerSpec(
                    layer_idx=idx,
                    mixer_type=mixer,
                    ffn_type=self.ffn_layer_types[idx],
                    use_sparse=is_sparse,
                    has_indexer=has_indexer,
                )
            )
        return specs


@dataclass
class ModelArgs(BaseModelArgs):
    model_type: str = "mistral_large5"
    text_config: dict[str, Any] = field(default_factory=dict)
    text: TextArgs = field(init=False)
    quantization: dict[str, Any] | None = None
    tie_word_embeddings: bool = False

    def __post_init__(self) -> None:
        self.text = TextArgs.from_dict(self.text_config)
        self.tie_word_embeddings = bool(self.text.tie_word_embeddings)

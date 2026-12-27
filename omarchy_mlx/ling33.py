# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Text decoder for inclusionAI/Ling-3.3-flash (Bailing MoE V3.3).

The released text config and checkpoint names are pinned in docs/ling33-flash.md.
KDA reuses MLX-LM's Bailing implementation; the Omarchy vector-gate scan
handles its per-key-channel decay on Vulkan.
"""

from dataclasses import dataclass

import mlx.core as mx
from mlx import nn
from mlx_lm.models.bailing_moe_v3 import BailingGate, BailingKDA, BailingMLP
from mlx_lm.models.bailing_moe_v3 import ModelArgs as BailingArgs
from mlx_lm.models.cache import ArraysCache, KVCache
from mlx_lm.models.switch_layers import SwitchGLU

from .ling33_csa import CSAAttention


# One means KDA; zero means CSA. The checkpoint has an explicit schedule,
# not the earlier Bailing V3 scalar "every n layers" config field.
RELEASE_SCHEDULE = (1, 1, 1, 1, 1, 1, 1, 0) * 9


@dataclass
class ModelArgs(BailingArgs):
    model_type: str = "bailing_moe_v3_vl"
    num_hidden_layers: int = 72
    layer_group_size: tuple[int, ...] = RELEASE_SCHEDULE
    hidden_size: int = 4096
    intermediate_size: int = 10240
    moe_intermediate_size: int = 1280
    moe_shared_expert_intermediate_size: int = 1280
    first_k_dense_replace: int = 4
    num_attention_heads: int = 64
    num_experts: int = 512
    q_lora_rank: int | None = 1536
    qk_head_dim: int = 192
    rope_theta: float = 20_000_000.0
    max_position_embeddings: int = 1_048_576
    kda_lower_bound: float = -5.0
    index_n_heads: int = 32
    index_head_dim: int = 128
    index_topk: int = 2048
    index_compress_ratio: int = 4
    index_weighted_pooling: bool = True
    index_k_norm_type: str = "LayerNorm"
    index_k_norm_eps: float = 1e-6
    indexer_rope_interleave: bool = True
    gated_attention_proj_granularity_type: str = "head_wise"
    use_qkv_bias: bool = False
    attention_dropout: float = 0.0
    initializer_range: float = 0.02
    expert_swiglu_limit_list: tuple[float, ...] = (0.0,) * 64 + (10.0,) * 8
    share_expert_swiglu_limit_list: tuple[float, ...] = (0.0,) * 64 + (10.0,) * 8
    fp8_weight_block_size: tuple[int, int] = (128, 128)

    @classmethod
    def from_dict(cls, config):
        # The upstream outer config describes the vision wrapper. The model
        # registry uses that type; only the nested language configuration
        # controls the shapes of the loaded text decoder.
        text = dict(config.get("text_config", config))
        text["model_type"] = config.get("model_type", cls.model_type)
        for key in ("use_attention_residual", "use_latent_moe", "use_power_adaptive_activation"):
            if text.get(key, False):
                raise ValueError(f"Ling-3.3-flash text decoder does not implement {key}")
        qcfg = config.get("quantization_config") or {}
        if qcfg.get("quant_method") == "fp8":
            text["fp8_weight_block_size"] = tuple(qcfg.get("weight_block_size", (128, 128)))
        for key in ("layer_group_size", "expert_swiglu_limit_list", "share_expert_swiglu_limit_list"):
            if key in text and isinstance(text[key], list):
                text[key] = tuple(text[key])
        return super().from_dict(text)


def layer_schedule(args):
    schedule = tuple(args.layer_group_size)
    if len(schedule) != args.num_hidden_layers or any(x not in (0, 1) for x in schedule):
        raise ValueError("Ling-3.3-flash requires one KDA/CSA selector per layer")
    return schedule


def _swiglu(up, gate, limit):
    gate = nn.silu(gate)
    if limit:
        gate = mx.minimum(gate, limit)
        up = mx.clip(up, -limit, limit)
    return up * gate


class _ExpertActivation(nn.Module):
    def __init__(self, limit):
        super().__init__()
        self.limit = limit

    def __call__(self, up, gate):
        return _swiglu(up, gate, self.limit)


class _SharedMLP(BailingMLP):
    def __init__(self, args, limit):
        super().__init__(args, args.moe_shared_expert_intermediate_size * args.num_shared_experts)
        self.limit = limit

    def __call__(self, x):
        return self.down_proj(_swiglu(self.up_proj(x), self.gate_proj(x), self.limit))


def _layer_limit(limits, index):
    return limits[index] if limits and index < len(limits) else 0.0


class _MoE(nn.Module):
    def __init__(self, args, index):
        super().__init__()
        self.gate = BailingGate(args)
        self.switch_mlp = SwitchGLU(
            args.hidden_size,
            args.moe_intermediate_size,
            args.num_experts,
            activation=_ExpertActivation(_layer_limit(args.expert_swiglu_limit_list, index)),
        )
        self.shared_experts = _SharedMLP(args, _layer_limit(args.share_expert_swiglu_limit_list, index))

    def __call__(self, x):
        ids, weights = self.gate(x)
        experts = self.switch_mlp(x, ids)
        return (experts * weights[..., None]).sum(axis=-2).astype(x.dtype) + self.shared_experts(x)


class DecoderLayer(nn.Module):
    def __init__(self, args, index, is_linear):
        super().__init__()
        self.is_linear = bool(is_linear)
        self.attention = BailingKDA(args) if self.is_linear else CSAAttention(args)
        self.mlp = (
            BailingMLP(args, args.intermediate_size)
            if index < args.first_k_dense_replace else _MoE(args, index)
        )
        self.input_layernorm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.post_attention_layernorm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)

    def __call__(self, x, cache):
        x = x + self.attention(self.input_layernorm(x), cache=cache)
        return x + self.mlp(self.post_attention_layernorm(x))


class _UnbatchableCache:
    """A prompt cache that hides ``merge`` so ``mlx_lm.server`` stays unpadded.

    The server marks a model batchable when every prompt cache exposes
    ``merge`` and then routes *every* request - even a single prompt -
    through the padded ``BatchGenerator`` path, which supplies
    ``BatchKVCache``/padded ``ArraysCache`` objects this model cannot use
    (contiguous causal geometry only).  Refusing the attribute keeps the
    ordinary unpadded generator.  ``merge`` is a batching-only classmethod,
    so nothing else is lost.  A subclass - not a wrapper - so copy, pickle
    and ``deepcopy`` (which the server runs on every cache-hit turn) work
    untouched, and ``type(c).__name__`` is pinned so ``save_prompt_cache``
    writes the wire name ``load_prompt_cache`` can rebuild the plain class
    from - a loaded cache is an ordinary cache.
    """

    def __getattribute__(self, name):
        if name == "merge":
            raise AttributeError(name)
        return super().__getattribute__(name)


class _UnbatchableKVCache(_UnbatchableCache, KVCache):
    pass


_UnbatchableKVCache.__name__ = "KVCache"


class _UnbatchableArraysCache(_UnbatchableCache, ArraysCache):
    pass


_UnbatchableArraysCache.__name__ = "ArraysCache"


# Exact cache types each layer kind accepts: the plain class, or the
# unbatchable subclass ``make_cache`` produces.  BatchKVCache, CacheList and
# every other wrapper still fail closed.
_CACHE_TYPES = {KVCache: (KVCache, _UnbatchableKVCache),
                ArraysCache: (ArraysCache, _UnbatchableArraysCache)}


class _Decoder(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.word_embeddings = nn.Embedding(args.vocab_size, args.hidden_size)
        self.layers = [DecoderLayer(args, i, kind) for i, kind in enumerate(layer_schedule(args))]
        self.norm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)

    def __call__(self, tokens, cache=None):
        x = self.word_embeddings(tokens)
        cache = [None] * len(self.layers) if cache is None else cache
        for layer, layer_cache in zip(self.layers, cache, strict=True):
            if layer_cache is not None:
                expected = ArraysCache if layer.is_linear else KVCache
                if type(layer_cache) not in _CACHE_TYPES[expected]:
                    raise ValueError("Ling-3.3-flash requires its unpadded per-layer prompt caches")
            x = layer(x, cache=layer_cache)
        return self.norm(x)


def _dequantize_blockwise_fp8(weight, scales, block):
    """Convert release E4M3 values with the original per-tile scales."""
    rows, cols = weight.shape
    br, bc = block
    tr, tc = (rows + br - 1) // br, (cols + bc - 1) // bc
    if scales.shape != (tr, tc):
        raise ValueError(f"FP8 block scales {scales.shape} do not match {(tr, tc)}")
    weight = mx.from_fp8(weight, dtype=mx.bfloat16)
    weight = mx.pad(weight, ((0, tr * br - rows), (0, tc * bc - cols)))
    tiled = weight.reshape(tr, br, tc, bc) * scales[:, None, :, None]
    return tiled.reshape(tr * br, tc * bc)[:rows, :cols].astype(mx.bfloat16)


class Model(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.args = args
        self.model_type = args.model_type
        self.model = _Decoder(args)
        self.lm_head = None if args.tie_word_embeddings else nn.Linear(args.hidden_size, args.vocab_size, bias=False)

    @property
    def layers(self):
        return self.model.layers

    def __call__(self, inputs, cache=None):
        hidden = self.model(inputs, cache)
        return self.model.word_embeddings.as_linear(hidden) if self.lm_head is None else self.lm_head(hidden)

    def make_cache(self):
        return [
            _UnbatchableArraysCache(size=4) if layer.is_linear else _UnbatchableKVCache()
            for layer in self.layers
        ]

    @property
    def quant_predicate(self):
        def predicate(path, module):
            if path == "lm_head" or path == "model.word_embeddings":
                return False
            if ".attention.indexer." in path or path.endswith(".attention.b_proj"):
                return False
            return hasattr(module, "to_quantized")
        return predicate

    def sanitize(self, weights):
        # Text-only: the checkpoint also contains the upstream vision tower
        # and projector. Do not import the checkpoint's executable Python.
        weights = {
            name: value for name, value in weights.items()
            if name.startswith(("model.word_embeddings.", "model.layers.", "model.norm.", "lm_head."))
        }
        if self.args.tie_word_embeddings:
            weights.pop("lm_head.weight", None)
        for name in tuple(weights):
            if name.endswith(".weight_scale_inv"):
                target = name.removesuffix("_scale_inv")
                weights[target] = _dequantize_blockwise_fp8(
                    weights[target], weights.pop(name), self.args.fp8_weight_block_size
                )
            elif name.endswith("_conv1d.weight") and weights[name].shape[-1] != 1:
                weights[name] = weights[name].moveaxis(2, 1)
        # SwitchLinear uses a single bank per projection. Converted MLX
        # checkpoints already have that bank; original weights are per expert.
        for i in range(self.args.first_k_dense_replace, self.args.num_hidden_layers):
            mlp = f"model.layers.{i}.mlp"
            for proj in ("gate_proj", "up_proj", "down_proj"):
                for field in ("weight", "scales", "biases"):
                    if f"{mlp}.experts.0.{proj}.{field}" not in weights:
                        continue
                    weights[f"{mlp}.switch_mlp.{proj}.{field}"] = mx.stack([
                        weights.pop(f"{mlp}.experts.{e}.{proj}.{field}") for e in range(self.args.num_experts)
                    ])
        return weights

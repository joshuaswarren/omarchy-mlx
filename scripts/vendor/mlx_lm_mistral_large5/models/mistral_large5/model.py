# SPDX-License-Identifier: Apache-2.0
"""Mistral Large 5 text model for mlx-lm (portable reference path)."""

from typing import Any

import mlx.core as mx
import mlx.nn as nn

from mlx_lm.models.base import create_attention_mask, create_ssm_mask
from mlx_lm.models.cache import ArraysCache, CacheList, KVCache

from .config import ModelArgs, TextArgs
from .layers import (
    ClampedReLU2FeedForward,
    GDPAttention,
    MistralLatentMoE,
    SparseMQAAttention,
    WideResidualConnection,
    WideResidualReadout,
)

__all__ = [
    "Model",
    "MistralLarge5Model",
]


class DecoderLayer(nn.Module):
    """One wide-residual hybrid block: GDP or sparse-MQA mixer plus optional FFN/MoE."""

    def __init__(self, args: TextArgs, spec) -> None:
        super().__init__()
        self.spec = spec
        self.layer_idx = spec.layer_idx
        self.is_linear_attention = spec.is_linear_attention

        self.input_layernorm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.attention_wide_residual = WideResidualConnection(
            args.num_residual_streams, args.wide_residual_max_forget
        )

        if spec.is_linear_attention:
            self.self_attn: nn.Module = GDPAttention(args)
        else:
            self.self_attn = SparseMQAAttention(args, spec)

        self.post_attention_layernorm: nn.RMSNorm | None = None
        self.ffn_wide_residual: WideResidualConnection | None = None
        self.mlp: nn.Module | None = None

        if spec.has_ffn:
            self.post_attention_layernorm = nn.RMSNorm(
                args.hidden_size, eps=args.rms_norm_eps
            )
            self.ffn_wide_residual = WideResidualConnection(
                args.num_residual_streams, args.wide_residual_max_forget
            )
            if spec.is_moe:
                self.mlp = MistralLatentMoE(args)
            else:
                self.mlp = ClampedReLU2FeedForward(
                    args.hidden_size,
                    args.intermediate_size,
                    args.activation_tanh_clamp_scale,
                )

    def __call__(
        self,
        streams: mx.array,
        mask: Any | None = None,
        cache: Any | None = None,
        shared_topk_idx: mx.array | None = None,
    ) -> tuple[mx.array, mx.array | None]:
        shortcut_in = self.attention_wide_residual.read_normed(
            streams, self.input_layernorm
        )

        if self.is_linear_attention:
            mixer_out = self.self_attn(shortcut_in, mask=mask, cache=cache)
            next_topk = shared_topk_idx
        else:
            mixer_out, next_topk = self.self_attn(
                shortcut_in, mask=mask, cache=cache, shared_topk_idx=shared_topk_idx
            )

        streams = self.attention_wide_residual.write(streams, mixer_out)

        if self.mlp is not None:
            ffn_in = self.ffn_wide_residual.read_normed(
                streams, self.post_attention_layernorm
            )
            if isinstance(self.mlp, MistralLatentMoE):
                ffn_out = self.mlp(ffn_in, shortcut_in)
            else:
                ffn_out = self.mlp(ffn_in)
            streams = self.ffn_wide_residual.write(streams, ffn_out)

        return streams, next_topk


class MistralLarge5Model(nn.Module):
    """Mistral Large 5 trunk with 3-stream wide residuals and hybrid GDP/DSA blocks."""

    def __init__(self, args: TextArgs) -> None:
        super().__init__()
        self.args = args
        self.config = args
        self.specs = args.layer_specs()
        self.num_residual_streams = args.num_residual_streams

        self.embed_tokens = nn.Embedding(args.vocab_size, args.hidden_size)
        self.layers = [DecoderLayer(args, spec) for spec in self.specs]
        self.wide_residual_readout = WideResidualReadout(args.num_residual_streams)
        self.norm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)

        self.fa_idx = next(
            (i for i, spec in enumerate(self.specs) if not spec.is_linear_attention),
            None,
        )
        self.ssm_idx = next(
            (i for i, spec in enumerate(self.specs) if spec.is_linear_attention),
            None,
        )

    def __call__(
        self,
        inputs: mx.array,
        cache: list[Any] | None = None,
    ) -> mx.array:
        h = self.embed_tokens(inputs)
        layer_caches: list[Any] = (
            cache if cache is not None else [None] * len(self.layers)
        )
        streams = mx.broadcast_to(
            mx.expand_dims(h, axis=-2),
            (h.shape[0], h.shape[1], self.num_residual_streams, h.shape[2]),
        )

        fa_mask: Any | None = None
        if self.fa_idx is not None:
            fa_cache = layer_caches[self.fa_idx]
            fa_kv = fa_cache[0] if isinstance(fa_cache, CacheList) else fa_cache
            fa_mask = create_attention_mask(h, fa_kv)

        ssm_mask = (
            create_ssm_mask(h, layer_caches[self.ssm_idx])
            if self.ssm_idx is not None
            else None
        )

        shared_topk: mx.array | None = None
        for layer, layer_cache in zip(self.layers, layer_caches):
            mask = ssm_mask if layer.is_linear_attention else fa_mask
            streams, shared_topk = layer(
                streams,
                mask=mask,
                cache=layer_cache,
                shared_topk_idx=shared_topk,
            )

        return self.wide_residual_readout.read_normed(streams, self.norm)


class LanguageModel(nn.Module):
    """Mistral Large 5 causal LM head over the hybrid trunk."""

    def __init__(self, args: TextArgs) -> None:
        super().__init__()
        self.args = args
        self.config = args
        self.model_type = args.model_type
        self.model = MistralLarge5Model(args)
        self.unemb_logits_in_fp32 = bool(args.unemb_logits_in_fp32)
        if not args.tie_word_embeddings:
            self.lm_head: nn.Linear | None = nn.Linear(
                args.hidden_size, args.vocab_size, bias=False
            )
        else:
            self.lm_head = None

    @property
    def layers(self) -> list[DecoderLayer]:
        return self.model.layers

    def make_cache(self) -> list[Any]:
        caches: list[Any] = []
        for layer in self.model.layers:
            if layer.is_linear_attention:
                caches.append(ArraysCache(size=2))
            elif layer.self_attn.has_indexer:
                caches.append(CacheList(KVCache(), KVCache()))
            else:
                caches.append(KVCache())
        return caches

    def __call__(
        self,
        inputs: mx.array,
        cache: list[Any] | None = None,
    ) -> mx.array:
        out = self.model(inputs, cache=cache)
        if self.unemb_logits_in_fp32:
            out = out.astype(mx.float32)
        if self.lm_head is not None:
            return self.lm_head(out)
        return self.model.embed_tokens.as_linear(out)


class Model(nn.Module):
    """mlx-lm model wrapper; checkpoint keys carry the ``language_model.`` prefix."""

    def __init__(self, args: ModelArgs) -> None:
        super().__init__()
        self.args = args
        self.config = args
        self.model_type = args.model_type
        self.language_model = LanguageModel(args.text)

    @property
    def layers(self) -> list[DecoderLayer]:
        return self.language_model.layers

    def make_cache(self) -> list[Any]:
        return self.language_model.make_cache()

    def sanitize(self, weights: dict[str, mx.array]) -> dict[str, mx.array]:
        # The bench decodes the trunk only; the bundled MTP head stays unused.
        return {
            k: v
            for k, v in weights.items()
            if not k.startswith("language_model.mtp.")
        }

    def __call__(
        self,
        inputs: mx.array,
        cache: list[Any] | None = None,
    ) -> mx.array:
        return self.language_model(inputs, cache=cache)

# Muse Glimmer 1.5 (30B dense) for mlx-lm on the Omarchy backend.
#
# Ported from the vLLM reference implementation (muse_glimmer.py, Apache-2.0,
# vendored in the cudafast-muse-glimmer-30b-engine tree) and the Meta QAT
# spec (qat_quantization_spec.json + packed_quant_config.json of
# meta-models/Muse-Glimmer-1.5-30B-INT4).
#
# Text stack: a Gemma2 derivative with these MuseGlimmer deltas, each handled
# explicitly:
#   * SiLU-gated dense MLP (hidden 6656, intermediate 19968), no MoE.
#   * Scaleless RMSNorm on the token embeddings (no sqrt(hidden) scaling).
#   * Per-layer sandwich RMSNorms with a baked +1 weight offset (x * (1 + w)),
#     distinct eps for pre (rms_norm_eps) and post (post_norm_eps) norms.
#   * QK-norm (weightless, fp32) applied before RoPE, then a query pre-scale
#     of the config's (already folded) qk_scale_factor = 3.87; attention
#     itself uses the standard 1/sqrt(head_dim) scale and no logit softcap.
#   * Per-head sigmoid attention output gate reading the layer input.
#   * iRoPE: NoPE layers (layer_types == full_attention) run full attention;
#     RoPE layers (sliding_attention) run sliding-window attention with
#     rope_theta 500k, half-split (NEOX) layout. The INT4 checkpoint stores
#     q/k rows already in that order, so no permuting happens here.
#   * Final logits are pre-scaled by output_multiplier and then tanh
#     soft-capped at final_logit_softcapping (cap * tanh(x * m / cap)).
#   * Untied lm_head.
#
# The INT4 checkpoint is quantization-aware-trained fractional Q4: 418 modules
# carry weight_packed (uint8 [N, K/2]), weight_scale and weight_offset
# (fp16 [N, K/256]). The stored codes reproduce the trained bfloat16 values
# with (q + offset) * scale. The loader keeps the stored codes and replicates
# each gs=256 scale/offset across the four 64-wide sub-groups MLX quantizes
# with; nothing is re-quantized (re-rounding the trained grid at gs=64 costs
# about +3.1% to +3.7% perplexity).
# KV cache: fractional Q4 gs=32 along head_dim on the 13 NoPE layers only
# (K post-qk-norm, V post-v_proj); the 39 sliding layers stay BF16.
# The vision encoder ships int4_affine gs=32 weights whose affine bias is
# weight_min; vision_affine_q4_to_mlx_state converts them exactly for a
# caller that builds the perception encoder, while sanitize() drops the
# tower for the text track.

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import mlx.core as mx
import mlx.nn as nn

from mlx_lm.models.activations import swiglu
from mlx_lm.models.base import (
    BaseModelArgs,
    create_attention_mask,
    scaled_dot_product_attention,
)
from mlx_lm.models.cache import CacheList, KVCache, RotatingKVCache
from mlx_lm.models.rope_utils import initialize_rope
from mlx.nn.layers.quantized import QuantizedLinear


@dataclass
class ModelArgs(BaseModelArgs):
    model_type: str = "muse_glimmer"
    hidden_size: int = 6656
    num_hidden_layers: int = 52
    intermediate_size: int = 19968
    num_attention_heads: int = 32
    num_key_value_heads: int = 2
    head_dim: int = 128
    vocab_size: int = 202048
    rms_norm_eps: float = 1e-5
    post_norm_eps: float = 1e-8
    sliding_window: int = 2048
    qk_scale_factor: float = 3.87
    output_multiplier: float = 0.19611613513818404
    final_logit_softcapping: float = 20.0
    max_position_embeddings: int = 1048576
    rope_theta: float = 500000.0
    rope_parameters: Optional[Dict[str, Any]] = None
    layer_types: Optional[List[str]] = None
    attention_bias: bool = False
    tie_word_embeddings: bool = False
    quantization_config: Optional[Dict[str, Any]] = None
    # Multimodal top level (MuseGlimmerForConditionalGeneration).
    vision_config: Optional[Dict[str, Any]] = None
    image_token_id: int = 200092
    video_token_id: int = 200091
    out_hidden_size: int = 6144
    projector_hidden_size: int = 4096
    projector_hidden_act: str = "gelu"

    @classmethod
    def from_dict(cls, params):
        # HF nests the language model under "text_config".
        if "text_config" in params:
            merged = dict(params)
            merged.update(params["text_config"])
            merged["model_type"] = params.get("model_type", cls.model_type)
            params = merged
        return super().from_dict(params)

    def __post_init__(self):
        if self.rope_parameters and "rope_theta" in self.rope_parameters:
            self.rope_theta = self.rope_parameters["rope_theta"]
        if self.layer_types is None:
            # meta-models Muse-Glimmer-1.5-30B: full attention on every 4th
            # layer counting from 3 (the spec's global_nope_layer_indices).
            self.layer_types = [
                "full_attention" if i % 4 == 3 else "sliding_attention"
                for i in range(self.num_hidden_layers)
            ]
        if len(self.layer_types) != self.num_hidden_layers or not set(self.layer_types) <= {
            "sliding_attention", "full_attention"
        }:
            raise ValueError("layer_types must specify sliding_attention or full_attention for each layer")
        config = self.quantization_config or {}
        if config.get("quant_method") == "fractional_q4" and (
            config.get("format", "packed") != "packed"
            or config.get("bits", 4) != 4
            or config.get("group_size", 256) != 256
        ):
            raise ValueError("Muse Glimmer requires packed fractional_q4 weights with bits=4 and group_size=256")

    @property
    def global_layer_indices(self) -> List[int]:
        return [i for i, t in enumerate(self.layer_types) if t == "full_attention"]


# Norm in FP32, scale once, cast back: matches the reference. mx.fast.rms_norm
# casts before it scales and would change the trained BF16 results.
def _norm_fp32(x, weight, eps):
    x32 = x.astype(mx.float32)
    x32 = x32 * mx.rsqrt(mx.mean(mx.square(x32), axis=-1, keepdims=True) + eps)
    if weight is None:
        return x32.astype(x.dtype)
    return (x32 * weight.astype(mx.float32)).astype(x.dtype)


def _sandwich(h, x, post, pre):
    """Return ``r = x + post(h)`` and ``pre(r)``, the next sub-layer's input.

    ``mx.fast.rms_norm_sandwich`` gives the same bits as the separate modules
    and can run both norms and the residual add in one dispatch.
    """
    fused = getattr(mx.fast, "rms_norm_sandwich", None)
    if fused is None or h.dtype != x.dtype:
        r = x + post(h)
        return r, pre(r)
    return fused(
        h,
        x,
        post.weight,
        post.eps,
        pre.weight,
        pre.eps,
        post_offset=post.offset,
        pre_offset=pre.offset,
    )


class CenteredRMSNorm(nn.Module):
    """norm(x) * (1 + weight), the checkpoint's baked +1 offset."""

    offset = 1.0

    def __init__(self, dims: int, eps: float):
        super().__init__()
        self.weight = mx.zeros((dims,))
        self.eps = eps

    def __call__(self, x):
        # The reference adds the +1 offset in fp32 (1.0 + weight.float()) and
        # rounds to bf16 once at the end. `1.0 + self.weight` would compute in
        # the parameter's bf16 dtype and round (1 + w) twice; that cost
        # -0.0037 KLD in the parity run.
        return _norm_fp32(x, 1.0 + self.weight.astype(mx.float32), self.eps)


class WeightlessRMSNorm(nn.Module):
    def __init__(self, eps: float):
        super().__init__()
        self.eps = eps

    def __call__(self, x):
        return _norm_fp32(x, None, self.eps)


class ScaleRMSNorm(nn.Module):
    """norm(x) * weight, the final norm (weight as scale, no offset)."""

    offset = 0.0

    def __init__(self, dims: int, eps: float):
        super().__init__()
        self.weight = mx.ones((dims,))
        self.eps = eps

    def __call__(self, x):
        return _norm_fp32(x, self.weight, self.eps)


def _rtne(x):
    # Round half to even without relying on the backend's round semantics.
    f = mx.floor(x)
    d = x - f
    up = (d > 0.5) | ((d == 0.5) & (mx.remainder(f, 2) != 0))
    return f + up.astype(x.dtype)


class Attention(nn.Module):
    def __init__(self, args: ModelArgs, layer_idx: int):
        super().__init__()
        dim = args.hidden_size
        self.n_heads = args.num_attention_heads
        self.n_kv_heads = args.num_key_value_heads
        self.head_dim = args.head_dim
        # The query pre-scale is additional to the standard attention scale.
        self.scale = self.head_dim**-0.5
        self.qk_scale_factor = args.qk_scale_factor
        self.eps = args.rms_norm_eps
        self.is_sliding = args.layer_types[layer_idx] == "sliding_attention"

        bias = args.attention_bias
        self.q_proj = nn.Linear(dim, self.n_heads * self.head_dim, bias=bias)
        self.k_proj = nn.Linear(dim, self.n_kv_heads * self.head_dim, bias=bias)
        self.v_proj = nn.Linear(dim, self.n_kv_heads * self.head_dim, bias=bias)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, dim, bias=bias)
        self.gate_proj = nn.Linear(dim, self.n_heads * self.head_dim, bias=False)

        # iRoPE: RoPE (theta 500k) on sliding layers, NoPE on full-attention
        # layers. The checkpoint's q/k rows are stored in the half-split
        # (NEOX) layout the rope expects, so nothing is permuted here.
        self.rope = (
            initialize_rope(
                self.head_dim,
                base=float(args.rope_theta),
                traditional=False,
                scaling_config=args.rope_parameters,
                max_position_embeddings=args.max_position_embeddings,
            )
            if self.is_sliding
            else None
        )

    def __call__(self, x, mask=None, cache=None):
        B, L, _ = x.shape
        gate_in = x
        queries = self.q_proj(x).reshape(B, L, self.n_heads, -1)
        keys = self.k_proj(x).reshape(B, L, self.n_kv_heads, -1)
        values = self.v_proj(x).reshape(B, L, self.n_kv_heads, -1)

        # Weightless QK-norm in fp32 before RoPE, then the (already folded)
        # query pre-scale. The reference multiplies in fp32; a BF16 scalar
        # would round the factor.
        queries = mx.fast.rms_norm(queries, None, self.eps)
        queries = (queries.astype(mx.float32) * self.qk_scale_factor).astype(
            values.dtype
        )
        keys = mx.fast.rms_norm(keys, None, self.eps)

        queries = queries.transpose(0, 2, 1, 3)
        keys = keys.transpose(0, 2, 1, 3)
        values = values.transpose(0, 2, 1, 3)

        if self.rope is not None:
            offset = cache.offset if cache is not None else 0
            queries = self.rope(queries, offset=offset)
            keys = self.rope(keys, offset=offset)

        if cache is not None:
            if self.is_sliding:
                # The fp32 affine scales can promote all three projections to fp32.
                queries = queries.astype(mx.bfloat16)
                keys = keys.astype(mx.bfloat16)
                values = values.astype(mx.bfloat16)
                keys, values = cache.update_and_fetch(keys, values)
            elif getattr(cache, "kvqsa", None) is not None:
                # KVQSA sparse-global-attention prototype (#15733): store the
                # packed K/V, maintain the r=4 block index, and gather only
                # the routed+pinned rows for decode-shaped calls.
                keys, values, mask = cache.store_and_select(
                    keys, values, queries, self.scale, mask
                )
            else:
                keys, values = cache.update_and_fetch(keys, values)

        output = scaled_dot_product_attention(
            queries, keys, values, cache=cache, scale=self.scale, mask=mask
        )
        output = output.transpose(0, 2, 1, 3).reshape(B, L, -1)
        # Per-head sigmoid gate reading the layer input (not the attn output).
        output = output * mx.sigmoid(self.gate_proj(gate_in))
        return self.o_proj(output)


class FractionalQ4KVCache(CacheList):
    """Global K/V use separate buffers for packed codes, fp16 scales and fractional offsets."""

    def __init__(self):
        # Let mlx-lm grow each buffer in blocks and trim all three together.
        super().__init__(KVCache(), KVCache(), KVCache())

    @property
    def offset(self):
        return self[0].offset

    @property
    def keys(self):
        if not self.empty():
            return tuple(c.keys[..., :self.offset, :] for c in self.caches)

    @property
    def values(self):
        if not self.empty():
            return tuple(c.values[..., :self.offset, :] for c in self.caches)

    def make_mask(self, *args, **kwargs):
        return self[0].make_mask(*args, **kwargs)

    @staticmethod
    def _quantize(x):
        # Each token and KV head has an independent grid per 32 channels.
        B, H, T, D = x.shape
        xf = x.astype(mx.float32).reshape(B, H, T, D // 32, 32)
        low = mx.min(xf, axis=-1, keepdims=True)
        high = mx.max(xf, axis=-1, keepdims=True)
        span = mx.where(high > low, high - low, mx.abs(high))
        scale = mx.maximum(span / 15.0, 2.0**-24).astype(mx.float16)
        scale32 = scale.astype(mx.float32)
        offset = (low / scale32).astype(mx.float16)
        codes = _rtne(xf / scale32 - offset.astype(mx.float32))
        codes = mx.clip(codes, 0, 15).astype(mx.uint8)
        packed = codes[..., 0::2] + codes[..., 1::2] * 16
        return packed.reshape(B, H, T, D // 2), scale[..., 0], offset[..., 0]

    @staticmethod
    def _dequantize(packed, scale, offset, dtype):
        scale = scale.astype(mx.float32)
        bias = offset.astype(mx.float32) * scale
        return mx.dequantize(packed.view(mx.uint32), scale, bias, group_size=32, bits=4).astype(dtype)

    def update_and_fetch(self, keys, values):
        codes, scales, offsets = self.caches
        k_packed, k_scale, k_offset = self._quantize(keys)
        v_packed, v_scale, v_offset = self._quantize(values)
        k_packed, v_packed = codes.update_and_fetch(k_packed, v_packed)
        k_scale, v_scale = scales.update_and_fetch(k_scale, v_scale)
        k_offset, v_offset = offsets.update_and_fetch(k_offset, v_offset)
        return (
            self._dequantize(k_packed, k_scale, k_offset, keys.dtype),
            self._dequantize(v_packed, v_scale, v_offset, values.dtype),
        )


class MLP(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        dim, hidden = args.hidden_size, args.intermediate_size
        self.gate_proj = nn.Linear(dim, hidden, bias=False)
        self.up_proj = nn.Linear(dim, hidden, bias=False)
        self.down_proj = nn.Linear(hidden, dim, bias=False)

    def __call__(self, x):
        return self.down_proj(swiglu(self.gate_proj(x), self.up_proj(x)))


class DecoderLayer(nn.Module):
    def __init__(self, args: ModelArgs, layer_idx: int):
        super().__init__()
        self.self_attn = Attention(args, layer_idx)
        self.mlp = MLP(args)
        self.input_layernorm = CenteredRMSNorm(args.hidden_size, args.rms_norm_eps)
        self.post_attention_layernorm = CenteredRMSNorm(
            args.hidden_size, args.post_norm_eps
        )
        self.pre_feedforward_layernorm = CenteredRMSNorm(
            args.hidden_size, args.rms_norm_eps
        )
        self.post_feedforward_layernorm = CenteredRMSNorm(
            args.hidden_size, args.post_norm_eps
        )

    def __call__(self, x, normed, next_norm, mask=None, cache=None):
        """Run one layer on ``x``, whose input norm is already in ``normed``.

        Returns the new residual and ``next_norm`` of it, so every post-norm
        fuses with the pre-norm that follows, across layers too.
        """
        h = self.self_attn(normed, mask, cache)
        x, normed = _sandwich(
            h, x, self.post_attention_layernorm, self.pre_feedforward_layernorm
        )
        return _sandwich(
            self.mlp(normed), x, self.post_feedforward_layernorm, next_norm
        )


class MuseGlimmerModel(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args
        self.embed_tokens = nn.Embedding(args.vocab_size, args.hidden_size)
        self.embed_norm = WeightlessRMSNorm(args.rms_norm_eps)
        self.layers = [DecoderLayer(args, i) for i in range(args.num_hidden_layers)]
        self.norm = ScaleRMSNorm(args.hidden_size, args.rms_norm_eps)

    def __call__(self, inputs, cache=None, input_embeddings=None):
        h = (
            input_embeddings
            if input_embeddings is not None
            else self.embed_norm(self.embed_tokens(inputs))
        )
        if cache is None:
            cache = [None] * len(self.layers)
        elif len(cache) != len(self.layers):
            raise ValueError("Muse Glimmer needs one cache per decoder layer")

        masks = {}
        for layer, c in zip(self.layers, cache):
            if layer.self_attn.is_sliding not in masks:
                masks[layer.self_attn.is_sliding] = create_attention_mask(
                    h,
                    c,
                    window_size=(
                        self.args.sliding_window
                        if layer.self_attn.is_sliding
                        else None
                    ),
                )
            if len(masks) == 2:
                break

        norms = [layer.input_layernorm for layer in self.layers] + [self.norm]
        normed = norms[0](h)
        for layer, next_norm, c in zip(self.layers, norms[1:], cache):
            h, normed = layer(
                h, normed, next_norm, masks[layer.self_attn.is_sliding], c
            )
        return normed


class Model(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args
        self.model_type = args.model_type
        self.model = MuseGlimmerModel(args)
        if not args.tie_word_embeddings:
            self.lm_head = nn.Linear(args.hidden_size, args.vocab_size, bias=False)
        if args.vision_config:
            vargs = VisionArgs.from_config(args.vision_config)
            self.vision_tower = MuseGlimmerVisionTower(vargs)
            self.vision_adapter = VisionAdapter(
                vargs.hidden_size * vargs.merge_size * vargs.merge_size,
                args.projector_hidden_size,
                args.projector_hidden_act,
            )
            self.vision_projection = nn.Linear(
                args.projector_hidden_size, args.hidden_size, bias=False
            )

    def __call__(self, inputs, cache=None, input_embeddings=None):
        out = self.model(inputs, cache, input_embeddings)
        if self.args.tie_word_embeddings:
            out = self.model.embed_tokens.as_linear(out)
        else:
            out = self.lm_head(out)
        cap = self.args.final_logit_softcapping
        logits = out.astype(mx.float32) * (self.args.output_multiplier / cap)
        return (mx.tanh(logits) * cap).astype(out.dtype)

    def sanitize(self, weights):
        out = {}
        for key, value in weights.items():
            # Route the multimodal checkpoint's vision tower/adapter/projection
            # to this model's vision_* modules; audio stays dropped, and so
            # does vision when the config carries no vision_config.
            if key.startswith(("model.audio_tower.", "audio_tower.")):
                continue
            if self.args.vision_config is None and key.startswith(
                ("model.vision_", "vision_")
            ):
                continue
            for pre, rep in (
                ("model.vision_tower.", "vision_tower."),
                ("model.vision_adapter.", "vision_adapter."),
                ("model.vision_projection.", "vision_projection."),
            ):
                if key.startswith(pre):
                    key = rep + key[len(pre) :]
                    break
            if key.startswith("model.language_model."):
                key = "model." + key[len("model.language_model.") :]
            elif key.startswith("language_model."):
                key = key[len("language_model.") :]
            elif key.startswith("model.lm_head."):
                key = key[len("model.") :]
            if self.args.tie_word_embeddings and key.startswith("lm_head."):
                continue
            if key in out:
                raise ValueError(f"Duplicate Muse Glimmer tensor: {key}")
            out[key] = value

        config = self.args.quantization_config or {}
        if config.get("quant_method") == "fractional_q4" or any(
            key.endswith((".weight_packed", ".weight_scale", ".weight_offset"))
            and not key.startswith(_VISION_PREFIXES)
            for key in out
        ):
            _prepare_fractional_q4(self, out)
        elif any(
            key.startswith("vision_tower.")
            and key.endswith((".weight_packed", ".weight_scale"))
            for key in out
        ):
            _prepare_vision(self, out)
        return out

    @property
    def layers(self):
        return self.model.layers

    @property
    def head_dim(self):
        return self.args.head_dim

    @property
    def n_kv_heads(self):
        return self.args.num_key_value_heads

    def make_cache(self):
        # Hybrid: fractional Q4 (gs=32) KV on the NoPE globals, BF16 rotating
        # cache on the sliding layers. This is the trained runtime setup.
        # MLX_OMARCHY_KVQSA=1 swaps the global caches for the KVQSA sparse
        # prototype (#15733); unset/0 keeps the dense fractional-Q4 path.
        kvqsa_cfg = None
        try:
            from .kvqsa import KVQSAConfig, KVQSACache
            kvqsa_cfg = KVQSAConfig.from_env()
        except ImportError:
            KVQSACache = None
        return [
            (
                RotatingKVCache(max_size=self.args.sliding_window, keep=0)
                if layer.self_attn.is_sliding
                else (
                    KVQSACache(kvqsa_cfg)
                    if kvqsa_cfg is not None
                    else FractionalQ4KVCache()
                )
            )
            for layer in self.layers
        ]

    def get_image_features(self, pixel_values, grid_thw):
        """Vision tower + adapter/projection -> per-image text-dim features.

        pixel_values: (P, patch_temporal*3*patch_size**2) pre-patchified
        tokens; grid_thw: (I, 3) int [t, h, w] per image. Returns a list of
        I arrays (n_i, hidden_size) matching each image's
        t*h*w/merge_size**2 vision tokens.
        """
        if self.args.vision_config is None:
            raise ValueError("model has no vision_config")
        hidden = self.vision_tower(pixel_values, grid_thw)
        hidden = self.vision_adapter(hidden)
        hidden = self.vision_projection(hidden)
        # perception_emb_norm: weightless RMSNorm at the text epsilon.
        hidden = hidden.astype(mx.float32)
        hidden = hidden / mx.sqrt(
            (hidden * hidden).mean(axis=-1, keepdims=True)
            + self.args.rms_norm_eps
        )
        hidden = hidden.astype(self.model.embed_tokens.weight.dtype)
        grids = _vision_grid_list(grid_thw)
        merge2 = self.vision_tower.merge_size ** 2
        out, offset = [], 0
        for t, h, w in grids:
            n = t * h * w // merge2
            out.append(hidden[offset : offset + n])
            offset += n
        return out

    def merge_image_features(self, inputs_embeds, input_ids, image_features):
        """Splice per-image vision features into the embedding sequence at
        image_token_id positions (the reference mask->scatter path)."""
        mask = input_ids == self.args.image_token_id
        n_image = int(mask.sum())
        if n_image == 0:
            return inputs_embeds
        if not image_features:
            raise ValueError(
                f"{n_image} image_token_id positions but no image_features"
            )
        flat = mx.concatenate(image_features, axis=0)
        if flat.shape[0] != n_image:
            raise ValueError(
                f"{flat.shape[0]} vision features for {n_image} image tokens"
            )
        # Position i takes flat[cumsum(mask)[i] - 1].
        feat_idx = mx.cumsum(mask.astype(mx.int32), axis=-1) - 1
        gathered = flat[feat_idx]
        return mx.where(mask[..., None], gathered, inputs_embeds)


# ---------------------------------------------------------------------------
# Fractional Q4 (quantization-aware-trained) loading.
#
# The packed layout (packed_quant_config.json, language_model): per module
#   weight_packed uint8 [N, K/2]  — low_nibble_even_col, so byte j holds
#                                  element 2j in its low nibble and element
#                                  2j+1 in its high nibble
#   weight_scale  fp16 [N, K/256]
#   weight_offset fp16 [N, K/256] — fractional zero point (in code units)
#   dequant = (q + offset) * scale, the trained bfloat16 grid
# MLX affine quantization dequantizes as scale * q + bias (bias in value
# space) with codes in [0, 15]; the fractional offset enters as offset * scale
# and MLX's packed words are the spec's byte stream read as little-endian
# uint32 (nibble n = element n). The gs=256 scale and offset*scale rows are
# replicated across the four 64-wide sub-groups; the codes are never
# re-rounded.
# ---------------------------------------------------------------------------

_Q4_GROUP_REPLICATE = 4  # gs 256 -> 4 sub-groups of 64


def _unpack_codes(packed_u8):
    """[N, K/2] uint8 -> [N, K] uint8 codes (even col = low nibble)."""
    even = packed_u8 % 16
    odd = packed_u8 // 16
    return mx.stack([even, odd], axis=-1).reshape(
        packed_u8.shape[0], packed_u8.shape[1] * 2
    )


def fractional_q4_dequantize(weight_packed, weight_scale, weight_offset):
    """Exact dequantization of one module: (q + offset) * scale in fp32."""
    codes = _unpack_codes(weight_packed.astype(mx.uint8))
    n, k = codes.shape
    grouped = codes.reshape(n, k // 256, 256).astype(mx.float32)
    out = (grouped + weight_offset.astype(mx.float32)[..., None]) * weight_scale.astype(
        mx.float32
    )[..., None]
    return out.reshape(n, k).astype(mx.bfloat16)


def fractional_q4_to_mlx_state(weight_packed, weight_scale, weight_offset):
    """Exact packed codes + gs-256 scale/offset replicated to gs=64.

    Returns (weight uint32 [N, K/8], scales bf16 [N, K/64], biases bf16
    [N, K/64]) in MLX's affine convention (scale * q + bias). The fp16-stored
    spec values are exact in fp32, but the affine scales/biases are stored in
    bfloat16: the Omarchy backend promotes x, scales and biases to one affine
    dtype, so fp16 or fp32 scales silently promote every projection to an
    fp32 matmul (-16.5% decode on M4/M5). bf16 keeps the trained compute
    dtype; the residual scale rounding is below the bf16 weight grid.
    """
    if weight_packed.dtype != mx.uint8 or weight_packed.ndim != 2 or weight_packed.shape[1] % 128:
        raise ValueError("weight_packed must be uint8 [N, K/2] with K divisible by 256")
    rows, byte_width = weight_packed.shape
    grid = (rows, byte_width // 128)
    for name, tensor in (("weight_scale", weight_scale), ("weight_offset", weight_offset)):
        if tensor.dtype != mx.float16 or tensor.shape != grid:
            raise ValueError(f"{name} must be float16 with shape {grid}")

    # The byte order already matches MLX. Never expand the code matrix.
    words = weight_packed.view(mx.uint32)
    scale = weight_scale.astype(mx.float32)
    bias = weight_offset.astype(mx.float32) * scale
    return (
        words,
        mx.repeat(scale, _Q4_GROUP_REPLICATE, axis=-1).astype(mx.bfloat16),
        mx.repeat(bias, _Q4_GROUP_REPLICATE, axis=-1).astype(mx.bfloat16),
    )


def vision_int8_symmetric_dequantize(weight, weight_scale):
    """int8 symmetric gs=32 -> bf16, bit-exact to GGUF Q8_0 per the spec."""
    if weight.dtype != mx.int8 or weight.ndim != 2:
        raise ValueError("weight must be int8 [N, K]")
    n, k = weight.shape
    if weight_scale.dtype != mx.float16 or weight_scale.shape != (n, k // 32):
        raise ValueError("weight_scale must be float16 [N, K/32]")
    grouped = weight.reshape(n, k // 32, 32).astype(mx.float32)
    out = grouped * weight_scale.astype(mx.float32)[..., None]
    return out.reshape(n, k).astype(mx.bfloat16)


def _module_at(model, path):
    cur = model
    for part in path.split("."):
        cur = cur[int(part)] if part.isdigit() else getattr(cur, part)
    return cur


def _set_module_at(model, path, module):
    *parents, name = path.split(".")
    parent = _module_at(model, ".".join(parents))
    if name.isdigit():
        parent[int(name)] = module
    else:
        setattr(parent, name, module)


def _prepare_vision(model, weights):
    """Convert vision_encoder quantized tensors and swap int4 Linears.

    int4_affine modules become QuantizedLinear(group_size=32, bits=4)
    carrying the stored codes verbatim; int8_symmetric modules dequantize
    to plain bf16 Linear weights. Runs before nn.quantize so the class
    predicate can leave every vision module in bf16.
    """
    int4_paths = set()
    for key in list(weights):
        if not (key.startswith("vision_tower.") and key.endswith(".weight_packed")):
            continue
        base = key[: -len(".weight_packed")]
        packed = weights.pop(key)
        scale = weights.pop(base + ".weight_scale")
        minimum = weights.pop(base + ".weight_min")
        words, scales, biases = vision_affine_q4_to_mlx_state(
            packed, scale, minimum
        )
        weights[base + ".weight"] = words
        weights[base + ".scales"] = scales
        weights[base + ".biases"] = biases
        int4_paths.add(base)
    for key in list(weights):
        if not (key.startswith("vision_tower.") and key.endswith(".weight_scale")):
            continue
        base = key[: -len(".weight_scale")]
        weight = weights.get(base + ".weight")
        if weight is None or weight.dtype != mx.int8:
            continue  # int4_affine scales were consumed above
        scale = weights.pop(key)
        weights[base + ".weight"] = vision_int8_symmetric_dequantize(weight, scale)
    for path in sorted(int4_paths):
        mod = _module_at(model, path)
        if not isinstance(mod, nn.Linear):
            raise ValueError(f"{path}: expected nn.Linear for int4_affine")
        out_dim, in_dim = mod.weight.shape
        ql = QuantizedLinear(
            in_dim,
            out_dim,
            bias=mod.bias is not None,
            group_size=32,
            bits=4,
            mode="affine",
        )
        _set_module_at(model, path, ql)


def _prepare_fractional_q4(model, weights):
    """Convert Meta's text tensors before mlx-lm applies its strict weight checks."""
    for path, module in model.named_modules():
        if path.startswith(_VISION_PREFIXES):
            continue
        if not isinstance(module, (nn.Embedding, nn.Linear)):
            continue
        if any(f"{path}.{name}" in weights for name in ("weight", "scales", "biases")):
            raise ValueError(f"{path}: expected only the fractional_q4 triple")
        try:
            words, scales, biases = fractional_q4_to_mlx_state(
                weights.pop(f"{path}.weight_packed"),
                weights.pop(f"{path}.weight_scale"),
                weights.pop(f"{path}.weight_offset"),
            )
        except KeyError as exc:
            raise ValueError(f"Missing fractional_q4 tensor: {exc.args[0]}") from exc
        except ValueError as exc:
            raise ValueError(f"{path}: {exc}") from exc
        weights[f"{path}.weight"] = words
        weights[f"{path}.scales"] = scales
        weights[f"{path}.biases"] = biases

    if any(
        key.startswith(_VISION_PREFIXES) and (
            key.endswith((".weight_packed", ".weight_scale", ".weight_min", ".weight"))
        )
        for key in weights
    ):
        _prepare_vision(model, weights)

    # Only the uninitialized module graph changes here. The checkpoint stays
    # outside the model until load_weights installs the original codes. The
    # vision tower keeps bf16 weights: its int4 modules were already swapped
    # for QuantizedLinear and its int8/norm modules must not quantize again.
    nn.quantize(
        model,
        group_size=64,
        bits=4,
        mode="affine",
        class_predicate=lambda path, module: hasattr(
            module, "to_quantized"
        )
        and not path.startswith(_VISION_PREFIXES),
    )


# ---------------------------------------------------------------------------
# Vision encoder int4_affine (post-training quantization, gs=32).
#
# packed_quant_config.json (vision_encoder.int4_affine): per module
#   weight_packed uint8 [N, K/2]  - the same low_nibble_even_col packing
#   weight_scale  fp16 [N, K/32]
#   weight_min    fp16 [N, K/32]  - the affine minimum, in value space
#   dequant = q * scale + weight_min; the spec calls this bit-exact to MLX
# 4-bit affine (biases = weight_min) and to GGUF Q4_1. gs=32 already equals
# MLX's group size, so nothing is replicated and the codes are never
# re-rounded.
# ---------------------------------------------------------------------------

_VISION_Q4_GROUP = 32


def _validate_vision_q4(weight_packed, weight_scale, weight_min):
    if (
        weight_packed.dtype != mx.uint8
        or weight_packed.ndim != 2
        or weight_packed.shape[1] % (_VISION_Q4_GROUP // 2)
    ):
        raise ValueError(
            "weight_packed must be uint8 [N, K/2] with K divisible by 32"
        )
    rows, byte_width = weight_packed.shape
    grid = (rows, byte_width // (_VISION_Q4_GROUP // 2))
    for name, tensor in (("weight_scale", weight_scale), ("weight_min", weight_min)):
        if tensor is None or tensor.dtype != mx.float16 or tensor.shape != grid:
            raise ValueError(f"{name} must be float16 with shape {grid}")


def vision_affine_q4_dequantize(weight_packed, weight_scale, weight_min):
    """Exact dequantization of one vision module: q * scale + weight_min."""
    _validate_vision_q4(weight_packed, weight_scale, weight_min)
    codes = _unpack_codes(weight_packed.astype(mx.uint8))
    n, k = codes.shape
    grouped = codes.reshape(
        n, k // _VISION_Q4_GROUP, _VISION_Q4_GROUP
    ).astype(mx.float32)
    out = (
        grouped * weight_scale.astype(mx.float32)[..., None]
        + weight_min.astype(mx.float32)[..., None]
    )
    return out.reshape(n, k).astype(mx.bfloat16)


def vision_affine_q4_to_mlx_state(weight_packed, weight_scale, weight_min):
    """Exact packed codes + gs=32 scale and bias for MLX affine quantization.

    Returns (weight uint32 [N, K/8], scales bf16 [N, K/32], biases bf16
    [N, K/32]); the biases are weight_min, the spec's value-space minimum.
    Scales/biases are bf16 for the same reason as the text path: fp16/fp32
    affine operands promote the matmul to fp32.
    """
    _validate_vision_q4(weight_packed, weight_scale, weight_min)
    words = weight_packed.view(mx.uint32)
    return (
        words,
        weight_scale.astype(mx.bfloat16),
        weight_min.astype(mx.bfloat16),
    )


def build_fractional_q4_model(args, weights):
    """Load an in-memory checkpoint through the same strict path as mlx_lm.load_model."""
    model = Model(args)
    state = model.sanitize(weights)
    model.load_weights(list(state.items()), strict=True)
    model.eval()
    return model, {k.removesuffix(".scales") for k in state if k.endswith(".scales")}


# ---------------------------------------------------------------------------
# Vision tower (MuseGlimmerVisionModel + adapter/projection).
#
# Ported from transformers modeling_muse_glimmer.py (Apache-2.0). The tower
# is a 50-layer encoder over packed patch tokens:
#   patch_embedder.patch_embedding  Linear(2*3*14*14 -> 1536, no bias)
#   patch_embedder.position_embedding_table  Embedding(32*32 -> 1536),
#     bilinearly resampled per image grid (zeros padding, align_corners=False)
#   ln_pre -> per-layer (LN -> window/full attn + axial 2D RoPE -> LN ->
#   GELU MLP) -> ln_post -> pixel_shuffle(merge=2) -> 6144-d tokens
#   vision_adapter fc1/fc2 (GELU) -> vision_projection -> text hidden size
#   -> weightless RMSNorm at the text eps (perception_emb_norm)
#
# packed_quant_config.json, vision_encoder:
#   int4_affine (200 modules): attn.{q,k,proj}_proj + mlp.fc1 on a gs=32
#     grid, dequant = q * scale + weight_min — weight_min IS the MLX affine
#     bias, kept verbatim (see vision_affine_q4_to_mlx_state).
#   int8_symmetric (100 modules): attn.v_proj + mlp.fc2, int8 codes x fp16
#     gs=32 scale (GGUF Q8_0). Dequantized to bf16 at load: the checkpoint's
#     row-major int8 layout is not MLX's packed 8-bit layout.
#   everything else bf16 (norms, patch embedder, adapter, projection, biases).
#
# use_ij_pos_encoding: the learned position table is indexed
# [h * pos_emb_width + w] — i is the row (h) axis, j the column (w) axis.
# Every helper below keeps h and w as separate axes end to end, so
# non-square image grids (h != w in grid_thw) get correct per-axis
# coordinates; upstream transformers 5.23 still assumes a square grid
# (its own FIXME in MuseGlimmerVisionPatchEmbedder).
# ---------------------------------------------------------------------------

_VISION_PREFIXES = ("vision_tower.", "vision_adapter.", "vision_projection.")


@dataclass
class VisionArgs:
    hidden_size: int = 1536
    intermediate_size: int = 8960
    num_hidden_layers: int = 50
    num_attention_heads: int = 16
    patch_size: int = 14
    patch_temporal: int = 2
    merge_size: int = 2
    pos_emb_height: int = 32
    pos_emb_width: int = 32
    layer_norm_eps: float = 1e-5
    rope_theta: float = 10000.0
    layer_types: Optional[List[str]] = None
    use_ij_pos_encoding: bool = True
    hidden_act: str = "gelu"

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @classmethod
    def from_config(cls, cfg: Dict[str, Any]):
        cfg = dict(cfg or {})
        rope = cfg.get("rope_parameters") or {}
        if "rope_theta" in rope:
            cfg["rope_theta"] = rope["rope_theta"]
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in cfg.items() if k in known})


def _vision_grid_list(grid_thw):
    """grid_thw mx/sequence (I,3) -> list of (t, h, w) ints."""
    if isinstance(grid_thw, mx.array):
        grid_thw = grid_thw.tolist()
    return [tuple(int(v) for v in row) for row in grid_thw]


def _vision_cu_seqlens(grid_thw):
    """Full-attention segment boundaries: one segment per frame (h*w tokens)."""
    out = [0]
    for t, h, w in _vision_grid_list(grid_thw):
        for _ in range(t):
            out.append(out[-1] + h * w)
    return mx.array(out, mx.int32)


def _vision_window_index(grid_thw, window_size, patch_size):
    """Window-attention reorder + cu seqlens (port of transformers'
    get_vision_window_index at spatial_merge_size=1)."""
    vit_win = window_size // patch_size  # patches per window side
    indices = []
    cu = [0]
    base = 0
    for t, h, w in _vision_grid_list(grid_thw):
        lh, lw = h, w
        idx = mx.arange(t * lh * lw, dtype=mx.int32).reshape(t, lh, lw)
        pad_h = vit_win - lh % vit_win
        pad_w = vit_win - lw % vit_win
        nw_h = (lh + pad_h) // vit_win
        nw_w = (lw + pad_w) // vit_win
        idx = mx.pad(
            idx,
            [(0, 0), (0, pad_h), (0, pad_w)],
            mode="constant",
            constant_values=-100,
        )
        idx = (
            idx.reshape(t, nw_h, vit_win, nw_w, vit_win)
            .transpose(0, 1, 3, 2, 4)
            .reshape(t, nw_h * nw_w, vit_win * vit_win)
        )
        valid = (idx != -100).reshape(-1)
        # Per-window token counts in window order.
        counts = valid.reshape(t * nw_h * nw_w, vit_win * vit_win).sum(
            axis=-1
        )
        counts_list = [int(c) for c in counts.tolist()]
        run = cu[-1]
        for c in counts_list:
            run += c
            cu.append(run)
        flat = idx.reshape(-1)
        # Stable-sort positions so valid (>=0) entries come first in order.
        order = mx.argsort((flat < 0).astype(mx.int32))
        n_valid = int(mx.count_nonzero(flat >= 0).item())
        keep = order[:n_valid]
        indices.append(flat[keep].astype(mx.int64) + base)
        base += t * lh * lw
    return (
        mx.concatenate(indices),
        mx.array(cu, mx.int32),
    )


def _vision_position_ids(grid_thw):
    """(total, 2) position ids in raster (h, w) order per patch.

    Returns the reference convention: columns flipped to (w, h) and offset
    by +1 (the reference position offset is 1).
    """
    outs = []
    for t, h, w in _vision_grid_list(grid_thw):
        flat = mx.arange(h * w)
        hp = flat // w
        wp = flat % w
        hw = mx.stack([hp, wp], axis=-1).astype(mx.int64)
        if t > 1:
            hw = mx.concatenate([hw] * t, axis=0)
        outs.append(hw)
    pos = mx.concatenate(outs, axis=0) if outs else mx.zeros((0, 2), mx.int64)
    return mx.flip(pos, axis=-1) + 1


def _interp_axis_taps(pos, size, side):
    """Bilinear (align_corners=False, zeros padding) taps/weights on one axis.

    pos: (P,) target coords in [0, size); side: learned-table length.
    Returns taps (P, 2) int32 and weights (P, 2) float32.
    """
    src = (pos.astype(mx.float32) + 0.5) * (side / size) - 0.5
    fl = mx.floor(src)
    offs = mx.array([0.0, 1.0], mx.float32)
    raw = fl[:, None] + offs[None, :]
    taps = mx.clip(raw, 0, side - 1).astype(mx.int32)
    dist = mx.abs(src[:, None] - fl[:, None] - offs[None, :])
    w = mx.clip(1.0 - dist, 0.0, None)
    w = w * ((raw >= 0) & (raw <= side - 1))
    return taps, w


def _vision_interp_indices_weights(grid_thw, pos_emb_h, pos_emb_w, use_ij):
    """Per-patch (indices (P,4), weights (P,4)) resampling the learned
    pos_emb_height x pos_emb_width table onto each image's (h, w) patch grid.

    h taps stride pos_emb_width, w taps stride 1 when use_ij_pos_encoding
    (i = row = h); the axes are never collapsed into a single 'side', which
    is what upstream's square-grid helper cannot express for h != w.
    """
    rows = _vision_grid_list(grid_thw)
    counts = [t * h * w for t, h, w in rows]
    total = sum(counts)
    # Per-patch grid height/width and frame-local patch index.
    ph = []
    pw = []
    within = []
    offset = 0
    for (t, h, w), c in zip(rows, counts):
        ph.extend([h] * c)
        pw.extend([w] * c)
        within.extend([(i % (h * w)) for i in range(c)])
        offset += c
    ph = mx.array(ph, mx.int32)
    pw = mx.array(pw, mx.int32)
    within = mx.array(within, mx.int32)
    row = within // pw
    col = within % pw
    h_taps, h_w = _interp_axis_taps(row, ph, pos_emb_h)
    w_taps, w_w = _interp_axis_taps(col, pw, pos_emb_w)
    if use_ij:
        idx = (
            h_taps[:, :, None] * pos_emb_w + w_taps[:, None, :]
        ).reshape(total, 4)
    else:
        idx = (
            w_taps[:, :, None] * pos_emb_h + h_taps[:, None, :]
        ).reshape(total, 4)
    w2 = (h_w[:, :, None] * w_w[:, None, :]).reshape(total, 4)
    return idx.astype(mx.int32), w2.astype(mx.float32)


def _rotate_half(x):
    h = x.shape[-1] // 2
    return mx.concatenate([-x[..., h:], x[..., :h]], axis=-1)


def _vision_rope_cos_sin(position_ids, head_dim, theta):
    """Axial 2D RoPE cos/sin, (S, 1, head_dim) for (S, heads, head_dim) q/k.

    position_ids columns are the reference's post-flip (w, h) + 1 order.
    """
    spatial = head_dim // 2
    inv = 1.0 / (
        theta ** (mx.arange(0, spatial, 2, dtype=mx.float32) / spatial)
    )
    freqs = position_ids.astype(mx.float32)[..., None] * inv  # (S, 2, spatial/2)

    def recomp(f):
        fh, fw = f[:, 0], f[:, 1]
        fhw = mx.concatenate([fh, fw], axis=-1)
        return mx.concatenate([fhw, fhw], axis=-1)

    return recomp(mx.cos(freqs))[..., None, :], recomp(mx.sin(freqs))[
        ..., None, :
    ]


def _vision_pixel_shuffle_index(grid_thw, merge):
    """Gather order grouping each merge x merge block into merge**2 rows."""
    indices = []
    offset = 0
    for t, h, w in _vision_grid_list(grid_thw):
        perm = (
            mx.arange(h * w)
            .reshape(h // merge, merge, w // merge, merge)
            .transpose(0, 2, 1, 3)
            .reshape(-1)
        )
        if t > 1:
            frames = mx.arange(t, dtype=mx.int64)[:, None] * (h * w)
            perm = (perm[None, :] + frames).reshape(-1)
        indices.append(perm.astype(mx.int32) + offset)
        offset += t * h * w
    return mx.concatenate(indices)


class VisionAttention(nn.Module):
    def __init__(self, args: VisionArgs):
        super().__init__()
        dim = args.hidden_size
        self.n_heads = args.num_attention_heads
        self.head_dim = args.head_dim
        self.scale = self.head_dim**-0.5
        self.q_proj = nn.Linear(dim, dim, bias=True)
        self.k_proj = nn.Linear(dim, dim, bias=True)
        self.v_proj = nn.Linear(dim, dim, bias=True)
        self.proj = nn.Linear(dim, dim, bias=True)

    def __call__(self, x, cos, sin, cu_seqlens):
        S = x.shape[0]
        q = self.q_proj(x).reshape(S, self.n_heads, self.head_dim)
        k = self.k_proj(x).reshape(S, self.n_heads, self.head_dim)
        v = self.v_proj(x).reshape(S, self.n_heads, self.head_dim)
        qf = q.astype(mx.float32)
        kf = k.astype(mx.float32)
        q = (qf * cos + _rotate_half(qf) * sin).astype(x.dtype)
        k = (kf * cos + _rotate_half(kf) * sin).astype(x.dtype)
        outs = []
        for i in range(cu_seqlens.shape[0] - 1):
            s, e = int(cu_seqlens[i]), int(cu_seqlens[i + 1])
            if e <= s:
                continue
            qs = q[s:e].transpose(1, 0, 2)[None]
            ks = k[s:e].transpose(1, 0, 2)[None]
            vs = v[s:e].transpose(1, 0, 2)[None]
            outs.append(
                mx.fast.scaled_dot_product_attention(
                    qs, ks, vs, scale=self.scale, mask=None
                )[0].transpose(1, 0, 2)
            )
        attn = mx.concatenate(outs, axis=0) if outs else mx.zeros((0, x.shape[-1]))
        return self.proj(attn.reshape(S, -1))


def _vision_act(name: str):
    """HF ACT2FN name -> mlx activation; unknown names fail loudly."""
    if name == "gelu":
        return nn.gelu
    if name in ("gelu_pytorch_tanh", "gelu_new"):
        return nn.gelu_approx
    if name in ("silu", "swish"):
        return nn.silu
    if name == "relu":
        return nn.relu
    raise ValueError(f"unsupported vision activation: {name!r}")


class VisionMLP(nn.Module):
    def __init__(self, args: VisionArgs):
        super().__init__()
        self.fc1 = nn.Linear(args.hidden_size, args.intermediate_size, bias=True)
        self.act = _vision_act(args.hidden_act)
        self.fc2 = nn.Linear(args.intermediate_size, args.hidden_size, bias=True)

    def __call__(self, x):
        return self.fc2(self.act(self.fc1(x)))


class VisionEncoderLayer(nn.Module):
    def __init__(self, args: VisionArgs):
        super().__init__()
        self.norm1 = nn.LayerNorm(args.hidden_size, eps=args.layer_norm_eps)
        self.norm2 = nn.LayerNorm(args.hidden_size, eps=args.layer_norm_eps)
        self.attn = VisionAttention(args)
        self.mlp = VisionMLP(args)

    def __call__(self, x, cos, sin, cu_seqlens):
        x = x + self.attn(self.norm1(x), cos, sin, cu_seqlens)
        return x + self.mlp(self.norm2(x))


class VisionPatchEmbedder(nn.Module):
    def __init__(self, args: VisionArgs):
        super().__init__()
        patch = args.patch_temporal * 3 * args.patch_size * args.patch_size
        self.patch_embedding = nn.Linear(patch, args.hidden_size, bias=False)
        self.position_embedding_table = nn.Embedding(
            args.pos_emb_height * args.pos_emb_width, args.hidden_size
        )
        self.args = args

    def __call__(self, pixel_values, grid_thw):
        pixel_values = pixel_values.astype(self.patch_embedding.weight.dtype)
        x = self.patch_embedding(pixel_values)
        idx, w = _vision_interp_indices_weights(
            grid_thw,
            self.args.pos_emb_height,
            self.args.pos_emb_width,
            self.args.use_ij_pos_encoding,
        )
        pos = self.position_embedding_table(idx)
        pos = (pos.astype(mx.float32) * w[:, :, None]).sum(axis=1)
        return x + pos.astype(x.dtype)


class VisionAdapter(nn.Module):
    def __init__(self, in_dim: int, proj_dim: int, act: str = "gelu"):
        super().__init__()
        self.act = _vision_act(act)
        self.fc1 = nn.Linear(in_dim, proj_dim, bias=False)
        self.fc2 = nn.Linear(proj_dim, proj_dim, bias=False)

    def __call__(self, x):
        return self.act(self.fc2(self.act(self.fc1(x))))


class MuseGlimmerVisionTower(nn.Module):
    def __init__(self, args: VisionArgs):
        super().__init__()
        self.args = args
        self.patch_embedder = VisionPatchEmbedder(args)
        self.ln_pre = nn.LayerNorm(args.hidden_size, eps=args.layer_norm_eps)
        self.layers = [
            VisionEncoderLayer(args) for _ in range(args.num_hidden_layers)
        ]
        self.ln_post = nn.LayerNorm(args.hidden_size, eps=args.layer_norm_eps)
        self.window_size = args.pos_emb_height * args.patch_size
        self.merge_size = args.merge_size
        if args.layer_types is None:
            # Config pattern: full attention every 4th layer from index 3,
            # and always on the last layer (HF MuseGlimmerVisionConfig).
            args.layer_types = [
                "full_attention"
                if i % 4 == 3 or i == args.num_hidden_layers - 1
                else "window_attention"
                for i in range(args.num_hidden_layers)
            ]

    def pixel_shuffle(self, hidden_states, grid_thw):
        factor = self.merge_size
        dim = hidden_states.shape[-1]
        idx = _vision_pixel_shuffle_index(grid_thw, factor)
        hidden_states = hidden_states[idx]
        return (
            hidden_states.reshape(-1, factor * factor, dim)
            .transpose(0, 2, 1)
            .reshape(-1, dim * factor * factor)
        )

    def __call__(self, pixel_values, grid_thw):
        window_index, cu_window = _vision_window_index(
            grid_thw, self.window_size, self.args.patch_size
        )
        cu_full = _vision_cu_seqlens(grid_thw)
        pos_ids = _vision_position_ids(grid_thw)[window_index]
        cos, sin = _vision_rope_cos_sin(
            pos_ids, self.args.head_dim, self.args.rope_theta
        )
        hidden = self.ln_pre(self.patch_embedder(pixel_values, grid_thw))
        hidden = hidden[window_index]
        for i, layer in enumerate(self.layers):
            cu = cu_window if self.args.layer_types[i] == "window_attention" else cu_full
            hidden = layer(hidden, cos, sin, cu)
        hidden = hidden[mx.argsort(window_index.astype(mx.int32))]
        hidden = self.ln_post(hidden)
        return self.pixel_shuffle(hidden, grid_thw)

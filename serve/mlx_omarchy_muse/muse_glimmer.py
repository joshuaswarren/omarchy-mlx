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


class CenteredRMSNorm(nn.Module):
    """norm(x) * (1 + weight), the checkpoint's baked +1 offset."""

    def __init__(self, dims: int, eps: float):
        super().__init__()
        self.weight = mx.zeros((dims,))
        self.eps = eps

    def __call__(self, x):
        return _norm_fp32(x, 1.0 + self.weight, self.eps)


class WeightlessRMSNorm(nn.Module):
    def __init__(self, eps: float):
        super().__init__()
        self.eps = eps

    def __call__(self, x):
        return _norm_fp32(x, None, self.eps)


class ScaleRMSNorm(nn.Module):
    """norm(x) * weight, the final norm (weight as scale, no offset)."""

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

    def __call__(self, x, mask=None, cache=None):
        h = self.self_attn(self.input_layernorm(x), mask, cache)
        x = x + self.post_attention_layernorm(h)

        h = self.mlp(self.pre_feedforward_layernorm(x))
        return x + self.post_feedforward_layernorm(h)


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

        for layer, c in zip(self.layers, cache):
            h = layer(h, masks[layer.self_attn.is_sliding], c)
        return self.norm(h)


class Model(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args
        self.model_type = args.model_type
        self.model = MuseGlimmerModel(args)
        if not args.tie_word_embeddings:
            self.lm_head = nn.Linear(args.hidden_size, args.vocab_size, bias=False)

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
            # Drop the vision tower and adapter of the multimodal checkpoint;
            # the text track never exercises them.
            if key.startswith(
                ("model.vision_", "model.audio_tower.", "vision_", "audio_tower.")
            ):
                continue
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
            key.endswith((".weight_packed", ".weight_scale", ".weight_offset")) for key in out
        ):
            _prepare_fractional_q4(self, out)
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
        return [
            (
                RotatingKVCache(max_size=self.args.sliding_window, keep=0)
                if layer.self_attn.is_sliding
                else FractionalQ4KVCache()
            )
            for layer in self.layers
        ]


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

    Returns (weight uint32 [N, K/8], scales fp32 [N, K/64], biases fp32
    [N, K/64]) in MLX's affine convention (scale * q + bias). The fp16-stored
    spec values are exact in fp32, so the dequantization is bit-exact and the
    Omarchy backend has the fp32-scale kernel.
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
        mx.repeat(scale, _Q4_GROUP_REPLICATE, axis=-1),
        mx.repeat(bias, _Q4_GROUP_REPLICATE, axis=-1),
    )


def _prepare_fractional_q4(model, weights):
    """Convert Meta's text tensors before mlx-lm applies its strict weight checks."""
    for path, module in model.named_modules():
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

    # Only the uninitialized module graph changes here. The checkpoint stays
    # outside the model until load_weights installs the original codes.
    nn.quantize(model, group_size=64, bits=4, mode="affine")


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
        if tensor.dtype != mx.float16 or tensor.shape != grid:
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

    Returns (weight uint32 [N, K/8], scales fp32 [N, K/32], biases fp32
    [N, K/32]); the biases are weight_min, the spec's value-space minimum.
    """
    _validate_vision_q4(weight_packed, weight_scale, weight_min)
    words = weight_packed.view(mx.uint32)
    return words, weight_scale.astype(mx.float32), weight_min.astype(mx.float32)


def build_fractional_q4_model(args, weights):
    """Load an in-memory checkpoint through the same strict path as mlx_lm.load_model."""
    model = Model(args)
    state = model.sanitize(weights)
    model.load_weights(list(state.items()), strict=True)
    model.eval()
    return model, {k.removesuffix(".scales") for k in state if k.endswith(".scales")}

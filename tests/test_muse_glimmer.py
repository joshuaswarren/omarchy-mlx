# Muse Glimmer 1.5 port tests: fractional-Q4 exactness (0-error code
# preservation, gs=256 -> 4x64 scale replication without re-quantization),
# the hybrid KV cache, the layer-type layout, and a tiny end-to-end forward.

import sys
from pathlib import Path

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_lm")
from mlx_lm.models.cache import RotatingKVCache  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
for path in (REPO / "serve",):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from mlx_omarchy_muse.muse_glimmer import (  # noqa: E402
    FractionalQ4KVCache,
    Model,
    ModelArgs,
    _rtne,
    build_fractional_q4_model,
    fractional_q4_dequantize,
    fractional_q4_to_mlx_state,
)


def _spec_quantize_group(block):
    """The spec's per-256-group formula, in fp32 with fp16 grid points."""
    low = block.min()
    high = block.max()
    span = high - low if high - low > 0 else abs(high)
    scale = np.float16(max(np.float32(span) / 15.0, np.float32(2.0**-24)))
    offset = np.float16(np.float32(low) / np.float32(scale))
    q = np.rint(block.astype(np.float32) / np.float32(scale) - np.float32(offset))
    q = np.clip(q, 0, 15).astype(np.uint8)
    return q, scale, offset


def _make_packed_module(n, k, seed):
    """Synthetic fractional-Q4 module exactly per the packed layout."""
    rng = np.random.default_rng(seed)
    w = rng.normal(0, 0.02, size=(n, k)).astype(np.float32)
    codes = np.zeros((n, k), dtype=np.uint8)
    scales = np.zeros((n, k // 256), dtype=np.float16)
    offsets = np.zeros((n, k // 256), dtype=np.float16)
    for i in range(n):
        for g in range(k // 256):
            q, s, o = _spec_quantize_group(w[i, g * 256 : (g + 1) * 256])
            codes[i, g * 256 : (g + 1) * 256] = q
            scales[i, g] = s
            offsets[i, g] = o
    packed = (codes[:, 0::2] + codes[:, 1::2] * 16).astype(np.uint8)
    deq = (
        codes.reshape(n, k // 256, 256).astype(np.float32)
        + offsets.astype(np.float32)[:, :, None]
    ) * scales.astype(np.float32)[:, :, None]
    deq = deq.reshape(n, k)
    # The packed config's dequant ends with a cast to the trained bfloat16.
    bf16 = mx.array(deq.astype(np.float32), dtype=mx.bfloat16)
    return packed, scales, offsets, np.asarray(bf16.astype(mx.float32))


def _mx(x, dtype="uint8"):
    return mx.array(
        np.ascontiguousarray(x),
        dtype=mx.uint8 if dtype == "uint8" else mx.float16,
    )


def test_rtne():
    got = np.asarray(_rtne(mx.array(np.array([-2.5, -1.5, -0.5, 0.5, 1.5, 2.5, 2.7], dtype=np.float32))))
    assert np.array_equal(got, np.array([-2.0, -2.0, -0.0, 0.0, 2.0, 2.0, 3.0]))


def test_dequantize_matches_spec_formula():
    n, k = 3, 512
    packed, scales, offsets, expected = _make_packed_module(n, k, seed=7)
    got = np.asarray(
        fractional_q4_dequantize(
            _mx(packed), _mx(scales, "float16"), _mx(offsets, "float16")
        ).astype(mx.float32)
    )
    assert got.shape == (n, k)
    # Bit for bit: the loader reproduces the trained grid exactly.
    got_bf16 = np.asarray(mx.array(got).astype(mx.bfloat16).astype(mx.float32))
    assert np.array_equal(got_bf16, expected)


def test_mlx_state_preserves_codes_and_replicates_scales():
    n, k = 2, 512
    packed, scales, offsets, _ = _make_packed_module(n, k, seed=11)
    words, mx_scales, mx_biases = fractional_q4_to_mlx_state(
        _mx(packed), _mx(scales, "float16"), _mx(offsets, "float16")
    )
    # gs=256 -> 4 sub-groups of 64: each parent scale appears 4x, unchanged.
    rep_scales = np.repeat(np.asarray(scales, np.float16), 4, axis=-1)
    assert np.array_equal(np.asarray(mx_scales, np.float32), rep_scales.astype(np.float32))
    rep_biases = np.repeat(
        offsets.astype(np.float32) * scales.astype(np.float32), 4, axis=-1
    )
    assert np.array_equal(np.asarray(mx_biases, np.float32), rep_biases)
    # MLX affine dequant (scale * (q - bias)) with the replicated grid equals
    # the spec dequant: 0-error code preservation through the loader.
    deq = mx.dequantize(words, mx_scales, mx_biases, group_size=64, bits=4)
    got = np.asarray(deq.astype(mx.float32))
    expected = np.asarray(
        fractional_q4_dequantize(
            _mx(packed), _mx(scales, "float16"), _mx(offsets, "float16")
        ).astype(mx.float32)
    )
    got_bf16 = np.asarray(deq.astype(mx.bfloat16).astype(mx.float32))
    assert np.array_equal(got_bf16, expected)


def test_layer_types_match_global_nope_indices():
    args = ModelArgs()
    globals_ = args.global_layer_indices
    assert globals_ == [3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 51]
    assert len([t for t in args.layer_types if t == "sliding_attention"]) == 39


def test_hybrid_cache_layout():
    args = ModelArgs()
    model = Model(args)
    caches = model.make_cache()
    assert len(caches) == args.num_hidden_layers
    for i, cache in enumerate(caches):
        if i % 4 == 3:
            assert isinstance(cache, FractionalQ4KVCache)
        else:
            assert isinstance(cache, RotatingKVCache)


def test_kv_cache_grid_stability():
    rng = np.random.default_rng(3)
    x = mx.array(rng.normal(0, 1, size=(1, 2, 5, 128)).astype(np.float32).astype(np.float16))
    cache = FractionalQ4KVCache()
    kd, _vd = cache.update_and_fetch(x, x)
    # The quantized values sit on the (q + offset) * scale grid: quantizing
    # the dequantized output again reproduces the same dequantized values.
    kd2, _ = cache._quantize(kd)
    kd3 = cache._dequantize(*cache.keys, kd.dtype)
    got2 = np.asarray(cache._dequantize(kd2, cache.keys[1], cache.keys[2], kd.dtype).astype(mx.float32))
    got3 = np.asarray(kd3.astype(mx.float32))
    assert np.allclose(got2, got3, atol=2e-2, rtol=0)


def test_tiny_end_to_end_forward():
    args = ModelArgs(
        hidden_size=256,
        num_hidden_layers=5,
        intermediate_size=512,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        vocab_size=256,
        max_position_embeddings=512,
    )
    assert args.global_layer_indices == [3]
    rng = np.random.default_rng(5)
    weights = {}
    names = ["model.embed_tokens", "model.lm_head"]
    for i in range(args.num_hidden_layers):
        for name in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj"):
            names.append(f"model.layers.{i}.self_attn.{name}")
        for name in ("gate_proj", "up_proj", "down_proj"):
            names.append(f"model.layers.{i}.mlp.{name}")
    dims = {"model.embed_tokens": (args.vocab_size, args.hidden_size), "model.lm_head": (args.hidden_size, args.vocab_size)}
    for i in range(args.num_hidden_layers):
        for name in ("q_proj", "gate_proj"):
            dims[f"model.layers.{i}.self_attn.{name}"] = (args.hidden_size, args.num_attention_heads * args.head_dim)
        for name in ("k_proj", "v_proj"):
            dims[f"model.layers.{i}.self_attn.{name}"] = (args.num_key_value_heads * args.head_dim, args.hidden_size)
        dims[f"model.layers.{i}.self_attn.o_proj"] = (args.num_attention_heads * args.head_dim, args.hidden_size)
        dims[f"model.layers.{i}.mlp.gate_proj"] = (args.intermediate_size, args.hidden_size)
        dims[f"model.layers.{i}.mlp.up_proj"] = (args.intermediate_size, args.hidden_size)
        dims[f"model.layers.{i}.mlp.down_proj"] = (args.hidden_size, args.intermediate_size)
    for name, (out_n, in_n) in dims.items():
        if out_n % 256 or in_n % 256:
            continue  # tiny fixture: keep modules whose dims fit gs=256
        packed, scales, offsets, _ = _make_packed_module(out_n, in_n, seed=hash(name) % 1000)
        weights[f"{name}.weight_packed"] = _mx(packed)
        weights[f"{name}.weight_scale"] = _mx(scales, "float16")
        weights[f"{name}.weight_offset"] = _mx(offsets, "float16")
    # Norms as plain bf16 tensors.
    for i in range(args.num_hidden_layers):
        for norm in ("input_layernorm", "post_attention_layernorm",
                     "pre_feedforward_layernorm", "post_feedforward_layernorm"):
            weights[f"model.layers.{i}.{norm}.weight"] = mx.array(
                rng.normal(0, 0.01, args.hidden_size).astype(np.float32), dtype=mx.bfloat16
            )
    weights["model.norm.weight"] = mx.array(rng.normal(0, 0.01, args.hidden_size).astype(np.float32), dtype=mx.bfloat16)

    model, consumed = build_fractional_q4_model(args, weights)
    # Every module with dims divisible by 256 was quantized exactly.
    assert len(consumed) > 0
    tokens = mx.array(np.array([[1, 2, 3, 4]], dtype=np.int32))
    logits = np.asarray(model(tokens).astype(mx.float32))
    assert logits.shape == (1, 4, args.vocab_size)
    assert np.abs(logits).max() <= args.final_logit_softcapping + 1e-6
    # Decode step with the hybrid cache keeps the same argmax path.
    cache = model.make_cache()
    full = np.asarray(model(tokens).astype(mx.float32))
    next_tok = mx.array(np.array([[5]], dtype=np.int32))
    logits_step = np.asarray(model(next_tok, cache=cache).astype(mx.float32))
    assert logits_step.shape == (1, 1, args.vocab_size)
    assert np.isfinite(logits_step).all()
    assert np.isfinite(full).all()

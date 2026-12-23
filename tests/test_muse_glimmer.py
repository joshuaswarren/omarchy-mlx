# Muse Glimmer 1.5 port tests: fractional-Q4 exactness (0-error code
# preservation, gs=256 -> 4x64 scale replication without re-quantization),
# the hybrid KV cache, the layer-type layout, and a tiny end-to-end forward.

import io
import json
import sys
from pathlib import Path

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_lm")
from mlx_lm.generate import generate_step  # noqa: E402
from mlx_lm.models.cache import RotatingKVCache, make_prompt_cache  # noqa: E402
from mlx_lm.utils import load_model  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
for path in (REPO / "serve",):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import mlx_omarchy_muse  # noqa: E402
from mlx_omarchy_muse.muse_glimmer import (  # noqa: E402
    CenteredRMSNorm,
    FractionalQ4KVCache,
    Model,
    ModelArgs,
    _rtne,
    _unpack_codes,
    build_fractional_q4_model,
    fractional_q4_dequantize,
    fractional_q4_to_mlx_state,
    vision_affine_q4_dequantize,
    vision_affine_q4_to_mlx_state,
)


def _make_vision_module(n, k, seed):
    """Synthetic vision int4_affine module (gs=32, biases = weight_min)."""
    rng = np.random.default_rng(seed)
    codes = rng.integers(0, 16, size=(n, k), dtype=np.uint8)
    scales = rng.uniform(0.003, 0.008, size=(n, k // 32)).astype(np.float16)
    mins = rng.uniform(-0.05, 0.05, size=(n, k // 32)).astype(np.float16)
    packed = (codes[:, 0::2] + codes[:, 1::2] * 16).astype(np.uint8)
    deq = (
        codes.reshape(n, k // 32, 32).astype(np.float32)
        * scales.astype(np.float32)[:, :, None]
        + mins.astype(np.float32)[:, :, None]
    ).reshape(n, k)
    bf16 = np.asarray(mx.array(deq, dtype=mx.bfloat16).astype(mx.float32))
    return packed, scales, mins, bf16


def _bf16(x):
    """Round a float32 array to the bfloat16 grid (round half to even)."""
    bits = np.ascontiguousarray(x, np.float32).view(np.uint32)
    rounded = (bits + np.uint32(0x7FFF) + ((bits >> np.uint32(16)) & np.uint32(1)))
    return (rounded & np.uint32(0xFFFF0000)).view(np.float32)


def test_centered_norm_offset_sum_stays_fp32():
    # The reference (HF MuseGlimmerTextCenteredRMSNorm, mirrored by the vLLM
    # port) computes norm(x).float() * (1.0 + weight.float()) and rounds to
    # bf16 once at the end. Adding the +1 offset in bf16 first rounded
    # (1 + w) twice and cost -0.0037 KLD in the parity run.
    rng = np.random.default_rng(23)
    w = mx.array(rng.uniform(-0.05, 0.05, 256).astype(np.float32), mx.bfloat16)
    x = mx.array(rng.normal(0, 1, (2, 3, 256)).astype(np.float32), mx.bfloat16)
    norm = CenteredRMSNorm(256, 1e-5)
    norm.load_weights([("weight", w)])
    got = np.asarray(norm(x).astype(mx.float32))

    x32 = x.astype(mx.float32)
    expected = (
        x32
        * mx.rsqrt(mx.mean(mx.square(x32), axis=-1, keepdims=True) + 1e-5)
        * (1.0 + w.astype(mx.float32))
    ).astype(mx.bfloat16)
    np.testing.assert_array_equal(got, np.asarray(expected.astype(mx.float32)))

    # The bf16-rounded offset sum must actually differ somewhere, or this
    # test cannot catch the regression it exists for.
    buggy = (
        x32
        * mx.rsqrt(mx.mean(mx.square(x32), axis=-1, keepdims=True) + 1e-5)
        * (1.0 + w).astype(mx.float32)
    ).astype(mx.bfloat16)
    assert not np.array_equal(got, np.asarray(buggy.astype(mx.float32)))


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


def _bf16(x):
    """fp32 numpy -> float32 numpy rounded through bfloat16 (MLX affine
    scales/biases are stored bf16: fp16/fp32 operands promote the matmul to
    fp32, costing -16.5% decode on M4/M5)."""
    return np.asarray(mx.array(x, mx.float32).astype(mx.bfloat16).astype(mx.float32))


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
    # gs=256 -> 4 sub-groups of 64: each parent scale appears 4x, unchanged
    # up to the bf16 storage rounding the affine path mandates.
    rep_scales = np.repeat(scales.astype(np.float32), 4, axis=-1)
    assert np.array_equal(
        np.asarray(mx_scales.astype(mx.float32)), _bf16(rep_scales)
    )
    rep_biases = np.repeat(
        offsets.astype(np.float32) * scales.astype(np.float32), 4, axis=-1
    )
    assert np.array_equal(
        np.asarray(mx_biases.astype(mx.float32)), _bf16(rep_biases)
    )
    assert np.array_equal(np.asarray(words).view(np.uint8), packed)
    deq = mx.dequantize(words, mx_scales, mx_biases, group_size=64, bits=4)
    # Re-derive the expected grid from the SAME bf16 operands: unpack the
    # stored codes and apply scale * q + bias per gs=64 group. This checks
    # the code/group mapping bit-exactly; the operand values themselves are
    # asserted bf16-rounded above.
    codes = _unpack_codes(_mx(packed))
    n, k = codes.shape
    manual = (
        codes.reshape(n, k // 64, 64).astype(mx.float32)
        * mx_scales.astype(mx.float32)[..., None]
        + mx_biases.astype(mx.float32)[..., None]
    ).reshape(n, k)
    got_bf16 = np.asarray(deq.astype(mx.bfloat16).astype(mx.float32))
    want_bf16 = np.asarray(manual.astype(mx.bfloat16).astype(mx.float32))
    assert np.array_equal(got_bf16, want_bf16)


def _make_vision_affine_module(n, k, seed):
    """Synthetic vision int4_affine module per packed_quant_config.json.

    Post-training quantization, group_size 32: dequant = q * scale + min,
    with weight_min already in value space (the MLX affine bias).
    """
    rng = np.random.default_rng(seed)
    w = rng.normal(0, 0.02, size=(n, k)).astype(np.float32)
    codes = np.zeros((n, k), dtype=np.uint8)
    scales = np.zeros((n, k // 32), dtype=np.float16)
    mins = np.zeros((n, k // 32), dtype=np.float16)
    for i in range(n):
        for g in range(k // 32):
            block = w[i, g * 32 : (g + 1) * 32]
            low, high = block.min(), block.max()
            scale = np.float16(max(np.float32(high - low) / 15.0, np.float32(2.0**-24)))
            minimum = np.float16(low)
            q = np.rint((block - np.float32(minimum)) / np.float32(scale))
            q = np.clip(q, 0, 15).astype(np.uint8)
            codes[i, g * 32 : (g + 1) * 32] = q
            scales[i, g] = scale
            mins[i, g] = minimum
    packed = (codes[:, 0::2] + codes[:, 1::2] * 16).astype(np.uint8)
    deq = (
        codes.reshape(n, k // 32, 32).astype(np.float32)
        * scales.astype(np.float32)[:, :, None]
        + mins.astype(np.float32)[:, :, None]
    ).reshape(n, k)
    bf16 = mx.array(deq.astype(np.float32), dtype=mx.bfloat16)
    return packed, scales, mins, np.asarray(bf16.astype(mx.float32))


def test_vision_affine_dequantize_matches_spec_formula():
    n, k = 3, 128
    packed, scales, mins, expected = _make_vision_affine_module(n, k, seed=7)
    got = np.asarray(
        vision_affine_q4_dequantize(_mx(packed), _mx(scales, "float16"), _mx(mins, "float16"))
        .astype(mx.float32)
    )
    assert got.shape == (n, k)
    got_bf16 = np.asarray(mx.array(got).astype(mx.bfloat16).astype(mx.float32))
    assert np.array_equal(got_bf16, expected)


def test_vision_affine_mlx_state_is_exact_at_gs32():
    n, k = 2, 128
    packed, scales, mins, _ = _make_vision_affine_module(n, k, seed=11)
    words, mx_scales, mx_biases = vision_affine_q4_to_mlx_state(
        _mx(packed), _mx(scales, "float16"), _mx(mins, "float16")
    )
    # gs=32 is already an MLX group size: no replication, and the bias is the
    # stored weight_min verbatim (value space), not an offset * scale product.
    assert np.array_equal(
        np.asarray(mx_scales.astype(mx.float32)),
        _bf16(scales.astype(np.float32)),
    )
    assert np.array_equal(
        np.asarray(mx_biases.astype(mx.float32)),
        _bf16(mins.astype(np.float32)),
    )
    assert np.array_equal(np.asarray(words).view(np.uint8), packed)
    deq = mx.dequantize(words, mx_scales, mx_biases, group_size=32, bits=4)
    # Same approach as the text path: re-derive from the stored bf16
    # operands so the code/group mapping is checked bit-exactly.
    codes = _unpack_codes(_mx(packed))
    n, k = codes.shape
    manual = (
        codes.reshape(n, k // 32, 32).astype(mx.float32)
        * mx_scales.astype(mx.float32)[..., None]
        + mx_biases.astype(mx.float32)[..., None]
    ).reshape(n, k)
    got_bf16 = np.asarray(deq.astype(mx.bfloat16).astype(mx.float32))
    want_bf16 = np.asarray(manual.astype(mx.bfloat16).astype(mx.float32))
    assert np.array_equal(got_bf16, want_bf16)


@pytest.mark.parametrize("problem", ["missing", "shape", "dtype"])
def test_vision_affine_rejects_bad_tensors(problem):
    packed = mx.zeros((2, 64), mx.uint8)
    scales = mx.zeros((2, 4), mx.float16)
    mins = mx.zeros((2, 4), mx.float16)
    if problem == "missing":
        mins = None
    elif problem == "shape":
        scales = mx.zeros((2, 8), mx.float16)
    else:
        packed = packed.astype(mx.int32)
    with pytest.raises(ValueError):
        vision_affine_q4_to_mlx_state(packed, scales, mins)


def test_layer_types_match_global_nope_indices():
    args = ModelArgs()
    globals_ = args.global_layer_indices
    assert globals_ == [3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 51]
    assert len([t for t in args.layer_types if t == "sliding_attention"]) == 39


def test_hybrid_cache_layout():
    # Keep the full schedule, not the 30B parameter shapes.
    args = ModelArgs(
        hidden_size=64, intermediate_size=128, num_attention_heads=2,
        num_key_value_heads=1, head_dim=32, vocab_size=16,
    )
    model = Model(args)
    caches = make_prompt_cache(model)
    assert len(caches) == len(model.layers) == 52
    for i, (layer, cache) in enumerate(zip(model.layers, caches)):
        assert layer.mlp.up_proj.weight.shape == (128, 64)
        if i % 4 == 3:
            assert layer.self_attn.rope is None
            assert isinstance(cache, FractionalQ4KVCache)
        else:
            assert layer.self_attn.rope is not None
            assert isinstance(cache, RotatingKVCache)
            assert cache.max_size == 2048


@pytest.mark.parametrize("layout", [["full_attention"], ["sliding_attention", "typo"]])
def test_invalid_schedule_does_not_silently_change_attention(layout):
    with pytest.raises(ValueError, match="layer_types"):
        ModelArgs(num_hidden_layers=2, layer_types=layout)


def test_fractional_config_rejects_a_different_grid():
    with pytest.raises(ValueError, match="group_size=256"):
        ModelArgs.from_dict({"quantization_config": {"quant_method": "fractional_q4", "group_size": 64}})


def test_dense_text_weights_stay_dense_and_a_short_cache_cannot_skip_layers():
    args = ModelArgs(hidden_size=64, intermediate_size=128, num_attention_heads=2,
                     num_key_value_heads=1, head_dim=32, vocab_size=16, num_hidden_layers=2)
    model = Model(args)
    dense = mx.ones((16, 64), mx.bfloat16)
    state = model.sanitize({"model.language_model.embed_tokens.weight": dense})
    assert state["model.embed_tokens.weight"] is dense
    assert not hasattr(model.model.embed_tokens, "bits")
    with pytest.raises(ValueError, match="one cache per decoder layer"):
        model(mx.array([[1]]), cache=model.make_cache()[:-1])


def test_kv_cache_grid_stability():
    rng = np.random.default_rng(3)
    x = mx.array(rng.normal(0, 1, size=(1, 2, 5, 128)).astype(np.float32).astype(np.float16))
    cache = FractionalQ4KVCache()
    kd, _vd = cache.update_and_fetch(x, x)
    # The quantized values sit on the (q + offset) * scale grid: quantizing
    # the dequantized output again reproduces the same dequantized values.
    other = FractionalQ4KVCache()
    kd2, _ = other.update_and_fetch(kd, kd)
    np.testing.assert_allclose(np.asarray(kd2), np.asarray(kd), atol=2e-2, rtol=0)


def test_fractional_cache_stores_independent_32_wide_groups():
    rng = np.random.default_rng(14)
    x = rng.normal(size=(1, 2, 3, 64)).astype(np.float32)
    x[0, 0, 0, :32] = 0
    x[0, 1, 1, 32:] = -0.75
    cache = FractionalQ4KVCache()
    for part in (x[:, :, :2], x[:, :, 2:]):
        k, v = cache.update_and_fetch(mx.array(part), mx.array(-part))
    for source, stored, fetched in ((x, cache.keys, k), (-x, cache.values, v)):
        groups = source.reshape(-1, 32)
        codes, scales, offsets = map(np.array, zip(*map(_spec_quantize_group, groups)))
        packed = codes[:, ::2] + 16 * codes[:, 1::2]
        assert stored[0].dtype == mx.uint8
        assert stored[1].dtype == stored[2].dtype == mx.float16
        for actual, expected in zip(stored, (packed, scales, offsets)):
            np.testing.assert_array_equal(np.asarray(actual).reshape(expected.shape), expected)
        expected = (codes + offsets[:, None].astype(np.float32)) * scales[:, None].astype(np.float32)
        np.testing.assert_array_equal(np.asarray(fetched), expected.reshape(source.shape))
    assert cache.trim(1) == 1
    k2, v2 = cache.update_and_fetch(mx.array(x[:, :, 2:]), mx.array(-x[:, :, 2:]))
    np.testing.assert_array_equal(np.asarray(k2), np.asarray(k))
    np.testing.assert_array_equal(np.asarray(v2), np.asarray(v))


@pytest.fixture
def packed_checkpoint():
    # Meta's nested text layout, with non-square projections and a top-level head.
    text = dict(
        model_type="muse_glimmer_text", hidden_size=256, num_hidden_layers=4,
        intermediate_size=512, num_attention_heads=8, num_key_value_heads=2,
        head_dim=64, vocab_size=48, sliding_window=3,
        layer_types=["sliding_attention"] * 3 + ["full_attention"],
        rope_parameters={"rope_type": "default", "rope_theta": 500000.0},
    )
    config = dict(
        model_type="muse_glimmer", text_config=text,
        quantization_config=dict(quant_method="fractional_q4", format="packed", bits=4, group_size=256),
    )
    rng = np.random.default_rng(5)
    weights = {"model.vision_tower.layers.0.attn.q_proj.weight_packed": mx.zeros((1, 16), mx.uint8)}

    def packed(name, rows, cols):
        shape = (rows, cols // 256)
        weights[name + ".weight_packed"] = mx.array(rng.integers(256, size=(rows, cols // 2), dtype=np.uint8))
        weights[name + ".weight_scale"] = mx.array(rng.uniform(0.003, 0.008, shape), mx.float16)
        weights[name + ".weight_offset"] = mx.array(rng.uniform(-9, -6, shape), mx.float16)

    packed("model.language_model.embed_tokens", 48, 256)
    packed("lm_head", 48, 256)
    for i in range(text["num_hidden_layers"]):
        layer = f"model.language_model.layers.{i}"
        for name in ("q_proj", "gate_proj"):
            packed(f"{layer}.self_attn.{name}", 512, 256)
        for name in ("k_proj", "v_proj"):
            packed(f"{layer}.self_attn.{name}", 128, 256)
        packed(f"{layer}.self_attn.o_proj", 256, 512)
        packed(f"{layer}.mlp.gate_proj", 512, 256)
        packed(f"{layer}.mlp.up_proj", 512, 256)
        packed(f"{layer}.mlp.down_proj", 256, 512)
        for norm in ("input_layernorm", "post_attention_layernorm",
                     "pre_feedforward_layernorm", "post_feedforward_layernorm"):
            weights[f"{layer}.{norm}.weight"] = mx.array(rng.normal(0, 0.01, 256), mx.bfloat16)
    weights["model.language_model.norm.weight"] = mx.ones((256,), mx.bfloat16)
    return config, weights


def test_tiny_end_to_end_forward(packed_checkpoint):
    config, weights = packed_checkpoint
    args = ModelArgs.from_dict(config)
    model, consumed = build_fractional_q4_model(args, weights)
    assert len(consumed) == 2 + 8 * args.num_hidden_layers
    assert {"model.embed_tokens", "lm_head", "model.layers.3.self_attn.k_proj"} <= consumed
    logits = np.asarray(model(mx.array([[1, 2, 3, 4]])).astype(mx.float32))
    assert logits.shape == (1, 4, args.vocab_size)
    assert 0 < np.abs(logits).max() <= args.final_logit_softcapping


@pytest.mark.parametrize("knob", ["0", "1"])
def test_sandwich_norms_cover_every_pair_without_changing_a_bit(monkeypatch, packed_checkpoint, knob):
    monkeypatch.setenv("MLX_OMARCHY_SANDWICH_NORM", knob)
    config, weights = packed_checkpoint
    args = ModelArgs.from_dict(config)
    model, _ = build_fractional_q4_model(args, weights)
    tokens = mx.array([[1, 2, 3, 4, 5]])

    # Every post-norm has a pre-norm after it: two per layer, the last one
    # feeding the model's final norm.
    fused = getattr(mx.fast, "rms_norm_sandwich", None)
    if fused is None:
        pytest.skip("this mlx build has no mx.fast.rms_norm_sandwich")
    calls = []

    def counted(*a, **kw):
        calls.append((kw["post_offset"], kw["pre_offset"]))
        return fused(*a, **kw)

    monkeypatch.setattr(mx.fast, "rms_norm_sandwich", counted)
    mx.eval(mx.zeros(1) + 1)  # the backend rereads the knob after an eval
    with_fusion = model(tokens)
    pairs = 2 * args.num_hidden_layers
    assert calls == [(1.0, 1.0)] * (pairs - 1) + [(1.0, 0.0)]
    # Count the fused nodes: a silent fallback would compare the separate
    # norms with themselves.
    graph = io.StringIO()
    mx.export_to_dot(graph, with_fusion)
    fused_nodes = graph.getvalue().count("RMSNormSandwich")
    if knob == "0":
        assert fused_nodes == 0
    elif mx.default_device() == mx.Device(mx.gpu):
        assert fused_nodes == pairs
    mx.eval(with_fusion)

    # Without the primitive the model runs the separate norm modules.
    monkeypatch.delattr(mx.fast, "rms_norm_sandwich")
    separate = model(tokens)
    np.testing.assert_array_equal(
        np.asarray(with_fusion.astype(mx.float32)), np.asarray(separate.astype(mx.float32))
    )


def test_native_load_and_chunked_generation(tmp_path, packed_checkpoint):
    config, weights = packed_checkpoint
    (tmp_path / "config.json").write_text(json.dumps(config))
    mx.save_safetensors(str(tmp_path / "model.safetensors"), weights)
    mlx_omarchy_muse.register()
    model, _ = load_model(tmp_path, strict=True)
    assert type(model).__module__ == mlx_omarchy_muse.GLIMMER_NAME
    assert model.model_type == "muse_glimmer"
    modules = dict(model.named_modules())
    for key, packed in weights.items():
        if key.startswith("model.vision_") or not key.endswith(".weight_packed"):
            continue
        src = key.removesuffix(".weight_packed")
        module = modules[src.replace("model.language_model.", "model.")]
        assert (module.bits, module.group_size) == (4, 64)
        np.testing.assert_array_equal(
            np.asarray(module.weight).view(np.uint8), np.asarray(packed)
        )
        scale = np.asarray(weights[src + ".weight_scale"], np.float32)
        offset = np.asarray(weights[src + ".weight_offset"], np.float32)
        # Affine operands are stored bf16 (fp16/fp32 would promote the
        # matmul to fp32); compare through that rounding.
        np.testing.assert_array_equal(
            np.asarray(module.scales.astype(mx.float32)),
            _bf16(scale.repeat(4, axis=1)),
        )
        np.testing.assert_array_equal(
            np.asarray(module.biases.astype(mx.float32)),
            _bf16((offset * scale).repeat(4, axis=1)),
        )

    # Use the same Q4 policy in both runs. Uncached attention reads unrounded K/V.
    prompt = mx.array([1, 2, 3, 4, 5, 6, 7])
    reference = model(prompt[None], cache=make_prompt_cache(model))[0, -1]
    cache = make_prompt_cache(model)
    generated = list(generate_step(prompt, model, max_tokens=2, prefill_step_size=2, prompt_cache=cache))
    assert len(generated) == 2
    assert generated[0][0] == mx.argmax(reference).item()
    assert np.isfinite(np.asarray(generated[1][1].astype(mx.float32))).all()
    for local in cache[:3]:
        assert local.keys.dtype == local.values.dtype == mx.bfloat16
        assert local.size() == 3
    global_cache = cache[3]
    assert global_cache.size() == cache[0].offset > len(prompt)
    assert global_cache.keys[0].shape == (1, 2, global_cache.size(), 32)
    assert global_cache.values[0].dtype == global_cache.keys[0].dtype == mx.uint8


@pytest.mark.parametrize("problem", ["missing", "shape", "dtype", "mixed"])
def test_bad_packed_head_is_rejected(packed_checkpoint, problem):
    config, weights = packed_checkpoint
    if problem == "missing":
        del weights["lm_head.weight_offset"]
    elif problem == "shape":
        weights["lm_head.weight_scale"] = mx.ones((48, 2), mx.float16)
    elif problem == "dtype":
        weights["lm_head.weight_packed"] = weights["lm_head.weight_packed"].astype(mx.int32)
    else:
        weights["lm_head.weight"] = mx.zeros((48, 256))
    with pytest.raises(ValueError, match="lm_head"):
        build_fractional_q4_model(ModelArgs.from_dict(config), weights)


def test_vision_affine_dequantize_matches_spec_formula():
    n, k = 3, 128
    packed, scales, mins, expected = _make_vision_module(n, k, seed=21)
    got = np.asarray(
        vision_affine_q4_dequantize(
            _mx(packed), _mx(scales, "float16"), _mx(mins, "float16")
        ).astype(mx.float32)
    )
    assert got.shape == (n, k)
    # Bit for bit: q * scale + weight_min reproduces the stored grid exactly.
    got_bf16 = np.asarray(mx.array(got).astype(mx.bfloat16).astype(mx.float32))
    assert np.array_equal(got_bf16, expected)


def test_vision_affine_mlx_state_is_bit_exact():
    n, k = 2, 128
    packed, scales, mins, expected = _make_vision_module(n, k, seed=23)
    words, mx_scales, mx_biases = vision_affine_q4_to_mlx_state(
        _mx(packed), _mx(scales, "float16"), _mx(mins, "float16")
    )
    # gs=32 already equals MLX's group size: nothing is replicated, the codes
    # stay verbatim, and the affine bias is weight_min in value space.
    assert np.array_equal(np.asarray(words).view(np.uint8), packed)
    # Scales/biases land in bf16 (Workbook #186: fp16/fp32 affine operands
    # promote the matmul to fp32).
    assert mx_scales.dtype == mx.bfloat16 and mx_biases.dtype == mx.bfloat16
    assert np.array_equal(
        np.asarray(mx_scales.astype(mx.float32)),
        _bf16(scales.astype(np.float32)),
    )
    assert np.array_equal(
        np.asarray(mx_biases.astype(mx.float32)),
        _bf16(mins.astype(np.float32)),
    )
    deq = mx.dequantize(words, mx_scales, mx_biases, group_size=32, bits=4)
    # Re-derive through the stored bf16 operands: the dequant grid follows
    # the bf16 scales/biases, not the fp16 checkpoint values.
    codes = _unpack_codes(_mx(packed))
    n, k = codes.shape
    manual = (
        codes.reshape(n, k // 32, 32).astype(mx.float32)
        * mx_scales.astype(mx.float32)[..., None]
        + mx_biases.astype(mx.float32)[..., None]
    ).reshape(n, k)
    got_bf16 = np.asarray(deq.astype(mx.bfloat16).astype(mx.float32))
    want_bf16 = np.asarray(manual.astype(mx.bfloat16).astype(mx.float32))
    assert np.array_equal(got_bf16, want_bf16)


@pytest.mark.parametrize(
    "problem", ["packed_dtype", "scale_dtype", "min_dtype", "scale_shape", "width"]
)
def test_vision_affine_state_rejects_bad_tensors(problem):
    n, k = 2, 128
    packed, scales, mins, _ = _make_vision_module(n, k, seed=29)
    p, s, m = _mx(packed), _mx(scales, "float16"), _mx(mins, "float16")
    if problem == "packed_dtype":
        p = mx.array(packed, dtype=mx.float16)
    elif problem == "scale_dtype":
        s = mx.array(scales.astype(np.float32))
    elif problem == "min_dtype":
        m = mx.array(mins.astype(np.float32))
    elif problem == "scale_shape":
        s = mx.array(scales[:, :1], dtype=mx.float16)
    else:
        p = mx.array(packed[:, :8], dtype=mx.uint8)  # K=16: not a gs=32 multiple
    with pytest.raises(ValueError):
        vision_affine_q4_to_mlx_state(p, s, m)


# ---------------------------------------------------------------------------
# Vision tower: per-axis (h, w) handling for non-square image grids.
# ---------------------------------------------------------------------------


def test_vision_position_ids_keep_h_and_w_axes_separate():
    from mlx_omarchy_muse.muse_glimmer import _vision_position_ids

    # grid (t=1, h=2, w=3): raster patch order, reference convention
    # flip(-1) + 1 -> columns are (w, h).
    pos = np.asarray(_vision_position_ids(mx.array([[1, 2, 3]])))
    # patch (row 0, col 0) -> (w=1, h=1); patch (row 1, col 2) -> (w=3, h=2)
    expected = np.array(
        [
            [1, 1],
            [2, 1],
            [3, 1],
            [1, 2],
            [2, 2],
            [3, 2],
        ]
    )
    assert np.array_equal(pos, expected)


def test_vision_interp_indices_non_square_grid():
    from mlx_omarchy_muse.muse_glimmer import _vision_interp_indices_weights

    # 2x3 patch grid onto a 4x4 pos table (pos_emb_height=pos_emb_width=4):
    # h axis and w axis must resample independently — collapsing them to one
    # 'side' is exactly the non-square bug Workbook #186 calls out.
    idx, w = _vision_interp_indices_weights(mx.array([[1, 2, 3]]), 4, 4, True)
    idx = np.asarray(idx)
    w = np.asarray(w, np.float32)
    assert idx.shape == (6, 4) and w.shape == (6, 4)
    # Weights must sum to 1 per patch (interior taps; zeros padding only at
    # borders — a 2x3 grid on a 4x4 table still touches the border).
    assert np.allclose(w.sum(axis=1), 1.0, atol=1e-6)
    # Row 0 patches share h-taps; column index differs -> different flat
    # table indices. With use_ij the h tap strides pos_emb_width=4.
    # Patch (h=0,w=0): src_h = 0.5*4/2-0.5 = 0.5 -> taps {0,1}; src_w same.
    # indices = h_tap*4 + w_tap in {0,1}x{0,1} -> subset of {0,1,4,5}.
    assert set(idx[0].tolist()) <= {0, 1, 4, 5}
    # Patch (h=1,w=2): src_h = 1.5*4/2-0.5 = 2.5 -> taps {2,3};
    # src_w = 2.5*4/3-0.5 = 2.833 -> taps {2,3} -> indices {10,11,14,15}.
    assert set(idx[5].tolist()) <= {10, 11, 14, 15}
    # A swapped (w,h) interpretation would put patch 5 on different taps.
    idx_ji, _ = _vision_interp_indices_weights(mx.array([[1, 2, 3]]), 4, 4, False)
    assert not np.array_equal(np.asarray(idx_ji), idx)


def test_vision_window_index_is_a_valid_permutation():
    from mlx_omarchy_muse.muse_glimmer import _vision_window_index

    # Non-square grid forces window padding on one axis only.
    index, cu = _vision_window_index(mx.array([[1, 4, 6]]), window_size=8, patch_size=2)
    index = np.asarray(index)
    cu = np.asarray(cu)
    total = 4 * 6
    assert sorted(index.tolist()) == list(range(total))
    assert cu[0] == 0 and cu[-1] == total
    assert np.all(np.diff(cu) >= 0)


def test_vision_pixel_shuffle_groups_merge_blocks():
    from mlx_omarchy_muse.muse_glimmer import _vision_pixel_shuffle_index

    # 4x4 grid, merge=2 -> 4 output rows per 2x2 block, block-major order.
    idx = np.asarray(_vision_pixel_shuffle_index(mx.array([[1, 4, 4]]), 2))
    # First block covers patches (0,0),(0,1),(1,0),(1,1) -> ids 0,1,4,5
    assert idx[:4].tolist() == [0, 1, 4, 5]
    # Second block (cols 2,3): ids 2,3,6,7
    assert idx[4:8].tolist() == [2, 3, 6, 7]


def test_tiny_vision_tower_forward_non_square():
    from mlx_omarchy_muse.muse_glimmer import MuseGlimmerVisionTower, VisionArgs

    vargs = VisionArgs(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        patch_size=2,
        patch_temporal=1,
        merge_size=2,
        pos_emb_height=4,
        pos_emb_width=4,
        layer_types=["window_attention", "full_attention"],
    )
    tower = MuseGlimmerVisionTower(vargs)
    tower.eval()
    # h=4 w=6 is non-square; window padding engages on the w axis.
    grid = mx.array([[1, 4, 6]])
    pixel = mx.random.normal((24, 12))
    out = tower(pixel, grid)
    mx.eval(out)
    assert out.shape == (6, 32 * 4)
    assert np.isfinite(np.asarray(out.astype(mx.float32))).all()


def test_prepare_vision_swaps_int4_and_dequantizes_int8():
    from mlx_omarchy_muse.muse_glimmer import (
        Model,
        ModelArgs,
        VisionArgs,
        _prepare_vision,
        vision_int8_symmetric_dequantize,
    )
    from mlx.nn.layers.quantized import QuantizedLinear

    args = ModelArgs(
        model_type="muse_glimmer",
        vocab_size=128,
        hidden_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=96,
        max_position_embeddings=128,
        vision_config={
            "hidden_size": 64,
            "intermediate_size": 96,
            "num_hidden_layers": 1,
            "num_attention_heads": 4,
            "patch_size": 2,
            "patch_temporal": 1,
            "merge_size": 2,
            "pos_emb_height": 4,
            "pos_emb_width": 4,
            "layer_types": ["window_attention"],
        },
    )
    model = Model(args)
    state = {
        # int4_affine q_proj: packed + fp16 scale/min + bias
        "vision_tower.layers.0.attn.q_proj.weight_packed": mx.zeros((64, 32), mx.uint8),
        "vision_tower.layers.0.attn.q_proj.weight_scale": mx.ones((64, 2), mx.float16),
        "vision_tower.layers.0.attn.q_proj.weight_min": mx.zeros((64, 2), mx.float16),
        "vision_tower.layers.0.attn.q_proj.bias": mx.zeros((64,), mx.bfloat16),
        # int8_symmetric v_proj: int8 weight + fp16 gs=32 scale + bias
        "vision_tower.layers.0.attn.v_proj.weight": mx.zeros((64, 64), mx.int8),
        "vision_tower.layers.0.attn.v_proj.weight_scale": mx.ones((64, 2), mx.float16),
        "vision_tower.layers.0.attn.v_proj.bias": mx.zeros((64,), mx.bfloat16),
    }
    _prepare_vision(model, state)

    q_proj = model.vision_tower.layers[0].attn.q_proj
    assert isinstance(q_proj, QuantizedLinear)
    assert (q_proj.group_size, q_proj.bits) == (32, 4)
    assert "vision_tower.layers.0.attn.q_proj.weight_packed" not in state
    assert state["vision_tower.layers.0.attn.q_proj.weight"].dtype == mx.uint32
    assert state["vision_tower.layers.0.attn.q_proj.scales"].dtype == mx.bfloat16
    assert state["vision_tower.layers.0.attn.q_proj.biases"].dtype == mx.bfloat16

    v_weight = state["vision_tower.layers.0.attn.v_proj.weight"]
    assert v_weight.dtype == mx.bfloat16
    assert "vision_tower.layers.0.attn.v_proj.weight_scale" not in state
    # int8 zeros x scale 1 -> exact zeros in bf16.
    assert np.array_equal(np.asarray(v_weight.astype(mx.float32)), np.zeros((64, 64)))


def test_vision_layer_types_default_marks_last_layer_full():
    # HF MuseGlimmerVisionConfig: full attention when (i+1) % 4 == 0 OR the
    # layer is the last one — layer 49 of 50 must not fall back to windowed.
    from mlx_omarchy_muse.muse_glimmer import MuseGlimmerVisionTower, VisionArgs

    vargs = VisionArgs(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=6,
        num_attention_heads=4,
    )
    MuseGlimmerVisionTower(vargs)
    assert vargs.layer_types == [
        "window_attention",
        "window_attention",
        "window_attention",
        "full_attention",
        "window_attention",
        "full_attention",
    ]


def test_vision_hidden_act_is_honored_and_unknown_rejected():
    from mlx_omarchy_muse.muse_glimmer import MuseGlimmerVisionTower, VisionArgs

    def tower(act):
        return MuseGlimmerVisionTower(
            VisionArgs(
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=1,
                num_attention_heads=4,
                hidden_act=act,
            )
        )

    tower("silu")  # non-default act must construct, not be silently ignored
    with pytest.raises(ValueError, match="unsupported vision activation"):
        tower("bogus_act")


def test_merge_image_features_hard_errors_on_count_mismatch():
    args = ModelArgs(
        model_type="muse_glimmer",
        vocab_size=128,
        hidden_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=96,
        max_position_embeddings=128,
        image_token_id=5,
    )
    model = Model(args)
    embeds = mx.zeros((4, 64))
    ids = mx.array([[1, 5, 2, 5]])

    with pytest.raises(ValueError, match="no image_features"):
        model.merge_image_features(embeds, ids, [])
    with pytest.raises(ValueError, match="vision features for 2 image tokens"):
        model.merge_image_features(embeds, ids, [mx.ones((1, 64))])

    feats = [mx.ones((1, 64)), mx.full((1, 64), 2.0)]
    out = model.merge_image_features(embeds, ids, feats)
    got = np.asarray(out.astype(mx.float32))[0]
    assert got[0, 0] == 0.0 and got[1, 0] == 1.0
    assert got[2, 0] == 0.0 and got[3, 0] == 2.0

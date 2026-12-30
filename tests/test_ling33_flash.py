"""Small Ling-3.3-flash model tests; no model downloads."""

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_lm.models.bailing_moe_v3")

from mlx_lm.models.cache import ArraysCache, KVCache
from mlx_lm.models.gated_delta import compute_lower_bound_g, gated_delta_update

from omarchy_mlx.ling33 import (Model, ModelArgs, RELEASE_SCHEDULE,
                                _swiglu, layer_schedule,
                                _UnbatchableArraysCache, _UnbatchableKVCache)


def tiny_args():
    return ModelArgs.from_dict({
        "model_type": "bailing_moe_v3_vl",
        "text_config": {
            "model_type": "bailing_hybrid", "layer_group_size": [1, 0, 1],
            "vocab_size": 32, "hidden_size": 8, "intermediate_size": 12,
            "num_hidden_layers": 3, "num_attention_heads": 2, "head_dim": 4,
            "num_experts": 8, "num_experts_per_tok": 2, "n_group": 2, "topk_group": 1,
            "first_k_dense_replace": 1, "moe_intermediate_size": 8,
            "moe_shared_expert_intermediate_size": 8, "num_shared_experts": 1,
            "q_lora_rank": 4, "kv_lora_rank": 4, "qk_nope_head_dim": 2,
            "qk_rope_head_dim": 2, "qk_head_dim": 4, "v_head_dim": 2,
            "index_n_heads": 2, "index_head_dim": 4, "index_topk": 4,
            "index_compress_ratio": 2, "expert_swiglu_limit_list": [0, 10, 10],
            "share_expert_swiglu_limit_list": [0, 10, 10],
            "kda_safe_gate": True, "kda_lower_bound": -5.0,
        },
    })


def test_release_schedule_and_nested_config():
    args = ModelArgs.from_dict({"model_type": "bailing_moe_v3_vl",
                               "text_config": {"layer_group_size": list(RELEASE_SCHEDULE)}})
    assert args.num_hidden_layers == 72
    assert args.kda_safe_gate and args.kda_lower_bound == -5.0
    assert layer_schedule(args).count(1) == 63
    assert [i for i, kda in enumerate(layer_schedule(args)) if not kda] == list(range(7, 72, 8))
    assert args.index_topk == 2048 and args.index_compress_ratio == 4
    assert args.model_type == "bailing_moe_v3_vl"
    small = tiny_args()
    assert (small.hidden_size, small.vocab_size, small.layer_group_size) == (8, 32, (1, 0, 1))


def test_kda_bounded_gate_and_state_match_independent_reference():
    rng = np.random.default_rng(1225)
    q, k, v, a = (rng.normal(size=(1, 5, 2, 4)).astype(np.float32) for _ in range(4))
    a[0, 0, 0, :] = [-80, -2, 2, 80]
    b = rng.normal(size=(1, 5, 2)).astype(np.float32)
    log_a = np.log(np.array([[1.0], [2.0]], dtype=np.float32))
    bias = np.array([[0.0, -0.5, 0.25, 0.0], [-0.2, 0.1, 0.6, -0.2]], dtype=np.float32)
    h0 = rng.normal(size=(1, 2, 4, 4)).astype(np.float32)
    decay = np.exp(-5.0 / (1.0 + np.exp(-np.exp(log_a) * (a.astype(np.float64) + bias))))
    actual_decay = compute_lower_bound_g(mx.array(log_a), mx.array(a), mx.array(bias), -5.0)
    np.testing.assert_allclose(np.asarray(actual_decay), decay, atol=2e-7, rtol=2e-6)
    assert decay[0, 0, 0, 0] == pytest.approx(1.0)
    assert decay[0, 0, 0, -1] == pytest.approx(np.exp(-5.0))
    beta = 1.0 / (1.0 + np.exp(-b.astype(np.float64)))
    state = h0.astype(np.float64)
    want = []
    for t in range(q.shape[1]):
        state *= decay[:, t, :, None, :]
        predicted = np.einsum("bhvk,bhk->bhv", state, k[:, t])
        write = (v[:, t] - predicted) * beta[:, t, :, None]
        state += write[..., None] * k[:, t, :, None, :]
        want.append(np.einsum("bhvk,bhk->bhv", state, q[:, t]))
    out, got_state = gated_delta_update(
        *(mx.array(z) for z in (q, k, v, a, b, log_a, bias)),
        state=mx.array(h0), lower_bound=-5.0, use_kernel=False,
    )
    np.testing.assert_allclose(np.asarray(out), np.stack(want, axis=1), atol=2e-5, rtol=2e-5)
    np.testing.assert_allclose(np.asarray(got_state), state, atol=2e-5, rtol=2e-5)


def test_hybrid_model_full_chunked_and_decode_logits():
    mx.random.seed(2216)
    model = Model(tiny_args())
    tokens = mx.array([[3, 8, 12, 16, 3, 11, 16, 2, 8]], dtype=mx.int32)
    cache = model.make_cache()
    assert [type(c) for c in cache] == [_UnbatchableArraysCache, _UnbatchableKVCache,
                                        _UnbatchableArraysCache]
    assert [layer.is_linear for layer in model.layers] == [True, False, True]
    ref = model(tokens)
    chunks = [model(tokens[:, 0:3], cache=cache), model(tokens[:, 3:7], cache=cache)]
    for t in range(7, tokens.shape[1]):
        chunks.append(model(tokens[:, t:t + 1], cache=cache))
    got = mx.concatenate(chunks, axis=1)
    mx.eval(ref, got)
    assert ref.shape == (1, 9, 32)
    assert cache[1].offset == 9
    assert cache[0][3].shape == (1, 2, 4, 4)
    np.testing.assert_allclose(np.asarray(got), np.asarray(ref), atol=3e-4, rtol=3e-4)


def test_make_cache_hides_merge_so_server_stays_unbatched():
    """mlx_lm.server batch-wraps every request when all prompt caches expose
    merge; the made caches hide it but stay ordinary KVCache/ArraysCache
    instances otherwise."""
    model = Model(tiny_args())
    cache = model.make_cache()
    assert not all(hasattr(c, "merge") for c in cache)
    assert [type(c) for c in cache] == [_UnbatchableArraysCache, _UnbatchableKVCache,
                                       _UnbatchableArraysCache]
    # save_prompt_cache serializes type(c).__name__; the pinned names are the
    # wire names load_prompt_cache resolves back to the plain classes.
    assert [type(c).__name__ for c in cache] == ["ArraysCache", "KVCache", "ArraysCache"]
    assert cache[1].offset == 0
    state = mx.zeros((1, 2, 4, 4))
    cache[0][0] = state
    assert cache[0][0] is state


def test_prompt_cache_deepcopy_both_copies_decode():
    """The server deepcopies a stored cache on every cache-hit turn; both
    copies must keep working and stay merge-hidden."""
    import copy

    model = Model(tiny_args())
    cache = model.make_cache()
    tokens = mx.array([[3, 8, 12, 16]], dtype=mx.int32)
    model(tokens, cache=cache)
    clone = copy.deepcopy(cache)
    assert type(clone[1]) is _UnbatchableKVCache and not hasattr(clone[1], "merge")
    assert clone[1] is not cache[1]
    np.testing.assert_array_equal(np.asarray(cache[0][0]), np.asarray(clone[0][0]))
    for c in (cache, clone):
        out = model(tokens[:, :2], cache=c)
        assert np.isfinite(np.asarray(out)).all()
    # copies are independent: decoding different suffixes leaves no shared state
    model(mx.array([[1, 2]], dtype=mx.int32), cache=cache)
    model(mx.array([[4, 5, 6]], dtype=mx.int32), cache=clone)
    assert np.isfinite(np.asarray(model(tokens[:, :1], cache=cache))).all()
    assert np.isfinite(np.asarray(model(tokens[:, :1], cache=clone))).all()

def test_sanitize_text_fp8_expert_banks_and_convolution_layout():
    model = Model(tiny_args())
    # E4M3 0x38 is +1. Scaling must happen before stacking the expert bank.
    prefix = "model.layers.1.mlp.experts."
    weights = {
        f"{prefix}{i}.gate_proj.weight": mx.full((8, 8), 0x38, dtype=mx.uint8)
        for i in range(8)
    }
    weights.update({
        f"{prefix}{i}.gate_proj.weight_scale_inv": mx.full((1, 1), i + 1, dtype=mx.float32)
        for i in range(8)
    })
    conv = "model.layers.0.attention.q_conv1d.weight"
    weights[conv] = mx.zeros((8, 1, 4))
    weights["model.visual.patch_embed.proj.weight"] = mx.ones((2,))
    weights["linear_proj.weight"] = mx.ones((2,))
    cleaned = model.sanitize(weights)
    bank = cleaned["model.layers.1.mlp.switch_mlp.gate_proj.weight"]
    assert bank.shape == (8, 8, 8)
    np.testing.assert_array_equal(np.asarray(bank[:, 0, 0].astype(mx.float32)), np.arange(1, 9))
    assert cleaned[conv].shape == (8, 4, 1)
    assert not any(".experts." in name or "visual" in name or "scale_inv" in name for name in cleaned)
    assert "linear_proj.weight" not in cleaned


def test_late_swiglu_caps_activated_gate_and_both_up_directions():
    gate = mx.array([25.0, 25.0, -1.0])
    up = mx.array([30.0, -30.0, 20.0])
    np.testing.assert_allclose(np.asarray(_swiglu(up, gate, 10.0)),
                               [100.0, -100.0, -10.0 / (1.0 + np.e)], atol=1e-5)

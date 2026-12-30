"""G24: sparse shared KV, layerwise quantization and DFlash2 in one decode."""
import math

import pytest

from scripts import full_stack_abba as bench


def test_combined_decode_reuses_sparse_prefix_without_mutating_it():
    mx = pytest.importorskip('mlx.core')
    qwen3 = pytest.importorskip('mlx_lm.models.qwen3')
    mx.random.seed(42)
    model = qwen3.Model(qwen3.ModelArgs(
        model_type='qwen3', hidden_size=64, num_hidden_layers=2, intermediate_size=128,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16, rms_norm_eps=1e-6,
        vocab_size=128, max_position_embeddings=512, rope_theta=10000, tie_word_embeddings=True,
    ))
    model.set_dtype(mx.bfloat16)
    model.eval()
    prefix = list(range(32))
    a, b, quant = bench.build_arms(model, prefix)
    assert set(quant['bits']) == {4, 8}
    assert model.layers[0].mlp.up_proj.weight.dtype == mx.bfloat16
    assert b.model.layers[0].mlp.up_proj.bits == 4
    assert b.model.layers[0].self_attn.k_proj.bits == 8
    prompt = prefix + [56, 12, 20, 9]
    plain = bench.leg(a, prompt, 12)
    combined = bench.leg(b, prompt, 12)
    assert plain['drafted'] == plain['reused_kv'] == 0
    assert combined['drafted'] > 0 and 0 < combined['reused_kv'] < len(prefix)
    assert combined['tokens_sha256'] == bench.leg(b, prompt, 12)['tokens_sha256']
    for row in plain, combined:
        assert row['decode_tokens'] == 11
        assert row['ttft_s'] > 0 and row['tok_s'] == 11 / row['decode_s']
    assert math.isfinite(bench.nll(b, prompt, [8, 17]))
    with pytest.raises(ValueError, match='prefix'):
        bench.leg(b, [4] + prompt[1:], 12)


def test_sparse_kv_preserves_positions_rollback_and_shared_state():
    mx = pytest.importorskip('mlx.core')
    pytest.importorskip('mlx_lm')
    data = mx.arange(32).reshape(1, 1, 32, 1)
    state = bench.sparse_state((data, data))
    retained = state[0].reshape(-1).tolist()
    assert retained[:4] == [0, 1, 2, 3] and retained[-1] == 31 and len(retained) < 32
    for _ in range(2):
        cache = bench.PrefixKV(state, 32)
        assert cache.offset == 32
        extra = mx.array([32, 33, 34]).reshape(1, 1, 3, 1)
        keys, _ = cache.update_and_fetch(extra, extra)
        assert keys.reshape(-1).tolist() == retained + [32, 33, 34]
        cache.trim(2)
        assert cache.offset == 33
        keys, _ = cache.update_and_fetch(extra, extra)
        assert keys.reshape(-1).tolist() == retained + [32, 32, 33, 34]

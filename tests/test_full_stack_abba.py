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


def blocks(speed=2.0, delta=0.0):
    return [
        {'index': i, 'nll': {'A': 2.0, 'B': 2.0 + delta},
         'legs': [{'arm': arm, 'tok_s': (i + 1) * (speed if arm == 'B' else 1)}
                  for arm in 'ABBA']}
        for i in range(20)
    ]


def test_bootstrap_resamples_whole_prompt_blocks_and_gates_each_family():
    result = bench.summarize(blocks())
    assert result['speedup'] == {'estimate': 2, 'low': 2, 'high': 2}
    assert result['A_tok_s']['estimate'] == 10.5
    assert result['quality_p'] == 2 ** -20
    assert result['ppl_ratio']['estimate'] == 1
    assert bench.summarize(blocks()) == result
    assert result['passed']
    slow = blocks(2.1)
    slow[-1]['legs'][1]['tok_s'] = 1
    result = bench.summarize(slow)
    assert result['speedup']['estimate'] > 2 > result['speedup']['low']
    assert not result['passed']


@pytest.mark.parametrize('delta', [0.06, -0.06])
def test_quality_requires_equivalence_in_both_directions(delta):
    samples = blocks(3.0, delta)
    result = bench.summarize(samples)
    assert not result['passed'] and result['quality_p'] == 1
    for block in samples[:14]:
        block['nll']['B'] = 2.0
    result = bench.summarize(samples)
    assert result['quality_p'] == pytest.approx(0.057659149169921875)
    assert not result['passed']
    samples[14]['nll']['B'] = 2.0
    assert bench.summarize(samples)['passed']


def test_invalid_blocks_cannot_pass():
    with pytest.raises(ValueError):
        bench.summarize(blocks()[:-1])
    samples = blocks()
    samples[0]['legs'][0], samples[0]['legs'][1] = samples[0]['legs'][1], samples[0]['legs'][0]
    with pytest.raises(ValueError):
        bench.summarize(samples)
    for bad in [float('nan'), float('inf'), -1, 0]:
        samples = blocks()
        samples[0]['legs'][0]['tok_s'] = bad
        with pytest.raises(ValueError):
            bench.summarize(samples)
    samples = blocks()
    samples[0]['nll']['B'] = float('nan')
    with pytest.raises(ValueError):
        bench.summarize(samples)


def test_receipt_requires_all_three_and_keeps_negative_results(tmp_path, monkeypatch):
    import json

    assert set(bench.MODELS) == {'qwen3', 'llama', 'gemma3_text'}
    monkeypatch.setattr(bench, 'environment', lambda: {'device': 'test'})
    monkeypatch.setattr(bench, 'measure', lambda family, questions: {
        'blocks': blocks(1 if family == 'llama' else 3),
    })
    out = tmp_path / 'receipt.json'
    assert bench.run(out) != 0
    result = json.loads(out.read_text())
    assert result['passed'] is False
    assert len(result['families']) == 3
    assert not result['families']['llama']['summary']['passed']
    assert result['families']['qwen3']['summary']['passed']
    assert len(result['families']['gemma3_text']['blocks']) == 20


def test_cpu_cannot_qualify(monkeypatch):
    mx = pytest.importorskip('mlx.core')
    monkeypatch.setattr(bench, 'prepare_probe', lambda mx: {'verified': 'match'})
    monkeypatch.setattr(mx, 'default_device', lambda: mx.cpu)
    with pytest.raises(RuntimeError, match='GPU'):
        bench.environment()

"""G24: sparse shared KV, layerwise quantization and DFlash2 in one decode."""
import json
import math
from types import SimpleNamespace

import pytest

from scripts import full_stack_abba as bench


@pytest.fixture
def model():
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
    return model


class ScriptedDrafter:
    """Minimal SuffixDrafter: repeats the last committed token, shifted."""

    def __init__(self, vocab):
        self.calls = 0
        self.vocab = vocab

    def propose(self, context, k):
        self.calls += 1
        return [(context[-1] + i + 1) % self.vocab for i in range(k)]


def test_combined_decode_reuses_sparse_prefix_without_mutating_it(model):
    import mlx.core as mx

    prefix = list(range(32))
    drafter = ScriptedDrafter(128)
    a, b, quant = bench.build_arms(model, prefix)
    b.drafter = drafter
    assert set(quant['bits']) == {4, 8}
    assert model.layers[0].mlp.up_proj.weight.dtype == mx.bfloat16
    assert b.model.layers[0].mlp.up_proj.bits == 4
    assert b.model.layers[0].mlp.up_proj.scales.dtype == mx.float16
    assert b.model.model.embed_tokens.bits == 8
    assert b.model.layers[0].self_attn.k_proj.bits == 8
    assert b.model.layers[0].self_attn.q_proj.bits == 8
    assert b.model.layers[0].mlp.down_proj.bits == 8
    prompt = prefix + [56, 12, 20, 9]
    plain = bench.leg(a, prompt, 12)
    combined = bench.leg(b, prompt, 12)
    assert plain['drafted'] == plain['reused_kv'] == 0
    assert combined['drafted'] > 0 and 0 < combined['reused_kv'] < len(prefix)
    assert combined['drafted'] == sum(combined['draft_lengths'])
    assert all(bench.dflash2_suffix.DRAFT_MIN <= n <= bench.DRAFT_K
               for n in combined['draft_lengths'])
    assert drafter.calls == len(combined['draft_lengths'])
    assert combined['tokens_sha256'] == bench.leg(b, prompt, 12)['tokens_sha256']
    for row in plain, combined:
        assert row['decode_tokens'] == 11
        assert row['ttft_s'] > 0 and row['tok_s'] == 11 / row['decode_s']
    assert math.isfinite(bench.nll(b, prompt, [8, 17]))
    with pytest.raises(ValueError, match='prefix'):
        bench.leg(b, [4] + prompt[1:], 12)


def test_large_tied_readout_and_sliding_layers():
    mx = pytest.importorskip('mlx.core')
    gemma3_text = pytest.importorskip('mlx_lm.models.gemma3_text')
    mx.random.seed(42)

    target = gemma3_text.Model(gemma3_text.ModelArgs(
        model_type='gemma3_text', hidden_size=64, num_hidden_layers=2, intermediate_size=128,
        num_attention_heads=1, head_dim=64, vocab_size=2048, sliding_window_pattern=2,
    ))
    target.sanitize({})
    target.set_dtype(mx.bfloat16)
    target.eval()
    prefix = list(range(32))
    _, b, plan = bench.build_arms(target, prefix, ScriptedDrafter(2048))
    head = b.model.model.embed_tokens
    assert not hasattr(head, 'bits') and head.weight.dtype == mx.float16
    # A head-dominated model quantizes its transformer conservatively.
    assert b.model.layers[0].mlp.up_proj.bits == 8
    assert plan['head_dominated'] is True
    assert b.rows == [32, 28]
    assert bench.leg(b, prefix + [7, 8], 8)['reused_kv'] == 28


def test_measured_block_excludes_warmup_and_holds_out_continuation(model, monkeypatch):
    tokenizer = SimpleNamespace(encode=lambda s, **kw: list(range(16)) if kw else list(range(32)))
    monkeypatch.setattr(bench, 'load_checkpoint', lambda family: (model, tokenizer))
    result = bench.measure('qwen3', [{'index': 0, 'q': 'test'}], ['train'])
    block, = result['blocks']
    assert block['held_out_tokens'] == 8
    assert block['prompt_sha256'] == bench.digest(list(range(32)) + list(range(8)))
    assert [leg['arm'] for leg in block['legs']] == list('ABBA')
    assert all(leg['decode_tokens'] == 31 for leg in block['legs'])
    assert all(math.isfinite(block['nll'][key]) for key in 'AB')


def test_sparse_kv_preserves_positions_rollback_and_shared_state():
    mx = pytest.importorskip('mlx.core')
    pytest.importorskip('mlx_lm')
    data = mx.arange(32).reshape(1, 1, 32, 1)
    state = bench.sparse_state((data, data))
    retained = state[0].reshape(-1).tolist()
    assert isinstance(retained, list)
    assert retained == list(range(8)) + list(range(12, 32))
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
        for i in range(bench.CASES)
    ]


def test_bootstrap_resamples_whole_prompt_blocks_and_gates_each_family():
    result = bench.summarize(blocks())
    assert result['speedup'] == {'estimate': 2, 'low': 2, 'high': 2}
    assert result['A_tok_s'] == pytest.approx(
        {'estimate': 15.5, 'low': 12.433333333333334, 'high': 18.566666666666666})
    assert result['quality_p'] == 2 ** -bench.CASES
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
    for block in samples[:19]:
        block['nll']['B'] = 2.0
    result = bench.summarize(samples)
    assert result['quality_p'] == pytest.approx(0.10024421103298664)
    assert not result['passed']
    samples[19]['nll']['B'] = 2.0
    assert bench.summarize(samples)['passed']


def test_quality_interval_and_exact_margin_ties():
    samples = blocks()
    for i, block in enumerate(samples):
        block['nll']['B'] += i / 1000
    assert bench.summarize(samples)['ppl_ratio'] == pytest.approx({
        'estimate': 1.0146056349513985, 'low': 1.0095452682358566, 'high': 1.0196913668606584,
    })
    for side in 'AB':
        for block in samples:
            block['nll'] = {'A': 0.0, 'B': 0.0}
            block['nll'][side] = math.log(1.05)
        assert bench.summarize(samples)['quality_p'] == 1


def test_significance_threshold_is_strict(monkeypatch):
    monkeypatch.setattr(bench, 'sign_tail', lambda successes: 0.05)
    assert not bench.summarize(blocks())['passed']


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


def test_receipt_records_all_three_and_keeps_negative_results(tmp_path, monkeypatch):
    assert set(bench.MODELS) == {'qwen3', 'llama', 'gemma3_text'}
    monkeypatch.setattr(bench, 'environment', lambda: {'device': 'test'})
    monkeypatch.setattr(bench, 'training_questions', lambda: ['train'])
    monkeypatch.setattr(bench, 'measure', lambda family, questions, train: {
        'blocks': blocks(1 if family == 'llama' else 3),
    })
    out = tmp_path / 'receipt.json'
    # A completed measurement exits 0; the receipt carries the verdict.
    assert bench.run(out) == 0
    result = json.loads(out.read_text())
    assert result['passed'] is False
    assert len(result['families']) == 3
    assert not result['families']['llama']['summary']['passed']
    assert result['families']['qwen3']['summary']['passed']
    assert len(result['families']['gemma3_text']['blocks']) == bench.CASES


class StubArm:
    """One arm of a stubbed model pair: a decode rate and a held-out loss, no weights."""

    def __init__(self, tok_s, nll, speculative):
        self.tok_s, self.nll, self.rows = tok_s, nll, [4]
        self.states = [0] if speculative else []  # leg() names arm B by this
        self.calls = 0


def stub_pair(monkeypatch, drift=()):
    """Stand a stubbed model pair behind measure(): the real warmup, A,B,B,A loop,
    held-out losses and blocks run on it, with no mlx. ``drift`` names the
    families whose arm B drifts past the BF16-parity perplexity margin. The
    rate creeps per call so the bootstrap CI has something to resample."""
    tokenizer = SimpleNamespace(encode=lambda text, **kw: list(range(4 if not kw else 12)))
    margin = math.log(bench.PPL_MARGIN) + 0.01
    monkeypatch.setattr(bench, 'load_checkpoint', lambda family: (family, tokenizer))
    monkeypatch.setattr(bench, 'build_arms', lambda family, prefix, drafter: (
        StubArm(10.0, 2.0, False),
        StubArm(20.0, 2.0 + (margin if family in drift else 0.0), True),
        {'stub': True}))

    def leg(arm, prompt, tokens):
        arm.calls += 1
        return {'arm': 'B' if arm.states else 'A', 'tok_s': arm.tok_s * (1 + 0.01 * arm.calls)}

    monkeypatch.setattr(bench, 'leg', leg)
    monkeypatch.setattr(bench, 'nll', lambda arm, prompt, held_out: arm.nll)
    monkeypatch.setattr(bench, 'environment', lambda: {'device': 'test'})
    monkeypatch.setattr(bench, 'training_questions', lambda: ['train'])


def test_stubbed_pair_runs_matched_abba_with_delta_ci_and_fails_on_ppl_drift(tmp_path, monkeypatch):
    out = tmp_path / 'receipt.json'
    stub_pair(monkeypatch)
    assert bench.run(out) == 0
    report = json.loads(out.read_text())
    for result in report['families'].values():
        rows = [(leg['arm'], leg['tok_s']) for block in result['blocks'] for leg in block['legs']]
        assert [arm for arm, _ in rows] == list('ABBA') * bench.CASES
        a = [tps for arm, tps in rows if arm == 'A']
        b = [tps for arm, tps in rows if arm == 'B']
        delta = result['summary']['tok_s_delta']
        assert delta['estimate'] == pytest.approx(sum(b) / len(b) - sum(a) / len(a))
        assert delta['low'] < delta['estimate'] < delta['high']
        assert result['summary']['quality_passed'] is True

    # One family past the margin fails the run, and the receipt is still written.
    stub_pair(monkeypatch, drift=('llama',))
    assert bench.run(out) == 1
    report = json.loads(out.read_text())
    llama = report['families']['llama']['summary']
    assert llama['ppl_ratio']['estimate'] > bench.PPL_MARGIN
    assert llama['quality_passed'] is False
    assert report['families']['qwen3']['summary']['quality_passed'] is True
    assert report['passed'] is False


def test_training_cannot_include_test_questions(tmp_path, monkeypatch):
    monkeypatch.setattr(bench, 'environment', dict)
    first = json.loads(bench.QUESTIONS.read_text().splitlines()[0])
    monkeypatch.setattr(bench, 'training_questions', lambda: [first['q']])
    with pytest.raises(ValueError, match='overlap'):
        bench.run(tmp_path / 'invalid.json')


def test_cpu_cannot_qualify(monkeypatch):
    mx = pytest.importorskip('mlx.core')
    monkeypatch.setattr(bench, 'prepare_probe', lambda mx: {'verified': 'match'})
    monkeypatch.setattr(mx, 'default_device', lambda: mx.cpu)
    with pytest.raises(RuntimeError, match='GPU'):
        bench.environment()

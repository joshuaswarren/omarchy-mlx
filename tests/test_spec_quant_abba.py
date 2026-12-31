"""G24: BF16 plain decode against the combined speculative + layerwise-quantized
path, in matched ABBA legs (scripts/spec_quant_abba.py)."""

import subprocess
import sys
from types import SimpleNamespace

import pytest

from tests.test_apply_mlxlm_series import REPO, _patched_mlx_lm, _run_patched

SCRIPT = REPO / 'scripts' / 'spec_quant_abba.py'


def test_self_test_needs_no_gpu_or_model():
    result = subprocess.run(
        [sys.executable, str(SCRIPT), '--self-test'],
        capture_output=True, text=True, timeout=120, check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert 'self-test: OK' in result.stdout


def test_decode_clock_excludes_first_token_and_includes_stream_drain(monkeypatch):
    from scripts import spec_quant_abba as bench

    clock = SimpleNamespace(now=0.0)
    monkeypatch.setattr(bench.time, 'perf_counter', lambda: clock.now)

    def rows():
        clock.now += 20  # prompt and first token
        yield SimpleNamespace(token=1, from_draft=False)
        for token in (2, 3, 4):
            clock.now += 1
            yield SimpleNamespace(token=token, from_draft=token == 2)

    def drain():
        clock.now += 1

    leg, tokens = bench.time_decode(rows(), 4, drain)
    assert tokens == [1, 2, 3, 4]
    assert leg['ttft_s'] == 20
    assert leg['decode_tokens'] == 3 and leg['decode_s'] == 4
    assert leg['tok_s'] == 0.75 and leg['tokens_from_draft'] == 1


def test_short_decode_cannot_produce_a_rate():
    from scripts.spec_quant_abba import time_decode

    with pytest.raises(ValueError, match='incomplete decode'):
        time_decode(iter([object()]), 4, lambda: None)


@pytest.mark.parametrize('version', ['0.31.3', '0.32.0'])
def test_combined_abba_writes_matched_legs_cis_and_parity(tmp_path, monkeypatch, version):
    """The random-target smoke: the mixed quantized + speculative path is wired.

    Arm B quantizes through the production binder (prepare_mixed) with one
    STQ-4 expert bank (CPU inverse shim standing in for the Vulkan op) and
    decodes through the DFlash2 suffix loop. A random target gives the
    drafter nothing to learn, so this case pins wiring and parity, not
    speculative headroom.
    """
    monkeypatch.setenv('MLX_OMARCHY_DFLASH2_KERNELS', '0')
    monkeypatch.setenv('MLX_TEST_UPSTREAM_CPU', '1')
    monkeypatch.setenv('HF_HUB_OFFLINE', '1')
    site = _patched_mlx_lm(tmp_path, version)
    out = tmp_path / 'g24' / 'result.json'
    _run_patched(f'''
import json, sys
from pathlib import Path
sys.path[:0] = [str(Path(sys.argv[1]).parent), {str(REPO)!r}]
from scripts import spec_quant_abba
sys.argv = ['spec_quant_abba', '--cycles', '1', '--tokens', '6',
            '--bootstrap', '200', '--out', {str(out)!r}]
assert spec_quant_abba.main() == 0
r = json.load(open({str(out)!r}))
assert r['schema'] == 'spec-quant-abba/3', r['schema']
assert r['environment']['provenance']['verified'] == 'match'
assert [leg['arm'] for leg in r['legs']] == ['A', 'B', 'B', 'A'], r['legs']
assert all(leg['tok_s'] > 0 and leg['tokens'] == 6 for leg in r['legs']), r['legs']
for leg in r['legs']:
    assert leg['ttft_s'] > 0 and leg['decode_tokens'] == 5, leg
    assert leg['tok_s'] == 5 / leg['decode_s'], leg
    if leg['arm'] == 'A':
        assert leg['suffix_calls'] == leg['neural_calls'] == 0, leg
    else:
        assert leg['suffix_calls'] > 0, leg
for arm in 'AB':
    ci = r['summary'][arm]['mean_tps_bootstrap']
    assert ci['low'] <= ci['mean'] <= ci['high'], (arm, ci)
ratio = r['summary']['ratio_b_over_a_bootstrap']
assert ratio['low'] <= ratio['mean'] <= ratio['high'], ratio
parity = r['parity']
assert 0 <= parity['teacher_forced_top1_agreement'] <= 1, parity
assert 0 <= parity['teacher_forced_top1_agreement_ceiling'] <= 1, parity
assert 0 <= parity['logit_cosine_mean'] <= 1, parity
assert 0 <= parity['prefix_match_tokens'] <= 6, parity
assert sorted(r['config']['layerwise']['bits']) == [4, 8], r['config']
assert r['config']['layerwise']['lm_head_bits'] == 8
stq = r['config']['mixed']['stq']
assert stq['mode'] == 'pair1-w16-v1' and stq['path'].endswith('down_proj'), stq
assert stq['path'] in r['config']['layerwise']['stq_modules'], r['config']
assert r['config']['mixed']['cpu_stq_inverse'] is True, r['config']
assert r['config']['rule_target']['enabled'] is False, r['config']
assert r['config']['target']['weight_dtype'].endswith('float32')
assert r['valid_for_comparison'] is False  # upstream CPU smoke, not GPU timing
''', site)


@pytest.mark.parametrize('version', ['0.31.3', '0.32.0'])
def test_rule_target_stays_exact_and_drafts_most_tokens(tmp_path, monkeypatch, version):
    """The ascending-cycle target: argmax-exact under mixed quantization.

    The drafter is fitted on the transition table MEASURED from the dense
    target, so every B leg must verify accepted drafts plus a bonus per
    round and stay token-exact with the BF16 arm, and a quantized arm that
    moved any transition would fail parity. Divergence is a defect, not a
    measurement: the harness refuses to emit numbers.
    """
    monkeypatch.setenv('MLX_OMARCHY_DFLASH2_KERNELS', '0')
    monkeypatch.setenv('MLX_TEST_UPSTREAM_CPU', '1')
    monkeypatch.setenv('HF_HUB_OFFLINE', '1')
    site = _patched_mlx_lm(tmp_path, version)
    out = tmp_path / 'g24' / 'result.json'
    _run_patched(f'''
import json, sys
from pathlib import Path
sys.path[:0] = [str(Path(sys.argv[1]).parent), {str(REPO)!r}]
from scripts import spec_quant_abba
sys.argv = ['spec_quant_abba', '--cycles', '1', '--tokens', '6', '--rule-target',
            '--bootstrap', '200', '--out', {str(out)!r}]
assert spec_quant_abba.main() == 0
r = json.load(open({str(out)!r}))
assert r['schema'] == 'spec-quant-abba/3', r['schema']
assert r['config']['rule_target'] == {{
    'enabled': True, 'construction': 'next = (prev + 1) mod vocab_size',
    'drafter_fit': 'fit_rule over the transition table measured from the dense target',
}}, r['config']['rule_target']
for leg in r['legs']:
    if leg['arm'] == 'B':
        assert leg['suffix_calls'] > 0, leg
        assert leg['tokens_from_draft'] >= 3, leg
parity = r['parity']
assert parity['exact_match'] is True, parity
assert parity['prefix_match_tokens'] == 6, parity
assert parity['teacher_forced_top1_agreement'] == 1.0, parity
assert parity['teacher_forced_top1_agreement_ceiling'] == 1.0, parity
stq = r['config']['mixed']['stq']
assert stq['mode'] == 'pair1-w16-v1' and stq['path'].endswith('down_proj'), stq
assert 0 < r['speculative_acceptance_rate_b'] <= 1, r['speculative_acceptance_rate_b']
assert r['valid_for_comparison'] is False  # upstream CPU smoke, not GPU timing
''', site)

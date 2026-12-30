"""G24: BF16 plain decode against the combined speculative + layerwise-quantized
path, in matched ABBA legs (scripts/spec_quant_abba.py)."""

import subprocess
import sys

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


@pytest.mark.parametrize('version', ['0.31.3', '0.32.0'])
def test_combined_abba_writes_matched_legs_cis_and_parity(tmp_path, monkeypatch, version):
    monkeypatch.setenv('MLX_OMARCHY_DFLASH2_KERNELS', '0')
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
assert r['schema'] == 'spec-quant-abba/1', r['schema']
assert [leg['arm'] for leg in r['legs']] == ['A', 'B', 'B', 'A'], r['legs']
assert all(leg['tok_s'] > 0 and leg['tokens'] == 6 for leg in r['legs']), r['legs']
assert all(leg['draft_calls'] == 0 for leg in r['legs'] if leg['arm'] == 'A')
assert all(leg['draft_calls'] > 0 for leg in r['legs'] if leg['arm'] == 'B')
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
assert r['valid_for_comparison'] is True
''', site)

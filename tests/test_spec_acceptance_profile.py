# SPDX-License-Identifier: MIT
"""G24 per-step acceptance and quantization divergence (scripts/spec_acceptance_profile.py)."""

import subprocess
import sys

import pytest

from tests.test_apply_mlxlm_series import REPO, _patched_mlx_lm, _run_patched

SCRIPT = REPO / 'scripts' / 'spec_acceptance_profile.py'


def test_self_test_needs_no_gpu_or_model():
    result = subprocess.run(
        [sys.executable, str(SCRIPT), '--self-test'],
        capture_output=True, text=True, timeout=120, check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert 'self-test: OK' in result.stdout


def test_rounds_pair_against_the_proposals_that_produced_them():
    """One verify round per proposal, never a rate divided out of a total."""
    from scripts.spec_acceptance_profile import pair_rounds

    rounds, truncated = pair_rounds([False, True, True, False, True, False], [3, 3])
    assert rounds == [{'accepted': 2, 'drafted': 3}, {'accepted': 1, 'drafted': 3}]
    assert not truncated

    for flags, proposals in (
        ([False, True, False], []),
        ([False, False], [3, 3]),
        ([False, True, True, True, False], [1]),
    ):
        with pytest.raises(ValueError):
            pair_rounds(flags, proposals)


def test_acceptance_reports_each_draft_position():
    from scripts.spec_acceptance_profile import acceptance

    score = acceptance([{'accepted': 3, 'drafted': 3}, {'accepted': 1, 'drafted': 3}])
    assert score['rounds'] == 2 and score['drafted'] == 6 and score['accepted'] == 4
    assert score['overall_rate'] == pytest.approx(4 / 6)
    assert [p['rate'] for p in score['by_position']] == [1.0, 0.5, 0.5]


def test_divergence_counts_tokens_not_positions_before_the_first_difference():
    from scripts.spec_acceptance_profile import divergence

    got = divergence([1, 2, 3, 4], [1, 5, 3, 6])
    assert got['differing'] == 2 and got['fraction'] == 0.5
    assert got['first_differing_index'] == 1
    with pytest.raises(ValueError):
        divergence([1, 2], [1])


@pytest.mark.parametrize('version', ['0.32.0'])
def test_profile_separates_the_speculative_path_from_quantization(tmp_path, monkeypatch, version):
    """The rule target: the BF16 speculative arm is token-exact, so divergence is quantization.

    Only when arm S (same BF16 weights through DFlash2) reproduces arm A
    exactly can a difference in arm Q be attributed to the mixed weights
    instead of the draft/verify loop.
    """
    monkeypatch.setenv('MLX_OMARCHY_DFLASH2_KERNELS', '0')
    monkeypatch.setenv('MLX_TEST_UPSTREAM_CPU', '1')
    monkeypatch.setenv('HF_HUB_OFFLINE', '1')
    site = _patched_mlx_lm(tmp_path, version)
    out = tmp_path / 'g24' / 'profile.json'
    _run_patched(f'''
import json, sys
from pathlib import Path
sys.path[:0] = [str(Path(sys.argv[1]).parent), {str(REPO)!r}]
from scripts import spec_acceptance_profile
sys.argv = ['spec_acceptance_profile', '--prompt-tokens', '8', '--steps', '12',
            '--divergence-ceiling', '0.1',
            '--rule-target', '--out', {str(out)!r}]
assert spec_acceptance_profile.main() == 0
r = json.load(open({str(out)!r}))
assert r['schema'] == 'spec-acceptance-profile/1', r['schema']
assert r['config']['prompt_tokens'] == 8 and r['config']['max_tokens'] == 12
assert r['config']['ceiling_resolution'] < r['config']['divergence_ceiling']
stq = r['config']['mixed']['stq']
assert stq['mode'] == 'pair1-w16-v1' and stq['path'].endswith('down_proj'), stq
assert r['config']['prompt_copy'] is False and r['config']['gate'] is False
arms = r['arms']
# The BF16 speculative arm runs the same weights through a different loop.
# Any differing token is a defect in that loop, not a precision difference.
assert arms['S']['divergence_vs_a']['differing'] == 0, arms['S']['divergence_vs_a']
assert arms['Q']['divergence_vs_a']['differing'] == 0, arms['Q']['divergence_vs_a']
for arm in ('S', 'Q'):
    score = arms[arm]['acceptance']
    assert score['rounds'] >= 1 and score['drafted'] > 0, score
    assert score['accepted'] <= score['drafted'], score
    assert all(0.0 <= p['rate'] <= 1.0 for p in score['by_position']), score
    assert score['tokens_per_round'] >= 1.0, score
assert r['pass'] == {{'speculative_path_is_token_exact': True,
                      'quantization_divergence_under_ceiling': True}}, r['pass']
assert r['valid_for_comparison'] is False  # upstream CPU smoke, never a device number
''', site)

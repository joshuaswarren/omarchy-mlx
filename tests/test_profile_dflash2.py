# SPDX-License-Identifier: MIT
"""G24 receipt and gate contracts, independent of a device and model weights."""

import hashlib
import json

import pytest

from scripts import profile_dflash2 as profile


def test_prompt_is_fixed_token_ids_not_text_or_output():
    assert len(profile.PROMPT) == 2048
    assert hashlib.sha256(bytes(profile.PROMPT)).hexdigest() == (
        "cb9ce6fd8e88e7772e55da4384c9ff0bb47ca59d058c3ab0af1dd1ee5945405f"
    )


def test_variable_widths_copy_rejection_bonus_and_final_accepted_tail():
    trace = profile.acceptance(
        [("dflash2", 4), ("prompt_copy", 2), ("dflash2", 1)],
        [False, True, True, False, False, True],
    )
    assert [s["output_start"] for s in trace["steps"]] == [1, 4, 5]
    assert [s["rate"] for s in trace["steps"]] == [0.5, 0, 1]
    assert trace["overall"] == {"proposed": 7, "accepted": 3, "rate": 3 / 7}
    assert trace["dflash2"] == {"proposed": 5, "accepted": 3, "rate": 3 / 5}
    assert trace["prompt_copy"]["rate"] == 0


@pytest.mark.parametrize(("proposals", "flags"), [
    ([], [False]),
    ([("prompt_copy", 1)], [False, True]),
    ([("dflash2", 1)], [True, False]),
    ([("dflash2", 1)], [False, True, True]),
    ([("dflash2", 2)], [False, True]),
    ([("dflash2", 1)], [False, False, False]),
])
def test_missing_neural_path_or_inconsistent_trace_is_not_a_measurement(proposals, flags):
    with pytest.raises(ValueError):
        profile.acceptance(proposals, flags)


def test_divergence_is_positionwise_not_prefix_length():
    assert profile.divergence([2, 4, 6, 8], [1, 4, 7, 8]) == {
        "tokens": 4, "different": 2, "fraction": 0.5, "first_difference": 0,
    }
    with pytest.raises(ValueError):
        profile.divergence([1, 2], [1])
    with pytest.raises(ValueError):
        profile.divergence([], [])


@pytest.mark.parametrize(("count", "different", "passed"), [
    (1000, 1, False), (1001, 1, True), (2048, 2, True), (2048, 3, False),
])
def test_strict_gate_counts_only_generated_ids_and_publishes_failures(count, different, passed, capsys):
    bf16 = [1] * count
    quant = [2] * different + bf16[different:]
    report = profile.grade(bf16, bf16, quant, quant)
    assert report["passed"] is passed
    assert profile.emit(report) == (0 if passed else 1)
    output = capsys.readouterr()
    assert json.loads(output.out)["divergence"]["combined_vs_bf16"]["fraction"] == different / count
    if not passed:
        assert "divergence_below_0.1_percent" in output.err


def test_speculative_error_is_not_attributed_to_quantization():
    bf16 = [1] * 2048
    changed = [2, *bf16[1:]]
    report = profile.grade(bf16, bf16, bf16, changed)
    assert report["gates"]["divergence_below_0.1_percent"]
    assert not report["gates"]["quant_spec_exact"]
    assert not report["passed"]
    assert not profile.grade(bf16, changed, bf16, bf16)["passed"]

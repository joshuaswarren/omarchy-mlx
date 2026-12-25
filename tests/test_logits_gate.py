"""tools/logits_gate.py: --compare refuses receipts that do not cover the
same prompt set.

The gate contract is "0 flips on the corpus". zip() truncates to the
shorter side, so a receipt with fewer prompt records, a different prompt,
or fewer steps used to compare partially and still report
flipped_prompts: 0 — a pass on evidence the run never produced.
"""
import importlib.util
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location(
    "logits_gate", REPO / "tools" / "logits_gate.py")
lg = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lg)


def _record(idx, prompt_len, toks, logits=None):
    logits = logits or [1.0] * len(toks)
    return {"prompt_idx": idx, "prompt_len": prompt_len,
            "steps": [{"tok": t, "logit": l} for t, l in zip(toks, logits)]}


def test_compare_refuses_fewer_prompt_records():
    mine = [_record(0, 5, [1, 2]), _record(1, 4, [3, 4])]
    with pytest.raises(ValueError, match="prompt records"):
        lg.compare_receipts(mine, mine[:1])


def test_compare_refuses_different_prompt():
    mine = [_record(0, 5, [1, 2])]
    other = [_record(0, 9, [1, 2])]
    with pytest.raises(ValueError, match="prompt_len"):
        lg.compare_receipts(mine, other)


def test_compare_refuses_fewer_steps():
    mine = [_record(0, 5, [1, 2, 3])]
    other = [_record(0, 5, [1, 2])]
    with pytest.raises(ValueError, match="steps"):
        lg.compare_receipts(mine, other)


def test_compare_matched_prefix_counts_first_flip():
    # flip at step 1; only the step-0 prefix delta counts
    mine = [_record(0, 3, [1, 5, 9], logits=[2.0, 1.0, 0.5])]
    other = [_record(0, 3, [1, 7, 9], logits=[2.05, 1.2, 0.5])]
    rep = lg.compare_receipts(mine, other)
    assert rep["flipped_prompts"] == 1
    assert rep["first_flips"] == [{"prompt_idx": 0, "step": 1}]
    assert rep["max_abs_logit_delta_prefix"] == pytest.approx(0.05)


def test_compare_identical_runs_report_zero_flips():
    mine = [_record(0, 3, [1, 2, 3], logits=[2.0, 1.0, 0.5])]
    rep = lg.compare_receipts(mine, [_record(0, 3, [1, 2, 3],
                                             logits=[2.01, 0.9, 0.5])])
    assert rep["flipped_prompts"] == 0
    assert rep["first_flips"] == []
    assert rep["max_abs_logit_delta_prefix"] == pytest.approx(0.1)

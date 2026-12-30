"""tools/logits_gate.py: --compare refuses receipts that do not cover the
same prompt set.

The gate contract is "0 flips on the corpus". zip() truncates to the
shorter side, so a receipt with fewer prompt records, a different prompt,
or fewer steps used to compare partially and still report
flipped_prompts: 0 — a pass on evidence the run never produced.
"""
import importlib.util
import json
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location(
    "logits_gate", REPO / "tools" / "logits_gate.py")
lg = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lg)


_UNSET = object()


def _record(idx, prompt_len, toks, logits=None, prompt_ids=None,
            prompt_sha256=_UNSET):
    logits = logits or [1.0] * len(toks)
    if prompt_ids is not None:
        prompt_len = len(prompt_ids)
    rec = {"prompt_idx": idx, "prompt_len": prompt_len,
           "steps": [{"tok": t, "logit": l} for t, l in zip(toks, logits)]}
    if prompt_sha256 is _UNSET:
        ids = prompt_ids if prompt_ids is not None else list(range(prompt_len))
        rec["prompt_sha256"] = lg.prompt_digest(ids)
    elif prompt_sha256 is not None:
        rec["prompt_sha256"] = prompt_sha256
    return rec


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


def test_compare_refuses_a_run_with_no_evidence():
    # an empty prompt file or --limit 0 used to zip two empty lists into
    # "0 flips" — a pass on evidence the run never produced
    rec = [_record(0, 3, [1, 2])]
    for mine, other in [([], []), ([], rec), (rec, [])]:
        with pytest.raises(ValueError, match="no evidence"):
            lg.compare_receipts(mine, other)


def test_compare_refuses_zero_step_records():
    rec = [_record(0, 3, [])]
    with pytest.raises(ValueError, match="no steps"):
        lg.compare_receipts(rec, rec)


def test_compare_refuses_nan_and_out_of_range_logits():
    # identical tokens with NaN logits gave max(0.0, nan) == 0.0 — a pass.
    # A JSON whole number past the float range raises OverflowError in
    # math.isfinite, which must also be a named refusal.
    nan = [_record(0, 3, [1, 2], logits=[float("nan"), float("nan")])]
    with pytest.raises(ValueError, match="finite"):
        lg.compare_receipts(nan, nan)
    big = [_record(0, 3, [1, 2], logits=[10 ** 400, 1.0])]
    ok = [_record(0, 3, [1, 2], logits=[1.0, 1.0])]
    with pytest.raises(ValueError, match="finite"):
        lg.compare_receipts(ok, big)


def test_coverage_is_checked_before_the_run(tmp_path):
    # prompt/step counts are refuseable before the model loads — a bad
    # receipt must not cost a run
    rec = [_record(0, 3, [1, 2])]
    with pytest.raises(ValueError, match="prompt records"):
        lg.check_coverage(rec, 2, 2)
    with pytest.raises(ValueError, match="step counts"):
        lg.check_coverage(rec, 1, 5)
    lg.check_coverage(rec, 1, 2)


def test_a_refused_compare_still_writes_the_records(tmp_path):
    # the run's records are on disk even when the receipt does not fit —
    # the model's work is not thrown away
    rec = [_record(0, 3, [1, 2])]
    result = {"records": rec}
    out = tmp_path / "out.json"
    bad = [_record(0, 9, [1, 2])]
    with pytest.raises(ValueError, match="prompt_len"):
        lg.write_then_compare(result, bad, str(out))
    assert json.loads(out.read_text())["records"] == rec
    lg.write_then_compare(result, rec, str(out))
    assert json.loads(out.read_text())["compare"]["flipped_prompts"] == 0


def test_decode_steps_refuses_an_early_end():
    # a generate_step stream that ends before --steps leaves a short
    # window; that was a bare StopIteration crash, now a named refusal
    with pytest.raises(SystemExit, match="3 of 5"):
        lg._decode_steps(iter((t, None) for t in range(3)), 5, 0)


def test_decode_steps_collects_the_full_window():
    steps = lg._decode_steps(iter((t, None) for t in range(9)), 5, 0)
    assert steps == [{"tok": t} for t in range(5)]


def test_top_mismatch_is_a_named_refusal_not_an_assert():
    # under python -O the old assert was stripped and a divergent
    # second pass recorded logits the decode never produced
    with pytest.raises(SystemExit, match="step 2: teacher-forced top-1 7"):
        lg._check_top_matches(7, 5, 0, 2)


def test_top_match_passes():
    lg._check_top_matches(5, 5, 0, 2)


def test_prompt_digest_is_deterministic_and_unambiguous():
    assert lg.prompt_digest([1, 2, 3]) == lg.prompt_digest((1, 2, 3))
    assert lg.prompt_digest([1, 2, 3]) != lg.prompt_digest([1, 3, 2])
    assert lg.prompt_digest([12, 3]) != lg.prompt_digest([1, 23])


def test_compare_refuses_same_length_different_prompt():
    # two distinct prompts with the same token count used to pass
    # prompt_len equality and report flipped_prompts: 0
    mine = [_record(0, 5, [1, 2], prompt_ids=[10, 20, 30, 40, 50])]
    other = [_record(0, 5, [1, 2], prompt_ids=[10, 20, 30, 40, 99])]
    with pytest.raises(ValueError, match="prompt_sha256"):
        lg.compare_receipts(mine, other)


def test_compare_refuses_missing_or_empty_prompt_digest():
    ok = [_record(0, 3, [1, 2])]
    for bad_val in (None, "", "   ", 123):
        bad = [_record(0, 3, [1, 2], prompt_sha256=None)]
        if bad_val is not None:
            bad[0]["prompt_sha256"] = bad_val
        with pytest.raises(ValueError, match="prompt_sha256"):
            lg.compare_receipts(ok, bad)
        with pytest.raises(ValueError, match="prompt_sha256"):
            lg.compare_receipts(bad, ok)
    no_digest = [_record(0, 3, [1, 2], prompt_sha256=None)]
    with pytest.raises(ValueError, match="prompt_sha256"):
        lg.compare_receipts(no_digest, no_digest)


def test_compare_refuses_mismatched_prompt_idx_and_invalid_prompt_len():
    a = [_record(0, 3, [1, 2])]
    b = [_record(1, 3, [1, 2])]
    with pytest.raises(ValueError, match="prompt_idx"):
        lg.compare_receipts(a, b)
    bad_len = [dict(_record(0, 3, [1, 2]), prompt_len=None)]
    with pytest.raises(ValueError, match="prompt_len"):
        lg.compare_receipts(bad_len, bad_len)
    bool_len = [dict(_record(0, 1, [1, 2]), prompt_len=True)]
    with pytest.raises(ValueError, match="prompt_len"):
        lg.compare_receipts(bool_len, bool_len)


def test_compare_refuses_inf_and_bool_logits():
    ok = [_record(0, 3, [1, 2], logits=[1.0, 1.0])]
    for bad_logit in (float("inf"), float("-inf"), True, None):
        bad = [_record(0, 3, [1, 2], logits=[bad_logit, 1.0])]
        with pytest.raises(ValueError, match="finite"):
            lg.compare_receipts(ok, bad)
        with pytest.raises(ValueError, match="finite"):
            lg.compare_receipts(bad, ok)


def test_coverage_refuses_empty_and_missing_digest():
    rec = [_record(0, 3, [1, 2])]
    with pytest.raises(ValueError, match="no evidence"):
        lg.check_coverage([], 0, 2)
    with pytest.raises(ValueError, match="at least one step"):
        lg.check_coverage(rec, 1, 0)
    legacy = [_record(0, 3, [1, 2], prompt_sha256=None)]
    with pytest.raises(ValueError, match="prompt_sha256"):
        lg.check_coverage(legacy, 1, 2)


def test_check_prompt_identities_before_decode():
    ids0 = [10, 20, 30]
    ids1 = [40, 50]
    receipt = [
        _record(0, 3, [1, 2], prompt_ids=ids0),
        _record(1, 2, [3, 4], prompt_ids=ids1),
    ]
    lg.check_prompt_identities(receipt, [ids0, ids1])
    with pytest.raises(ValueError, match="prompt_sha256"):
        lg.check_prompt_identities(receipt, [[10, 20, 99], ids1])
    with pytest.raises(ValueError, match="prompt_len"):
        lg.check_prompt_identities(receipt, [[10, 20, 30, 40], ids1])
    with pytest.raises(ValueError, match="prompt records"):
        lg.check_prompt_identities(receipt, [ids0])
    reordered = [
        _record(1, 3, [1, 2], prompt_ids=ids0),
        _record(0, 2, [3, 4], prompt_ids=ids1),
    ]
    with pytest.raises(ValueError, match="prompt_idx"):
        lg.check_prompt_identities(reordered, [ids0, ids1])
    legacy = [
        _record(0, 3, [1, 2], prompt_ids=ids0, prompt_sha256=None),
        _record(1, 2, [3, 4], prompt_ids=ids1),
    ]
    with pytest.raises(ValueError, match="prompt_sha256"):
        lg.check_prompt_identities(legacy, [ids0, ids1])


def test_write_then_compare_preserves_records_on_digest_refusal(tmp_path):
    mine = [_record(0, 3, [1, 2], prompt_ids=[1, 2, 3])]
    other = [_record(0, 3, [1, 2], prompt_ids=[1, 2, 9])]
    out = tmp_path / "out.json"
    with pytest.raises(ValueError, match="prompt_sha256"):
        lg.write_then_compare({"records": mine}, other, str(out))
    saved = json.loads(out.read_text())
    assert saved["records"] == mine
    assert "compare" not in saved

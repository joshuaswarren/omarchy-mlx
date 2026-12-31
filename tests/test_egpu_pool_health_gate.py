"""The eGPU receipt gate, end to end on receipt trees.

Needs the NeuralSplice checkout pinned in kernel-numerics.yml on PYTHONPATH.
"""
import copy
import importlib.util
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

pytest.importorskip("hccomposer.egpu_health", reason="needs the pinned NeuralSplice checkout")

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("egpu_pool_health_gate", ROOT / "scripts/ci/egpu_pool_health_gate.py")
gate = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = gate
spec.loader.exec_module(gate)

NOW = datetime(2027, 1, 10, tzinfo=timezone.utc)


def receipt(*, age_days=1, peak=None, device_id=1):
    doc = gate.slots.synthetic()
    doc["started_utc"] = (NOW - timedelta(days=age_days)).isoformat()
    doc["device"]["device_id"] = device_id
    if peak is not None:
        doc["temperature"]["samples"][-1]["c"] = peak
        doc["summary"] = gate.slots.summarize(doc)
    return doc


def run(tmp_path, capsys, *docs):
    for index, doc in enumerate(docs):
        path = tmp_path / f"run-{index}" / "evidence" / gate.RECEIPT_NAME
        path.parent.mkdir(parents=True)
        path.write_text(doc if isinstance(doc, str) else json.dumps(doc))
    code = gate.check(tmp_path, NOW)
    return code, capsys.readouterr().out


@pytest.mark.parametrize("peak,code", [(84.9, 0), (85.0, 1), (91.0, 1)])
def test_the_pool_limit_is_neuralsplices_85_c(tmp_path, capsys, peak, code):
    result, out = run(tmp_path, capsys, receipt(peak=peak))
    assert result == code
    assert ("throttle level 1 exceeds threshold 0" in out) == bool(code)


@pytest.mark.parametrize("age,code", [(30, 0), (30.1, 1), (-1, 1)])
def test_age_limit(tmp_path, capsys, age, code):
    assert run(tmp_path, capsys, receipt(age_days=age))[0] == code


def test_missing_and_unreadable_receipts_fail(tmp_path, capsys):
    code, out = run(tmp_path, capsys)
    assert code == 1 and "missing: no egpu-slots.json" in out
    code, out = run(tmp_path, capsys, receipt(), "{", "[]")
    assert code == 1 and out.count("unreadable receipt") == 2


@pytest.mark.parametrize("section", ["levels", "temperature"])
def test_a_receipt_without_a_section_is_missing_it(tmp_path, capsys, section):
    doc = receipt()
    del doc[section]
    code, out = run(tmp_path, capsys, doc)
    assert code == 1 and "missing: no " in out


def test_a_malformed_sample_fails_instead_of_crashing(tmp_path, capsys):
    doc = receipt()
    doc["temperature"]["samples"][0] = {"t_ns": 1}
    code, out = run(tmp_path, capsys, doc)
    assert code == 1 and "malformed receipt" in out


def test_only_the_newest_receipt_of_a_card_counts(tmp_path, capsys):
    cooled = [receipt(age_days=40, peak=95.0), receipt(age_days=2)]
    assert run(tmp_path / "cooled", capsys, *cooled)[0] == 0
    overheated = [receipt(age_days=3), receipt(age_days=2, peak=95.0)]
    assert run(tmp_path / "overheated", capsys, *overheated)[0] == 1


def test_one_healthy_card_does_not_cover_another(tmp_path, capsys):
    hot = run(tmp_path / "hot", capsys, receipt(), receipt(device_id=2, peak=95.0))
    stale = run(tmp_path / "stale", capsys, receipt(), receipt(device_id=2, age_days=40))
    assert hot[0] == stale[0] == 1
    assert "1 card(s) passed, 1 finding(s)" in hot[1]


def test_a_hidden_peak_is_rejected(tmp_path, capsys):
    doc = copy.deepcopy(receipt())
    doc["temperature"]["samples"][-1]["c"] = 80.0
    code, out = run(tmp_path, capsys, doc)
    assert code == 1 and "disagree with raw" in out


def test_a_hot_reading_after_the_run_counts(tmp_path, capsys):
    doc = receipt()
    doc["device"]["after_c"] = 86.0
    code, out = run(tmp_path, capsys, doc)
    assert code == 1 and "peak 86.0 C" in out

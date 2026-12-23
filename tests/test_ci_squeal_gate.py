"""Contract pins for the Squeal CI gate (tools/ci*/ci_squeal_gate.py).

The vacuous-skip hazard w99/w71 caught on coreglass#62: an EMPTY selected
list returned 0 - "skipping the full lane loop" - even when squeal's own
report said code 3 (narrow run matched nothing: no refs/squeal baseline
yet, or a diff outside the import graph). CI then passed having verified
nothing. These pins freeze the full exit-code contract, empty case first.
"""
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

GATE = (Path(__file__).resolve().parents[1]
        / "tools" / "ci" / "ci_squeal_gate.py")


def run_gate(report) -> int:
    import tempfile

    if isinstance(report, Path):
        report_path = report
    else:
        with tempfile.NamedTemporaryFile(
                "w", suffix=".json", delete=False) as handle:
            handle.write(report if isinstance(report, str) else json.dumps(report))
            report_path = Path(handle.name)
    return subprocess.run(
        [sys.executable, str(GATE), str(report_path)],
        capture_output=True, text=True).returncode


def test_empty_selection_falls_back_even_with_clean_code():
    assert run_gate({"selected": [], "code": 0}) == 3


def test_empty_selection_with_code_3_falls_back():
    assert run_gate({"selected": [], "code": 3}) == 3


def test_all_passed_skips_the_loop():
    assert run_gate({"selected": [
        {"path": "tests/test_a.py", "verdict": "passed"},
        {"path": "tests/test_b.py", "verdict": "skipped"},
    ], "code": 0}) == 0


def test_any_failure_is_fatal_without_fallback():
    assert run_gate({"selected": [
        {"path": "tests/test_a.py", "verdict": "passed"},
        {"path": "tests/test_b.py", "verdict": "failed"},
    ], "code": 1}) == 1


def test_missing_selected_block_keeps_clean_code_shortcut():
    assert run_gate({"code": 0}) == 0
    assert run_gate({"code": 2}) == 3


def test_garbage_is_inconclusive():
    assert run_gate("not json") == 3

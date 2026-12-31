# SPDX-License-Identifier: MIT
"""The G24 receipt gate: self-test, negative controls, and gate verdicts.

Stdlib only: the gate script imports no mlx, so these run on any CI box.
"""

import json
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "ci" / "g24_spec_quant_gate.py"


def _run(*argv):
    return subprocess.run([sys.executable, str(SCRIPT), *argv], capture_output=True, text=True,
                          timeout=120, check=False)


def test_self_test_passes():
    result = _run("--self-test")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "self-test: OK" in result.stdout


def test_negative_controls_fail_with_documented_codes():
    result = _run("--negative-controls")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "planted defects" in result.stdout


@pytest.mark.parametrize(
    ("min_ratio", "expected"),
    [(2.0, 0), (2.5, 4)],
)
def test_gate_verdicts(tmp_path, min_ratio, expected):
    from scripts.ci.g24_spec_quant_gate import SCHEMA, synthetic_receipt

    receipt = synthetic_receipt()
    receipt["schema"] = SCHEMA
    path = tmp_path / "receipt.json"
    path.write_text(json.dumps(receipt))
    result = _run("gate", "--receipt", str(path), "--min-ratio", str(min_ratio))
    assert result.returncode == expected, result.stdout + result.stderr


def test_gate_names_a_missing_receipt(tmp_path):
    result = _run("gate", "--receipt", str(tmp_path / "absent.json"))
    assert result.returncode == 2

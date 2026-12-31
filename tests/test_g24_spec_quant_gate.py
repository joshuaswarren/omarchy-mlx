# SPDX-License-Identifier: MIT
"""The G24 receipt gate: self-test, negative controls, and gate verdicts.

Stdlib only: the gate script imports no mlx, so these run on any CI box.
"""

import json
import shutil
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


WORKFLOW = Path(__file__).resolve().parents[1] / ".github" / "workflows" / "g24-egpu-bench.yml"
LEG_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "ci" / "g24_leg.sh"


def _leg_step_run() -> str:
    """The run text of the ABBA-leg step, parsed from the real workflow."""
    yaml = pytest.importorskip("yaml")
    doc = yaml.safe_load(WORKFLOW.read_text())
    steps = doc["jobs"]["egpu-leg"]["steps"]
    runs = [s["run"] for s in steps if s.get("name", "").startswith("Run the ABBA leg") and "run" in s]
    assert len(runs) == 1, "the workflow must have exactly one ABBA-leg run step"
    return runs[0]


def test_leg_step_and_body_parse():
    """w71, round 5: an inline bash -c body broke on its first apostrophe and
    the benchmark ran outside the lock. Pin the syntax of both the step text
    and the body file, and pin that the step still delegates to the file
    under flock -n -E 75."""
    run_text = _leg_step_run()
    proc = subprocess.run(["bash", "-n"], input=run_text, text=True, capture_output=True,
                          timeout=60, check=False)
    assert proc.returncode == 0, proc.stderr
    proc = subprocess.run(["bash", "-n", str(LEG_SCRIPT)], capture_output=True, text=True,
                          timeout=60, check=False)
    assert proc.returncode == 0, proc.stderr
    assert "flock -n -E 75 /tmp/m1-gpu.lock bash scripts/ci/g24_leg.sh" in run_text


def _hold_lock(lock: Path):
    """Hold an exclusive flock on ``lock`` in this process until closed."""
    import fcntl

    fh = open(lock, "r")
    fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    return fh


def _require_flock_binary():
    if shutil.which("flock") is None:
        pytest.skip("flock(1) is not on PATH (macOS); the leg itself runs on Linux")


def test_leg_step_exits_75_when_the_lock_is_held(tmp_path):
    """With the GPU lock held, the step must end 75 and never start the leg."""
    import os

    _require_flock_binary()
    lock = tmp_path / "m1-gpu.lock"
    lock.touch()
    held = _hold_lock(lock)
    try:
        env = dict(os.environ,
                   LEG_PYTHON=str(tmp_path / "no-python"),
                   LEG_CYCLES="1", LEG_TOKENS="6",
                   RUNNER_TEMP=str(tmp_path / "rt"))
        (tmp_path / "rt").mkdir()
        proc = subprocess.run(
            ["flock", "-n", "-E", "75", str(lock), "bash", str(LEG_SCRIPT)],
            capture_output=True, text=True, timeout=90, check=False, env=env)
    finally:
        held.close()
    assert proc.returncode == 75, (proc.returncode, proc.stdout, proc.stderr)
    assert not (tmp_path / "rt" / "g24").exists(), "the leg must not start under a held lock"


def test_leg_body_reaches_the_benchmark_when_unlocked(tmp_path):
    """Without a competing holder, the step body runs and reaches the
    benchmark (stub interpreter; G24_LEG_BENCH_ONLY keeps the test offline)."""
    import os
    import textwrap

    _require_flock_binary()

    stub = tmp_path / "stub-python"
    marker = tmp_path / "bench-ran"
    stub.write_text(textwrap.dedent(f"""
        #!/usr/bin/env bash
        echo "$@" > {marker}
    """))
    stub.chmod(0o755)
    rt = tmp_path / "rt"
    rt.mkdir()
    env = dict(os.environ,
               LEG_PYTHON=str(stub), LEG_CYCLES="1", LEG_TOKENS="6",
               RUNNER_TEMP=str(rt), G24_LEG_BENCH_ONLY="1")
    lock = tmp_path / "free.lock"
    lock.touch()
    proc = subprocess.run(
        ["flock", "-n", "-E", "75", str(lock), "bash", str(LEG_SCRIPT)],
        capture_output=True, text=True, timeout=90, check=False, env=env,
        cwd=LEG_SCRIPT.parents[2])
    assert proc.returncode == 0, (proc.returncode, proc.stdout, proc.stderr)
    assert marker.exists()
    argv = marker.read_text().split()
    assert argv[0] == "scripts/spec_quant_abba.py" and "--rule-target" in argv
    out_arg = argv[argv.index("--out") + 1]
    assert out_arg.endswith("g24/result.json"), out_arg

"""rms_norm_sandwich_ab_bench's numeric arguments must refuse below 1.

--chain divides every timed sample; --rounds/--calls size the ABBA
sample lists the medians take; --dims/--rows shape the tensors. A zero
or negative value used to crash mid-run (ZeroDivisionError on the
per-boundary division, StatisticsError on median([]), or nonsense
negative samples after the warmup calls already ran).

Runs the script as a subprocess against stub mlx/numpy packages (the
test_score_bench_markers convention): the refusals fire at parse time,
before provenance or any device work.
"""
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT = REPO_ROOT / "scripts" / "rms_norm_sandwich_ab_bench.py"

STUBS = {
    "mlx/__init__.py": "",
    "mlx/core.py": "def device_info():\n    return {}\n",
    "numpy/__init__.py": "",
}


@pytest.fixture
def stub_path(tmp_path):
    for name, body in STUBS.items():
        p = tmp_path / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(body)
    return tmp_path


def _run(stub_path, *args):
    import os
    env = dict(os.environ, PYTHONPATH=str(stub_path))
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        capture_output=True, text=True, env=env, timeout=60)


@pytest.mark.parametrize("flag,value", [
    ("--chain", "0"), ("--chain", "-2"),
    ("--rounds", "0"), ("--calls", "0"),
    ("--dims", "0"), ("--rows", "0"), ("--rows", "-8"),
])
def test_counts_below_one_refuse_at_parse(stub_path, flag, value):
    r = _run(stub_path, flag, value)
    assert r.returncode == 2, r.stdout + r.stderr
    assert "must be at least 1" in r.stderr

"""affine5_gather_bench's numeric arguments must refuse below 1.

--reps sizes the ABBA sample lists the medians take: 0 or negative left
``times`` and ``last`` empty, so the run crashed on KeyError then
statistics.median([]) — after build() had already allocated every
weight tensor. The shape args feed mx.random/mx.quantize directly, so
a zero expert/top_k/k/n/group_size/tokens produced degenerate tensors
or opaque in-kernel errors.

Runs the script as a subprocess against stub mlx/numpy packages (the
test_score_bench_markers convention): the refusals fire at parse time,
before build() or any device work.
"""
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT = REPO_ROOT / "scripts" / "affine5_gather_bench.py"

STUBS = {
    "mlx/__init__.py": "",
    "mlx/core.py": "__version__ = 'stub'\n",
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


@pytest.mark.parametrize("flag", [
    "--reps", "--experts", "--top-k", "-k", "-n", "--group-size",
])
@pytest.mark.parametrize("value", ["0", "-2"])
def test_counts_below_one_refuse_at_parse(stub_path, flag, value):
    r = _run(stub_path, flag, value)
    assert r.returncode == 2, r.stdout + r.stderr
    assert "must be at least 1" in r.stderr


@pytest.mark.parametrize("value", ["0", "-4"])
def test_tokens_below_one_refuses(stub_path, value):
    r = _run(stub_path, "--tokens", value)
    assert r.returncode == 2, r.stdout + r.stderr
    assert "must be at least 1" in r.stderr

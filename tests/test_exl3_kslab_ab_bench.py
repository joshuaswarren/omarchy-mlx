"""exl3_kslab_ab_bench's count and shape arguments must refuse bad input.

--rounds/--calls size the ABBA sample lists the medians take; a zero or
negative value used to crash on statistics.median([]) after the warmup
calls already ran. --shape was trusted to be K_INxN_OUTxBITS: a missing
field crashed on the unpack and a non-integer field on int() inside
measure(), after provenance and device setup.

Runs the script as a subprocess against stub mlx/numpy packages (the
test_score_bench_markers convention): the refusals fire at parse time,
before provenance or any device work.
"""
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT = REPO_ROOT / "scripts" / "exl3_kslab_ab_bench.py"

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


@pytest.mark.parametrize("flag", ["--rounds", "--calls"])
@pytest.mark.parametrize("value", ["0", "-3"])
def test_counts_below_one_refuse_at_parse(stub_path, flag, value):
    r = _run(stub_path, flag, value)
    assert r.returncode == 2, r.stdout + r.stderr
    assert "must be at least 1" in r.stderr


@pytest.mark.parametrize("shape", [
    "2560x",           # two fields: unpack crashed
    "2560x248320",     # missing BITS
    "foo",             # no x at all
    "2560x248320xbar", # non-integer BITS: int() crashed inside measure
    "0x248320x8",      # zero K_IN: empty trellis, nonsense row
])
def test_malformed_shape_refuses_at_parse(stub_path, shape):
    r = _run(stub_path, "--shape", shape)
    assert r.returncode == 2, r.stdout + r.stderr
    assert "K_INxN_OUTxBITS" in r.stderr


def test_negative_shape_field_refuses(stub_path):
    # "-8x64x8" looks option-like to argparse as a separate token, so
    # pass it in = form to reach the bench's own check.
    r = _run(stub_path, "--shape=-8x64x8")
    assert r.returncode == 2, r.stdout + r.stderr
    assert "K_INxN_OUTxBITS" in r.stderr

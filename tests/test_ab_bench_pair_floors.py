"""The ABBA A/B benches must floor --pairs at 1.

coopmat16_ab_bench, sdpa_merge_ab_bench and sdpa16_ab_bench share the
same harness: `for pair in range(1, args.pairs + 1)` fills `results`,
then the summary reads medians over per-arm legs and np.loads the last
pair's logits files. `--pairs 0` wrote no legs, so the run died on the
misleading `assert len(stamps) == 1` ("same-wheel violated") or on
FileNotFoundError for logits_A_0_0.npy — after the output dir, prompt
file and driver were already created. coopmat16 also trusts
--arm-b-env to be KEY=VALUE; a bare name crashed dict() on the leg.

The scripts are stdlib-only (mlx/mlx_lm live inside the DRIVER string
for the leg subprocess), so the refusals run as plain subprocesses.
"""
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ["coopmat16_ab_bench", "sdpa_merge_ab_bench", "sdpa16_ab_bench"]


def _run(script, *args):
    return subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / (script + ".py")),
         "--out", "/tmp/ab-bench-out", *args],
        capture_output=True, text=True, timeout=60)


@pytest.mark.parametrize("script", SCRIPTS)
@pytest.mark.parametrize("pairs", ["0", "-2"])
def test_pairs_below_one_refuses_at_parse(script, pairs):
    r = _run(script, "--pairs", pairs)
    assert r.returncode == 2, r.stdout + r.stderr
    assert "must be at least 1" in r.stderr


@pytest.mark.parametrize("env", ["NOEQUALS", ""])
def test_coopmat16_arm_b_env_needs_key_value(env):
    # "" reaches parse via the = form below; a bare name used to crash
    # dict([name.split("=", 1)]) on the first arm-B leg.
    r = _run("coopmat16_ab_bench", f"--arm-b-env={env}")
    assert r.returncode == 2, r.stdout + r.stderr
    assert "KEY=VALUE" in r.stderr

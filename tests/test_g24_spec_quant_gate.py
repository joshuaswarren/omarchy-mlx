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
    # Sacrificial lock holder, the egpu-slots.yml pattern: jw16's idle guard
    # SIGTERMs the process TREE of a /tmp/m1-gpu.lock holder when the GPU is
    # idle (runs 53027552900 and 53035144365), so the lock must be held by a
    # sibling while the benchmark tree stays outside it, and the payload must
    # stay bounded.
    assert "( exec 9>/tmp/m1-gpu.lock && flock -n 9 && exec sleep 4000 ) &" in run_text
    assert "timeout -k 15s 30m bash scripts/ci/g24_leg.sh bench" in run_text
    assert "exit 75" in run_text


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
    import textwrap

    _require_flock_binary()
    lock = tmp_path / "m1-gpu.lock"
    lock.touch()
    held = _hold_lock(lock)
    try:
        env = dict(os.environ,
                   LEG_PYTHON=str(sys.executable),
                   LEG_CYCLES="1", LEG_TOKENS="6",
                   RUNNER_TEMP=str(tmp_path / "rt"))
        (tmp_path / "rt").mkdir()
        # The step's contended branch, replicated against a held lock file:
        # the sacrificial holder must lose the flock -n race and the step must
        # end 75 without starting the leg.
        step = textwrap.dedent(f"""
            set -euo pipefail
            set +e
            ( exec 9>{lock} && flock -n 9 && exec sleep 4000 ) &
            holder=$!
            sleep 1
            if ! kill -0 "$holder" 2>/dev/null; then
              echo "GPU lock busy; dispatch later" >&2
              exit 75
            fi
            bash -c 'exit 0'
            rc=$?
            kill "$holder" 2>/dev/null || true
            set -e
            exit "$rc"
        """)
        proc = subprocess.run(["bash", "-c", step],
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
        echo "$@" >> {marker}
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
    # The phase runs the ABBA benchmark, then the per-step acceptance profile.
    calls = [line.split() for line in marker.read_text().splitlines()]
    assert [argv[0] for argv in calls] == [
        "scripts/spec_quant_abba.py", "scripts/spec_acceptance_profile.py"], calls
    bench, profile = calls
    assert "--rule-target" in bench
    assert bench[bench.index("--out") + 1].endswith("g24/result.json")
    assert "--rule-target" in profile and profile[profile.index("--prompt-tokens") + 1] == "2048"
    assert profile[profile.index("--out") + 1].endswith("g24/profile.json")
    # 64 steps cannot express a 0.1% ceiling; the leg must ask for 1024.
    assert profile[profile.index("--steps") + 1] == "1024"

def test_leg_fails_on_a_speculative_path_defect_and_records_a_ceiling_miss(tmp_path):
    """Exit 5 is a broken draft/verify loop; exit 4 is a measurement.

    The profile writes 5 when arm S (identical BF16 weights through DFlash2)
    diverges from plain BF16, and 4 when only the quantized arm is over the
    ceiling. Treating them alike once turned a real defect into a green leg,
    so both outcomes are pinned here through the real leg body.
    """
    import os
    import textwrap

    repo = LEG_SCRIPT.parents[2]
    for profile_rc, leg_rc in ((5, 5), (4, 0)):
        stub = tmp_path / f"stub-{profile_rc}"
        stub.write_text(textwrap.dedent(f"""
            #!/usr/bin/env bash
            case "$*" in
              *spec_acceptance_profile*) exit {profile_rc} ;;
            esac
            exit 0
        """))
        stub.chmod(0o755)
        rt = tmp_path / f"rt-{profile_rc}"
        rt.mkdir()
        env = dict(os.environ, LEG_PYTHON=str(stub), LEG_CYCLES="1", LEG_TOKENS="6",
                   RUNNER_TEMP=str(rt), G24_LEG_BENCH_ONLY="1")
        proc = subprocess.run(["bash", str(LEG_SCRIPT)], capture_output=True, text=True,
                              timeout=90, check=False, env=env, cwd=repo)
        assert proc.returncode == leg_rc, (profile_rc, proc.returncode, proc.stderr)
        if profile_rc == 5:
            assert "not token-exact" in proc.stderr, proc.stderr
        else:
            assert "negative result" in proc.stderr, proc.stderr


# --- #3226/#3232: the leg builds its own pinned mlx into the overlay venv ---

def _stub_mlx(tmp_path: Path, with_stq: bool) -> Path:
    """A stub mlx package whose mlx.core lacks (or carries) stq_decode.

    The real interpreter runs the leg's actual refusal code against it via
    PYTHONPATH, so the negative control exercises the production logic.
    """
    stub = tmp_path / ("mlx-with-stq" if with_stq else "mlx-without-stq")
    (stub / "mlx").mkdir(parents=True)
    (stub / "mlx" / "__init__.py").write_text("")
    fast = ("fast = type('Fast', (), {'stq_decode': staticmethod(lambda *a, **k: None)})()\n"
            if with_stq else "fast = type('Fast', (), {})()\n")
    (stub / "mlx" / "core.py").write_text(
        "__version__ = 'stub-mlx'\n"
        "def default_device():\n"
        "    return type('Device', (), {})()\n"
        + fast)
    return stub


def _run_refusal(stub: Path):
    """Source the leg body and call its require_stq_decode on the stub mlx."""
    repo = LEG_SCRIPT.parents[2]
    return subprocess.run(
        ["bash", "-c",
         'set -euo pipefail; source "$1/scripts/ci/g24_leg.sh"; '
         'export PYTHONPATH="$2"; require_stq_decode "$3"; echo stq-ok',
         "g24_leg_test", str(repo), str(stub), sys.executable],
        capture_output=True, text=True, timeout=120, check=False,
        cwd=repo)


def test_stq_preflight_refuses_an_mlx_without_stq_decode(tmp_path):
    """#3232, re-pointed by #3226: the refusal must still exit 3 with the
    documented reason when the mlx the leg will run lacks stq_decode."""
    proc = _run_refusal(_stub_mlx(tmp_path, with_stq=False))
    assert proc.returncode == 3, (proc.returncode, proc.stdout, proc.stderr)
    assert "this mlx build predates mx.fast.stq_decode (#3048)" in proc.stderr
    assert "has no usable mlx (or no mx.fast.stq_decode)" in proc.stderr


def test_stq_preflight_passes_an_mlx_with_stq_decode(tmp_path):
    proc = _run_refusal(_stub_mlx(tmp_path, with_stq=True))
    assert proc.returncode == 0, (proc.returncode, proc.stdout, proc.stderr)
    assert "mlx stub-mlx" in proc.stdout
    assert "stq-ok" in proc.stdout


def test_build_phase_owns_the_stq_refusal_and_runs_before_the_lock():
    """The wheel build (the step that can refuse on stq_decode) must run
    before the flock step, the refusal must live in the leg body against
    the overlay venv, and no workflow step may ask the serving interpreter
    for stq_decode again (it predates #3048 by design; #3226)."""
    yaml = pytest.importorskip("yaml")
    doc = yaml.safe_load(WORKFLOW.read_text())
    steps = doc["jobs"]["egpu-leg"]["steps"]
    build_idx = next(i for i, s in enumerate(steps)
                     if "Build the pinned mlx wheel" in s.get("name", ""))
    bench_idx = next(i for i, s in enumerate(steps)
                     if s.get("name", "").startswith("Run the ABBA leg"))
    assert build_idx < bench_idx, "the wheel build must run before the GPU lock step"
    assert "bash scripts/ci/g24_leg.sh build" in steps[build_idx]["run"]
    leg = LEG_SCRIPT.read_text()
    assert 'hasattr(mx.fast, "stq_decode")' in leg
    assert 'require_stq_decode "$VENV/bin/python"' in leg
    assert "git rev-parse HEAD" in leg, "the run log must carry the mlx source commit SHA"
    # run 53003156081: the serving venv's bin/python is a symlink to the base
    # interpreter; resolving it (readlink -f) selected the bare system python,
    # which imports no mlx. require_env may make the path absolute via
    # dirname/pwd, but the final symlink must stay intact.
    assert 'LEG_PYTHON="$(readlink' not in leg, \
        "LEG_PYTHON must not be resolved through symlinks; only the invoked " \
        "path selects the serving venv's pyvenv.cfg/site-packages"
    for step in steps:
        run = step.get("run") or ""
        assert "hasattr(mx.fast" not in run, (
            f"step {step.get('name')!r} still asserts stq_decode in the workflow;"
            " the refusal belongs to the leg body against the overlay venv (#3226)")


def test_require_env_keeps_a_real_venv_interpreter_alive(tmp_path):
    """Kilo review 2026-12-31, with a REAL venv: require_env must leave
    LEG_PYTHON as the invoked venv path (bin/python is a symlink to the
    base interpreter on Linux and macOS), so a module installed only in
    that venv stays importable after the absolute-path normalization."""
    repo = LEG_SCRIPT.parents[2]
    venv = tmp_path / "serving-like"
    subprocess.run([sys.executable, "-m", "venv", str(venv)], check=True,
                   capture_output=True, timeout=180)
    py = venv / "bin" / "python"
    assert py.exists()
    site = next(venv.glob("lib/python3.*/site-packages"))
    (site / "g24_only_here.py").write_text("MARK = 'venv-only'\n")
    proc = subprocess.run(
        ["bash", "-c",
         ('set -euo pipefail; source "$1/scripts/ci/g24_leg.sh"; '
          'export LEG_PYTHON="$2"; export RUNNER_TEMP="$3"; require_env; '
          '"$LEG_PYTHON" -c \'import g24_only_here; print(g24_only_here.MARK)\'; '
          'printf \'%s\\n\' "$LEG_PYTHON"'),
         "g24_leg_test", str(repo), str(py), str(tmp_path / "rt")],
        capture_output=True, text=True, timeout=240, check=False, cwd=repo)
    assert proc.returncode == 0, (proc.returncode, proc.stdout, proc.stderr)
    assert "venv-only" in proc.stdout, (proc.returncode, proc.stdout, proc.stderr)
    assert proc.stdout.strip().splitlines()[-1] == str(py), proc.stdout

    # The normalization must also make a RELATIVE LEG_PYTHON absolute without
    # following the venv symlink (Kilo review on #3240: pin the normalization,
    # not only the readlink regression). require_env runs from the repo
    # checkout, so the relative path is one relative to it.
    import os as _os

    rel_py = _os.path.relpath(py, repo)
    proc = subprocess.run(
        ["bash", "-c",
         ('set -euo pipefail; source "$1/scripts/ci/g24_leg.sh"; '
          'export LEG_PYTHON="$4"; export RUNNER_TEMP="$3"; require_env; '
          '"$LEG_PYTHON" -c \'import g24_only_here; print(g24_only_here.MARK)\'; '
          'printf \'%s\\n\' "$LEG_PYTHON"'),
         "g24_leg_test", str(repo), str(py), str(tmp_path / "rt2"), rel_py],
        capture_output=True, text=True, timeout=240, check=False, cwd=repo)
    assert proc.returncode == 0, (proc.returncode, proc.stdout, proc.stderr)
    assert "venv-only" in proc.stdout, (proc.returncode, proc.stdout, proc.stderr)
    normalized = proc.stdout.strip().splitlines()[-1]
    assert normalized == str(py), normalized
    assert Path(normalized).is_absolute(), normalized


def test_bench_phase_refuses_a_missing_overlay_venv(tmp_path):
    """The bench phase (under the lock) must fail loudly, not silently fall
    back to the serving venv, when the build phase did not run."""
    import os

    _require_flock_binary()
    stub = tmp_path / "stub-python"
    stub.write_text("#!/usr/bin/env bash\n")
    stub.chmod(0o755)
    rt = tmp_path / "rt"
    rt.mkdir()
    env = dict(os.environ,
               LEG_PYTHON=str(stub), LEG_CYCLES="1", LEG_TOKENS="6",
               RUNNER_TEMP=str(rt))
    lock = tmp_path / "free.lock"
    lock.touch()
    proc = subprocess.run(
        ["flock", "-n", "-E", "75", str(lock), "bash", str(LEG_SCRIPT), "bench"],
        capture_output=True, text=True, timeout=90, check=False, env=env,
        cwd=LEG_SCRIPT.parents[2])
    assert proc.returncode == 4, (proc.returncode, proc.stdout, proc.stderr)
    assert "run the build phase first" in proc.stderr

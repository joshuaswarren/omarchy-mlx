"""Guard pins for caps_sim_guard.py.

The guard is the refusal gate for evidence-producing tools under
MLX_OMARCHY_CAPS_SIM capability simulation: benchmark rates and
generated-id digests recorded from a simulated run would be mistaken for
hardware results. Five byte-identical copies of the guard exist across
the repo (top-level scripts/, the two qualification kits, ns2397/, and a
receipt harness) - the drift tripwire turns any one-sided edit into a
loud failure, mirroring the http_limits tripwire that caught its own
copy divergence. The behavior pins are the guard's first tests.
"""
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

COPIES = [
    "scripts/caps_sim_guard.py",
    "qualification-kit/scripts/caps_sim_guard.py",
    "receipts/2026-10-18-serve-loop-13inch/harness/common/caps_sim_guard.py",
]


def test_all_five_copies_are_byte_identical():
    digests = {p: (REPO / p).read_bytes() for p in COPIES}
    unique = {bytes: path for path, bytes in digests.items()}
    assert len(unique) == 1, (
        "caps_sim_guard copies diverged: "
        + ", ".join(sorted(digests))
        + " - port the change across (every evidence tool must refuse "
        "identically) or drop this tripwire deliberately")


def test_guard_refuses_under_simulation():
    out = subprocess.run(
        [sys.executable, "-c",
         ("import sys; sys.path.insert(0, 'scripts');"
          "import caps_sim_guard;"
          "caps_sim_guard.refuse_if_simulated('bench_decode')")],
        capture_output=True, text=True, cwd=REPO, check=False,
        env={"MLX_OMARCHY_CAPS_SIM": "m3ultra-sim", "PATH": "/usr/bin:/bin"})
    assert out.returncode == 3
    assert "REFUSING" in out.stderr
    assert "bench_decode" in out.stderr


def test_guard_passes_when_unset_or_empty():
    for sim in ("", None):
        env = {"PATH": "/usr/bin:/bin"}
        if sim is not None:
            env["MLX_OMARCHY_CAPS_SIM"] = sim
        out = subprocess.run(
            [sys.executable, "-c",
             ("import sys; sys.path.insert(0, 'scripts');"
              "import caps_sim_guard;"
              "caps_sim_guard.refuse_if_simulated('bench_decode');"
              "print('ran')")],
            capture_output=True, text=True, cwd=REPO, check=False, env=env)
        assert out.returncode == 0 and out.stdout.strip() == "ran"

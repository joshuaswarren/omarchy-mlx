"""Regression: mlx preflight must use OMARCHY_MLX_PYTHON, not the shebang interpreter.

Run: python3 packaging/test_maclab_smoke.py (not python -m unittest packaging.*).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SMOKE = REPO / "packaging" / "omarchy-mlx-maclab-smoke.py"

CHILD_SHIM = """#!/usr/bin/env python3
import json
import sys

argv = sys.argv
if len(argv) >= 3 and argv[1] == "-c" and "mlx.core" in argv[2]:
    sys.exit(0)
if any("bench_decode" in part for part in argv):
    print(json.dumps({
        "engine": "bench_decode",
        "decode_tps": 2.0,
        "ids_sha256_16": "deadbeefdeadbeef",
    }))
    sys.exit(0)
sys.exit(2)
"""


class MaclabSmokeInterpreterTest(unittest.TestCase):
    def test_venv_has_mlx_probes_selected_interpreter(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            py = Path(td) / "python"
            py.write_text(CHILD_SHIM, encoding="utf-8")
            py.chmod(0o755)
            spec = spec_from_file_location("maclab_smoke", SMOKE)
            assert spec and spec.loader
            mod = module_from_spec(spec)
            spec.loader.exec_module(mod)
            self.assertTrue(mod._venv_has_mlx(str(py)))

    def test_parent_without_mlx_runs_bench_in_child(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            py = Path(td) / "python"
            py.write_text(CHILD_SHIM, encoding="utf-8")
            py.chmod(0o755)
            env = {**os.environ, "OMARCHY_MLX_PYTHON": str(py), "MLX_DISABLE_COMPILE": "1"}
            done = subprocess.run(
                [sys.executable, str(SMOKE), "--model", "/models/test"],
                env=env,
                capture_output=True,
                text=True,
                timeout=60,
                cwd=REPO,
                check=False,
            )
            self.assertEqual(done.returncode, 0, msg=done.stderr)
            out = json.loads(done.stdout.strip())
            self.assertTrue(out.get("available"))
            self.assertEqual(out.get("errors"), 0)
            self.assertEqual(out.get("ids_sha256_16"), "deadbeefdeadbeef")

    def test_nonfinite_decode_tps_fails_the_smoke_closed(self) -> None:
        # A zero-length decode window used to make the producer emit a bare
        # NaN literal (invalid strict JSON) and the smoke median swallow it.
        # The smoke gate must refuse instead of reporting a garbage median.
        shim = CHILD_SHIM.replace('"decode_tps": 2.0', '"decode_tps": float("nan")')
        with tempfile.TemporaryDirectory() as td:
            py = Path(td) / "python"
            py.write_text(shim, encoding="utf-8")
            py.chmod(0o755)
            env = {**os.environ, "OMARCHY_MLX_PYTHON": str(py), "MLX_DISABLE_COMPILE": "1"}
            done = subprocess.run(
                [sys.executable, str(SMOKE), "--model", "/models/test"],
                env=env,
                capture_output=True,
                text=True,
                timeout=60,
                cwd=REPO,
                check=False,
            )
            self.assertEqual(done.returncode, 1, msg=done.stderr)
            out = json.loads(done.stdout.strip())
            self.assertTrue(out.get("available"))
            self.assertEqual(out.get("errors"), 1)
            self.assertIn("no finite decode_tps", out.get("detail", ""))

    def test_mixed_finite_and_nonfinite_rates_median_is_finite(self) -> None:
        # One poisoned row must not poison the survivors' median: the first
        # call emits the legacy NaN literal, the next two are finite, and the
        # median must come out over the finite rows only.
        shim = CHILD_SHIM.replace(
            '"decode_tps": 2.0',
            '"decode_tps": (_state["calls"] == 0 and float("nan")) or (2.0 if _state["calls"] == 1 else 4.0)'
        ).replace(
            "import sys\n",
            "import sys\n_calls_path = __file__ + '.calls'\n"
            "try:\n    _n = int(open(_calls_path).read())\nexcept OSError:\n    _n = 0\n"
            "open(_calls_path, 'w').write(str(_n + 1))\n_state = {'calls': _n}\n"
        )
        with tempfile.TemporaryDirectory() as td:
            py = Path(td) / "python"
            py.write_text(shim, encoding="utf-8")
            py.chmod(0o755)
            env = {**os.environ, "OMARCHY_MLX_PYTHON": str(py), "MLX_DISABLE_COMPILE": "1"}
            done = subprocess.run(
                [sys.executable, str(SMOKE), "--model", "/models/test"],
                env=env,
                capture_output=True,
                text=True,
                timeout=60,
                cwd=REPO,
                check=False,
            )
            self.assertEqual(done.returncode, 0, msg=done.stderr)
            out = json.loads(done.stdout.strip())
            self.assertEqual(out.get("errors"), 0)
            self.assertEqual(out.get("decode_tps_median"), 3.0)


if __name__ == "__main__":
    unittest.main()

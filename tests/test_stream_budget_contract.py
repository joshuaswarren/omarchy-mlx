#!/usr/bin/env python3
"""Contract & optional live-runtime tests for Vulkan per-stream GPU load balancing.

Upstream API parity with ml-explore/mlx#5133:
  - mx.set_stream_budget(stream, budget_ms, period_ms)
  - mx.clear_stream_budget(stream)
  - mx.reset_stream_budget(stream)
  - mx.get_stream_usage(stream)

Offline tests always run (including on GPU-less Ubuntu CI).
Pass --require-runtime [--expected-rev SHA] to execute the live GPU test suite
(overlay/python/tests/test_stream_budget.py) and verify wheel provenance.
"""

from __future__ import annotations

import argparse
import ast
import os
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


class StreamBudgetContractTests(unittest.TestCase):
    def test_four_public_apis_declared_and_bound(self) -> None:
        patch = (ROOT / "patches/mlx-stream-budget.patch").read_text()
        for api in (
            "set_stream_budget",
            "clear_stream_budget",
            "reset_stream_budget",
            "get_stream_usage",
        ):
            self.assertIn("MLX_API ", patch)
            self.assertIn(f'"{api}"', patch, f"missing Python binding for {api}")
            self.assertIn(f"void {api}(" if api != "get_stream_usage" else f"double {api}(", patch)

        prep = (ROOT / "scripts/prepare-mlx.sh").read_text()
        self.assertIn("patches/mlx-stream-budget.patch", prep)

    def test_omarchy_vulkan_backend_wiring_present(self) -> None:
        eval_cpp = (ROOT / "overlay/mlx/backend/omarchy/eval.cpp").read_text()
        for sym in (
            "void set_stream_budget(",
            "void clear_stream_budget(",
            "void reset_stream_budget(",
            "double get_stream_usage(",
            "bool check_budget(",
            "void wait_for_budget(",
            "stream_budget_reached()",
        ):
            self.assertIn(sym, eval_cpp, f"missing {sym} in eval.cpp")

        enc_cpp = (ROOT / "overlay/mlx/backend/omarchy/encoder.cpp").read_text()
        self.assertIn("VK_QUERY_TYPE_TIMESTAMP", enc_cpp)
        self.assertIn("CmdWriteTimestamp", enc_cpp)
        self.assertIn("GetQueryPoolResults", enc_cpp)
        self.assertIn("monotonic_seconds", enc_cpp)
        self.assertIn("flush_deferred_signal_encoders", enc_cpp)

        dev_cpp = (ROOT / "overlay/mlx/backend/omarchy/device.cpp").read_text()
        self.assertIn("set_suppress_budget(true)", dev_cpp)
        self.assertIn("Device::join_completed_handlers()", dev_cpp)
        self.assertIn("any_stream_budget()", dev_cpp)

        cmake = (ROOT / "overlay/mlx/backend/omarchy/CMakeLists.txt").read_text()
        self.assertIn("stream_budget.cpp", cmake)

    def test_upstream_python_test_and_benchmark_present_in_patch(self) -> None:
        patch = (ROOT / "patches/mlx-stream-budget.patch").read_text()
        self.assertIn("+++ b/python/tests/test_stream_budget.py", patch)
        self.assertIn("+++ b/benchmarks/python/stream_budget_bench.py", patch)
        for method in (
            "def test_arguments",
            "def test_usage",
            "def test_pause",
            "def test_results",
            "def test_no_deadlock",
            "def test_monotonic_fallback_usage",
        ):
            self.assertIn(method, patch)

        for rel in (
            ".work/mlx/python/tests/test_stream_budget.py",
            ".work/mlx/benchmarks/python/stream_budget_bench.py",
        ):
            p = ROOT / rel
            if p.exists():
                ast.parse(p.read_text(), filename=rel)


def _run_live_runtime(expected_rev: str | None) -> int:
    sys.path.insert(0, str(ROOT / "scripts"))
    import mlx_provenance  # type: ignore

    prov = mlx_provenance.require_match()
    print(prov, flush=True)
    if expected_rev and expected_rev not in prov:
        raise SystemExit(
            f"FAIL CLOSED: wheel provenance {prov!r} lacks expected rev {expected_rev!r}"
        )

    test_file = ROOT / ".work/mlx/python/tests/test_stream_budget.py"
    if not test_file.exists():
        raise SystemExit("Run scripts/prepare-mlx.sh first so .work/mlx/python/tests/test_stream_budget.py exists")
    env = {
        **os.environ,
        "PYTHONPATH": f"{test_file.parent}:{os.environ.get('PYTHONPATH', '')}",
    }
    cmd = [sys.executable, str(test_file), "-v"]
    proc = subprocess.run(cmd, cwd=str(test_file.parent), env=env, timeout=180, check=False)
    return proc.returncode


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--require-runtime", action="store_true")
    parser.add_argument("--expected-rev", default=None)
    args, remaining = parser.parse_known_args()

    suite = unittest.defaultTestLoader.loadTestsFromTestCase(StreamBudgetContractTests)
    res = unittest.TextTestRunner(verbosity=2).run(suite)
    if not res.wasSuccessful():
        raise SystemExit(1)
    if args.require_runtime:
        raise SystemExit(_run_live_runtime(args.expected_rev))

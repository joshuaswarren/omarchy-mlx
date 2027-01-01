"""Offline unit, negative-control, and pinned-receipt tests for G51 Q4 gather."""
from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
BENCH = REPO / "scripts" / "bench_q4_gather.py"
VALIDATOR = REPO / "scripts" / "ci" / "g51_q4_gather_receipt.py"
RECEIPT_DIR = REPO / "receipts" / "2027-01-01-g51-m5-max-q4-gather-before"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


bench = _load("bench_q4_gather", BENCH)
gate = _load("g51_q4_gather_receipt", VALIDATOR)


def test_bench_self_test_passes():
    proc = subprocess.run([sys.executable, str(BENCH), "--self-test"],
                          capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    assert "bench_q4_gather self-test: ok" in proc.stdout


def test_validator_self_test_and_negative_controls():
    proc = subprocess.run(
        [sys.executable, str(VALIDATOR), "--self-test", "--negative-controls"],
        capture_output=True, text=True, check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "negative_controls=True" in proc.stdout


def test_bench_refuses_under_capability_simulation():
    env = dict(os.environ)
    env["MLX_OMARCHY_CAPS_SIM"] = "g17c"
    proc = subprocess.run(
        [sys.executable, str(BENCH), "--tokens", "1", "--reps", "1"],
        capture_output=True, text=True, env=env, check=False,
    )
    assert proc.returncode == 3
    assert "MLX_OMARCHY_CAPS_SIM" in proc.stderr


def test_validator_rejects_bool_nan_and_non_apple_device(tmp_path):
    for label, overrides in (
        ("bool_tps", {"summary": {"tokens_per_sec_median": True}}),
        ("non_apple", {"device": {"device_name": "AMD Radeon RX 9070",
                                  "driver_name": "radv", "driver_info": "Mesa"}}),
        ("bad_provenance", {"provenance": {"verified": "mismatch"}}),
        ("diverged_numerics", {"numerics": {"bit_exact_across_reps": False,
                                            "max_abs_diff": 0.0}}),
    ):
        d = tmp_path / label
        gate.make_synthetic_receipt(d, overrides=overrides)
        proc = subprocess.run(
            [sys.executable, str(VALIDATOR), "validate", "--allow-synthetic", str(d)],
            capture_output=True, text=True, check=False,
        )
        assert proc.returncode == gate.EXIT_MALFORMED, (label, proc.stdout, proc.stderr)


def test_compare_accepts_improvement_and_rejects_regression(tmp_path):
    ref_dir = tmp_path / "ref"
    fast_dir = tmp_path / "fast"
    slow_dir = tmp_path / "slow"
    gate.make_synthetic_receipt(ref_dir, tps=[200.0, 200.0, 200.0])
    gate.make_synthetic_receipt(fast_dir, tps=[220.0, 220.0, 220.0])
    gate.make_synthetic_receipt(slow_dir, tps=[180.0, 180.0, 180.0])

    ok = subprocess.run(
        [sys.executable, str(VALIDATOR), "compare", "--allow-synthetic",
         str(fast_dir / "receipt.json"), "--ref", str(ref_dir / "receipt.json"),
         "--max-regression-pct", "5"],
        capture_output=True, text=True, check=False,
    )
    assert ok.returncode == gate.EXIT_OK, ok.stderr

    reg = subprocess.run(
        [sys.executable, str(VALIDATOR), "compare", "--allow-synthetic",
         str(slow_dir / "receipt.json"), "--ref", str(ref_dir / "receipt.json"),
         "--max-regression-pct", "5"],
        capture_output=True, text=True, check=False,
    )
    assert reg.returncode == gate.EXIT_REGRESSION, reg.stderr


def test_committed_g51_before_receipt_validates():
    assert RECEIPT_DIR.is_dir(), f"missing committed receipt: {RECEIPT_DIR}"
    proc = subprocess.run(
        [sys.executable, str(VALIDATOR), "validate", str(RECEIPT_DIR)],
        capture_output=True, text=True, check=False,
    )
    assert proc.returncode == gate.EXIT_OK, proc.stderr
    assert "tokens/sec" in proc.stdout
    assert "GatherQmmQ4" in proc.stdout

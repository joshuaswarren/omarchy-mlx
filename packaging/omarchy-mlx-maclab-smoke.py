#!/usr/bin/env python3
"""Pinned MLX decode smoke for MacLab benchmark.mlx-decode (omarchy-maclab)."""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import subprocess
import sys
from pathlib import Path

CALLS = 3
TOKENS = 64
PROMPT = "The capital of France is"
SUITE = 1
DEFAULT_MODEL = os.environ.get("OMARCHY_MLX_MACLAB_MODEL")
HERE = Path(__file__).resolve().parent
BENCH = HERE.parent / "scripts" / "bench_decode.py"
if not BENCH.is_file():
    BENCH = Path("/usr/share/omarchy-mlx/scripts/bench_decode.py")
PY = os.environ.get("OMARCHY_MLX_PYTHON", "/usr/lib/omarchy-mlx/venv/bin/python")
if not os.access(PY, os.X_OK):
    PY = sys.executable


def _emit(unavailable: str) -> None:
    print(json.dumps({"available": False, "reason": unavailable}, sort_keys=True))
    raise SystemExit(2)


def _venv_has_mlx(py: str) -> bool:
    """True when the interpreter selected for bench_decode can import mlx."""
    try:
        done = subprocess.run(
            [py, "-c", "import mlx.core"],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return done.returncode == 0


def _run_once(model: str) -> dict:
    env = {**os.environ, "MLX_DISABLE_COMPILE": os.environ.get("MLX_DISABLE_COMPILE", "1")}
    cmd = [
        PY, str(BENCH), "--model", model, "--prompt", PROMPT,
        "--tokens", str(TOKENS), "--temp", "0", "--warmup-tokens", "0",
    ]
    done = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=600, check=False)
    if done.returncode == 4:
        _emit("decode benchmark refused (likely OOM)")
    if done.returncode == 3:
        _emit("decode benchmark refused (provenance)")
    if done.returncode == 2:
        _emit("decode benchmark refused (bad environment)")
    if done.returncode != 0:
        line = (done.stderr or done.stdout or "").strip().splitlines()[-1:] or ["unknown"]
        print(json.dumps({"available": True, "errors": 1, "detail": line[0][:200]}, sort_keys=True))
        raise SystemExit(1)
    for raw in reversed((done.stdout or "").splitlines()):
        raw = raw.strip()
        if raw.startswith("{") and '"engine"' in raw:
            row = json.loads(raw)
            if row.get("engine") == "bench_decode":
                return row
    raise SystemExit(1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        print("omarchy-mlx-maclab-smoke self-test ok")
        raise SystemExit(0)
    model = args.model
    if not model:
        _emit("no model path (set OMARCHY_MLX_MACLAB_MODEL or pass --model)")
    if not BENCH.is_file():
        _emit("bench_decode.py is not installed with this package")
    if not _venv_has_mlx(PY):
        _emit("mlx is not importable in the selected Python")
    rows = [_run_once(model) for _ in range(CALLS)]
    digests = {r["ids_sha256_16"] for r in rows}
    if len(digests) != 1:
        print(json.dumps({"available": True, "errors": 1, "detail": "ids_sha256_16 differ across runs"}, sort_keys=True))
        raise SystemExit(1)
    # A row whose decode rate is missing or non-finite (older producers
    # emitted a bare NaN literal for a zero-length decode window) must not
    # reach the median: NaN compares false against every bound, so the
    # smoke receipt would report a garbage number instead of failing.
    rates = []
    for r in rows:
        tps = r.get("decode_tps")
        if isinstance(tps, bool) or not isinstance(tps, (int, float)):
            continue
        if not math.isfinite(tps):
            continue
        rates.append(float(tps))
    if not rates:
        print(json.dumps({"available": True, "errors": 1,
                          "detail": "no finite decode_tps across runs"},
                         sort_keys=True))
        raise SystemExit(1)
    out = {
        "available": True,
        "model": model,
        "suite": SUITE,
        "tokens": TOKENS,
        "calls": CALLS,
        "decode_tps_median": round(statistics.median(rates), 4),
        "ids_sha256_16": rows[0]["ids_sha256_16"],
        "errors": 0,
    }
    print(json.dumps(out, sort_keys=True))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Run and grade just the M5 Max NVMe category (Python 3.11+).

Use docs/parity-benchmark-runbooks.md through staging the pinned tools on
both boots, including localbench on macOS. Use a fresh BASE on the internal
NVMe each time. Reserve the same Mac and pair label, on AC at half brightness;
select balanced on Linux. fio 3.43 uses one disposable 8 GiB file for 1 MiB
sequential and 4 KiB random reads and writes (32 jobs, 30 s per direction).

    ./nvme.py macos "$BASE"        # then copy macos/ without symlinks
    ./nvme.py omarchy "$BASE"      # with macos/ in this boot's BASE
    ./nvme.py score "$BASE"        # replay both captures, no fio or downloads

Exit 0: captured macOS or the geometric mean of the four Omarchy/macOS
rate ratios reached 112.3%. 1: measured miss.
2: invalid inputs, failed or incomplete run. Keep the capture tree private.
"""

import argparse
import datetime
import fcntl
import hashlib
import json
import math
import os
import platform
import signal
import subprocess
import tempfile
from decimal import Decimal, DecimalException
from fractions import Fraction
from pathlib import Path

import maclab
import run
from parity_gate import M4_TARGETS, unique_keys

MANIFEST = "7beba43b91374fd04239ec2b9229ae7cfc1e7ffddaea0963482506f8226d53dd"
METRICS = run.GROUPS["NVMe"]
TARGET = M4_TARGETS["NVMe"]
UNITS = {k: "MB/s" if k.startswith("fio-seq-") else "kIOPS" for k in METRICS}


def linux(base, out, log):
    run.check_host(base)
    bench = base / "omarchy-maclab/internal/agent/tests/bench"
    raw = (bench / "sets/bench-4.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != MANIFEST:
        raise ValueError("wrong bench-4 manifest")
    spec = json.loads(raw)
    lab = maclab.runner((bench / "bench.py").read_bytes())
    metrics = lab.selected(spec, "full", METRICS)
    cache = base / "artifacts"
    maclab.prepare(cache, spec, metrics, offline=True)
    host = lab.Host()
    if not host.which("fincore"):
        raise ValueError("fincore is required to verify direct I/O")
    conditions = run.conditions(lab, host)
    conditions["set"] = spec["set"]
    check_conditions(conditions, "omarchy")
    run.save(out / "bench-conditions.json", conditions)
    rows = []
    # One context: fio fills once, then reuses the file for the 1 MiB passes
    # and both 32 x 256 MiB 4 KiB jobs. The pinned runner parses fio JSON,
    # checks fincore after each job and removes the scratch file in finally.
    with tempfile.TemporaryDirectory(dir=base) as work:
        ctx = lab.Ctx(host, spec, cache, Path(work), log=log)
        try:
            lab.run_list(metrics, ctx, cool=lab.cool_down, out=rows)
        finally:
            run.save(out / "bench.json", rows)


def macos(base, out, log):
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        raise ValueError("requires native arm64 macOS on the M5 Max")
    for cmd, expected in [
        (["sysctl", "-n", "hw.model"], "Mac17,11"),
        (["sw_vers", "-productVersion"], "27.2.1"),
    ]:
        if subprocess.check_output(cmd, text=True, timeout=10).strip() != expected:
            raise ValueError(f"expected {expected}")
    (out / "artifacts").symlink_to(base / "artifacts")
    cmd = [base / "localbench", out, *METRICS]
    with (base / "macos/assets.json").open() as assets:
        subprocess.run(
            cmd, stdin=assets, stdout=log, stderr=log, timeout=3660, check=True
        )


def capture(base, side):
    if os.geteuid() == 0 or ":" in str(base):
        raise ValueError(
            "use the desktop user and a scratch path without fio filename separators"
        )
    out = base / side / "nvme"
    with open("/tmp/m1-gpu.lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        out.mkdir(mode=0o700)
        with (out / "command.log").open("x") as log:
            runner = macos if side == "macos" else linux
            runner(base, out, log)
        rates = read_rates(out, side)
        (out / "complete").write_text(
            datetime.datetime.now(datetime.UTC).isoformat() + "\n"
        )
        return rates


def check_conditions(c, side):
    busy = c["cpu_busy_percent"]
    if (
        c.get("refused")
        or c["on_ac"] is not True
        or type(busy) not in (Decimal, int, float)
        or not 0 <= busy <= 5
        or c["backlight_percent"] != 50
        or (side == "macos" and c["low_power_mode"] is not False)
        or (side == "omarchy" and c["power_profile"] != "balanced")
    ):
        raise ValueError(f"invalid {side} benchmark conditions")


def read_json(path):
    with path.open() as stream:
        return json.load(
            stream,
            parse_float=Decimal,
            parse_int=Decimal,
            object_pairs_hook=unique_keys,
        )


def read_rates(out, side):
    check_conditions(read_json(out / "bench-conditions.json"), side)
    rows = read_json(out / "bench.json")
    if not isinstance(rows, list) or sorted(r["metric"] for r in rows) != sorted(
        METRICS
    ):
        raise ValueError(f"{side}: expected exactly four distinct fio metrics")
    rates = {}
    for row in rows:
        name, value = row["metric"], row["value"]
        if (
            row["reason"] is not None
            or row["set"] != "bench-4"
            or row["category"] != "Storage"
            or row["version"] != "3.43"
            or row["unit"] != UNITS[name]
            or row["higher_is_better"] is not True
            or row.get("api") is not None
            or not isinstance(value, Decimal)
            or not 0 < float(value) < math.inf
        ):
            raise ValueError(
                f"{side}: invalid {name} ({row['reason'] or 'check metric and rate'})"
            )
        rates[name] = value
    return rates


def identity(folder):
    pair, source, revision = (
        (folder / key).read_text().strip() for key in ("pair", "source", "maclab")
    )
    if not pair or not source or revision != maclab.COMMIT:
        raise ValueError(f"missing pair/source or wrong Mac Lab revision in {folder}")
    return pair, source


def replay(folder):
    out = folder / "nvme"
    if not (out / "complete").is_file():
        raise ValueError(f"incomplete capture: {out}")
    return read_rates(out, folder.name)


def grade(mac, linux):
    # Compare the product to the fourth power, without rounding the ratios
    # or the geometric mean. In particular, equality must pass.
    product = math.prod(Fraction(linux[k]) / Fraction(mac[k]) for k in METRICS)
    passed = product >= (Fraction(TARGET) / 100) ** len(METRICS)
    score = 100 * (Decimal(product.numerator) / product.denominator).sqrt().sqrt()
    for k in METRICS:
        print(
            f"{k} ({UNITS[k]}): macOS={mac[k]} Omarchy={linux[k]} ({100 * linux[k] / mac[k]:.4f}%)"
        )
    display = f"{score:.6f}" if passed or round(score, 6) < TARGET else str(score)
    print(f"{'PASS' if passed else 'FAIL'} NVMe: M5 Max={display}%, target={TARGET}%")
    return 0 if passed else 1


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("action", choices=("macos", "omarchy", "score"))
    parser.add_argument("base", type=Path, help="private runbook BASE directory")
    args = parser.parse_args()
    base = args.base.resolve()
    try:
        key = identity(base / "macos")
        if args.action == "macos":
            for metric, value in capture(base, "macos").items():
                print(metric, value, UNITS[metric])
            return 0
        if identity(base / "omarchy") != key:
            raise ValueError("macOS and Omarchy pair or source mismatch")
        mac = replay(base / "macos")
        linux = (
            capture(base, "omarchy")
            if args.action == "omarchy"
            else replay(base / "omarchy")
        )
        return grade(mac, linux)
    except (
        OSError,
        KeyError,
        TypeError,
        ValueError,
        DecimalException,
        subprocess.SubprocessError,
    ) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    raise SystemExit(main())

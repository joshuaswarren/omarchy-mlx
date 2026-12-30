#!/usr/bin/env python3
"""Measure M5 Max Linux STREAM Triad and Copy and compare with M4 macOS (Python 3.11+).

Reserve an idle M5 Max as in docs/parity-benchmark-runbooks.md, RAM.
Use AC, only the internal display at 50% and the balanced power profile.
From a clean checkout, as the desktop user:

    BASE=$(mktemp -d /var/tmp/stream.XXXXXXXX)
    python3 benchmarks/par-m5/stream.py prepare "$BASE"
    timeout -k 30 2700 python3 benchmarks/par-m5/stream.py capture "$BASE"
    python3 benchmarks/par-m5/stream.py score "$BASE" > stream.json

Only prepare needs network access. capture runs the pinned Mac Lab bench-4
STREAM 5.10 build offline. Keep command.log private. For score, copy the M4
runbook's macos/{platform.txt,maclab,ram/} into BASE first (use Apple M4 in
place of the M5 hardware checks on the reference Mac). This cross-chip result
is not the same-machine parity.json. Exit 1 means a measured miss, 2 invalid
input. Both kernels are throughput in GB/s, higher is better.
"""

import argparse
import datetime
import hashlib
import json
import math
import platform
import re
import signal
import subprocess
import tempfile
from decimal import Decimal, DecimalException
from fractions import Fraction
from pathlib import Path

import maclab
import run
from parity_gate import M4_TARGETS

METRICS = run.GROUPS["RAM"]
UNITS = dict.fromkeys(METRICS, "GB/s")
TARGET = M4_TARGETS["RAM"]


def provenance():
    here = Path(__file__).resolve().parent

    def output(*cmd):
        return subprocess.check_output(cmd, cwd=here, text=True, timeout=10).strip()

    if output("git", "status", "--porcelain", "--", "."):
        raise ValueError("capture from a clean benchmark checkout")
    return {
        "chip": "Apple M5 Max",
        "kernel": platform.release(),
        "source": output("git", "rev-parse", "HEAD"),
        "maclab": maclab.COMMIT,
        "command": "python3 benchmarks/par-m5/stream.py capture <base>",
    }


def capture(base, lab, spec, metrics):
    host = lab.Host()
    if host.cpus() != 18:
        raise ValueError("requires all 18 CPU cores")
    info = provenance()
    out = base / "omarchy/ram"
    try:
        lock = host.lock("tmp/m1-gpu.lock")
    except lab.Refused as exc:
        raise ValueError("another benchmark holds the GPU lock") from exc
    with lock, tempfile.TemporaryDirectory(dir=base) as work:
        conditions = run.conditions(lab, host)
        conditions["set"] = spec["set"]
        maclab.check_conditions(conditions, "omarchy")
        out.mkdir(mode=0o700, parents=True)
        run.save(out / "bench-conditions.json", conditions)
        before = lab.cpu_temp(host)
        rows = []
        with (out / "command.log").open("x") as log:
            ctx = lab.Ctx(host, spec, base / "artifacts", Path(work), log=log)
            lab.run_list(metrics, ctx, cool=lab.cool_down, out=rows)
        run.save(out / "bench.json", rows)
        if not run.complete(metrics, rows):
            raise ValueError("incomplete RAM run; inspect bench.json and private command.log")
        info.update(
            temp_c_before=before,
            temp_c_after=lab.cpu_temp(host),
            bench_sha256=hashlib.sha256((out / "bench.json").read_bytes()).hexdigest(),
        )
        run.save(out / "ram.json", info)
        (out / "complete").write_text(datetime.datetime.now(datetime.UTC).isoformat() + "\n")
        print(json.dumps({r["metric"]: r["value"] for r in rows}))


def positive(value):
    return isinstance(value, Decimal) and math.isfinite(value) and float(value) > 0


def rates(folder):
    side = folder.name
    out = folder / "ram"
    if not (out / "complete").is_file():
        raise ValueError(f"incomplete {side} capture")
    maclab.check_conditions(maclab.read_json(out / "bench-conditions.json"), side)
    rows = maclab.read_json(out / "bench.json")
    if sorted(r["metric"] for r in rows) != sorted(METRICS):
        raise ValueError(f"{side}: expected exactly two distinct STREAM metrics")
    for row in rows:
        expected = {
            "set": "bench-4",
            "category": "Memory",
            "version": "5.10",
            "unit": UNITS[row["metric"]],
        }
        # The Linux runner writes "api": null; the macOS runner omits the empty
        # field. STREAM declares no api on either side, so both mean none.
        if (
            any(row[k] != v for k, v in expected.items())
            or row.get("api") is not None
            or row["higher_is_better"] is not True
            or row["reason"] is not None
            or not positive(row["value"])
        ):
            raise ValueError(f"{side}: invalid result for {row['metric']}")
    return {r["metric"]: r["value"] for r in rows}


def reference_rates(mac):
    platform_info = (mac / "platform.txt").read_text()
    if (
        not re.search(r"^ProductVersion:[ \t]*27\.2\.1$", platform_info, re.MULTILINE)
        or "machdep.cpu.brand_string: Apple M4" not in platform_info.splitlines()
        or (mac / "maclab").read_text().strip() != maclab.COMMIT
    ):
        raise ValueError("expected the pinned Apple M4 macOS capture")
    return rates(mac)


def score(base):
    mac = base / "macos"
    linux = base / "omarchy"
    reference = reference_rates(mac)
    measured = rates(linux)
    path = linux / "ram/ram.json"
    info = maclab.read_json(path)
    if (
        info["chip"] != "Apple M5 Max"
        or info["maclab"] != maclab.COMMIT
        or not re.fullmatch("[0-9a-f]{40}", info["source"])
        or not re.fullmatch(r"[\w.+-]+", info["kernel"])
        or info["bench_sha256"]
        != hashlib.sha256((linux / "ram/bench.json").read_bytes()).hexdigest()
    ):
        raise ValueError("expected matching M5 Max STREAM and benchmark captures")
    product = math.prod(Fraction(measured[k]) / Fraction(reference[k]) for k in METRICS)
    passed = product >= (Fraction(TARGET) / 100) ** len(METRICS)
    return {
        "chip": info["chip"],
        "os": "Linux",
        "kernel": info["kernel"],
        "source": info["source"],
        "maclab": maclab.COMMIT,
        "macos_version": "27.2.1",
        "units": UNITS,
        "reference_sha256": hashlib.sha256((mac / "ram/bench.json").read_bytes()).hexdigest(),
        "bench_sha256": info["bench_sha256"],
        "m4_macos": {k: float(v) for k, v in reference.items()},
        "m5_max_linux": {k: float(v) for k, v in measured.items()},
        "ram_percent": float(100 * (Decimal(product.numerator) / product.denominator).sqrt()),
        "target_percent": float(TARGET),
        "passed": passed,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("action", choices=("prepare", "capture", "score"))
    parser.add_argument("base", type=Path)
    args = parser.parse_args(argv)
    base = args.base.resolve()
    try:
        if args.action == "score":
            receipt = score(base)
            print(json.dumps(receipt, allow_nan=False, indent=2))
            return 0 if receipt["passed"] else 1
        offline = args.action == "capture"
        if offline:
            run.check_host(base)
        cache = base / "artifacts"
        lab, spec = maclab.load(cache, offline, maclab.BENCH4)
        metrics = lab.selected(spec, "full", METRICS)
        maclab.prepare(cache, spec, metrics, offline)
        if offline:
            capture(base, lab, spec, metrics)
        return 0
    except (
        OSError,
        KeyError,
        ValueError,
        TypeError,
        DecimalException,
        OverflowError,
        subprocess.SubprocessError,
    ) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    raise SystemExit(main())

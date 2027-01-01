#!/usr/bin/env python3
"""Measure M5 Max Linux STREAM Triad and Copy and grade against macOS (Python 3.11+).

For G41, follow docs/parity-benchmark-runbooks.md on both boots of the
same idle M5 Max. Use the runbook's BASE and retain pair, source and maclab
on each side. On macOS run `measure ram stream-triad stream-copy`. Copy
the verified macos/ directory into the Linux BASE. On Linux use AC, only
the internal display at 50% and the balanced power profile. If both runbook
captures and their SHA256SUMS already exist, run only the grade command.
Otherwise, from a clean checkout as the desktop user, replace the Linux RAM
step with prepare and capture:

    python3 benchmarks/par-m5/stream.py prepare "$BASE"
    timeout -k 30 2700 python3 benchmarks/par-m5/stream.py capture "$BASE"
    python3 benchmarks/par-m5/stream.py grade "$BASE" > stream.txt

Only prepare uses the network. Grade passes if Copy AND Triad each reach
98.8% of their own macOS rate. Keep the printed receipt, not the raw logs.

For G04, run `python3 benchmarks/par-m5/stream.py gate "$BASE"` on the Linux
capture alone. Publish only omarchy/ram/{bench.json,bench-conditions.json,
ram.json,complete} under receipts/m5-max-stream/ with the original timestamp.
Both rates must reach 85% of the M5 Max spec in config.json (see
docs/m5-max-baseline.md) within the last seven days.

The separate `score` action compares with an M4 macOS reference, not this
same-machine pair. It takes macos/{platform.txt,maclab,ram/} from the M4
and retains the geometric-mean exit status. Keep command.log private.
Exit 1 means a measured miss, 2 invalid input. Rates are decimal GB/s.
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
CONFIG = Path(__file__).with_name("config.json")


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


def reference_rates(mac, chip):
    platform_info = (mac / "platform.txt").read_text()
    required = {f"machdep.cpu.brand_string: Apple {chip}"}
    if chip == "M5 Max":
        required.update({"hw.model: Mac17,11", "hw.physicalcpu: 18", "hw.memsize: 137438953472"})
    if (
        not re.search(r"^ProductVersion:[ \t]*27\.2\.1$", platform_info, re.MULTILINE)
        or not required.issubset(platform_info.splitlines())
        or (mac / "maclab").read_text().strip() != maclab.COMMIT
    ):
        raise ValueError(f"expected the pinned Apple {chip} macOS capture")
    return rates(mac)


def linux_capture(linux):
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
    return measured, info


def gate(base, now):
    linux = base / "omarchy"
    marker = linux / "ram/complete"
    if not marker.is_file():
        raise ValueError(f"missing M5 Max STREAM receipt: {marker}")
    completed = datetime.datetime.fromisoformat(marker.read_text().strip())
    if completed.tzinfo is None or completed > now:
        raise ValueError(
            "expected a timezone-aware STREAM completion time not in the future"
        )
    if now - completed > datetime.timedelta(days=7):
        raise ValueError(
            f"stale M5 Max STREAM receipt: {completed.isoformat()} is over 7 days old"
        )

    measured, info = linux_capture(linux)
    spec = maclab.read_json(CONFIG)["m5_max"]["ram_spec_gb_s"]
    if not positive(spec):
        raise ValueError("expected a positive M5 Max ram_spec_gb_s in config.json")
    floor = spec * Decimal("0.85")
    print(
        f"STREAM completed={completed.isoformat()} source={info['source']} "
        f"kernel={info['kernel']} bench_sha256={info['bench_sha256']}"
    )
    passed = True
    for metric, rate in measured.items():
        ok = rate >= floor
        passed &= ok
        print(
            f"{'PASS' if ok else 'FAIL'} M5 Max {metric}: {rate} GB/s; "
            f"minimum {floor} GB/s (85% of {spec} GB/s)"
        )
    return passed


def kernel_grades(measured, reference, chip):
    for key in METRICS:
        passed = Fraction(measured[key]) * 100 >= Fraction(TARGET) * Fraction(reference[key])
        name = key.removeprefix("stream-").title()
        line = (
            f"{'PASS' if passed else 'FAIL'} STREAM {name}: M5 Max Linux {measured[key]} GB/s "
            f"{'>=' if passed else '<'} {TARGET}% of {chip} macOS {reference[key]} GB/s"
        )
        yield passed, line


def check_runbook(side):
    # `measure` writes a manifest instead of capture's ram.json. Only read
    # the files used for grading, never arbitrary paths from the manifest.
    manifest = (side / "SHA256SUMS").read_text().splitlines()
    files = (
        "pair", "source", "maclab", "platform.txt",
        "ram/bench.json", "ram/bench-conditions.json", "ram/complete",
    )
    hashes = {}
    for name in files:
        hashes[name] = hashlib.sha256((side / name).read_bytes()).hexdigest()
        if f"{hashes[name]}  {name}" not in manifest:
            raise ValueError(f"{side.name}: missing or mismatched checksum for {name}")
    return hashes["ram/bench.json"]


def grade(base):
    mac, linux = base / "macos", base / "omarchy"
    reference = reference_rates(mac, "M5 Max")
    pair = (mac / "pair").read_text().strip()
    if not pair or pair != (linux / "pair").read_text().strip():
        raise ValueError("unmatched STREAM pair")
    source = (mac / "source").read_text().strip()
    if (
        not re.fullmatch("[0-9a-f]{40}", source)
        or (linux / "source").read_text().strip() != source
        or (linux / "maclab").read_text().strip() != maclab.COMMIT
    ):
        raise ValueError("unmatched STREAM source or Mac Lab revision")

    reference_hash = check_runbook(mac)
    platform_info = (linux / "platform.txt").read_text().splitlines()
    if (
        not {"apple,k114c", "apple,t6050", "18"}.issubset(platform_info)
        or not re.fullmatch(r"[\w.+-]+", platform_info[0])
        or not any("G17C B1" in line for line in platform_info)
    ):
        raise ValueError("expected M5 Max Linux runbook platform")
    kernel = platform_info[0]
    if (linux / "ram/ram.json").exists():
        measured, info = linux_capture(linux)
        if info["source"] != source or info["kernel"] != kernel:
            raise ValueError("STREAM capture does not match pair source or kernel")
        linux_hash = info["bench_sha256"]
    else:
        linux_hash = check_runbook(linux)
        measured = rates(linux)

    grades = list(kernel_grades(measured, reference, "M5 Max"))
    print(f"STREAM 5.10 bench-4 | source={source} kernel={kernel} macOS=27.2.1")
    print(f"maclab={maclab.COMMIT} linux_sha256={linux_hash} macos_sha256={reference_hash}")
    for _, line in grades:
        print(line)
    return 0 if all(passed for passed, _ in grades) else 1


def score(base):
    mac, linux = base / "macos", base / "omarchy"
    reference = reference_rates(mac, "M4")
    measured, info = linux_capture(linux)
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
        "kernel_grades": [line for _, line in kernel_grades(measured, reference, "M4")],
        "ram_percent": float(100 * (Decimal(product.numerator) / product.denominator).sqrt()),
        "target_percent": float(TARGET),
        "passed": passed,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("action", choices=("prepare", "capture", "gate", "grade", "score"))
    parser.add_argument("base", type=Path)
    args = parser.parse_args(argv)
    base = args.base.resolve()
    try:
        if args.action == "gate":
            return 0 if gate(base, datetime.datetime.now(datetime.UTC)) else 1
        if args.action == "grade":
            return grade(base)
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

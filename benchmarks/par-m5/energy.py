#!/usr/bin/env python3
"""Measure whole-system M5 Max Linux power and compare with M4 macOS (Python 3.11+).

Reserve an idle M5 Max as in docs/parity-benchmark-runbooks.md, Energy.
Use AC and a settled battery (at its charge limit, so the pack draws and
delivers no current), only the internal display at 50% and balanced power.
Leave the screen on. From a clean checkout, as the desktop user:

    BASE=$(mktemp -d /var/tmp/energy.XXXXXXXX)
    python3 benchmarks/par-m5/energy.py prepare "$BASE"
    timeout -k 30 2700 python3 benchmarks/par-m5/energy.py capture "$BASE"
    python3 benchmarks/par-m5/energy.py score "$BASE" > energy.json

Only prepare needs network access. capture runs offline and saves the PSTR
samples in omarchy/energy/power.json. Keep command.log private. For score,
copy the M4 runbook's macos/{platform.txt,maclab,energy/} into BASE first
(use Apple M4 in place of the M5 hardware checks on the reference Mac).
This cross-chip result is not the same-machine parity.json. Exit 1 means a
measured miss, 2 invalid input. Score costs are idle W and fixed-task J.
"""

import argparse
import datetime
import hashlib
import json
import math
import platform
import re
import signal
import statistics
import subprocess
import tempfile
from decimal import Decimal, DecimalException
from fractions import Fraction
from pathlib import Path

import maclab
import run
from parity_gate import M4_TARGETS

METRICS = run.GROUPS["Energy"]
UNITS = dict(zip(METRICS, ("W", "J", "J"), strict=True))
TARGET = M4_TARGETS["Energy"]


def measure(lab, ctx, metrics):
    # bench.json seconds includes decoder setup. Keep the actual 1 Hz samples
    # used for joules instead of dividing by that longer wall-clock interval.
    watts = lab.watts
    samples = {}
    rows = []

    def record(host, rel):
        value = watts(host, rel)
        if value is not None:
            window.append(value)
        return value

    lab.watts = record
    try:
        for metric in metrics:
            window = []
            lab.run_list([metric], ctx, cool=lab.cool_down, out=rows)
            # power_sensor probes once before each timed window.
            samples[metric["id"]] = window[1:]
    finally:
        lab.watts = watts
    return rows, samples


# Current into or out of the battery is what contaminates a whole-machine PSTR
# reading, so the gate reads the battery's power channel rather than trusting the
# coarse `status` word. The 14-inch M5 Max sets charge_control_end_threshold=80
# and therefore never reports "Full"; while it charges, power_now reads about
# 21.8 W, which is exactly the error this rejects. At the limit the pack settles
# and power_now falls to zero.
SETTLED_BATTERY_W = 0.5


def battery_watts(host, path):
    """Magnitude of battery power in watts, or None when no channel is readable."""
    # power_now is microwatts. Fall back to current_now (microamps) times
    # voltage_now (microvolts) when the pack exposes no power channel. Direction
    # does not matter: charging and discharging contaminate a PSTR reading alike.
    raw = host.read(f"{path}/power_now")
    if raw is not None:
        try:
            return abs(int(raw)) / 1e6
        except (TypeError, ValueError):
            return None
    amps, volts = host.read(f"{path}/current_now"), host.read(f"{path}/voltage_now")
    try:
        return abs(int(amps)) * abs(int(volts)) / 1e12
    except (TypeError, ValueError):
        return None


def check_power(lab, host):
    batteries, mains = lab.supplies(host)
    if not any(mains) or len(batteries) != 1:
        raise ValueError("requires AC with one non-charging, non-discharging battery")
    watts = battery_watts(host, batteries[0])
    if watts is None or watts > SETTLED_BATTERY_W:
        raise ValueError(
            f"battery must be settled (at or under {SETTLED_BATTERY_W} W); "
            f"charge it to its limit or wait for the pack to stop moving"
        )
    active = [p for p in host.glob("sys/class/drm/card*-*/status") if host.read(p) == "connected"]
    if len(active) != 1 or "-eDP-" not in active[0]:
        raise ValueError("use only the internal display")


def provenance():
    here = Path(__file__).resolve().parent

    def output(*cmd):
        return subprocess.check_output(cmd, cwd=here, text=True, timeout=10).strip()

    if output("git", "status", "--porcelain", "--", "."):
        raise ValueError("capture from a clean benchmark checkout")
    ffmpeg = output("ffmpeg", "-version").partition("\n")[0]
    if not re.match(r"ffmpeg version (?:n)?9\.1\b", ffmpeg):
        raise ValueError("requires FFmpeg 9.1")
    firmware = Path("/proc/device-tree/chosen/apple,firmware-version")
    return {
        "chip": "Apple M5 Max",
        "kernel": platform.release(),
        "source": output("git", "rev-parse", "HEAD"),
        "maclab": maclab.COMMIT,
        "ffmpeg": ffmpeg,
        "mesa": output("pacman", "-Q", "mesa-aurora"),
        "firmware_dt_hex": firmware.read_bytes().hex() if firmware.is_file() else None,
        "command": "python3 benchmarks/par-m5/energy.py capture <base>",
    }


def capture(base, lab, spec, metrics):
    host = lab.Host()
    if host.cpus() != 18:
        raise ValueError("requires all 18 CPU cores")
    power = provenance()
    out = base / "omarchy/energy"
    try:
        lock = host.lock("tmp/m1-gpu.lock")
    except lab.Refused as exc:
        raise ValueError("another benchmark holds the GPU lock") from exc
    with lock, tempfile.TemporaryDirectory(dir=base) as work:
        check_power(lab, host)
        conditions = run.conditions(lab, host)
        conditions["set"] = spec["set"]
        maclab.check_conditions(conditions, "omarchy")
        out.mkdir(mode=0o700, parents=True)
        run.save(out / "bench-conditions.json", conditions)
        before = lab.cpu_temp(host)
        with (out / "command.log").open("x") as log:
            ctx = lab.Ctx(host, spec, base / "artifacts", Path(work), log=log)
            rows, samples = measure(lab, ctx, metrics)
        run.save(out / "bench.json", rows)
        if not run.complete(metrics, rows):
            raise ValueError("incomplete Energy run; inspect bench.json and private command.log")
        check_power(lab, host)
        power.update(
            samples_w=samples,
            temp_c_before=before,
            temp_c_after=lab.cpu_temp(host),
            bench_sha256=hashlib.sha256((out / "bench.json").read_bytes()).hexdigest(),
            mean_watts={k: statistics.fmean(v) for k, v in samples.items()},
        )
        run.save(out / "power.json", power)
        (out / "complete").write_text(datetime.datetime.now(datetime.UTC).isoformat() + "\n")
        print(json.dumps(power["mean_watts"]))


def positive(value):
    return isinstance(value, Decimal) and math.isfinite(value) and float(value) > 0


def costs(folder):
    side = folder.name
    out = folder / "energy"
    if not (out / "complete").is_file():
        raise ValueError(f"incomplete {side} capture")
    maclab.check_conditions(maclab.read_json(out / "bench-conditions.json"), side)
    rows = maclab.read_json(out / "bench.json")
    if sorted(r["metric"] for r in rows) != sorted(METRICS):
        raise ValueError(f"{side}: expected exactly three Power metrics")
    api = "smc-power" if side == "macos" else "macsmc-hwmon"
    for row in rows:
        name = row["metric"]
        expected = {
            "set": "bench-4",
            "category": "Power",
            "version": "1",
            "api": api,
            "unit": UNITS[name],
        }
        if (
            any(row[k] != v for k, v in expected.items())
            or row["higher_is_better"] is not False
            or row["reason"] is not None
            or not positive(row["value"])
        ):
            raise ValueError(f"{side}: invalid result for {name}")
    return {r["metric"]: r["value"] for r in rows}


def check_window(name, count, watts, cost):
    if name == "power-idle":
        if not 30 <= count <= 60 or round(watts, 3) != cost:
            raise ValueError("idle samples disagree with bench.json")
        return
    # At 1 Hz, n valid samples require >= n seconds. Mac Lab requires
    # floor(seconds / 2) <= n and rounds joules to three decimal places.
    if not round(watts * count, 3) <= cost <= round(watts * (2 * count + 2), 3):
        raise ValueError(f"{name}: sample count and watts disagree with joules")


def mean_watts(power, measured):
    means = {}
    for name in METRICS:
        values = power["samples_w"][name]
        if not isinstance(values, list) or not all(positive(v) and v < 1000 for v in values):
            raise ValueError(f"invalid PSTR readings for {name}")
        means[name] = statistics.fmean(values)
        if means[name] != float(power["mean_watts"][name]):
            raise ValueError(f"{name}: mean watts disagree with PSTR readings")
        check_window(name, len(values), means[name], float(measured[name]))
    return means


def reference_costs(mac):
    platform_info = (mac / "platform.txt").read_text()
    if (
        not re.search(r"^ProductVersion:[ \t]*27\.2\.1$", platform_info, re.MULTILINE)
        or "machdep.cpu.brand_string: Apple M4" not in platform_info.splitlines()
        or (mac / "maclab").read_text().strip() != maclab.COMMIT
    ):
        raise ValueError("expected the pinned Apple M4 macOS capture")
    return costs(mac)


def score(base):
    mac = base / "macos"
    linux = base / "omarchy"
    reference = reference_costs(mac)
    measured = costs(linux)
    path = linux / "energy/power.json"
    power = maclab.read_json(path)
    if (
        power["chip"] != "Apple M5 Max"
        or power["maclab"] != maclab.COMMIT
        or not re.fullmatch("[0-9a-f]{40}", power["source"])
        or not re.fullmatch(r"[\w.+-]+", power["kernel"])
        or power["bench_sha256"]
        != hashlib.sha256((linux / "energy/bench.json").read_bytes()).hexdigest()
    ):
        raise ValueError("expected matching M5 Max power and benchmark captures")
    means = mean_watts(power, measured)
    product = math.prod(Fraction(reference[k]) / Fraction(measured[k]) for k in METRICS)
    passed = product >= (Fraction(TARGET) / 100) ** len(METRICS)
    return {
        "chip": power["chip"],
        "os": "Linux",
        "kernel": power["kernel"],
        "source": power["source"],
        "maclab": maclab.COMMIT,
        "macos_version": "27.2.1",
        "units": UNITS,
        "reference_sha256": hashlib.sha256((mac / "energy/bench.json").read_bytes()).hexdigest(),
        "power_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "m4_macos": {k: float(v) for k, v in reference.items()},
        "m5_max_linux": {k: float(v) for k, v in measured.items()},
        "mean_watts": means,
        "efficiency_percent": 100 * math.cbrt(product),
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

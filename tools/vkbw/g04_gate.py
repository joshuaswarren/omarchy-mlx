#!/usr/bin/env python3
"""G04 evidence gate for the M5 Max memory-bandwidth receipt.

Two subcommands:

validate DIR
    Recompute the median of the per-run peak read GB/s from the archived
    vkbw CSVs, verify SHA256SUMS, and check every field of result.json
    (goal_id G04, measured GB/s, % of the 614 GB/s Apple spec). Exit 1 on
    any mismatch. This is the hosted-CI half of the job: it guards the
    receipt that the evidence trail points at.

assert RESULT --ref REF [--tol-pct 5.0]
    Compare a fresh result.json from the M5 Max runner against the archived
    receipt. Fails when the measured GB/s drifts more than --tol-pct from
    the reference median. Prints the measured GB/s and the percentage of
    the published spec on every run, pass or fail.

Streaming read on this part measures ~92% of the 614 GB/s theoretical
rating (see receipts/2026-12-27-m5-max-memory-bandwidth), so the assertion
is pinned to that archived measurement, not to 0.95 x spec.
"""

import argparse
import json
import math
import statistics
import subprocess
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

import m5_bandwidth  # sibling module


def fail(message):
    print(f"g04_gate: {message}", file=sys.stderr)
    return 1


def verify_checksums(directory):
    sums = directory / "SHA256SUMS"
    if not sums.exists():
        return "SHA256SUMS missing"
    proc = subprocess.run(["sha256sum", "--check", str(sums)],
                          cwd=directory, capture_output=True, text=True,
                          check=False)
    if proc.returncode != 0:
        return f"sha256sum -c failed:\n{proc.stdout}{proc.stderr}"
    return None


def recompute_median(directory):
    """Median of per-run peak read GB/s across m5-bandwidth-runN.csv."""
    peaks = []
    run = 1
    while True:
        path = directory / f"m5-bandwidth-run{run}.csv"
        if not path.exists():
            break
        _meta, rows = m5_bandwidth.parse_csv(path)
        if not (len(rows) == 46
                and all(r["check"] == "ok" and r["size_mib"] == "512"
                        for r in rows)):
            raise ValueError(f"{path.name}: expected 46 verified 512 MiB rows")
        peak = m5_bandwidth.peak_by_op(rows, "read")
        if peak is None:
            raise ValueError(f"{path.name}: no read rows")
        peaks.append(peak["gbs_median"])
        run += 1
    if not peaks:
        raise ValueError("no m5-bandwidth-runN.csv files found")
    return statistics.median(peaks), len(peaks)


def cmd_validate(args):
    directory = Path(args.receipt_dir).resolve()
    result_path = directory / "result.json"
    if not result_path.exists():
        return fail(f"{result_path} missing")
    result = json.loads(result_path.read_text())
    if error := verify_checksums(directory):
        return fail(error)
    try:
        median, runs = recompute_median(directory)
    except ValueError as exc:
        return fail(str(exc))
    expected_pct = round(100 * median / result["theoretical_gbps"], 1)
    checks = [
        ("goal_id", result.get("goal_id"), "G04"),
        ("runs", result.get("runs"), runs),
        ("measured_gbps", result.get("measured_gbps"), round(median, 2)),
        ("percent_of_spec", result.get("percent_of_spec"), expected_pct),
    ]
    bad = [f"{name}: receipt says {got!r}, CSVs give {want!r}"
           for name, got, want in checks if got != want]
    if bad:
        return fail("; ".join(bad))
    print(f"g04_gate: receipt OK: {median:.2f} GB/s median peak read, "
          f"{result['percent_of_spec']}% of "
          f"{result['theoretical_gbps']:g} GB/s spec, {runs} runs")
    return 0


def cmd_assert(args):
    fresh = json.loads(Path(args.result).read_text())
    ref = json.loads(Path(args.ref).read_text())
    for name in ("measured_gbps", "percent_of_spec", "theoretical_gbps"):
        if not isinstance(fresh.get(name), (int, float)) or \
                not math.isfinite(fresh[name]):
            return fail(f"{args.result}: {name} missing or not finite")
    measured = fresh["measured_gbps"]
    baseline = ref["measured_gbps"]
    drift = abs(measured - baseline) / baseline * 100.0
    print(f"G04 receipt: {measured:.2f} GB/s streaming read = "
          f"{fresh['percent_of_spec']}% of the published "
          f"{fresh['theoretical_gbps']:g} GB/s M5 Max spec "
          f"({fresh.get('device', 'unknown device')})")
    if drift > args.tol_pct:
        return fail(f"measured {measured:.2f} GB/s is {drift:.1f}% from the "
                    f"archived {baseline:.2f} GB/s receipt "
                    f"(tolerance {args.tol_pct:g}%)")
    print(f"g04_gate: PASS: {drift:.1f}% from archived receipt "
          f"(tolerance {args.tol_pct:g}%)")
    return 0


def build_parser():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)

    v = sub.add_parser("validate", help="check an archived receipt directory")
    v.add_argument("receipt_dir", type=Path)
    v.set_defaults(func=cmd_validate)

    a = sub.add_parser("assert", help="gate a fresh run against the receipt")
    a.add_argument("result", type=Path, help="fresh result.json")
    a.add_argument("--ref", type=Path, required=True,
                   help="archived result.json to compare against")
    a.add_argument("--tol-pct", type=float, default=5.0,
                   help="allowed drift from the reference, %% (default 5)")
    a.set_defaults(func=cmd_assert)
    return p


if __name__ == "__main__":
    args = build_parser().parse_args()
    sys.exit(args.func(args))

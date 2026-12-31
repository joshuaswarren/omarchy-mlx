#!/usr/bin/env python3
"""Measure Apple M5 Max memory bandwidth with vkbw and report % of spec.

Apple's MacBook Pro (16-inch, M5 Pro or M5 Max) tech specs list two memory
bandwidths for the M5 Max: 460 GB/s with the 32-core GPU and 614 GB/s with the
40-core GPU. The lab's G17C part is the 40-core / 128 GB configuration, so the
default spec is 614 GB/s. Pass --spec-gbps 460 on a 32-core part.

The script refuses to report on a machine whose Vulkan device name does not
match --device (default "Apple M5 Max"); run it on the M5 Max host itself.

Usage:
  python3 tools/vkbw/m5_bandwidth.py [--runs 3] [--spec-gbps 614]
                                     [--out-dir DIR] [--vkbw PATH]
"""
import argparse
import csv
import datetime
import json
import math
import re
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

SPEC_GBPS = 614.0
EXPECTED_DEVICE = "Apple M5 Max"
SCRIPT_DIR = Path(__file__).resolve().parent
LIST_LINE = re.compile(r"^\s*(\d+):\s+(.*)\s+\(([^()]*)\)\s+api\s+(\S+)\s*$")


def parse_listing(text):
    """Parse `vkbw --list` output into (index, device_name, type, api)."""
    devices = []
    for line in text.splitlines():
        m = LIST_LINE.match(line)
        if m:
            devices.append((int(m.group(1)), m.group(2), m.group(3), m.group(4)))
    return devices


def find_device(listing, substring=EXPECTED_DEVICE):
    """Return the index of the Vulkan device whose name contains substring."""
    for index, name, _kind, _api in parse_listing(listing):
        if substring in name:
            return index
    raise ValueError(f"no Vulkan device in vkbw --list matches {substring!r}")


def parse_csv(path):
    """Read one vkbw CSV, returning (metadata, rows) or raising on bad data.

    A row is valid only when the GPU checksum passed and gbs_median is a
    positive finite number, mirroring tools/vkbw/summarize.py.
    """
    meta = {}
    data = []
    with open(path, newline="", encoding="utf-8") as f:
        for line in f:
            if line.startswith("# vkbw device: "):
                meta["device"] = line[len("# vkbw device: "):].strip()
            elif line.startswith("# driver: "):
                meta["driver"] = line[len("# driver: "):].strip()
            elif line.startswith("#"):
                continue
            else:
                data.append(line)
    if not data:
        raise ValueError(f"{path}: no CSV rows")
    rows = []
    for row in csv.DictReader(data):
        key = (row.get("suite"), row.get("op"), row.get("width_bytes"),
               row.get("wg"), row.get("subgroup"), row.get("size_mib"),
               row.get("stride_bytes"))
        if row.get("check") != "ok":
            raise ValueError(f"{path}: checksum failed for {key!r}")
        try:
            gbs = float(row.get("gbs_median", ""))
        except (TypeError, ValueError):
            raise ValueError(f"{path}: invalid gbs_median {row.get('gbs_median')!r} for {key!r}")
        if not math.isfinite(gbs) or gbs <= 0:
            raise ValueError(f"{path}: invalid gbs_median {row.get('gbs_median')!r} for {key!r}")
        rows.append(dict(row, gbs_median=gbs))
    return meta, rows


def peak_by_op(rows, op):
    """Return the highest-median valid row for op ('read' or 'copy'), or None."""
    matching = [r for r in rows if r.get("op") == op]
    if not matching:
        return None
    return max(matching, key=lambda r: r["gbs_median"])


def summarize_peak(peaks, spec_gbps):
    """Median peak and min/max across runs, plus percentage of spec."""
    if not peaks:
        raise ValueError("no peaks to summarize")
    median = statistics.median(peaks)
    return {
        "median": median,
        "min": min(peaks),
        "max": max(peaks),
        "pct": median / spec_gbps * 100.0,
    }


def format_explanation(row):
    """One-line description of the winning vkbw configuration."""
    if not row:
        return "none"
    return (f"suite {row['suite']}, {row['op']}, load {row['width_bytes']} B, "
            f"workgroup {row['wg']}, subgroup {row['subgroup']}, "
            f"{row['size_mib']} MiB, lane stride {row['stride_bytes']} B")


def ensure_vkbw(path):
    """Build tools/vkbw/vkbw with its Makefile when it is missing."""
    path = Path(path)
    if path.exists():
        return path
    try:
        subprocess.run(["make", "-s", "vkbw"], cwd=path.parent, check=True)
    except (OSError, subprocess.CalledProcessError) as exc:
        raise RuntimeError(f"could not build vkbw at {path}: {exc}") from exc
    if not path.exists():
        raise RuntimeError(f"vkbw build did not produce {path}")
    return path


def build_parser():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--runs", type=int, default=1,
                   help="number of separate vkbw runs (default 1)")
    p.add_argument("--spec-gbps", type=float, default=SPEC_GBPS,
                   help=f"spec bandwidth in GB/s (default {SPEC_GBPS:g}; "
                        "use 460 on the 32-core M5 Max)")
    p.add_argument("--out-dir", type=Path,
                   help="keep per-run CSVs in this directory")
    p.add_argument("--json", type=Path,
                   help="write a G04 result receipt (measured GB/s, % of spec)")
    p.add_argument("--vkbw", type=Path, default=SCRIPT_DIR / "vkbw",
                   help="vkbw binary (built from the sibling Makefile if absent)")
    p.add_argument("--device", default=EXPECTED_DEVICE,
                   help=f"required Vulkan device-name substring (default {EXPECTED_DEVICE!r})")
    p.add_argument("--sizes-mib", default="512",
                   help="vkbw --sizes-mib value (default 512, outside cache)")
    p.add_argument("--full", action="store_true",
                   help="run the full Suite A stride sweep (default: vkbw --quick)")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.runs < 1:
        print("m5_bandwidth: --runs must be >= 1", file=sys.stderr)
        return 2
    if not math.isfinite(args.spec_gbps) or args.spec_gbps <= 0:
        print("m5_bandwidth: --spec-gbps must be a positive finite number", file=sys.stderr)
        return 2
    try:
        vkbw = ensure_vkbw(args.vkbw)
        listing = subprocess.run([str(vkbw), "--list"], capture_output=True,
                                 text=True, check=True).stdout
        device_index = find_device(listing, args.device)
    except (RuntimeError, ValueError, OSError, subprocess.CalledProcessError) as exc:
        print(f"m5_bandwidth: {exc}", file=sys.stderr)
        return 2

    if args.out_dir:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        scratch = None
        out_dir = args.out_dir
    else:
        scratch = tempfile.TemporaryDirectory(prefix="m5-bw-")
        out_dir = Path(scratch.name)

    read_peaks, copy_peaks = [], []
    best_read = best_copy = None
    meta = {}
    try:
        for run in range(1, args.runs + 1):
            csv_path = out_dir / f"m5-bandwidth-run{run}.csv"
            cmd = [str(vkbw), "--device", str(device_index),
                   "--sizes-mib", args.sizes_mib, "--csv", str(csv_path)]
            if not args.full:
                cmd.append("--quick")
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode != 0:
                print(f"m5_bandwidth: vkbw run {run} failed (rc={proc.returncode}): "
                      f"{proc.stderr.strip()}", file=sys.stderr)
                return 2
            run_meta, rows = parse_csv(csv_path)
            device = run_meta.get("device", "")
            if args.device not in device:
                print(f"m5_bandwidth: vkbw reported device {device!r}, "
                      f"expected one containing {args.device!r}", file=sys.stderr)
                return 2
            meta = run_meta
            r = peak_by_op(rows, "read")
            if r is None:
                print(f"m5_bandwidth: run {run} produced no read rows", file=sys.stderr)
                return 2
            read_peaks.append(r["gbs_median"])
            if best_read is None or r["gbs_median"] > best_read["gbs_median"]:
                best_read = r
            c = peak_by_op(rows, "copy")
            if c is not None:
                copy_peaks.append(c["gbs_median"])
                if best_copy is None or c["gbs_median"] > best_copy["gbs_median"]:
                    best_copy = c
    except ValueError as exc:
        print(f"m5_bandwidth: {exc}", file=sys.stderr)
        return 2
    finally:
        if scratch is not None:
            scratch.cleanup()

    read = summarize_peak(read_peaks, args.spec_gbps)
    result = {
        "goal_id": "G04",
        "date_utc": datetime.datetime.now(datetime.UTC).date().isoformat(),
        "device": meta.get("device", "unknown"),
        "driver": meta.get("driver", "unknown"),
        "benchmark": "vkbw",
        "metric": "median of per-run peak read gbs_median",
        "buffer_mib": int(args.sizes_mib),
        "runs": len(read_peaks),
        "measured_gbps": round(read["median"], 2),
        "read_min_gbps": round(read["min"], 2),
        "read_max_gbps": round(read["max"], 2),
        "theoretical_gbps": args.spec_gbps,
        "percent_of_spec": round(read["pct"], 1),
        "spec_url": "https://support.apple.com/en-us/126318",
    }
    if copy_peaks:
        copy = summarize_peak(copy_peaks, args.spec_gbps)
        result["copy_gbps"] = round(copy["median"], 2)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(result, indent=2) + "\n")
    print(f"device: {meta.get('device', 'unknown')}")
    print(f"driver: {meta.get('driver', 'unknown')}")
    print(f"spec: {args.spec_gbps:g} GB/s (Apple M5 Max)")
    if args.runs == 1:
        print(f"read peak: {read['median']:.1f} GB/s = "
              f"{read['pct']:.1f}% of spec ({format_explanation(best_read)})")
    else:
        print(f"read peak: {read['median']:.1f} GB/s = {read['pct']:.1f}% of spec "
              f"[median of {args.runs} runs, range {read['min']:.1f}-{read['max']:.1f}; "
              f"best: {format_explanation(best_read)}]")
    if copy_peaks:
        copy = summarize_peak(copy_peaks, args.spec_gbps)
        result["copy_gbps"] = round(copy["median"], 2)
        print(f"copy peak: {copy['median']:.1f} GB/s = {copy['pct']:.1f}% of spec "
              f"[read+write bytes, {format_explanation(best_copy)}]")
    return 0


if __name__ == "__main__":
    sys.exit(main())

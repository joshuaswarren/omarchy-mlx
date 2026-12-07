#!/usr/bin/env python3
"""Peak-RSS probe for decode rows.

Run one command, wait for it, and write its wall time and maximum resident
set size as one JSON object. ru_maxrss from RUSAGE_CHILDREN covers the child
and its waited-for descendants, so a python decoder's peak lands in the
number. The exit code is the child's.

Usage: peak_rss_probe.py --label NAME --out FILE -- COMMAND [ARGS...]
"""
import argparse
import json
import resource
import subprocess
import sys
import time


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("cmd", nargs="+")
    a = ap.parse_args()

    before = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    t0 = time.monotonic()
    rc = subprocess.run(a.cmd).returncode
    wall = round(time.monotonic() - t0, 2)
    peak = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    # Linux ru_maxrss is KiB; report the growth so a second child in one
    # wrapper does not inherit the first child's high water.
    result = {
        "label": a.label,
        "exit_code": rc,
        "wall_s": wall,
        "peak_rss_kib": max(peak, before),
        "command": " ".join(a.cmd),
    }
    with open(a.out, "w") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    return rc


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""Fail unless every decode_steady.py run in the given logs emitted one token digest per prompt.

A run starts at the harness's JSON header line ({"mlx": ...}). Within a run, every round of every arm must
produce the same digest for a prompt; arms named with --allow may differ (an arm expected to change tokens).
"""
import argparse
import json
import sys


def runs(path):
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.startswith("{"):
                continue
            row = json.loads(line)
            if "arms" in row:
                out.append({"header": row, "rows": []})
            elif "round" in row and out:
                out[-1]["rows"].append(row)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("logs", nargs="+")
    ap.add_argument("--allow", action="append", default=[], metavar="ARM")
    args = ap.parse_args()
    bad = 0
    for path in args.logs:
        for i, run in enumerate(runs(path)):
            digests = {}
            for row in run["rows"]:
                if row["arm"] not in args.allow:
                    digests.setdefault(row["prompt"], set()).add(row["digest"])
            ok = bool(run["rows"]) and all(len(d) == 1 for d in digests.values())
            bad += not ok
            arms = ",".join(sorted(run["header"]["arms"]))
            print(f"{path} run {i}: arms {arms}, {len(run['rows'])} rows, "
                  f"digests per prompt {{{', '.join(f'{p}: {len(d)}' for p, d in sorted(digests.items()))}}} "
                  f"{'OK' if ok else 'MISMATCH'}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())

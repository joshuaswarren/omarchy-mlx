#!/usr/bin/env python3
"""Fail unless every decode_steady.py run in the given logs is complete, succeeded and kept the token ids.

A run starts at the harness's JSON header line ({"mlx": ...}) and ends at the runner's "decode exit N" line. Each
log must hold at least one run. Each run must exit 0 and hold exactly one row for every arm in its header, every
scored round 1..rounds and every expected prompt (the header's "prompts" when present, else --prompts, default
chat,code,eng: decode_steady.py's prompts), and every round of every arm must produce the same digest for a prompt.
Arms named with --allow may change tokens (an arm expected to emit other tokens than arm A). With --across, every
run in every given log must also emit the same digest per prompt (for sweeps that run each arm as its own process).
"""
import argparse
import json
import re
import sys

EXIT = re.compile(r"^decode exit (\d+)$")


def runs(path):
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            m = EXIT.match(line)
            if m and out and out[-1]["exit"] is None:
                out[-1]["exit"] = int(m.group(1))
            if not line.startswith("{"):
                continue
            row = json.loads(line)
            if "arms" in row:
                out.append({"header": row, "rows": [], "exit": None})
            elif "round" in row and out:
                out[-1]["rows"].append(row)
    return out


def check(run, allow, expected):
    arms = sorted(run["header"]["arms"])
    rounds = range(1, int(run["header"]["rounds"]) + 1)
    prompts = sorted(run["header"].get("prompts") or expected)
    cells = {}
    for row in run["rows"]:
        key = (row["arm"], row["round"], row["prompt"])
        cells[key] = cells.get(key, 0) + 1
    want = {(a, r, p) for a in arms for r in rounds for p in prompts}
    problems = []
    if run["exit"] != 0:
        problems.append(f"decode exit {run['exit']}")
    if not run["rows"]:
        problems.append("no rows")
    if set(cells) != want or any(n != 1 for n in cells.values()):
        problems.append(f"{len(cells)} of {len(want)} arm/round/prompt cells, duplicates "
                        f"{sum(n - 1 for n in cells.values())}")
    digests = {}
    for row in run["rows"]:
        if row["arm"] not in allow:
            digests.setdefault(row["prompt"], set()).add(row["digest"])
    if any(len(d) != 1 for d in digests.values()):
        problems.append("token digests differ: " + ", ".join(f"{p}: {len(d)}" for p, d in sorted(digests.items())))
    return arms, len(rounds), prompts, problems


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("logs", nargs="+")
    ap.add_argument("--allow", action="append", default=[], metavar="ARM")
    ap.add_argument("--prompts", default="chat,code,eng", help="expected prompts when the header has none")
    ap.add_argument("--across", action="store_true", help="require one digest per prompt across all runs")
    args = ap.parse_args()
    bad = 0
    across = {}
    for path in args.logs:
        found = runs(path)
        if not found:
            print(f"{path}: no decode run")
            bad += 1
        for i, run in enumerate(found):
            arms, rounds, prompts, problems = check(run, set(args.allow), args.prompts.split(","))
            bad += bool(problems)
            print(f"{path} run {i}: arms {','.join(arms)}, {rounds} rounds, prompts {','.join(prompts)}, "
                  f"{len(run['rows'])} rows: {'; '.join(problems) if problems else 'OK'}")
            for row in run["rows"]:
                if row["arm"] not in args.allow:
                    across.setdefault(row["prompt"], set()).add(row["digest"])
    if args.across:
        split = {p: len(d) for p, d in sorted(across.items()) if len(d) != 1}
        bad += bool(split) or not across
        verdict = "no rows" if not across else f"digests differ {split}" if split else "one digest per prompt"
        print(f"across all runs: {verdict}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())

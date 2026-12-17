#!/usr/bin/env python3
"""Gate for `squeal run <group> --base <ref> --wait --json` output in CI.

Exit codes:
  0 - a non-empty selection where every selected test file passed: the
      classic lane loop may be skipped. An EMPTY selection is inconclusive
      (3): nothing ran, so nothing was verified.
  1 - a selected test file failed: the job fails without a fallback run.
  3 - inconclusive (daemon, store, timeout or usage trouble): the caller
      falls back to the classic full lane loop.
"""

import json
import sys


def main() -> int:
    if len(sys.argv) != 2:
        print("usage: ci_squeal_gate.py <run-json-file>", file=sys.stderr)
        return 3
    try:
        with open(sys.argv[1], encoding="utf-8") as handle:
            report = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        print(f"squeal gate: unreadable run report: {exc}", file=sys.stderr)
        return 3
    if not isinstance(report, dict):
        print("squeal gate: run report is not a JSON object", file=sys.stderr)
        return 3
    selected = report.get("selected")
    if selected is None:
        # No --wait verdict block (whole-group or early exit): only a clean
        # code 0 proves anything; anything else falls back.
        return 0 if report.get("code") == 0 else 3
    if not isinstance(selected, list):
        print("squeal gate: 'selected' is not a list", file=sys.stderr)
        return 3
    if not selected:
        # an empty selection proves nothing: the narrow run matched no files
        # (no refs/squeal baseline yet, or a diff outside the import graph) -
        # skipping the full loop on it would pass CI having verified nothing
        print(
            "squeal gate: empty selection; falling back to the full lane loop",
            file=sys.stderr,
        )
        return 3
    verdicts = []
    for entry in selected:
        if not isinstance(entry, dict):
            return 3
        verdicts.append((entry.get("path", "?"), entry.get("verdict")))
    failed = [path for path, verdict in verdicts if verdict == "failed"]
    if failed:
        for path in failed:
            print(f"squeal gate: FAIL {path}", file=sys.stderr)
        return 1
    unproven = [
        f"{path} ({verdict})"
        for path, verdict in verdicts
        if verdict not in ("passed", "skipped")
    ]
    if unproven:
        print(
            "squeal gate: inconclusive selected files: " + ", ".join(unproven),
            file=sys.stderr,
        )
        return 3
    print(
        f"squeal gate: {len(verdicts)} selected test file(s) passed; "
        "skipping the full lane loop"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

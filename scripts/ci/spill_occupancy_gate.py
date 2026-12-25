#!/usr/bin/env python3
# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""spill_occupancy_gate: the metal-xray spill-cliff and occupancy spec suite.

Consumes a Coreglass v1 bundle — `coreglass xray <receipts> --bundle`,
schema "coreglass/v1" — whose metrics are the xray headroom rows that
carry a ceiling: {id, component, label, value, ceiling, unit, prov, src}.
The receipts behind the omarchy-mlx bundle are the shaderdb captures the
metal-xray lanes leave under receipts/ (AGX "CS shader:" lines and their
Intel/RADV siblings), the only spill and occupancy counters the captures
carry. A ceiling violation is a spec break: it fails the build.

  check    the spec suite, static and offline: bundle contract, ceiling
           rule, spill coverage. Runs in about a second; no coreglass
           install needed (this module reads the bundle JSON itself).
  compare  a regenerated bundle (fresh `coreglass xray --bundle` over the
           pinned receipts, pinned coreglass commit) must be JSON-equal to
           the committed one, so a receipt edit or a coreglass bump cannot
           silently move a ceiling or drop a metric.

Spec rules, each named in its failure and each fatal (exit 1):

- bundle-contract  schema is exactly "coreglass/v1"; metrics is a
                   non-empty list (a bundle with nothing to gate must fail
                   loudly, never pass); every metric carries a non-empty
                   id, unit and src, a finite value and a finite ceiling;
                   ids are unique.
- ceiling          value <= ceiling for EVERY metric, within a 1e-9
                   relative tolerance for float noise. Any violation names
                   the metric, its value, its ceiling and its src.
- spill-coverage   at least one metric matches "spill" (id or label,
                   case-insensitive): a capture that lost the spill
                   counters cannot gate the spill cliff. Occupancy metrics
                   (metal-xray occupancy-cliff receipts) are held to the
                   same ceiling rule when a capture emits them.

Usage:
  spill_occupancy_gate.py check BUNDLE.json [BUNDLE.json ...]
  spill_occupancy_gate.py compare COMMITTED.json REGENERATED.json
Exit: 0 pass, 1 gate failure, 2 usage error.
"""
from __future__ import annotations

import argparse
import json
import math
import sys

BUNDLE_SCHEMA = "coreglass/v1"
REL_TOL = 1e-9


def _is_num(value) -> bool:
    """A finite JSON number; bool is an int subclass and NaN/inf are not JSON."""
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value))


def violations(doc) -> list[str]:
    """Every spec finding in one bundle document, named and fatal."""
    errs: list[str] = []
    if not isinstance(doc, dict):
        return ["bundle-contract: bundle is not a JSON object"]
    if doc.get("schema") != BUNDLE_SCHEMA:
        errs.append(f"bundle-contract: schema {doc.get('schema')!r} "
                    f"is not {BUNDLE_SCHEMA!r}")
    metrics = doc.get("metrics")
    if not isinstance(metrics, list) or not metrics:
        errs.append("bundle-contract: metrics is missing or empty — "
                    "a bundle with nothing to gate must fail, not pass")
        return errs
    seen: set[str] = set()
    spill = False
    for i, metric in enumerate(metrics):
        if not isinstance(metric, dict):
            errs.append(f"bundle-contract: metrics[{i}] is not an object")
            continue
        mid = metric.get("id")
        label = metric.get("label", "")
        where = f"metrics[{i}] ({mid or label or 'unnamed'})"
        if not isinstance(mid, str) or not mid:
            errs.append(f"bundle-contract: {where} has no id")
        elif mid in seen:
            errs.append(f"bundle-contract: duplicate metric id {mid!r}")
        else:
            seen.add(mid)
        for field in ("unit", "src"):
            if not isinstance(metric.get(field), str) or not metric[field]:
                errs.append(f"bundle-contract: {where} has no {field}")
        value, ceiling = metric.get("value"), metric.get("ceiling")
        for field, got in (("value", value), ("ceiling", ceiling)):
            if not _is_num(got):
                errs.append(f"bundle-contract: {where} {field} {got!r} "
                            "is not a finite number")
        if _is_num(value) and _is_num(ceiling) and value > ceiling \
                and not math.isclose(value, ceiling, rel_tol=REL_TOL):
            errs.append(
                f"ceiling: {mid} '{label}' is {value:g} "
                f"{metric.get('unit', '')} over its {ceiling:g} ceiling "
                f"(src {metric.get('src', '?')})")
        if "spill" in f"{mid} {label}".lower():
            spill = True
    if not spill:
        errs.append("spill-coverage: no metric matches 'spill' — the capture "
                    "cannot gate the spill cliff")
    return errs


def compare_documents(committed, regenerated) -> list[str]:
    """Why a regenerated bundle is not the committed one, metric by metric."""
    errs: list[str] = []
    if committed == regenerated:
        return errs
    if not isinstance(committed, dict) or not isinstance(regenerated, dict):
        return ["regeneration differs: one side is not a JSON object"]
    a = {m.get("id"): m for m in committed.get("metrics", [])
         if isinstance(m, dict)}
    b = {m.get("id"): m for m in regenerated.get("metrics", [])
         if isinstance(m, dict)}
    for mid in sorted(a.keys() - b.keys()):
        errs.append(f"regeneration lost metric {mid}")
    for mid in sorted(b.keys() - a.keys()):
        errs.append(f"regeneration added metric {mid}")
    for mid in sorted(a.keys() & b.keys()):
        if a[mid] != b[mid]:
            errs.append(f"regeneration changed metric {mid}: "
                        f"{json.dumps(a[mid])} -> {json.dumps(b[mid])}")
    for key in sorted(set(committed) | set(regenerated)):
        if key == "metrics":
            continue
        if committed.get(key) != regenerated.get(key):
            errs.append(f"regeneration changed {key}: "
                        f"{json.dumps(committed.get(key))} -> "
                        f"{json.dumps(regenerated.get(key))}")
    return errs


def _load(path) -> dict:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _check(paths) -> int:
    failed = False
    total = 0
    for path in paths:
        try:
            doc = _load(path)
        except OSError as exc:
            print(f"FAIL {path}: {exc}")
            failed = True
            continue
        except json.JSONDecodeError as exc:
            print(f"FAIL {path}: invalid JSON ({exc})")
            failed = True
            continue
        errs = violations(doc)
        total += len(doc.get("metrics") or []) if isinstance(doc, dict) else 0
        for err in errs:
            print(f"FAIL {path}: {err}")
        if errs:
            failed = True
    if failed:
        print("spill_occupancy_gate: FAILED")
        return 1
    print(f"spill_occupancy_gate: {len(paths)} bundle(s), {total} metric(s), "
          "no ceiling violation")
    return 0


def _compare(committed_path, regenerated_path) -> int:
    try:
        committed = _load(committed_path)
    except (OSError, json.JSONDecodeError) as exc:
        print(f"FAIL {committed_path}: {exc}")
        return 1
    try:
        regenerated = _load(regenerated_path)
    except (OSError, json.JSONDecodeError) as exc:
        print(f"FAIL {regenerated_path}: {exc}")
        return 1
    errs = compare_documents(committed, regenerated)
    for err in errs:
        print(f"FAIL {committed_path}: {err}")
    if errs:
        print("spill_occupancy_gate: FAILED")
        return 1
    print(f"spill_occupancy_gate: regeneration matches the committed bundle "
          f"({len(regenerated.get('metrics', []))} metric(s))")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="metal-xray spill/occupancy spec suite over a "
                    "Coreglass v1 bundle")
    sub = parser.add_subparsers(dest="cmd", required=True)
    check = sub.add_parser(
        "check", help="run the spec suite against one or more bundles")
    check.add_argument("bundles", nargs="+", metavar="BUNDLE.json")
    compare = sub.add_parser(
        "compare", help="hold a regenerated bundle to the committed one")
    compare.add_argument("committed", metavar="COMMITTED.json")
    compare.add_argument("regenerated", metavar="REGENERATED.json")
    args = parser.parse_args(argv)
    if args.cmd == "check":
        return _check(args.bundles)
    return _compare(args.committed, args.regenerated)


if __name__ == "__main__":
    sys.exit(main())

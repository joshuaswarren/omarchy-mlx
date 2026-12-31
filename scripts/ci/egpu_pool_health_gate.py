#!/usr/bin/env python3
"""Fail a PR when the eGPU slot admission or pool health receipts are missing,
stale, or report a card at the pool thermal limit.

The receipts are the committed receipts/**/egpu-slots.json files (first one:
PR #3200). For each card model the newest receipt is judged:

  slot admission  every slot of the 4, 8 and 16 slot waves was admitted and
                  finished. scripts/ci/egpu_slots_receipt.py recomputes this
                  from the raw waves.
  pool health     the hottest raw temperature reading, converted to a throttle
                  level and judged by the slot admission code that NeuralSplice
                  PR #629 merged (hccomposer.egpu_health). Level 1 starts at its
                  GPU_LIMIT_C; the pool admits level 0 only.
  freshness       the run started at most MAX_AGE_DAYS ago.

A card never drops out by aging: its newest receipt goes stale and fails.
Refresh it by dispatching .github/workflows/egpu-slots.yml on main and
committing the artifact as receipts/<date>-<purpose>/egpu-slots.json.

Needs the pinned NeuralSplice checkout's composer/src on PYTHONPATH.

Usage:
  egpu_pool_health_gate.py check [--receipts DIR]
  egpu_pool_health_gate.py negative-control [--receipts DIR]
Exit: 0 pass, 1 gate failure, 2 usage error.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

from hccomposer.egpu_health import GPU_LIMIT_C, DeviceHealth, thermal_rejection

sys.path.insert(0, str(Path(__file__).resolve().parent))
import egpu_slots_receipt as slots

ROOT = Path(__file__).resolve().parents[2]
RECEIPT_NAME = "egpu-slots.json"
MAX_AGE_DAYS = 30
CLOCK_SKEW = timedelta(hours=1)
# Highest admitted throttle level. DeviceHealth level 1 is a card at GPU_LIMIT_C.
THERMAL_THRESHOLD = 0
MALFORMED = (ValueError, TypeError, KeyError, IndexError, AttributeError, OverflowError)


def load(root):
    """(path, document) for every slot receipt; an unreadable one is None."""
    found = []
    for path in sorted(Path(root).rglob(RECEIPT_NAME)):
        try:
            found.append((str(path), json.loads(path.read_text(encoding="utf-8"))))
        except (OSError, ValueError):
            found.append((str(path), None))
    return found


def identity(doc):
    """The card model and the start time a receipt claims."""
    device = doc["device"]
    started = datetime.fromisoformat(doc["started_utc"])
    if started.tzinfo is None:
        raise ValueError("started_utc has no time zone")
    return (device["vendor_id"], device["device_id"], device["device_name"]), started


def judge(doc, started, now):
    """Findings for one card's newest receipt, and its peak temperature."""
    problems = []
    if started > now + CLOCK_SKEW:
        problems.append(f"invalid: receipt is dated in the future ({started.isoformat()})")
    elif now - started > timedelta(days=MAX_AGE_DAYS):
        problems.append(f"stale: measured {started.isoformat()}, over {MAX_AGE_DAYS} days ago")

    if not doc.get("levels"):
        problems.append("missing: no slot admission waves")
    samples = (doc.get("temperature") or {}).get("samples")
    if not samples:
        problems.append("missing: no pool health temperature samples")
        return problems, None

    device = doc["device"]
    peak = max(device["before_c"], device["after_c"], *(sample["c"] for sample in samples))
    health = DeviceHealth(thermal_throttle_level=int(peak >= GPU_LIMIT_C))
    rejection = thermal_rejection({device["device_name"]: health}, THERMAL_THRESHOLD)
    if rejection:
        problems.append(f"thermal: {rejection} (peak {peak:.1f} C, pool limit {GPU_LIMIT_C} C)")
    if doc.get("levels"):
        try:
            slots.report(doc)
        except MALFORMED as exc:
            problems.append(f"invalid: slot admission receipt does not recompute: {exc!r}")
    return problems, peak


def verdict(receipts, now):
    """(findings, passing lines) over every card's newest receipt."""
    if not receipts:
        return [f"missing: no {RECEIPT_NAME} slot admission and pool health receipt"], []
    problems, passed, newest = [], [], {}
    for path, doc in receipts:
        try:
            card, started = identity(doc)
        except MALFORMED as exc:
            problems.append(f"{path}: invalid: unreadable receipt: {exc!r}")
            continue
        if card not in newest or started > newest[card][0]:
            newest[card] = (started, path, doc)
    for card, (started, path, doc) in newest.items():
        try:
            found, peak = judge(doc, started, now)
        except MALFORMED as exc:
            found, peak = [f"invalid: malformed receipt: {exc!r}"], None
        problems += [f"{path}: {problem}" for problem in found]
        if not found:
            passed.append(
                f"{card[2]}: slots {'/'.join(map(str, slots.LEVELS))} admitted, "
                f"peak {peak:.1f} C under the {GPU_LIMIT_C} C pool limit, "
                f"measured {started.isoformat()} ({path})"
            )
    return problems, passed


def check(root, now):
    problems, passed = verdict(load(root), now)
    for line in passed:
        print(f"ok {line}")
    for problem in problems:
        print(f"FAIL {problem}")
    print(f"egpu-pool-health: {len(passed)} card(s) passed, {len(problems)} finding(s)")
    return int(bool(problems))


def heat(doc):
    """Raise one in-level sample to the limit and keep the receipt self-consistent,
    so only the thermal rule can reject it."""
    level = doc["levels"][-1]
    sample = next(s for s in doc["temperature"]["samples"] if s["t_ns"] >= level["start_ns"])
    sample["c"] = float(GPU_LIMIT_C)
    doc["summary"] = slots.summarize(doc)


def negative_control(root, now):
    """Break copies of a committed receipt in memory; each must fail for its own reason."""
    receipts = load(root)
    if verdict(receipts, now)[0]:
        print("negative control needs receipts that pass the check")
        return 1
    path, original = receipts[-1]
    old = (now - timedelta(days=MAX_AGE_DAYS, seconds=1)).isoformat()
    cases = {
        "no slot admission waves": (lambda d: d.pop("levels"), "missing: no slot admission"),
        "no pool health samples": (lambda d: d.pop("temperature"), "missing: no pool health"),
        "older than the age limit": (lambda d: d.update(started_utc=old), "stale:"),
        "a card at the pool limit": (heat, "thermal:"),
        "a slot that did not finish": (
            lambda d: d["levels"][-1]["rounds"][0]["slots"].pop(), "wrong slot coverage"),
    }
    results = {"no receipt at all": (verdict([], now)[0], "missing:")}
    for name, (mutate, message) in cases.items():
        planted = copy.deepcopy(original)
        mutate(planted)
        results[name] = (verdict([(path, planted)], now)[0], message)
    survived = 0
    for name, (problems, message) in results.items():
        caught = len(problems) == 1 and message in problems[0]
        survived += not caught
        print(f"{'caught' if caught else 'UNCAUGHT'} {name}: {problems}")
    print(f"negative control: {len(results) - survived} of {len(results)} planted defects rejected")
    return int(bool(survived))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("check", "negative-control"))
    parser.add_argument("--receipts", type=Path, default=ROOT / "receipts")
    args = parser.parse_args(argv)
    run = check if args.command == "check" else negative_control
    return run(args.receipts, datetime.now(timezone.utc))


if __name__ == "__main__":
    sys.exit(main())

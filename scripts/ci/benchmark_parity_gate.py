#!/usr/bin/env python3
"""Compare eight higher-is-better benchmark scores from M4 and M5 Max runs.

    python3 scripts/ci/benchmark_parity_gate.py m4.json m5-max.json [--thresholds floors.json]

Each receipt is a JSON map of category names to numbers, either directly or
under "categories" with an optional "chip" ("M4" or "M5 Max"). For example:
    {"chip": "M4", "categories": {"HW Video Decode": 50, ...}}
The M4 receipt defines the eight names. Use the same units on both sides.
Floors are percentages of M4, not percent improvements: 278.8 for HW Video
Decode and 100 for each other category. An optional JSON map can raise these
floors, e.g. {"GPU Compute": 150}. Specify all eight to pin the category set.

Exit 0 if all eight meet their floors, 1 for a miss, 2 for invalid input.
"""
from __future__ import annotations

import argparse
import json
import sys
from decimal import Decimal, DecimalException, localcontext
from pathlib import Path

VIDEO = "HW Video Decode"
VIDEO_FLOOR = Decimal("278.8")
PARITY = Decimal(100)


def _unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate key {key!r}")
        result[key] = value
    return result


def _load(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_keys,
                          parse_float=Decimal, parse_int=Decimal)
    except ValueError as exc:
        raise ValueError(f"{path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a JSON object")
    return data


def _validate_scores(scores: dict, source: str, *, allow_zero: bool = False) -> None:
    for name, value in scores.items():
        if not name or not name.isprintable() or name != name.strip():
            raise ValueError(f"{source}: invalid category name {name!r}")
        if (not isinstance(value, Decimal) or not value.is_finite() or value < 0
                or (not allow_zero and value == 0)):
            bound = "non-negative" if allow_zero else "positive"
            raise ValueError(f"{source}: {name!r} must be a finite {bound} number")


def parse_receipt(path: Path, chip: str) -> dict[str, Decimal]:
    data = _load(path)
    label = data.pop("chip", chip)
    if label not in (chip, f"Apple {chip}"):
        raise ValueError(f"{path}: expected {chip}, got {label!r}")
    scores = data.get("categories", data)
    if not isinstance(scores, dict) or len(scores) != 8:
        raise ValueError(f"{path}: expected exactly 8 categories")
    if VIDEO not in scores:
        raise ValueError(f"{path}: missing required category {VIDEO!r}")
    _validate_scores(scores, str(path), allow_zero=chip == "M5 Max")
    return scores


def compare(m4: dict[str, Decimal], m5_max: dict[str, Decimal],
            thresholds: dict[str, Decimal]) -> dict[str, tuple[Decimal, Decimal]]:
    """Return (percentage of M4, minimum percentage) by category name."""
    if m4.keys() != m5_max.keys():
        raise ValueError(f"M5 Max categories differ from M4: missing {sorted(m4.keys() - m5_max.keys())}, "
                         f"unexpected {sorted(m5_max.keys() - m4.keys())}")
    _validate_scores(thresholds, "thresholds")
    unknown = thresholds.keys() - m4.keys()
    if unknown:
        raise ValueError(f"thresholds for unknown categories: {sorted(unknown)}")

    rows = {}
    for name, baseline in m4.items():
        floor = VIDEO_FLOOR if name == VIDEO else PARITY
        minimum = thresholds.get(name, floor)
        if minimum < floor:
            raise ValueError(f"{name} minimum cannot be below {floor}%")
        target = m5_max[name]
        # Preserve decimal boundaries even when a score has more significant
        # digits than the default Decimal context. Never gate on display rounding.
        with localcontext() as ctx:
            ctx.prec = max(ctx.prec, sum(len(x.as_tuple().digits) for x in (baseline, target, minimum)) + 2)
            rows[name] = (target * 100 / baseline, minimum)
    return rows


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("m4", type=Path, help="M4 baseline receipt")
    parser.add_argument("m5_max", type=Path, help="M5 Max target receipt")
    parser.add_argument("--thresholds", type=Path, help="JSON map of category to minimum percent of M4")
    args = parser.parse_args(argv)
    try:
        m4 = parse_receipt(args.m4, "M4")
        m5_max = parse_receipt(args.m5_max, "M5 Max")
        rows = compare(m4, m5_max, _load(args.thresholds) if args.thresholds else {})
    except (OSError, ValueError, DecimalException) as exc:
        parser.error(str(exc))

    failed = False
    for name, (percent, minimum) in rows.items():
        passed = percent >= minimum
        print(f"{'PASS' if passed else 'FAIL'} {name}: {percent}% of M4 (minimum {minimum}%)")
        failed |= not passed
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

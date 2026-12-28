"""Check a paired M5 Max parity.json against the M4 chart, in percentage points."""

import argparse
import json
from decimal import Decimal, DecimalException
from pathlib import Path

# docs/parity-benchmark-runbooks.md, steps 1–8. These are floors, not
# denominators: the paired scores already use macOS and invert Energy costs.
M4_TARGETS = {
    "HW Video Decode": Decimal("278.8"),
    "Energy": Decimal("143.6"),
    "NVMe": Decimal("112.3"),
    "GPU Compute": Decimal("101.3"),
    "RAM": Decimal("98.8"),
    "CPU": Decimal("97.5"),
    "Web": Decimal("95.4"),
    "GPU Web/2D": Decimal("90.9"),
}


def unique_keys(pairs):
    # A duplicate would silently replace the first score in json.load.
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate key {key!r}")
        result[key] = value
    return result


def read_scores(path):
    with path.open(encoding="utf-8") as f:
        receipt = json.load(
            f, parse_int=Decimal, parse_float=Decimal, object_pairs_hook=unique_keys
        )
    if not isinstance(receipt, dict) or receipt.get("chip") != "M5 Max":
        raise ValueError('expected a receipt with chip "M5 Max"')
    scores = receipt.get("categories")
    if not isinstance(scores, dict):
        raise TypeError("expected a categories object")
    if scores.keys() != M4_TARGETS.keys():
        raise ValueError(
            f"categories: missing {sorted(M4_TARGETS.keys() - scores.keys())}, "
            f"unexpected {sorted(scores.keys() - M4_TARGETS.keys())}"
        )
    for name, score in scores.items():
        if not isinstance(score, Decimal) or not score.is_finite():
            raise ValueError(f"{name}: expected a finite numeric percentage")
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args()
    try:
        scores = read_scores(args.receipt)
        failed = False
        for name, target in M4_TARGETS.items():
            score = scores[name]
            missed = score < target
            failed |= missed
            print(
                f"{'FAIL' if missed else 'PASS'} {name}: M5 Max={score}%, "
                f"M4 target={target}% (delta {score - target:+} pp)"
            )
    except (OSError, TypeError, ValueError, DecimalException) as exc:
        parser.error(f"{args.receipt}: {exc}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())

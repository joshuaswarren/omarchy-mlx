#!/usr/bin/env python3
"""Recompute the two-eGPU pool table from the raw waves and thermal samples.

Every number a receipt claims is recomputed here from the raw slot rows, the wave
walls and the 2 Hz samples. A receipt whose stored numbers disagree with its own
raw data is rejected. A pool that does not scale is a valid receipt: the table
says so instead of the gate refusing it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import statistics
import sys
from datetime import datetime
from pathlib import Path

SCHEMA = "egpu-pair-llama-v1"
THERMAL_KEYS = ("nvidia_temp_c", "nvidia_power_w", "b60_pkg_c", "b60_vram_c")


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def split_shares(slots: int, rates: list[float]) -> list[int]:
    if len(rates) != 2:
        raise ValueError("split_shares expects exactly two rates")
    if slots < 2:
        raise ValueError("a pool needs at least two slots")
    if any(rate <= 0 for rate in rates):
        raise ValueError("rates must be positive")
    total = sum(rates)
    first = max(1, min(slots - 1, round(slots * rates[0] / total)))
    return [first, slots - first]


def wave_aggregate(rows: list[dict], wall_ns: int) -> float:
    if wall_ns <= 0:
        raise ValueError("invalid wall time")
    return sum(row["tokens"] for row in rows) * 1e9 / wall_ns


def peak(samples: list[dict], key: str) -> float | None:
    values = [s[key] for s in samples if key in s and s[key] is not None]
    return max(values) if values else None


def check_arm(arm: dict, receipt: dict, card_names: list[str], ports: dict[str, int]) -> dict:
    tokens = receipt["tokens"]
    rounds = arm["rounds"]
    require(len(rounds) == receipt["repeats"], f"arm {arm['name']} n{arm['level']}: wrong round count")
    declared = arm["shares"]
    require(set(declared) <= set(card_names), f"arm {arm['name']}: unknown card in shares")
    expected_slots = sum(declared.values())
    require(expected_slots == arm["level"], f"arm {arm['name']} n{arm['level']}: shares do not sum to the level")

    aggregates = []
    slot_rates: list[float] = []
    per_card_slots: dict[str, int] = {}
    for wave in rounds:
        rows = wave["slots"]
        require(len(rows) == expected_slots, f"arm {arm['name']}: wrong slot count in a wave")
        require(type(wave["wall_ns"]) is int and wave["wall_ns"] > 0, "invalid wall time")
        counts: dict[str, int] = {}
        for row in rows:
            require(row["tokens"] == tokens, f"arm {arm['name']}: short completion")
            require(type(row["wall_ns"]) is int and row["wall_ns"] > 0, "invalid slot wall time")
            card = next((name for name, port in ports.items() if row["endpoint"].endswith(f":{port}")), None)
            require(card is not None, f"arm {arm['name']}: slot served by an unknown endpoint")
            require(card in declared, f"arm {arm['name']}: slot served by a card outside the arm")
            counts[card] = counts.get(card, 0) + 1
            slot_rates.append(row["tokens"] / (row["wall_ns"] / 1e9))
        require(counts == declared, f"arm {arm['name']}: served slots do not match the declared shares")
        per_card_slots = counts
        recomputed = wave_aggregate(rows, wave["wall_ns"])
        require(
            abs(recomputed - wave["aggregate_tok_s"]) <= 1e-6 * max(1.0, abs(recomputed)),
            f"arm {arm['name']}: stored aggregate disagrees with the raw wave",
        )
        aggregates.append(recomputed)

    window = arm.get("window")
    require(isinstance(window, list) and len(window) == 2, f"arm {arm['name']}: missing thermal window")
    samples = [s for s in receipt["thermal_samples"] if window[0] <= s["t"] <= window[1]]
    require(samples, f"arm {arm['name']}: no thermal samples inside the window")
    for key in THERMAL_KEYS:
        recomputed_peak = peak(samples, key)
        stored = arm["thermal"].get(key)
        if recomputed_peak is None:
            require(stored is None, f"arm {arm['name']}: stored a {key} peak with no samples")
        else:
            require(
                stored is not None and abs(stored - recomputed_peak) <= 1e-6 * max(1.0, abs(recomputed_peak)),
                f"arm {arm['name']}: stored {key} peak disagrees with the samples",
            )

    return {
        "name": arm["name"],
        "level": arm["level"],
        "shares": dict(declared),
        "aggregate_tok_s": statistics.median(aggregates),
        "per_slot_tok_s": {
            "mean": sum(slot_rates) / len(slot_rates),
            "min": min(slot_rates),
            "max": max(slot_rates),
        },
        "thermal": {key: arm["thermal"].get(key) for key in THERMAL_KEYS},
        "served": per_card_slots,
    }


def summarize(receipt: dict) -> dict:
    require(receipt.get("schema") == SCHEMA, "wrong receipt schema")
    require(re.fullmatch(r"[a-f0-9]{40}", receipt["source_commit"]), "invalid source commit")
    require(datetime.fromisoformat(receipt["started_utc"]).tzinfo is not None, "missing time zone")
    require(receipt["kernel"], "missing kernel")
    require(receipt["command"], "missing command")
    require(type(receipt["tokens"]) is int and receipt["tokens"] > 0, "invalid token count")
    require(type(receipt["repeats"]) is int and receipt["repeats"] > 0, "invalid repeat count")
    require(re.fullmatch(r"[a-f0-9]{64}", receipt["model"]["sha256"]), "invalid model hash")
    prompt = receipt["prompt"]
    require(
        hashlib.sha256(prompt["text"].encode()).hexdigest() == prompt["sha256"],
        "prompt hash does not match the prompt text",
    )
    cards = receipt["cards"]
    require(len(cards) == 2, "a pool receipt names exactly two cards")
    card_names = [card["name"] for card in cards]
    require(len(set(card_names)) == 2, "duplicate card name")
    ports = {card["name"]: card["port"] for card in cards}

    arms = [check_arm(arm, receipt, card_names, ports) for arm in receipt["arms"]]
    levels = []
    for level in receipt["levels"]:
        singles = {arm["name"]: arm for arm in arms if arm["level"] == level and arm["name"] in card_names}
        require(len(singles) == 2, f"level {level}: a single-card arm is missing")
        pool = next((arm for arm in arms if arm["level"] == level and arm["name"] == "pool"), None)
        require(pool is not None, f"level {level}: the pool arm is missing")
        rates = [singles[name]["aggregate_tok_s"] for name in card_names]
        expected = dict(zip(card_names, split_shares(level, rates), strict=True))
        require(
            pool["shares"] == expected,
            f"level {level}: pool shares {pool['shares']} do not match the proportional split {expected}",
        )
        faster = max(rates)
        levels.append(
            {
                "level": level,
                "singles": {name: singles[name]["aggregate_tok_s"] for name in card_names},
                "pool": pool["aggregate_tok_s"],
                "shares": dict(pool["shares"]),
                "scaling_vs_faster_card": pool["aggregate_tok_s"] / faster,
                "scales": pool["aggregate_tok_s"] > faster,
                "arms": [singles[name] for name in card_names] + [pool],
            }
        )
    return {"levels": levels, "cards": card_names}


def table(summary: dict) -> str:
    lines = [
        "| Slots | Arm | Aggregate tok/s | Per-slot tok/s (mean / min / max) | Peak temps (C) |",
        "|---:|---|---:|---|---:|",
    ]
    for level in summary["levels"]:
        for arm in level["arms"]:
            per_slot = arm["per_slot_tok_s"]
            temps = ", ".join(
                f"{key.replace('_temp_c', '').replace('_c', '')} {value:.1f}"
                for key, value in arm["thermal"].items()
                if value is not None and key.endswith("_c")
            )
            lines.append(
                f"| {level['level']} | {arm['name']} | {arm['aggregate_tok_s']:.2f} | "
                f"{per_slot['mean']:.2f} / {per_slot['min']:.2f} / {per_slot['max']:.2f} | {temps} |"
            )
        lines.append(
            f"| {level['level']} | **pool vs faster card** | "
            f"{level['scaling_vs_faster_card']:.2f}x | shares {level['shares']} | "
            f"{'scales' if level['scales'] else 'does not scale'} |"
        )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("receipt")
    parser.add_argument("--source-commit", action="store_true", help="print the receipt's source commit")
    args = parser.parse_args()
    receipt = json.loads(Path(args.receipt).read_text())
    if args.source_commit:
        print(receipt["source_commit"])
        return 0
    print(table(summarize(receipt)))
    return 0


if __name__ == "__main__":
    sys.exit(main())

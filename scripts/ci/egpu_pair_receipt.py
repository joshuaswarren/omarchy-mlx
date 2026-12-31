#!/usr/bin/env python3
"""Recompute the two-eGPU agent-slot table from raw waves and per-card temperature samples.

A receipt holds three arms: each card alone, then both cards pooled. Scaling is the
pool's aggregate over the *faster* single card at the same slot count, so a slow
second card cannot flatter the pool. A pool that does not scale is a valid receipt;
the report says so.
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from statistics import median

try:
    from ci import egpu_slots_receipt as one
except ImportError:  # run as a file, or imported as scripts.ci from the repo root
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from ci import egpu_slots_receipt as one

LEVELS, REPEATS, TOKENS, SAMPLE_INTERVAL_S = one.LEVELS, one.REPEATS, one.TOKENS, one.SAMPLE_INTERVAL_S
require = one.require

SCHEMA = "egpu-pair-v1"
ARMS = ((0,), (1,), (0, 1))
START_MAX_C = 50.0
# The 4-bit 4B snapshot is over 2 GiB; an idle card carries a compositor or driver allocation at most.
MODEL_MIN_MIB = 1024
IDLE_MAX_MIB = 512
SERVER_FLAGS = [
    *("--host", "127.0.0.1", "--port", "0", "--prompt-cache-size", "1"),
    *("--decode-concurrency", str(max(LEVELS)), "--prompt-concurrency", str(max(LEVELS))),
]


def split(slots, rates):
    """Slots per card, in proportion to the cards' own rates; every card gets at least one."""
    first = int(slots * rates[0] / sum(rates) + 0.5)
    first = min(max(first, 1), slots - 1)
    return [first, slots - first]


def slot_ids(shares):
    """Contiguous slot ids per card: [3, 1] -> [[0, 1, 2], [3]]."""
    ids, low = [], 0
    for share in shares:
        ids.append(list(range(low, low + share)))
        low += share
    return ids


def check_pool_wave(wave, cards, shares, *, cold, references=None):
    """Validate every card's part of one wave against the wall clock they share."""
    parts = wave["parts"]
    require([p["card"] for p in parts] == list(cards), "wrong card coverage")
    checked = [
        one.check_wave({**part, "wall_ns": wave["wall_ns"]}, len(ids), cold=cold, references=references, ids=ids)
        for part, ids in zip(parts, slot_ids(shares), strict=True)
    ]
    if not cold:
        require(
            max(min(s["first_ns"] for s in p["slots"]) for p in parts)
            < min(max(s["last_ns"] for s in p["slots"]) for p in parts),
            "the cards did not decode at the same time",
        )
    return {
        "aggregate_tok_s": sum(shares) * TOKENS * 1e9 / wave["wall_ns"],
        "slot_tok_s": [rate for c in checked for rate in c["slot_tok_s"]],
        "compute_dispatches": [c["compute_dispatches"] for c in checked],
    }


def digests(wave):
    return {s["slot"]: s["text_sha256"] for part in wave["parts"] for s in part["slots"]}


def summarize_arm(arm, cards, shares_at, samples):
    require(arm["cards"] == list(cards), f"expected the arm for cards {list(cards)}")
    require(len(arm["start_c"]) == 2, "missing start temperature")
    for value in arm["start_c"]:
        one.check_temperature(value)
        require(value <= START_MAX_C, "arm started on a warm card")
    require(len(arm["resident_mib"]) == 2, "missing card residency")
    for card, held in enumerate(arm["resident_mib"]):
        if card in cards:
            require(held >= MODEL_MIN_MIB, "the model was not resident on a card of the arm")
        else:
            require(held <= IDLE_MAX_MIB, "a card outside the arm was in use")
    check_pool_wave(arm["cold"], cards, shares_at(LEVELS[0]), cold=True)
    require(tuple(level["slots"] for level in arm["levels"]) == LEVELS, f"expected slot levels {LEVELS}")
    rows = []
    for level in arm["levels"]:
        shares, rounds = shares_at(level["slots"]), level["rounds"]
        require(level["shares"] == shares, "slot split disagrees with the measured single-card rates")
        require(len(rounds) == REPEATS, "incomplete rounds")
        start_ns, end_ns = level["start_ns"], level["end_ns"]
        require(type(start_ns) is int and type(end_ns) is int and 0 <= start_ns < end_ns, "invalid level window")
        check_pool_wave(level["warmup"], cards, shares, cold=False)
        references = digests(level["warmup"])
        measured = [check_pool_wave(r, cards, shares, cold=False, references=references) for r in rounds]
        per_slot = [median(m["slot_tok_s"][i] for m in measured) for i in range(level["slots"])]
        rows.append(
            {
                "slots": level["slots"],
                "shares": shares,
                "round_aggregate_tok_s": [m["aggregate_tok_s"] for m in measured],
                "aggregate_tok_s": median(m["aggregate_tok_s"] for m in measured),
                "median_slot_tok_s": median(per_slot),
                "worst_slot_tok_s": min(per_slot),
                "compute_dispatches": [m["compute_dispatches"] for m in measured],
                "peak_c": [max(s["c"] for s in one.window_peak(samples[c], start_ns, end_ns)) for c in cards],
            }
        )
    return rows


def check_header(receipt):
    """The one-card header checks, applied to each card, plus what only a pair has."""
    require(receipt["schema"] == SCHEMA, "wrong receipt schema")
    devices, temperature = receipt["devices"], receipt["temperature"]
    require(len(devices) == len(temperature["samples"]) == 2, "expected two cards")
    require(len({d["pci_bus"] for d in devices}) == 2, "expected two distinct cards")
    require(len({d["index"] for d in devices}) == 2, "expected two distinct device pins")
    require(receipt["server_argv"][3:] == SERVER_FLAGS, "server flags differ from the harness")
    require(all(d["exclusive"] is True for d in devices), "another process was resident on a card")
    samples = []
    for device, series in zip(devices, temperature["samples"], strict=True):
        samples.append(
            one.check_header(
                {
                    **receipt,
                    "schema": one.SCHEMA,
                    "device": device,
                    "env": {**receipt["env"], "MLX_OMARCHY_DEVICE_INDEX": str(device["index"])},
                    "temperature": {
                        "sensor": device["sensor"],
                        "sample_interval_s": temperature["sample_interval_s"],
                        "samples": series,
                    },
                }
            )
        )
    return samples


def summarize(receipt):
    samples = check_header(receipt)
    require(len(receipt["arms"]) == len(ARMS), "expected each card alone and the pair")
    singles = [
        summarize_arm(arm, cards, lambda slots: [slots], samples)
        for arm, cards in zip(receipt["arms"][:2], ARMS[:2], strict=True)
    ]
    rates = {row["slots"]: [s[i]["aggregate_tok_s"] for s in singles] for i, row in enumerate(singles[0])}
    pair = summarize_arm(receipt["arms"][2], ARMS[2], lambda slots: split(slots, rates[slots]), samples)
    scaling = [
        {
            "slots": row["slots"],
            "best_single_card": rates[row["slots"]].index(max(rates[row["slots"]])),
            "best_single_tok_s": max(rates[row["slots"]]),
            "pair_tok_s": row["aggregate_tok_s"],
            "scaling": row["aggregate_tok_s"] / max(rates[row["slots"]]),
            "share_of_sum": row["aggregate_tok_s"] / sum(rates[row["slots"]]),
        }
        for row in pair
    ]
    return {
        "singles": singles,
        "pair": pair,
        "scaling": scaling,
        "scales_at_every_level": all(row["scaling"] > 1 for row in scaling),
        "peak_c": [max(s["c"] for s in series) for series in samples],
    }


def report(receipt):
    summary = summarize(receipt)
    require(summary == receipt["summary"], "reported metrics disagree with raw measurements")
    names = [f"{d['device_name']} ({d['pci_bus']})" for d in receipt["devices"]]
    lines = [
        "## Agent slots on two pooled eGPUs",
        "",
        f"`{receipt['provenance']}`",
        "",
        (
            f"Card 0: {names[0]}. Card 1: {names[1]}. {receipt['workload']['model_type']}, mlx-lm {receipt['mlx_lm']}, "
            f"{TOKENS} greedy tokens per slot, median of {REPEATS} rounds."
        ),
        "",
        "| Slots | Card 0 alone tok/s | Card 1 alone tok/s | Pooled tok/s | Split | vs best single | Pooled peak °C (0 / 1) |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for first, second, pair, scale in zip(*summary["singles"], summary["pair"], summary["scaling"], strict=True):
        lines.append(
            f"| {pair['slots']} | {first['aggregate_tok_s']:.2f} | {second['aggregate_tok_s']:.2f} | "
            f"{pair['aggregate_tok_s']:.2f} | {pair['shares'][0]} + {pair['shares'][1]} | {scale['scaling']:.3f}× | "
            f"{pair['peak_c'][0]:.1f} / {pair['peak_c'][1]:.1f} |"
        )
    lines += ["", "| Slots | Card 0 alone peak °C | Card 1 alone peak °C |", "|---:|---:|---:|"]
    for first, second in zip(*summary["singles"], strict=True):
        lines.append(f"| {first['slots']} | {first['peak_c'][0]:.1f} | {second['peak_c'][0]:.1f} |")
    verdict = (
        "The pool beats the faster single card at every slot count."
        if summary["scales_at_every_level"]
        else "The pool does **not** beat the faster single card at every slot count."
    )
    lines += [
        "",
        verdict,
        "",
        (
            f"Peak over the whole run: card 0 **{summary['peak_c'][0]:.1f} °C**, "
            f"card 1 **{summary['peak_c'][1]:.1f} °C** (sampled every {SAMPLE_INTERVAL_S} s)."
        ),
    ]
    return "\n".join(lines)


# --- Synthetic receipt for the negative controls --------------------------------


def synthetic(*, rates=(40.0, 20.0)):
    """A complete, internally consistent receipt; the rates are made up."""
    base = one.synthetic()
    clock = 10_000_000_000

    def wave(cards, shares, *, cached):
        # Per-slot rate is constant, so a card's aggregate grows with its share.
        wall = int(TOKENS * 1e9 / min(rates[c] for c in cards))
        parts = []
        for card, ids in zip(cards, slot_ids(shares), strict=True):
            template = copy.deepcopy(base["levels"][-1]["rounds"][0])
            rows = [template["slots"][i] for i in ids]
            for row in rows:
                row.update(cached_tokens=cached, last_ns=int(TOKENS * 1e9 / rates[card]) - 1_000_000)
            parts.append({"card": card, **{k: template[k] for k in ("trace_before", "trace_after", "cache_after")}, "slots": rows})
        return {"wall_ns": wall, "parts": parts}

    arms = []
    for cards in ARMS:

        def shares_at(slots, cards=cards):
            return [slots] if len(cards) == 1 else split(slots, rates)

        cold = wave(cards, shares_at(LEVELS[0]), cached=0)
        clock += cold["wall_ns"]
        levels = []
        for slots in LEVELS:
            waves = [wave(cards, shares_at(slots), cached=1480) for _ in range(REPEATS + 1)]
            start, clock = clock, clock + sum(w["wall_ns"] for w in waves)
            levels.append(
                {
                    "slots": slots,
                    "shares": shares_at(slots),
                    "start_ns": start,
                    "end_ns": clock,
                    "warmup": waves[0],
                    "rounds": waves[1:],
                }
            )
        resident = [3000.0 if card in cards else 10.0 for card in range(2)]
        arms.append(
            {"cards": list(cards), "start_c": [40.0, 40.0], "resident_mib": resident, "cold": cold, "levels": levels}
        )
    step = int(SAMPLE_INTERVAL_S * 1e9)
    devices = [{**base["device"], "index": i, "pci_bus": f"0000:0{3 + i}:00.0", "exclusive": True} for i in range(2)]
    env = {k: v for k, v in base["env"].items() if k != "MLX_OMARCHY_DEVICE_INDEX"}
    receipt = {
        **{k: base[k] for k in ("source_commit", "started_utc", "kernel", "provenance", "runtime", "mlx_lm")},
        **{k: base[k] for k in ("command", "workload")},
        "server_argv": ["mlx_lm.server", "--model", "synthetic", *SERVER_FLAGS],
        "schema": SCHEMA,
        "env": env,
        "devices": devices,
        "arms": arms,
        "temperature": {
            "sample_interval_s": SAMPLE_INTERVAL_S,
            "samples": [[{"t_ns": t, "c": 60.0 + 5 * i} for t in range(10_000_000_000, clock, step)] for i in range(2)],
        },
    }
    receipt["summary"] = summarize(receipt)
    return receipt


def negative_controls():
    """Every planted defect must fail with its message. Returns the defects that did not."""
    pair_round = lambda r: r["arms"][2]["levels"][2]["rounds"][0]
    cases = [
        ("schema", lambda r: r.update(schema=one.SCHEMA), "wrong receipt schema"),
        ("same-card", lambda r: r["devices"][1].update(pci_bus=r["devices"][0]["pci_bus"]), "two distinct cards"),
        ("same-pin", lambda r: r["devices"][1].update(index=0), "two distinct device pins"),
        ("contended", lambda r: r["devices"][0].update(exclusive=False), "another process was resident"),
        ("no-reopen", lambda r: r["devices"][1].update(reopen=False), "incomplete GPU identity"),
        ("missing-baseline", lambda r: r["arms"].pop(1), "each card alone and the pair"),
        ("arm-order", lambda r: r["arms"].reverse(), "expected the arm for cards"),
        ("warm-start", lambda r: r["arms"][2].update(start_c=[40.0, 70.0]), "started on a warm card"),
        ("both-servers-on-one-card", lambda r: r["arms"][2].update(resident_mib=[6000.0, 10.0]), "not resident on a card"),
        ("busy-other-card", lambda r: r["arms"][0].update(resident_mib=[3000.0, 9000.0]), "outside the arm was in use"),
        ("server-flags", lambda r: r["server_argv"].__setitem__(-1, "1"), "server flags differ"),
        ("idle-card", lambda r: pair_round(r)["parts"][1].update(trace_after=pair_round(r)["parts"][1]["trace_before"]), "no Vulkan compute dispatches"),
        ("one-card-pool", lambda r: pair_round(r)["parts"].pop(), "wrong card coverage"),
        ("serial-cards", lambda r: [s.update(first_ns=s["last_ns"] - 1) for s in pair_round(r)["parts"][1]["slots"]], "decode at the same time"),
        ("split", lambda r: r["arms"][2]["levels"][0].update(shares=[2, 2]), "slot split disagrees"),
        ("levels", lambda r: r["arms"][0]["levels"][1].update(slots=6), "expected slot levels"),
        ("digest", lambda r: pair_round(r)["parts"][0]["slots"][0].update(text_sha256="e" * 64), "greedy output changed"),
        ("cold-hit", lambda r: r["arms"][2]["cold"]["parts"][1]["slots"][0].update(cached_tokens=9), "cold wave hit the prompt cache"),
        ("no-samples", lambda r: r["temperature"]["samples"].pop(), "expected two cards"),
        ("stalled", lambda r: r["temperature"]["samples"].__setitem__(1, r["temperature"]["samples"][1][::20]), "temperature coverage"),
        ("summary", lambda r: r["summary"]["scaling"][0].update(scaling=2.0), "disagree with raw"),
        ("peak", lambda r: r["temperature"]["samples"][1][3].update(c=99.0), "disagree with raw"),
    ]
    survived = []
    for name, mutate, message in cases:
        receipt = synthetic()
        mutate(receipt)
        try:
            if name not in ("summary", "peak"):
                receipt["summary"] = summarize(receipt)
            report(receipt)
        except (ValueError, TypeError, KeyError, IndexError, AttributeError) as exc:
            if message not in str(exc):
                survived.append((name, f"wrong message: {exc}"))
        else:
            survived.append((name, "accepted"))
    return survived


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path, nargs="?")
    parser.add_argument("--negative-controls", action="store_true", help="run the planted-defect suite")
    parser.add_argument("--source-commit", action="store_true", help="print only the validated source commit")
    args = parser.parse_args()
    if args.negative_controls:
        failures = negative_controls()
        if failures:
            parser.exit(1, "negative controls failed:\n" + "\n".join(f"  {n}: {m}" for n, m in failures) + "\n")
        print("negative controls: every planted defect rejected")
    elif args.receipt:
        try:
            loaded = json.loads(args.receipt.read_text())
            text = report(loaded)
            print(loaded["source_commit"] if args.source_commit else text)
        except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError, OverflowError) as exc:
            parser.exit(1, f"invalid eGPU pair receipt: {exc}\n")
    else:
        parser.error("a receipt path or --negative-controls is required")

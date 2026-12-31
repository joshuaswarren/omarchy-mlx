#!/usr/bin/env python3
"""Fail an eGPU pool soak when any card reaches the thermal ceiling.

Every number is recomputed from the raw temperature samples and waves. A card at or over the
ceiling fails the run, and its report still lists every card's peak. A run under the ceiling
passes only if all eight slots kept every card busy for the full ten minutes with unbroken
temperature coverage, so a short, idle or half-sampled run cannot pass as a cool one.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from itertools import pairwise
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ci import egpu_slots_receipt as slots_gate
from ci.egpu_slots_receipt import TOKENS, require

SCHEMA = "egpu-pool-soak-v1"
SLOTS = 8
SOAK_SECONDS = 600
# 10 C under the ~100 C critical limit the Arc Pro B60 reports (receipts/2026-12-10-b60-timing-
# variance-pcie-runtime-pm.md). A run may use a lower ceiling, never a higher one.
CEILING_C = 90.0
# Between two waves a card waits only for the probe reads.
MAX_IDLE_GAP_S = 2.0
MIN_BUSY_FRACTION = 0.95


def split(cards):
    """Slots per card: as even as possible, earlier cards take the remainder."""
    require(1 <= cards <= SLOTS, f"a pool needs 1 to {SLOTS} cards")
    base, extra = divmod(SLOTS, cards)
    return [base + (i < extra) for i in range(cards)]


def check_device(receipt, device):
    """Hold one card to the single-card slot contract; return its temperature samples."""
    view = {
        **receipt,
        # v1: a soak records no idle window, fan, admission or acoustic evidence, which v2 requires.
        "schema": "egpu-slots-v1",
        "env": {**receipt["env"], "MLX_OMARCHY_DEVICE_INDEX": str(device["index"])},
        "workload": {**receipt["workload"], "levels": list(slots_gate.LEVELS)},
        "levels": [{"slots": slots} for slots in slots_gate.LEVELS],
        # Reopen is judged in check_load: a card that overheated must still get its peak reported.
        "device": {**device, "reopen": True},
        "temperature": device["temperature"],
    }
    return slots_gate.check_header(view)


def check_load(device, samples):
    """Prove the card carried its slots for the whole soak; return its throughput."""
    require(device["reopen"] is True, "GPU reopen failed after the soak")
    soak, share = device["soak"], device["slots"]
    start_ns, end_ns, waves = soak["start_ns"], soak["end_ns"], soak["waves"]
    require(type(start_ns) is int and type(end_ns) is int, "invalid soak window")
    require(end_ns - start_ns >= SOAK_SECONDS * 1e9, f"soak shorter than {SOAK_SECONDS} s")
    slots_gate.window_peak(samples, start_ns, end_ns)
    slots_gate.check_wave(device["cold"], share, cold=True)
    require(waves, "no waves in the soak")
    for wave in waves:
        slots_gate.check_wave(wave, share, cold=False)
    edges = [(start_ns, start_ns)] + [(w["start_ns"], w["start_ns"] + w["wall_ns"]) for w in waves] + [(end_ns, end_ns)]
    gaps = [after[0] - before[1] for before, after in pairwise(edges)]
    require(min(gaps) >= 0, "waves overlap or leave the soak window")
    require(max(gaps) <= MAX_IDLE_GAP_S * 1e9, "card went idle between waves")
    busy = sum(w["wall_ns"] for w in waves) / (end_ns - start_ns)
    require(busy >= MIN_BUSY_FRACTION, "card was not busy for the whole soak")
    return {
        "soak_s": (end_ns - start_ns) / 1e9,
        "waves": len(waves),
        "busy_fraction": busy,
        "tok_s": len(waves) * share * TOKENS * 1e9 / (end_ns - start_ns),
    }


def summarize(receipt):
    require(receipt["schema"] == SCHEMA, "wrong receipt schema")
    workload, ceiling, devices = receipt["workload"], receipt["ceiling_c"], receipt["devices"]
    require(workload["slots"] == SLOTS and workload["soak_s"] == SOAK_SECONDS, "soak constants changed")
    require(type(ceiling) in (int, float) and 0 < ceiling <= CEILING_C, f"ceiling must be at most {CEILING_C} C")
    require(isinstance(receipt["uncovered"], list), "missing the list of eGPUs outside the pool")
    require([d["slots"] for d in devices] == split(len(devices)), f"pool does not carry {SLOTS} slots")
    require(len({d["pci_bus"] for d in devices}) == len(devices), "a card is listed twice")
    checked = [(device, check_device(receipt, device)) for device in devices]
    rows = []
    for device, samples in checked:
        hottest = max(samples, key=lambda s: s["c"])
        rows.append(
            {
                "index": device["index"],
                "device_name": device["device_name"],
                "pci_bus": device["pci_bus"],
                "slots": device["slots"],
                "peak_c": hottest["c"],
                "peak_at_s": (hottest["t_ns"] - samples[0]["t_ns"]) / 1e9,
                "temperature_samples": len(samples),
                "over_ceiling": hottest["c"] >= ceiling,
            }
        )
    passed = not any(row["over_ceiling"] for row in rows)
    # A tripped run is cut short on purpose, so only a cool run has a full soak to prove.
    if passed:
        for row, (device, samples) in zip(rows, checked, strict=True):
            row["load"] = check_load(device, samples)
    return {"verdict": "pass" if passed else "over_ceiling", "ceiling_c": ceiling, "devices": rows}


def report(receipt):
    summary = summarize(receipt)
    require(summary == receipt["summary"], "reported metrics disagree with raw measurements")
    passed, ceiling = summary["verdict"] == "pass", summary["ceiling_c"]
    hot = [f"{row['index']}: {row['device_name']}" for row in summary["devices"] if row["over_ceiling"]]
    lines = [
        "## Ten-minute thermal soak of the eGPU pool",
        "",
        (
            f"**PASS**: every card stayed below {ceiling:.1f} °C for {SOAK_SECONDS} s with {SLOTS} slots."
            if passed
            else f"**FAIL**: reached the {ceiling:.1f} °C ceiling: {', '.join(hot)}. The load was stopped."
        ),
        "",
        f"`{receipt['provenance']}`",
        "",
        "| Card | PCI | Slots | Peak °C | Margin °C | Peak at s | Samples | Soak s | Waves | tok/s |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary["devices"]:
        load = row.get("load")
        soak = f"{load['soak_s']:.1f} | {load['waves']} | {load['tok_s']:.2f}" if load else "stopped | - | -"
        lines.append(
            f"| {row['index']}: {row['device_name']} | {row['pci_bus']} | {row['slots']} | {row['peak_c']:.1f} | "
            f"{ceiling - row['peak_c']:.1f} | {row['peak_at_s']:.1f} | {row['temperature_samples']} | {soak} |"
        )
    if receipt["uncovered"]:
        names = ", ".join(f"{card['name']} ({card['pci_bus']})" for card in receipt["uncovered"])
        lines += ["", f"Not in the pool and not measured (no usable Vulkan driver): {names}."]
    return "\n".join(lines)


# --- Synthetic receipt for the negative controls --------------------------------


def synthetic(*, cards=2, peak=70.0):
    """A complete, internally consistent receipt; every reading is made up."""
    base = slots_gate.synthetic()
    level = base["levels"][0]
    wall = level["rounds"][0]["wall_ns"]
    start = 10_000_000_000
    step = int(slots_gate.SAMPLE_INTERVAL_S * 1e9)
    count = -(-SOAK_SECONDS * 10**9 // wall)
    end = start + count * wall
    times = range(start - 2 * step, end + 1, step)

    def wave(share, template, **extra):
        rows = [{**template["slots"][0], "slot": i} for i in range(share)]
        return {**copy.deepcopy({k: v for k, v in template.items() if k != "slots"}), "slots": rows, **extra}

    devices = []
    for i, share in enumerate(split(cards)):
        devices.append(
            {
                **base["device"],
                "index": i,
                "pci_bus": f"0000:0{i + 1}:00.0",
                "slots": share,
                "temperature": {
                    "sensor": base["device"]["sensor"],
                    "sample_interval_s": slots_gate.SAMPLE_INTERVAL_S,
                    "samples": [{"t_ns": t, "c": peak - 10 + 10 * n / (len(times) - 1)} for n, t in enumerate(times)],
                },
                "cold": wave(share, base["cold"]),
                "soak": {
                    "start_ns": start,
                    "end_ns": end,
                    "waves": [wave(share, level["rounds"][0], start_ns=start + n * wall) for n in range(count)],
                },
            }
        )
    receipt = {k: v for k, v in base.items() if k not in ("device", "temperature", "cold", "levels", "summary")}
    receipt.update(schema=SCHEMA, ceiling_c=CEILING_C, uncovered=[], devices=devices)
    receipt["workload"] = {**base["workload"], "slots": SLOTS, "soak_s": SOAK_SECONDS}
    del receipt["workload"]["levels"], receipt["env"]["MLX_OMARCHY_DEVICE_INDEX"]
    receipt["summary"] = summarize(receipt)
    return receipt


def negative_controls():
    """Every planted defect must fail with its message. Returns the defects that did not."""

    def last(r):
        return r["devices"][-1]

    def cut(r, first, end=None):
        del last(r)["temperature"]["samples"][first:end]

    cases = [
        ("schema", lambda r: r.update(schema="egpu-slots-v1"), "wrong receipt schema"),
        ("raised-ceiling", lambda r: r.update(ceiling_c=CEILING_C + 1), "ceiling must be at most"),
        ("fewer-slots", lambda r: r["workload"].update(slots=4), "soak constants changed"),
        ("short-target", lambda r: r["workload"].update(soak_s=60), "soak constants changed"),
        ("dropped-card", lambda r: r["devices"].pop(), "does not carry 8 slots"),
        ("no-cards", lambda r: r["devices"].clear(), "a pool needs"),
        ("same-card", lambda r: last(r).update(pci_bus=r["devices"][0]["pci_bus"]), "listed twice"),
        ("internal-gpu", lambda r: last(r).update(external=False), "incomplete GPU identity"),
        ("wheel", lambda r: r["runtime"]["files"][0].update(match=False), "unverified wheel"),
        ("no-samples", lambda r: last(r)["temperature"].update(samples=[]), "no temperature samples"),
        ("sampling-stall", lambda r: cut(r, 100, 110), "sampling stalled"),
        ("sampling-stopped", lambda r: cut(r, -20), "after the last temperature sample"),
        ("reopen", lambda r: last(r).update(reopen=False), "GPU reopen failed"),
        ("cut-short", lambda r: last(r)["soak"].update(end_ns=last(r)["soak"]["end_ns"] - 10 * 10**9), "soak shorter"),
        ("idle-gap", lambda r: last(r)["soak"]["waves"].pop(5), "card went idle"),
        ("lost-slot", lambda r: last(r)["soak"]["waves"][3]["slots"].pop(), "wrong slot coverage"),
        ("cpu-only", lambda r: last(r)["soak"]["waves"][3].update(trace_after=last(r)["soak"]["waves"][3]["trace_before"]), "no Vulkan compute dispatches"),
        ("hidden-peak", lambda r: last(r)["temperature"]["samples"][50].update(c=CEILING_C + 5), "disagree with raw"),
        ("lowered-peak", lambda r: r["summary"]["devices"][0].update(peak_c=20.0), "disagree with raw"),
    ]
    survived = []
    for name, mutate, message in cases:
        receipt = synthetic()
        mutate(receipt)
        try:
            if name not in ("hidden-peak", "lowered-peak"):
                receipt["summary"] = summarize(receipt)
            report(receipt)
        except (ValueError, TypeError, KeyError, IndexError, AttributeError) as exc:
            if message not in str(exc):
                survived.append((name, f"wrong message: {exc}"))
        else:
            survived.append((name, "accepted"))
    return survived


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path, nargs="?")
    parser.add_argument("--negative-controls", action="store_true", help="run the planted-defect suite instead")
    args = parser.parse_args()
    if args.negative_controls:
        failures = negative_controls()
        if failures:
            parser.exit(1, "negative controls failed:\n" + "\n".join(f"  {n}: {m}" for n, m in failures) + "\n")
        print("negative controls: every planted defect rejected")
        return
    if not args.receipt:
        parser.error("a receipt path or --negative-controls is required")
    try:
        receipt = json.loads(args.receipt.read_text())
        print(report(receipt))
    except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError, OverflowError) as exc:
        parser.exit(1, f"invalid eGPU pool soak receipt: {exc}\n")
    if receipt["summary"]["verdict"] != "pass":
        parser.exit(1, "eGPU pool soak failed: a card reached the thermal ceiling\n")


if __name__ == "__main__":
    main()

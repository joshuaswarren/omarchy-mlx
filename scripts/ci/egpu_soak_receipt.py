#!/usr/bin/env python3
"""Recompute the eGPU soak result (peaks, fans, throttle events) from raw waves and samples.

The soak must be ten minutes of back-to-back waves with telemetry throughout; a shorter run,
an idle gap or a sampling stall is rejected. Throttling is a result, never a failure.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from collections import Counter
from datetime import datetime, timedelta
from itertools import pairwise
from pathlib import Path
from statistics import median

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ci import egpu_slots_receipt as slots_gate
from ci.egpu_slots_receipt import LEVELS, SAMPLE_INTERVAL_S, TOKENS, check_wave, require

SCHEMA = "egpu-soak-v1"
SOAK_SECONDS = 600
# "Continuous": the card may wait only for the probe reads between two waves.
MAX_IDLE_GAP_S = 2.0
MIN_BUSY_FRACTION = 0.95
REPORTED_EVENTS = 40

# What each driver reason means. A reason a newer driver adds is reported as "other".
KINDS = {
    "thermal": (
        "sw_thermal_slowdown", "hw_thermal_slowdown", "cpufreq_cap",
        "thermal", "prochot", "ratl", "vr_thermalert",
    ),
    "power": ("sw_power_cap", "hw_power_brake_slowdown", "pl1", "pl2", "pl4", "vr_tdc"),
    # Voltage limits hold the clock at the top of its boost range on a healthy card.
    "voltage": ("board_limit", "reliability"),
    "hardware": ("hw_slowdown",),
}


def kind_of(reason):
    name = reason.rsplit(":", 1)[-1]
    return next((kind for kind, names in KINDS.items() if name in names), "other")


def utc(clock, t_ns):
    """Wall time of a monotonic reading, from the run's one clock anchor."""
    moment = datetime.fromisoformat(clock["utc"]) + timedelta(microseconds=(t_ns - clock["monotonic_ns"]) / 1000)
    return moment.isoformat(timespec="milliseconds")


def throttled(previous, sample):
    """Reasons in force at `sample`, or whose time counter advanced since `previous`."""
    reasons = set(sample["active"])
    if previous is not None:
        before = previous["counters_us"]
        reasons |= {name for name, value in sample["counters_us"].items() if value > before[name]}
    return reasons


def throttle_events(samples, clock):
    """One event per unbroken run of samples throttled for the same reason."""
    events, open_events = [], {}
    previous = None
    for sample in samples:
        now = throttled(previous, sample)
        for reason in sorted(now - open_events.keys()):
            event = {
                "reason": reason,
                "kind": kind_of(reason),
                "start_utc": utc(clock, sample["t_ns"]),
                "start_ns": sample["t_ns"],
                "active_at_start": previous is None,
                "peak_gpu_c": sample["c"],
                "peak_cpu_c": sample["cpu_c"],
                "counter_before_us": (previous or sample)["counters_us"].get(reason),
            }
            open_events[reason] = event
            events.append(event)
        for reason, event in list(open_events.items()):
            if reason in now:
                event["peak_gpu_c"] = max(event["peak_gpu_c"], sample["c"])
                event["peak_cpu_c"] = max(event["peak_cpu_c"], sample["cpu_c"])
            else:
                close(open_events.pop(reason), sample, clock, ended=True)
        previous = sample
    for event in open_events.values():
        close(event, samples[-1], clock, ended=False)
    return events


def close(event, sample, clock, *, ended):
    before = event.pop("counter_before_us")
    event["end_utc"] = utc(clock, sample["t_ns"]) if ended else None
    event["duration_s"] = (sample["t_ns"] - event.pop("start_ns")) / 1e9
    event["throttled_us"] = None if before is None else sample["counters_us"][event["reason"]] - before


def check_telemetry(receipt):
    telemetry = receipt["telemetry"]
    require(telemetry["gpu_throttle_source"], "no GPU throttle source")
    require(telemetry["sample_interval_s"] == SAMPLE_INTERVAL_S, "telemetry cadence changed")
    clock = telemetry["clock"]
    require(datetime.fromisoformat(clock["utc"]).utcoffset() == timedelta(0), "clock anchor is not UTC")
    require(type(clock["monotonic_ns"]) is int, "invalid clock anchor")
    samples = slots_gate.check_samples(telemetry["samples"])
    for sample in samples:
        slots_gate.check_temperature(sample["cpu_c"])
        fans = (sample["gpu_fan_rpm"], sample["host_fan_rpm"])
        require(any(f is not None for f in fans), "no fan reading")
        require(all(f is None or (type(f) is int and f >= 0) for f in fans), "invalid fan reading")
        require(type(sample["gpu_mhz"]) is int and sample["gpu_mhz"] >= 0, "invalid GPU clock")
        require(all(isinstance(r, str) for r in sample["active"]), "invalid throttle reason")
    for field in ("gpu_fan_rpm", "host_fan_rpm"):
        require(len({s[field] is None for s in samples}) == 1, "a fan disappeared during the soak")
    for before, after in pairwise(samples):
        a, b = before["counters_us"], after["counters_us"]
        require(a.keys() == b.keys() and all(b[k] >= a[k] for k in a), "throttle counters went backwards")
    return samples, clock


def peak(samples, field, clock):
    readings = [s for s in samples if s[field] is not None]
    if not readings:
        return None
    top = max(readings, key=lambda s: s[field])
    return {"value": top[field], "utc": utc(clock, top["t_ns"])}


def tokens_between(waves, slots, start_ns, end_ns):
    """Completion tokens in a window, spreading each wave's tokens evenly over its wall time."""
    total = 0.0
    for wave in waves:
        overlap = min(end_ns, wave["start_ns"] + wave["wall_ns"]) - max(start_ns, wave["start_ns"])
        total += slots * TOKENS * max(0, overlap) / wave["wall_ns"]
    return total


def summarize(receipt):
    slots_gate.check_identity(receipt, SCHEMA)
    workload, soak = receipt["workload"], receipt["soak"]
    slots = workload["slots"]
    require(slots in LEVELS and workload["soak_s"] == SOAK_SECONDS, "workload constants changed")
    samples, clock = check_telemetry(receipt)

    start_ns, end_ns, waves = soak["start_ns"], soak["end_ns"], soak["waves"]
    require(type(start_ns) is int and type(end_ns) is int, "invalid soak window")
    require(end_ns - start_ns >= SOAK_SECONDS * 1e9, f"soak shorter than {SOAK_SECONDS} s")
    inside = slots_gate.window_peak(samples, start_ns, end_ns)

    check_wave(receipt["cold"], slots, cold=True)
    # The soak needs an occupied card, which the idle-gap gate below proves, not per-slot rates.
    check_wave(receipt["warmup"], slots, cold=False, overlap=False)
    for wave in waves:
        check_wave(wave, slots, cold=False, overlap=False)
        require(type(wave["start_ns"]) is int, "invalid wave start")
    bounds = [start_ns]
    for wave in waves:
        bounds += [wave["start_ns"], wave["start_ns"] + wave["wall_ns"]]
    bounds.append(end_ns)
    require(bounds == sorted(bounds), "waves overlap or leave the soak window")
    gaps = [(b - a) / 1e9 for a, b in zip(bounds[::2], bounds[1::2], strict=True)]
    require(max(gaps) <= MAX_IDLE_GAP_S, "inference loop went idle")
    busy = sum(w["wall_ns"] for w in waves) / (end_ns - start_ns)
    require(busy >= MIN_BUSY_FRACTION, "inference loop went idle")

    # A text that differs from the warm-up under sustained heat is reported, not hidden.
    references = [s["text_sha256"] for s in receipt["warmup"]["slots"]]
    changed = sum(s["text_sha256"] != references[s["slot"]] for w in waves for s in w["slots"])

    events = throttle_events(inside, clock)
    minutes = []
    for minute in range(SOAK_SECONDS // 60):
        low, high = start_ns + minute * 60 * 10**9, start_ns + (minute + 1) * 60 * 10**9
        rows = [s for s in inside if low <= s["t_ns"] < high]
        minutes.append(
            {
                "minute": minute + 1,
                "tok_s": tokens_between(waves, slots, low, high) / 60,
                "max_gpu_c": max(s["c"] for s in rows),
                "max_cpu_c": max(s["cpu_c"] for s in rows),
                "max_gpu_fan_rpm": max((s["gpu_fan_rpm"] for s in rows if s["gpu_fan_rpm"] is not None), default=None),
                "max_host_fan_rpm": max((s["host_fan_rpm"] for s in rows if s["host_fan_rpm"] is not None), default=None),
                "median_gpu_mhz": median(s["gpu_mhz"] for s in rows),
            }
        )
    return {
        "duration_s": (end_ns - start_ns) / 1e9,
        "waves": len(waves),
        "completion_tokens": len(waves) * slots * TOKENS,
        "busy_fraction": busy,
        "changed_outputs": changed,
        "samples": len(inside),
        "max_gpu_c": peak(inside, "c", clock),
        "max_cpu_c": peak(inside, "cpu_c", clock),
        "max_gpu_fan_rpm": peak(inside, "gpu_fan_rpm", clock),
        "max_host_fan_rpm": peak(inside, "host_fan_rpm", clock),
        "minutes": minutes,
        "throttle_events": events,
        "throttle_event_counts": dict(sorted(Counter(e["kind"] for e in events).items())),
    }


def report(receipt):
    summary = summarize(receipt)
    require(summary == receipt["summary"], "reported metrics disagree with raw measurements")
    device = receipt["device"]

    def rpm(value):
        return "none" if value is None else f"{value:.0f}"

    def reading(name, entry, unit):
        return f"| {name} | none | |" if entry is None else f"| {name} | {entry['value']:.0f} {unit} | {entry['utc']} |"

    lines = [
        "## Sustained-load thermal soak on one eGPU",
        "",
        f"`{receipt['provenance']}`",
        "",
        (
            f"{device['index']}: {device['device_name']} ({device['driver']}), {receipt['workload']['model_type']}, "
            f"{receipt['workload']['slots']} slots, {summary['duration_s']:.0f} s, {summary['waves']} waves, "
            f"{summary['completion_tokens']} tokens, {100 * summary['busy_fraction']:.1f}% of the time in a wave, "
            f"{summary['samples']} telemetry samples, {summary['changed_outputs']} outputs changed from the warm-up."
        ),
        "",
        "| Maximum | Reading | UTC |",
        "|---|---:|---|",
        reading("GPU temperature", summary["max_gpu_c"], "°C"),
        reading("CPU temperature", summary["max_cpu_c"], "°C"),
        reading("GPU fan", summary["max_gpu_fan_rpm"], "RPM"),
        reading("Host fan", summary["max_host_fan_rpm"], "RPM"),
        "",
        "| Minute | tok/s | Max GPU °C | Max CPU °C | GPU fan RPM | Host fan RPM | GPU MHz |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary["minutes"]:
        lines.append(
            f"| {row['minute']} | {row['tok_s']:.2f} | {row['max_gpu_c']:.1f} | {row['max_cpu_c']:.1f} | "
            f"{rpm(row['max_gpu_fan_rpm'])} | {rpm(row['max_host_fan_rpm'])} | {row['median_gpu_mhz']:.0f} |"
        )
    events = summary["throttle_events"]
    counts = ", ".join(f"{n} {kind}" for kind, n in summary["throttle_event_counts"].items()) or "none"
    lines += ["", f"Automatic throttle events: **{counts}** ({receipt['telemetry']['gpu_throttle_source']})."]
    if events:
        lines += [
            "",
            "| Start UTC | End UTC | Seconds | Kind | Reason | Peak GPU °C | Peak CPU °C |",
            "|---|---|---:|---|---|---:|---:|",
        ]
        # Heat first: a flapping power limit must not push a thermal event out of the table.
        shown = sorted(events, key=lambda e: e["kind"] != "thermal")[:REPORTED_EVENTS]
        for event in sorted(shown, key=lambda e: e["start_utc"]):
            lines.append(
                f"| {event['start_utc']} | {event['end_utc'] or 'still active'} | {event['duration_s']:.1f} | "
                f"{event['kind']} | {event['reason']} | {event['peak_gpu_c']:.1f} | {event['peak_cpu_c']:.1f} |"
            )
        if len(events) > len(shown):
            lines += ["", f"{len(events) - len(shown)} more events are in the receipt."]
    return "\n".join(lines)


# --- Synthetic receipt for the negative controls --------------------------------


def synthetic(*, slots=8, wave_s=3.2):
    """A complete, internally consistent soak with one thermal event; every number is made up."""
    receipt = slots_gate.synthetic(slot_rate=TOKENS / wave_s)
    level = next(row for row in receipt["levels"] if row["slots"] == slots)
    warm = level["warmup"]
    cold = copy.deepcopy(warm)
    for row in cold["slots"]:
        row["cached_tokens"] = 0
    start_ns = 10_000_000_000
    waves, cursor = [], start_ns
    while cursor < start_ns + SOAK_SECONDS * 10**9:
        waves.append({**copy.deepcopy(warm), "start_ns": cursor + 10_000_000})
        cursor = waves[-1]["start_ns"] + warm["wall_ns"]
    samples = []
    for i, t_ns in enumerate(range(start_ns, cursor + 1, int(SAMPLE_INTERVAL_S * 1e9))):
        hot = 600 <= i < 610
        samples.append(
            {
                "t_ns": t_ns,
                "c": 84.0 if hot else 70.0,
                "cpu_c": 66.0,
                "gpu_mhz": 2100 if hot else 2700,
                "gpu_fan_rpm": 1900 if hot else 1600,
                "host_fan_rpm": 1500,
                "active": ["gpu:sw_thermal_slowdown"] if hot else [],
                "counters_us": {"gpu:sw_thermal_slowdown": 1000 + 500_000 * max(0, min(i, 609) - 599)},
            }
        )
    for key in ("levels", "temperature", "summary"):
        del receipt[key]
    del receipt["workload"]["levels"]
    receipt["workload"].update(slots=slots, soak_s=SOAK_SECONDS)
    receipt.update(
        schema=SCHEMA,
        cold=cold,
        warmup=warm,
        soak={"start_ns": start_ns, "end_ns": cursor, "waves": waves},
        telemetry={
            "gpu_throttle_source": "synthetic",
            "cpu_throttle_channels": [],
            "sample_interval_s": SAMPLE_INTERVAL_S,
            "clock": {"monotonic_ns": start_ns, "utc": "2026-12-30T00:00:00+00:00"},
            "samples": samples,
        },
    )
    receipt["summary"] = summarize(receipt)
    return receipt


def negative_controls():
    """Every planted defect must fail with its message. Returns the defects that did not."""

    def drop_samples(r, low, high):
        r["telemetry"]["samples"] = r["telemetry"]["samples"][:low] + r["telemetry"]["samples"][high:]

    def shorten(r):
        r["soak"]["waves"] = r["soak"]["waves"][:-5]
        last = r["soak"]["waves"][-1]
        r["soak"]["end_ns"] = last["start_ns"] + last["wall_ns"]

    def sample(r, i=100):
        return r["telemetry"]["samples"][i]

    cases = [
        ("schema", lambda r: r.update(schema="egpu-slots-v1"), "wrong receipt schema"),
        ("wheel", lambda r: r["runtime"]["files"][0].update(match=False), "unverified wheel"),
        ("short-soak", shorten, "soak shorter than 600 s"),
        ("idle-gap", lambda r: r["soak"]["waves"].pop(50), "inference loop went idle"),
        ("overlap", lambda r: r["soak"]["waves"][5].update(start_ns=r["soak"]["waves"][4]["start_ns"]), "waves overlap"),
        ("short-output", lambda r: r["soak"]["waves"][9]["slots"][0].update(completion_tokens=3), "short completion"),
        ("no-dispatch", lambda r: r["soak"]["waves"][9].update(trace_after=r["soak"]["waves"][9]["trace_before"]), "no Vulkan compute"),
        ("stall", lambda r: drop_samples(r, 200, 210), "temperature sampling stalled"),
        ("late-start", lambda r: drop_samples(r, 0, 10), "started before the first temperature sample"),
        ("early-stop", lambda r: drop_samples(r, -10, len(r["telemetry"]["samples"])), "ended after the last temperature sample"),
        ("no-cpu", lambda r: sample(r).update(cpu_c=None), "invalid temperature"),
        ("no-fan", lambda r: [s.update(gpu_fan_rpm=None, host_fan_rpm=None) for s in r["telemetry"]["samples"]], "no fan reading"),
        ("fan-lost", lambda r: sample(r).update(gpu_fan_rpm=None), "a fan disappeared"),
        ("no-source", lambda r: r["telemetry"].update(gpu_throttle_source=""), "no GPU throttle source"),
        ("counter", lambda r: sample(r)["counters_us"].update({"gpu:sw_thermal_slowdown": 0}), "counters went backwards"),
        ("clock", lambda r: r["telemetry"]["clock"].update(utc="2026-12-30T00:00:00+05:00"), "not UTC"),
        ("hidden-event", lambda r: r["summary"].update(throttle_events=[]), "disagree with raw"),
        ("hidden-peak", lambda r: sample(r).update(c=99.0), "disagree with raw"),
    ]
    survived = []
    for name, mutate, message in cases:
        receipt = synthetic()
        mutate(receipt)
        try:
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
    args = parser.parse_args()
    if args.negative_controls:
        failures = negative_controls()
        if failures:
            parser.exit(1, "negative controls failed:\n" + "\n".join(f"  {n}: {m}" for n, m in failures) + "\n")
        print("negative controls: every planted defect rejected")
    elif args.receipt:
        try:
            print(report(json.loads(args.receipt.read_text())))
        except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError, OverflowError) as exc:
            parser.exit(1, f"invalid eGPU soak receipt: {exc}\n")
    else:
        parser.error("a receipt path or --negative-controls is required")

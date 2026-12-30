#!/usr/bin/env python3
"""Recompute the eGPU scaling table from raw worker timings and thermal samples."""

import argparse
import json
import re
from datetime import datetime
from pathlib import Path
from statistics import median

WIDTHS = (1, 2, 3)
TOKENS = 64
REPEATS = 3


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_temperature(value):
    require(type(value) in (float, int) and 0 < value < 130, "invalid temperature")


def check_wave(wave, indices, reference, *, warmup):
    wall = wave["wall_ns"]
    slots = wave["slots"]
    require(type(wall) is int and wall > 0, "invalid wall time")
    require([s["index"] for s in slots] == indices, "wrong worker coverage")
    for slot in slots:
        require(slot["completion_tokens"] == TOKENS, "short completion")
        require(
            (slot["prompt_tokens"], slot["ids_digest"]) == reference,
            "prompt length or greedy output differs from solo",
        )
        first, last = slot["first_ns"], slot["last_ns"]
        require(
            type(first) is int and type(last) is int and 0 < first < last <= wall,
            "invalid inter-token window",
        )
        dispatches = slot["vk_compute_dispatches"]
        require(type(dispatches) is int and dispatches > 0, "missing Vulkan dispatch trace")
        if not warmup:
            check_temperature(slot["before_c"])
            check_temperature(slot["after_c"])
    if not warmup:
        require(
            max(s["first_ns"] for s in slots) < min(s["last_ns"] for s in slots),
            "decode windows did not overlap",
        )
    return sum(s["completion_tokens"] for s in slots) * 1e9 / wall


def summarize(receipt):
    require(receipt["schema"] == "egpu-pool-v1", "wrong receipt schema")
    require(re.fullmatch(r"[a-f0-9]{40}", receipt["source_commit"]), "invalid source commit")
    require(datetime.fromisoformat(receipt["started_utc"]).tzinfo is not None, "missing time zone")
    require(re.match(r"^\d+\.\d+", receipt["mlx_lm"]), "invalid mlx-lm version")
    for key in ("kernel", "command", "provenance"):
        require(receipt[key], f"missing {key}")
    runtime = receipt["runtime"]
    require(
        runtime["dist"] == "mlx-omarchy"
        and runtime["verified"] == "match"
        and runtime["version_match"] is True
        and len(runtime["files"]) == 2
        and all(f["match"] is True and f["sha256"] == f["record_sha256"] for f in runtime["files"]),
        "unverified wheel",
    )
    for key in ("model_sha256", "quantization_sha256", "prompt_sha256"):
        require(re.fullmatch(r"[a-f0-9]{64}", receipt["workload"][key]), f"invalid {key}")
    devices = receipt["devices"]
    indices = [d["index"] for d in devices]
    require(len(indices) == len(set(indices)) == max(WIDTHS), "expected three distinct GPUs")
    for d in devices:
        require(
            d["external"] is True
            and d["reopen"] is True
            and d["device_name"]
            and d["driver"]
            and d["firmware"]
            and d["sensor"],
            "incomplete GPU identity or reopen",
        )
        check_temperature(d["before_c"])
        check_temperature(d["after_c"])

    levels = receipt["levels"]
    require(tuple(level["width"] for level in levels) == WIDTHS, "expected widths 1, 2, 3")
    solo = levels[0]["warmup"]["slots"][0]
    reference = (solo["prompt_tokens"], solo["ids_digest"])
    require(
        type(reference[0]) is int and reference[0] > 0 and re.fullmatch(r"[0-9a-f]{16}", reference[1]),
        "invalid solo reference",
    )
    summaries = []
    for level in levels:
        width, rounds = level["width"], level["rounds"]
        require(len(rounds) == REPEATS, "incomplete rounds")
        check_wave(level["warmup"], indices[:width], reference, warmup=True)
        rates = [check_wave(r, indices[:width], reference, warmup=False) for r in rounds]
        aggregate = median(rates)
        baseline = summaries[0]["aggregate_tok_s"] if summaries else aggregate
        devices = []
        for i, index in enumerate(indices[:width]):
            slots = [r["slots"][i] for r in rounds]
            devices.append(
                {
                    "index": index,
                    "decode_tok_s": median(
                        (s["completion_tokens"] - 1) * 1e9 / (s["last_ns"] - s["first_ns"]) for s in slots
                    ),
                    "before_c": slots[0]["before_c"],
                    "after_c": slots[-1]["after_c"],
                    "max_sample_c": max(max(s["before_c"], s["after_c"]) for s in slots),
                }
            )
        summaries.append(
            {
                "egpus": width,
                "agent_slots": width,
                "round_tok_s": rates,
                "aggregate_tok_s": aggregate,
                "scaling_factor": aggregate / baseline,
                "devices": devices,
            }
        )
    return summaries


def report(receipt):
    rows = summarize(receipt)
    require(rows == receipt["summary"], "reported metrics disagree with raw measurements")
    lines = [
        "## Concurrent eGPU agent slots",
        "",
        f"`{receipt['provenance']}`",
        "",
        " | ".join(f"{d['index']}: {d['device_name']}" for d in receipt["devices"]),
        "",
        "| eGPUs | Slots | Wall tok/s | vs 1 | Decode tok/s by GPU | °C start → end (max sampled) |",
        "|---:|---:|---:|---:|---|---|",
    ]
    for row in rows:
        decode = "; ".join(f"{d['index']}: {d['decode_tok_s']:.2f}" for d in row["devices"])
        temps = "; ".join(
            f"{d['index']}: {d['before_c']:.1f} → {d['after_c']:.1f} ({d['max_sample_c']:.1f})"
            for d in row["devices"]
        )
        lines.append(
            f"| {row['egpus']} | {row['agent_slots']} | {row['aggregate_tok_s']:.2f} | "
            f"{row['scaling_factor']:.3f}× | {decode} | {temps} |"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args()
    try:
        print(report(json.loads(args.receipt.read_text())))
    except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError, OverflowError) as exc:
        parser.exit(1, f"invalid eGPU pool receipt: {exc}\n")

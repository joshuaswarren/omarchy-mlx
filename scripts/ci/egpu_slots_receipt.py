#!/usr/bin/env python3
"""Recompute the single-pool agent-slot table from raw waves, trace deltas and
temperature samples.

Every published number is derived here from the raw receipt: a summary that
disagrees with the raw waves is rejected. The same module builds a synthetic
receipt for the negative controls, so the contract is exercised on hosted CI
without a GPU.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from datetime import datetime
from itertools import pairwise
from pathlib import Path
from statistics import median

SCHEMA = "egpu-slots-v1"
LEVELS = (4, 8, 16)
TOKENS = 128
REPEATS = 3
SAMPLE_INTERVAL_S = 0.5
MAX_SAMPLE_GAP_S = 3.0
# Chat-template tokens that follow the private suffix ("<|im_end|>\\n<|im_start|>assistant\\n"
# and a role header that may merge with the suffix's first byte).
SUFFIX_TEMPLATE_TOKENS = 16
# The shared prefix must dominate every prompt: at least this many times the
# private part a slot is allowed to evaluate.
PREFIX_DOMINANCE = 4
# The MLX-LM release whose server contract this harness was written against:
# the `run()` signature, the streaming usage chunk and the prompt-cache
# fields. Another release fails the gate instead of passing with different
# semantics.
MLX_LM_PIN = "0.31.3"
# Order of MlxOmarchyTraceSnapshot (overlay/mlx/backend/omarchy/trace.h).
TRACE_FIELDS = (
    "gpu_primitive_dispatches",
    "vk_submissions",
    "vk_buffer_copies",
    "vk_buffer_fills",
    "vk_compute_dispatches",
    "omarchy_finalize_calls",
    "commit_calls_with_work",
    "commit_calls_noop",
    "barriers_emitted",
    "barriers_skipped",
    "barriers_compute_scoped",
)

# The system prompt every slot shares: agent rules and a tool schema, the
# shape a coding agent sends on every turn.
PREFIX = """You are the build copilot for a large monorepo. You answer the maintainer's
questions about build failures, test flakes and dependency drift, and you never
guess: every claim cites the command you ran and the lines it printed.

# Working agreements

1. Read before you change. Open the failing test, the module under test and the
   last three commits that touched them. Quote the relevant lines back.
2. Reproduce first. Run the smallest command that shows the failure. If it does
   not reproduce, say so and stop; do not propose a fix for a bug you have not seen.
3. One change at a time. A patch does one thing. Mixing a refactor with a fix
   hides the fix in the diff and makes a revert a regression.
4. Prove it with the same command. The reproduction from step 2 must pass after
   the change and fail before it. Paste both outputs.
5. Keep the receipt. A performance claim carries the machine, the build, the
   model and the exact command. An unlabelled number is not evidence.
6. Respect the lock. One benchmark holds /tmp/m1-gpu.lock on a physical host.
   Never run a measurement on a host that is serving, building or syncing.
7. Leave the tree cleaner. Delete the debug print, the scratch file and the
   stale comment in the same change that introduced them.
8. Stop at the boundary. Do not widen scope: no drive-by renames, no formatting
   of untouched lines, no dependency bumps that the fix does not need.

# Tools you may call

- run(command, timeout_s, cwd): runs a shell command in the repo and returns
  its exit code, stdout and stderr, truncated to 4,000 lines.
- read(path, first_line, last_line): returns the named lines of a file.
- search(query, glob): ripgrep over the tree; the query is a Rust regex.
- git_log(path, n): the last n commits touching a path, with authors and dates.
- gpu_inventory(): the Vulkan devices visible to this process, with PCI bus,
  driver, memory and the current temperature.

Call one tool at a time and wait for its result. Never invent a tool output.
If a tool errors, report the error verbatim and explain what you expected.

# Output format

Answer in short paragraphs. Put commands and their output in fenced blocks with
the language tag. When you list integers, write them in increasing order,
separated by commas, with no spaces and no commentary, and continue until the
requested range is complete or you reach the token limit; never summarize a
range as "and so on". If a range is long, keep going rather than stopping.

# Failure handling

When a build fails, classify it first: compile error, link error, test failure,
timeout, or infrastructure. Give the classification, the failing target, the
first error line and the reproducing command. Only then discuss causes, and
rank causes by the evidence for them, not by how interesting they are.
"""


def suffix(slot):
    """The private tail of one slot: a distinct, open-ended enumeration task."""
    low = 1000 * slot + 1
    return (
        f"\n\nTask {slot:02d}: list the integers from {low} to {low + 1999} in order, "
        "separated by commas. Start immediately with the first number and do not stop early."
    )


def suffix_bound(slot):
    """Tokens a slot may evaluate beyond the shared prefix.

    A byte-level BPE token covers at least one byte, so a suffix can never
    tokenize to more tokens than it has bytes.
    """
    return len(suffix(slot).encode("utf-8")) + SUFFIX_TEMPLATE_TOKENS


def workload_digest():
    digest = hashlib.sha256(PREFIX.encode("utf-8"))
    for slot in range(max(LEVELS)):
        digest.update(suffix(slot).encode("utf-8"))
    return digest.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_temperature(value):
    require(type(value) in (float, int) and 0 < value < 130, "invalid temperature")


def check_trace(trace):
    require(isinstance(trace, dict) and set(trace) == set(TRACE_FIELDS), "Vulkan dispatch trace fields changed")
    for field in TRACE_FIELDS:
        value = trace[field]
        require(type(value) is int and value >= 0, f"invalid trace field {field}")


def check_wave(wave, slots, *, cold, references=None, overlap=True):
    """Validate one wave and return its aggregate and per-slot decode rates.

    `overlap` requires every slot to decode at once, which a per-slot rate needs.
    """
    slot_rows = wave["slots"]
    require([s["slot"] for s in slot_rows] == list(range(slots)), "wrong slot coverage")
    wall = wave["wall_ns"]
    require(type(wall) is int and wall > 0, "invalid wall time")
    check_trace(wave["trace_before"])
    check_trace(wave["trace_after"])
    dispatched = {
        field: wave["trace_after"][field] - wave["trace_before"][field] for field in wave["trace_after"]
    }
    require(all(v >= 0 for v in dispatched.values()), "trace counters went backwards")
    require(dispatched["vk_compute_dispatches"] > 0, "wave produced no Vulkan compute dispatches")
    require(dispatched["gpu_primitive_dispatches"] > 0, "wave produced no GPU primitive dispatches")
    sequences, bytes_ = wave["cache_after"]["sequences"], wave["cache_after"]["bytes"]
    require(type(sequences) is int and sequences >= 1, "prompt cache did not retain the shared prefix")
    require(type(bytes_) is int and bytes_ >= 0, "invalid prompt cache size")
    rates = []
    for slot in slot_rows:
        require(slot["completion_tokens"] == TOKENS, "short completion")
        prompt, cached = slot["prompt_tokens"], slot["cached_tokens"]
        bound = suffix_bound(slot["slot"])
        require(
            type(prompt) is int and prompt >= PREFIX_DOMINANCE * bound,
            "prompt too short to be prefix dominated",
        )
        require(type(cached) is int and 0 <= cached <= prompt, "invalid cached token count")
        if cold:
            require(cached == 0, "cold wave hit the prompt cache")
        else:
            require(prompt - cached <= bound, "slot re-evaluated the shared prefix")
        first, last = slot["first_ns"], slot["last_ns"]
        require(
            type(first) is int and type(last) is int and 0 <= first < last <= wall,
            "invalid decode window",
        )
        require(re.fullmatch(r"[0-9a-f]{64}", slot["text_sha256"]) is not None, "invalid completion digest")
        if references is not None:
            require(slot["text_sha256"] == references[slot["slot"]], "greedy output changed across rounds")
        rates.append((TOKENS - 1) * 1e9 / (last - first))
    if overlap and not cold:
        require(
            max(s["first_ns"] for s in slot_rows) < min(s["last_ns"] for s in slot_rows),
            "decode windows did not overlap",
        )
    return {
        "aggregate_tok_s": slots * TOKENS * 1e9 / wall,
        "slot_tok_s": rates,
        "ttft_s": median(s["first_ns"] for s in slot_rows) / 1e9,
        "cached_tokens": median(s["cached_tokens"] for s in slot_rows),
        "prompt_tokens": median(s["prompt_tokens"] for s in slot_rows),
        "compute_dispatches": dispatched["vk_compute_dispatches"],
    }


def check_samples(samples):
    require(isinstance(samples, list) and samples, "no temperature samples")
    previous = None
    for sample in samples:
        require(type(sample["t_ns"]) is int and sample["t_ns"] >= 0, "invalid sample time")
        check_temperature(sample["c"])
        if previous is not None:
            require(sample["t_ns"] > previous, "temperature samples out of order")
        previous = sample["t_ns"]
    return samples


def window_peak(samples, start_ns, end_ns):
    inside = [s for s in samples if start_ns <= s["t_ns"] <= end_ns]
    duration_s = (end_ns - start_ns) / 1e9
    require(duration_s > 0, "empty level window")
    require(len(inside) >= max(2, int(duration_s)), "temperature coverage below one sample per second")
    gaps = [b["t_ns"] - a["t_ns"] for a, b in pairwise(inside)]
    require(not gaps or max(gaps) <= MAX_SAMPLE_GAP_S * 1e9, "temperature sampling stalled during a level")
    require(inside[0]["t_ns"] - start_ns <= MAX_SAMPLE_GAP_S * 1e9, "level started before the first temperature sample")
    require(end_ns - inside[-1]["t_ns"] <= MAX_SAMPLE_GAP_S * 1e9, "level ended after the last temperature sample")
    return inside


def check_identity(receipt, schema):
    """The commit, wheel, environment and card checks shared with the soak receipt."""
    require(receipt["schema"] == schema, "wrong receipt schema")
    require(re.fullmatch(r"[a-f0-9]{40}", receipt["source_commit"]) is not None, "invalid source commit")
    require(datetime.fromisoformat(receipt["started_utc"]).tzinfo is not None, "missing time zone")
    require(receipt["mlx_lm"] == MLX_LM_PIN, f"mlx-lm {MLX_LM_PIN} is the pinned server contract")
    for key in ("kernel", "command", "provenance"):
        require(receipt[key], f"missing {key}")
    argv = receipt["server_argv"]
    require(argv[:2] == ["mlx_lm.server", "--model"] and "--prompt-cache-size" in argv, "wrong server command")
    runtime = receipt["runtime"]
    require(
        runtime["dist"] == "mlx-omarchy"
        and runtime["verified"] == "match"
        and runtime["version_match"] is True
        and len(runtime["files"]) == 2
        and all(f["match"] is True and f["sha256"] == f["record_sha256"] for f in runtime["files"]),
        "unverified wheel",
    )
    env = receipt["env"]
    require(
        env.get("MLX_OMARCHY_ALLOW_NON_APPLE") == "1"
        and env.get("MLX_OMARCHY_FOREIGN_ICD") == "1"
        and env.get("VK_DRIVER_FILES")
        and env.get("MLX_OMARCHY_DEVICE_INDEX") is not None
        and env.get("MLX_DISABLE_COMPILE") == "1",
        "missing pinned foreign-ICD environment",
    )
    workload = receipt["workload"]
    require(workload["workload_sha256"] == workload_digest(), "workload digest disagrees with the pinned prompts")
    require(workload["max_tokens"] == TOKENS, "workload constants changed")
    for key in ("model_sha256", "quantization_sha256"):
        require(re.fullmatch(r"[a-f0-9]{64}", workload[key]) is not None, f"invalid {key}")
    device = receipt["device"]
    require(
        device["external"] is True
        and device["reopen"] is True
        and device["device_type"] == "discrete"
        and device["device_name"]
        and device["driver"]
        and device["firmware"]
        and device["sensor"]
        and str(device["index"]) == env["MLX_OMARCHY_DEVICE_INDEX"],
        "incomplete GPU identity, reopen or pin",
    )
    check_temperature(device["before_c"])
    check_temperature(device["after_c"])


def check_header(receipt):
    check_identity(receipt, SCHEMA)
    require(receipt["workload"]["levels"] == list(LEVELS), "workload constants changed")
    device, temperature = receipt["device"], receipt["temperature"]
    require(temperature["sensor"] == device["sensor"], "temperature sensor disagrees with the card")
    require(temperature["sample_interval_s"] == SAMPLE_INTERVAL_S, "temperature cadence changed")
    return check_samples(temperature["samples"])


def summarize(receipt):
    samples = check_header(receipt)
    cold = check_wave(receipt["cold"], LEVELS[0], cold=True)
    levels = receipt["levels"]
    require(tuple(level["slots"] for level in levels) == LEVELS, f"expected slot levels {LEVELS}")
    rows = []
    for level in levels:
        slots, rounds = level["slots"], level["rounds"]
        require(len(rounds) == REPEATS, "incomplete rounds")
        start_ns, end_ns = level["start_ns"], level["end_ns"]
        require(type(start_ns) is int and type(end_ns) is int and 0 <= start_ns < end_ns, "invalid level window")
        check_wave(level["warmup"], slots, cold=False)
        references = [s["text_sha256"] for s in level["warmup"]["slots"]]
        measured = [check_wave(r, slots, cold=False, references=references) for r in rounds]
        inside = window_peak(samples, start_ns, end_ns)
        per_slot = [median(m["slot_tok_s"][i] for m in measured) for i in range(slots)]
        rows.append(
            {
                "slots": slots,
                "round_aggregate_tok_s": [m["aggregate_tok_s"] for m in measured],
                "aggregate_tok_s": median(m["aggregate_tok_s"] for m in measured),
                "per_slot_tok_s": per_slot,
                "median_slot_tok_s": median(per_slot),
                "worst_slot_tok_s": min(per_slot),
                "ttft_s": median(m["ttft_s"] for m in measured),
                "prompt_tokens": median(m["prompt_tokens"] for m in measured),
                "shared_prefix_tokens": median(m["cached_tokens"] for m in measured),
                "compute_dispatches": [m["compute_dispatches"] for m in measured],
                "peak_c": max(s["c"] for s in inside),
                "temperature_samples": len(inside),
                "wall_s": (end_ns - start_ns) / 1e9,
            }
        )
    baseline = rows[0]["aggregate_tok_s"]
    for row in rows:
        row["scaling_vs_first_level"] = row["aggregate_tok_s"] / baseline
        row["slot_share_of_first_level"] = row["median_slot_tok_s"] / rows[0]["median_slot_tok_s"]
    return {"cold": cold, "levels": rows, "peak_c": max(s["c"] for s in samples)}


def report(receipt):
    summary = summarize(receipt)
    require(summary == receipt["summary"], "reported metrics disagree with raw measurements")
    device, first = receipt["device"], summary["levels"][0]
    lines = [
        "## Concurrent agent slots on one eGPU (shared prefix)",
        "",
        f"`{receipt['provenance']}`",
        "",
        (
            f"{device['index']}: {device['device_name']} ({device['driver']}), "
            f"{receipt['workload']['model_type']}, mlx-lm {receipt['mlx_lm']}, "
            f"{TOKENS} greedy tokens per slot, {first['prompt_tokens']:.0f} prompt tokens per slot "
            f"of which {first['shared_prefix_tokens']:.0f} served from the cache "
            f"(cold wave: {summary['cold']['cached_tokens']:.0f})."
        ),
        "",
        (
            "| Slots | Aggregate tok/s | vs 4 | Median slot tok/s | Worst slot tok/s | "
            "Slot share | TTFT s | Compute dispatches | Peak °C | Samples |"
        ),
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary["levels"]:
        lines.append(
            f"| {row['slots']} | {row['aggregate_tok_s']:.2f} | {row['scaling_vs_first_level']:.3f}× | "
            f"{row['median_slot_tok_s']:.2f} | {row['worst_slot_tok_s']:.2f} | {row['slot_share_of_first_level']:.3f} | "
            f"{row['ttft_s']:.3f} | {', '.join(map(str, row['compute_dispatches']))} | "
            f"{row['peak_c']:.1f} | {row['temperature_samples']} |"
        )
    lines += [
        "",
        (
            f"Peak eGPU temperature over the run: **{summary['peak_c']:.1f} °C** "
            f"({device['sensor']}, sampled every {SAMPLE_INTERVAL_S} s)."
        ),
    ]
    return "\n".join(lines)


# --- Synthetic receipt for the negative controls --------------------------------

TRACE_BEFORE = {
    "gpu_primitive_dispatches": 1000,
    "vk_submissions": 500,
    "vk_buffer_copies": 10,
    "vk_buffer_fills": 10,
    "vk_compute_dispatches": 500,
    "omarchy_finalize_calls": 10,
    "commit_calls_with_work": 10,
    "commit_calls_noop": 1,
    "barriers_emitted": 10,
    "barriers_skipped": 1,
    "barriers_compute_scoped": 10,
}


def synthetic(*, slot_rate=40.0, start_ns=10_000_000_000):
    """A complete, internally consistent receipt; the rates are made up."""
    wall = int(TOKENS * 1e9 / slot_rate)

    def wave(slots, *, cached):
        before = dict(TRACE_BEFORE)
        after = {k: v * (1 + slots) for k, v in before.items()}
        slot_rows = [
            {
                "slot": i,
                "prompt_tokens": 1500,
                "cached_tokens": cached,
                "completion_tokens": TOKENS,
                "first_ns": 50_000_000 + i * 1_000_000,
                "last_ns": wall - 1_000_000,
                "text_sha256": hashlib.sha256(f"slot {i}".encode()).hexdigest(),
            }
            for i in range(slots)
        ]
        return {
            "wall_ns": wall,
            "trace_before": before,
            "trace_after": after,
            "cache_after": {"sequences": 1, "bytes": 1 << 20},
            "slots": slot_rows,
        }

    cold = wave(LEVELS[0], cached=0)
    cursor = start_ns + cold["wall_ns"]
    levels = []
    for slots in LEVELS:
        start = cursor
        cursor += (REPEATS + 1) * wall
        levels.append(
            {
                "slots": slots,
                "start_ns": start,
                "end_ns": cursor,
                "warmup": wave(slots, cached=1480),
                "rounds": [wave(slots, cached=1480) for _ in range(REPEATS)],
            }
        )
    span = cursor - start_ns
    samples = [
        {"t_ns": t, "c": 60.0 + 10.0 * (t - start_ns) / span}
        for t in range(start_ns, cursor, int(SAMPLE_INTERVAL_S * 1e9))
    ]
    device = {
        "index": 1,
        "external": True,
        "device_type": "discrete",
        "device_name": "synthetic",
        "vendor_id": 0x10DE,
        "device_id": 1,
        "pci_bus": "0000:03:00.0",
        "driver": "synthetic",
        "driver_info": "synthetic",
        "driver_version": 1,
        "firmware": "00.00",
        "sensor": "synthetic:temp",
        "before_c": 55.0,
        "after_c": 61.0,
        "reopen": True,
    }
    receipt = {
        "schema": SCHEMA,
        "source_commit": "a" * 40,
        "started_utc": "2026-12-30T00:00:00+00:00",
        "kernel": "synthetic",
        "provenance": "synthetic provenance line",
        "runtime": {
            "dist": "mlx-omarchy",
            "verified": "match",
            "version_match": True,
            "files": [{"match": True, "sha256": "b" * 64, "record_sha256": "b" * 64}] * 2,
        },
        "mlx_lm": "0.31.3",
        "server_argv": ["mlx_lm.server", "--model", "synthetic", "--prompt-cache-size", "1"],
        "env": {
            "MLX_OMARCHY_ALLOW_NON_APPLE": "1",
            "MLX_OMARCHY_FOREIGN_ICD": "1",
            "VK_DRIVER_FILES": "/synthetic/icd.json",
            "MLX_OMARCHY_DEVICE_INDEX": "1",
            "MLX_DISABLE_COMPILE": "1",
        },
        "command": "synthetic command",
        "workload": {
            "model_type": "synthetic",
            "model_sha256": "c" * 64,
            "quantization_sha256": "d" * 64,
            "workload_sha256": workload_digest(),
            "max_tokens": TOKENS,
            "levels": list(LEVELS),
        },
        "device": device,
        "temperature": {"sensor": "synthetic:temp", "sample_interval_s": SAMPLE_INTERVAL_S, "samples": samples},
        "cold": cold,
        "levels": levels,
    }
    receipt["summary"] = summarize(receipt)
    return receipt


def negative_controls():
    """Every planted defect must fail with its message. Returns the defects that did not."""
    cases = []

    def case(name, mutate, message):
        cases.append((name, mutate, message))

    case("schema", lambda r: r.update(schema="egpu-pool-v1"), "wrong receipt schema")
    case("mlx-lm-version", lambda r: r.update(mlx_lm="0.32.0"), "pinned server contract")
    case("trace-fields", lambda r: r["levels"][0]["rounds"][0]["trace_after"].pop("barriers_skipped"), "trace fields changed")
    case("cache-bytes", lambda r: r["levels"][0]["rounds"][0]["cache_after"].update(bytes=-1), "invalid prompt cache size")
    case("commit", lambda r: r.update(source_commit="abc"), "invalid source commit")
    case("timezone", lambda r: r.update(started_utc="2026-12-30T00:00:00"), "missing time zone")
    case("wheel", lambda r: r["runtime"]["files"][0].update(match=False), "unverified wheel")
    case("env", lambda r: r["env"].pop("VK_DRIVER_FILES"), "missing pinned foreign-ICD environment")
    case("workload", lambda r: r["workload"].update(workload_sha256="0" * 64), "workload digest disagrees")
    case("device", lambda r: r["device"].update(external=False), "incomplete GPU identity")
    case("pin", lambda r: r["device"].update(index=2), "incomplete GPU identity")
    case("levels", lambda r: r["levels"][2].update(slots=12), "expected slot levels")
    case("cold-hit", lambda r: r["cold"]["slots"][0].update(cached_tokens=1), "cold wave hit the prompt cache")
    case("prefix-miss", lambda r: r["levels"][1]["rounds"][0]["slots"][3].update(cached_tokens=0), "slot re-evaluated the shared prefix")
    case("cache-empty", lambda r: r["levels"][1]["rounds"][0].update(cache_after={"sequences": 0, "bytes": 0}), "prompt cache did not retain")
    case("short", lambda r: r["levels"][0]["warmup"]["slots"][1].update(completion_tokens=64), "short completion")
    case("no-dispatch", lambda r: r["levels"][0]["rounds"][1].update(trace_after=r["levels"][0]["rounds"][1]["trace_before"]), "no Vulkan compute dispatches")
    case("nondeterministic", lambda r: r["levels"][0]["rounds"][2]["slots"][0].update(text_sha256="e" * 64), "greedy output changed")
    case("no-overlap", lambda r: r["levels"][0]["rounds"][0]["slots"][0].update(last_ns=1), "invalid decode window")
    case("summary", lambda r: r["summary"]["levels"][0].update(aggregate_tok_s=1.0), "disagree with raw")
    case("peak", lambda r: r["temperature"]["samples"][0].update(c=125.0), "disagree with raw")
    case("no-samples", lambda r: r["temperature"].update(samples=[]), "no temperature samples")
    case("stalled", lambda r: r["temperature"].update(samples=r["temperature"]["samples"][::20]), "temperature coverage")
    case("sensor", lambda r: r["temperature"].update(sensor="other"), "sensor disagrees")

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
    parser.add_argument(
        "--negative-controls", action="store_true", help="run the planted-defect suite instead of checking a receipt"
    )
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
            parser.exit(1, f"invalid eGPU slots receipt: {exc}\n")
    else:
        parser.error("a receipt path or --negative-controls is required")

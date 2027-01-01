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
import math
import re
from datetime import datetime
from itertools import pairwise
from pathlib import Path
from statistics import median

SCHEMA = "egpu-slots-v2"
# v1 receipts predate the fan/admission/acoustic sections; they stay readable
# so the existing bundle's receipt re-validates with current code.
LEGACY_SCHEMAS = ("egpu-slots-v1",)
ADMISSION_STATES = ("nominal", "throttled", "critical")
ACOUSTIC_WINDOW_NAMES = ("idle", "cold", "4", "8", "16")
# An idle window shorter than this cannot carry complete 1 Hz acoustic frames
# at both edges, so the baseline would lean on partial coverage.
IDLE_WINDOW_MIN_S = 15.0
LAEQ_MATCH_TOLERANCE_DB = 0.05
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


def check_wave(wave, slots, *, cold, references=None, ids=None):
    """Validate one wave and return its aggregate and per-slot decode rates.

    `ids` names the slots one card of a pool served; the default is all of them.
    """
    slot_rows = wave["slots"]
    require([s["slot"] for s in slot_rows] == list(range(slots) if ids is None else ids), "wrong slot coverage")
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
    if not cold:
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
        fan = sample.get("fan_rpm")
        if fan is not None:
            require(type(fan) is int and fan >= 0, "invalid fan sample")
        block = sample.get("admission")
        if block is not None:
            require(isinstance(block, dict) and block.get("state") in ADMISSION_STATES, "invalid admission state")
            ceiling, batch = block.get("max_agent_slots"), block.get("batch_size")
            # The governor publishes the ceiling only once a batch is admitted:
            # before the first wave both are null, and that is correct, not a cut.
            if ceiling is None:
                require(batch is None, "admission ceiling missing while a batch is admitted")
            else:
                require(type(ceiling) is int and ceiling >= 1, "invalid admission ceiling")
            multiplier = block.get("batch_size_multiplier")
            require(type(multiplier) in (int, float) and 0 < multiplier <= 1, "invalid admission multiplier")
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


def window_laeq_from_series(series, start_ns, end_ns, wav_start_ns):
    """Recompute one window's A-weighted equivalent level from the 1 Hz frames
    that lie entirely inside it — the same frames the bench summed."""
    inside = [
        10.0 ** (frame["laeq_afs_db"] / 10.0)
        for frame in series
        if frame["t_s"] * 1e9 + wav_start_ns >= start_ns
        and (frame["t_s"] + 1) * 1e9 + wav_start_ns <= end_ns
    ]
    require(inside, "acoustic window holds no complete 1 s frame")
    return 10.0 * math.log10(sum(inside) / len(inside))


def check_acoustic(receipt):
    """The acoustic block must carry every window, a contiguous series that
    covers the wav, and levels the series can reproduce."""
    block = receipt.get("acoustic")
    require(isinstance(block, dict), "missing acoustic evidence")
    for key in ("wav_sha256", "wav_start_ns", "wav_seconds", "device", "method", "series_1hz", "windows", "bands"):
        require(block.get(key) is not None, f"acoustic evidence missing {key}")
    require(block["rate"] in (16000, 44100, 48000) and block["channels"] == 1 and block["bits"] == 16, "invalid acoustic capture format")
    require(re.fullmatch(r"[a-f0-9]{64}", block["wav_sha256"]) is not None, "invalid acoustic wav digest")
    series = block["series_1hz"]
    require(isinstance(series, list) and len(series) >= int(block["wav_seconds"]) - 2, "acoustic series does not cover the wav")
    previous = -1
    for frame in series:
        require(type(frame["t_s"]) is int and frame["t_s"] == previous + 1, "acoustic series frames must be contiguous")
        level = frame["laeq_afs_db"]
        require(type(level) in (int, float) and -120 < level <= 0, "invalid acoustic frame level")
        previous = frame["t_s"]
    windows = block["windows"]
    kept_levels = {str(level["slots"]) for level in receipt["levels"]}
    for name in ACOUSTIC_WINDOW_NAMES:
        if name not in kept_levels and name not in ("idle", "cold") and (receipt.get("ceiling") or {}).get("throttle_engaged"):
            continue  # a level dropped at the engagement instant has no window
        require(name in windows, f"acoustic evidence missing the {name} window")
    require(windows["idle"]["start_ns"] == receipt["idle_window"]["start_ns"]
            and windows["idle"]["end_ns"] == receipt["idle_window"]["end_ns"],
            "acoustic idle window disagrees with the receipt's idle window")
    idle = windows["idle"]
    require(idle["end_ns"] - idle["start_ns"] >= IDLE_WINDOW_MIN_S * 1e9, "idle window too short")
    for name, window in windows.items():
        require(type(window["start_ns"]) is int and type(window["end_ns"]) is int, "invalid acoustic window bounds")
        expected = window_laeq_from_series(series, window["start_ns"], window["end_ns"], block["wav_start_ns"])
        require(abs(window["laeq_afs_db"] - expected) <= LAEQ_MATCH_TOLERANCE_DB, f"window {name} LAeq disagrees with the raw series")
        require(-120 < window["laeq_afs_db"] <= 0, "invalid window LAeq")
    # The acoustic window must cover the measured window it is named after (the
    # bench brackets them exactly; fixtures may pad outward) and sit inside the wav.
    measured_windows = {"cold": (receipt["cold"]["start_ns"], receipt["cold"]["end_ns"])}
    measured_windows.update(
        {str(level["slots"]): (level["start_ns"], level["end_ns"]) for level in receipt["levels"]}
    )
    wav_end_ns = block["wav_start_ns"] + int(block["wav_seconds"] * 1e9) + 1_000_000
    for name, (start_ns, end_ns) in measured_windows.items():
        window = windows[name]
        require(type(receipt["cold"].get("start_ns")) is int and type(receipt["cold"].get("end_ns")) is int, "cold wave window bounds missing")
        require(window["start_ns"] <= start_ns and window["end_ns"] >= end_ns, f"acoustic {name} window does not cover the measured window")
        require(block["wav_start_ns"] <= window["start_ns"] and window["end_ns"] <= wav_end_ns, f"acoustic {name} window outside the wav")
    bands = block["bands"]
    require(bands["window"] in windows, "acoustic band table names no measured window")
    centers, levels = bands["center_hz"], bands["laeq_afs_db"]
    require(len(centers) == len(levels) and len(centers) >= 20, "acoustic band table shape")
    for level in levels:
        require(type(level) in (int, float) and -120 < level <= 0, "invalid acoustic band level")


def first_engagement_ns(samples):
    """The first admission sample where the governor is not nominal, or None."""
    for sample in samples:
        block = sample.get("admission")
        if block is not None and block.get("state") != "nominal":
            return sample["t_ns"]
    return None


def check_admission_windows(receipt, samples, levels):
    """The throttle-engagement contract: inside the idle window and every timed
    slot window, the governor reads nominal with the full ceiling and no cut;
    a sustained transition anywhere in the server log fails the receipt. Non-
    nominal readings outside those windows are counted, not hidden. In the
    ceiling-not-held mode (`receipt["ceiling"]["throttle_engaged"]`), every
    kept window must end before the engagement instant: the receipt reports
    the sustained load before throttle engagement, never after it."""
    ceiling_block = receipt.get("ceiling") or {}
    engagement_ns = ceiling_block.get("engagement_ns") if ceiling_block.get("throttle_engaged") else None
    windows = [("idle", receipt["idle_window"]["start_ns"], receipt["idle_window"]["end_ns"])]
    windows += [(str(level["slots"]), level["start_ns"], level["end_ns"]) for level in levels]
    if engagement_ns is not None:
        require(bool(receipt.get("thermal_events")), "ceiling-not-held receipt without thermal events")
        late = [name for name, _start, end_ns in windows if end_ns > engagement_ns]
        require(not late, f"windows after throttle engagement reported: {', '.join(late)}")
        # The engagement sample sits exactly at a truncated window's end: every
        # window check runs on the pre-engagement samples only, and the
        # post-engagement readings stay in the outside counter, never hidden.
        samples = [s for s in samples if s["t_ns"] < engagement_ns]
    for name, start_ns, end_ns in windows:
        inside = window_peak(samples, start_ns, end_ns)
        readings = [sample["admission"] for sample in inside if sample.get("admission") is not None]
        require(readings, f"no admission samples in the {name} window")
        for block in readings:
            require(block["state"] == "nominal", f"throttle engagement in the {name} window")
            if name != "idle":
                # The idle window shares its end instant with the cold wave's
                # start, so a boundary sample may already carry the admitted
                # batch; only the timed windows must pin the full ceiling.
                require(block.get("max_agent_slots") == max(LEVELS), f"admission ceiling changed in the {name} window")
                require(block.get("batch_size") == max(LEVELS), f"admitted batch changed in the {name} window")
            require(block["batch_size_multiplier"] == 1.0, f"admission multiplier changed in the {name} window")
    outside = 0
    for sample in samples:
        block = sample.get("admission")
        if block is None or block["state"] == "nominal":
            continue
        if not any(start_ns <= sample["t_ns"] <= end_ns for _, start_ns, end_ns in windows):
            outside += 1
    return outside


def check_card_header(receipt, *, require_fan):
    """Validate the runtime, workload, card identity and samples shared by both benchmarks."""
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
    require(workload["max_tokens"] == TOKENS and workload["levels"] == list(LEVELS), "workload constants changed")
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
        and (not require_fan or device.get("fan_sensor"))
        and str(device["index"]) == env["MLX_OMARCHY_DEVICE_INDEX"],
        "incomplete GPU identity, reopen or pin",
    )
    check_temperature(device["before_c"])
    check_temperature(device["after_c"])
    temperature = receipt["temperature"]
    require(temperature["sensor"] == device["sensor"], "temperature sensor disagrees with the card")
    require(temperature["sample_interval_s"] == SAMPLE_INTERVAL_S, "temperature cadence changed")
    return check_samples(temperature["samples"])


def check_header(receipt):
    require(receipt["schema"] in (SCHEMA,) + LEGACY_SCHEMAS, "wrong receipt schema")
    modern = receipt["schema"] == SCHEMA
    samples = check_card_header(receipt, require_fan=modern)
    device = receipt["device"]
    require(tuple(level["slots"] for level in receipt["levels"]) == LEVELS, f"expected slot levels {LEVELS}")
    if modern:
        require(receipt.get("fan_rpm_sensor") == device.get("fan_sensor"), "fan sensor disagrees with the card")
        idle = receipt.get("idle_window")
        require(isinstance(idle, dict) and type(idle.get("start_ns")) is int and type(idle.get("end_ns")) is int, "missing idle window")
        require(idle["end_ns"] - idle["start_ns"] >= IDLE_WINDOW_MIN_S * 1e9, "idle window too short")
        # A ceiling-not-held receipt carries the engagement events by design:
        # the sustained cut is the outcome it records, never a hidden defect.
        require(receipt.get("thermal_events") == [] or (receipt.get("ceiling") or {}).get("throttle_engaged"), "throttle engagement during the run")
        check_acoustic(receipt)
    return samples


def summarize(receipt):
    # The ceiling claim is validated structurally before the acoustic
    # coverage checks inside check_header: a window that ends after the
    # claimed engagement instant is the defect, not a truncated acoustic
    # window beside it.
    ceiling_block = receipt.get("ceiling") or {}
    if ceiling_block.get("throttle_engaged"):
        require(bool(receipt.get("thermal_events")), "ceiling-not-held receipt without thermal events")
        late = [str(level["slots"]) for level in receipt["levels"] if level["end_ns"] > ceiling_block["engagement_ns"]]
        require(not late, f"windows after throttle engagement reported: {', '.join(late)}")
        # The claimed instant must be exactly the first non-nominal admission
        # sample: any earlier claim would hide the readings before it inside
        # the pre-engagement window.
        measured = next(
            (s["t_ns"] for s in receipt["temperature"]["samples"] if s.get("admission") is not None and s["admission"].get("state") != "nominal"),
            None,
        )
        require(measured is not None, "ceiling-not-held receipt without a non-nominal admission sample")
        require(ceiling_block.get("engagement_ns") == measured, "claimed engagement instant disagrees with the admission samples")
    samples = check_header(receipt)
    cold = check_wave(receipt["cold"], LEVELS[0], cold=True)
    levels = receipt["levels"]
    require(tuple(level["slots"] for level in levels) == LEVELS, f"expected slot levels {LEVELS}")
    rows = []
    for level in levels:
        slots, rounds = level["slots"], level["rounds"]
        require(len(rounds) == REPEATS or (level.get("truncated_at_engagement") and rounds), "incomplete rounds")
        start_ns, end_ns = level["start_ns"], level["end_ns"]
        require(type(start_ns) is int and type(end_ns) is int and 0 <= start_ns < end_ns, "invalid level window")
        check_wave(level["warmup"], slots, cold=False)
        references = [s["text_sha256"] for s in level["warmup"]["slots"]]
        measured = [check_wave(r, slots, cold=False, references=references) for r in rounds]
        inside = window_peak(samples, start_ns, end_ns)
        fan_inside = [s["fan_rpm"] for s in inside if s.get("fan_rpm") is not None]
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
                "peak_fan_rpm": max(fan_inside) if fan_inside else None,
                "temperature_samples": len(inside),
                "wall_s": (end_ns - start_ns) / 1e9,
            }
        )
    baseline = rows[0]["aggregate_tok_s"]
    for row in rows:
        row["scaling_vs_first_level"] = row["aggregate_tok_s"] / baseline
        row["slot_share_of_first_level"] = row["median_slot_tok_s"] / rows[0]["median_slot_tok_s"]
    summary = {"cold": cold, "levels": rows, "peak_c": max(s["c"] for s in samples)}
    if receipt["schema"] != SCHEMA:
        return summary
    # The thermal-ceiling block: throttle engagement, the fan plateau and the
    # acoustic equivalents, every number recomputed from raw data above.
    admission_outside = check_admission_windows(receipt, samples, levels)
    fan_samples = [s["fan_rpm"] for s in samples if s.get("fan_rpm") is not None]
    nvidia = receipt["device"]["sensor"] == "nvidia-smi:temperature.gpu"
    require(bool(fan_samples) or nvidia, "no fan RPM samples from the card")
    summary["throttle_engaged"] = bool((receipt.get("ceiling") or {}).get("throttle_engaged"))
    measured_engagement_ns = first_engagement_ns(samples)
    if summary["throttle_engaged"]:
        # Ceiling-not-held receipt: the headline numbers come from the
        # sustained load BEFORE throttle engagement, which is exactly what
        # the G29 goal asks the receipt to record. The structural checks
        # above verified the engagement is real, claimed at its instant,
        # and backed by thermal events in the server log.
        pre = [s for s in samples if s["t_ns"] < measured_engagement_ns]
        require(bool(pre), "no samples before throttle engagement")
        post = [s["c"] for s in samples if s["t_ns"] >= measured_engagement_ns]
        summary["ceiling_not_held"] = True
        summary["engagement_offset_s"] = round((measured_engagement_ns - pre[0]["t_ns"]) / 1e9, 1)
        first_event = receipt["thermal_events"][0]
        for key, out_key in (("temp_c", "engagement_temp_c"), ("pressure", "engagement_pressure"), ("fan_rpm", "engagement_fan_rpm")):
            if first_event.get(key) is not None:
                summary[out_key] = first_event[key]
        summary["thermal_event_count"] = len(receipt["thermal_events"])
        summary["peak_c"] = max(s["c"] for s in pre)
        if post:
            summary["peak_c_after_engagement"] = max(post)
        fan_pre = [s["fan_rpm"] for s in pre if s.get("fan_rpm") is not None]
        summary["peak_fan_rpm"] = max(fan_pre) if fan_pre else None
        fan_post = [s["fan_rpm"] for s in samples if s.get("fan_rpm") is not None and s["t_ns"] >= measured_engagement_ns]
        if fan_post:
            summary["peak_fan_rpm_after_engagement"] = max(fan_post)
    else:
        require(measured_engagement_ns is None, "throttle engagement in the samples without a ceiling-not-held receipt")
        summary["peak_fan_rpm"] = max(fan_samples) if fan_samples else None
    summary["admission_non_nominal_outside_windows"] = admission_outside
    windows = receipt["acoustic"]["windows"]
    summary["laeq_afs_db"] = {name: windows[name]["laeq_afs_db"] for name in ACOUSTIC_WINDOW_NAMES if name in windows}
    if "16" in summary["laeq_afs_db"] and "idle" in summary["laeq_afs_db"]:
        summary["laeq_idle_to_16_delta_db"] = round(
            summary["laeq_afs_db"]["16"] - summary["laeq_afs_db"]["idle"], 2
        )
    return summary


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
    ]
    fan_column = receipt["schema"] == SCHEMA
    lines.append(
        "| Slots | Aggregate tok/s | vs 4 | Median slot tok/s | Worst slot tok/s | "
        "Slot share | TTFT s | Compute dispatches | Peak °C | "
        + ("Fan RPM | " if fan_column else "")
        + "Samples |"
    )
    lines.append("|" + "---:|" * (11 if fan_column else 10))
    for row in summary["levels"]:
        cells = [
            (
                f"{row['slots']} | {row['aggregate_tok_s']:.2f} | {row['scaling_vs_first_level']:.3f}× | "
                f"{row['median_slot_tok_s']:.2f} | {row['worst_slot_tok_s']:.2f} | {row['slot_share_of_first_level']:.3f} | "
                f"{row['ttft_s']:.3f} | {', '.join(map(str, row['compute_dispatches']))} | "
                f"{row['peak_c']:.1f} | "
            )
        ]
        if fan_column:
            fan = row["peak_fan_rpm"]
            cells.append(f"{fan if fan is not None else '—'} | ")
        cells.append(f"{row['temperature_samples']} |")
        lines.append("| " + "".join(cells))
    lines += [
        "",
        (
            f"Peak eGPU temperature over the run: **{summary['peak_c']:.1f} °C** "
            f"({device['sensor']}, sampled every {SAMPLE_INTERVAL_S} s)."
        ),
    ]
    if fan_column:
        lines += [
            "",
            (
                f"Peak fan RPM over the run: **{summary['peak_fan_rpm']}** "
                f"({receipt['fan_rpm_sensor']}, sampled every {SAMPLE_INTERVAL_S} s)."
            ),
        ]
        if summary["throttle_engaged"]:
            lines += [
                (
                    f"Ceiling NOT held: the governor's first sustained cut lands "
                    f"{summary['engagement_offset_s']:.0f} s after the first sample at "
                    f"{summary.get('engagement_temp_c', '?')} °C die (pressure "
                    f"{summary.get('engagement_pressure', '?')}); every headline number above "
                    "comes from the sustained load before that instant. "
                    f"{summary['thermal_event_count']} `[thermal]` sustained transitions are in "
                    "the server log."
                ),
                (
                    "Acoustic equivalents (dB(A) FS, host microphone): "
                    + ", ".join(f"{name} {value:.1f}" for name, value in summary["laeq_afs_db"].items())
                    + ". " + receipt["acoustic"]["method"]
                ),
            ]
        else:
            lines += [
                (
                    "Throttle engagement: **none** — every admission sample in the idle and slot "
                    f"windows reports nominal with the full {max(LEVELS)}-slot ceiling and no cut, "
                    "and the server log records no `[thermal]` sustained transition."
                ),
                (
                    "Acoustic equivalents (dB(A) FS, host microphone): "
                    + ", ".join(f"{name} {summary['laeq_afs_db'][name]:.1f}" for name in ACOUSTIC_WINDOW_NAMES)
                    + f"; idle→16-slot delta **{summary['laeq_idle_to_16_delta_db']:.1f} dB**. "
                    + receipt["acoustic"]["method"]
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


def synthetic(*, slot_rate=40.0, start_ns=30_000_000_000):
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
    cold["start_ns"] = int(start_ns)
    cold["end_ns"] = int(cursor)
    idle_window = {"start_ns": int(start_ns - 20 * 1e9), "end_ns": int(start_ns)}
    wav_start_ns = idle_window["start_ns"]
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
    admission_block = {
        "state": "nominal",
        "max_agent_slots": max(LEVELS),
        "batch_size": max(LEVELS),
        "prefill_batch_size": max(LEVELS),
        "batch_size_multiplier": 1.0,
        "queueing": False,
        "queued": 0,
    }
    # Before the cold wave nothing is admitted: the governor publishes a null
    # ceiling, exactly what the pinned server answers during the idle window.
    idle_admission = {
        "state": "nominal",
        "max_agent_slots": None,
        "batch_size": None,
        "prefill_batch_size": None,
        "batch_size_multiplier": 1.0,
        "queueing": False,
        "queued": 0,
    }
    samples = [
        {
            "t_ns": t,
            "c": 60.0 + 10.0 * (t - start_ns) / span,
            "fan_rpm": int(762 + 900 * max(0, t - start_ns) / span),
            "admission": dict(idle_admission if t < start_ns else admission_block),
        }
        for t in range(idle_window["start_ns"], cursor, int(SAMPLE_INTERVAL_S * 1e9))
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
        "fan_sensor": "synthetic:fan",
        "before_c": 55.0,
        "after_c": 61.0,
        "reopen": True,
    }
    acoustic_windows = {
        "idle": (idle_window["start_ns"], idle_window["end_ns"]),
        "cold": (cold["start_ns"], cold["end_ns"]),
    }
    acoustic_windows.update(
        {str(level["slots"]): (level["start_ns"], level["end_ns"]) for level in levels}
    )
    window_levels = {"idle": -32.0, "cold": -38.5, "4": -41.0, "8": -44.5, "16": -52.3}
    series = []
    for t_s in range(int((cursor - wav_start_ns) // 1e9)):
        frame_start_ns = wav_start_ns + t_s * 1e9
        value = -40.0
        for name, (window_start, window_end) in acoustic_windows.items():
            if frame_start_ns >= window_start and frame_start_ns + 1e9 <= window_end:
                value = window_levels[name]
                break
        series.append({"t_s": t_s, "laeq_afs_db": value})
    acoustic = {
        "wav": "egpu-slots.acoustic.wav",
        "wav_sha256": "e" * 64,
        "wav_start_ns": wav_start_ns,
        "wav_seconds": round((cursor - wav_start_ns) / 1e9, 3),
        "device": "synthetic-mic",
        "rate": 48000,
        "channels": 1,
        "bits": 16,
        "method": "synthetic method",
        "series_1hz": series,
        "windows": {
            name: {
                "start_ns": window[0],
                "end_ns": window[1],
                "laeq_afs_db": round(window_laeq_from_series(series, window[0], window[1], wav_start_ns), 2),
            }
            for name, window in acoustic_windows.items()
        },
        "bands": {
            "window": "16",
            "center_hz": [20.0, 25.0, 31.5, 40.0, 50.0, 63.0, 80.0, 100.0, 125.0, 160.0,
                          200.0, 250.0, 315.0, 400.0, 500.0, 630.0, 800.0, 1000.0, 1250.0, 1600.0, 2000.0],
            "laeq_afs_db": [round(-45.0 + 0.1 * i, 2) for i in range(21)],
        },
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
        "fan_rpm_sensor": "synthetic:fan",
        "idle_window": idle_window,
        "thermal_events": [],
        "acoustic": acoustic,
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

    def window_sample(receipt, name):
        """One admitted sample well inside a named window, for planting engagement.

        Windows share their boundary instants (one level's end is the next one's
        start), so the middle sample is used: a boundary sample would trip the
        neighbouring window's check first and name the wrong window.
        """
        window = receipt["acoustic"]["windows"][name]
        inside = [
            sample
            for sample in receipt["temperature"]["samples"]
            if window["start_ns"] <= sample["t_ns"] <= window["end_ns"]
            and sample.get("admission") is not None
        ]
        require(inside, f"no admitted sample inside the {name} window")
        return inside[len(inside) // 2]

    case("fan", lambda r: r["temperature"]["samples"][5].update(fan_rpm=-5), "invalid fan sample")
    case("fan-sensor", lambda r: r.update(fan_rpm_sensor="other"), "fan sensor disagrees with the card")
    case("admission-state", lambda r: window_sample(r, "16")["admission"].update(state="throttled"), "throttle engagement in the 16 window")
    case("admission-ceiling", lambda r: window_sample(r, "16")["admission"].update(max_agent_slots=8), "admission ceiling changed in the 16 window")
    case("admission-multiplier", lambda r: window_sample(r, "8")["admission"].update(batch_size_multiplier=0.5), "admission multiplier changed in the 8 window")
    case("thermal-event", lambda r: r.update(thermal_events=[{"event": "thermal_pressure", "state": "sustained"}]), "throttle engagement during the run")
    case(
        "engagement-unclaimed",
        lambda r: r["temperature"]["samples"].append({
            "t_ns": r["levels"][2]["end_ns"] + int(SAMPLE_INTERVAL_S * 1e9), "c": 60.0, "fan_rpm": 1500,
            "admission": {"state": "throttled", "max_agent_slots": 16, "batch_size": 8, "prefill_batch_size": 8,
                          "batch_size_multiplier": 0.5, "queueing": True, "queued": 0},
        }),
        "throttle engagement in the samples without a ceiling-not-held receipt",
    )
    case("acoustic", lambda r: r.pop("acoustic"), "missing acoustic evidence")
    case("acoustic-window", lambda r: r["acoustic"]["windows"].pop("idle"), "acoustic evidence missing the idle window")
    case("acoustic-laeq", lambda r: r["acoustic"]["windows"]["16"].update(laeq_afs_db=1.0), "window 16 LAeq disagrees with the raw series")
    case("acoustic-series", lambda r: r["acoustic"]["series_1hz"][3].update(laeq_afs_db=-5.0), "window idle LAeq disagrees with the raw series")
    case("idle-short", lambda r: r.update(idle_window={"start_ns": r["idle_window"]["start_ns"], "end_ns": r["idle_window"]["start_ns"] + 10_000_000_000}), "idle window too short")

    # Positive control for the ceiling-not-held outcome: engagement during the
    # 16-slot wave, the window truncated at the engagement instant, the full
    # gate passing on the honest structure.
    ceiling = synthetic()
    level16 = ceiling["levels"][2]
    midpoint = level16["start_ns"] + (level16["end_ns"] - level16["start_ns"]) // 2
    # The claimed engagement instant is the first admission sample at or after
    # the midpoint: exactly what the bench claims from its sampler series.
    engagement_ns = min(
        s["t_ns"] for s in ceiling["temperature"]["samples"] if s["t_ns"] >= midpoint and s.get("admission") is not None
    )
    level16["end_ns"] = engagement_ns
    level16["rounds"] = level16["rounds"][:1]
    level16["truncated_at_engagement"] = True
    throttled = False
    for sample in ceiling["temperature"]["samples"]:
        if sample["t_ns"] >= engagement_ns and sample.get("admission") is not None:
            sample["admission"] = {**sample["admission"], "state": "throttled", "batch_size": 8, "batch_size_multiplier": 0.5}
            throttled = True
    window16 = ceiling["acoustic"]["windows"]["16"]
    window16["end_ns"] = engagement_ns
    ceiling["ceiling"] = {"throttle_engaged": True, "engagement_ns": engagement_ns, "note": "synthetic ceiling-not-held"}
    ceiling["thermal_events"] = [{"event": "thermal_pressure", "state": "sustained", "temp_c": 75.3, "pressure": 0.44, "fan_rpm": 1650}]
    require(throttled, "synthetic ceiling fixture planted no throttled sample")
    ceiling["summary"] = summarize(ceiling)
    require(ceiling["summary"]["ceiling_not_held"] is True, "ceiling-not-held summary not marked")
    require(ceiling["summary"]["throttle_engaged"] is True, "ceiling-not-held summary not engaged")
    report(ceiling)
    ceiling_cases = [
        ("ceiling-events", lambda r: r.update(thermal_events=[]), "ceiling-not-held receipt without thermal events"),
        ("ceiling-instant", lambda r: r["ceiling"].update(engagement_ns=r["ceiling"]["engagement_ns"] + 500_000_000), "claimed engagement instant disagrees"),
        ("ceiling-late-window", lambda r: r["levels"][2].update(end_ns=r["levels"][2]["end_ns"] + 2_000_000_000), "windows after throttle engagement reported"),
        ("ceiling-unclaimed", lambda r: r.update(ceiling={"throttle_engaged": False}), "throttle engagement during the run"),
        ("ceiling-no-sample", lambda r: [s["admission"].update(state="nominal") for s in r["temperature"]["samples"] if s.get("admission") is not None] and None, "ceiling-not-held receipt without a non-nominal admission sample"),
    ]
    survived_ceiling = []
    for name, mutate, message in ceiling_cases:
        broken = json.loads(json.dumps(ceiling))
        mutate(broken)
        try:
            broken["summary"] = summarize(broken)
            report(broken)
        except (ValueError, TypeError, KeyError, IndexError, AttributeError) as exc:
            if message not in str(exc):
                survived_ceiling.append((name, f"wrong message: {exc}"))
        else:
            survived_ceiling.append((name, "accepted"))
    survived = survived_ceiling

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

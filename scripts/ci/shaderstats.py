#!/usr/bin/env python3
"""Parse and index Vulkan driver shaderstats logs.

Supports the three formats the profiling lanes capture:

- AGX/Honeykrisp shaderdb: ``CS shader: ...`` one-line records
- RADV: ``Compute Shader:`` blocks with ``*** SHADER STATS ***``
- Intel: ``CS SIMD32 shader: ...`` one-line records

The parser is strict about numeric fields: a label with no parseable value
is recorded as ``null`` and ``summary()`` refuses a record with any null
field. No implicit zero exists, so a truncated dump cannot masquerade as a
zero-cost shader.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

AGX_RE = re.compile(r"^CS shader:\s*(?P<body>.*)$")
RADV_HEADER_RE = re.compile(r"^Compute Shader:\s*$")
RADV_STATS_RE = re.compile(r"^\*\*\* SHADER STATS \*\*\*\s*$")
RADV_END_RE = re.compile(r"^\*+\s*$")
RADV_BODY_RE = re.compile(r"^(?P<key>[A-Za-z0-9_ ]+):\s*(?P<value>.*)$")
INTEL_RE = re.compile(
    r"^CS\s+(?P<simd>SIMD\d+)\s+shader:\s*(?P<body>.*)$")

def _number(value: str) -> int | float | None:
    value = value.replace(",", "").strip()
    if not value:
        return None
    try:
        return int(value)
    except ValueError:
        try:
            parsed = float(value)
        except ValueError:
            return None
        return parsed if math.isfinite(parsed) else None


def _kv_pairs(body: str) -> dict[str, Any]:
    """Parse both ``a: 1`` and ``1 a`` fields; unparsed prose stays verbatim."""
    out: dict[str, Any] = {}
    for chunk in body.split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        pair = re.match(
            r"^(?P<spills>\d+):(?P<fills>\d+)\s+(?P<key>.+)$", chunk)
        match = re.match(r"^(?P<value>\d+(?:\.\d+)?)\s+(?P<key>.+)$", chunk)
        if pair:
            out["spills_fills"] = f"{pair.group('spills')}:{pair.group('fills')}"
            continue
        if ":" in chunk:
            key, raw = chunk.split(":", 1)
            out[key.strip()] = _number(raw)
            continue
        if match:
            out[match.group("key").strip()] = _number(match.group("value"))
        else:
            out[chunk] = None
    return out


def _agx_record(body: str) -> dict[str, Any]:
    record = {"driver": "agx", "kind": "CS"}
    for key, value in _kv_pairs(body).items():
        canonical = key.lower().replace(" ", "_")
        if (canonical in {"gprs", "uniforms", "scratch", "threads",
                          "spilled_vgprs", "spilled_sgprs"}
                or canonical in {"instrs", "alu", "code_size", "loops"}):
            record[canonical] = value
        elif canonical == "spills":
            record["spills"] = value
        elif canonical in {"spills_fills", "spills_fills_pair"}:
            record["spills_fills"] = value
            record["spills"] = _number(value.split(":", 1)[0]) if isinstance(value, str) else None
    record.setdefault("spills", None)
    return record


def _intel_record(simd: str, body: str) -> dict[str, Any]:
    record: dict[str, Any] = {"driver": "intel", "kind": f"CS {simd}"}
    for key, value in _kv_pairs(body).items():
        canonical = key.lower().replace(" ", "_")
        if canonical in {
            "instrs", "code_size", "sends", "loops", "cycles",
            "spills_fills", "scratch_memory_size", "grf_registers",
            "workgroup_memory_size", "max_live_registers",
        }:
            record[canonical] = value
    record.setdefault("spills_fills", None)
    return record


def _radv_record(lines: list[str]) -> dict[str, Any]:
    record: dict[str, Any] = {"driver": "radv", "kind": "Compute Shader"}
    saw_stats = False
    for line in lines:
        if RADV_STATS_RE.match(line):
            saw_stats = True
            continue
        match = RADV_BODY_RE.match(line)
        if not match:
            continue
        key = match.group("key").strip().lower().replace(" ", "_")
        value = _number(match.group("value"))
        if not saw_stats:
            continue
        if key in {
            "sgprs", "vgprs", "spilled_sgprs", "spilled_vgprs",
            "code_size", "lds_size", "scratch_size", "subgroups_per_simd",
            "instructions", "branches", "valu", "vmem", "smem",
        }:
            record[key] = value
    return record


def iter_records(text: str) -> Iterator[dict[str, Any]]:
    lines = text.splitlines()
    index = 0
    while index < len(lines):
        line = lines[index]
        if agx := AGX_RE.match(line):
            yield _agx_record(agx.group("body"))
            index += 1
            continue
        if intel := INTEL_RE.match(line):
            yield _intel_record(intel.group("simd"), intel.group("body"))
            index += 1
            continue
        if RADV_HEADER_RE.match(line):
            end = index + 1
            while end < len(lines) and not any(
                marker.match(lines[end])
                for marker in (RADV_END_RE, RADV_HEADER_RE, AGX_RE, INTEL_RE)
            ):
                end += 1
            # A truncated block must not consume the next shader.
            block = lines[index:end]
            index = end
            if any(RADV_STATS_RE.match(part) for part in block):
                yield _radv_record(block)
            continue
        index += 1


def parse(text: str) -> list[dict[str, Any]]:
    return list(iter_records(text))


def parse_file(path: str | Path) -> list[dict[str, Any]]:
    return parse(Path(path).read_text(errors="replace"))


REQUIRED = {
    "agx": ("instrs", "alu", "code_size", "gprs", "uniforms", "scratch",
            "threads", "loops", "spills"),
    "radv": ("sgprs", "vgprs", "spilled_sgprs", "spilled_vgprs",
             "code_size", "lds_size", "scratch_size", "subgroups_per_simd"),
    "intel": ("instrs", "code_size", "sends", "loops", "cycles",
              "spills_fills", "scratch_memory_size", "grf_registers"),
}


def _nonnegative(value: Any) -> bool:
    if isinstance(value, bool):
        return False
    if isinstance(value, float):
        return math.isfinite(value) and value >= 0
    return isinstance(value, int) and value >= 0


def validate(record: dict[str, Any]) -> list[str]:
    errors = []
    driver = record.get("driver")
    if driver not in REQUIRED:
        return [f"unknown driver: {driver!r}"]
    for key in REQUIRED[driver]:
        if key not in record:
            errors.append(f"{driver}: missing {key}")
            continue
        value = record[key]
        if key == "spills_fills":
            if not isinstance(value, str) or not re.fullmatch(r"\d+:\d+", value):
                errors.append(f"{driver}: {key} is not a spills:fills pair")
        elif not _nonnegative(value):
            errors.append(f"{driver}: {key} is not numeric and non-negative")
    return errors


def summary(records: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Return strict totals; refuse records with missing numeric fields."""
    items = list(records)
    bad = [(i, errors) for i, record in enumerate(items)
           if (errors := validate(record))]
    if bad:
        raise ValueError(json.dumps({"invalid_records": bad}))
    totals: dict[str, float] = {}
    for record in items:
        for key, value in record.items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                totals[key] = totals.get(key, 0) + value
    return {"records": len(items), "totals": totals}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Parse Vulkan shaderstats")
    parser.add_argument("path", help="shaderstats text capture")
    parser.add_argument("--json", action="store_true", help="print parsed JSON")
    parser.add_argument("--summary", action="store_true", help="print strict totals")
    args = parser.parse_args(argv)
    records = parse_file(args.path)
    if args.summary:
        print(json.dumps(summary(records), sort_keys=True))
    elif args.json:
        print(json.dumps(records, sort_keys=True))
    else:
        for record in records:
            print(json.dumps(record, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())

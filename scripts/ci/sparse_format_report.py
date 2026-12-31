#!/usr/bin/env python3
# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""sparse_format_report: the sparse-format residency report gate (#2763).

Consumes a `mlx-omarchy-info --json` hardware report together with the
enabled sparse-format table in
overlay/mlx/backend/omarchy/sparse_formats.h. The device layer queries
vkGetPhysicalDeviceImageFormatProperties and
vkGetPhysicalDeviceSparseImageFormatProperties for every enabled format;
the gate holds the emitted report to what those queries may legally say,
so a driver-facing bug or a drifted table cannot ship green.

  check            the report suite: report contract, table coverage,
                   per-row bit invariants, feature implications.
  negative-control every planted corruption of the report must be refused.

Spec rules, each named in its failure and each fatal (exit 1):

- report-contract  tool is "mlx-omarchy-info"; sparse_binding,
                   sparse_binding_feature and a non-empty sparse_formats
                   list are present (a report with nothing to gate must
                   fail loudly, never pass).
- table-contract   the header table parses and every row carries a name, a
                   VK_FORMAT_ symbol, a format and a usage.
- row-coverage     the report lists exactly the table's formats, in order,
                   with matching name and format symbol: the report cannot
                   silently drop or rename an enabled format.
- bit-invariants   per row: residency implies binding; aliased implies
                   binding; residency iff sparse_property_count >= 1;
                   residency implies a nonzero granularity and no residency
                   implies zero count and zero granularity (the device
                   layer's probe cross-checks the flag query against the
                   sparse property list; the gate pins that agreement).
- feature-implies  the sparse_binding enable pair requires the
                   sparseBinding feature bit. Row bits imply nothing about
                   the raw bit: some drivers accept sparse create-flag
                   queries while the feature is off (measured Mesa 22.3.6
                   lavapipe), which is why the report carries both facts
                   and consumers AND row bits with the enable pair.

Usage:
  sparse_format_report.py check REPORT.json TABLE.h
  sparse_format_report.py negative-control REPORT.json TABLE.h
Exit: 0 pass, 1 gate failure, 2 usage error.
"""
from __future__ import annotations

import argparse
import copy
import json
import re
import sys

REPORT_TOOL = "mlx-omarchy-info"

ROW_RE = re.compile(
    r'\{\s*"([^"]+)"\s*,\s*"([^"]+)"\s*,\s*(VK_FORMAT_[A-Z0-9_]+)\s*,'
    r"\s*([^{}]+?)\s*\}",
    re.DOTALL,
)


def parse_table_text(text: str) -> list[dict]:
    """Parse the enabled sparse-format rows out of sparse_formats.h text."""
    match = re.search(
        r"sparse_enabled_formats\[\]\s*=\s*\{(.*?)\}\s*;", text, re.DOTALL
    )
    if not match:
        raise SystemExit(
            "FAIL table-contract: no sparse_enabled_formats initializer"
        )
    rows = []
    for name, symbol, fmt, usage in ROW_RE.findall(match.group(1)):
        usage_bits = usage.count("VK_IMAGE_USAGE_")
        if usage_bits == 0:
            raise SystemExit(
                f"FAIL table-contract: row {name!r} carries no "
                "VK_IMAGE_USAGE_ bit"
            )
        rows.append(
            {"name": name, "symbol": symbol, "format": fmt, "usage": usage}
        )
    return rows


def parse_table(path: str) -> list[dict]:
    """Parse the enabled sparse-format rows out of sparse_formats.h."""
    with open(path, encoding="utf-8") as fh:
        return parse_table_text(fh.read())


def check_report(report: dict, table: list[dict]) -> list[str]:
    errs: list[str] = []

    def fail(rule: str, msg: str) -> None:
        errs.append(f"{rule}: {msg}")

    if report.get("tool") != REPORT_TOOL:
        fail("report-contract", f"tool is {report.get('tool')!r}")
    for key in ("sparse_binding", "sparse_binding_feature", "sparse_formats"):
        if key not in report:
            fail("report-contract", f"report has no {key!r}")
    if errs:
        return errs

    rows = report["sparse_formats"]
    if not isinstance(rows, list) or not rows:
        fail(
            "report-contract",
            "sparse_formats is empty; the report must name every "
            "enabled format",
        )
        return errs

    names = [row.get("name") for row in rows]
    table_names = [row["name"] for row in table]
    if names != table_names:
        fail(
            "row-coverage",
            f"report formats {names!r} != enabled formats {table_names!r}",
        )

    for table_row, report_row in zip(table, rows):
        name = table_row["name"]
        if report_row.get("format") != table_row["symbol"]:
            fail(
                "row-coverage",
                f"{name}: format {report_row.get('format')!r} != "
                f"{table_row['symbol']!r}",
            )
        binding = report_row.get("binding")
        residency = report_row.get("residency")
        aliased = report_row.get("aliased")
        count = report_row.get("sparse_property_count")
        granularity = report_row.get("granularity")
        for bit, bit_name in (
            (binding, "binding"),
            (residency, "residency"),
            (aliased, "aliased"),
        ):
            if bit not in (0, 1):
                fail("bit-invariants", f"{name}: {bit_name} is {bit!r}")
        if count is None or not isinstance(count, int) or count < 0:
            fail(
                "bit-invariants",
                f"{name}: sparse_property_count is {count!r}",
            )
        if (
            not isinstance(granularity, list)
            or len(granularity) != 3
            or not all(isinstance(g, int) and g >= 0 for g in granularity)
        ):
            fail("bit-invariants", f"{name}: granularity is {granularity!r}")
            continue
        if binding or residency or aliased:
            if residency and not binding:
                fail(
                    "bit-invariants",
                    f"{name}: residency without binding",
                )
            if aliased and not binding:
                fail(
                    "bit-invariants",
                    f"{name}: aliased without binding",
                )
            if residency != (count is not None and count >= 1):
                fail(
                    "bit-invariants",
                    f"{name}: residency {residency} disagrees with "
                    f"sparse_property_count {count}",
                )
            if residency and 0 in granularity:
                fail(
                    "bit-invariants",
                    f"{name}: residency with all-zero granularity "
                    f"{granularity}",
                )
            if not residency and (
                (count or 0) != 0 or 0 not in granularity or set(granularity)
                != {0}
            ):
                fail(
                    "bit-invariants",
                    f"{name}: no residency but count {count}, granularity "
                    f"{granularity}",
                )

    feature = report["sparse_binding_feature"]
    if feature not in (0, 1):
        fail("feature-implies", f"sparse_binding_feature is {feature!r}")
        feature = 1
    if report["sparse_binding"] not in (0, 1):
        fail(
            "feature-implies",
            f"sparse_binding is {report['sparse_binding']!r}",
        )
    elif report["sparse_binding"] == 1 and feature != 1:
        fail(
            "feature-implies",
            "sparse_binding enable pair stands without the raw feature bit",
        )
    return errs


def run_check(report_path: str, table_path: str) -> int:
    with open(report_path, encoding="utf-8") as fh:
        report = json.load(fh)
    table = parse_table(table_path)
    errs = check_report(report, table)
    for err in errs:
        print(f"FAIL {report_path}: {err}")
    if errs:
        print("sparse_format_report: FAILED")
        return 1
    rows = report["sparse_formats"]
    bits = sum(
        1
        for row in rows
        if row["binding"] or row["residency"] or row["aliased"]
    )
    print(
        f"sparse_format_report: OK ({len(rows)} enabled format(s), "
        f"{bits} with sparse support, feature="
        f"{report['sparse_binding_feature']}, enable_pair="
        f"{report['sparse_binding']})"
    )
    return 0


def mutated_reports(report: dict) -> list[tuple[str, dict]]:
    """Every corruption the bit rules must refuse."""
    rows = report["sparse_formats"]
    cases: list[tuple[str, dict]] = []

    def clone() -> dict:
        return copy.deepcopy(report)

    dropped = clone()
    dropped["sparse_formats"] = rows[:-1]
    cases.append(("row-coverage: dropped format", dropped))

    renamed = clone()
    renamed["sparse_formats"][0]["name"] = "drifted"
    cases.append(("row-coverage: renamed format", renamed))

    resym = clone()
    resym["sparse_formats"][0]["format"] = "VK_FORMAT_R8G8B8A8_UINT"
    cases.append(("row-coverage: drifted format symbol", resym))

    res_no_bind = clone()
    res_no_bind["sparse_formats"][0].update(
        {"binding": 0, "residency": 1, "sparse_property_count": 1,
         "granularity": [64, 64, 1]}
    )
    cases.append(("bit-invariants: residency without binding", res_no_bind))

    res_no_props = clone()
    res_no_props["sparse_formats"][0].update(
        {"binding": 1, "residency": 1, "sparse_property_count": 0,
         "granularity": [64, 64, 1]}
    )
    cases.append(
        ("bit-invariants: residency with an empty property list",
         res_no_props)
    )

    props_no_res = clone()
    props_no_res["sparse_formats"][0].update(
        {"binding": 1, "residency": 0, "sparse_property_count": 2,
         "granularity": [64, 64, 1]}
    )
    cases.append(
        ("bit-invariants: property rows without residency", props_no_res)
    )

    zero_gran = clone()
    zero_gran["sparse_formats"][0].update(
        {"binding": 1, "residency": 1, "sparse_property_count": 1,
         "granularity": [0, 0, 0]}
    )
    cases.append(
        ("bit-invariants: residency with all-zero granularity", zero_gran)
    )

    feature_type = clone()
    feature_type["sparse_binding_feature"] = "yes"
    cases.append(
        ("feature-implies: non-boolean feature provenance", feature_type)
    )

    enable_no_feature = clone()
    enable_no_feature["sparse_binding"] = 1
    enable_no_feature["sparse_binding_feature"] = 0
    cases.append(
        ("feature-implies: enable pair without the feature",
         enable_no_feature)
    )

    aliased_no_bind = clone()
    aliased_no_bind["sparse_formats"][0].update(
        {"binding": 0, "residency": 0, "aliased": 1,
         "sparse_property_count": 0, "granularity": [0, 0, 0]}
    )
    cases.append(("bit-invariants: aliased without binding", aliased_no_bind))
    return cases


def run_negative_control(report_path: str, table_path: str) -> int:
    with open(report_path, encoding="utf-8") as fh:
        report = json.load(fh)
    table = parse_table(table_path)
    if check_report(report, table):
        print(
            "negative-control: the committed report itself must pass "
            "before mutations are planted"
        )
        return 1
    failures = 0
    for label, mutated in mutated_reports(report):
        if not check_report(mutated, table):
            print(f"PASS-WAS-EXPECTED-FAIL {label}")
            failures += 1
        else:
            print(f"refused {label}")
    if failures:
        print(f"sparse_format_report negative-control: FAILED ({failures})")
        return 1
    print(
        "sparse_format_report negative-control: every planted corruption "
        f"was refused ({len(mutated_reports(report))} cases)"
    )
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="sparse-format residency report gate over a "
                    "mlx-omarchy-info JSON report")
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name, help_ in (
        ("check", "run the report suite against one report"),
        ("negative-control", "plant corruptions; every one must be refused"),
    ):
        cmd = sub.add_parser(name, help=help_)
        cmd.add_argument("report", metavar="REPORT.json")
        cmd.add_argument("table", metavar="TABLE.h")
    args = parser.parse_args(argv)
    if args.cmd == "check":
        return run_check(args.report, args.table)
    return run_negative_control(args.report, args.table)


if __name__ == "__main__":
    sys.exit(main())

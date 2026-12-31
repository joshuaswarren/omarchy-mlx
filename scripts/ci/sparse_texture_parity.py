#!/usr/bin/env python3
"""Compare the Vulkan sparse texture suite with its Metal baseline, texel by texel.

  sparse_texture_parity.py check --baseline FILE --vulkan DIR [--vulkan DIR ...]
  sparse_texture_parity.py record --metal DIR > FILE
  sparse_texture_parity.py formats --vulkan DIR [--vulkan DIR ...] --output FILE

`check` grades suite runs. Each DIR holds result.json and one <case>.bin per
page, written by omarchy_sparse_texture_parity. Pass --vulkan once per process:
a second run shows that the device reopens. The comparison is exact. It exits 1
and names every defect when a case is missing, a page differs, a sparse request
fell back to dense memory, or the Vulkan device is not an Apple GPU. Otherwise
it prints a Markdown table.

`record` turns a run of overlay/tests/omarchy/metal/sparse_texture_baseline.mm
into the baseline file. Run it on a physical Mac: Metal sparse textures need
MTLGPUFamilyApple6, which hosted macOS runners do not have. Record again when
the page generator or the Metal program changes.

`formats` grades DIR/formats.json, the sparse residency support of every
VkFormat the device enables. It exits 1 when a report is missing, empty or
malformed, when two processes disagree, or when a format with sparse residency
has no entry. The suite lists those formats in residency_formats, from a second
driver query. Otherwise it writes the report with its totals to FILE and prints
the gaps as Markdown.
"""

import argparse
import hashlib
import json
from pathlib import Path
import sys

EXTENTS = (
    "1x1", "3x1", "127x129", "128x128", "257x255", "1024x1024", "16384x64", "2048x2048",
)
SOURCES = ("sparse_texture_cases.h", "metal/sparse_texture_baseline.mm")
SOURCE_ROOT = Path(__file__).resolve().parents[2] / "overlay/tests/omarchy"
# The format of every page the backend uploads (allocator.cpp).
UPLOAD_FORMAT = "VK_FORMAT_R8_UINT"


def case_names():
    return [f"{mode}-{extent}" for mode in ("dense", "sparse") for extent in EXTENTS]


def texel_count(name):
    width, height = map(int, name.split("-")[1].split("x"))
    return width * height


def source_texels(extent):
    """Python twin of sparse_texture::texels in sparse_texture_cases.h."""
    width, height = map(int, extent.split("x"))
    mask = 0xFFFFFFFF
    seed = (width * 65537 & mask) ^ height
    out = bytearray(width * height)
    for i in range(len(out)):
        x = (i * 0x9E3779B1 + seed) & mask
        x ^= x >> 15
        x = x * 0x85EBCA77 & mask
        x ^= x >> 13
        out[i] = x >> 24
    return bytes(out)


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def structure_defects(result, backend):
    """Defects that do not depend on page contents."""
    defects = []
    if result.get("schema") != "sparse-texture-parity-v1":
        defects.append(f"{backend}: wrong schema")
    if result.get("backend") != backend:
        defects.append(f"{backend}: the result is from {result.get('backend')!r}")
    if result.get("apple_gpu") is not True:
        defects.append(f"{backend}: {result.get('device')!r} is not an Apple GPU")
    names = [case["name"] for case in result["cases"]]
    if names != case_names():
        defects.append(f"{backend}: cases differ from the suite: {names}")
    for case in result["cases"]:
        want = case["name"].startswith("sparse-")
        if case["sparse_image"] is not want or case["sparse_binds"] != int(want):
            defects.append(
                f"{backend}: {case['name']} used sparse_image={case['sparse_image']} "
                f"with {case['sparse_binds']} sparse binds"
            )
    return defects


def record(directory):
    """Return the baseline for one Metal run, or raise on any defect."""
    directory = Path(directory)
    result = json.loads((directory / "result.json").read_text())
    defects = structure_defects(result, "metal")
    for case in result["cases"]:
        page = (directory / f"{case['name']}.bin").read_bytes()
        if page != source_texels(case["name"].split("-")[1]):
            defects.append(f"metal: {case['name']} differs from the uploaded texels")
        case["texels"] = len(page)
        case["sha256"] = sha256(page)
        del case["upload_mismatches"]
    if defects:
        raise ValueError("\n".join(defects))
    result["sources"] = {
        name: sha256((SOURCE_ROOT / name).read_bytes()) for name in SOURCES
    }
    return result


def matched_texels(page, name, digest):
    """Count texels of `page` equal to the Metal page with this SHA-256."""
    if sha256(page) == digest:
        return len(page)
    metal = source_texels(name.split("-")[1])
    if sha256(metal) != digest:
        return 0
    return sum(a == b for a, b in zip(page, metal))


def check(baseline, vulkan_dirs):
    """Return (Markdown report, defects)."""
    defects = structure_defects(baseline, "metal")
    metal = {case["name"]: case for case in baseline["cases"]}
    lines = [
        "## Sparse texture parity: Vulkan against Metal",
        "",
        f"- Metal baseline: {baseline.get('device')}, {baseline.get('driver')}",
    ]
    matched_total = texel_total = 0
    rows = []
    for run, directory in enumerate(map(Path, vulkan_dirs), 1):
        vulkan = json.loads((directory / "result.json").read_text())
        defects += [f"run {run}: {d}" for d in structure_defects(vulkan, "vulkan")]
        lines.append(
            f"- Vulkan process {run}: {vulkan.get('device')}, {vulkan.get('driver')}"
        )
        cases = {case["name"]: case for case in vulkan["cases"]}
        for name in case_names():
            size = texel_count(name)
            page = (directory / f"{name}.bin").read_bytes() if name in cases else b""
            matched = matched_texels(page, name, metal.get(name, {}).get("sha256"))
            matched_total += matched
            texel_total += size
            if matched != size or len(page) != size:
                defects.append(
                    f"run {run}: {name} matches Metal on {matched} of {size} texels"
                )
            binds = cases.get(name, {}).get("sparse_binds", "missing")
            rows.append(
                f"| {run} | {name} | {binds} | {matched} / {size} | {size - matched} "
                f"| `{sha256(page)[:16]}` |"
            )
    lines += [
        "",
        "| Process | Case | Sparse binds | Texels equal to Metal | Mismatches | SHA-256 |",
        "| --- | --- | --- | --- | --- | --- |",
        *rows,
        "",
        f"**{matched_total} / {texel_total} texels match Metal; {len(defects)} failures.**",
    ]
    return "\n".join(lines), defects


def load_format_report(path):
    """Return (report, defects) for one formats.json."""
    if not path.is_file():
        return None, [f"{path} is missing"]
    text = path.read_text()
    if not text.strip():
        return None, [f"{path} is empty"]
    try:
        report = json.loads(text)
    except ValueError as error:
        return None, [f"{path} is not JSON: {error}"]
    if not isinstance(report, dict) or report.get("schema") != "sparse-format-report-v1":
        return None, [f"{path} has the wrong schema"]
    formats = report.get("formats")
    if not isinstance(formats, list) or not formats:
        return None, [f"{path} lists no formats"]
    defects = []
    for entry in formats:
        name = entry.get("format")
        status = entry.get("sparse_residency")
        if status not in ("supported", "unsupported"):
            defects.append(f"{path}: {name} has sparse residency status {status!r}")
        elif (status == "supported") != bool(entry.get("page_texels")):
            defects.append(
                f"{path}: {name} is {status} with page size {entry.get('page_texels')}"
            )
    names = [entry.get("format") for entry in formats]
    if len(set(names)) != len(names):
        defects.append(f"{path} lists a format twice")
    residency = report.get("residency_formats")
    if not isinstance(residency, list) or not residency:
        defects.append(f"{path} names no format with sparse residency")
        residency = []
    reported = {entry.get("format"): entry.get("sparse_residency") for entry in formats}
    for name in residency:
        if name not in reported:
            defects.append(f"{path}: {name} has sparse residency but no report entry")
        elif reported[name] != "supported":
            defects.append(f"{path}: {name} has sparse residency but is reported {reported[name]}")
    if len(names) > report.get("formats_queried", 0):
        defects.append(f"{path} lists more formats than the suite queried")
    tested = [entry["format"] for entry in formats if entry.get("parity_tested")]
    if tested != [UPLOAD_FORMAT]:
        defects.append(f"{path}: the suite uploaded {tested}, not {UPLOAD_FORMAT}")
    return report, defects


def name_list(entries):
    return ", ".join(f"`{e['format'].removeprefix('VK_FORMAT_')}`" for e in entries) or "none"


def check_formats(vulkan_dirs):
    """Return (report with totals, Markdown summary, defects)."""
    reports, defects = [], []
    for directory in vulkan_dirs:
        report, found = load_format_report(Path(directory) / "formats.json")
        reports.append(report)
        defects += found
    if any(report != reports[0] for report in reports):
        defects.append("the processes report different formats")
    if defects:
        return None, "", defects
    report = reports[0]
    formats = report["formats"]
    supported = [e for e in formats if e["sparse_residency"] == "supported"]
    unsupported = [e for e in formats if e["sparse_residency"] == "unsupported"]
    untested = [e for e in supported if not e["parity_tested"]]
    report = {
        **report,
        "totals": {
            "enabled": len(formats),
            "sparse_residency_supported": len(supported),
            "sparse_residency_unsupported": len(unsupported),
            "supported_without_parity_test": len(untested),
        },
    }
    lines = [
        "## Sparse residency by VkFormat",
        "",
        f"- Device: {report['device']}, {report['driver']}",
        f"- Image: {report['image']}",
        f"- Enabled formats: {len(formats)} of {report['formats_queried']} queried",
        f"- Sparse residency supported: {len(supported)}",
        f"- Formats with residency and no entry: 0 of {len(report['residency_formats'])}",
        f"- Sparse residency unsupported: {len(unsupported)}",
        f"- Supported, but no texel parity case: {len(untested)}",
        "",
        f"**No sparse residency:** {name_list(unsupported)}",
        "",
        f"**No texel parity case:** {name_list(untested)}",
    ]
    return report, "\n".join(lines), []


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    checker = commands.add_parser("check")
    checker.add_argument("--baseline", required=True, type=Path)
    checker.add_argument("--vulkan", required=True, action="append")
    recorder = commands.add_parser("record")
    recorder.add_argument("--metal", required=True)
    lister = commands.add_parser("formats")
    lister.add_argument("--vulkan", required=True, action="append")
    lister.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.command == "record":
        print(json.dumps(record(args.metal), indent=2))
        return 0
    if args.command == "formats":
        formats, report, defects = check_formats(args.vulkan)
        if formats:
            args.output.write_text(json.dumps(formats, indent=2) + "\n")
    else:
        report, defects = check(json.loads(args.baseline.read_text()), args.vulkan)
    print(report)
    for defect in defects:
        print(f"FAIL: {defect}", file=sys.stderr)
    return 1 if defects else 0


if __name__ == "__main__":
    sys.exit(main())

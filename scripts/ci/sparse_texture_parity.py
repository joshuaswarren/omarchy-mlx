#!/usr/bin/env python3
"""Compare the Vulkan sparse texture suite with its Metal baseline, texel by texel.

  sparse_texture_parity.py check --baseline FILE --vulkan DIR [--vulkan DIR ...]
  sparse_texture_parity.py record --metal DIR > FILE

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
    args = parser.parse_args()
    if args.command == "record":
        print(json.dumps(record(args.metal), indent=2))
        return 0
    report, defects = check(json.loads(args.baseline.read_text()), args.vulkan)
    print(report)
    for defect in defects:
        print(f"FAIL: {defect}", file=sys.stderr)
    return 1 if defects else 0


if __name__ == "__main__":
    sys.exit(main())

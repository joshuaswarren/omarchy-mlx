#!/usr/bin/env python3
"""Compare the Vulkan sparse texture suite with its Metal baseline, texel by texel.

  sparse_texture_parity.py --metal DIR --vulkan DIR [--vulkan DIR ...]

Each DIR holds result.json and one <case>.bin per page, written by
omarchy_sparse_texture_parity (Vulkan) or sparse_texture_baseline.mm (Metal).
Pass --vulkan once per process: a second run shows that the device reopens.

The comparison is exact. It exits 1 and names every defect when a case is
missing, a page differs, a sparse request fell back to dense memory, or the
Vulkan device is not an Apple GPU. Otherwise it prints a Markdown table.
"""

import argparse
import hashlib
import json
from pathlib import Path
import sys

# SHA-256 of the texels sparse_texture_cases.h generates for each extent.
PAGES = {
    "1x1": (1, "0a2c6ea0370d1d49c411a6e2396695fcd4eab03d96e9e7a8a3ec1ec312d9ab38"),
    "3x1": (3, "d8b7f13ae33f1219e115d292fddd13d8112ad19c3704f5f3fc4c2156f6daa02b"),
    "127x129": (16383, "459b32b847900e687d21b6f422ff254c836be709acc07071067e1cdd7effa58a"),
    "128x128": (16384, "8d2e2d953e2780649742a6ee7b726a86bc707c14289796cf3069d52edb850c48"),
    "257x255": (65535, "5e4b5599b26602a66efa9e06e8f0340ed8c8d144abf28527a67bc23c7dfa890c"),
    "1024x1024": (1048576, "c1d7580382d65b80f1c8ba1a08d9f474a179f154a0b476736a79e8c4d57a3b2f"),
    "16384x64": (1048576, "4bb45884dce17482e328b0edcc3b64d04ca4db009adfb40758e24860a9203523"),
    "2048x2048": (4194304, "de26093bcf5a0cd024d7a0e3854955bdfe46bc3f6e2d1d6b33be51c2c4b10156"),
}
CASES = [f"{mode}-{extent}" for mode in ("dense", "sparse") for extent in PAGES]


def load(directory, backend):
    """Return (result, pages, defects) for one suite run."""
    directory = Path(directory)
    result = json.loads((directory / "result.json").read_text())
    defects = []
    if result.get("schema") != "sparse-texture-parity-v1":
        defects.append(f"{backend}: wrong schema")
    if result.get("backend") != backend:
        defects.append(f"{backend}: result.json is from {result.get('backend')!r}")
    if result.get("apple_gpu") is not True:
        defects.append(f"{backend}: {result.get('device')!r} is not an Apple GPU")
    names = [case["name"] for case in result["cases"]]
    if names != CASES:
        defects.append(f"{backend}: cases differ from the suite: {names}")
    pages = {}
    for case in result["cases"]:
        name = case["name"]
        if name not in CASES:
            continue
        mode, extent = name.split("-")
        size, digest = PAGES[extent]
        page = (directory / f"{name}.bin").read_bytes()
        pages[name] = page
        if len(page) != size:
            defects.append(f"{backend}: {name} has {len(page)} texels, expected {size}")
        elif hashlib.sha256(page).hexdigest() != digest:
            defects.append(f"{backend}: {name} differs from the uploaded texels")
        want = mode == "sparse"
        if case["sparse_image"] is not want or case["sparse_binds"] != int(want):
            defects.append(
                f"{backend}: {name} used sparse_image={case['sparse_image']} "
                f"with {case['sparse_binds']} sparse binds"
            )
    return result, pages, defects


def compare(metal_dir, vulkan_dirs):
    """Return (Markdown report, defects)."""
    metal, baseline, defects = load(metal_dir, "metal")
    lines = ["## Sparse texture parity: Vulkan against Metal", ""]
    lines.append(f"- Metal: {metal.get('device')}, {metal.get('driver')}")
    matched_total = texel_total = 0
    rows = []
    for run, directory in enumerate(vulkan_dirs, 1):
        vulkan, pages, found = load(directory, "vulkan")
        defects += [f"run {run}: {defect}" for defect in found]
        lines.append(
            f"- Vulkan process {run}: {vulkan.get('device')}, {vulkan.get('driver')}"
        )
        binds = {case["name"]: case["sparse_binds"] for case in vulkan["cases"]}
        for name in CASES:
            size = PAGES[name.split("-")[1]][0]
            left, right = baseline.get(name, b""), pages.get(name, b"")
            matched = sum(a == b for a, b in zip(left, right))
            matched_total += matched
            texel_total += size
            if matched != size or len(left) != size or len(right) != size:
                defects.append(
                    f"run {run}: {name} matches Metal on {matched} of {size} texels"
                )
            digest = hashlib.sha256(right).hexdigest()[:16]
            rows.append(
                f"| {run} | {name} | {binds.get(name, 'missing')} | {matched} / {size} "
                f"| {size - matched} | `{digest}` |"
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
    parser.add_argument("--metal", required=True)
    parser.add_argument("--vulkan", required=True, action="append")
    args = parser.parse_args()
    report, defects = compare(args.metal, args.vulkan)
    print(report)
    for defect in defects:
        print(f"FAIL: {defect}", file=sys.stderr)
    return 1 if defects else 0


if __name__ == "__main__":
    sys.exit(main())
